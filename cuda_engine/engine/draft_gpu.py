"""draft_gpu.py : a guess-ahead helper (drafters.Net) with 4-bit weights on the GPU, launched as recorded graphs (csrc/draft.cu). Same use as drafters.Helper: chat() -> begin / feed / propose.
In : a Net (mode ar or block) or the Neutrino-2-Draft file, the levels of a 4-bit code, Raw for the output rows and embeddings
Out: guesses and their probabilities. Shortlist = the 32,768 rows Neutrino-2's file itself keeps at 4 bits, taken over as they are, and the 58 special tokens, rounded to 4 bits
Grammar (guide): one after the other, every guess is chosen among the tokens the grammar allows after the guesses before it; in a block only the first is, the caller cuts the rest at the first forbidden one."""
import time, torch
from .. import nv
from . import drafters as DR
from .loader import rotate
C, SLOTS, ENDS = 2304, 16, (200006,)                                                     # ENDS: nothing follows it in a grammar


def quant4(W, lev, g=128):
    """rows in groups of 128 -> (codes uint8 [R, cols / 2], sizes fp16). The size of a group is the best of 24 around its spread"""
    x = W.float().view(-1, g); lev = lev.to(x.device); sd = x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8); mid = (lev[1:] + lev[:-1]) / 2; best = torch.full_like(sd, float("inf")); size = sd.clone()
    for f in torch.linspace(.7, 1.3, 24): s = (sd * f).half().float().clamp_min(6e-8); e = (lev[torch.bucketize(x / s, mid)] * s - x).pow(2).sum(1, keepdim=True); k = e < best; best = torch.where(k, e, best); size = torch.where(k, s, size)
    q = torch.bucketize(x / size, mid).to(torch.uint8).view(len(W), -1); return q[:, ::2] | q[:, 1::2] << 4, size.half().view(len(W), -1)


class GHelper:
    def __init__(s, net, raw, packed=None, room=1024):
        """net: a Net on the CPU. packed: {name: (codes, sizes)} of the file, to use its own rounding. room: places of context kept a layer; 1,024 guess as well as 8,192 (tests/test_drafter.py ctx: 77.7 and 77.6 % right at the first guess)"""
        s.mode, s.block, s.plan, s.nl, s.causal, s.room = net.mode, net.block, net.plan, net.nl, net.causal, room; lev = raw.sidefile["nf"][4]; s.hold = []; up = s.up; P = packed or {}
        def m4(*W): z = [P[n] if n in P else quant4(net.get_parameter(n).data.cuda(), lev) for n in W]; return up(torch.cat([a.cuda() for a, _ in z])), up(torch.cat([b.cuda() for _, b in z]))
        s.lev = up(lev.float()); inp, lay = net.rows(); d = lambda n: up(net.get_parameter(n).data.float()); s.L = []
        for i in range(net.nl): p = f"L.{i}."; s.L.append(dict(qkv=m4(p + "q_proj", p + "k_proj", p + "v_proj"), o=m4(p + "o_proj"), gu=m4(p + "gate_proj", p + "up_proj"), dn=m4(p + "down_proj"), ctx=m4(p + "k_proj_ctx", p + "v_proj_ctx"), window=min(net.windows[i], room), **{k: d(p + k) for k in ("q_norm", "k_norm", "k_norm_ctx", "input_layernorm", "post_attention_layernorm")}))
        s.tn = up(torch.stack([t.data.float() for t in net.tap_norms])); s.fuse = up(net.fuse_ch_weight.data[lay + [inp]].float()); s.mn = up(torch.stack([net.L[i].dflare_norm.data for i in range(net.nl)] + [net.input_dflare_norm.data]).float()); s.v = {k: d(k) for k in ("norm", "gate_tgt", "gate_rec", "rec_norm", "step_bias")}; s.maskv = d("mask_emb") if s.mode == "block" else None
        v = raw.vocab("head"); s.ids = DR.tier4(raw); q, z = quant4(rotate(raw.vocab_rows("head", s.ids[-58:]), *v.rot).cuda(), lev); pad = 64 - 58; s.rows = 32768 + 58 + pad; s.S = len(s.ids)
        s.head = (up(torch.cat([v.q4.cuda(), q, q[:1].expand(pad, -1)])), up(torch.cat([v.s4.cuda(), z, z[:1].expand(pad, -1)]))); s.sign, s.O = up(v.rot[0].float()), up(v.rot[1].float()); s.gids = up(s.ids.int()); w = raw.side("embed_tokens.embed_norm.weight").cpu(); s.norm = w; s.raw = raw
        s.E = up(torch.cat([s.normed(i) for i in s.ids.split(4096)])); s.back = torch.full((200058,), -1); s.back[s.ids] = torch.arange(s.S); s.memo = {}; s.M = {}; s.free = []
    def normed(s, i): return DR.rms(s.raw.vocab_rows("embed", i).cpu().float(), s.norm).half()
    def up(s, t): t = t.contiguous().cuda(); s.hold.append(t); return t
    def vram(s): return sum(t.untyped_storage().nbytes() for t in s.hold)
    def fn(s, name, B, cols=C):
        k = (B, cols)
        if k not in s.M: s.M[k] = nv.Module("csrc/draft.cu", D=dict(B=B, COLS=cols))
        return s.M[k].fn(name)
    def token(s, t):
        j = int(s.back[t])
        if j >= 0: return s.E[j]
        if t not in s.memo:
            if len(s.memo) >= 4096: del s.memo[next(iter(s.memo))]                          # oldest out: at most 19 MB
            s.memo[t] = s.normed([t])[0].cuda()
        return s.memo[t]
    def chat(s):
        """a closed chat's buffers and recorded graphs are used again: recording costs a new chat some 10 ms"""
        c = s.free.pop() if s.free else GChat(s); c.len = 0; c.at = -1; c.last = None; return c
    def warm(s, n=1):
        """makes n chats and records their graphs, so that no request pays for it"""
        L = [s.chat() for _ in range(n)]
        for c in L: c.begin([1000, 1001], torch.zeros(1, 4, C, device="cuda"), 0); c.propose(2); c.close()
    def measure(s, n=20):
        """(ms per round that does not depend on the number of guesses, ms per guess): taking over 2 new states, then guessing; the wait for the result is included"""
        c = s.chat(); x = torch.randn(300, 4, C, device="cuda"); c.begin(list(range(1000, 1301)), x); top = s.block if s.mode == "block" else 8; r = {}
        for k in (1, top):
            t = []
            for _ in range(n): nv.sync(); a = time.perf_counter(); c.feed([5, 6], x[:2]); c.propose(k); t.append(1e3 * (time.perf_counter() - a))
            r[k] = sorted(t)[n // 2]
        c.close(); d = (r[top] - r[1]) / (top - 1); return (max(0., r[1] - d), max(0., d))


class GChat:
    def __init__(s, h):
        z = lambda *n, t=torch.float32: torch.zeros(*n, dtype=t, device="cuda"); s.one_by_one = h.mode == "ar"; s.h, s.B = h, h.block if h.mode == "block" else 1; B = s.B; s.len = s.n = 0; s.at = -1; s.last = None; s.g = {}; s.ctl = z(8, t=torch.int32); s.taps = z(8, 4, C); s.mixed = z(h.nl + 1, 8, C); s.cy = z(8, 2048)
        s.K, s.V = ([z(8, l["window"], 128, t=torch.half) for l in h.L] for _ in range(2)); s.OK, s.OV = ([z(SLOTS, 8, 128) for _ in h.L] for _ in range(2)); s.emb, s.inp, s.x, s.nx = z(C), z(C), z(B, C), z(B, C); s.y, s.Q, s.Z, s.o, s.gu, s.d = z(B, 5120), z(B, 24, 128), z(B, 3072), z(2, B, C), z(B, 18432), z(4, B, C); s.hy, s.lg = z(B, C), z(B, h.rows)
        s.tok, s.prob, s.next = z(SLOTS, t=torch.int32), z(SLOTS), z(1, t=torch.int32); s.mask = z(6252, t=torch.int32); s.c1 = [z(8, t=torch.int32) for _ in h.L]
    def close(s): s.h.free.append(s)
    def vram(s): return sum(b.nbytes for b in (*s.K, *s.V))
    def mat(s, g, B, W, rows, x, y, total=C, cols=C, up=None, stride=None): g.add(s.h.fn("mat4", B, cols), (rows // 64, total // cols, 1), (128, 1, 1), [W[0], W[1], s.h.lev, x, up if up is not None else nv.i64(0), y, total, stride or total])
    def graph_ctx(s, g):
        h = s.h; b1 = (256, 1, 1); g.add(h.fn("mix", 8), (8, h.nl + 1, 1), b1, [s.taps, h.tn, h.fuse, h.mn, s.mixed, s.ctl])
        for i, l in enumerate(h.L): s.mat(g, 8, l["ctx"], 2048, s.mixed[i], s.cy); g.add(h.fn("ctxput", 8), (8, 1, 1), b1, [s.cy, l["k_norm_ctx"], s.K[i], s.V[i], s.c1[i]])
        return g.done()
    def graph_pass(s, g, later):
        h, B = s.h, s.B; b1 = (256, 1, 1); p, v = h.plan, h.v; nil = nv.i64(0); f = lambda n: h.fn(n, B)
        if later: g.add(f("embed_row"), (1, 1, 1), b1, [h.E, s.tok, s.emb, s.ctl]); g.add(f("advance"), (1, 1, 1), (1, 1, 1), [s.ctl]); [g.add(f("advance"), (1, 1, 1), (1, 1, 1), [c]) for c in s.c1]
        state = s.nx if p.rec_normed else s.x; add = (v["step_bias"] if p.bias_later else nil) if later else (h.maskv if h.mode == "block" else nil); g.add(f("start"), (B, 1, 1), b1, [s.emb, s.inp, v["gate_tgt"], add, state, v["rec_norm"], v["gate_rec"], s.x, int(later), int(p.tgt_later), v["step_bias"] if p.bias_first and not later else nil])
        g.add(f("gather"), (B, 1, 1), b1, [s.x, s.d, 0, h.L[0]["input_layernorm"], s.nx])
        for i, l in enumerate(h.L):
            s.mat(g, B, l["qkv"], 5120, s.nx, s.y); g.add(f("own"), (B, 5, 1), b1, [s.y, l["q_norm"], l["k_norm"], s.Q, s.OK[i], s.OV[i], s.ctl]); g.add(f("attn"), (B, 24, 1), b1, [s.Q, s.K[i], s.V[i], s.OK[i], s.OV[i], s.Z, l["window"], int(h.causal), s.c1[i]]); s.mat(g, B, l["o"], C, s.Z, s.o, 3072, 1536)
            g.add(f("gather"), (B, 1, 1), b1, [s.x, s.o, 2, l["post_attention_layernorm"], s.nx]); s.mat(g, B, l["gu"], 18432, s.nx, s.gu); s.mat(g, B, l["dn"], C, s.gu, s.d, 9216, C, s.gu.view(-1)[9216:], 18432)
            g.add(f("gather"), (B, 1, 1), b1, [s.x, s.d, 4, h.L[i + 1]["input_layernorm"] if i + 1 < h.nl else v["norm"], s.nx])
        g.add(f("rot"), (B, 1, 1), b1, [s.nx, h.sign, h.O, s.hy]); s.mat(g, B, h.head, h.rows, s.hy, s.lg); g.add(f("choose"), (B, 1, 1), b1, [s.lg, h.rows, h.S, s.tok, s.prob, h.gids, s.next, s.mask, s.ctl]); return g.done()
    def run(s, name, make):
        if name not in s.g: s.g[name] = make(nv.Graph())
        s.g[name].launch()
    def begin(s, tokens, hidden=None, at=None):
        """hidden: states of the tokens at, at + 1, ...; at = None: they end with the last token"""
        s.len = len(tokens); s.last = tokens[-1]; (s.add(hidden, s.len - len(hidden) if at is None else at) if hidden is not None and len(hidden) else None)
    def feed(s, tokens, hidden=None, at=None):
        """at = None: hidden starts with the token that was newest before"""
        if hidden is not None and len(hidden): s.add(hidden, s.len - 1 if at is None else at)
        s.len += len(tokens); s.last = tokens[-1] if len(tokens) else s.last
    def set(s, at, n, masked=0):
        """control blocks: one for the pass, one per layer (ring size differs). Written by the CPU, ordered with the launches"""
        s.at = at; v = torch.tensor([[at, n, s.first, 0, c.shape[1], 0, 0, 0] for c in s.K] + [[at, n, s.first, 0, 1, 0, 0, masked]], dtype=torch.int32, pin_memory=True); [c.copy_(v[i], non_blocking=True) for i, c in enumerate(s.c1)]; s.ctl.copy_(v[-1], non_blocking=True); s.keep = v
    def allow(s, g): g is not None and s.mask.copy_(torch.from_numpy(g.mask_after().view('int32')))
    @torch.no_grad()
    def add(s, taps, at):
        cut = max(0, len(taps) - s.h.room); taps, at = taps[cut:], at + cut                                                # older ones are out of every window
        if s.at < 0 or at != s.at + 1: s.first = at                                                                      # nothing known before, or a gap
        for i in range(0, len(taps), 8): x = taps[i:i + 8]; n = len(x); s.taps[:n].copy_(x); s.set(at + i + n - 1, n); s.run("ctx", s.graph_ctx)
        s.inp.copy_(s.mixed[-1, n - 1])
    @torch.no_grad()
    def propose(s, k, guide=None, go=None):
        """go(probabilities so far) -> make one more? Asked after every guess (ar helpers); without it all k are made at once"""
        if s.at < 0 or s.at != s.len - 2: return [], []
        k = min(k, s.B if s.h.mode == "block" else SLOTS); g = guide.copy() if guide is not None else None; got = []; s.set(s.at, 0, g is not None); s.allow(g); s.emb.copy_(s.h.token(s.last)); s.run("first", lambda g: s.graph_pass(g, False))
        n = 1 if s.h.mode == "ar" else k
        while n < k and (go is None or go(s.prob[:n].tolist())):
            if g is not None:
                t = int(s.h.ids[int(s.tok[n - 1])])
                if float(s.prob[n - 1]) <= 0 or t in ENDS: break
                g.consume([t]); s.allow(g)
            s.run("later", lambda x: s.graph_pass(x, True)); n += 1
        k = n
        r = torch.cat([s.tok[:k].double(), s.prob[:k].double()]).tolist(); n = next((i for i, p in enumerate(r[k:]) if p <= 0), k); return [int(s.h.ids[int(t)]) for t in r[:n]], r[k:k + n]


def _more(s, k, guide=None):
    """GChat.guesses: a generator that makes ONE guess each time it is asked, (token, probability), at most k; it ends where propose() would end. Between two guesses other chats may guess (each has its own places and graphs), but this chat must not be fed.
    One after the other only (mode ar)"""
    assert s.h.mode == "ar"
    if s.at < 0 or s.at != s.len - 2: return
    g = guide.copy() if guide is not None else None
    s.set(s.at, 0, g is not None); s.allow(g); s.emb.copy_(s.h.token(s.last)); s.run("first", lambda x: s.graph_pass(x, False))
    for n in range(min(k, SLOTS)):
        if n: s.allow(g); s.run("later", lambda x: s.graph_pass(x, True))
        j, p = torch.stack([s.tok[n].double(), s.prob[n].double()]).tolist()
        if p <= 0: return
        t = int(s.h.ids[int(j)]); yield t, p
        if g is not None:
            if t in ENDS: return
            g.consume([t])
GChat.guesses = torch.no_grad()(_more)


class Shared:
    """the first guess of up to B chats of one helper in one pass (csrc/draft_share.cu). The table says where every chat's own things lie and is written by the CPU before the launch, so that the recorded graph stays valid whichever chats come. The chats are only read"""
    def __init__(s, h, B):
        assert h.mode == "ar"; z = lambda *n, t=torch.float32: torch.zeros(*n, dtype=t, device="cuda"); s.h, s.B = h, B; n = 4 * B + 2 * B * h.nl; s.tab = z(n, t=torch.int64); s.host = torch.zeros(n, dtype=torch.int64, pin_memory=True); s.w = s.host.numpy(); s.x, s.nx, s.hy = (z(B, C) for _ in range(3)); s.out = z(2 * B, t=torch.int32)
        s.y, s.Z, s.o, s.gu, s.d, s.lg = z(B, 5120), z(B, 3072), z(2, B, C), z(B, 18432), z(4, B, C), z(B, h.rows); M = {c: nv.Module("csrc/draft_share.cu", D=dict(B=B, COLS=c)) for c in (C, 1536)}; g = nv.Graph(); b1 = (256, 1, 1); p, v = h.plan, h.v; nil = nv.i64(0); f = M[C].fn; s.mods = M; at = lambda i: s.tab[i:]
        def mat(W, rows, x, y, total=C, cols=C, up=None, stride=None): g.add(M[cols].fn("mat4"), (rows // 64, total // cols, 1), (128, 1, 1), [W[0], W[1], h.lev, x, up if up is not None else nil, y, total, stride or total])
        g.add(f("front"), (B, 1, 1), b1, [s.tab, v["gate_tgt"], v["step_bias"] if p.bias_first else nil, h.L[0]["input_layernorm"], s.x, s.nx])
        for i, l in enumerate(h.L):
            mat(l["qkv"], 5120, s.nx, s.y); g.add(f("look"), (B, 24, 1), b1, [s.y, l["q_norm"], l["k_norm"], at(4 * B + 2 * B * i), s.Z, l["window"], s.tab]); mat(l["o"], C, s.Z, s.o, 3072, 1536); g.add(f("gather"), (B, 1, 1), b1, [s.x, s.o, 2, l["post_attention_layernorm"], s.nx])
            mat(l["gu"], 18432, s.nx, s.gu); mat(l["dn"], C, s.gu, s.d, 9216, C, s.gu.view(-1)[9216:], 18432); g.add(f("gather"), (B, 1, 1), b1, [s.x, s.d, 4, h.L[i + 1]["input_layernorm"] if i + 1 < h.nl else v["norm"], s.nx])
        g.add(f("rot"), (B, 1, 1), b1, [s.nx, h.sign, h.O, s.hy]); mat(h.head, h.rows, s.hy, s.lg); g.add(f("pick"), (B, 1, 1), b1, [s.lg, h.rows, h.S, s.out, s.tab]); s.g = g.done()
    def fill(s, chats):
        """the table: per slot embedding, mixed state, place | oldest place << 32, in use; then per layer and slot the rings K, V"""
        B, w = s.B, s.w; w[:4 * B] = 0; s.keep = [s.h.token(c.last) for c in chats]                # kept until the next pass: a word outside the shortlist has its embedding in memo, which forgets
        for b, (c, e) in enumerate(zip(chats, s.keep)):
            if not hasattr(c, "ptr"): c.ptr = [(k.data_ptr(), v.data_ptr()) for k, v in zip(c.K, c.V)], c.inp.data_ptr()
            w[4 * b:4 * b + 4] = e.data_ptr(), c.ptr[1], c.at | c.first << 32, 1
            for i, kv in enumerate(c.ptr[0]): j = 4 * B + 2 * (B * i + b); w[j:j + 2] = kv
    def go(s, chats):
        s.fill(chats); s.tab.copy_(s.host, non_blocking=True); s.g.launch(); r = s.out.cpu().numpy(); n = len(chats); return list(zip(r[:n].tolist(), r[s.B:s.B + n].view("f4").tolist()))      # waits here, so the host's table is free again
@torch.no_grad()
def _all(s, chats):
    """GHelper.guess_all: exactly ONE guess for every chat (different chats of this helper, at most 8, no grammar, mode ar), all in one pass -> [(token, probability) or None where propose() returns nothing]. The same first guess as propose(1) of each chat alone up to rounding:
    2 to 4 chats compute as one does, with 5 to 8 the inputs of the matrices are fp16. The chats are not changed"""
    assert len(chats) <= 8 and s.mode == "ar" and len({id(c) for c in chats}) == len(chats) and all(c.h is s for c in chats); out = [None] * len(chats); on = [i for i, c in enumerate(chats) if c.at >= 0 and c.at == c.len - 2]
    if len(on) == 1: t, p = chats[on[0]].propose(1); out[on[0]] = (t[0], p[0]) if t else None
    if len(on) > 1:
        for i, (j, p) in zip(on, s.shared(len(on)).go([chats[i] for i in on])): out[i] = (int(s.ids[j]), p) if p > 0 else None
    return out
def _shared(s, n):
    """the recorded pass for n chats; made at its first use. A server calls this before its first chat for 2, 4 and 8, so that no request pays for it"""
    B = next(b for b in SHARE if b >= n); m = s.__dict__.setdefault("passes", {})
    if B not in m: m[B] = Shared(s, B)
    return m[B]
SHARE = (2, 4, 8); GHelper.guess_all, GHelper.shared = _all, _shared


def load(path, room=1024, raw=None):
    """raw: the open weights file of the model that is helped (its embedding and output layer are used); None = the original file in its usual place"""
    from .loader import Raw
    raw = raw or Raw(); f = open(path, "rb").read(8)
    if f == b"FERMSPC1": net = DR.neutrino2_draft(path, raw.sidefile["nf"][4]); P = {n.replace("layers.", "L.").replace("self_attn.", "").replace("mlp.", "").removesuffix(".weight"): t for n, t in DR.read_file(path)[1].items() if isinstance(t, tuple)}
    else: z = torch.load(path, map_location="cpu", weights_only=True); c = dict(z["cfg"]); c["plan"] = DR.Plan(**c["plan"]); net = DR.Net(**c); net.load_state_dict(z["net"]); P = None
    return GHelper(net, raw, P, room)
