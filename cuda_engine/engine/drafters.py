"""drafters.py : small neural helpers that guess Neutrino-2's next tokens from its own hidden states. Part of / attached to Neutrino-2 (its licence covers them); never to be used for another model.
Two helpers with the same body (class Net):
  mode "ar"     Neutrino-2-Draft, Fermion's published helper file (magic FERMSPC1): one token after the other
  mode "block"  our own (train_drafter.py): all guesses in one pass, in the manner of DFlash (arXiv:2602.06036) and DFlare (arXiv:2606.02091)
Input  taps [n, 4, 2304]: Neutrino-2's hidden state after logical layers 17, 29, 41 (ends of the three loop passes) and the final normed state, for every token read; the embedding of the newest token
Output logits over a shortlist of the vocabulary, by the matching rows of Neutrino-2's own output layer, soft-capped at 30 as there
What is known about Neutrino-2-Draft, and how (its program was not looked at): names, shapes, number format and settings are in the file's header (3 layers, 24 query and 8 key heads of 128, windows 1024 / 8192 / 1024, rope 1e6, tap layers,
  "per_channel" fusion, soft cap). The names dflare_norm, k_proj_ctx / v_proj_ctx point to DFlare: every layer mixes the taps with weights of its own (fuse_ch_weight, 4 mixes x 4 taps x 2304 channels: three layers and the input) and
  reads them through key and value matrices of their own. What the header does not say (which row of the mix is the input, where gate_tgt, gate_rec, step_bias enter) are the fields of `Plan`; the values here are the ones that guess best, measured by
  tests/test_drafter.py on practice answers.
Numbers: 4-bit codes, low half of the byte first, 16 levels of docs/FORMAT.md ("nf"), one fp16 size per 128 columns; other tensors bf16 or fp32."""
import json, struct, zlib
from dataclasses import dataclass, asdict
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
D, H, KV, HD = 2304, 24, 8, 128
WINDOWS, THETA, TAPS, CAP = (1024, 8192, 1024), 1e6, (17, 29, 41, 48), 30.


@dataclass
class Plan:
    """the open questions about Neutrino-2-Draft"""
    input_row: int = 3          # row of fuse_ch_weight that makes the input mix; the layers take the others in order
    tgt_later: bool = False     # the input mix is added at later steps too
    bias_first: bool = True     # step_bias is added at the first step
    bias_later: bool = True     # ... and at later steps
    rec_normed: bool = False    # the state handed to the next step is taken after the last norm
    own_past: bool = True       # a step also sees the helper's own keys of the earlier guesses of this block


def rms(x, w, eps=1e-6): y = x.float(); return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)
def rope(pos, dim=HD, theta=THETA): f = theta**(-torch.arange(0, dim, 2, device=pos.device).float() / dim); a = pos.float()[..., None] * f; return a.cos(), a.sin()
def turn(x, cs):
    """x [..., n, 128], cs of [n]: rotary positions, halves layout"""
    c, s = (torch.cat([v, v], -1).to(x.dtype) for v in cs); a, b = x.chunk(2, -1); return x * c + torch.cat([-b, a], -1) * s


class Net(nn.Module):
    """the body. Parameters carry the names of the file. mask_emb exists only in mode "block" """
    def __init__(s, layers=3, mlp=9216, windows=WINDOWS, mode="ar", plan=None, causal=True, block=8, dtype=torch.float32, device="cpu"):
        super().__init__(); s.cfg = dict(layers=layers, mlp=mlp, windows=list(windows), mode=mode, plan=asdict(plan or Plan()), causal=causal, block=block); s.plan = plan or Plan(); s.nl, s.mode, s.causal, s.block, s.windows = layers, mode, causal, block, windows
        k = dict(dtype=dtype, device=device); one = lambda n=D: nn.Parameter(torch.ones(n, **k)); lin = lambda a, b: nn.Parameter(torch.randn(b, a, **k) * .02)
        s.fuse_ch_weight = nn.Parameter(torch.full((layers + 1, 4, D), .25, **k)); s.gate_tgt = nn.Parameter(torch.full((D,), .2, **k)); s.gate_rec = nn.Parameter(torch.full((D,), .2, **k)); s.step_bias = nn.Parameter(torch.zeros(D, **k))
        for n in ("input_dflare_norm", "norm", "rec_norm"): setattr(s, n, one())
        s.tap_norms = nn.ParameterList([one() for _ in range(4)]); s.L = nn.ModuleList()
        for _ in range(layers):
            l = nn.Module(); l.dflare_norm, l.input_layernorm, l.post_attention_layernorm = one(), one(), one(); l.q_norm, l.k_norm, l.k_norm_ctx = one(HD), one(HD), one(HD)
            l.q_proj, l.o_proj = lin(D, H * HD), lin(H * HD, D); l.k_proj, l.v_proj, l.k_proj_ctx, l.v_proj_ctx = (lin(D, KV * HD) for _ in range(4)); l.gate_proj, l.up_proj, l.down_proj = lin(D, mlp), lin(D, mlp), lin(mlp, D); s.L.append(l)
        if mode == "block": s.mask_emb = nn.Parameter(torch.zeros(block, D, **k))
    def rows(s): r = s.plan.input_row % (s.nl + 1); return r, [i for i in range(s.nl + 1) if i != r]
    def taps(s, t): return torch.stack([rms(t[:, i], s.tap_norms[i]) for i in range(4)], 1)                             # [n, 4, D], each brought to the same size
    def mix(s, t, row): return (t * s.fuse_ch_weight[row].to(t.dtype)).sum(1)
    def context(s, t, pos):
        """taps (after taps()) [n, 4, D] at places pos -> per layer keys and values [8, n, 128]; and the input mix [n, D]"""
        inp, lay = s.rows(); cs = rope(pos); out = []
        for l, r in zip(s.L, lay): c = rms(s.mix(t, r), l.dflare_norm); out.append((turn(rms((c @ l.k_proj_ctx.T).view(-1, KV, HD), l.k_norm_ctx).transpose(0, 1), cs), (c @ l.v_proj_ctx.T).view(-1, KV, HD).transpose(0, 1)))
        return out, rms(s.mix(t, inp), s.input_dflare_norm)
    def layer(s, i, x, pos, ctx, mask, past, causal=True):
        """x [A, B, D] at places pos [A, B]; ctx = (k, v) [8, n, 128]; mask [A, n] = context a block may see (a bool); past = list of the layer's own (k, v) [A, 8, b, 128]"""
        l = s.L[i]; A, Bk = x.shape[:2]; y = rms(x, l.input_layernorm); cs = tuple(v[:, None] for v in rope(pos)); q = turn(rms((y @ l.q_proj.T).view(A, Bk, H, HD), l.q_norm).transpose(1, 2), cs)
        k = turn(rms((y @ l.k_proj.T).view(A, Bk, KV, HD), l.k_norm).transpose(1, 2), cs); v = (y @ l.v_proj.T).view(A, Bk, KV, HD).transpose(1, 2); past.append((k, v)); K, V = (torch.cat([p[j] for p in past], 2) for j in (0, 1)); b = K.shape[2]
        q = q.view(A, KV, H // KV, Bk, HD); a = torch.einsum("agrbd,gnd->agrbn", q, ctx[0]) / HD**.5; o = torch.einsum("agrbd,agnd->agrbn", q, K) / HD**.5; a = a.masked_fill(~mask[:, None, None, None], float("-inf"))
        if causal and Bk > 1: o = o.masked_fill(torch.ones(Bk, b, dtype=torch.bool, device=x.device).triu(b - Bk + 1), float("-inf"))
        w = torch.cat([a, o], -1).float().softmax(-1).to(x.dtype); n = a.shape[-1]; z = torch.einsum("agrbn,gnd->agrbd", w[..., :n], ctx[1]) + torch.einsum("agrbn,agnd->agrbd", w[..., n:], V)
        x = x + z.reshape(A, H, Bk, HD).transpose(1, 2).reshape(A, Bk, H * HD) @ l.o_proj.T; y = rms(x, l.post_attention_layernorm); return x + (F.silu(y @ l.gate_proj.T) * (y @ l.up_proj.T)) @ l.down_proj.T
    def masks(s, at, n, first=0):
        """at [A]: place of the newest token with known states; context places first..first+n-1 -> per layer bool [A, n]: known, and inside the layer's window (counted from the first guess)"""
        d = at[:, None] - torch.arange(first, first + n, device=at.device)[None]; return [(d >= 0) & (d < w) for w in s.windows]
    def first(s, emb, mixed): x = emb + s.gate_tgt * mixed; return x + s.step_bias if s.plan.bias_first else x
    def later(s, emb, state, mixed):
        x = emb + s.gate_rec * rms(state, s.rec_norm)
        if s.plan.tgt_later: x = x + s.gate_tgt * mixed
        return x + s.step_bias if s.plan.bias_later else x
    def run(s, ctx, inp, at, emb, head, embed, steps, first=0, pick=None):
        """guesses for many places at once. at [A]: newest place with known states; emb [A, D]: embedding of the token after it. head(h) -> logits over the shortlist; embed(i) -> embeddings of shortlist entries.
        pick(j, logits [A, S]) -> chosen entries [A], in place of the best ones (mode ar). -> logits [A, steps, S]"""
        M = s.masks(at, ctx[0][0].shape[1], first)
        if s.mode == "block":
            x = torch.cat([s.first(emb, inp)[:, None], (s.mask_emb[1:steps] + (s.gate_tgt * inp)[:, None])], 1) if steps > 1 else s.first(emb, inp)[:, None]; pos = at[:, None] + 1 + torch.arange(steps, device=at.device)[None]
            for i in range(s.nl): x = s.layer(i, x, pos, ctx[i], M[i], [], s.causal)
            return head(rms(x, s.norm))
        past = [[] for _ in s.L]; out = []; x = s.first(emb, inp)
        for j in range(steps):
            y = x[:, None]
            for i in range(s.nl): y = s.layer(i, y, at[:, None] + 1 + j, ctx[i], M[i], past[i] if s.plan.own_past else [])
            h = y[:, 0]; n = rms(h, s.norm); out.append(head(n)); x = s.later(embed(pick(j, out[-1]) if pick else out[-1].argmax(-1)), n if s.plan.rec_normed else h, inp)
        return torch.stack(out, 1)


def read_file(path):
    """Neutrino-2-Draft file -> (settings, {name: tensor}): 4-bit tensors as (codes uint8, sizes fp16)"""
    b = Path(path).read_bytes(); assert b[:8] == b"FERMSPC1", "not a helper file"; n = struct.unpack("<I", b[8:12])[0]; h = json.loads(zlib.decompress(b[44:44 + n])); p = 44 + n; T = {}
    for e in h["entries"]:
        m, z = e["meta"], bytearray(b[p:p + e["size"]]); p += e["size"]
        if m["scheme"] == "nf4_g128": q = m["q_len"]; T[e["name"]] = (torch.frombuffer(z, dtype=torch.uint8)[:q].view(m["shape"][0], -1), torch.frombuffer(bytearray(z[q:]), dtype=torch.half).view(m["sc_shape"]))
        else: T[e["name"]] = torch.frombuffer(z, dtype=dict(bf16=torch.bfloat16, fp32=torch.float32)[m["scheme"]]).view(m["shape"])
    assert p == len(b); return h["config"], T
def unpack(t, levels): q, s = t; return levels[torch.stack([q & 15, q >> 4], 2).flatten(1).long()] * s.float().repeat_interleave(128, 1)
def neutrino2_draft(path, levels, plan=None, mode="ar", dtype=torch.float32, device="cpu", **k):
    """the file as a Net. mode="block": the same weights as a starting point for our own helper. levels: the 16 values of a 4-bit code (Raw().sidefile["nf"][4])"""
    c, T = read_file(path); assert (c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["target_layer_ids"], c["rope_theta"]) == (D, H, KV, HD, list(TAPS), THETA), c
    net = Net(c["num_hidden_layers"], c["intermediate_size"], tuple(c["layer_windows"]), mode, plan, dtype=dtype, device=device, **k); P = dict(net.named_parameters()); done = set()
    for n, t in T.items():
        if n.startswith("conf_head."): continue                                                                         # says when to stop guessing; three of its inputs are not documented, so it is not used
        m = n.replace("layers.", "L.").replace("self_attn.", "").replace("mlp.", "").removesuffix(".weight"); x = unpack(t, levels) if isinstance(t, tuple) else t.float(); assert P[m].shape == x.shape, n; P[m].data.copy_(x); done.add(m)
    left = set(P) - done - {"mask_emb"}; assert not left, left
    if mode == "block": net.mask_emb.data[:] = net.step_bias.data
    return net


class Tables:
    """rows of Neutrino-2's own embedding and output layer for a shortlist. ids: rising token numbers; default = the 32,768 tokens the weights file keeps at 4 bits in the output layer, and all special tokens"""
    def __init__(s, raw, ids=None, device="cuda", dtype=torch.half):
        s.raw = raw; s.ids = torch.as_tensor(ids if ids is not None else tier4(raw)).long(); s.dev, s.dt = device, dtype; w = raw.side("embed_tokens.embed_norm.weight"); s.norm = w.cpu(); s.head_w = torch.cat([raw.vocab_rows("head", i).to(dtype) for i in s.ids.split(4096)]).to(device)
        s.embed_w = torch.cat([s.normed(i) for i in s.ids.split(4096)]).to(device); s.gpu_ids = s.ids.to(device); s.back = torch.full((200058,), -1); s.back[s.ids] = torch.arange(len(s.ids)); s.memo = {}
    def normed(s, ids): return rms(s.raw.vocab_rows("embed", ids).cpu().float(), s.norm).to(s.dt)
    def head(s, h): return torch.tanh((h.to(s.head_w.dtype) @ s.head_w.T).float() / CAP) * CAP
    def embed(s, i): return s.embed_w[i]
    def token(s, t):
        """embedding [1, D] of any token: from the shortlist, else unpacked on the CPU and remembered"""
        j = int(s.back[t])
        if j >= 0: return s.embed_w[j:j + 1]
        if t not in s.memo:
            if len(s.memo) >= 4096: del s.memo[next(iter(s.memo))]                          # oldest out: at most 19 MB in fp16
            s.memo[t] = s.normed([t]).to(s.dev)
        return s.memo[t]
def tier4(raw, which="head"): b = raw.native(which, "vocab_v51")[:50000]; t = ((b[:, None] >> torch.tensor([0, 2, 4, 6])) & 3).flatten(); return torch.cat([(t == 0).nonzero().flatten(), torch.arange(200000, 200058)])


class Helper:
    """a loaded helper; chat() -> one chat's memory (what speculator.DraftGuesser needs)"""
    def __init__(s, net, tab, room=8192): s.net, s.tab, s.room = net.eval(), tab, room
    def chat(s): return Chat(s)
class Chat:
    """keys and values of the known states of one chat; begin / feed add places, propose guesses. Places without states (prompt after a cache hit) are simply missing: the helper then sees less"""
    def __init__(s, h): s.h = h; s.n = s.len = 0; s.pos0 = 0; s.last = None; s.kv = None
    def begin(s, tokens, hidden=None, at=None): s.len = len(tokens); s.last = tokens[-1]; (s.add(hidden, s.len - len(hidden) if at is None else at) if hidden is not None and len(hidden) else None)
    @torch.no_grad()
    def add(s, taps, at):
        cut = max(0, len(taps) - s.h.room); taps, at = taps[cut:], at + cut
        net = s.h.net; p = net.norm; t = net.taps(taps.to(p.device, p.dtype)); pos = torch.arange(at, at + len(t), device=p.device)
        if s.n and at != s.pos0 + s.n: s.n = 0; s.kv = None                                                             # a gap: start again
        c, m = net.context(t, pos); s.mix = m[-1:]
        if s.kv is None: s.pos0 = at; s.kv = [[torch.empty(KV, 2 * s.h.room, HD, device=p.device, dtype=p.dtype) for _ in range(2)] for _ in c]; s.n = 0
        if s.n + len(t) > 2 * s.h.room:                                                                                 # keep the newest `room` places
            k = min(s.n, s.h.room - len(t)); [b[:, :k].copy_(b[:, s.n - k:s.n].clone()) for l in s.kv for b in l]; s.pos0 += s.n - k; s.n = k
        for l, (k, v) in zip(s.kv, c): l[0][:, s.n:s.n + len(t)] = k; l[1][:, s.n:s.n + len(t)] = v
        s.n += len(t)
    def feed(s, tokens, hidden=None, at=None):
        """hidden: states of the token that was newest before and of the right guesses"""
        if hidden is not None and len(hidden): s.add(hidden, max(0, s.len - 1) if at is None else at)
        s.len += len(tokens); s.last = tokens[-1] if len(tokens) else s.last
    @torch.no_grad()
    def propose(s, k, guide=None):
        """guide (grammar.Guide): every guess is the best one the grammar allows after the guesses before it"""
        if not s.n or s.pos0 + s.n != s.len - 1: return [], []                                                          # the newest known state must be the one before the newest token
        net, tab = s.h.net, s.h.tab; k = min(k, net.block) if net.mode == "block" else k; at = torch.tensor([s.len - 2], device=net.norm.device); ctx = [(a[:, :s.n], b[:, :s.n]) for a, b in s.kv]; got, pr = [], []
        def allowed(j, x):
            m = torch.as_tensor(guide.mask_after(got)).to(torch.int64); ok = ((m[tab.ids >> 5] >> (tab.ids & 31)) & 1).bool().to(x.device); y = x[0].masked_fill(~ok, float("-inf")); i = y.argmax(); got.append(int(tab.ids[int(i)])); pr.append(float(y.softmax(-1)[i]) if bool(ok.any()) else 0.); return i[None]
        x = net.run(ctx, s.mix, at, tab.token(s.last).to(net.norm.dtype), tab.head, lambda i: tab.embed(i).to(net.norm.dtype), k, s.pos0, allowed if guide else None)[0]
        if guide:
            if net.mode == "block": [allowed(j, x[j:j + 1]) for j in range(len(x))]
            n = next((i for i, p in enumerate(pr) if p == 0.), len(pr)); return got[:n], pr[:n]
        p, i = x.softmax(-1).max(-1); r = torch.cat([tab.gpu_ids[i].double(), p.double()]).tolist(); return [int(v) for v in r[:k]], r[k:]

def load(path, engine=None, device="cuda", dtype=torch.half):
    """a helper file or a checkpoint of train_drafter.py -> Helper"""
    from .loader import Raw
    raw = Raw(); f = open(path, "rb").read(8)
    if f == b"FERMSPC1": net = neutrino2_draft(path, raw.sidefile["nf"][4], dtype=dtype, device=device); ids = None
    else: z = torch.load(path, map_location="cpu", weights_only=True); c = dict(z["cfg"]); c["plan"] = Plan(**c["plan"]); net = Net(dtype=dtype, device=device, **c); net.load_state_dict(z["net"]); ids = z["ids"]
    return Helper(net, Tables(raw, ids, device, dtype))
