"""dense.py : everything of Neutrino-2 except the experts and the attention itself. (interface first; implementation below)

HOW A LOGICAL LAYER j IS SPLIT INTO LAUNCHES (ours: 2 for m <= 16; kv and moe have their own)
  dense.add_in(g, j, m)    in:  dense.moe [m,2304] fp32 = output of moe for layer j-1 (nothing at j = 0: call dense.add_embed(g, m) first)
                           does: convolution after the MLP of layer j-1 + residual, attention residual over the block states, message gates (passes 2, 3), RMS norms,
                                 q/k/v/output-gate/relative/sink products on the packed weights, k/v convolutions with their states, clips, norms, log scale
                           out: dense.q [m,24,128]  dense.k [m,8,128]  dense.v [m,8,128]  dense.rel [m,24,16]  dense.sink [m,24]   all fp32, finished (nothing left to scale or clip)
  kv.add_attend(g, j, dense.q, dense.k, dense.v, dense.rel, dense.sink, dense.att, m)
                           out: dense.att [m,24,128] fp32 = softmax((q k^T) / sqrt(128) + rel . proj[distance], sink) v, before the output gate. kv owns proj (side tensor relative_position_bias.proj)
  dense.add_mid(g, j, m)   in:  dense.att. does: gate, output product, low-rank part, convolution after attention, residual, MLP attention residual, MLP message gate, norm
                           out: dense.x [m,2304] fp32, normalised: the input of router and experts
  moe.add(g, j, dense.x, dense.moe, m)
and once a step: dense.add_embed(g, m) at the start (reads dense.ids int32 [m]), dense.add_head(g, m, ...) after layer 47, or, in a launch without the output layer, dense.add_tail(g, m, ...): either one keeps what the next launch needs of layer 47.

WHICH SEQUENCE A TOKEN BELONGS TO. ctl[4] = 0: all tokens are one sequence, in state slot ctl[5], at positions ctl[0], ctl[0]+1, ...  ctl[4] = 1: read the table
dense.tok int32 [2048,4], row i = (state slot, position, index in this step of the first token of the same sequence, 1 = row not used).
Tokens of one sequence stand next to each other. ctl[7] = flags of the output layer: 1 use head.mask, 2 draw (head.how, head.seed) instead of the best token, 4 do not write logits.
MORE THAN 16 TOKENS (m = 17..mmax): the same calls; add_in and add_mid then make 6 and 4 launches, in layers with message gates 9 and 7, add_head gives only the last token, as row 0.
SEVERAL PROMPTS IN ONE LAUNCH (docs/PREFILL_MANY.md): the calls with shared=True, m > 16. The table dense.tok says which rows belong together; dense.last int32 [16] = row of the last token of chat i, -1 = no chat. add_head gives the logits of chat i as row i.
After a step E, F[0], F[1], H18, final hold the embedding, the outputs of layers 17, 29, 41 and the normalised last state.
Convolution states: rings of the last 20 inputs per slot, so a sequence can go back 16 tokens by just using a smaller position; nothing has to be cleared for a new sequence.
"""
import ctypes, math, numpy as np, torch
from types import SimpleNamespace as NS
from cuda.bindings import driver as cu
from .. import nv
from .loader import low_bits
D, V, RING = 2304, 200058, 20
BIG = dict(big_mix=96, big_up=96, big_done=96, big_o=80, prod_int=0, gate_a=0, gate_b=0, gate_c=0)                                      # the same for m > 16, others 168: 96 lets two blocks of 9 warps run on an SM, 80 two of 12 (measured, docs/AUDIT_FIXES.md)
REGS = 128                                                                                            # most registers a thread for m <= 16: 512 threads fill the 65,536 registers of an SM
LAYERS = [j if j < 6 else 6 + (j - 6) % 12 if j < 42 else j - 24 for j in range(48)]                    # logical -> stored layer
def pass_of(j): return (j - 6) // 12 if 6 <= j < 42 else 0

# ---- packing: the file's bits in the order the kernels read them (csrc/dense.cuh "PACKED LAYOUT"); same size, exact ----
def pack_codes(q, sc, bits, cols, br):
    """q uint8 [rows, bytes] as in the file, sc fp16 [rows, cols / g] -> words int32, scales fp16. rows must be a multiple of br"""
    nw, nb, nu, S = cols // 256, len(q) // br, br // 16, []; P = 2 * bits; n = 32 // P; full = n * 4 * bits; W = torch.empty(nb, nw, nu, bits, 32, 4, dtype=torch.int32, device=q.device)
    for a in range(0, nb, 32):
        c = low_bits(q[a * br:(a + 32) * br], bits, cols).long().view(-1, nu, 16, nw, 32, 4, 2); p = (c[..., 0] | c[..., 1] << bits).permute(0, 3, 1, 4, 2, 5).flatten(4); w = torch.zeros(*p.shape[:4], 4 * bits, dtype=torch.long, device=q.device)
        for i in range(full): w[..., i // n] |= p[..., i] << (P * (i % n))
        for i in range(full, 64):
            for k in range(bits): w[..., (i - full) * bits + k] |= ((p[..., i] >> (2 * k)) & 3) << 30
        W[a:a + 32] = torch.where(w >= 1 << 31, w - (1 << 32), w).int().unflatten(-1, (bits, 4)).transpose(3, 4)
    return W.contiguous(), sc.view(nb, nu, 16, nw, -1).permute(0, 3, 1, 4, 2).contiguous()
def unpack_codes(W, bits):
    """back to codes uint8 [rows, cols]: proves that nothing was lost"""
    nb, nw, nu = W.shape[:3]; w = W.transpose(3, 4).flatten(4).long() & 0xFFFFFFFF; P = 2 * bits; n = 32 // P; full = n * 4 * bits
    p = torch.stack([(w[..., i // n] >> (P * (i % n))) & ((1 << P) - 1) if i < full else sum((w[..., (i - full) * bits + k] >> 30) << (2 * k) for k in range(bits)) for i in range(64)], -1)
    c = torch.stack([p & ((1 << bits) - 1), p >> bits], -1).view(nb, nw, nu, 32, 16, 4, 2).permute(0, 2, 4, 1, 3, 5, 6); return c.reshape(nb * nu * 16, nw * 256).to(torch.uint8)
def pack_tail(t):
    """trellis rows uint8 [rows, 4, 144] (r = 8), rows a multiple of 128 -> words int32 [blocks, 9, 16, 32, 4] and the bytes that cross a warp or close a tile, int32 [blocks, 9, 16, 2, 2]"""
    b = t.reshape(-1, 16, 8, 9, 32, 2).permute(0, 3, 1, 4, 2, 5).contiguous(); y = b[..., 1]; pick = torch.tensor([[0, 71] if w == 0 else [32 * w - 1, 36 * w + 71 if w in (2, 4, 6) else 0] for w in range(9)], device=t.device); pick[0, 0] = 71
    e = y.permute(0, 2, 1, 3, 4).flatten(2, 3)[:, :, pick]                                              # [blocks, 16, 9, 2, 8 rows]
    return b.flatten(-2).view(torch.int32), e[..., [0, 2, 1, 3, 4, 6, 5, 7]].permute(0, 2, 1, 3, 4).contiguous().view(torch.int32)
DIGITS, SCALE = 32, {4: 10140.6544, 5: 9914.18291}                             # digits of the prompt products (csrc/prefill.cuh): 33 = 6 byte products, 32 = 5, 22 = 3; SCALE = level_scale of the 4- and 5-bit tables, checked when the weights are loaded
CUT = 512                                                                      # tokens of a prompt launch that pass through the message gates of all three streams together: their working space (55 KB a token) stays in the cache. Only launches of 1,024 and more are cut
def digit_defines(d): return dict(DIGITS=d, **({f"K{b}": f"{k:.9g}f" for b, k in SCALE.items()} if d % 10 == 2 else {}))
def level_scale(lev):
    """levels of a code, rising and symmetric -> scale k for which round(level x k), two signed bytes, comes closest to them all, weighted by how often a normal distribution uses each level"""
    v = lev.double().cpu(); h = v[len(v) // 2:]; edge = (h[1:] + h[:-1]) / 2; c = torch.cat([torch.zeros(1, dtype=torch.double), torch.erf(edge / math.sqrt(2)), torch.ones(1, dtype=torch.double)]); k = torch.linspace(.63, 1, 400001, dtype=torch.double)[:, None] * 32639 / h[-1]
    return float(k[(((torch.round(h * k) / k - h).square() * c.diff()).sum(1)).argmin()])
def mix12(O):
    """o has 3 blocks of 1,024: O3 x H1024 = (O3 x H4 / 2) x H256, so the kernel can use pieces of 256 there too"""
    h = torch.tensor([[1., 1], [1, -1]], device=O.device); return O if len(O) == 9 else torch.kron(O, torch.kron(h, h) / 2)

def lane32(B):
    """[channels][32] of 16 bits -> [256 channels][32 pieces of 16 bytes][lane]: thread i owns channels 8 i .. 8 i + 7 (csrc/dense.cuh, LANE ORDER)"""
    return B.reshape(len(B) // 256, 32, 32, 8).transpose(1, 2).contiguous()
def lane_gate(D, sc):
    """D int8 [64, 4608], scales [64, 72] -> [18 x 256 inputs][2 x 32 rows][16 pieces][lane], [18][2][lane][4]"""
    return D.view(2, 32, 18, 16, 16).permute(2, 0, 3, 1, 4).contiguous(), sc.view(2, 32, 18, 4).permute(2, 0, 1, 3).contiguous()
def struct(names, values):
    """C struct of 8-byte fields (pointers and int64) as a device tensor; the tensors behind the pointers must stay alive elsewhere"""
    f = []
    def put(v): [put(x) for x in v] if isinstance(v, (list, tuple)) else f.append(0 if v is None else v.data_ptr() if torch.is_tensor(v) else int(v))
    put([values[n] for n in names.split()]); return torch.tensor(f, dtype=torch.int64, device="cuda")
GLUE = "tr tu tw tring tout src nsrc msg nmsg aq ln mq Dn Ds F Fs G Gs side S full"; pad = lambda x, n: list(x) + [None] * (n - len(x))

class Dense:
    own = ()                                                                                            # twin(): the output layer reads this launch's struct, not that of the Dense it was made with
    def __init__(s, raw, ctl, slots=1, mmax=16, V=V, layers=range(48), head=True, many=1):
        """raw: loader.Raw. ctl: the shared int32 block [16] on the GPU. slots: sequences whose convolution states are kept. mmax: most tokens in a step. many: most chats that share a launch of more than 16 tokens, at most 16"""
        s.raw, s.ctl, s.slots, s.mmax, s.hold = raw, ctl, slots, mmax, []; s.mma, s.digits = True, DIGITS; z = lambda *n, t=torch.float32: s.keep(torch.zeros(*n, dtype=t, device="cuda")); s.mods, s.host, s.V = {}, {}, V; s.many = next(w for w in (1, 2, 4, 8, 16) if w >= many); s.rows()
        s.ring = {j: NS(k=z(slots, RING, 1024), v=z(slots, RING, 1024), att=z(slots, RING, D), mlp=z(slots, RING, D)) for j in layers}
        s.st = {l: s.load_layer(l) for l in sorted({LAYERS[j] for j in layers})}; s.mq = s.up(raw.side("message_input.query")); s.lay = {j: s.layer_struct(j) for j in layers}
        if head: s.fin = s.final_struct(); s.head = Head(s, raw); s.emb = s.load_embed(raw)
    def rows(s):
        """buffers for the rows of a launch, and the struct that points to them"""
        z = lambda *n, t=torch.float32: s.keep(torch.zeros(*n, dtype=t, device="cuda")); raw, ctl, m = s.raw, s.ctl, s.mmax; s.tok, s.ids, s.last = z(2048, 4, t=torch.int32), z(m, t=torch.int32), z(16, t=torch.int32)
        s.q, s.k, s.v, s.rel, s.sink, s.x, s.moe = z(m, 24, 128), z(m, 8, 128), z(m, 8, 128), z(m, 24, 16), z(m, 24), z(m, D), z(m, D)
        s.room = z(m * 3 * D); s.att, s.gate = (s.room[a * m * 3072:(a + 1) * m * 3072].view(m, 24, 128) for a in (0, 1))      # one piece of memory: prompt reading uses all of it as working space of the gates (csrc/prefill.cuh)
        s.E, s.H6, s.H18, s.cur, s.R = (z(m, D) for _ in range(5)); s.H12 = [z(m, D) for _ in range(3)]; s.F = [z(m, D) for _ in range(2)]; s.final, s.hx = z(m, D), z(m, D); s.bars = z(8, t=torch.int64)
        w = min(m, 16); parts = [z(w, 3, D), z(w, 3, D), z(w, 3, 18, 64), z(w, 3, 72), z(w, 3, 16), z(w, 3, 32), z(w, 32)]
        s.lev = {b: s.up(raw.sidefile["nf"][b].float()) for b in (3, 4, 5)}; assert all(torch.equal(v, -v.flip(0)) for v in s.lev.values()), "level tables must be symmetric (prefill.cuh)"; assert all(f"{level_scale(s.lev[b]):.9g}" == f"{k:.9g}" for b, k in SCALE.items()), "SCALE does not fit these level tables"; s.xr, s.xo, s.part = z(w, 3, D), z(w, 3072), z(w, 536 * 16 * 10); s.sms = nv.ck(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, torch.cuda.current_device()))
        s.bufs = s.keep(struct("q k v rel sink gate att x a b ctl tok l3 l4 l5 final hx xr xo part", dict(xr=s.xr, xo=s.xo, part=s.part, q=s.q, k=s.k, v=s.v, rel=s.rel, sink=s.sink, gate=s.gate, att=s.att, x=s.x, a=parts + [s.bars[0]], b=parts + [s.bars[1]], ctl=ctl, tok=s.tok, l3=s.lev[3], l4=s.lev[4], l5=s.lev[5], final=s.final, hx=s.hx)))
    def final_struct(s): return s.keep(struct(GLUE, s.glue(48, None, [s.raw.side("final_input.query")], [s.raw.side("norm.weight")])))
    def keep(s, t): s.hold.append(t); return t
    def up(s, t): return s.keep(t.contiguous().to("cuda"))
    def vram(s): return sum(t.untyped_storage().nbytes() for t in {t.data_ptr(): t for t in s.hold}.values())
    # ---- weights ----
    def mat(s, l, key):
        p = s.raw.nf(l, key); w, sc = pack_codes(p.q.cuda(), p.sc.cuda(), p.bits, p.shape[1], 64 if key == "o" else 128); sg, O = p.rot
        return [s.keep(w), s.keep(sc), s.up(sg.float()), s.up(mix12(O.float())), s.up(p.A) if p.A is not None else None, s.up(lane32(p.B.T)) if p.B is not None else None, p.bits, p.g]
    def gate_weights(s, name):
        out = []
        for part in ("down_proj", "forget_gate_proj", "message_gate_proj"):
            n = f"{name}.{part}.weight"
            if s.raw.E["side", n].meta["mode"] == "native": raise NotImplementedError(f"{n} is 16-bit in this file")
            q, sc = s.raw.q8(n); assert int(q.max()) < 255; q = (q.short() - 127).to(torch.int8); q, sc = lane_gate(q, sc) if part == "down_proj" else (q.view(72, 32, 4, 16).transpose(1, 2), sc); out += [s.up(q), s.up(sc)]
        return out
    def load_layer(s, l):
        n = f"layers.{l}."; f = lambda x: s.up(s.raw.side(n + x).float()); full = l % 6 == 5; conv = lambda x: f(x).squeeze(1).flip(1).contiguous(); w = NS(full=full, **{k: s.mat(l, k) for k in ("q", "gate", "k", "v", "rel", "o")}); a = "self_attn."
        w.qs, w.rs = f(a + "q_proj.norm.scale"), f(a + "relative_position_bias.norm.scale"); w.kw, w.vw = (s.up(s.raw.side(f"{n}{a}{k}_proj.sconv.static_weight").float().T) if full else s.up(conv(f"{a}{k}_proj.sconv.conv1d.weight")) for k in "kv")
        w.catt, w.cmlp = s.up(conv("post_attention_convolution.conv1d.weight").T), s.up(conv("post_mlp_convolution.conv1d.weight").T); aq = f("attention_input.query") if l else None; w.aq = [None] if not l else list(aq) if full else [aq] * 3; w.mlpq = f("mlp_input.query")
        w.ln = [f(f"{k}_input_layernorm.weight") for k in "qkv"] if full else [f("input_layernorm.weight")] * 3; w.mlpln = f("post_attention_layernorm.weight")
        side = lambda k: s.up(lane32(torch.cat([k, k.new_zeros(32 - len(k), D)]).T.to(torch.bfloat16))); w.side = [side(s.raw.side(n + a + "sink_proj.weight"))] + ([side(s.raw.side(f"{n}{a}{k}_proj.sconv.weight_proj.weight")) for k in "kv"] if full else [])
        w.gates = {k: s.gate_weights(f"{n}{k}_message_gate") for k in ("q", "k", "v", "mlp")} if 6 <= l < 18 else None; return w
    # ---- which buffers a layer reads: block states e, h6, h12 of this pass, h18 ----
    def blocks(s, j): l = LAYERS[j] if j < 48 else 24; return [s.E] * (l > 0) + [s.H6] * (l > 6) + [s.H12[pass_of(j) if j < 42 else 2]] * (l > 12) + [s.H18] * (l > 18)
    def start(s, j): l, p = (LAYERS[j] if j < 48 else 24), pass_of(j); return {0: s.E, 6: s.H6}.get(j, s.H6 if l == 6 else s.H12[p] if l == 12 and 6 <= j < 42 else s.H18 if l == 18 else s.cur)      # the buffer that holds the state on entering layer j
    def glue(s, j, w, aq, ln, mid=False):
        """fields of struct Glue for the launch before (mid=False) or after (mid=True) the attention of layer j; j = 48 is the final norm"""
        l, p = (LAYERS[j] if j < 48 else 24), pass_of(j); msg = [s.H12[p - 1], s.F[p - 1]] if p else []; start = s.start(j); names = ("mlp",) if mid else ("q", "k", "v")
        if mid: tail = dict(tr=None if l % 6 == 0 else start, tu=None, tw=w.catt, tring=s.ring[j].att, tout=s.R); src = s.blocks(j) + [start] * (l % 6 == 0) + [s.R]
        else: prev = j - 1; new = s.F[p - 1] if j in (18, 30) else start; tail = dict(tr=s.R, tu=s.moe if j else None, tw=s.st[LAYERS[prev]].cmlp if j and LAYERS[prev] in s.st else None, tring=s.ring[prev].mlp if j and prev in s.ring else None, tout=new); src = s.blocks(j) + [start]
        if not mid and (tail["tu"] is None or tail["tw"] is None or tail["tring"] is None): tail["tu"] = tail["tout"] = None        # layer 0, or a single layer under test: its input is already in place
        gs = [w.gates[k] for k in names] if p else []; col = lambda i: pad([g[i] for g in gs], 3); S = 1 if mid or j == 48 else 3 if p or w.full else 1
        return dict(tail, src=pad(src, 5), nsrc=len(src), msg=pad(msg, 2), nmsg=len(msg), aq=pad([s.up(x) if x is not None and not x.is_cuda else x for x in aq], 3), ln=pad([s.up(x) if not x.is_cuda else x for x in ln], 3), mq=pad([s.mq[l - 6][3 if mid else i] for i in range(S)], 3) if p else [None] * 3, Dn=col(0), Ds=col(1), F=col(2), Fs=col(3), G=col(4), Gs=col(5), side=[None] * 3 if mid or j == 48 else pad(w.side, 3), S=S, full=int(w.full) if j < 48 else 0)
    def layer_struct(s, j, a=None):
        w = s.st[LAYERS[j]]; r = s.ring[j]; a = a or s.glue(j, w, pad(w.aq, 3), w.ln); b = s.glue(j, w, [w.mlpq], [w.mlpln], True); g = GLUE.split(); names = [f"a_{k}" for k in g] + "q g k v rel qs rs kw vw kr vr".split() + [f"b_{k}" for k in g] + ["o"]
        return s.keep(struct(" ".join(names), {**{f"a_{k}": v for k, v in a.items()}, **{f"b_{k}": v for k, v in b.items()}, **dict(q=w.q, g=w.gate, k=w.k, v=w.v, rel=w.rel, qs=w.qs, rs=w.rs, kw=w.kw, vw=w.vw, kr=r.k, vr=r.v, o=w.o)}))
    def load_embed(s, raw):
        v = raw.vocab("embed"); where = torch.cat([v.tier.long() << 30 | v.rank, 3 << 30 | torch.arange(58)]); sg, O = v.rot; up = lambda t: s.up(t.contiguous())
        return s.keep(struct("w q4 s4 q3 s3 t a p lut l3 l4 sg mix n", dict(w=up(torch.where(where >= 1 << 31, where - (1 << 32), where).int()), q4=up(v.q4), s4=up(v.s4), q3=up(v.q3), s3=up(v.s3), t=up(v.tail), a=up(v.alpha), p=up(v.extra), lut=up(raw.native("lut", "vocab_lut_i8")), l3=s.lev[3], l4=s.lev[4], sg=up(sg.float()), mix=up(O.float()), n=up(raw.side("embed_tokens.embed_norm.weight").float()))))
    def blocks_from(s, T, j, pos, n, only_embedding=False):
        """tests: puts the state before layer j (and, for one layer alone, the residual that layer needs) from saved taps into the buffers"""
        put = lambda b, x: b[:n].copy_(x[pos:pos + n]); h = lambda k: T[k, "h_in"]; put(s.E, h(0))
        if only_embedding: return
        put(s.H6, h(6)); put(s.H18, h(42)); [put(s.H12[p], h(12 + 12 * p)) for p in range(3)]; [put(s.F[p], T[17 + 12 * p, "h_out"]) for p in range(2)]; put(s.cur, h(j))
    # ---- launches ----
    card_draw = False                                                                                 # True: the output layer of a server with --card-draw (Model sets it before any graph is recorded), a module of its own. All other kernels stay the released ones
    def fn(s, name, m, file="fused_dense_fp4.cu", kv=False):
        """kernel `name` for steps of width m. kv: the build for rows that only write keys and values. The kernels of csrc/prefill.cuh are a module of their own: they are launched with fewer threads and need more registers"""
        draw = s.card_draw and name == "head"; big = name.startswith(("big_", "prod_", "ring_", "gate_")); most = 0 if file == "glue.cu" else BIG.get(name, 168) if big else REGS; k = (file, m, big, most, kv, draw)      
        if k not in s.mods: s.mods[k] = nv.Module(f"csrc/{file}", dict(WIDTH=m, PREFILL=int(big), **(digit_defines(s.digits) if big else {}), **(dict(KV_ONLY=1) if kv else {}), **({"CARD_DRAW": 1} if draw else {})), ((f"--maxrregcount={most}",) if most else ()) + ("-fmad=false",) * big)
        f = s.mods[k].fn(name); nv.ck(cu.cuFuncSetAttribute(f.h, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 99 << 10)); return f      # more than 48 KB of shared memory has to be allowed explicitly; 99 KB is the most this card gives
    def resources(s, name, m, file="fused_dense_fp4.cu"):
        """registers a thread, bytes of spilled registers, most threads a block"""
        f = s.fn(name, m, file).h; a = cu.CUfunction_attribute; return [nv.ck(cu.cuFuncGetAttribute(x, f)) for x in (a.CU_FUNC_ATTRIBUTE_NUM_REGS, a.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, a.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)]
    def value(s, t):
        """a struct() tensor as a C struct on the host"""
        k = t.data_ptr(), len(t)
        if k not in s.host: n = len(t); s.host[k] = type("Struct", (ctypes.Structure,), {"_fields_": [("f", ctypes.c_int64 * n)]})((ctypes.c_int64 * n)(*t.tolist()))
        return s.host[k]
    def launch(s, g, f, grid, block, structs, ints, shared, together=False):
        """a launch that gets its structs by value, so that a kernel does not wait for a pointer from memory before it can ask for what it points to (nv.py knows only pointers and numbers).
        together: the blocks wait for each other; the cooperative attribute makes the driver check that they all fit on the card"""
        args = (*(s.value(t) for t in structs), *map(int, ints)), (None,) * len(structs) + (ctypes.c_int,) * len(ints)
        if isinstance(g, nv.Graph):
            p = g._p(f, grid, block, [], shared); p.kernelParams = args; dep = [g.last] if g.last is not None else []; g.last = n = nv.ck(cu.cuGraphAddKernelNode(g.g, dep, len(dep), p)); g.n.append(n)
            if together: v = cu.CUkernelNodeAttrValue(); v.cooperative = 1; nv.ck(cu.cuGraphKernelNodeSetAttribute(n, cu.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE, v))
        elif together: nv.ck(cu.cuLaunchCooperativeKernel(f.h, *grid, *block, shared, nv.stream(), args))
        else: nv.ck(cu.cuLaunchKernel(f.h, *grid, *block, shared, nv.stream(), args, 0))
    def big(s):
        """buffers for more than 16 tokens at once (about 59 KB a token), made on first use"""
        if not hasattr(s, "bg"):
            m = s.mmax; z = lambda *n, t=torch.float32: s.keep(torch.zeros(*n, dtype=t, device="cuda")); pd = z(m * 4096); xo, s.kraw = pd[:m * 3072].view(m, 3072), pd[m * 3072:].view(m, 1024); s.vraw, s.oraw = z(m, 1024), z(max(m, 24), D); xr, so, m8 = z(m, 3, D), z(m, 3, 32), -(-m // 8)
            s.bg = s.keep(struct("xr xo cq co so k v o p dig unit m8 gd gu gn", dict(xr=xr, xo=xo, cq=z(m, 32), co=z(m, 32), so=so, k=s.kraw, v=s.vraw, o=s.oraw, p=[xr, s.room, pd, z(m, 3, 72), z(m, 3, 16), so, None, None], dig=[s.att, xo, s.oraw, xr], unit=z(4, m8, 24, 8), m8=m8, gd=z(3, m8, 384, t=torch.int32), gu=z(3, m8, 8), gn=z(m, 3, 144))))
        return s.bg
    def save(s, g, src, ring, width, m, shared): g.add(s.fn("ring_save", 1), (min(RING, m), s.many if shared else 1, 1), (256, 1, 1), [src, ring, nv.i32(width), s.ctl, s.tok, s.last if shared else nv.i64(0)])
    def small(s, g, j, m, S, mid):
        """attention residual, message gates, norm for S streams of m tokens"""
        w = s.lay[j]; n = (len(w) - 6 * 8 - 6) // 2; glue, q = (w[n + 46:-8] if mid else w[:n]), w[n:n + 8]; b = [s.bufs, s.big()]      # struct Lay: Glue, 5 Mat, 6 pointers, Glue, Mat
        one = lambda name, k, n, a: s.launch(g, s.fn(name, 1), (n, k, 1), (288, 1, 1), [glue, q, *b], [mid, not s.mma, a], 4 * 2448); k = [glue, *b]; cut = CUT if pass_of(j) and s.mma and S > 1 and m >= 2 * CUT else m
        for a in range(0, m, cut):
            n = min(cut, m - a); one("big_mix", 1, n, a)
            if not pass_of(j): return
            if s.mma: s.launch(g, s.fn("gate_a", 1), (-(-n // 32), 18 * S, 1), (128, 1, 1), k, [a], 4 * 6176); s.launch(g, s.fn("gate_b", 1), (-(-n // 8), S, 1), (256, 1, 1), k, [a], 0); s.launch(g, s.fn("gate_c", 1), (-(-n // 64), 18 * S, 1), (256, 1, 1), k, [a], 4 * 3136)
            else: s.launch(g, s.fn("big_down", 1), (-(-S * -(-m // 8) * 36 // 8), 1, 1), (256, 1, 1), k, [], 4 * 256 * 8 * 8); s.launch(g, s.fn("big_up", 1), (-(-m // 8), S, 1), (288, 1, 1), k, [], 4 * 512)
            one("big_done", S, n, a)
    def side_tokens(s, m, n): r = -(-m * n // (s.sms * 32)); return -(-m // max(s.sms * r // n, 1))      # tokens a block of big_side: at most 32 (shared memory), n matrices x blocks just fill the card r times
    def products(s, g, j, m, o):
        a = [s.lay[j], s.bufs, s.big()]; w = s.st[LAYERS[j]]; low = (w.o if o else w.q)[4] is not None      # field A of struct Mat
        if s.mma and (n := low + (0 if o else len(w.side))): t = s.side_tokens(m, n); s.launch(g, s.fn("big_side", 1), (-(-m // t), n, 1), (384 if o else 288, 1, 1), a, [o, t], 4 * t * 384)
        if s.mma and low: s.launch(g, s.fn("prod_low", 1), (9 if o else 12, -(-m // 64), 1), (128, 1, 1), a, [o], 4 * 2048)
        if s.mma: s.launch(g, s.fn("prod_int", 1), (18 if o else 67, -(-m // 64), 1), (256, 1, 1), a, [o], 4 * 16640)
        else: s.launch(g, s.fn("prod_fma", 1), (36 if o else 67, -(-m // 8), 1), (384 if o else 288, 1, 1), a, [o], 4 * (1024 + 1152 * 8))
    def add_in_big(s, g, j, m, shared):
        l = LAYERS[j]; s.small(g, j, m, 3 if pass_of(j) or l % 6 == 5 else 1, 0); s.products(g, j, m, 0); k = 48 if s.mma else 0; s.launch(g, s.fn("big_post", 1), (64 - k if k else 67, -(-m // 4), 1), (128, 1, 1), [s.lay[j], s.bufs, s.big()], [k], 64)
        s.save(g, s.kraw, s.ring[j].k, 1024, m, shared); s.save(g, s.vraw, s.ring[j].v, 1024, m, shared)
        if j and j - 1 in s.ring: s.save(g, s.moe, s.ring[j - 1].mlp, D, m, shared)
    def add_mid_big(s, g, j, m, shared):
        s.launch(g, s.fn("big_o", 1), (m, 1, 1), (384, 1, 1), [s.lay[j][-8:], s.bufs, s.big()], [not s.mma], 4 * 5400); s.products(g, j, m, 1); s.small(g, j, m, 1, 1); s.save(g, s.oraw, s.ring[j].att, D, m, shared)
    # ---- prompt rows that leave out the deepest passes (docs/READ_SKIP.md): from layer `first` on, a launch of the usual rows goes on as two: thin() = rows that only write keys and values, twin() = the rows that are read in full
    def twin(s, ctl, m, first):
        """the launches of layers first..47 for up to m other rows: own ctl, tok, last and buffers, the same weights, convolution states, compiled kernels and output layer"""
        t = object.__new__(Dense); t.__dict__.update({k: v for k, v in vars(s).items() if k not in ("bg", "kraw", "vraw", "oraw")}); t.ctl, t.mmax, t.hold, t.host = ctl, m, [], {}; t.rows(); t.lay = {j: t.layer_struct(j) for j in range(first, 48)}; t.fin = t.final_struct(); t.own = (t.bufs,); return t
    def thin(s, ctl, last, first):
        """layers first..47 for rows of s that only write keys and values, made from their state on entering layer `first`, which stays as it is (rule F of pop_probe/PLAN.md). Own ctl and last; the buffers are those of s"""
        s.big(); t = object.__new__(Dense); t.__dict__.update(vars(s)); t.ctl, t.last, t.first, t.hold, t.host = ctl, last, first, [], {}; t.bufs = t.keep(torch.where(s.bufs == s.ctl.data_ptr(), torch.full_like(s.bufs, ctl.data_ptr()), s.bufs)); t.zero = t.keep(torch.zeros(s.mmax, D, device="cuda")); t.lay = {j: t.thin_struct(j) for j in range(first, 48)}; return t
    def thin_struct(s, j):
        """layer j from the frozen state: streams k and v only. A block that starts inside the skipped layers starts with the frozen state too, so the saved block states behind it are the same buffer"""
        w = s.st[LAYERS[j]]; a = s.glue(j, w, pad(w.aq, 3), w.ln)
        if j > s.first: still = s.start(s.first); new = [s.start(i).data_ptr() for i in range(s.first, j) if LAYERS[i] % 6 == 0]; a.update(src=pad([still if b.data_ptr() in new else b for b in s.blocks(j)] + [still], 5), tr=None, tu=None, tw=None, tring=None, tout=None)
        if a["S"] == 3: a.update({k: a[k][1:] + [None] for k in "aq ln mq Dn Ds F Fs G Gs side".split()}, S=2)
        else: a["side"] = [None] * 3
        return s.layer_struct(j, a)
    def add_thin(s, g, j, m, shared=False):
        """after it s.k, s.v are finished. The expert outputs that these rows do not have count as zero in the convolution of the rows behind them"""
        full = s.st[LAYERS[j]].full; a = [s.lay[j], s.bufs, s.big()]; s.small(g, j, m, 2 if pass_of(j) or full else 1, 0); assert s.mma
        if full: t = s.side_tokens(m, 2); s.launch(g, s.fn("big_side", 1, kv=True), (-(-m // t), 2, 1), (288, 1, 1), a, [0, t], 4 * t * 384)
        s.launch(g, s.fn("prod_int", 1, kv=True), (16, -(-m // 64), 1), (256, 1, 1), a, [0], 4 * 16640); s.launch(g, s.fn("big_post", 1, kv=True), (16, -(-m // 4), 1), (128, 1, 1), a, [], 64)
        s.save(g, s.kraw, s.ring[j].k, 1024, m, shared); s.save(g, s.vraw, s.ring[j].v, 1024, m, shared); s.save(g, s.moe if j == s.first else s.zero, s.ring[j - 1].mlp, D, m, shared)
    def add_take(s, g, t, table, m, first):
        """rows table[i].x of s -> row i of t (-1 = none): all that layer `first` and the later ones read of the layers before"""
        P = [(s.E, t.E), (s.H6, t.H6), (s.H12[1], t.H12[1]), (s.H12[2], t.H12[2]), (s.H18, t.H18), (s.F[1], t.F[1]), (s.R, t.R), (s.moe, t.moe)]; g.add(s.fn("take", 1, "read_skip.cu"), (m, len(P), 1), (288, 1, 1), [t.keep(torch.tensor([x.data_ptr() for p in P for x in p], dtype=torch.int64, device="cuda")), table])
    def add_rest(s, g, j, table, m):
        """after the experts of layer j: rows with table[i].y = 1 had only their attention output made, for the convolution of the rows behind them. Expert output 0, state as before the layer"""
        g.add(s.fn("rest", 1, "read_skip.cu"), (m, 1, 1), (288, 1, 1), [table, s.moe, s.R, s.start(j)])
    def add_embed(s, g, m): g.add(s.fn("embed", 1, "glue.cu"), (m, 1, 1), (288, 1, 1), [s.emb, s.ids, s.E, s.ctl], 9216)
    def add_in(s, g, j, m, shared=False):
        if m > 16: return s.add_in_big(g, j, m, shared)
        s.launch(g, s.fn("attn_in", m), (s.sms, 1, 1), (512, 1, 1), [s.lay[j], s.bufs], [], 4 * (4096 + 1024 + 16384), True)
    def add_mid(s, g, j, m, shared=False):
        if m > 16: return s.add_mid_big(g, j, m, shared)
        s.launch(g, s.fn("attn_out", m), (s.sms, 1, 1), (512, 1, 1), [s.lay[j], s.bufs], [], 4 * (4096 + 1024 + 16384), True)
    def add_head(s, g, m, shared=False):
        """m <= 16: logits, winners for every token; m > 16: only for the last one, as row 0; shared: for the last one of every chat, as row 0 .. many - 1 (rows without a chat hold nothing useful)"""
        last = m > 16; n = s.many if shared else 1 if last else m; g.add(s.fn("head_in", 1), (n, 1, 1), (288, 1, 1), [s.fin, s.bufs, s.head.rot, s.head.best, nv.i32(last), s.last if shared else nv.i64(0)], 4 * 2304)
        if last: s.add_tail(g, m, shared)
        s.head.add(g, n, *s.own)
    def add_tail(s, g, m, shared=False):
        """stores the expert outputs of layer 47 for the convolution before the output layer, which reads the 3 tokens before a launch. Needed in EVERY launch: with m <= 16 head_in does it itself, without the output layer this is the only one that does"""
        s.save(g, s.moe, s.ring[47].mlp, D, m, shared)

class Head:
    """the packed output layer. ids = None: all 200,058 tokens; a list of token ids: only those (a short list for a helper model), logits in the order of the list"""
    def __init__(s, d, raw, ids=None):
        s.d, up = d, d.up; v = raw.vocab("head"); full = ids is None; ids = torch.arange(V) if full else torch.as_tensor(ids).long(); s.n = len(ids); low = ids < 200000; tier = torch.full((s.n,), 3); tier[low] = v.tier[ids[low]].long(); place = []; pk = {}
        for t, name, n0 in ((2, "tail", 128), (1, "q3", 128), (0, "q4", 128), (3, "extra", 64)):
            j = (tier == t).nonzero().flatten(); r = v.rank[ids[j]] if t < 3 else ids[j] - 200000; j = j[r.argsort()]; r = r.sort().values; n = -(-len(j) // n0) * n0; place.append(torch.cat([j, torch.full((n - len(j),), -1)])); r = torch.cat([r, r.new_zeros(n - len(r))]); pk[name] = r
        w, m = pack_tail(v.tail[pk["tail"]].cuda()); w3, s3 = pack_codes(v.q3[pk["q3"]].cuda(), v.s3[pk["q3"]].cuda(), 3, D, 128); w4, s4 = pack_codes(v.q4[pk["q4"]].cuda(), v.s4[pk["q4"]].cuda(), 4, D, 128); s.ids = up(torch.cat(place).int()); s.blocks = len(s.ids) // 128 if not len(place[3]) else len(s.ids) // 128 + 1
        nb = [len(pk["tail"]) // 128, len(pk["q3"]) // 128, len(pk["q4"]) // 128, int(len(pk["extra"]) > 0)]; s.blocks = sum(nb); s.h = up(struct("tw tm ta lut w3 s3 w4 s4 p ids nt n3 n4 np V", dict(tw=d.keep(w), tm=d.keep(m), ta=up(v.alpha[pk["tail"]]), lut=up(raw.native("lut", "vocab_lut_i8")), w3=d.keep(w3), s3=d.keep(s3), w4=d.keep(w4), s4=d.keep(s4), p=up(v.extra[pk["extra"]]), ids=s.ids, nt=nb[0], n3=nb[1], n4=nb[2], np=nb[3], V=s.n)))
        z = lambda *n, t=torch.float32: d.keep(torch.zeros(*n, dtype=t, device="cuda")); M = min(d.mmax, 16); s.logits, s.best, s.mask, s.how, s.seed = z(M, s.n), z(M, t=torch.int64), z(M, -(-s.n // 32), t=torch.int32), z(M, 4), z(M, 2, t=torch.int32); sg, O = v.rot
        s.rot = up(struct("w s sign mix A B bits gs", dict(w=None, s=None, sign=up(sg.float()), mix=up(O.float()), A=None, B=None, bits=0, gs=0))); s.draw = up(struct("l b m h s w", dict(l=s.logits, b=s.best, m=s.mask, h=s.how, s=s.seed, w=s.mask.shape[1])))
    def add(s, g, m, bufs=None): g.add(s.d.fn("head", m), (s.blocks, 1, 1), (288, 1, 1), [s.h, s.d.bufs if bufs is None else bufs, s.draw], 4 * (4096 + 1152 * min(m, 8)))
    def add_choose(s, g, m, k=0):
        """after add(): top_k / top_p / temperature per row from s.how [m, 4] = (1 / T or 0 = best token, out: limit, top_p or 0, top_k or 0) and s.seed [m, 2]; k > 0 also gives s.topv, s.topi [m, k], sorted"""
        if k and getattr(s, "topk", 0) != k: s.topk = k; M = len(s.logits); s.topv, s.topi = s.d.keep(torch.zeros(M, k, device="cuda")), s.d.keep(torch.zeros(M, k, dtype=torch.int32, device="cuda"))
        e = s.d.ctl; g.add(s.d.fn("choose", 1, "glue.cu"), (m, 1, 1), (1024, 1, 1), [s.logits, nv.i32(s.n), s.how, s.seed, s.best, s.topv if k else e, s.topi if k else e, nv.i32(k), e], 4 * (64 + 3 * 4096))
    def winners(s, m): return (0xFFFFFFFF - (s.best[:m] & 0xFFFFFFFF)).tolist()                          # place in the list (= token id for the full head) of the best or drawn token
