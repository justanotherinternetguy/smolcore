"""ref.py : Neutrino-2 as a slow, plain PyTorch model in fp32. The yardstick for every fast part.
Written from HuggingFace transformers' models/inkling2_loop/modeling_inkling2_loop.py:
#   Copyright 2026 the HuggingFace Team. All rights reserved. Licensed under the Apache License, Version 2.0; http://www.apache.org/licenses/LICENSE-2.0
#   Changes: one sequence instead of a batch, own cache with truncate, one layer's weights in memory at a time, weights decoded from the packed file, everything in fp32.
In : loader.Raw (original file or .ncut3), optionally cut=(mask, levels) from loader.load_mask.
Out: Ref(raw).run(tokens) -> logits fp32; tap(j, name, tensor) sees the input and output of every part (names: PARTS). All states are [m, ...] without a batch dimension.
Logical layer j = 0..47, stored layer(j); passes 2 and 3 of layers 6..17 restart from the state after layer 5 and get messages from the pass before."""
import math, torch, torch.nn.functional as F
from . import loader as L
D, HK, HQ, HD, KEEP = 2304, 8, 24, 128, 64          # hidden size, key/value heads, query heads, head size, rows of convolution history kept (rewind up to KEEP - 3)
PARTS = "h_in blocks msg xq xk xv k_lin v_lin q k v rel sink att_raw att att_conv moe_in moe_ids moe_w moe h_out".split()
def layer(j): return j if j < 6 else 6 + (j - 6) % 12 if j < 42 else j - 24
def full(j): return layer(j) % 6 == 5
def rms(x): return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
def clip(x, t): return x * (t / (torch.linalg.vector_norm(x, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.)
def softcap(x, c): return torch.tanh(x / c) * c
def logscale(pos): return 1 + .1 * torch.log(((pos + 1).float() / 8192).clamp(min=1.))
def residual(query, blocks, h):
    """block attention residual: blocks [m, n, D], h [m, D], query [D] or [k, D] -> [m, D] or [m, k, D]; softmax over the n + 1 normed states"""
    s = rms(torch.cat([blocks, h[:, None]], 1)); w = torch.softmax(torch.einsum("...d,mnd->m...n", query, s) / math.sqrt(D), -1); return torch.einsum("m...n,mnd->m...d", w, s)
def gate_mix(x, msg, down, forget, message):
    """message gate: (1 - tanh(F z)) x + tanh(M z) msg with z = down [norm x, norm msg]"""
    z = torch.cat([rms(x), rms(msg)], -1) @ down.T; return (1 - torch.tanh(z @ forget.T)) * x + torch.tanh(z @ message.T) * msg
def conv(x, hist, w):
    """causal convolution, x [m, C], hist [3, C] the inputs before it, w [C, 4] (last tap = the token itself) -> (conv + x) / sqrt 5"""
    z = torch.cat([hist, x]); return (sum(z[i:i + len(x)] * w[:, i] for i in range(4)) + x) / math.sqrt(5)
def conv_dyn(x, hist, static, dyn):
    """keys and values of full-attention layers: static [4, 1024] (row = steps back), dyn [m, 8, 4] taps shared inside a head -> (conv + x) / 3"""
    z = torch.cat([hist, x]); return (sum(z[3 - i:3 - i + len(x)] * (static[i] + dyn[:, :, i].repeat_interleave(HD, 1)) for i in range(4)) + x) / 3
def route(x, W, bias):
    """x [m, D] -> ids [m, 8] (best first by score + bias), weights [m, 8] summing to 8"""
    s = torch.sigmoid(x @ W.T); i = torch.topk(s + bias, 8, -1).indices; w = s.gather(1, i); return i, 8 * w / (w.sum(-1, keepdim=True) + 1e-20)
def attend(q, k, v, rel, sink, bank, pos, window):
    """q [m, 24, 128], k v [n, 8, 128] = positions 0..n-1, rel [m, 24, 16], sink [m, 24], bank [16, 1024], pos [m]; window: only the last 1,024 positions -> [m, 3072]"""
    out = []
    for a in range(0, len(q), 256):
        p = pos[a:a + 256]; lo = max(0, int(p[0]) - 1023) if window else 0; hi = int(p[-1]) + 1; K, V = (t[lo:hi].repeat_interleave(3, 1).transpose(0, 1) for t in (k, v)); d = p[:, None] - torch.arange(lo, hi, device=q.device)[None]
        s = q[a:a + 256].transpose(0, 1) @ K.transpose(1, 2) / math.sqrt(HD); near = (d >= 0) & (d < 1024); b = (rel[a:a + 256].transpose(0, 1) @ bank).gather(-1, d.clamp(0, 1023).expand(HQ, -1, -1)); s = s + b.masked_fill(~near, 0); s = s.masked_fill(~near if window else d < 0, -math.inf)
        w = torch.softmax(torch.cat([s, sink[a:a + 256].T[:, :, None]], -1), -1)[:, :, :-1]; out.append((w @ V).transpose(0, 1).flatten(1))
    return torch.cat(out)
class Ref:
    def __init__(s, raw, cut=None, keep_gb=0.):
        """keep_gb: decoded matrices are kept up to this size (faster when called often)"""
        s.raw, s.dev = raw, raw.dev; s.keep, s.kept, s.room = {}, 0, keep_gb * 1e9; s.mask = cut[0] if cut else torch.from_numpy(raw.mask) if raw.mask is not None else None; s.reset()
    def reset(s): s.n = 0; s.kv = [None] * 48; s.hist = [{} for _ in range(48)]
    def get(s, key, f):
        if key in s.keep: return s.keep[key]
        x = f(); b = x.numel() * x.element_size()
        if s.kept + b <= s.room: s.keep[key] = x; s.kept += b
        return x
    def side(s, n): return s.get(n, lambda: s.raw.side(n))
    def lin(s, l, k): return s.get((l, k), lambda: s.raw.attn(l, k))
    def expert(s, l, e):
        def f(side):
            W = s.raw.expert(l, side, e)
            if s.mask is not None: u = s.mask[l, e].to(s.dev); W = W * (torch.cat([u, u])[:, None] if side == "gu" else u)
            return W
        return s.get((l, "gu", e), lambda: f("gu")), s.get((l, "dn", e), lambda: f("dn"))
    def truncate(s, n):
        assert 0 <= s.n - n <= KEEP - 3 or n == 0; c = s.n - n
        if n == 0: return s.reset()
        if c: s.kv = [(k[:n], v[:n]) for k, v in s.kv]; s.hist = [{a: x[:-c] for a, x in h.items()} for h in s.hist]; s.n = n
    def _conv(s, j, name, x, f):
        """runs f(x, the 3 inputs before it) and remembers the inputs"""
        h = s.hist[j].get(name, x.new_zeros(3, x.shape[1])); s.hist[j][name] = torch.cat([h, x])[-KEEP:].clone(); return f(x, h[-3:])
    def attention(s, j, xq, xk, xv, pos, tap):
        l = layer(j); a = f"layers.{l}.self_attn."; m = len(xq); k, v = xk @ s.lin(l, "k").T, xv @ s.lin(l, "v").T; tap(j, "k_lin", k); tap(j, "v_lin", v)
        if full(j): k, v = (s._conv(j, n, x, lambda x, h, n=n, i=i: conv_dyn(x, h, s.side(a + n + "_proj.sconv.static_weight"), (i @ s.side(a + n + "_proj.sconv.weight_proj.weight").T).view(m, HK, 4))) for n, x, i in (("k", k, xk), ("v", v, xv)))
        else: k, v = (s._conv(j, n, x, lambda x, h, n=n: conv(x, h, s.side(a + n + "_proj.sconv.conv1d.weight")[:, 0])) for n, x in (("k", k), ("v", v)))
        k, v = clip(k.view(m, HK, HD), 22.627416997969522), rms(v.view(m, HK, HD)); q = clip((xq @ s.lin(l, "q").T).view(m, HQ, HD) * s.side(a + "q_proj.norm.scale"), 22.627416997969522); rel = clip((xq @ s.lin(l, "rel").T).view(m, HQ, 16) * s.side(a + "relative_position_bias.norm.scale"), 8.); sink = xq @ s.side(a + "sink_proj.weight").T
        if full(j): t = logscale(pos)[:, None, None]; q, rel = q * t, rel * t
        [tap(j, n, x) for n, x in (("q", q), ("k", k), ("v", v), ("rel", rel), ("sink", sink))]; s.kv[j] = (k, v) if s.kv[j] is None else tuple(torch.cat(z) for z in zip(s.kv[j], (k, v))); y = attend(q, *s.kv[j], rel, sink, s.side(a + "relative_position_bias.proj"), pos, not full(j)); tap(j, "att_raw", y)
        y = (y * torch.sigmoid(xq @ s.lin(l, "gate").T)) @ s.lin(l, "o").T; tap(j, "att", y); return y
    def moe(s, l, x, tap=lambda *a: None, j=0):
        b = s.raw.bias[l]
        if s.mask is not None: b = b - 1e6 * (~s.mask[l].any(1)).to(s.dev)
        i, w = route(x, s.side(f"layers.{l}.mlp.gate.weight"), b); tap(j, "moe_ids", i); tap(j, "moe_w", w); y = torch.zeros_like(x)
        for e in i.unique().tolist():
            t, p = (i == e).nonzero(as_tuple=True); gu, dn = s.expert(l, e); g, u = (x[t] @ gu.T).chunk(2, 1); y.index_add_(0, t, (softcap(g, 4.) * torch.sigmoid(g) * softcap(u, 25.)) @ dn.T * w[t, p, None])
        return y
    def block(s, j, h, blocks, msg, pos, tap):
        l = layer(j); p = f"layers.{l}."; tap(j, "h_in", h); tap(j, "blocks", blocks); start = l % 6 == 0; ln = lambda n, x: rms(x) * s.side(p + n + ".weight")
        if msg is not None: tap(j, "msg", msg)
        x = h if j == 0 else residual(s.side(p + "attention_input.query"), blocks, h); x = [x[:, i] for i in range(3)] if full(j) else [x] * 3; mix = lambda n, x, i: x if msg is None else gate_mix(x, msg[:, i], *(s.side(f"{p}{n}_message_gate.{w}_proj.weight") for w in ("down", "forget_gate", "message_gate")))
        x = [ln(n + "_input_layernorm" if full(j) else "input_layernorm", mix(n, y, i)) for i, (n, y) in enumerate(zip("qkv", x))]; [tap(j, "x" + n, y) for n, y in zip("qkv", x)]
        y = s._conv(j, "att", s.attention(j, *x, pos, tap), lambda x, c: conv(x, c, s.side(p + "post_attention_convolution.conv1d.weight")[:, 0])); tap(j, "att_conv", y)
        if start: blocks = torch.cat([blocks, h[:, None]], 1)
        else: y = h + y
        z = ln("post_attention_layernorm", mix("mlp", residual(s.side(p + "mlp_input.query"), blocks, y), 3)); tap(j, "moe_in", z); z = s.moe(l, z, tap, j); tap(j, "moe", z)
        h = y + s._conv(j, "mlp", z, lambda x, c: conv(x, c, s.side(p + "post_mlp_convolution.conv1d.weight")[:, 0])); tap(j, "h_out", h); return h, blocks
    @torch.no_grad()
    def hidden(s, tokens, tap=lambda *a: None):
        """appends the tokens to the sequence -> final normed state [m, D]; self.taps = outputs of logical layers 17, 29, 41 and that state [m, 4, D]"""
        pos = torch.arange(s.n, s.n + len(tokens), device=s.dev); h = rms(s.raw.vocab_rows("embed", tokens)) * s.side("embed_tokens.embed_norm.weight"); blocks = h.new_zeros(len(h), 0, D); msg = None; mq = s.side("message_input.query").view(12, 4, D); exits = []
        for j in range(48):
            if j == 6: start = h, blocks
            if j in (18, 30): before = blocks[:, 2:], h; h, blocks = start
            msg = residual(mq[layer(j) - 6], *before) if 18 <= j < 42 else None; h, blocks = s.block(j, h, blocks, msg, pos, tap)
            if j in (17, 29, 41): exits.append(h)
        s.n += len(tokens); h = rms(residual(s.side("final_input.query"), blocks, h)) * s.side("norm.weight"); tap(48, "final", h); s.taps = torch.stack(exits + [h], 1); return h
    @torch.no_grad()
    def logits(s, h, step=16384):
        """final state [m, D] -> logits fp32 [m, 200058]"""
        return softcap(torch.cat([h @ s.get(("head", a), lambda: s.raw.vocab_rows("head", range(a, min(a + step, L.V)))).T for a in range(0, L.V, step)], 1), 30.)
    def run(s, tokens, tap=lambda *a: None, last=None):
        """logits of all tokens (or of the last `last`)"""
        h = s.hidden(tokens, tap); y = s.logits(h if last is None else h[-last:]); tap(48, "logits", y); return y
