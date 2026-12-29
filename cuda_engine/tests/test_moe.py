"""test_moe.py : the expert part against a plain PyTorch version written for this test, on random tiles of every rate and on the real weights. Needs the GPU.
    python -m cuda_engine.tests.test_moe [bytes2] [random|hot|real|cut|budget|widths|many|golden ...]          about 1.5 GB of GPU memory, prints one line per check and MOE-TEST-OK"""
import math, sys, torch
from types import SimpleNamespace as NS
from cuda_engine import nv; from cuda_engine.engine import moe, loader
import trellis
E, U, D = 128, 1152, 2304
# Limits of the relative error, fixed on 26 Dec BEFORE the first run with 3 bytes, from the arithmetic alone. Rounding an input to 24 bits costs 1.2e-7 (computed on real states, all layers), to 16 bits 3.2e-5. It enters three times
# (gate, up, hidden values): 3.6e-7 and 9.6e-5 if they add up; times 10 for fp32 arithmetic and for the worst token: 3.6e-6 and 9.6e-4. 3-level tables add a DCT that sums up to 1,152 fp32 products one after another: 6e-8 x sqrt(1,152 / 3) = 1.2e-6, times 10
LIMIT = {3: 3.6e-6, 2: 9.6e-4}; DCT = 1.2e-5
class Fake:
    """random weights with the methods of loader.Raw that moe.MoE uses; layer 0 only; tables are the real ones"""
    def __init__(s, raw, seed=0):
        g = s.g = torch.Generator().manual_seed(seed); s.nat = raw.native; s.bias = torch.randn(24, E, generator=g) * .02; s.sc = torch.rand(E, 36, generator=g).half() * 2e-4; s.q = torch.randint(0, 255, (E, D), generator=g).byte()
        s.r = {k: torch.randint(4, 9, (E,), generator=g).to(torch.int8) for k in ("gu", "dn")}; s.a = {k: (torch.rand(E, D, generator=g) * .02 + .001).half() for k in ("gu", "dn")}
        s.ro = {k: (torch.randint(0, 2, (n,), generator=g).float() * 2 - 1, torch.linalg.qr(torch.randn(9, 9, generator=g))[0]) for k, n in (("gu", D), ("dn", U))}; s.t = {}
    def native(s, a, b): return s.nat(a, b)
    def q8(s, n): return s.q, s.sc
    def router(s, l): return (s.q.float() - 127) * s.sc.float().repeat_interleave(64, 1)
    def rates(s, l, k): return s.r[k]
    def alpha(s, l, k): return s.a[k]
    def rot(s, k, l): return s.ro[k]
    def rows(s, l, k, e): return torch.arange(D)
    def tiles(s, l, k, e):
        if (k, e) not in s.t: s.t[k, e] = torch.randint(0, 256, (D, 4 if k == "gu" else 2, 18 * int(s.r[k][e])), generator=torch.Generator().manual_seed(1000 * e + (k == "gu"))).byte()
        return s.t[k, e]
class Ref:
    """plain PyTorch, fp64, true (un-rotated) weights; decoder = trellis.py, rotation written out as a matrix"""
    def __init__(s, raw, l, keep=None):
        s.raw, s.l, s.keep, s.c = raw, l, keep, {}; from cuda_engine.engine import codebook; s.cb = torch.from_numpy(codebook.table(raw.native("lut", "exp_lut_i8").numpy().astype("int64"))).double().cuda() / 36
        s.Q = {}
        for k, h in (("gu", 256), ("dn", 128)):
            sign, O = raw.rot(k, l); H = torch.ones(1, 1)
            while len(H) < h: H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)])
            s.Q[k] = (sign.double()[:, None] * torch.kron(O.double().contiguous(), H.double().contiguous()) / math.sqrt(h)).cuda()
    def W(s, k, e):
        if (k, e) not in s.c and k == "dn" and getattr(s.raw, "levels", None) is not None and s.raw.levels[s.l, e]: s.c[k, e] = s.raw.table(s.l, e).float().cuda()       # 3-level table: decoded by loader.py (core)
        if (k, e) not in s.c:
            b = s.raw.tiles(s.l, k, e).cuda()
            if len(b) < D: z = b.new_zeros(D, *b.shape[1:]); z[s.raw.rows(s.l, k, e).cuda()] = b; b = z
            r = b.shape[2] // 18; b = b.flatten(0, 1); i = torch.arange(144 * r, device="cuda"); sym = (((b[:, i >> 3] >> (7 - (i & 7))) & 1).view(-1, 144, r).long() << torch.arange(r - 1, -1, -1, device="cuda")).sum(-1)
            w = s.cb[trellis.states(sym, r)].reshape(len(sym), 576); w = w.view(D, -1) * s.raw.alpha(s.l, k)[e].double().cuda()[:, None]
            if len(s.c) > 40: s.c.clear()
            s.c[k, e] = (w @ s.Q[k].T).float()
        return s.c[k, e].double()
    def __call__(s, x, pick=None):
        x = x.double(); p = torch.sigmoid(x @ s.raw.router(s.l).double().cuda().T); b = s.raw.bias[s.l].double().cuda().clone()
        if s.keep is not None: b[~s.keep.any(1).cuda()] -= 1e6
        ids = (p + b).topk(8, -1).indices; w = p.gather(1, ids); w = w / w.sum(-1, keepdim=True) * 8; out = torch.zeros_like(x)
        if pick: ids, w = pick(p + b, p, ids, w)
        for e in ids.unique().tolist():
            t, k = (ids == e).nonzero(as_tuple=True); gu = x[t] @ s.W("gu", e).T; g, u = gu[:, :U], gu[:, U:]; h = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)
            if s.keep is not None: h = h * s.keep[e].cuda()
            out.index_add_(0, t, (h @ s.W("dn", e).T) * w[t, k][:, None])
        return out, ids, w
def check(name, raw, l, j, widths=(1, 2, 4, 8), keep=None, tol=0., xs=None, many=(), **kw):
    cut = kw.pop("cut", None if keep is None else torch.stack([keep] * 24)); M = moe.MoE(raw, cut=cut, layers=[l], widths=widths, many=max(many, default=0), **kw); tol += LIMIT[M.bytes]; R = Ref(raw, l, keep); worst = 0; g = torch.Generator("cuda").manual_seed(l)
    for m in [*widths, *widths[:1], *many]:                                             # the first width twice: nothing may be left over from other experts
        x = torch.randn(m, D, generator=g, device="cuda") if xs is None else xs[:m].contiguous().cuda(); x = x / x.pow(2).mean(-1, keepdim=True).sqrt() if xs is None else x; out = torch.full((m, D), 7., device="cuda"); M.add(nv.Direct(), j, x, out, m); nv.sync(); y, ids, w = R(x)
        a = ids.sort(-1)[0]; b = M.ids[j, :m].long().sort(-1)[0]; same = bool((a == b).all()); err = ((out.double() - y).norm(dim=-1) / y.norm(dim=-1)).max().item(); worst = max(worst, err)
        print(f"{name} m={m}: same experts {same}, relative error {err:.2e}, distinct experts {len(ids.unique())}", flush=True); assert same and err < tol, "WRONG"
    # a token must get the same bits alone and with others (checking guesses is then exact), within the steps and within the prompt kernels. Not between the two: until released-6 the steps keep released-4's kernels and router
    for m in {*widths, *many} - {1}:
        if 1 not in widths: break
        x = torch.randn(m, D, generator=g, device="cuda"); a, b = torch.zeros(m, D, device="cuda"), torch.zeros(m, D, device="cuda"); M.add(nv.Direct(), j, x, a, m)
        for i in range(min(m, 8)): (M.add if m in M.widths else M._many)(nv.Direct(), j, x[i:i + 1], b[i:i + 1], 1, None)
        nv.sync(); n = min(m, 8); same = torch.equal(a[:n], b[:n]); print(f"{name} m={m}: bit for bit equal to one token at a time in the same kernels {same}", flush=True); assert same, "WRONG"
    print(f"{name}: memory {M.vram() / 1e6:.1f} MB"); return worst
def budget(raw, l=8, j=8):
    """expert budget: the pick kernel of engine/speculator.py (owner spec) between router and experts, against its PyTorch rule; token 0 is exact"""
    from cuda_engine.engine import speculator as sp; M = moe.MoE(raw, layers=[l], widths=(4, 8), many=16); Q = moe.MoE(raw, layers=[l], widths=(4, 8), many=16); R = Ref(raw, l); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); ctl[6] = 1; P = sp.BudgetPick(ctl)
    for m, C in ((4, 0), (4, 12), (8, 0), (8, 12), (8, 24), (16, 0), (16, 12), (16, 32)):
        ctl[1], ctl[2] = m, C; x = torch.randn(m, D, generator=torch.Generator("cuda").manual_seed(m), device="cuda"); x = x / x.pow(2).mean(-1, keepdim=True).sqrt(); out = torch.zeros(m, D, device="cuda"); M.add(nv.Direct(), j, x, out, m, pick=P); nv.sync()
        y, ids, w = R(x, (lambda *a: sp.pick_torch(*a, C, torch.arange(m, device="cuda") == 0)[:2]) if C else None); same = bool((ids.sort(-1)[0] == M.ids[j, :m].long().sort(-1)[0]).all()); err = ((out.double() - y).norm(dim=-1) / y.norm(dim=-1)).max().item()
        print(f"budget {C or 'off'}, m={m}: same experts {same}, relative error {err:.2e}, distinct experts {len(ids.unique())}", flush=True); b = torch.zeros(m, D, device="cuda"); Q.add(nv.Direct(), j, x, b, m, pick=lambda *a: P(*a)); nv.sync(); one = torch.equal(b, out) and torch.equal(Q.ids[j, :m], M.ids[j, :m]); print(f"budget {C or 'off'}, m={m}: same bits as with the separate budget kernel {one}", flush=True); assert same and err < LIMIT[M.bytes] and one, "WRONG"
def budget_rule(raw):
    """moe_topk_budget alone on 400 random score tables, also with padding (ctl[1] < width, holes in ctl[8]), against speculator.pick_torch. Cases as in tests/test_spec.py (owner spec)"""
    import random; from cuda_engine.engine import speculator as sp; M = moe.MoE(raw, layers=[8], widths=(2, 4, 8, 16)); g = torch.Generator().manual_seed(1); rg = random.Random(1); worst = 0; pads = 0
    for r in range(400):
        n = rg.choice((2, 4, 8, 16)); m = rg.randrange(1, n + 1); C = rg.choice((0, 8, 12, 16, 24, 32)); sig = torch.sigmoid(1.5 * torch.randn(n, E, generator=g) + .8 * torch.randn(1, E, generator=g) - 2); sel = sig + .05 * torch.randn(1, E, generator=g)
        ids = sel.topk(8).indices; w = sig.gather(1, ids); w = w / w.sum(1, keepdim=True) * 8; ex = torch.rand(n, generator=g) < .2; lv = torch.rand(n, generator=g) > (.3 if r % 3 == 0 else -1); lv[0] = True; pads += m < n or not bool(lv[:m].all()); bits = lambda b: sum(1 << t for t in range(n) if b[t]); ctl = torch.zeros(16, dtype=torch.int32); ctl[1], ctl[2], ctl[6], ctl[8] = m, C, bits(ex), bits(lv) if r % 3 == 0 else 0
        i, v, S = sp.pick_torch(sel[:m], sig[:m], ids[:m], w[:m], C, ex[:m], lv[:m]) if C else (ids, w, None); I, W = torch.zeros(n, 8, dtype=torch.int32, device="cuda"), torch.zeros(n, 8, device="cuda"); M.fn[n, "moe_topk_budget"]((1, 1, 1), (1024, 1, 1), [sel.cuda(), sig.cuda(), ctl.cuda(), I, W]); nv.sync(); I, W = I.cpu().long(), W.cpu(); k = len(i)
        assert (I[:k].sort(1).values == i.sort(1).values).all(), ("other experts", r, n, m, C); a, b = (torch.zeros(k, E).scatter_add_(1, p, q) for p, q in ((I[:k], W[:k]), (i, v))); worst = max(worst, float((a - b).abs().max()))
        if C: assert set(I.flatten().tolist()) <= set(S.nonzero()[:, 0].tolist()), ("a row uses an expert outside the kept set", r, n, m, C)
    print(f"budget rule: 400 random cases, {pads} of them with padding rows: same experts as pick_torch, weights differ by at most {worst:.1e}, no row outside the kept set", flush=True); assert worst < 1e-4, "WRONG"
def widths_same(raw):
    """the bits of one token must not depend on how many tokens share the step: torch.equal between m = 1, 2, 4, 8, 16 on real neighbouring tokens, all 48 layers"""
    from cuda_engine.tests import golden; M = moe.MoE(raw, many=16); bad = {}
    for j in range(48):
        x = golden.load(j, "moe_in", 1)[:16].float().cuda().contiguous(); r = {}
        for m in (1, 2, 4, 8, 16):
            o = torch.zeros(16, D, device="cuda"); [M.add(nv.Direct(), j, x[i:i + m], o[i:i + m], m) for i in range(0, 16, m)]; nv.sync(); r[m] = o
            bad[m] = bad.get(m, 0) + (not torch.equal(o, r[1]))
    print("layers (of 48) where a token's bits differ from m = 1, by m:", bad, flush=True); assert not any(bad.values()), "WRONG"
def many_same(raw):
    """prompt pieces of every kind of size: every row (real tokens, and rows of zeros between them like the padding between chats) must have the bits of one token at a time in the same kernels"""
    S = (32, 64, 128, 256, 512, 640); M = moe.MoE(raw, layers=[0, 8, 23], widths=(1,), many=max(S)); bad = {m: 0 for m in S}
    for l, j in ((0, 0), (8, 20), (23, 47)):
        g = torch.Generator("cuda").manual_seed(l); x = torch.randn(max(S), D, generator=g, device="cuda"); x[:, 0] += 3 * (torch.arange(max(S), device="cuda") % 5); x[50:64] = 0; x[200:224] = 0; one = torch.zeros_like(x)
        for i in range(max(S)): M._many(nv.Direct(), j, x[i:i + 1], one[i:i + 1], 1, None)
        for m in S: o = torch.zeros(m, D, device="cuda"); M.add(nv.Direct(), j, x[:m], o, m); nv.sync(); bad[m] += int((o != one[:m]).any(1).sum())
    print("rows with other bits than one token at a time in the same kernels, 3 layers, by size of the piece:", bad, flush=True); assert not any(bad.values()), "WRONG"
def golden_all(raw):
    """every logical layer on the real hidden states of results/ncore_golden (engine/ref.py, owner core): 8 tokens at once, one at a time, and 32 at once"""
    from cuda_engine.tests import golden; M = moe.MoE(raw, widths=(1, 8), many=32); bad = 0; worst = {}
    for p in range(4):
        for j in range(48):
            x, ids, w, y = (golden.load(j, n, p).cuda() for n in ("moe_in", "moe_ids", "moe_w", "moe")); x = x.float()
            for m in (1, 8, 32):
                n = m if m > 1 else 1; a = x[-n:].contiguous(); out = torch.zeros(n, D, device="cuda"); M.add(nv.Direct(), j, a, out, n); nv.sync(); i, o = M.ids[j, :n].long().sort(-1); k, q = ids[-n:].long().sort(-1); bad += int((i != k).any(1).sum())
                e = ((out - y[-n:].float()).norm(dim=-1) / y[-n:].float().norm(dim=-1)).max().item(); worst[m] = max(worst.get(m, 0), e)
    print("golden, 4 prompts x 48 layers: tokens with other experts", bad, "| worst relative error", {m: f"{e:.2e}" for m, e in worst.items()}, flush=True); assert bad == 0 and max(worst.values()) < LIMIT[M.bytes], "WRONG"
if __name__ == "__main__":
    what = [a for a in sys.argv[1:] if a != "bytes2"] or ["random", "hot", "real", "cut", "budget", "widths", "many", "golden"]; raw = loader.Raw()
    if "bytes2" in sys.argv: moe.BYTES = 2
    print(f"{moe.BYTES} bytes per activation, limit {LIMIT[moe.BYTES]:.1e}")
    if "random" in what:
        check("random tiles, all rates", Fake(raw), 0, 0, many=(13, 16, 13, 300))
    if "hot" in what:
        for code in (9, 10): check(f"random tiles, every third expert unpacked to format {code}", Fake(raw), 0, 0, many=(16,), hot=(code, [range(0, 128, 3)] * 24))
    if "real" in what:
        for l, j in ((0, 0), (8, 20), (23, 47)): check(f"real layer {l}", raw, l, j, many=(64,))
        keep = torch.rand(E, U, generator=torch.Generator().manual_seed(5)) > .4; keep[::9] = False; check("real layer 8, random 40% of the units cut, 15 experts deleted", raw, 8, 8, keep=keep, many=(64, 64))
    if "cut" in what:
        c = loader.Raw(loader.SIDE.parents[1] / "models/x8_377.ncut3")
        for l, j in ((0, 0), (9, 33), (23, 47)): check(f"cut file x8_377, layer {l}, {int((c.levels[l] > 0).sum())} three-level tables", c, l, j, keep=torch.from_numpy(c.mask[l]), many=(64, 64), cut=None, tol=DCT)
    if "budget" in what: budget_rule(raw); budget(raw)
    if "widths" in what: widths_same(raw)
    if "many" in what: many_same(raw)
    if "golden" in what: golden_all(raw)
    print("MOE-TEST-OK")
