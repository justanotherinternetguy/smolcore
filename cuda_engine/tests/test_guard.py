"""test_guard.py : does a kernel of the dense part read or write outside its buffers? All 48 layers + embedding + output layer, one and two sequences in a step, once with plain buffers and once with 64 KB of guard
(all bytes 0xFF: NaN as fp32, fp16, bf16) on both sides of every buffer. No guard may change, no result may be non-finite, all results must equal the plain run.
    python -m cuda_engine.tests.test_guard small     # every m = 1..16; inputs from results/ncore_golden
    python -m cuda_engine.tests.test_guard big       # m = 17, 33, 64, 65, 511, 512, 513, 2048, each followed by a short piece; random inputs
    python -m cuda_engine.tests.test_guard subset    # an engine built from some layers only, where the layer before is missing, must not crash
Cannot see: a wrong read that lands inside another valid buffer more than 64 KB away (it can only show as a wrong number: test_dense golden, big). Last line GUARD-TEST-OK"""
import sys, time, torch
from cuda_engine import nv
from cuda_engine.engine import dense as DN, loader as L
from cuda_engine.tests.test_dense import Gold, put
Z = 65536
class Guarded(DN.Dense):
    def keep(s, t):
        if not hasattr(s, "zones"): s.zones = []
        n = t.numel() * t.element_size(); a = torch.full((n + 2 * Z + 512,), 255, dtype=torch.uint8, device="cuda"); o = Z + (-(a.data_ptr() + Z)) % 256
        a[o:o + n] = t.contiguous().reshape(-1).view(torch.uint8); v = a[o:o + n].view(t.dtype).view(t.shape); s.zones.append((a, o, n)); s.hold.append(v); return v
    def broken(s): return [i for i, (a, o, n) in enumerate(s.zones) if int((a[:o] != 255).sum()) + int((a[o + n:] != 255).sum())]
def table(d, ctl, m, pos, two):
    """positions of the step: one sequence in slot 1, or two (slots 1, 2) with the table and its last row not used"""
    put(ctl, pos=pos, m=m, slot=1, tab=int(two)); h = (m + 1) // 2; i = torch.arange(m); a = i < h
    d.tok.zero_(); d.tok[:m] = torch.stack([torch.where(a, 1, 2), torch.where(a, pos + i, pos // 2 + i - h), torch.where(a, 0, h), ((i == m - 1) & (m > 2)).long()], 1).int().cuda()
def step(d, m, at, inputs, small):
    g = nv.Direct(); wide = min(w for w in (1, 2, 4, 8, 16) if w >= m) if small else m; res = {}; d.ids[:m] = (torch.arange(5, 5 + m).cuda() * 9001) % DN.V; d.add_embed(g, m)
    for j in range(48):
        moe, att = inputs(j, at, m)
        if j: d.moe[:m] = moe
        d.add_in(g, j, wide); d.att[:m] = att.view(m, 24, 128); d.add_mid(g, j, wide)
        for k in "q k v rel sink x".split(): res[j, k] = getattr(d, k)[:m].double().sum().item()
    d.moe[:m] = inputs(48, at, m)[0]; d.add_head(g, wide); nv.sync(); res[48, "logits"] = d.head.logits[:m if small else 1].double().sum().item(); return res
def run(steps, inputs, mmax, small):
    """steps = lists of m that follow each other in one text"""
    raw = L.Raw(); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); out = {}; t0 = time.time()
    for cls in (DN.Dense, Guarded):
        d = cls(raw, ctl, slots=3, mmax=mmax); n = 0
        for d.mma in ((True,) if small else (True, False)):
            for ms in steps:
                for two in (False, True):
                    at = 20
                    for r in d.ring.values(): [x.zero_() for x in (r.k, r.v, r.att, r.mlp)]
                    for m in ms: table(d, ctl, m, at, two); out.update({(cls, d.mma, tuple(ms), two, at, *k): v for k, v in step(d, m, at, inputs, m <= 16).items()}); at += m; n += 1
        if cls is Guarded: bad = d.broken(); print(f"{len(d.zones)} buffers with {Z} bytes of guard on both sides, {n} steps of 48 layers, {time.time() - t0:.0f} s: buffers with a changed guard: {bad}"); assert not bad
        del d; torch.cuda.empty_cache()
    a, b = ({k[1:]: v for k, v in out.items() if k[0] is c} for c in (DN.Dense, Guarded)); nan = [k for k, v in b.items() if v != v or abs(v) == float("inf")]; diff = [k for k in a if a[k] != b[k]]
    print(f"{len(a)} sums over results: not finite {len(nan)} {nan[:3]}, different from the run without guards {len(diff)} {diff[:3]}"); assert a and not nan and not diff
def small():
    T = Gold(2); run([[m] for m in range(1, 17)], lambda j, at, m: (T[min(max(j - 1, 0), 47), "moe"][at:at + m].cuda(), T[min(j, 47), "att_raw"][at:at + m].cuda()), 16, True)
def big():
    torch.manual_seed(0); moe, att = torch.randn(4200, DN.D, device="cuda"), torch.randn(4200, 3072, device="cuda"); run([[17, 1], [33, 18], [64, 2], [65, 17], [511, 1], [512, 3], [513, 40], [2048, 17]], lambda j, at, m: (moe[at + j:at + j + m], att[at + j:at + j + m]), 2048, False)
def subset():
    raw = L.Raw(); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); ls = [3, 9, 20, 31]; d = DN.Dense(raw, ctl, mmax=32, head=False, layers=ls); [x.normal_() for x in (d.att, d.moe, d.E, d.R, d.cur, d.H6, d.H18, *d.H12, *d.F)]
    for j in ls:
        for m in (1, 2, 4, 8, 16, 32): put(ctl, pos=100, m=m); g = nv.Direct(); d.add_in(g, j, m); d.add_mid(g, j, m); nv.sync()
    print("layers", ls, "alone: all widths ran")
if __name__ == "__main__": torch.set_grad_enabled(False); [dict(small=small, big=big, subset=subset)[w]() for w in (sys.argv[1:] or ["subset", "small", "big"])]; print("GUARD-TEST-OK")
