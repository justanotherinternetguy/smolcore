"""test_loader.py : every decoded tensor of engine/loader.py against the reference engine's decoded values (CPU, about 7 GB, 2-3 minutes). One line per kind: largest and relative (root mean square) error, and the share of numbers that are equal after rounding to the reference's own 16-bit type.
usage: MEM=9G ./nrun.sh 'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m cuda_engine.tests.test_loader'     ("cut NAME": check models/NAME.ncut3 against repack2.read3 instead)"""
import sys, torch, numpy as np
from cuda_engine.engine import loader as L
class Err:
    def __init__(s, name, limit): s.name, s.limit, s.m, s.a, s.b, s.eq, s.n = name, limit, 0., 0., 0., 0, 0
    def add(s, x, ref): y = ref.float(); d = x.float() - y; s.m = max(s.m, float(d.abs().max())); s.a += float(d.double().pow(2).sum()); s.b += float(y.double().pow(2).sum()); s.eq += int((x.to(ref.dtype) == ref).sum()); s.n += x.numel()
    def show(s): r = (s.a / s.b) ** .5; ok = r <= s.limit; print(f"{'ok  ' if ok else 'FAIL'} {s.name:34s} largest {s.m:.2e}  relative {r:.2e} (limit {s.limit:.0e})  equal after rounding {s.eq / s.n:.4%}  of {s.n:,}", flush=True); return ok
def whole():
    from fermion._neutrino2._gpu import _codec as C
    raw = L.Raw(); w = C.load_packed_weights(L.SRC, device="cpu"); ok = True; g = torch.Generator().manual_seed(0); big = 2e-3  # the reference keeps attention and vocabulary in bf16: rounding alone is 1.3e-3 to 1.7e-3
    for key, ref in dict(q="q_proj", k="k_proj", v="v_proj", o="o_proj", gate="o_gate", rel="rpb_proj").items():
        t = Err("attention " + key, big); [t.add(raw.attn(l, key), w["attn"][l][ref]) for l in range(24)]; ok &= t.show()
    for which in ("embed", "head"):
        v = raw.vocab(which)
        for k, n in enumerate(("4 bit", "3 bit", "trellis", "58 special")):
            i = (v.tier == k).nonzero().flatten() if k < 3 else torch.arange(200000, L.V); i = i[torch.randperm(len(i), generator=g)[:8192]]; t = Err(f"{which} {n}", big if k < 3 else 0); t.add(raw.vocab_rows(which, i), w[which + "_w"][i]); ok &= t.show()
    v = raw.vocab("head"); same = np.array_equal(np.concatenate([(v.tier == 0).nonzero().flatten().numpy(), np.arange(200000, L.V)]), w["head_tier1"]); print("ok  " if same else "FAIL", "head_tier1 = 4-bit tokens of head, then the 58 special ones"); ok &= same
    a, b = Err("small tensors, native", 0), Err("small tensors, 8 bit", 2e-3); names = [n for s, n in raw.E if s == "side"]; assert set(names) == set(w["side"]); [(a if raw.E["side", n].meta["mode"] == "native" else b).add(raw.side(n), w["side"][n]) for n in names]; ok &= a.show() & b.show()
    t = Err("router bias", 0); t.add(raw.bias, w["router_bias"]); ok &= t.show()
    for side in ("gu", "dn"):
        t, d, z = Err(f"experts {side}, our exact values", 3e-3), Err(f"experts {side}, rounded twice like ref", 2e-4), Err(f"experts {side} alpha", 0); r = [0] * 9  # the reference rounds the stored matrix to bf16, un-rotates it and rounds again: sqrt(2) x 1.66e-3 = 2.35e-3 of its own error
        for l in (0, 5, 6, 11, 14, 17, 23):
            c = w["experts_compact"][l][side]; W = c.materialize_dense_unrotated(w["exp_cb"]); rates = raw.rates(l, side); assert torch.equal(rates, c.exp_rates.cpu()); z.add(raw.alpha(l, side), c.alpha.view(128, 2304))
            for q in rates.unique().tolist():
                for e in (rates == q).nonzero().flatten()[:2].tolist(): t.add(raw.expert(l, side, e), W[e]); d.add(L.unrotate_rows(raw.expert(l, side, e, rotated=True).bfloat16().float(), *raw.rot(side, l)).bfloat16(), W[e]); r[q] += 1
            del W
        print("     experts compared by rate", {q: n for q, n in enumerate(r) if n}, "stored as", c.materialize_dense_unrotated(w["exp_cb"]).dtype); ok &= t.show() & d.show() & z.show()
    return ok
def cut(name):
    import repack2
    raw, M = L.Raw(f"models/{name}.ncut3"), repack2.read3(f"models/{name}.ncut3"); org = L.Raw(); bad = 0; bad += not np.array_equal(raw.mask, M["mask"]) or not np.array_equal(raw.levels, M["levels"]); n = 0
    for l in range(24):
        for s in ("gu", "dn"): bad += not torch.equal(raw.alpha(l, s).float(), M[s + "_alpha"][l])
    for (l, e) in list(M["tables"])[::7]: q, sd, _, sg, k, ix = M["tables"][l, e]; p = raw.table_parts(l, e); bad += not (torch.equal(raw.digits(l, e), q) and torch.equal(p[1].float(), sd) and p[2] == k and torch.equal(p[3], ix) and torch.equal(p[4], sg)); n += 1
    from repack_cut import apply
    for (l, e) in list(M["tables"])[::97]: q, sd, d, sg, k, ix = M["tables"][l, e]; x = torch.randn(3, len(ix)); y = apply(x, q, sd, d, sg, k); z = x @ raw.expert(l, "dn", e)[:, ix].T; bad += float((y - z).norm() / y.norm()) > 1e-5
    tiles = 0
    for l in (0, 7, 13, 23):
        for s in ("gu", "dn"):
            for e in range(0, 128, 9):
                i = raw.rows(l, s, e); tiles += len(i)
                if len(i): bad += not torch.equal(raw.tiles(l, s, e), org.tiles(l, s, e)[i])
    print(name, f"{len(M['tables'])} re-compressed tables, {n} read back, {tiles:,} rows of packed weights compared with the original file, small tensors {len(M['tensors'])}; differences {int(bad)}"); return not bad
if __name__ == "__main__": ok = cut(sys.argv[2]) if sys.argv[1:2] == ["cut"] else whole(); print("LOADER-TEST-OK" if ok else "LOADER-TEST-FAILED"); sys.exit(not ok)
