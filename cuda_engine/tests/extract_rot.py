"""extract_rot.py : run ONCE (CPU, about 2 minutes, 7 GB). Finds what the weights file does not hold, by asking the reference engine as a running program and comparing its decoded numbers. -> results/ncore_side.pt
{gu, dn, attn, o: dict(sign int8 [24, n], O fp32 [24, b, b]); embed, head: the same with one layer; nf: {3, 4, 5: levels fp32}; ternary: {2, 3, 4, 5, 8: levels of the cuts' re-compressed tables, our own, results/rounding_levels.pt}}
Rotation: rot_apply(identity) = Q = diag(sign) (O kron H_h) / sqrt(h); sign is made unique by sign[0] = sign[h] = ... = 1.   Levels: least squares of the un-rotated reference values against code and group size.
usage: MEM=9G ./nrun.sh 'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -m cuda_engine.tests.extract_rot'"""
import math, torch
from cuda_engine.engine import loader as L
def split(Q):
    n = len(Q); h = n & -n; b = n // h; H = L.fwht(torch.eye(h, dtype=torch.double), h) * math.sqrt(h); B = Q.double().view(b, h, b, h); j = B.abs().amax((1, 3)).argmax(1); col = B[torch.arange(b), :, j, 0]; s = (torch.sign(col) * torch.sign(col[:, :1])).reshape(-1)
    O = torch.einsum("ahbk,hk->ab", (Q.double() * s[:, None]).view(b, h, b, h), H) / h ** 1.5; rec = torch.einsum("ab,hk->ahbk", O, H).reshape(n, n) / math.sqrt(h) * s[:, None]; e = float((rec - Q).abs().max()); assert e < 1e-6 and float((O @ O.T - torch.eye(b)).abs().max()) < 1e-5, e; return s.to(torch.int8), O.float()
def main():
    from fermion._neutrino2._gpu import _codec as C
    ask = dict(gu=("gu", 2304, 24), dn=("dn", 1152, 24), attn=("self_attn.q_proj.linear", 2304, 24), o=("self_attn.o_proj.linear", 3072, 24), embed=("embed", 2304, 1), head=("head", 2304, 1)); out = {}
    for k, (name, n, m) in ask.items(): x = [split(C.rot_apply(torch.eye(n), l, name)) for l in range(m)]; out[k] = dict(sign=torch.stack([a for a, _ in x]), O=torch.stack([b for _, b in x])); print("rotation", k, tuple(out[k]["O"].shape), flush=True)
    out["ternary"] = {k: v[0] for k, v in torch.load("results/rounding_levels.pt", weights_only=True).items()}; out["nf"] = {b: torch.zeros(1 << b) for b in (3, 4, 5)}; torch.save(out, L.SIDE); raw = L.Raw(); w = C.load_packed_weights(L.SRC, device="cpu"); acc = {b: torch.zeros(3, 1 << b, dtype=torch.double) for b in (3, 4, 5)}
    def add(bits, code, sc, S): code = code.long().flatten(); [acc[bits][i].index_add_(0, code, v.double().flatten()) for i, v in enumerate((sc * S, sc * sc, S * S))]
    for l in range(24):
        for key, ref in dict(q="q_proj", k="k_proj", v="v_proj", o="o_proj", gate="o_gate", rel="rpb_proj").items():
            p = raw.nf(l, key); W = w["attn"][l][ref].float(); W = W if p.A is None else W - p.A.float() @ p.B.float(); add(p.bits, L.low_bits(p.q, p.bits, p.shape[1]), p.sc.float().repeat_interleave(p.g, 1), L.rotate(W, *p.rot))
    for which in ("embed", "head"):
        v = raw.vocab(which)
        for t, (q, sc, b) in enumerate(((v.q4, v.s4, 4), (v.q3, v.s3, 3))): i = (v.tier == t).nonzero().flatten()[:16384]; add(b, L.low_bits(q[:16384], b, 2304), sc[:16384].float().repeat_interleave(128, 1), L.rotate(w[which + "_w"][i].float(), *v.rot))
    for b, a in acc.items(): lev = a[0] / a[1]; out["nf"][b] = ((lev - lev.flip(0)) / 2).float(); print(b, "bits: levels", [round(float(x), 6) for x in lev], "| not symmetric by", float((lev + lev.flip(0)).abs().max()), "| left unexplained", float(((a[2] - a[0] ** 2 / a[1]).sum() / a[2].sum()).clamp_min(0).sqrt()))
    torch.save(out, L.SIDE); print("EXTRACT-OK")
if __name__ == "__main__": main()
