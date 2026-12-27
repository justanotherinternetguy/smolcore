"""fit_rot.py : the rotations and number levels the weights file does not hold, found WITHOUT the reference engine (docs/AUDIT_FIXES.md, item 17). CPU only, about 5 GB of memory.
Sources: the user's weights file and parts of its parent model, thinkingmachines/Inkling-2-Mini (public, Apache-2.0; NVFP4 and FP8 experts, bf16 for the rest), about 1.3 GB fetched as byte ranges into data/parent.
  python -m cuda_engine.tests.fit_rot fetch      # the parts of the parent
  python -m cuda_engine.tests.fit_rot fit        # -> results/ncore_side_fit.pt, the same layout as results/ncore_side.pt; last line FIT-OK. The old file is NOT read
  python -m cuda_engine.tests.fit_rot sharpen    # then: the same signs, matrices fitted again with all 128 experts of every layer, more rows of the vocabulary, all four attention inputs, and without the low-rank part of the attention (which the file keeps apart). Fetches 16 GB layer by layer and deletes each layer afterwards -> results/ncore_side_fit_all.pt
  python -m cuda_engine.tests.fit_rot compare    # afterwards: how far the two files are apart, and what that does to decoded weights
  python -m cuda_engine.tests.fit_rot model      # GPU, under a minute: ref.py with the old file (control) and with the files named, or the fitted one, against the golden logits of the three short golden prompts
Method. Stored S = W Q + rounding, Q = diag(s) (O kron H) / sqrt(h), W the true matrix, close to the parent's. Rows of both are scaled to length 1. 1. M = W^T S is about Q. For blocks a, b the sum over k of M[a i, b k] H[i, k] is about s[a i] O[a, b] sqrt(h):
for every a a matrix of rank one, whose first singular vectors give the signs (made unique by s[a 0] = 1) and a first O. 2. With the signs known, S is linear in O with 9 (3) unknowns a column and h numbers a row: least squares, then the nearest orthogonal matrix.
Levels: 3, 4 and 5 bits use the Lloyd-Max levels of a Gaussian with spread 1 (S. Lloyd 1957/1982, J. Max 1960), computed here from their definition: every level is the mean of its cell, every border the middle between two levels."""
import json, math, struct, subprocess, sys, torch; from pathlib import Path
from cuda_engine.engine import loader as L
P = Path("data/parent"); URL = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors"; NE, ROWS, OUT = 6, 8192, Path("results/ncore_side_fit.pt"); FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
ALL = Path("results/ncore_side_fit_all.pt"); FILE = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT   # compare and model take the file to look at
def curl(a, b, f): subprocess.run(["curl", "-sfL", "--retry", "5", "-m", "900", "-A", "python-client", "-r", f"{a}-{b}", "-o", str(f), URL], check=True); assert f.stat().st_size == b - a + 1, f
def head():
    f = P / "header.json"
    if not f.exists(): curl(0, 7, P / "n"); n = struct.unpack("<Q", (P / "n").read_bytes())[0]; curl(8, 7 + n, P / "h"); h = json.loads((P / "h").read_bytes()); h["_base"] = 8 + n; f.write_text(json.dumps(h))
    return json.loads(f.read_text())
def part(name, first, count, fetch=False):
    """`count` entries of the first dimension from `first` on"""
    h = head(); e = h[name]; f = P / f"{name}.{first}.{count}"; t = {"BF16": torch.bfloat16, "U8": torch.uint8, "F8_E4M3": torch.uint8}[e["dtype"]]; one = math.prod(e["shape"][1:]) * t.itemsize; a = h["_base"] + e["data_offsets"][0] + first * one
    if fetch: return f.exists() or curl(a, a + count * one - 1, f)
    return torch.frombuffer(bytearray(f.read_bytes()), dtype=t).view(count, *e["shape"][1:])
def fp8(b): b = b.int(); e, m = (b >> 3) & 15, (b & 7).float(); return torch.where(e == 0, m / 8 * 2. ** -6, (1 + m / 8) * torch.exp2(e.float() - 7)) * torch.where(b > 127, -1., 1.)
def best(raw, l, side): return raw.rates(l, side).argsort(descending=True, stable=True)[:NE].tolist()   # the experts the file stores with the most bits: least rounding, sharpest fit
def decode(n, q, z):
    if head()[n]["dtype"] == "U8": return FP4[torch.stack([q & 15, q >> 4], -1).flatten(1).long()] * fp8(z).repeat_interleave(16, 1)   # layers 0..19: NVFP4, one FP8 size for 16 numbers
    return fp8(q) * torch.exp2(z.float() - 127).repeat_interleave(32, 1)                                                                # layers 20..23: FP8 with a power of two for 32 numbers
def expert(l, side, e):
    """a matrix of the parent, up to one factor: [2304 output rows, inputs]"""
    n = f"model.llm.layers.{l}.mlp.experts.{'w13' if side == 'gu' else 'w2'}_weight"; return decode(n, part(n, e, 1)[0], part(n + "_scale", e, 1)[0])
def jobs(): raw = L.Raw(side="none"); return [(f"model.llm.layers.{l}.mlp.experts.{n}_weight{z}", e, 1) for l in range(24) for n, side in (("w13", "gu"), ("w2", "dn")) for e in best(raw, l, side) for z in ("", "_scale")] + [(f"model.llm.layers.{l}.attn.{n}.weight", 0, c) for l in range(24) for n, c in (("wq_du", 3072), ("wo_ud", 2304))] + [(f"model.llm.{n}.weight", 1000, ROWS) for n in ("embed", "unembed")]
def lloyd(bits):
    N = torch.distributions.Normal(torch.tensor(0., dtype=torch.double), torch.tensor(1., dtype=torch.double)); n = 1 << bits; x = N.icdf((torch.arange(n, dtype=torch.double) + .5) / n); d = lambda t: torch.exp(-t * t / 2) / math.sqrt(2 * math.pi)
    for i in range(200000):
        b = (x[1:] + x[:-1]) / 2; lo, hi = torch.cat([torch.tensor([-40.], dtype=torch.double), b]), torch.cat([b, torch.tensor([40.], dtype=torch.double)]); y = (d(lo) - d(hi)) / (N.cdf(hi) - N.cdf(lo)); move = float((y - x).abs().max()); x = y
        if move < 1e-12: break
    return ((x - x.flip(0)) / 2).float()
unit = lambda X: X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
def signs(pairs, h):
    """pairs [(W, S)] -> signs [n], first O, share of the energy in the first singular vector (1 = perfect, about 1 / sqrt(b) or less for unrelated matrices)"""
    n = pairs[0][0].shape[1]; b = n // h; M = sum(unit(W).T @ unit(S) for W, S in pairs); H = L.fwht(torch.eye(h), h) * math.sqrt(h); V = torch.einsum("aibk,ik->abi", M.view(b, h, b, h), H); s, O, q = [], [], []
    for a in range(b): U, D, Vh = torch.linalg.svd(V[a], full_matrices=False); f = torch.sign(Vh[0, 0]); s.append(torch.sign(Vh[0]) * f); O.append(U[:, 0] * f); q.append(float(D[0] ** 2 / (D ** 2).sum()))
    return torch.cat(s), torch.stack(O), min(q)
def matrix(pairs, s, h, O0):
    b = len(s) // h; A = torch.zeros(b, b, dtype=torch.double); B = A.clone()
    for W, S in pairs:   # rows that agree well count more: weight c^2 / (1 - c^2), c = cosine under the first O
        c = (L.rotate(unit(W), s, O0) * unit(S)).sum(1).clamp(0, .9999); w = (c.square() / (1 - c.square())).sqrt()[:, None]; X = (L.fwht(unit(W) * s, h) * w).view(-1, b, h).transpose(1, 2).reshape(-1, b); Y = (unit(S) * w).view(-1, b, h).transpose(1, 2).reshape(-1, b); A += (X.T @ X).double(); B += (X.T @ Y).double()
    Z = torch.linalg.solve(A, B); U, D, Vh = torch.linalg.svd(Z); return (U @ Vh).float(), D
def solve(pairs, h):
    s, O0, q = signs(pairs, h); U, _, Vh = torch.linalg.svd(O0); O, _ = matrix(pairs, s, h, U @ Vh); O, D = matrix(pairs, s, h, O); W, S = pairs[0]; X = unit(L.rotate(W, s, O)); return s, O, q, float((X * unit(S)).sum(1).mean()), D
def fit():
    lev = {b: lloyd(b) for b in (3, 4, 5)}; [print(b, "bits:", [round(float(x), 5) for x in lev[b][1 << (b - 1):]]) for b in lev]; none = lambda n, b, k: dict(sign=torch.ones(k, n, dtype=torch.int8), O=torch.eye(b).expand(k, b, b).clone())
    out = dict(gu=none(2304, 9, 24), dn=none(1152, 9, 24), attn=none(2304, 9, 24), o=none(3072, 3, 24), embed=none(2304, 9, 1), head=none(2304, 9, 1), nf=lev, ternary={k: v[0] for k, v in torch.load("results/rounding_levels.pt", weights_only=True).items()}); torch.save(out, OUT); raw = L.Raw(side=OUT); order = None   # no rotation is known at this point
    for l in range(24):
        G, B = best(raw, l, "gu"), best(raw, l, "dn"); stored = [raw.expert(l, "gu", e, rotated=True) for e in G]; mine = [expert(l, "gu", e) for e in G]
        if order is None:  # how gate and up lie in the parent's matrix is found once: only the right order gives rank one
            R = torch.arange(2304); T = {"gate, up": R, "up, gate": R.roll(1152), "gate and up in turn": R.view(1152, 2).T.reshape(-1), "up and gate in turn": R.view(1152, 2).flip(1).T.reshape(-1)}; q = {k: signs([(m[i], s) for m, s in zip(mine, stored)], 256)[2] for k, i in T.items()}; order = T[max(q, key=q.get)]; print("order of the parent's rows:", {k: round(v, 3) for k, v in q.items()})
        for key, pairs, h in (("gu", [(m[order], s) for m, s in zip(mine, stored)], 256), ("dn", [(expert(l, "dn", e), raw.expert(l, "dn", e, rotated=True)) for e in B], 128), ("attn", [(part(f"model.llm.layers.{l}.attn.wq_du.weight", 0, 3072).float(), raw.attn(l, "q", rotated=True))], 256), ("o", [(part(f"model.llm.layers.{l}.attn.wo_ud.weight", 0, 2304).float(), raw.attn(l, "o", rotated=True))], 1024)):
            s, O, q, c, D = solve(pairs, h); out[key]["sign"][l], out[key]["O"][l] = s.to(torch.int8), O; print(f"layer {l:2d} {key:4s} rank one {q:.4f}, rows of parent and file after the rotation agree by {c:.4f} (cosine), singular values before the last step {float(D[-1]):.4f}..{float(D[0]):.4f}", flush=True); assert q > .8 and c > .7, "not found"
    for key, name in (("embed", "embed"), ("head", "unembed")): i = torch.arange(1000, 1000 + ROWS); s, O, q, c, D = solve([(part(f"model.llm.{name}.weight", 1000, ROWS).float(), raw.vocab_rows(key, i, rotated=True))], 256); out[key]["sign"][0], out[key]["O"][0] = s.to(torch.int8), O; print(f"{key}: rank one {q:.4f}, cosine {c:.4f}"); assert q > .8 and c > .7, "not found"
    torch.save(out, OUT); print("FIT-OK")
def add(AB, W, S, s, h, O0):
    """adds the rows of one pair to the sums of the least squares"""
    b = len(s) // h; c = (L.rotate(unit(W), s, O0) * unit(S)).sum(1).clamp(0, .9999); w = (c.square() / (1 - c.square())).sqrt()[:, None]; X = (L.fwht(unit(W) * s, h) * w).view(-1, b, h).transpose(1, 2).reshape(-1, b); Y = (unit(S) * w).view(-1, b, h).transpose(1, 2).reshape(-1, b); AB[0] += (X.T @ X).double(); AB[1] += (X.T @ Y).double()
def near(AB): U, _, Vh = torch.linalg.svd(torch.linalg.solve(*AB)); return (U @ Vh).float()
def big(l): return [(f"model.llm.layers.{l}.mlp.experts.{n}_weight{z}", e, 32) for n in ("w13", "w2") for z in ("", "_scale") for e in range(0, 128, 32)]
def sharpen():
    from concurrent.futures import ThreadPoolExecutor as T; out = torch.load(OUT, weights_only=True); raw = L.Raw(side=OUT); order = torch.arange(2304).view(1152, 2).T.reshape(-1); pool = T(4); zero = lambda b: [torch.zeros(b, b, dtype=torch.double), torch.zeros(b, b, dtype=torch.double)]; rows = 65536
    get = lambda l: [pool.submit(part, *j, fetch=True) for j in big(l)]; more = [(f"model.llm.layers.{l}.attn.{n}.weight", 0, c) for l in range(24) for n, c in (("wk_dv", 1024), ("wv_dv", 1024), ("wr_du", 384))] + [(f"model.llm.{n}.weight", 1000, rows) for n in ("embed", "unembed")]; list(pool.map(lambda j: part(*j, fetch=True), more))
    for key, name in (("embed", "embed"), ("head", "unembed")):
        s, O0 = out[key]["sign"][0].float(), out[key]["O"][0].clone(); AB = zero(9); P0 = part(f"model.llm.{name}.weight", 1000, rows)
        for a in range(0, rows, 8192): add(AB, P0[a:a + 8192].float(), raw.vocab_rows(key, torch.arange(1000 + a, 1000 + a + 8192), rotated=True), s, 256, O0)
        out[key]["O"][0] = near(AB); print(f"{key}: moved by {float((out[key]['O'][0] - O0).norm() / O0.norm()):.1e}", flush=True)
    jobs_ = get(0)
    for l in range(24):
        [j.result() for j in jobs_]; jobs_ = get(l + 1) if l < 23 else []; moved = []
        for key, h, b in (("gu", 256, 9), ("dn", 128, 9)):
            s, O0, AB = out[key]["sign"][l].float(), out[key]["O"][l].clone(), zero(b); n = f"model.llm.layers.{l}.mlp.experts.{'w13' if key == 'gu' else 'w2'}_weight"
            for a in range(0, 128, 32):
                Q, Z = part(n, a, 32), part(n + "_scale", a, 32)
                for e in range(32): W = decode(n, Q[e], Z[e]); add(AB, W[order] if key == "gu" else W, raw.expert(l, key, a + e, rotated=True), s, h, O0)
            out[key]["O"][l] = near(AB); moved.append(float((out[key]["O"][l] - O0).norm() / O0.norm()))
        for key, h, b, parts in (("attn", 256, 9, (("q", "wq_du", 3072), ("k", "wk_dv", 1024), ("v", "wv_dv", 1024), ("rel", "wr_du", 384))), ("o", 1024, 3, (("o", "wo_ud", 2304),))):
            s, O0, AB = out[key]["sign"][l].float(), out[key]["O"][l].clone(), zero(b)
            for k, n, c in parts: W = part(f"model.llm.layers.{l}.attn.{n}.weight", 0, c).float(); p = raw.nf(l, k); W = W if p.A is None else W - p.A.float() @ p.B.float(); S = raw.attn(l, k, rotated=True); c0 = float((unit(L.rotate(W, s, O0)) * unit(S)).sum(1).mean()); assert W.shape == S.shape and c0 > .9, (k, W.shape, S.shape, c0); add(AB, W, S, s, h, O0)
            out[key]["O"][l] = near(AB); moved.append(float((out[key]["O"][l] - O0).norm() / O0.norm()))
        [(P / f"{n}.{a}.{c}").unlink() for n, a, c in big(l)]; print(f"layer {l:2d} moved by: gate and up {moved[0]:.1e}, down {moved[1]:.1e}, attention {moved[2]:.1e}, its output {moved[3]:.1e}", flush=True)
    torch.save(out, ALL); print("SHARPEN-OK", ALL)
def compare():
    a, b = (torch.load(f, weights_only=True) for f in ("results/ncore_side.pt", FILE)); bad = 0
    for k in ("gu", "dn", "attn", "o", "embed", "head"): d = a[k]["sign"] != b[k]["sign"]; e = (a[k]["O"] - b[k]["O"]).flatten(1).norm(dim=1) / a[k]["O"].flatten(1).norm(dim=1); bad += int(d.sum()); print(f"{k:5s} signs that differ {int(d.sum())} of {d.numel()} | mixing matrix, relative difference: median {float(e.median()):.1e}, largest {float(e.max()):.1e} (this is also the relative error it adds to every decoded matrix)")
    for q in (3, 4, 5): print(f"{q} bits: levels differ by at most {float((a['nf'][q] - b['nf'][q]).abs().max()):.1e}")
    print("COMPARE-OK" if not bad else "COMPARE-FAILED")
def model():
    from cuda_engine.engine import ref; from cuda_engine.tests import golden; import gc
    for f in [Path(x) for x in sys.argv[2:]] or [Path("results/ncore_side.pt"), OUT]:   # no names: the old file first, the control (what this check gives when nothing changed). About 35 s a file
        r = ref.Ref(L.Raw(device="cuda", side=f)); K, T = [], []
        for p in range(3):
            t = golden.tokens(p).tolist(); b = golden.load(48, "logits", p).cuda().float(); r.reset(); a = r.run(t, last=len(b)).float(); assert len(b) == len(t); y = b.log_softmax(-1); K.append((y.exp() * (y - a.log_softmax(-1))).sum(-1)); T.append(a.argmax(-1) == b.argmax(-1))
        print(f"{f}: KL to the golden logits, mean of prompts 0, 1, 2: {', '.join(f'{float(k.mean()):.2e}' for k in K)} | all {sum(map(len, K))} places: mean {float(torch.cat(K).mean()):.2e}, largest {float(torch.cat(K).max()):.2e} | same first choice {int(torch.cat(T).sum())}", flush=True); del r, a, b, y; gc.collect(); torch.cuda.empty_cache()
    print("FIT-MODEL-DONE")
if __name__ == "__main__":
    torch.set_num_threads(2); torch.set_grad_enabled(False); P.mkdir(parents=True, exist_ok=True); w = sys.argv[1]
    if w == "fetch": from concurrent.futures import ThreadPoolExecutor as T; head(); list(T(4).map(lambda j: part(*j, fetch=True), jobs())); print("FETCH-OK", round(sum(f.stat().st_size for f in P.iterdir()) / 1e9, 2), "GB")
    elif w == "fit": fit()
    elif w == "model": model()
    elif w == "sharpen": sharpen()
    else: compare()
