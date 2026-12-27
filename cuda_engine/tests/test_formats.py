"""test_formats.py : python -m cuda_engine.tests.test_formats [cpu | gpu [gu RATES | dn RATES | tables]]   (no word: both parts; the words after gpu take a piece, for short visits to the card: "gpu gu 4 5")
CPU part: every layout goes back to the same weights through its plain decoder, on real experts of several layers and all five rates; exact formats equal the trellis values, lossy ones report their error; files read back, damage is found.
GPU part (needs a card, under 60 s, about 1 GB): every kernel decoder is read out weight by weight (unit vectors as activations) and must equal the plain decoder; every GEMV within 1e-3 of the plain product, M = 1, 4, 8."""
import sys, os, tempfile, numpy as np, torch
from cuda_engine.engine import formats as F, loader
CPU, GPU = "cpu" in sys.argv, "gpu" in sys.argv; PICK = sys.argv[sys.argv.index("gpu") + 1:] if GPU else []; bad = 0
def say(ok, *a): global bad; bad += not ok; print("ok  " if ok else "FAIL", *a, flush=True)
raw = loader.Raw(); L = [0, 5, 6, 13, 17, 23]
def choose(side):
    """one expert for every rate, layers taken in turn"""
    o = []
    for i, r in enumerate(range(4, 9)):
        for l in L[i % 6:] + L[:i % 6]:
            e = [e for e in range(128) if raw.tiles(l, side, e).shape[-1] == 18 * r]
            if e: o.append((l, e[len(e) // 2], r)); break
    return o
def ncut(n=6):
    """n real 3-level tables of the newest cut, narrow to wide: digits, row sizes x level, signs"""
    cut = loader.Raw("models/x8_377.ncut3"); I = sorted(cut.tab, key=lambda k: int(cut.mask[k].sum())); from repack_cut import CODE; o = []
    for l, e in (I[round(j * (len(I) - 1) / (n - 1))] for j in range(n)): _, sd, k, u, sg = cut.table_parts(l, e); assert k == 3; o.append((l, e, cut.digits(l, e).to(torch.int32), (sd.float() * float(CODE[3][0][2])).half(), sg))
    return o
T = {}
for side, N in (("gu", 2304), ("dn", 1152)):
    for l, e, r in choose(side):
        t = F.tiles(raw, l, side, e); al = raw.alpha(l, side)[e].clone(); T[side, r] = (t, al, l, e)
        if GPU: continue
        v = F.values(raw, l, side, e); w = (v.float() / 36) * al.float()[:, None]; ref = raw.expert(l, side, e, rotated=True).float()
        say(float((ref - w).norm() / ref.norm()) < 1e-6, f"{side} L{l} expert {e} rate {r}: whole numbers x row size equal the loader")
        for n in ("hyb", "inst3", "i8", "w16"): b, s = F.encode(n, t, al); d = F.decode(n, b, N, r); want = F.tiles_values(t, r, F.inst3_table()).float() if n == "inst3" else v.float() / 36; say(torch.equal(d, want), f"   {n}: layout read back exactly, {b.numel() * 8 / v.numel():.3f} bits a weight")
        if r in (4, 7):
            for n in ("fp4", "nv4"): b, s = F.encode(n, t, al); d = F.decode(n, b, N) * s.float()[:, None]; er = float((d - w).pow(2).sum() / w.pow(2).sum()); say(er < .01, f"   {n}: relative squared error {er:.5f} (amplitude {er ** .5:.4f}), {b.numel() * 8 / v.numel():.3f} bits a weight")
            print(f"        int4 with a free scale per 16 weights: relative squared error {F.int4_error(v.float()):.5f}")
C = ncut()
if not GPU:
    for l, e, q, sd, sg in C:
        for way in ("tern", "tern_lut"): b = F.tern_warp(q, way); say(torch.equal(F.decode(way, b, 1152, live=q.shape[1]), q.float() - 1), f".ncut3 L{l} expert {e} width {q.shape[1]} {way}: read back exactly, {b.numel() * 8 / q.numel():.3f} bits a live weight")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        it = [((T["gu", 4][2], "gu", T["gu", 4][3]), "w16", 2304, 0, 2304, *F.encode("w16", *T["gu", 4][:2])), ((T["dn", 5][2], "dn", T["dn", 5][3]), "inst3", 1152, 5, 1152, *F.encode("inst3", *T["dn", 5][:2]))]; p = d + "/x.hot"; F.save(p, it, dict(what="test")); X = F.load(p)
        say(torch.equal(X["blob"][:it[0][5].numel()], it[0][5]) and torch.equal(X["scales"][2304:], it[1][6]) and int(X["offsets"][1]) == it[0][5].numel(), "file: saved and read back"); a = np.fromfile(p, "u1"); a[-5000] ^= 1; a.tofile(p)
        try: F.load(p); say(False, "damaged file accepted")
        except ValueError: say(True, "file: one changed bit is found")
    c = np.zeros((24, 128)); c[3, 5] = 2; c[7, 1] = 1; c[8, 1] = .5; say(F.pick(c, 10., 25, 1.)[0] == [(3, 5), (7, 1)] and F.pick(c, 10., 25, -1.)[0] == [], "hot experts: most used first, within the budget, none if nothing is saved")
M = []; slow = F.choose_hot(raw, .15, say=M.append); fast = dict(F.US, w16=dict(gu=1., dn=1.)); say(slow == [] and "none kept" in M[0], M[0]); say(0 < len(F.choose_hot(raw, .15, us=fast, say=M.append)) <= 461, "the same call with a fast hot format would pick:", M[1])
if not CPU:
    g = torch.Generator("cuda").manual_seed(0); rel = lambda a, b: float((a - b).norm() / b.norm()); off0 = torch.zeros(1, dtype=torch.int32, device="cuda")
    def dense(name, blob, N, r, live, x, sc): return (F.decode(name, blob, N, r, live).double() * sc.double()[:, None]) @ x[:live].double()
    def run(name, N, r, blob, sc, live, warp=True, rowb=0, ref=None):
        """bit for bit: 2304 unit vectors, one 'expert' per 8 or 4 of them (all point to the same bytes)"""
        want = F.decode(name, ref if ref is not None else blob, N, r, live); one = torch.ones(ROWS := 2304, device="cuda").half(); u = 8 if warp or N == 1152 else 4; G = F.Gemv(name, N, u, r, warp); got = torch.zeros(2304, live, device="cuda"); P = -(-live // u)
        for a in range(0, P, 32):
            k = min(32, P - a); x = torch.zeros(k, u, N, device="cuda"); i = torch.arange(u * k, device="cuda"); m = i + u * a < live; x.view(-1, N)[i[m], i[m] + u * a] = 1.; y = G(blob, off0.expand(k).contiguous(), one.expand(k, -1).contiguous(), x, torch.full((k,), live, dtype=torch.int32, device="cuda"), u * N, rowb); got[:, u * a:u * a + int(m.sum())] = y.reshape(u * k, 2304)[m].T
        f = 36 if name in ("hyb", "i8", "w16") else 1; d = (got - want).abs().max().item(); same = torch.equal((got * f * 8192).round(), (want * f * 8192).round()) if name in ("inst3", "nv4") else torch.equal((got * f).round(), (want * f).round()) and d * f < 1e-3
        out = [f"weight by weight: {'equal' if same else 'DIFFERENT'} (largest gap {d:.1e})"]; ok = same if name not in ("inst3", "nv4") else d < 1e-5
        for M in (1, 4, 8)[:3 if warp or N == 1152 else 2]:
            G = F.Gemv(name, N, M, r, warp); x = torch.randn(M, N, device="cuda", generator=g); x[:, live:] = 0; y = G(blob, off0, sc[None], x, torch.full((1,), live, dtype=torch.int32, device="cuda"), 0, rowb)[0]; q = max(rel(y[m].double(), dense(name, ref if ref is not None else blob, N, r, live, x[m], sc)) for m in range(M)); ok &= q < 1e-3; out.append(f"M={M} {q:.1e}")
        return ok, " ".join(out)
    if PICK: T, C = {k: v for k, v in T.items() if k[0] == PICK[0] and str(k[1]) in PICK[1:]}, C if PICK[0] == "tables" else []; assert T or C, PICK; print("part", *PICK, ":", len(T), "matrices,", len(C), "3-level tables")
    for (side, r), (t, al, l, e) in T.items():
        N = 2304 if side == "gu" else 1152; t, al = t.cuda(), al.cuda()
        for n in ("hyb", "inst3") + (("i8", "w16", "fp4", "nv4") if r == 5 else ()):
            b, sc = F.encode(n, t, al); ok, m = run(n, N, r, b, sc, N); say(ok, f"warp {n:5s} {side} L{l} e{e} r{r}: {m}")
            if n != "nv4": rb, bb = F.rows(n, t); ok, m = run(n, N, r, rb, sc, N, False, bb, b); say(ok, f"simt {n:5s} {side} L{l} e{e} r{r}: {m}")
    for l, e, q, sd, sg in C:
        q, sd = q.cuda(), sd.cuda()
        for n in ("tern", "tern_lut"): b = F.tern_warp(q, n); ok, m = run(n, 1152, 4, b, sd, q.shape[1]); say(ok, f"warp {n} L{l} e{e} width {q.shape[1]}: {m}")
        rb, bb = F.rows("tern", q=q); ok, m = run("tern", 1152, 4, rb, sd, q.shape[1], False, bb, F.tern_warp(q, "tern")); say(ok, f"simt tern L{l} e{e} width {q.shape[1]}: {m}")
        k = q.shape[1]; a = torch.randn(1, 1152, device="cuda", generator=g); y = torch.zeros(1, 1152, device="cuda"); G = F.Gemv("tern", 1152); G.mod.fn("dct_apply")((1, 4, 1), (256, 1, 1), [a, F.signbits(sg)[None].cuda(), torch.full((1,), k, dtype=torch.int32, device="cuda"), y]); w = F.dct(k, "cuda") @ (a[0, :k] * sg.cuda()).double(); d = rel(y[0, :k].double(), w); say(d < 1e-4, f"signs and DCT-II of width {k}: {d:.1e}")
print("FORMATS-TEST-OK" if not bad else f"{bad} CHECKS FAILED"); sys.exit(bool(bad))
