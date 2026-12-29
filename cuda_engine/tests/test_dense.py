"""test_dense.py : checks engine/dense.py against the plain PyTorch model engine/ref.py (decoded weights, fp32) on real weights, all 48 logical layers.
    python -m cuda_engine.tests.test_dense pack            # no GPU: packing loses nothing
    python -m cuda_engine.tests.test_dense taps            # GPU, about 1 minute: runs ref.py once on 40 tokens, saves every part's input and output to results/dense_taps.pt
    python -m cuda_engine.tests.test_dense check [layers]  # GPU: steps of 16, 8, 4, 2, 1 ... tokens; attention and experts are fed from the taps, everything else is computed by dense.py
    python -m cuda_engine.tests.test_dense golden          # GPU: the same against results/ncore_golden (tests/golden.py), also deep in a 1,500-token text
    python -m cuda_engine.tests.test_dense widths          # GPU: bit-equal results for every step width
    python -m cuda_engine.tests.test_dense big             # GPU: 17..40 tokens at once
    python -m cuda_engine.tests.test_dense head            # GPU: embedding, output layer, mask, draws, short list
    python -m cuda_engine.tests.test_dense speed           # GPU: milliseconds per launch and per token
Last line DENSE-TEST-OK, or the program stops with an error."""
import sys, time, torch
from cuda_engine.engine import dense as DN, loader as L
TAPS = "results/dense_taps.pt"; TOKENS = [976, 5030, 328, 10128, 382, 12650, 13, 623, 13648, 316, 290, 9029, 2430, 495, 261, 4590, 1299, 4878, 326, 1023, 6439, 198, 1385, 25392, 6, 220, 16, 659, 7203, 1954, 11, 1118, 382, 290, 1721, 2006, 25, 3101, 350, 2]
STEPS = [16, 8, 4, 2, 1, 1, 1, 5, 2]                                                                     # 40 tokens; 5 runs in the graph for 8
def err(a, b): a, b = a.float().flatten(1), b.float().flatten(1); return float(((a - b).norm(dim=1) / b.norm(dim=1).clamp(min=1e-12)).max())
def pack():
    """no GPU"""
    raw = L.Raw()
    for l, k in ((0, "q"), (7, "k"), (5, "o"), (8, "rel")):
        p = raw.nf(l, k); br = 64 if k == "o" else 128; w, s = DN.pack_codes(p.q, p.sc, p.bits, p.shape[1], br); c = L.low_bits(p.q, p.bits, p.shape[1]); assert torch.equal(DN.unpack_codes(w, p.bits), c) and w.numel() * 4 == p.q.numel(); assert torch.equal(s.permute(0, 2, 4, 1, 3).reshape(p.sc.shape), p.sc); print(f"pack {l}.{k}: {p.bits} bit, {p.q.numel()} bytes, exact")
    v = raw.vocab("head"); w, s = DN.pack_codes(v.q3[:256], v.s3[:256], 3, 2304, 128); assert torch.equal(DN.unpack_codes(w, 3), L.low_bits(v.q3[:256], 3, 2304)); print("pack head 3 bit: exact"); x = torch.randn(3072); sg, O = raw.rot("o", 3); y = L.fwht((x * sg), 256).view(12, 256); assert err(torch.einsum("ah,ab->bh", y, DN.mix12(O)).reshape(1, -1), L.rotate(x, sg, O)[None]) < 1e-5; print("rotation 3 x 1024 as 12 x 256: exact")
def taps():
    from cuda_engine.engine import ref as R
    raw = L.Raw(device="cuda"); r = R.Ref(raw); T = {}; keep = set("h_in xq xk xv q k v rel sink att_raw att_conv moe_in moe h_out final".split()); t = time.time(); y = r.run(TOKENS, lambda j, n, x: T.__setitem__((j, n), x.cpu().clone()) if n in keep else None, last=20); T["logits"] = y.half().cpu(); torch.save(T, TAPS); print(f"taps of {len(TOKENS)} tokens in {time.time() - t:.0f} s")
def put(ctl, **k): [ctl.__setitem__(dict(pos=0, m=1, tab=4, slot=5, flags=7)[a], b) for a, b in k.items()]
def check(layers=range(48), tol=1e-3):
    from cuda_engine import nv
    raw = L.Raw(); T = torch.load(TAPS); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); d = DN.Dense(raw, ctl, slots=2, layers=layers, head=False); worst = {}; whole = len(layers) == 48; print(f"loaded, {d.vram() / 1e6:.0f} MB")
    def run(pos, n, wide, compare=True):
        put(ctl, pos=pos, m=n); cut = lambda j, k: T[j, k][pos:pos + n].cuda(); g = nv.Direct()
        for j in layers:
            if not whole or j == 0: d.blocks_from(T, j, pos, n, whole)
            if whole and j: d.moe[:n] = cut(j - 1, "moe")
            d.add_in(g, j, wide); d.att[:n] = cut(j, "att_raw").view(n, 24, 128); d.add_mid(g, j, wide)
            if compare:
                for k, x in dict(q=d.q, k=d.k, v=d.v, rel=d.rel, sink=d.sink, moe_in=d.x).items(): e = err(x[:n], cut(j, k)); worst[k] = max(worst.get(k, (0, 0)), (e, j)); assert e < tol, (f"layer {j} pos {pos} width {wide}: {k} differs by {e:.2e}")
    p = 0
    for n in STEPS: run(p, n, min(w for w in (1, 2, 4, 8, 16) if w >= n)); p += n
    print("largest relative error of a token (error, layer):", {k: (f"{e:.1e}", j) for k, (e, j) in worst.items()})
    worst.clear(); run(24, 16, 16); print("16 tokens taken back and read again: ok"); return d, T
class Gold:
    """results/ncore_golden (tests/golden.py) with the same access as the saved taps: T[layer, name], positions counted from the first stored one"""
    def __init__(s, p): from cuda_engine.tests import golden; s.g, s.p, s.first, s.n = golden, p, golden.first(p), len(golden.load(1, "moe_in", p))
    def __getitem__(s, k): return s.g.load(k[0], k[1], s.p)
def golden(tol=1e-3):
    """all 48 logical layers on the three short golden prompts and the last 32 positions of the long one, in steps of 16, 8, 4, 2, 1 (and mixed), plus the final state"""
    from cuda_engine import nv
    raw = L.Raw(); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); d = DN.Dense(raw, ctl, slots=2, head=False); bad = []
    for p in range(4):
        T = Gold(p); worst = {}; at = 0; steps = [16, 8, 4, 2, 1, 1] * 5
        if T.first:
            for j in range(48):
                for r, k, c in ((d.ring[j].k, "k_hist", 1024), (d.ring[j].v, "v_hist", 1024), (d.ring[j].att, "att_hist", 2304), (d.ring[j].mlp, "moe_hist", 2304)): [r[1, (T.first - 3 + i) % DN.RING].copy_(T[j, k][i]) for i in range(3)]
        for n in steps:
            n = min(n, T.n - at)
            if not n: break
            wide = min(w for w in (1, 2, 4, 8, 16) if w >= n); put(ctl, pos=T.first + at, m=n, slot=1); cut = lambda j, k: T[j, k][at:at + n].cuda(); g = nv.Direct(); d.blocks_from(T, 0, at, n, True)
            for j in range(48):
                if j: d.moe[:n] = cut(j - 1, "moe")
                d.add_in(g, j, wide); d.att[:n] = cut(j, "att_raw").view(n, 24, 128); d.add_mid(g, j, wide)
                for k, x in dict(q=d.q, k=d.k, v=d.v, rel=d.rel, sink=d.sink, moe_in=d.x).items(): e = err(x[:n], cut(j, k)); worst[k] = max(worst.get(k, (0, 0, 0)), (e, j, wide))
            at += n
        print(f"golden prompt {p}, {at} positions from {T.first}: largest relative error (error, layer, width):", {k: (f"{e:.1e}", *r) for k, (e, *r) in worst.items()}); bad += [w for w in worst.values() if not w[0] < tol]
    assert not bad, bad
def widths():
    """the numbers of a token must not depend on how many tokens share its step: 48 layers on golden inputs, 48 positions, read in steps of 1, 2, 3 (in width 4), 4, 8, 16; torch.equal against steps of 1"""
    from cuda_engine import nv
    raw = L.Raw(); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); d = DN.Dense(raw, ctl, slots=6); T = Gold(2); g = nv.Direct(); names = "q k v rel sink x".split(); base = {}; differ = {}
    for i, w in enumerate((1, 2, 3, 4, 8, 16)):
        wide = min(k for k in (1, 2, 4, 8, 16) if k >= w); got = {}
        for at in range(0, 48, w):
            put(ctl, pos=at, m=w, slot=i); d.blocks_from(T, 0, at, w, True)
            for j in range(48):
                if j: d.moe[:w] = T[j - 1, "moe"][at:at + w].cuda()
                d.add_in(g, j, wide); d.att[:w] = T[j, "att_raw"][at:at + w].cuda().view(w, 24, 128); d.add_mid(g, j, wide); [got.setdefault((n, j), []).append(getattr(d, n)[:w].clone()) for n in names]
            d.moe[:w] = T[47, "moe"][at:at + w].cuda(); d.add_head(g, wide); got.setdefault(("final", 48), []).append(d.final[:w].clone()); got.setdefault(("logits", 48), []).append(d.head.logits[:w].clone())
        got = {k: torch.cat(v) for k, v in got.items()}
        if not base: base = got; continue
        bad = sorted({(k[1], k[0]) for k in got if not torch.equal(got[k], base[k])}); differ[w] = bad; print(f"steps of {w}: {len(got) - len(bad)} of {len(got)} results bit-equal to steps of 1", bad[:6], f"largest difference of a logit {float((got['logits', 48] - base['logits', 48]).abs().max()):.1e}")
    assert not any(differ.values())
def big(ways=(0, 33, 32, 22), tol=1e-3):
    """the path for more than 16 tokens on all 48 layers: one piece of 40 tokens, then 17 + 23 (states carried over by the rings). ways: 0 = plain FMA, else the digits of the products on the tensor cores (csrc/prefill.cuh)"""
    from cuda_engine import nv
    raw = L.Raw(); T = torch.load(TAPS); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); d = DN.Dense(raw, ctl, slots=1, mmax=64, head=False)
    for way in ways:
        d.mma = way > 0; d.digits = way or d.digits; d.mods.clear(); worst = {}
        for a, b in ((0, 40), (0, 17), (17, 40)):
            n = b - a; put(ctl, pos=a, m=n); cut = lambda j, k: T[j, k][a:b].cuda(); g = nv.Direct(); d.blocks_from(T, 0, a, n, True)
            for j in range(48):
                if j: d.moe[:n] = cut(j - 1, "moe")
                d.add_in(g, j, n); d.att[:n] = cut(j, "att_raw").view(n, 24, 128); d.add_mid(g, j, n)
                for k, x in dict(q=d.q, k=d.k, v=d.v, rel=d.rel, sink=d.sink, moe_in=d.x).items(): e = err(x[:n], cut(j, k)); worst[k] = max(worst.get(k, (0, 0)), (e, j))
        print("many tokens,", f"tensor cores, digits {way}:" if way else "plain FMA:", {k: (f"{e:.1e}", j) for k, (e, j) in worst.items()}); assert max(worst.values())[0] < tol
def many(sizes=((17, 40, 100), (19, 18, 17, 33, 64, 20, 21, 32), (300, 210)), room=640):
    """several prompts in one launch (shared=True) against each one alone: torch.equal for all outputs, states and logits. Real weights, random inputs in place of attention and experts; every chat has read 5 to 30 tokens before. Padding rows must stay finite"""
    from cuda_engine import nv
    raw = L.Raw(); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); d = DN.Dense(raw, ctl, slots=9, mmax=room, many=8); g = nv.Direct(); G = torch.Generator(device="cuda").manual_seed(3); bad = 0; R = [x for r in d.ring.values() for x in vars(r).values()]; init = [torch.randn(x.shape, device="cuda", generator=G) for x in R]
    names = "q k v rel sink x".split(); hidden = [d.E, d.H6, d.H12[2], d.H18, d.F[0], d.F[1], d.R, d.moe]
    label = ["embedding"] + [f"{n} of layer {j}" for j in range(48) for n in names] + ["logits"] + [f"kept state {i}" for i in range(8)] + [f"ring {i}" for i in range(len(R))]
    def first(a, b): i = next((i for i, (x, y) in enumerate(zip(a, b)) if not torch.equal(x, y)), None); return "" if i is None else f"{label[i]}, rows {(a[i] != b[i]).reshape(len(a[i]), -1).any(1).nonzero().flatten().tolist()[:12]}, largest difference {float((a[i] - b[i]).abs().max() / a[i].abs().max()):.1e} of the largest value"
    def run(m, rows, shared):
        """rows: [(chat, first row)] -> outputs of every chat after all 48 layers, logits, states"""
        [x.copy_(y) for x, y in zip(R, init)]; d.E.fill_(9); d.ids.zero_(); [d.ids[a:a + len(T[c])].copy_(T[c]) for c, a in rows]; out = {c: [] for c, _ in rows}; d.add_embed(g, m); used = max(a + len(T[c]) for c, a in rows)
        def fill(x, seed): x[:m].zero_(); [x[a:a + len(T[c])].copy_(torch.randn((512, *x.shape[1:]), device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed * 100 + c))[:len(T[c])]) for c, a in rows]
        for j in range(48):
            if j: fill(d.moe, 2 * j)
            d.add_in(g, j, m, **shared); [out[c].append(getattr(d, n)[a:a + len(T[c])].clone()) for c, a in rows for n in names[:5]]
            if shared: assert all(bool(getattr(d, n)[:m].isfinite().all()) for n in names[:5]), f"layer {j}: a row is not finite"
            fill(d.att, 2 * j + 1); d.add_mid(g, j, m, **shared); [out[c].append(d.x[a:a + len(T[c])].clone()) for c, a in rows]
            if shared: assert bool(d.x[:m].isfinite().all()), f"layer {j}: the experts' input is not finite"
        fill(d.moe, 96); d.add_head(g, m, **shared); [out[c].append(d.head.logits[i].clone()) for i, (c, _) in enumerate(rows)]; [out[c].extend(x[a:a + len(T[c])].clone() for x in hidden) for c, a in rows]; [out[c].extend(x[c].clone() for x in R) for c, _ in rows]; return out, [x[8].clone() for x in R]
    for S in sizes:
        T = [torch.randint(0, 200000, (n,), dtype=torch.int32, device="cuda", generator=G) for n in S]; before = [5 + 25 * c // max(1, len(S) - 1) for c in range(len(S))]; alone = {}
        for c, t in enumerate(T): m = next(w for w in (32, 64, 128, 256, 512) if w >= len(t)); ctl.zero_(); ctl[0], ctl[1], ctl[5], ctl[8] = before[c], len(t), c, -1; alone[c] = run(m, [(c, 0)], {})[0][c]
        for order in (list(range(len(S))), list(range(len(S)))[::-1]):
            at, rows = 0, []
            for c in order: rows.append((c, at)); at += -(-len(T[c]) // 32) * 32
            m = -(-max(at, 128) // 64) * 64; ctl.zero_(); ctl[1], ctl[4], ctl[8] = m, 1, -1; d.tok.zero_(); d.tok[:, 3] = 1; d.last.fill_(-1)
            for i, (c, a) in enumerate(rows): n = len(T[c]); d.tok[a:a + n] = torch.stack([torch.full((n,), c), torch.arange(before[c], before[c] + n), torch.full((n,), a), torch.zeros(n)], 1).int().cuda(); d.last[i] = a + n - 1
            both, free = run(m, rows, dict(shared=True)); diff = {c: sum(not torch.equal(x, y) for x, y in zip(alone[c], both[c])) for c in alone}; touched = sum(not torch.equal(x, y[8]) for x, y in zip(free, init)); bad += sum(diff.values()) + touched
            print(f"prompts of {S}, order {order}, {m} rows: tensors that differ from the prompt alone, a chat: {diff} of {len(alone[0])}; states of a chat that was not in it changed: {touched}", flush=True)
            [print(f"  first difference of chat {c}: {w}", flush=True) for c in alone if (w := first(alone[c], both[c]))]
    assert not bad
def head(tol=1e-3):
    from cuda_engine import nv
    raw = L.Raw(); T = torch.load(TAPS); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); d = DN.Dense(raw, ctl, layers=[47]); g = nv.Direct(); H = d.head; print(f"embedding + output layer + one layer: {d.vram() / 1e6:.0f} MB")
    v = raw.vocab("embed"); pick = torch.cat([(v.tier == t).nonzero().flatten()[torch.tensor([0, 777, 5000, -1])] for t in range(3)] + [torch.tensor([200000, 200020, 200057, 13])]); W = raw.vocab_rows("embed", pick); n = raw.side("embed_tokens.embed_norm.weight"); W = W * torch.rsqrt(W.square().mean(1, keepdim=True) + 1e-6) * n
    d.ids[:16] = pick.int(); put(ctl, pos=0, m=16); d.add_embed(g, 16); e = err(d.E[:16].cpu(), W); print(f"embedding, 16 rows of all four kinds: {e:.1e}"); assert e < tol
    for m, a in ((16, 20), (8, 20), (4, 20), (2, 20), (1, 20), (3, 30)):
        w = min(x for x in (1, 2, 4, 8, 16) if x >= m); put(ctl, pos=a, m=m); d.blocks_from(T, 47, a, m); d.R[:m] = T[47, "att_conv"][a:a + m].cuda() + T[47, "h_in"][a:a + m].cuda(); d.moe[:m] = T[47, "moe"][a:a + m].cuda()
        r = d.ring[47].mlp; [r[0, p % DN.RING].copy_(T[47, "moe"][p]) for p in range(a - 3, a)]; d.add_head(g, w); y = H.logits[:m]; t = T["logits"][a - 20:a - 20 + m].float().cuda(); e1, e2 = err(d.final[:m], T[48, "final"][a:a + m].cuda()), err(y, t)
        ref = T[48, "final"][a:a + m].float(); print(f"output layer, width {w}: final state {e1:.1e}, logits {e2:.1e} (reference saved in fp16)"); assert e1 < tol and e2 < tol and H.winners(m) == y.argmax(1).tolist()
    put(ctl, pos=30, m=1); d.add_head(g, 1); y = H.logits[0].clone(); keep = torch.randperm(DN.V)[:5000].cuda(); bits = torch.zeros(6252 * 32, dtype=torch.long, device="cuda"); bits[keep] = 1; w = (bits.view(-1, 32) << torch.arange(32, device="cuda")).sum(1); H.mask[0] = torch.where(w >= 1 << 31, w - (1 << 32), w).int(); put(ctl, flags=1, pos=30, m=1); d.add_head(g, 1); z = H.logits[0]; assert int((z > -1e9).sum()) == 5000 and H.winners(1)[0] == int(keep[y[keep].argmax()]) and torch.equal(z[keep], y[keep]); print("grammar mask: ok")
    put(ctl, flags=0, m=1); short = torch.randperm(DN.V)[:16384]; before = d.vram(); S = DN.Head(d, raw, short); d.add_head(g, 1); y = H.logits[0].clone(); S.add(g, 1); assert err(S.logits[:1], y[short.cuda()][None]) < 1e-5 and S.winners(1)[0] == int(y[short.cuda()].argmax()); print(f"short list of 16,384 tokens: same logits, {(d.vram() - before) / 1e6:.0f} MB with its result buffers")
    # draws: limits against a sort, shares against the softmax
    for T_, p, k in ((1., .9, 0), (.7, .5, 0), (1.3, 0., 40), (1., .95, 20), (1., 0., 0)):
        q = y / T_; s, i = q.sort(descending=True); s = s[:k] if k else s; c = s.softmax(0).cumsum(0); n = int((c < p).sum()) + 1 if p else len(s); H.how[0] = torch.tensor([1 / T_, 0, p, k]); H.add_choose(g, 1, 20); got = int((y >= H.how[0, 1]).sum()); assert H.topi[0].tolist() == i[:20].tolist() or torch.equal(H.topv[0], y[i[:20]]), "top 20"; assert abs(got - n) <= max(1, int((y == y[i[n - 1]]).sum())), (got, n)
        N = 2000; hits = []; [(H.seed.__setitem__((0, 0), a), H.add_choose(g, 1), hits.append(H.winners(1)[0])) for a in range(N)]; f = torch.bincount(torch.tensor(hits), minlength=DN.V).float() / N; want = q.masked_fill(y < H.how[0, 1], -torch.inf).softmax(0).cpu(); far = float((f - want).abs().max()); print(f"draws T={T_} top_p={p} top_k={k}: {n} tokens kept by a sort, {got} by the kernel; largest gap of a token's share in {N} draws {far:.3f}"); assert far < .05 and all(want[h] > 0 for h in hits)
def regs():
    from cuda_engine import nv
    d = DN.Dense.__new__(DN.Dense); d.mods = {}; torch.cuda.init()
    for m in (1, 2, 4, 8, 16): print(m, {k: d.resources(k, m) for k in ("attn_in", "attn_out", "head")})
    print({k: d.resources(k, 1) for k in ("head_in", "big_mix", "big_down", "big_up", "big_done", "big_side", "big_o", "prod_low", "prod_int", "prod_fma", "big_post")})
def speed(widths=(1, 2, 4, 8, 16), many=(512, 2048), n=60):
    from cuda_engine import nv
    raw = L.Raw(); ctl = torch.zeros(16, dtype=torch.int32, device="cuda"); d = DN.Dense(raw, ctl, mmax=max((16, *many)), slots=1); print(f"dense part on the GPU: {d.vram() / 1e6:.0f} MB"); [x.normal_() for x in (d.att, d.moe, d.E)]; loop = lambda f: [f(j) for j in range(48)]
    print("| tokens | 48 x attn_in | 48 x attn_out | embedding | output layer | all, one graph | per token |\n|---|---|---|---|---|---|---|")
    for m in (*widths, *many):
        for d.mma in ((True, False) if m > 16 else (True,)):
            put(ctl, pos=100, m=m); t = []
            for f in (lambda g: loop(lambda j: d.add_in(g, j, m)), lambda g: loop(lambda j: d.add_mid(g, j, m)), lambda g: d.add_embed(g, m), lambda g: d.add_head(g, m), lambda g: (d.add_embed(g, m), loop(lambda j: (d.add_in(g, j, m), d.add_mid(g, j, m))), d.add_head(g, m))): g = nv.Graph(); f(g); g.done(); t.append(nv.time_ms(g.launch, n if m <= 16 else 5, 5 if m <= 16 else 1))
            print(f"| {m}{'' if m <= 16 else ' tensor cores' if d.mma else ' plain FMA'} | " + " | ".join(f"{x:.3f}" for x in t) + f" | {t[-1] / m:.3f} |")
if __name__ == "__main__":
    a = sys.argv[1:]; what = a[0] if a else "check"; torch.set_grad_enabled(False); {"pack": pack, "taps": taps, "big": big, "many": many, "golden": golden, "widths": widths, "head": head, "speed": speed, "regs": regs, "check": lambda: check(eval(a[1]) if len(a) > 1 else range(48))}[what](); print("DENSE-TEST-OK")
