"""the memory of the attention layers against plain PyTorch. python -m cuda_engine.tests.test_kv [part ...] ; parts: exact, ring, tiers, back, vq, widths, cuts, mix. About 3 GB of GPU memory.
Inputs are random but shaped like the real ones: keys clipped to length 22.6, values of length sqrt(128), bias profiles and sinks of real size."""
import sys, torch
from cuda_engine import nv
from cuda_engine.engine import kv_cache as K
dev = "cuda"; ok = True
def say(name, got, lim):
    global ok; good = got <= lim; ok &= good; print(f"{'ok  ' if good else 'FAIL'} {name}: {got:.4g} (limit {lim:g})", flush=True)
def plain(q, k, v, rel, sink, bank, p0, slide, near=K.NEAR, low=0, store=torch.Tensor.half):
    """reference in fp64: q [m,24,128] at positions p0.., k, v [n,8,128] = everything from position 0, as `store` gives them back (fp16); what that loses is added for tokens nearer than `near` to the query and not before `low`; bank [16,1024]"""
    o = []; n = len(k); P = torch.arange(n, device=q.device); three = lambda t: t.double().repeat_interleave(3, 1); kh, vh = three(store(k)), three(store(v)); kl, vl = three(k) - kh, three(v) - vh; bank = bank.double()
    for a in range(0, len(q), 64):
        x, y = q[a:a + 64].double(), rel[a:a + 64].double(); d = torch.arange(p0 + a, p0 + a + len(x), device=q.device)[:, None] - P[None]; c = (d < near) & (P[None] >= low)
        s = (torch.einsum("mhd,nhd->hmn", x, kh) + torch.einsum("mhd,nhd->hmn", x, kl) * c) * 128 ** -.5 + torch.einsum("mhr,rmn->hmn", y, bank[:, d.clamp(0, 1023)] * ((d >= 0) & (d < 1024)))
        w = torch.cat([s.masked_fill((d < 0) | (d >= (1024 if slide else 1 << 30)), -torch.inf), sink[a:a + 64].double().T[..., None]], -1).softmax(-1)[..., :-1]; o.append(torch.einsum("hmn,nhd->mhd", w, vh) + torch.einsum("hmn,nhd->mhd", w * c, vl))
    return torch.cat(o).float()
class World:
    """one sequence of n tokens for one sliding and one full layer: inputs, and the reference output of any part of it"""
    def __init__(s, n, seed=0):
        g = torch.Generator(dev).manual_seed(seed); r = lambda *a: torch.randn(*a, device=dev, generator=g); s.bank = (r(24, 16, 1024) * .3).half().float(); c = r(1, 8, 128) * .8
        s.k = r(n, 8, 128) + c; s.k *= (22.627 / s.k.norm(dim=-1, keepdim=True)).clamp(max=1) * (.7 + .3 * r(n, 8, 1).sigmoid()) * 1.; s.v = r(n, 8, 128) + c.flip(-1); s.v *= 128 ** .5 / s.v.norm(dim=-1, keepdim=True)
        s.q = r(n, 24, 128); near = torch.randint(0, 1 << 30, (n, 24), device=dev, generator=g) % torch.arange(1, n + 1, device=dev)[:, None]; s.q = .6 * s.q + .25 * s.k[near, torch.arange(24, device=dev) // 3]      # every query looks for one earlier key
        s.rel = r(n, 24, 16) * .5; s.sink = r(n, 24) * 2
    def want(s, a, b, j, k=None, v=None, **o): k = s.k if k is None else k; v = s.v if v is None else v; return plain(s.q[a:b], k[:b], v[:b], s.rel[a:b], s.sink[a:b], s.bank[K.stored(j)], a, j not in K.FULL, **o)
def run(kv, w, i, a, b, js, width=None, k=None, v=None):
    """tokens a..b of world w into sequence i; returns {j: output}"""
    n = b - a; m = width if width and width >= n else n if n <= 16 else (n + 31) // 32 * 32; pad = lambda t: torch.cat([t[a:b], torch.zeros(m - n, *t.shape[1:], device=dev)]) if m > n else t[a:b].contiguous(); x = [pad(t) for t in (w.q, w.k if k is None else k, w.v if v is None else v, w.rel, w.sink)]; R = {}
    kv.begin([(i, n)]); g = nv.Direct()
    for j in js:
        o = torch.full((m, 24, 128), 7., device=dev); kv.add_attend(g, j, *x, o, m); R[j] = o[:n]
        if m > 16: kv.add_append(g, j, x[1], x[2], m)
    kv.end([(i, n)]); return R
def err(a, b): return ((a - b).norm() / b.norm()).item()
def each(a, b): return (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)      # one number a token
def exact():
    """16-bit history: the only error left is that of the fp16 halves of older keys and values, which the reference has too. A single rounding of q, bias or weights to fp16 costs 3e-5 to 1e-4 and fails here"""
    js = [2, 5]; w = World(5000)
    for kind in ("fp32 yardstick", "tensor cores"):
        kv = K.KV(w.bank, max_ctx=8192, slots=3, exact=kind[0] == "f")
        for name, cuts in (("single tokens from nothing", [1] * 80), ("groups of 2, 4, 8, 16", [2, 4, 8, 16] * 6), ("prompt of 40, then steps", [40, 1, 3, 16, 7, 1]), ("prompt pieces and steps past the window", CUTS)):
            i = kv.new(); a = 0; e = {}
            for n in cuts:
                R = run(kv, w, i, a, a + n, js, width=steps(n)); o = {} if kind[0] == "t" else dict(low=a) if n > 16 else dict(near=0)      # the yardstick keeps no lost halves
                for j in js: e.setdefault((j, n > 16), []).append(each(R[j], w.want(a, a + n, j, **o)))
                a += n
            kv.free(i)
            for (j, p), x in e.items(): x = torch.cat(x); t = f"{kind}, {name}, {'full' if j == 5 else 'sliding'} layer, {'pieces' if p else 'steps'}"; say(t + ", median token", x.median().item(), 2e-6); say(t + ", worst token", x.max().item(), 2e-5)
def tiered(x, bits, est, E):
    """what a full layer holds: 64 first tokens and everything from E on as fp16, sealed blocks between"""
    y = x.half().float().clone(); y[64:E] = K.sim(y[64:E], bits, est); return y
CUTS = [2048, 1, 16, 5, 1500, 1, 8, 60, 2, 900, 1]
def ring():
    w = World(5000)
    for codec, lim in (("int8", 2e-2), ("int4", 2e-1)):
        kv = K.KV(w.bank, max_ctx=8192, ring=codec); i = kv.new(); a = 0; e = 0
        x = []
        for n in CUTS: R = run(kv, w, i, a, a + n, [2], width=steps(n)); e = max(e, err(R[2], w.want(a, a + n, 2))); codec == "int8" and x.append(each(R[2], w.want(a, a + n, 2, store=K.int8))); a += n
        if x: say("int8 rings with the last tokens exact against the same in PyTorch, median token", torch.cat(x).median().item(), 2e-6)
        say(f"{codec} rings against 16-bit history, worst piece", e, lim)
def tiers():
    w = World(6000)
    for mode in ("tq2", "tq2.5", "tq3", "tq3.5", "tq4", "tq4.5", "tq3,2", "tq3+est", "tq3+dyn"):
        base, _, more = mode.partition("+"); est = more == "est"; pl = [dict(c, **({more: 1} if more else {})) for c in K.plan(base)]; kv = K.KV(w.bank, max_ctx=8192, mode=pl); i = kv.new(); a = 0; e = q = 0; c = pl[0]
        for n in ([16] * 80 + [1, 5, 8] if est else CUTS):
            R = run(kv, w, i, a, a + n, [5], width=steps(n))[5]; E = max(64, (a - 256) // 64 * 64)
            e = max(e, err(R, w.want(a, a + n, 5, tiered(w.k, c["k"], est, E), tiered(w.v, c["v"], est, E)))); q = max(q, err(R, w.want(a, a + n, 5))); a += n
        say(f"{mode}: kernels against the same codes in PyTorch", e, 5e-3); print(f"     {mode}: error of the attention output against 16-bit history {q:.3f}, {kv.page / (64 * 8 * 2 * 8 * 128) * 8:.3f} bits a number")
def widths():
    """the output of a token is bit for bit the same in steps of 1, 2, 4, 8 and 16 tokens, alone or beside another chat; the range crosses the point where a block changes from the plain store to sealed codes"""
    w, z = World(2600), World(2600, 1); z.bank = w.bank; js = [2, 5, 11, 23, 35]; bk = {(0, x, 4, 1): K.vq_train(torch.stack([getattr(w, x)[:2048]] * 3, 1), 4, 1, 3) for x in "kv"}; t3 = K.plan("tq3")
    for name, mode, ring in (("fp16", "fp16", "fp16"), ("tq3, int8 rings", "tq3", "int8"), ("tq4.5,2.5, int4 rings", "tq4.5,2.5", "int4"), ("LoopVQ", [dict(vq=0, p=(f - 1) // 2, k=(4, 1), v=(4, 1)) if f in (1, 3, 5) else t3[f] for f in range(8)], "fp16")):
        kv = K.KV(w.bank, max_ctx=4096, mode=mode, ring=ring, slots=3, books=bk); a = kv.new(); bad = 0
        for P in (0, 8, 50, 56, 63, 300, 310, 1016, 1030, 2361):
            if P > kv.length(a): run(kv, w, a, kv.length(a), P, js, 32 if P - kv.length(a) > 16 else 16)
            R = {}
            for m in (1, 2, 4, 8, 16): t = kv.fork(a); o = [run(kv, w, t, P + x, P + x + m, js, m) for x in range(0, 16, m)]; R[m] = {j: torch.cat([y[j] for y in o]) for j in js}; kv.free(t)
            for m in (2, 4, 8, 16):
                for j in js: n = (R[m][j] != R[1][j]).any(-1).any(-1).sum().item(); bad += n; n and print(f"     {name}, position {P}, layer {j}: {n} of 16 tokens differ between steps of {m} and 1 (relative {err(R[m][j], R[1][j]):.1e})")
            t, u = kv.fork(a), kv.new(); run(kv, z, u, 0, 100, js); x = [torch.cat([getattr(w, y)[P:P + 4], getattr(z, y)[100:104]]) for y in ("q", "k", "v", "rel", "sink")]; kv.begin([(t, 4), (u, 4)], width=4)
            for j in js: o = torch.zeros(8, 24, 128, device=dev); kv.add_attend(nv.Direct(), j, *x, o, 8, chats=2); bad += int(not torch.equal(o[:4], R[1][j][:4]))
            kv.end([(t, 4), (u, 4)]); kv.free(t); kv.free(u)
        say(f"{name}: tokens whose bits depend on the width of the step", float(bad), 0.)
def cuts():
    """16-bit history: the output of a token is bit for bit the same however the prompt was cut into pieces"""
    w = World(3000); js = [2, 5]; R = []
    for C in ([512] * 5, [37] + [512] * 5, [2048, 512], [100, 300, 1000, 2000]):
        kv = K.KV(w.bank, max_ctx=4096); i = kv.new(); a = 0; o = {j: [] for j in js}
        for n in C:
            n = min(n, 2560 - a)
            if n > 0: y = run(kv, w, i, a, a + n, js, None if n > 16 else 16); [o[j].append(y[j]) for j in js]; a += n
        R.append(torch.stack([torch.cat(o[j]) for j in js]))
    kv = K.KV(w.bank, max_ctx=4096, slots=2); i = kv.new(); run(kv, w, i, 0, 1500, js); bad = 0
    for n in (1, 5, 16, 16, 9):                                                                      # guesses that are taken back leave no trace, whatever was accepted before
        t = kv.fork(i); P = kv.length(i); run(kv, World(P + 16, 3), t, P, P + 16, js, 16); kv.truncate(t, P); x, y = (run(kv, w, u, P, P + n, js, steps(n)) for u in (t, i)); bad += sum((x[j] != y[j]).flatten(1).any(-1).sum().item() for j in js); kv.free(i); i = t
    say("fp16: tokens whose bits depend on guesses that were taken back", float(bad), 0.)
    say("fp16: tokens whose bits depend on the cuts of the prompt", float(sum((x != R[0]).flatten(2).any(-1).sum().item() for x in R[1:])), 0.)
def shared(kv, items, m, js):
    """items [(sequence, world, first token, tokens)] read in one launch of m rows, each from a multiple of 32 on (docs/PREFILL_MANY.md) -> [{layer: output}]"""
    rows = []; r = 0
    for _, _, _, n in items: rows.append(r); r += (n + 31) // 32 * 32
    assert r <= m; x = [torch.zeros(m, *getattr(items[0][1], y).shape[1:], device=dev) for y in ("q", "k", "v", "rel", "sink")]; R = [{} for _ in items]
    for r, (_, w, a, n) in zip(rows, items): [t[r:r + n].copy_(getattr(w, y)[a:a + n]) for t, y in zip(x, ("q", "k", "v", "rel", "sink"))]
    L = [(i, n) for i, _, _, n in items]; kv.begin(L, rows=rows); g = nv.Direct()
    for j in js:
        o = torch.full((m, 24, 128), 7., device=dev); kv.add_attend(g, j, *x, o, m); kv.add_append(g, j, x[1], x[2], m)
        for y, r, (_, n) in zip(R, rows, L): y[j] = o[r:r + n].clone(); o[r:r + n] = 7.
        assert bool((o == 7).all()), "rows without a token were written"
    kv.end(L); return R
def mix():
    """prompts of several chats in one launch: every chat gets the bits it gets alone, for every size of the launch, both orders and histories inside and beyond the window; so do its next 16 tokens, which see what was stored. Then the time against one prompt of as many rows"""
    js = [2, 5, 11]; N = [45, 155, 17, 64, 33, 90, 70, 38]; H = [0, 0, 1100, 300, 64, 0, 500, 1500]; W = [World(h + n + 16, 10 + c) for c, (n, h) in enumerate(zip(N, H))]
    for w in W: w.bank = W[0].bank
    for mode, ring in (("fp16", "fp16"), ("tq4", "int8")):
        kv = K.KV(W[0].bank, max_ctx=2048, mode=mode, ring=ring, slots=9, many=8); bad = 0; alone = []
        def start(c):
            i = kv.new(); H[c] and run(kv, W[c], i, 0, H[c], js); return i
        def after(i, c): return run(kv, W[c], i, H[c] + N[c], H[c] + N[c] + 16, js, 16)
        def differ(x, y): return sum(int((x[j] != y[j]).flatten(1).any(-1).sum()) for j in js)
        for c in range(8):
            for m in (0, 256, 640):                                                                     # alone, in the smallest launch and in larger ones
                i = start(c); x = run(kv, W[c], i, H[c], H[c] + N[c], js, m or None); y = after(i, c); kv.free(i)
                if m == 0: alone.append((x, y))
                else: bad += differ(x, alone[c][0]) + differ(y, alone[c][1])
        say(f"{mode}, {ring} rings: tokens whose bits depend on the size of the launch, one chat", float(bad), 0.); bad = 0
        for who, m in (([0, 1, 2, 3, 4, 5, 6, 7], 640), ([7, 3, 5, 1, 0, 6, 4, 2], 640), ([4, 2, 0], 192), ([4, 2, 0], 640), ([6], 128)):
            I = [start(c) for c in who]; R = shared(kv, [(i, W[c], H[c], N[c]) for i, c in zip(I, who)], m, js); bad += sum(differ(x, alone[c][0]) for x, c in zip(R, who)); bad += sum(differ(after(i, c), alone[c][1]) for i, c in zip(I, who)); [kv.free(i) for i in I]
        say(f"{mode}, {ring} rings: tokens whose bits depend on the chats beside them, the order or the size", float(bad), 0.)
    kv = K.KV(W[0].bank, max_ctx=2048, slots=16, many=16); I = [kv.new() for _ in range(16)]; r = lambda *a: torch.randn(*a, device=dev)
    try: kv.begin([(I[0], 40), (I[1], 16)], rows=[0, 64]); bad = 1.
    except ValueError: bad = 0.
    say("a chat with 16 tokens is refused in a shared launch", bad, 0.)
    for m, L in ((512, [512]), (512, [64] * 8), (512, [32] * 16), (640, [640]), (640, N)):
        x = [r(m, 24, 128), r(m, 8, 128), r(m, 8, 128), r(m, 24, 16), r(m, 24)]; o = torch.zeros(m, 24, 128, device=dev); t = []
        for c in (False, True):
            if not c and len(L) > 1: continue
            g = nv.Graph(); [(kv.add_attend(g, j, *x, o, m, shared=c), kv.add_append(g, j, x[1], x[2], m, shared=c)) for j in range(48)]; g.done(); rows = [sum((n + 31) // 32 * 32 for n in L[:i]) for i in range(len(L))]; kv.begin(list(zip(I, L)), **(dict(rows=rows) if c else {})); t.append(nv.time_ms(g.launch, 20, 5))
        if len(L) == 1: one = t[0]
        print(f"     attention and storing of 48 layers, {m} rows, {len(L)} chats: {t[-1]:.2f} ms" + (f", graph of a prompt alone {one:.2f} ms" if len(L) == 1 else "")); say(f"{m} rows, {len(L)} chats: time against one prompt of {m} tokens", t[-1] / one, 1.05)
def steps(n): return None if n > 16 else 1 << (n - 1).bit_length() if n > 1 else 1
def back():
    """going back, sharing a prefix, saving and loading give the same outputs as a sequence that never took the detour; one recorded graph serves all positions; several chats in one step"""
    w, z = World(4000), World(4000, 1); js = [2, 5]; z.bank = w.bank
    for mode in ("fp16", "tq4"):
        kv = K.KV(w.bank, max_ctx=4096, mode=mode, slots=4); E = lambda R, a, b, W=w: max(err(R[j], W.want(a, b, j)) for j in js); lim = 1e-3 if mode == "fp16" else 1.5e-1; i = kv.new()
        for a, b in ((0, 1000), (1000, 1002)): run(kv, w, i, a, b, js, steps(b - a))
        kv.truncate(i, 450); R = run(kv, w, i, 450, 454, js, 4); say(f"{mode}: back from 1,002 to 450 tokens (into a sealed block)", E(R, 450, 454), lim)
        run(kv, w, i, 454, 2500, js); run(kv, z, i, 2500, 2516, js, 16); kv.truncate(i, 2500); say(f"{mode}: 16 wrong guesses taken back", E(run(kv, w, i, 2500, 2508, js, 8), 2500, 2508), lim)
        try: kv.truncate(i, 2000); bad = 1.
        except AssertionError: bad = 0.
        say(f"{mode}: an impossible way back is refused", bad, 0.); t = kv.fork(i, 2508); pages = len(kv.addr) - len(kv.empty); mix = World(1); mix.__dict__.update({a: torch.cat([getattr(w, a)[:2508], getattr(z, a)[2508:]]) for a in ("q", "k", "v", "rel", "sink")}); mix.bank = w.bank
        blob = kv.save(i); r1 = run(kv, w, i, 2508, 3300, js); r2 = run(kv, mix, t, 2508, 3300, js); say(f"{mode}: fork, both ways on", max(E(r1, 2508, 3300), E(r2, 2508, 3300, mix)), lim); say(f"{mode}: the fork shared the old pages", float(pages != kv.seq[i]["E"] // 64 - 1 and pages != (2508 - 256) // 64 - 1), 0.)
        u = kv.load(blob); r3 = run(kv, w, u, 2508, 3300, js); say(f"{mode}: saved to CPU memory and loaded, same output as before", max(err(r3[j], r1[j]) for j in js), 1e-6)
        kv.free(i); kv.free(t); kv.free(u); say(f"{mode}: all pages given back", float(len(kv.empty) != len(kv.addr)), 0.)
    kv = K.KV(w.bank, max_ctx=4096, slots=2); a, b = kv.new(), kv.new(); run(kv, w, a, 0, 700, js); run(kv, z, b, 0, 1500, js); x = [torch.zeros(4, *t.shape[1:], device=dev) for t in (w.q, w.k, w.v, w.rel, w.sink)]; o = {j: torch.zeros(4, 24, 128, device=dev) for j in js}; g = nv.Graph(); [kv.add_attend(g, j, *x, o[j], 4, chats=2) for j in js]; g.done(); e = 0
    for s in range(150):
        for y, n in zip(x, ("q", "k", "v", "rel", "sink")): y.copy_(torch.cat([getattr(w, n)[700 + 2 * s:702 + 2 * s], getattr(z, n)[1500 + 2 * s:1502 + 2 * s]]))
        kv.begin([(a, 2), (b, 2)], width=2); g.launch(); kv.end([(a, 2), (b, 2)])
        if s % 10 == 9: e = max([e] + [err(o[j][:2], w.want(700 + 2 * s, 702 + 2 * s, j)) for j in js] + [err(o[j][2:], z.want(1500 + 2 * s, 1502 + 2 * s, j)) for j in js])
    say("one recorded graph, two chats at different positions, 150 steps", e, 1e-3); [t.fill_(7.) for t in o.values()]; old = kv.ring.clone(), kv.hot.clone(); kv.begin([(a, 1)], width=2); g.launch(); nv.sync()
    say("chats that are missing in a step: no output, nothing stored for them", float(any(bool((t[1:] != 7).any()) for t in o.values()) or not torch.equal(old[0][:, b], kv.ring[:, b]) or not torch.equal(old[1][:, b], kv.hot[:, b])), 0.)
def vq():
    """LoopVQ: three passes with related keys and values, books trained on them; kernels against the same code in PyTorch"""
    w = World(5000); g = torch.Generator(dev).manual_seed(5); near = lambda x, n: (lambda y: y * n(y))(.8 * x + .6 * torch.randn(x.shape, device=dev, generator=g) * x.std()); nk = lambda y: (22.627 / y.norm(dim=-1, keepdim=True)).clamp(max=1); nv_ = lambda y: 128 ** .5 / y.norm(dim=-1, keepdim=True)
    k = torch.stack([w.k, near(w.k, nk), near(w.k, nk)], 1); v = torch.stack([w.v, near(w.v, nv_), near(w.v, nv_)], 1); js = [11, 23, 35]
    for kb, vb in (((4, 1), (4, 1)), ((8, 1), (8, 1)), ((4, 2), (8, 1)), ((8, 2), (4, 1))):
        b = {(0, x, *y): K.vq_train(t[:2048], *y, 6) for x, t, y in (("k", k, kb), ("v", v, vb))}; pl = K.plan("tq3"); kv = K.KV(w.bank, max_ctx=8192, mode=[dict(vq=0, p=(f - 1) // 2, k=kb, v=vb) if f in (1, 3, 5) else pl[f] for f in range(8)], books=b); i = kv.new(); a = 0; e = q = 0; qk, qv = (K.vq_sim(t[:4992].half().float(), b[(0, x, *y)].half().float()) for x, t, y in (("k", k, kb), ("v", v, vb)))
        for n in CUTS:
            m = steps(n) or (n + 31) // 32 * 32; pad = lambda t: torch.cat([t[a:a + n], torch.zeros(m - n, *t.shape[1:], device=dev)]); kv.begin([(i, n)]); d = nv.Direct(); E = max(64, (a - 256) // 64 * 64)
            for r, j in enumerate(js):
                x = [pad(t) for t in (w.q, k[:, r], v[:, r], w.rel, w.sink)]; o = torch.zeros(m, 24, 128, device=dev); kv.add_attend(d, j, *x, o, m)
                if m > 16: kv.add_append(d, j, x[1], x[2], m)
                mix = lambda t, y: torch.cat([t[:64, r], y[64:E, r], t[E:, r]]); e = max(e, err(o[:n], w.want(a, a + n, j, mix(k, qk), mix(v, qv)))); q = max(q, err(o[:n], w.want(a, a + n, j, k[:, r], v[:, r])))
            kv.end([(i, n)]); a += n
        say(f"LoopVQ keys {kb} values {vb} (channels, stages): kernels against PyTorch", e, 5e-3); print(f"     error of the attention output against 16-bit history {q:.3f}, {8 * (K.vq_bytes(*kb) + K.vq_bytes(*vb)) / (64 * 128 * 6):.3f} bits a number")
if __name__ == "__main__":
    P = dict(exact=exact, ring=ring, tiers=tiers, back=back, vq=vq, widths=widths, cuts=cuts, mix=mix)
    with torch.no_grad(): [P[x]() for x in (sys.argv[1:] or P)]
    print("KV-TEST-OK" if ok else "KV-TEST-FAILED"); sys.exit(not ok)
