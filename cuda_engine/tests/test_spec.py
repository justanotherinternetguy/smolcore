"""test_spec.py : checks of guessing ahead. python -m cuda_engine.tests.test_spec [gpu]   (without "gpu": CPU only; the budget kernel is then only compiled)
  tree      counts of all phrases, proposals and their probabilities against a brute-force search, over random texts with several documents and long repeats
  speed     100,000 tokens: time per append (median, 99.9 %, worst) and per proposal
  exact     same text with and without guesses on FakeEngine, greedy and with sampling, wrong and right guesses; the engine is rewound to the right length after every step
  fair      distribution of three sampled tokens of a small made-up model, with guesses, against the exact probabilities (chi-square), for fixed guesses and for guesses drawn from a helper
  width     the chosen width is the best one of all; on text that cannot be guessed the loss is bounded; on repeating text it gains
  budget    the MoE-Spec rule: cap holds, protected experts stay, exact tokens unchanged; kernel = PyTorch"""
import collections, itertools, math, random, statistics, sys, time
import numpy as np, torch
from cuda_engine.engine import speculator as S
from cuda_engine.engine.fake import FakeEngine, Script


def test_tree():
    rg = random.Random(0); checked = props = 0
    for r in range(120):
        D = rg.choice((4, 7, 12)); V = rg.choice((2, 3, 6)); docs = []; T = S.SuffixTree(depth=D, reserve=4)
        for q in range(rg.randrange(1, 5)):
            x = []
            while len(x) < rg.randrange(5, 90):
                if x and rg.random() < .15: j = rg.randrange(len(x)); x += x[j:j + rg.randrange(1, 25)]
                elif docs and rg.random() < .1: y = rg.choice(docs); j = rg.randrange(len(y)); x += y[j:j + rg.randrange(1, 25)]
                else: x.append(rg.randrange(V))
            docs.append(x)
            if q: T.end()
            i = 0
            while i < len(x): n = rg.randrange(1, 9); T.append(x[i:i + n]); i += n
        cnt = collections.Counter(tuple(x[i:i + n]) for x in docs for i in range(len(x)) for n in range(1, D + 1) if i + n <= len(x))
        for n in range(1, D + 1):
            for w in ({w for w in cnt if len(w) == n} | {tuple(rg.randrange(V) for _ in range(n)) for _ in range(5)}): assert T.count(w) == cnt.get(w, 0), (r, w, T.count(w), cnt.get(w, 0)); checked += 1
        t, p, m = T.propose(8, 1, .0, .5); x = docs[-1]                           # a = 0: plain ratios of counts
        if not t: assert all(cnt.get(tuple(x[-n:]), 0) <= 1 or all(tuple(x[-n:]) != tuple(y[i:i + n]) for y in docs for i in range(len(y) - n)) for n in range(1, min(D, len(x) + 1))); continue
        ph = tuple(x[-m:]); assert m < D
        fol = lambda ph: {c: cnt[ph + (c,)] for c in range(V) if cnt.get(ph + (c,))}
        for i, (a, b) in enumerate(zip(t, p)):
            ph2 = ph + tuple(t[:i])
            if len(ph2) >= D: break                                             # beyond the depth limit the leaf runs on; nothing to compare
            f = fol(ph2)
            if not f: break                                                    # the copy ran into the present and goes on with itself
            assert f[a] == max(f.values()) and abs(b - f[a] / sum(f.values())) < 1e-6, (r, ph2, a, b, f); props += 1
    assert checked > 5000 and props > 100, (checked, props); print(f"tree: {checked} phrase counts and {props} proposed tokens equal the brute-force search")
def test_speed(n=100_000):
    rg = random.Random(1); w = [[rg.randrange(200000) for _ in range(rg.randrange(1, 12))] for _ in range(4000)]; x = []
    while len(x) < n: x += w[min(int(rg.expovariate(1 / 300)), 3999)] if rg.random() < .8 else [rg.randrange(200000)]
    for name, x in (("text-like", x[:n]), ("one token repeated", [5] * n), ("same 5,000 tokens again and again", (x[:5000] * (n // 5000 + 1))[:n])):
        for res in (8192, 65536):
            T = S.SuffixTree(reserve=res); a = [S._ia([t]) for t in x]; L, h = T.L, T.h; clock = time.perf_counter_ns; t = []
            for y in a: c = clock(); L.st_append(h, y, 1); t.append(clock() - c)
            q = []
            for i in range(2000): c = clock(); T.propose(16); q.append(clock() - c)
        t.sort(); med, hi, worst = t[n // 2] / 1e3, t[n * 999 // 1000] / 1e3, t[-1] / 1e3; pm = statistics.median(q) / 1e3
        print(f"speed: {name}, room for {res}: append median {med:.2f} us, 99.9% under {hi:.1f} us, mean {sum(t) / n / 1e3:.2f} us, worst {worst:.0f} us (the table grows); propose 16 tokens {pm:.1f} us; {T.bytes() / 1e6:.0f} MB for {n} tokens"); assert med < 100 and hi < 100 and pm < 100
def test_recycle():
    R = S.Recycler(vocab=50, k=2); R.update([3, 4], [[4, 9], [7, 1]]); assert R.chain(3, 5) == [4, 7]; R.update([3], [[8, 4]]); assert R.chain(3, 5) == [8] and R.chain(49, 3) == []; print("recycling: chains follow the newest candidates")
def test_begin(n=20_000):
    """a prompt is told to the followers table in one call (token by token, 130,000 tokens held all chats up for a second), and the table is the same"""
    r = random.Random(3); X = [r.randrange(500) for _ in range(n)]; g = S.SuffixGuesser(1000); up, calls = g.r.update, []; g.r.update = lambda t, top: (calls.append(len(t)), up(t, top)); g.begin(X, None); slow = S.Recycler(1000, g.r.k)
    for a, b in zip(X, X[1:]): slow.update([a], [[b] + [-1] * (slow.k - 1)])
    assert len(calls) == 1, f"{len(calls)} calls"; assert all(list(g.r.chain(t, 4)) == list(slow.chain(t, 4)) for t in range(500)); print(f"  begin: {n} tokens in one call, the same table")
class Liar:
    """a guesser that is right, partly right or wrong in turn, so that every number of accepted guesses occurs"""
    def __init__(s, text, seed): s.x, s.n, s.r = text, 0, random.Random(seed)
    def begin(s, t, h=None, at=None): pass
    def feed(s, t, **k): s.n += len(t)
    def propose(s, k, *_, **__): g = list(s.x[s.n:s.n + k]); j = s.r.randrange(len(g) + 1) if g else 0; g[j:] = [s.r.randrange(500) for _ in g[j:]]; return g, [.95] * len(g), "liar"
def test_exact():
    text = [random.Random(2).randrange(400) for _ in range(40)]; text = text + text[5:30] + text[:20] + text[3:35] + text; tot = [0, 0, 0]
    for vocab, boost, temp, kw in ((500, 30., 0, {}), (500, 0., 0, {}), (500, 4.5, 1., {}), (500, 6., .7, dict(top_p=.9)), (500, 6., 1.3, dict(top_k=40, min_p=.02))):
        for seed in range(3):
            P = [random.Random(seed).randrange(400) for _ in range(30)]; new = lambda: FakeEngine(max_ctx=4096, vocab=vocab, reply=(lambda t: text[len(t) - 30] if 30 <= len(t) < 30 + len(text) else None) if boost else None, boost=boost, hidden_size=8)
            base, a = S.generate(new(), P, 150, None, temp, seed, stop=(), **kw); assert len(base) == 150
            for make in (lambda: S.SuffixGuesser(vocab), lambda: Liar(base, seed), lambda: S.Both(S.SuffixGuesser(vocab), Liar(base, seed + 9), every=3)):
                e = new(); out, st = S.generate(e, P, 150, S.Spec(make, S.StepCost()), temp, seed, stop=(), **kw); assert out == base, (boost, temp, seed); assert not e.seq; tot[0] += st["guessed"]; tot[1] += st["right"]; tot[2] += st["steps"]
    assert tot[1] > 1000 and tot[0] - tot[1] > 300, tot; print(f"exact: 45 texts of 150 tokens identical with and without guesses, greedy and sampled ({tot[0]} guesses, {tot[1]} right, {tot[2]} steps for {45 * 150} tokens)")
def chi(counts, prob, n): e = {k: p * n for k, p in prob.items()}; big = [k for k in e if e[k] >= 5]; rest = n - sum(counts.get(k, 0) for k in big); re = n - sum(e[k] for k in big); x = sum((counts.get(k, 0) - e[k])**2 / e[k] for k in big) + ((rest - re)**2 / re if re > 1 else 0); d = len(big) - (0 if re > 1 else 1); return (x - d) / math.sqrt(2 * d)
def test_fair(n=40_000):
    g = torch.Generator().manual_seed(0); V = 5; P = torch.softmax(1.3 * torch.randn(V, V, V, V, generator=g, dtype=torch.double), -1); Q = torch.softmax(P.log() + 1.0 * torch.randn(V, V, V, V, generator=g, dtype=torch.double), -1); rg = random.Random(3)
    truth = {(a, b, c): float(P[0, 0, 0, a] * P[0, 0, a, b] * P[0, a, b, c]) for a, b, c in itertools.product(range(V), repeat=3)}; row = lambda M, t: M[tuple(([0, 0, 0] + list(t))[-3:])]
    def finish(t):
        while len(t) < 3: t = t + [int(S.draw(row(P, t)[None], [rg.random()]))]
        return tuple(t[:3])
    plain, fixed, drawn, wrong = (collections.Counter() for _ in range(4))
    for _ in range(n):
        plain[finish([])] += 1; x = [2, 1]; p = torch.stack([row(P, x[:i]) for i in range(3)]); y = S.draw(p, [rg.random() for _ in range(3)]).tolist(); fixed[finish(y[:S.check(x, y) + 1])] += 1
        x = []; [x.append(int(S.draw(row(Q, x)[None], [rg.random()]))) for _ in range(2)]; drawn[finish(S.reject(torch.stack([row(P, x[:i]) for i in range(3)]), torch.stack([row(Q, x[:i]) for i in range(2)]), x, rg.random))] += 1
        t = []                                                                  # the usual mistake: after a wrong guess, draw from p itself and not from what is left of it
        while len(t) < 2 and rg.random() * float(row(Q, t)[x[len(t)]]) < float(row(P, t)[x[len(t)]]): t.append(x[len(t)])
        wrong[finish(t)] += 1
    z = {k: chi(c, truth, n) for k, c in (("no guesses", plain), ("fixed guesses", fixed), ("drawn guesses", drawn))}; bad = chi(wrong, truth, n)
    print("fair: distance of", n, "sampled triples from the exact distribution, in standard deviations (over 4 = different):", {k: round(v, 2) for k, v in z.items()}, f"| the same test on the usual wrong rule (after a wrong guess draw from p itself): {bad:.0f}"); assert max(z.values()) < 4 < bad
def test_width():
    c = S.StepCost(V={1: 10, 2: 12, 4: 15, 8: 22, 16: 36}); W = S.Width(c); rg = random.Random(5)
    for _ in range(3000):
        p = [rg.random()**.3 for _ in range(rg.randrange(0, 16))]; ch = rg.randrange(1, 9); n, r = W.best(p, ch); t = c.table(); al = [(ch + sum(np.prod(p[:j + 1]) for j in range(i))) / t[ch + i] for i in range(min(len(p), 16 - ch) + 1)]; assert abs(max(al) - r) < 1e-12 and abs(al[n] - r) < 1e-12 and r >= al[0]
    def clock(text, k):                                                         # time of a chat in units of the table
        e = FakeEngine(max_ctx=8192, vocab=5000, reply=lambda t: text[len(t) - 3] if len(t) - 3 < len(text) else None, boost=30., hidden_size=8); out, st = S.generate(e, [1, 2, 3], len(text), S.Spec(lambda: S.SuffixGuesser(5000), c) if k else None, stop=()); assert out == text
        return sum(c.table()[m] for op, _, m, *_ in e.log if op == "step")
    noise = [rg.randrange(40) for _ in range(1500)]; words = [[rg.randrange(5000) for _ in range(9)] for _ in range(12)]; rep = [t for _ in range(170) for t in rg.choice(words)][:1500]; a, b = clock(noise, 0) / clock(noise, 1), clock(rep, 0) / clock(rep, 1)
    print(f"width: always the best of all widths by its own estimate; time without / with guesses: {a:.3f} on 1,500 random tokens of 40 kinds, {b:.2f} on repeating phrases"); assert a > .97 and b > 1.5
def test_chats():
    """several chats in one step, as the scheduler does it"""
    text = {i: [random.Random(i).randrange(300) for _ in range(20)] * 5 for i in range(4)}; e = FakeEngine(max_ctx=1024, vocab=500, reply=lambda t: (text[t[0]] + [9] * 99)[len(t) - 1], hidden_size=8); sp = S.Spec(lambda: S.SuffixGuesser(500), S.StepCost()); q = {}
    for i in range(4): s = e.new(); e.prefill(s, [i]); sp.open(i, [i]); q[i] = [s, [text[i][0]]]; sp.accept(i, [text[i][0]], 0, 0)
    n = 0
    while min(len(v[1]) for v in q.values()) < 90:
        w = sp.width(4); G = {i: sp.propose(i, w) for i in q}; f = {i: [q[i][1][-1]] + G[i] for i in q}; y = e.step([(q[i][0], f[i]) for i in q], budget=sp.budget).argmax(-1).tolist(); j = 0; n += 1
        for i in q: r = y[j:j + len(f[i])]; j += len(f[i]); a = S.check(G[i], r); q[i][1] += r[:a + 1]; e.truncate(q[i][0], len(q[i][1])); sp.accept(i, r[:a + 1], len(G[i]), a, top=None, all_fed=f[i])
    assert all(q[i][1][:90] == text[i][:90] for i in q) and n < 80; print(f"chats: four chats at once, 90 tokens each right, in {n} steps in place of 89 or more")
def test_budget(gpu):
    g = torch.Generator().manual_seed(1); rg = random.Random(1); worst = 0; F = {}
    if gpu:
        from cuda_engine import nv
    for r in range(200):
        M = rg.choice((2, 4, 8, 16)); m = rg.randrange(2, M + 1); C = rg.choice((8, 12, 16, 24, 32)); sig = torch.sigmoid(1.5 * torch.randn(M, 128, generator=g) + .8 * torch.randn(1, 128, generator=g) - 2); sel = sig + .05 * torch.randn(1, 128, generator=g)
        ids = sel.topk(8).indices; w = sig.gather(1, ids); w = w / w.sum(1, keepdim=True) * 8; ex = torch.zeros(M, dtype=torch.bool); ex[0] = True; ex[rg.randrange(M)] |= rg.random() < .3; lv = torch.rand(M, generator=g) > (.3 if r % 3 == 0 else -1); lv[0] = True; R = lv[:m]; ex &= lv
        i, v, s = S.pick_torch(sel[:m], sig[:m], ids[:m], w[:m], C, ex[:m], R); need = set(ids[:m][ex[:m]].flatten().tolist()) | {int(x) for x in ids[:m].gather(1, sel[:m].gather(1, ids[:m]).argmax(1, keepdim=True))[R]}
        assert len(set(i.flatten().tolist())) <= max(C, len(need)) and need <= set(torch.nonzero(s)[:, 0].tolist()) and (i[ex[:m]] == ids[:m][ex[:m]]).all() and (v.sum(1) - 8).abs().max() < 1e-4 and (i[:, 0] == sel[:m].argmax(1))[~ex[:m] & R].all()
        if gpu:
            f = F.setdefault(M, None) or nv.Module("csrc/moe_spec_verify.cu", D=dict(M=M)).fn("moe_spec_pick"); F[M] = f; I, W = ids.int().cuda(), w.cuda(); ctl = torch.zeros(16, dtype=torch.int32); ctl[1], ctl[2], ctl[6], ctl[8] = m, C, sum(1 << t for t in range(M) if ex[t]), sum(1 << t for t in range(M) if lv[t]); a = [sel.cuda(), sig.cuda(), I, W, ctl.cuda()]; f((1, 1, 1), (128, 1, 1), a); nv.sync()
            assert (I[:m].cpu().sort(1).values == i.sort(1).values).all() and (I[m:].cpu() == ids[m:]).all(); x, y = (torch.zeros(m, 128).scatter_add_(1, p.long(), q) for p, q in ((I[:m].cpu(), W[:m].cpu()), (i, v))); worst = max(worst, float((x - y).abs().max()))
            ctl[2] = 0; I2, W2 = ids.int().cuda(), w.cuda(); f((1, 1, 1), (128, 1, 1), [a[0], a[1], I2, W2, ctl.cuda()]); nv.sync(); assert (I2.cpu() == ids).all() and (W2.cpu() == w).all()
    if gpu: a[2], a[3] = ids.int().cuda(), w.cuda(); ctl[2] = 24; a[4] = ctl.cuda(); ms = nv.time_ms(lambda: f((1, 1, 1), (128, 1, 1), a), n=200); assert worst < 1e-4; print(f"budget: 200 random cases: kernel = PyTorch (weights differ by at most {worst:.1e}), budget 0 changes nothing, {ms * 1e3:.1f} us a layer at width {M}")
    else:
        from cuda_engine import nv
        for M in (2, 4, 8, 16): nv.compile((nv.ROOT / "csrc/moe_spec_verify.cu").read_text(), dict(M=M), sm="sm_120")
        print("budget: 200 random cases keep the cap, the protected experts and the exact tokens; the kernel compiles for M = 2, 4, 8, 16 (not run: no GPU asked for)")
def test_plan():
    """Spec.start / line / more / take, the calls for one plan over several chats: a made-up helper that is right 4 times of 5, three chats, some rounds with a copy from the tree, the number made and sent drawn at random"""
    rg = random.Random(3); text = [[rg.randrange(1000, 60000) for _ in range(400)] for _ in range(3)]; text[2] = text[2][:60] * 7
    class Made:
        one_by_one = True
        def begin(s, t, h=None, at=None): s.x = list(t); s.T = next(q for q in text if q[:len(t)] == s.x)
        def feed(s, t, h=None, at=None): s.x += t
        def guesses(s, k, guide=None):
            for j in range(k): r = random.Random(f"{len(s.x)}/{j}").random(); yield (s.T[len(s.x) + j] if r < .8 else 7), .8
    sp = S.Spec(lambda: S.Both(S.SuffixGuesser(), S.DraftGuesser(Made())), S.StepCost(draft=(.02, .06)), needs_hidden=True); at = [100] * 3; [(sp.open(q, text[q][:100]), sp.accept(q, text[q][100:101], 0, 0)) for q in range(3)]; at = [101] * 3; sp.width(3); kinds = set(); early = 0
    while min(400 - a for a in at) > 20:
        sent = {}
        for q in range(3): sp.start(q, 6)
        for q in rg.sample(range(3), 3):
            for _ in range(rg.randrange(5)):
                p, n, ms = sp.line(q); assert n <= len(p) <= 6 and all(0 < x <= 1 for x in p); old = list(sp.r[q]["t"]); more = sp.more(q); new = sp.line(q); assert new[1] == n + more and sp.r[q]["t"][:n] == old and (more or len(new[0]) == new[1])
            n = sp.line(q)[1]; kinds.add(sp.r[q]["kind"]); assert (sp.line(q)[2] == (0., 0.)) == (sp.r[q]["more"] is None); z = rg.randrange(n + 1); early += z < n; g = sp.take(q, z); assert len(g) == z and q not in sp.r; sent[q] = g
        for q, g in sent.items(): T = text[q][at[q]:at[q] + len(g) + 1]; ok = S.check(g, T); sp.accept(q, T[:ok + 1], len(g), ok, all_fed=[text[q][at[q] - 1]] + g); at[q] += ok + 1
    assert "helper" in kinds and "copy" in kinds and early > 20; p = sp.w[0][0].real("helper", .8); assert .65 < p < .92, p; [sp.close(q) for q in range(3)]; assert not (sp.c or sp.w or sp.r); print(f"one plan for several chats: start, line, more, take keep the record right (chance of a helper's guess {p:.2f}, true .80); guesses made and not sent teach too")
if __name__ == "__main__":
    torch.set_num_threads(2); G = "gpu" in sys.argv
    if "budget" in sys.argv: test_budget(G)
    elif "plan" in sys.argv: test_plan()
    else: test_tree(); test_recycle(); test_begin(); test_speed(); test_exact(); test_chats(); test_plan(); test_width(); test_fair(); test_budget(G)
    print("SPEC-TEST-OK")
