"""test_head_ring.py : a prompt read in one prefill call (model.prefill cuts it into launches of 512, only the last one has the output layer) must give the same bits as the same prompt read in calls of 512, where every launch has it.
Fault found on 26 Dec 2026: only add_head kept the expert outputs of layer 47, so a last launch of 1 to 3 tokens computed its final state from old entries; so did the next one or two steps, steps after going back to such a place, and hidden=True at every later launch. Before every reading the store is filled with junk, so an old entry cannot be right by luck.
  python -m cuda_engine.tests.test_head_ring cpu             no card: the real model.prefill, chain, step, taps and dense.add_head, add_tail on stand-in kernels
  python -m cuda_engine.tests.test_head_ring card            our engine: equal bits; then the same with the old chain (without add_tail)
  python -m cuda_engine.tests.test_head_ring size|kl [secondsN] no check: (size only) the time of 2,048 tokens with and without the repair, and how large the old error is on practice texts, with what another text left in the store in place of junk
The old chain must differ exactly where a needed token (up to 3 back) lies before the last launch: first word at 513, 514, 515, 1,026, 1,539 tokens, not at 516 and 529; hidden states at every length; 529 taken back to 513, too. Last line HEAD-RING-OK or exit 1"""
import sys, time, types, numpy as np, torch
from cuda_engine import nv
from cuda_engine.engine import dense as DN, model as M
SIZES, PART, BACK = (513, 514, 515, 516, 529, 1026, 1539), 512, 529
def start(n): return 513 if n == BACK else n                                          # where the three later words begin
def expected(n):
    """what the old chain gets wrong at n > 512 tokens: first word, hidden states, the three words after it. A word at place p needs the places p - 3 .. p - 1"""
    a = (n - 1) // PART * PART; return [n - 4 < a, True, *(start(n) + j - 3 < a for j in range(3))]
def read(e, ids, n, one, seed=None):
    """-> logits of the last token, hidden states of all, logits of three more steps (from place 513 on, if n = BACK). one: in one call"""
    h = e.new(); r = e.dense.ring[47].mlp[e.slot[h]]; seed is None or r.copy_(10 * torch.randn(r.shape, generator=torch.Generator().manual_seed(seed))); c = n if one else PART
    P = [e.prefill(h, ids[a:min(n, a + c)], hidden=True) for a in range(0, n, c)]; start(n) < n and e.truncate(h, start(n))
    out = [P[-1][0], torch.cat([f for _, f in P])] + [e.step([(h, [ids[start(n) + j]])]) for j in range(3)]; e.free(h); return out
def old_graph(e):
    """the launch without output layer as it was before the repair. All other graphs must be recorded already"""
    global KEY; KEY = next(k for k in e.G if k[:3] == (PART, 1, False)); new = e.G.pop(KEY); e.dense.add_tail = lambda *a: None; old = e.graph(PART, 1, False); del e.dense.add_tail; e.G[KEY] = new; return new, old
def check(e, ids):
    """equal bits with the repair, the expected differences without it -> True if both hold; and both graphs"""
    ok = True; right = [read(e, ids, n, False, 1) for n in SIZES]; same = lambda x, y: [torch.equal(a, b) for a, b in zip(x, y)]
    for n, r in zip(SIZES, right): s = same(r, read(e, ids, n, True, 2)); ok &= all(s); print(f"repaired {n:5d}: first word, hidden states, 3 later words equal: {s}", flush=True)
    G = old_graph(e); e.G[KEY] = G[1]
    for n, r in zip(SIZES, right): s = [not x for x in same(r, read(e, ids, n, True, 2))]; good = s == expected(n); ok &= good; print(f"old      {n:5d}: different: {s} {'as expected' if good else f'NOT as expected {expected(n)}'}", flush=True)
    e.G[KEY] = G[0]; return ok, G
def stand_in():
    """Model and Dense with their real methods; layers, history and the kernels ring_save, head_in are written again here from their description, on the processor"""
    m, D = 512, 64; r = torch.Generator().manual_seed(0); rnd = lambda *n: torch.randn(*n, generator=r); z = lambda *n: torch.zeros(*n); NS = types.SimpleNamespace; DN.D = D; lag = rnd(4, D); table = rnd(997, D)
    class Rec:
        def __init__(s): s.L = []
        def add(s, f, grid, block, args, shared=0, deps=None): s.L.append((f, grid, args))
        def done(s): return s
        def launch(s): [f(grid, *args) for f, grid, args in s.L]
    nv.Graph = Rec; M.put = lambda t, a: t.view(-1)[:a.size].copy_(torch.from_numpy(a.copy()).view(-1))
    d = DN.Dense.__new__(DN.Dense); d.ctl, d.tok, d.last, d.ids = (torch.zeros(*n, dtype=torch.int32) for n in ((16,), (2048, 4), (16,), (m,))); d.many, d.moe, d.final, d.fin, d.bufs = 1, z(m, D), z(m, D), None, None; d.ring = {47: NS(mlp=z(2, DN.RING, D))}; d.E, d.H6, d.H18, d.R = (rnd(m, D) for _ in range(4)); d.H12 = [rnd(m, D) for _ in range(3)]; d.F = [rnd(m, D) for _ in range(2)]
    def ring_save(grid, src, ring, width, ctl, tok, last=None):
        for x in range(grid[0]):
            t = int(ctl[1]) - 1 - x
            if t >= 0: ring[int(ctl[5]), (int(ctl[0]) + t) % DN.RING] = src[t]
    def head_in(grid, fin, bufs, rot, best, last, rows=None):
        c, p0, sl = int(d.ctl[1]), int(d.ctl[0]), int(d.ctl[5]); ring = d.ring[47].mlp; old = ring[sl].clone()
        for x in range(min(grid[0], c)):
            t = c - 1 if last else x; d.final[x] = sum(lag[k] * (d.moe[t - k] if k <= t else old[(p0 + t - k) % DN.RING] if p0 + t >= k else z(D)) for k in range(4))
            if not last: ring[sl, (p0 + t) % DN.RING] = d.moe[t]
    def experts(grid): n, p0 = int(d.ctl[1]), int(d.ctl[0]); d.moe[:] = rnd(m, D); d.moe[:n] = table[(d.ids[:n].long() * 31 + torch.arange(p0, p0 + n)) % 997]
    d.fn = lambda name, w: dict(ring_save=ring_save, head_in=head_in)[name]; d.add_embed = d.add_in = d.add_mid = lambda *a, **k: None; d.q = d.k = d.v = d.rel = d.sink = d.att = d.x = None
    d.head = NS(rot=None, best=None, logits=z(m, D)); d.head.add = lambda g, n: g.add(lambda grid: d.head.logits[:n].copy_(d.final[:n].tanh()), 0, 0, [])
    class KV:
        def __init__(s): s.P = [None, None]
        def new(s): i = s.P.index(None); s.P[i] = 0; return i
        def free(s, i): s.P[i] = None
        def length(s, i): return s.P[i]
        def truncate(s, i, n): s.P[i] = n
        def end(s, items):
            for i, n in items: s.P[i] += n
        reserve = begin = add_attend = add_append = lambda s, *a, **k: None
        seq = property(lambda s: [p if p is None else dict(P=p, high=p) for p in s.P])
    e = M.Model.__new__(M.Model); e.dense, e.kv, e.ctl, e.nl, e.piece, e.mixed, e.max_ctx, e.chats, e.mode = d, KV(), d.ctl, 48, PART, (), 4096, 2, "fp16"; e.slot, e.next, e.G = {}, 0, {}; e.n = dict(launches=0, steps=0, prefill_tokens=0, step_tokens=0, graph_seconds=0.)
    e.moe = NS(add=lambda g, j, x, o, w, pick=None: g.add(experts, 0, 0, []) if j == 47 else None); e.fin = [rnd(D), rnd(D), rnd(D, 4)]; return e
def size(e, G, until):
    """old chain against right logits: KL and best word, first word and later words apart"""
    from cuda_engine.engine.loader import SIDE
    T = torch.load(SIDE.parent / "ncore_spec_texts.pt", weights_only=True)["tune"]; T = [[int(x) for x in d[0]] for i in range(40) for k in ("general", "reasoning", "code", "languages", "instructions", "world") for d in T[k][i:i + 1] if len(d[0]) >= 520]
    kl = lambda a, b: float((lambda p, q: (p.exp() * (p - q)).sum())(torch.log_softmax(a.double().flatten(), 0), torch.log_softmax(b.double().flatten(), 0))); R = {}; read(e, T[-1], 515, False); t0 = time.time(); last = 0; used = 0
    for i, ids in enumerate(T[:-1]):
        if time.time() + 1.2 * last > until: break
        t = time.time(); n = 513 + i % 3; e.G[KEY] = G[1]; w = read(e, ids, n, True); e.G[KEY] = G[0]; r = read(e, ids, n, False); last = time.time() - t; used += 1
        for name, a, b, wrong in zip((f"first word at {n}", "", *("later words",) * 3), r, w, expected(n)):
            if name and wrong: R.setdefault(name, []).append((kl(a, b), int(a.argmax()) != int(b.argmax())))
    for name, x in sorted(R.items()): k = np.array([a for a, _ in x]); print(f"old error, {name}: {len(x)} cases, KL mean {k.mean():.3g}, median {np.median(k):.3g}, largest {k.max():.3g}; best word changed in {sum(c for _, c in x)}")
    print(f"{used} practice texts, {time.time() - t0:.0f} s")
def clock(e, G, ids):
    """ms of a call of 2,048 tokens, old and repaired in turn; and of the added launch alone"""
    h = e.new(); R = ([], [])
    for i in range(9): e.G[KEY] = G[1 - i % 2]; e.truncate(h, 0); nv.sync(); t = time.perf_counter(); e.prefill(h, ids); nv.sync(); R[i % 2].append(1e3 * (time.perf_counter() - t)) if i else None
    e.free(h); e.G[KEY] = G[0]; one = nv.time_ms(lambda: e.dense.add_tail(nv.Direct(), PART), 200); print(f"2,048 tokens, ms: old {[round(x, 1) for x in R[0]]}, repaired {[round(x, 1) for x in R[1]]}; medians {np.median(R[0]):.1f}, {np.median(R[1]):.1f}; the added launch alone {one:.4f}, three in a call", flush=True)
@torch.no_grad()
def main(how, seconds=52):
    t0 = time.time(); rnd = torch.Generator().manual_seed(5); ids = torch.randint(1000, 190000, (2100,), generator=rnd).tolist()
    e = stand_in() if how == "cpu" else M.load_engine(ctx=4096, chats=1); print(f"loaded {time.time() - t0:.0f} s", flush=True)
    if how in ("size", "kl"): [read(e, ids, n, True) for n in SIZES[:3]]; G = old_graph(e); print(f"graphs recorded {time.time() - t0:.0f} s", flush=True); how == "size" and clock(e, G, ids[:2048]); size(e, G, t0 + seconds); print("HEAD-RING-MEASURED"); return True
    ok = check(e, ids)[0]; print(f"checked {time.time() - t0:.0f} s")
    print("HEAD-RING-OK" if ok else "HEAD-RING-FAILED"); return ok
if __name__ == "__main__": sys.exit(not main(sys.argv[1], *(int(x[7:]) for x in sys.argv[2:] if x.startswith("seconds"))))
