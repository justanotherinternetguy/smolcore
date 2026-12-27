"""test_shared.py : Model.prefill_many without a card (docs/PREFILL_MANY.md): the tables that a shared launch hands to dense and kv, the limits, a full card. dense and the graph are stand-ins here, kv.begin keeps its real book-keeping.
python -m cuda_engine.tests.test_shared     last line SHARED-TEST-OK, or exit 1. The numbers themselves: tests/test_pieces.py many, on the card"""
import inspect, random, sys, types
import numpy as np, torch
from cuda_engine.engine import api
from cuda_engine.tests.test_serve import check, fails, real, BAD


def main():
    M, K, nv = real(); sent = {}; M.put = lambda t, a: sent.__setitem__(t, np.array(a)); rows_known = "rows" in inspect.signature(K.KV.begin).parameters
    class KV(K.KV):
        """the real counters and pages; the runs are kept, nothing is copied"""
        def __init__(k, P, pools):
            k.seq = [None] * 16; k.empty, k.pool, k.addr, k.refs = [], [], np.zeros(0, np.int64), np.zeros(0, np.int32); k.pt = torch.zeros(16, 700, dtype=torch.int64); k.dev, k.page, k.np, k.max_ctx, k.cnt, k.exact, k.pools, k.many, k.vq = "cpu", 64, 512, 4096, None, False, 99, 16, {}
            for n in P: i = k.new(); [(k.begin([(i, m)]), k.end([(i, m)])) for m in [512] * (n // 512) + [1] * (n % 512)]
            k.pools = pools; k.first = None
        def begin(k, items, width=1, rows=None):
            k.first = rows; return super().begin(items, width, rows) if rows_known else super().begin(items, width)
        def _grow(k):
            if k.pools == 0: raise torch.cuda.OutOfMemoryError("full")
            k.pools -= 1; super()._grow()
        def _table(k, rows): k.table = rows
        def _pages_kernel(k, *a): pass
    def engine(P, pools=99, share=640):
        e = M.Model.__new__(M.Model); e.kv = KV(P, pools); e.slot = {100 + i: i for i in range(len(P))}; e.max_ctx, e.piece, e.chats, e.many = 4096, 512, 16, 16; e.mixed = tuple(range(128, share + 1, 64)); e.ctl = "ctl"; e.n = dict(launches=0, prefill_tokens=0); e.ran = []
        e.dense = types.SimpleNamespace(tok="tok", ids="ids", last="last", head=types.SimpleNamespace(logits=torch.arange(16.)[:, None].expand(16, 8))); e.graph = lambda m, shared=False: types.SimpleNamespace(launch=lambda: e.ran.append((m, shared))); return e
    r = random.Random(0); bad = 0; tried = 0; sizes = set()
    for _ in range(500):
        c = r.randrange(1, 17); P = [r.choice((0, 1, 300, 700, r.randrange(1500))) for _ in range(c)]; e = engine(P); L = [r.choice((17, 32, 33, 64, r.randrange(17, 200), r.randrange(17, 513))) for _ in range(c)]
        order = r.sample(range(c), c); L = [L[i] for i in order]
        while sum(-(-n // 32) * 32 for n in L) > 640: L.pop(); order.pop()
        if not L: continue
        tried += 1; T = [[r.randrange(1, 200000) for _ in range(n)] for n in L]; sent.clear(); y = e.prefill_many([(100 + i, t) for i, t in zip(order, T)]); m, shared = e.ran[0]; need = sum(-(-n // 32) * 32 for n in L); sizes.add(m); at = 0
        bad += len(e.ran) != 1 or not shared or m != max(128, -(-need // 64) * 64) or y.shape != (len(L), 8) or y[:, 0].tolist() != list(range(len(L))); tok, ids, last = sent["tok"], sent["ids"], sent["last"]; used = np.zeros(m, bool)
        bad += tok.shape != (m, 4) or sent["ctl"][[1, 4, 8]].tolist() != [m, 1, -1] or sent["ctl"][[0, 2, 5, 6, 7]].any()
        for x, (i, t) in enumerate(zip(order, T)):
            n = len(t); bad += e.kv.first[x] != at or at % 32 or tok[at:at + n].tolist() != [[i, P[i] + k, at, 0] for k in range(n)] or ids[at:at + n].tolist() != t or last[x] != at + n - 1 or e.length(100 + i) != P[i] + n; used[at:at + n] = True; at += -(-n // 32) * 32
        bad += (tok[:, 3] == 0).tolist() != used.tolist() or last[len(L):].tolist() != [-1] * (16 - len(L)) or tok[~used][:, :3].any() or [e.length(100 + i) for i in range(c) if i not in order] != [P[i] for i in range(c) if i not in order]
    check("shared: rows, positions, last rows and lengths of random groups", bad == 0 and tried > 400 and len(sizes) == 9, f"{tried} groups, launches of {sorted(sizes)}")
    e = engine([0, 0, 4000]); t = lambda n: [5] * n; no = lambda *I, e=e: fails(lambda: e.prefill_many(list(I)))
    check("shared: wrong calls are refused and change nothing", no((100, t(16)), (101, t(20))) and no((100, t(20)), (100, t(20))) and no((100, t(513))) and no((100, t(500)), (101, t(200))) and no((102, t(97))) and no() and no((100, t(20)), e=engine([0], share=0)) and [e.length(h) for h in (100, 101, 102)] == [0, 0, 4000] and not e.ran)
    try: e._run_shared([(0, t(400)), (1, t(300))]); said = "no error"
    except ValueError as x: said = str(x)
    check("shared: a launch of more rows than the largest graph is refused by name", said == "736 rows: a shared launch has at most 640" and not e.ran, said)
    full = done = bad = 0
    for _ in range(500):
        P = [r.randrange(3000) for _ in range(r.randrange(2, 9))]; e = engine(P, r.choice((0, 1))); L = [r.randrange(17, 65) for _ in P]; state = lambda: [(q["P"], q["E"], len(q["pages"])) if q else None for q in e.kv.seq]; a = state()
        try: e.prefill_many([(100 + i, t(n)) for i, n in enumerate(L)]); done += 1; bad += [e.length(100 + i) for i in range(len(P))] != [p + n for p, n in zip(P, L)]
        except api.EngineFull: full += 1; bad += state() != a or bool(e.ran)
    check("shared: EngineFull comes before the launch and changes nothing for any chat", bad == 0 and full > 20 and done > 20, f"{full} full, {done} done")
    print("     kv.begin knows rows:", rows_known); print("SHARED-TEST-OK" if not BAD else f"FAILED {len(BAD)}"); sys.exit(bool(BAD))


if __name__ == "__main__": main()
