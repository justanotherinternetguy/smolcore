"""test_full.py : a prompt that finds no room on a full card changes nothing (docs/RELEASE_RULE.md, released-4, condition 3).
  python -m cuda_engine.tests.test_full        on the card, at most 60 s, in the folder that holds cuda_engine: the real engine, the card filled up with ballast
  python -m cuda_engine.tests.test_full cpu    without a card: real Model and real book-keeping of the pages, made-up logits (a hash of the text read); then the same with broken engines and with a test that would test nothing: each must FAIL
Two cases: one prompt of 1,024 tokens (two launches) and two pieces of 300 tokens that share a launch. Some pages are left free: enough for the first launch or the first chat, too few for all.
Need and room are reckoned and printed first; if the need is not greater than the room, the test fails. Then: EngineFull, no launch, places, sealed blocks and pages of every chat as before.
With room again: the same bits as chats that never had the trouble, for the chats of the launch, for a third one that was not in it, and for each of the two prompts read alone. Last line FULL-OK, or exit 1"""
import hashlib, random, sys, types
import numpy as np, torch
from cuda_engine.engine.api import EngineFull

LEFT = dict(one=10, two=4)                                                                  # pages left free


def trial(e, fill, clear, growth, left=LEFT, out=print):
    """e: engine; fill(): takes all other memory of the card; clear(): gives it back; growth(): pages that the pool could still get -> all well?"""
    r = random.Random(5); T = lambda n: [r.randrange(1000, 150000) for _ in range(n)]; bad = []; ok = lambda name, x: (out(("ok   " if x else "FAIL ") + name), x or bad.append(name))
    h1, h2, h3, p1, p2, p3, nx, s0, s1 = T(300), T(300), T(300), T(300), T(300), T(300), T(9), T(1024), T(1024)
    def start(): c = [e.new() for _ in range(4)]; [e.prefill(x, t) for x, t in zip(c, (s0, h1, h2, h3))]; return c
    def rest(c): s, a, b, z = c; y = [e.prefill(s, s1)] + [x.clone() for x in e.prefill_many([(a, p1), (b, p2)])] + [e.prefill(z, p3)]; return y + [e.step([(x, nx)]).clone() for x in c]
    c = start(); want = rest(c); [e.free(x) for x in c]; c = start(); s, a, b, z = c
    q = lambda x: e.kv.seq[e._slot(x)]; state = lambda: ([(q(x)["P"], q(x)["E"], len(q(x)["pages"])) for x in c], len(e.kv.empty), e.n["launches"]); pages = lambda x, n: max(0, (q(x)["P"] + n - 256) // 64 - 1 - len(q(x)["pages"]))
    pool, e.kv.empty = e.kv.empty, []; fill()
    for name, f, first, need, keep in (("one prompt of 1,024 tokens", lambda: e.prefill(s, s1), pages(s, 512), pages(s, 1024), left["one"]), ("two pieces of 300 tokens in one launch", lambda: e.prefill_many([(a, p1), (b, p2)]), pages(a, 300), pages(a, 300) + pages(b, 300), left["two"])):
        ok(f"{name}: the pool has {len(pool)} pages, {keep} are left free", len(pool) >= keep); e.kv.empty = pool[:keep]; room = keep + growth(); out(f"     {name}: needs {need} pages, the first launch or chat {first}, room for {room}"); ok(f"{name}: the need is greater than the room, the first part would fit", 0 < first <= room < need); was = state()
        try: f(); said = "no error"
        except EngineFull: said = "EngineFull"
        ok(f"{name}: EngineFull, and nothing has changed", said == "EngineFull" and state() == was); out(f"     {said}; tokens, sealed up to, pages of the four chats, free pages, launches: {was} -> {state()}")
    e.kv.empty = pool; clear()
    if bad: return False                                                                    # the chats are no longer what they should be
    got = rest(c); n = ("one prompt", "shared, first", "shared, second", "the third chat, not in the launch", *(f"9 tokens later, {x}" for x in ("one prompt", "shared, first", "shared, second", "the third chat"))); [ok(f"room again, the same bits as undisturbed: {k}", torch.equal(x, y)) for k, x, y in zip(n, got, want)]
    e.free(s); e.free(z)
    for h, p, k in ((h1, p1, 1), (h2, p2, 2)): x = e.new(); e.prefill(x, h); y = e.prefill(x, p); ok(f"prompt {k} of the launch read alone: the same bits", torch.equal(y, want[k]) and torch.equal(e.step([(x, nx)]), want[4 + k])); e.free(x)
    return not bad


def card():
    from cuda_engine.engine import model, kv_cache as K
    e = model.load_engine(ctx=8192, chats=8); L = []; free = lambda: torch.cuda.mem_get_info()[0]
    def fill():
        torch.cuda.empty_cache()
        while free() > 512 << 20: L.append(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"))
        try:
            while True: L.append(torch.empty(2 << 20, dtype=torch.uint8, device="cuda"))
        except torch.cuda.OutOfMemoryError: print(f"     card filled up, {free() >> 20} MiB free", flush=True)
    def growth(): torch.cuda.empty_cache(); return 16 if free() >= 16 * e.kv.page + K.KEEP else 0
    return trial(e, fill, lambda: (L.clear(), torch.cuda.empty_cache()), growth)


def made_up():
    """Model with its real prefill, prefill_many, step and kv book-keeping; the launch hashes the text of every chat into its logits"""
    from cuda_engine.tests.test_serve import real
    M, K, nv = real(); sent = {}; M.put = lambda t, a: sent.__setitem__(t, np.array(a))
    class KV(K.KV):
        def __init__(k): k.seq = [None] * 8; k.empty, k.pool, k.addr, k.refs = [], [], np.zeros(0, np.int64), np.zeros(0, np.int32); k.pt = torch.zeros(8, 700, dtype=torch.int64); k.dev, k.page, k.np, k.max_ctx, k.cnt, k.exact, k.pools, k.many, k.vq = "cpu", 64, 512, 8192, None, False, 99, 8, {}
        def begin(k, items, width=1, rows=None): super().begin(items, width, rows); k.now = items, rows
        def _grow(k):
            if k.pools == 0: raise torch.cuda.OutOfMemoryError("full")
            k.pools -= 1; super()._grow()
        def _table(k, rows): pass
        def _pages_kernel(k, *a): pass
    class Engine(M.Model):
        def __init__(e): e.kv = KV(); e.slot, e.next, e.max_ctx, e.piece, e.chats, e.many, e.mode = {}, 0, 8192, 512, 8, 8, "fp16"; e.mixed = tuple(range(128, 641, 64)); e.ctl = "ctl"; e.n = dict(launches=0, prefill_tokens=0, steps=0, step_tokens=0); e.text = {}; e.dense = types.SimpleNamespace(tok="tok", ids="ids", last="last", head=types.SimpleNamespace(logits=torch.zeros(16, 8)))
        def graph(e, m, *a, **k): return types.SimpleNamespace(launch=lambda: e.launch(m))
        def launch(e, m):
            items, rows = e.kv.now; h = lambda t: torch.tensor(list(hashlib.blake2b(np.array(t, np.int64).tobytes(), digest_size=8).digest()), dtype=torch.float32)
            for x, (i, n) in enumerate(items):
                at = rows[x] if rows else 0; old = e.text.get(i, [])[:e.kv.length(i)]; new = old + sent["ids"][at:at + n].tolist(); e.text[i] = new
                if m <= 16: e.dense.head.logits[:n] = torch.stack([h(new[:len(old) + j + 1]) for j in range(n)])
                else: e.dense.head.logits[x if rows else 0] = h(new)
    return M, Engine


def cpu():
    M, Engine = made_up(); quiet = lambda *a: None; whole = M.Model._reserve
    def go(left=LEFT, out=quiet):
        e = Engine(); hold = [0]
        def fill(): hold[0], e.kv.pools = e.kv.pools, 0
        def clear(): e.kv.pools = hold[0]
        return trial(e, fill, clear, lambda: 16 * e.kv.pools, left, out)
    good = go(out=print); R = {}
    for name, f in (("reserve is skipped", lambda s, items: None), ("reserve looks at the first chat only", lambda s, items: whole(s, items[:1])), ("reserve looks at the first launch only", lambda s, items: whole(s, [(i, min(n, 512), l) for i, n, l in items]))):
        M.Model._reserve = f; R[name] = go()
    M.Model._reserve = whole; R["the test leaves room for everything"] = go(dict(one=16, two=8)); R["the test leaves no room for the first part"] = go(dict(one=7, two=3))
    for k, v in R.items(): print(("FAIL not noticed: " if v else "ok   noticed: ") + k)
    return good and not any(R.values())


if __name__ == "__main__": ok = cpu() if sys.argv[1:] == ["cpu"] else card(); print("FULL-OK" if ok else "FULL-FAILED", flush=True); sys.exit(not ok)
