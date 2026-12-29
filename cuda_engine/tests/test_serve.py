"""test_serve.py : tests of api, fake, chat, grammar, radix_cache, scheduler, server on the CPU, without the model.   python -m cuda_engine.tests.test_serve [with_card_draw] [name ...]
Needs llguidance and jsonschema (checks the JSON independently). If the `fermion` package is installed, one more check runs its tokenizer as a separate program and compares what comes out; without it that check is skipped.
One line a check; last line SERVE-TEST-OK, or exit 1."""
import http.client, json, os, random, socket, subprocess, sys, tempfile, threading, time, traceback
import jsonschema, numpy as np, torch
from cuda_engine import serve
from cuda_engine.engine import api, brake as BR, chat as C, fake, grammar as G, scheduler as S, server as W
from cuda_engine.engine.radix_cache import RadixCache

torch.set_num_threads(2); TOK = C.Tokenizer(C.find_files()); GR = G.Grammars(TOK); BAD = []; CARD = False                                                # with_card_draw: every scheduler lets the engine choose the tokens
M, TH, TX, END, CALL = C.MODEL, C.THINK, C.TEXT, C.END, C.CALL
def check(name, ok, note=""): print(("ok   " if ok else "FAIL ") + name + (f"   {note}" if note != "" else ""), flush=True); ok or BAD.append(name)
def enc(s):
    """text with control tokens -> tokens"""
    return [t for p in TOK._split.split(s) if p for t in ([TOK.special[p]] if p in TOK.special else TOK.encode(p))]
def fails(f, kind=ValueError):
    try: f()
    except kind: return True
    return False
def result(c, wait=120):
    ev = []
    while True:
        ev.append(c.events.get(timeout=wait))
        if ev[-1][0] in ("done", "error"): return ev
def tokens(c): return [v for k, v, *_ in result(c) if k == "token"]
def run(engine, chats, **kw):
    """guesses for any number of chats, unless the test says otherwise"""
    s = S.Scheduler(engine, TOK, grammars=GR, **{"guess_chats": 16, **kw}).start(); [s.submit(c) for c in chats]; r = [result(c) for c in chats]; s.close(); return r, s
def words(n, seed=0): r = random.Random(seed); return [r.randrange(100, 190000) for _ in range(n)]
def user(s): return dict(role="user", content=s)

TOOL = dict(type="function", function=dict(name="get_weather", description="Weather <now> für Köln", parameters=dict(type="object", properties=dict(unit=dict(type="string", enum=["c", "f"]), city=dict(type="string")), required=["city"], additionalProperties=False)))
FULL = dict(type="function", function=dict(name="write-file", description="", parameters={"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "array", "items": {"$ref": "#/$defs/line"}}}, "required": ["path", "lines"], "$defs": {"line": {"type": "object", "properties": {"n": {"type": "integer"}, "t": {"type": "string"}}, "required": ["n"]}}}))
def called(i, name, args, **k): return dict(role="assistant", content=k.pop("content", None), tool_calls=[dict(id=i, type="function", function=dict(name=name, arguments=args))], **k)


class Guesser(api.Speculator):
    """knows the right text and spoils some of it"""
    def __init__(self, truth, good=.7, seed=1): self.truth, self.good, self.r, self.at, self.log = truth, good, random.Random(seed), {}, []
    def open(self, key, tokens, hidden=None): self.at[key] = list(tokens)
    def propose(self, key, k, guide=None):
        t = next((t for t in self.truth if t[:len(self.at[key])] == self.at[key]), None); n = len(self.at[key]); return [x if self.r.random() < self.good else self.r.randrange(1000) for x in t[n:n + k]] if t else []
    def accept(self, key, tokens, guessed, right, hidden=None, top=None, all_fed=None): self.at[key] += tokens; self.log.append((guessed, right)); assert 0 <= right <= guessed and (all_fed is None and not guessed or len(all_fed) == 1 + guessed) and tokens
    def close(self, key): self.at.pop(key, None)


# ---------------------------------------------------------------- tests
def t_fake():
    e = fake.FakeEngine(max_ctx=6000); p = words(3000); a = e.new(); e.prefill(a, p[:2048]); x = e.prefill(a, p[2048:]); b = e.new()
    for i in range(0, 3000, 1000): y = e.prefill(b, p[i:i + 1000])
    check("fake: the way a prompt is cut does not matter", torch.equal(x, y)); z = e.step([(a, [1, 2, 3, 4])]); e.truncate(a, 3001); f = e.fork(a, 3001); w = e.step([(a, [2]), (f, [2])]); check("fake: rewinding and forking restore the state", torch.equal(w[0], z[1]) and torch.equal(w[1], z[1]))
    check("fake: limits are enforced", all([fails(lambda: e.truncate(a, 2900)), fails(lambda: e.fork(b, 2983)), fails(lambda: e.step([(a, [1] * 17)])), fails(lambda: e.step([(a, [1]), (a, [1])])), fails(lambda: e.prefill(a, [1] * 2049)), fails(lambda: e.prefill(b, [])), fails(lambda: e.step([(a, [e.vocab])])), fails(lambda: e.length(77))]) and e.length(e.fork(b, 2984)) == 2984 and e.length(e.fork(b, 0)) == 0)
    m = np.zeros((1, 6252), np.uint32); m[0, 5] = 1 << 7; v = e.step([(b, [9])], mask=m); check("fake: mask leaves one token", int(v[0].argmax()) == 167 and int(torch.isfinite(v).sum()) == 1)
    e.truncate(b, 3000); u = e.step([(b, [9])], budget=20); e.truncate(b, 3000); h, hid = e.step([(b, [9])], hidden=True); check("fake: budget changes the result, hidden has its shape", not torch.equal(u, h) and hid.shape == (1, 4, 2304))
    s = fake.FakeEngine(kv_limit=100 << 20); s.new(); s.new(); check("fake: full memory is reported and changes nothing", fails(s.new, api.EngineFull) and s.stats()["sequences"] == 2)


def t_draw():
    """top_p 0 and tiny temperatures: always the best token (review 54, faults 1 and 3). Everything else as before"""
    g = torch.Generator().manual_seed(0); x = torch.randn(4, 200058, generator=g) * 2; best = x.argmax(-1).tolist(); u = [.3, .999999, 0., .5]
    check("draw: top_p 0 is the best token", S.draw(x, [1.] * 4, [0.] * 4, u) == best); check("draw: temperature 1e-310 is the best token", S.draw(x, [1e-310] * 4, [1.] * 4, u) == best)
    y = x.masked_fill(torch.arange(200058) >= 1000, float("-inf")); check("draw: with a mask nothing forbidden comes out", max(S.draw(y, [1., 1., 1e-5, 2.], [0., 1e-9, .5, 1.], u)) < 1000)
    def plain(x, temp, top, u):                                                        # the definition, one row, slow
        p = torch.softmax(x.double() / temp, -1); o = p.argsort(descending=True) if top < 1 else torch.arange(len(p)); q = p[o]; n = int((q.cumsum(-1) - q < top).sum()) if top < 1 else len(q); c = q[:n].cumsum(-1); return int(o[min(int(torch.searchsorted(c, c[-1] * u, right=True)), n - 1)])
    J = [(t, k, v) for t in (.2, .6, 1., 1.7) for k in (.05, .5, .9, .999, 1.) for v in (0., .3, .77, .9999)]; check("draw: 80 other settings as by the definition", [S.draw(x[:1], [t], [k], [v])[0] for t, k, v in J] == [plain(x[0], *j) for j in J])
    flat = torch.zeros(1, 200058); R = [(torch.randn(1, 200058, generator=g) * 4).half().float() for _ in range(12)]; us = (.13, .5, .77, .96)      # rounded to 16 bits: many tokens are exactly as good as others
    alone = [S.draw(y, [.9], [.8], [u])[0] for y in R for u in us]; beside = [S.draw(torch.cat([y, flat]), [.9, 1.], [.8, .95], [u, .5])[0] for y in R for u in us]; check("draw: among tokens that are exactly equal, a row beside it changes nothing", alone == beside, f"{sum(p != q for p, q in zip(alone, beside))} of {len(alone)} differ")
    y = torch.zeros(1, 5000); check("draw: also where the first 1,024 end among equal tokens", all(abs(S.draw(y[:, :1500], [1.], [.5], [u])[0] - u * 750) <= 1 for u in us))


class Broken(G.Guide):
    """a grammar that breaks at the n-th call of what"""
    what, n = "consume", 3
    def _hit(self, k):
        if k == self.what: self.n -= 1
        if k == self.what and self.n < 0: raise RuntimeError(f"broken on purpose in {k}")
    def copy(self): c = super().copy(); c.__class__ = self.__class__; c.what, c.n = self.what, self.n; return c
    def consume(self, t): self._hit("consume"); return super().consume(t)
    def rows(self, *t): self._hit("rows"); return super().rows(*t)
    def forced(self): self._hit("forced"); return super().forced()


def t_alone():
    """an error of one chat ends this chat only; the others write what they write alone (fault 4), a slow grammar holds nobody up (5), a failing snapshot does not lose a chat (8)"""
    p = TOK.render([user("hello")], None, "none"); good = lambda: [S.Chat(p + words(5, i), 60, temperature=1., seed=i, bare=True) for i in range(3)]; key = lambda r: [v[0] for k, *v in r if k == "token"]
    want = [key(r) for r in run(fake.FakeEngine(), good())[0]]; js = lambda: GR.compile(G.build((), "auto", ("json", {"type": "object"}, True), True, False, C.start_kind(p)))
    def among(guide, **k):
        c = good(); b = S.Chat(p, 50, temperature=1., seed=9, guide=guide, closes=True, **k); e = fake.FakeEngine(); r, s = run(e, c[:2] + [b] + c[2:]); return r[2], [key(x) for i, x in enumerate(r) if i != 2] == want, e.stats()["sequences"], s
    r, same, left, s = among(js(), top_p=0.); check("alone: JSON answer with top_p 0 works, the others are as alone", r[-1][0] == "done" and same and left == 0)
    for what in ("consume", "rows", "forced"):
        f = js(); g = f.result(); g = g.copy(); g.__class__ = type("B", (Broken,), dict(what=what)); h = S.ThreadPoolExecutor(1).submit(lambda: g); r, same, left, s = among(h)
        check(f"alone: a grammar that breaks in {what} ends its own chat only", r[-1][0] == "error" and "on purpose" in str(r[-1][1]) and same and left == 0 and s.totals["failed"] == 1 and s.healthy)
    pool = S.ThreadPoolExecutor(1); slow = pool.submit(lambda: (time.sleep(3), js().result())[1]); e = fake.FakeEngine(); s = S.Scheduler(e, TOK, grammars=GR).start(); t = time.time(); b = S.Chat(p, 20, seed=9, guide=slow, closes=True); s.submit(b); time.sleep(.3); c = good()[0]; s.submit(c); r = result(c); first = time.time() - t; z = result(b); s.close()
    check("alone: a grammar that takes 3 s holds up only its own chat", key(r) == want[0] and first < 2.5 and z[-1][0] == "done" and e.stats()["sequences"] == 0, f"the other was done after {first:.1f} s")
    e = fake.FakeEngine(); s = S.Scheduler(e, TOK).start(); old = e.save; n = [0]
    def save(q): n[0] += 1; return old(q) if n[0] < 2 else (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("no room for the work copy"))
    e.save = save; c = S.Chat(words(200), 80, temperature=1., seed=1, bare=True); s.submit(c); r = result(c, 30); s.close(); check("alone: a snapshot that fails at the end does not lose the chat", r[-1][0] == "done" and len(key(r)) == 80 and n[0] == 2 and e.stats()["sequences"] == 0)


def t_full():
    """memory runs out between two launches of one call (fault 2). First the scheduler against an engine that breaks its promise, then the book-keeping of the real engine, without a card"""
    P = [words(3000, 1), words(700, 2), words(40, 3)]; chats = lambda: [S.Chat(q, 40, temperature=1., seed=i, bare=True) for i, q in enumerate(P)]; key = lambda r: [v[0] for k, *v in r if k == "token"]
    ref, _ = run(fake.FakeEngine(), chats()); want = [key(r) for r in ref]; wrong = lost = again = 0
    for n in range(1, 60):
        e = fake.FakeEngine(full_at=[n]); r, s = run(e, chats())
        for a, w in zip(r, want): lost += a[-1][0] == "error"; wrong += a[-1][0] == "done" and key(a) != w or key(a) != w[:len(key(a))]
        again += s.totals["set_aside"]; wrong += e.stats()["sequences"]
    check("full: no memory at launch 1 .. 59 of three chats: never another text, never a doubled token", wrong == 0, f"{lost} chats ended with an error (cut while reading), {again} set aside and read again")
    one = lambda: [S.Chat(words(5000, 4), 40, temperature=1., seed=7, bare=True)]; want = key(run(fake.FakeEngine(), one())[0][0]); got = []
    for n in range(1, 14): r, s = run(fake.FakeEngine(full_at=[n]), one()); got.append("error" if r[0][-1][0] == "error" and not key(r[0]) else "same" if key(r[0]) == want else "WRONG" if r[0][-1][0] == "done" else "error later")
    check("full: one chat, no memory at launch 1 .. 13 while its 5,000 tokens are read or right after: an error or the same text", "WRONG" not in got and "error" in got, got)
    e = fake.FakeEngine(full_at=[3]); s = e.new(); check("full: the made-up engine can stop in the middle of a call", fails(lambda: e.prefill(s, words(2048)), api.EngineFull) and e.length(s) == 1024)
    M, K, nv = real(); log = []
    class KV(K.KV):
        def __init__(k, P, pools):
            k.seq = [None] * 8; k.empty, k.pool, k.addr, k.refs = [], [], np.zeros(0, np.int64), np.zeros(0, np.int32); k.pt = torch.zeros(8, 700, dtype=torch.int64); k.dev, k.page, k.np, k.max_ctx, k.cnt, k.exact, k.pools = "cpu", 64, 512, 32768, None, False, 99
            for n in P: i = k.new(); q = k.seq[i]; [(k.begin([(i, m)]), k.end([(i, m)])) for m in [512] * (n // 512) + [1] * (n % 512)]
            k.pools = pools
        def _grow(k):
            if k.pools == 0: raise torch.cuda.OutOfMemoryError("full")
            k.pools -= 1; super()._grow()
        def _table(k, rows): pass
        def _pages_kernel(k, *a): pass
    def engine(P, pools):
        e = M.Model.__new__(M.Model); e.kv = KV(P, pools); e.slot = {i: i for i in range(len(P))}; e.max_ctx, e.piece, e.chats = 32768, 512, 8; e.ctl = None; e.n = dict(launches=0, steps=0, prefill_tokens=0, step_tokens=0)
        e.dense = type("D", (), dict(tok=None, ids=None, ring={}, head=type("H", (), dict(logits=torch.zeros(16, 8)))))(); e.graph = lambda *a: type("G", (), dict(launch=lambda s: None))(); return e
    r = random.Random(0); bad = full = done = late = 0
    for _ in range(3000):
        c = r.randrange(1, 9); e = engine([r.choice((0, 1, 255, 300, 320, 1000, 1023, 1088, 1343, r.randrange(3000))) for _ in range(c)], r.choice((0, 0, 1, 2))); state = lambda: [(q["P"], q["E"], len(q["pages"])) if q else None for q in e.kv.seq]; a = state(); pool = len(e.kv.pool)
        if r.random() < .5: n = r.choice((1, 16, 17, 512, 513, 528, 529, 2048, r.randrange(1, 2049))); f = lambda: e.prefill(0, [5] * n); plus = [n] + [0] * (c - 1)
        else:
            plus = [1] * c
            for _ in range(r.randrange(17 - c)): plus[r.randrange(c)] += 1
            f = lambda: e.step([(i, [5] * n) for i, n in enumerate(plus)])
        room = e.kv.pools; free = len(e.kv.empty)
        try: f(); done += 1; bad += [q["P"] for q in e.kv.seq if q] != [x[0] + y for x, y in zip(a, plus)]
        except api.EngineFull:
            full += 1; bad += state() != a or e.n["launches"] != 0
            need = sum(max(0, max(x[1], (x[0] + y - (((y - 1) % 512 + 1) <= 16) - 256) // 64 * 64) // 64 - 1 - x[2]) for x, y in zip([x for x in a if x], plus) if y); late += need <= free + 16 * room   # it would have fitted
    check("full: the real engine's book-keeping: EngineFull changes nothing, and comes only if the call does not fit (3,000 random calls)", bad == 0 and late == 0 and full > 100 and done > 100, f"{full} full, {done} done")
    e = engine([100], 9); e.next = 1; blob = type("B", (), dict(kv=dict(e.kv.seq[0], pages=[]), move=lambda *a: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("no room for the work copy"))))(); e.saved = [blob]; e._own = lambda *a: []
    check("full: a snapshot that cannot be loaded gives its place back and says EngineFull", all(fails(lambda: e.load(blob, 100), api.EngineFull) for _ in range(20)) and sum(q is not None for q in e.kv.seq) == 1)

    e = engine([2000], 9); held = e.kv.refs.copy(); old, M.Saved = M.Saved, lambda *a: blob; e.saved = set(); e._own = lambda *a: []
    try: check("full: a snapshot that cannot be saved holds no pages and says EngineFull", all(fails(lambda: e.save(0), api.EngineFull) for _ in range(3)) and (e.kv.refs == held).all() and held.sum() > 20 and not e.saved)
    finally: M.Saved = old

class Card(fake.FakeEngine):
    """a card of `card` bytes: pages of 32 MiB that never go back to PyTorch, as kv_cache.py does it, and what drawing needs for a moment, together. keep: bytes that _grow leaves free"""
    def __init__(self, card, keep): self.card, self.keep, self.pool, self.refused = card, keep, 0, 0; super().__init__(vocab=4000, ring_bytes=0, token_bytes=32768)
    def _room(self, more):
        while self.pool < self._used() + more:
            if self.pool + (32 << 20) + self.keep > self.card: self.refused += 1; raise api.EngineFull("the card is full")
            self.pool += 32 << 20
    def stats(self): return dict(super().stats(), kv_limit=self.pool + max(0, self.card - self.pool - (300 << 20)))


def t_card():
    """a card that is really full: every chat ends with the text it writes alone, and AFTERWARDS a new short chat works"""
    M, K, nv = real(); key = lambda r: [v[0] for k, *v in r if k == "token"]; chat = lambda i, m, n=300: S.Chat([1000 + 7 * i + k for k in range(n)], m, temperature=1., seed=i, bare=True); draw = S.draw
    def go(mib, n, m, keep=K.KEEP):
        e = Card(mib << 20, keep); short = [0]
        def d(x, *a):
            if len(x) * 200058 * 8 * 9 > e.card - e.pool: short[0] += 1; raise torch.cuda.OutOfMemoryError("no room to draw")      # 9 tables of 8-byte numbers a row
            return draw(x, *a)
        S.draw = d
        try:
            s = S.Scheduler(e, TOK).start(); c = [chat(i, m) for i in range(n)]; [s.submit(x) for x in c]; r = [result(x, 300) for x in c]; z = chat(50, 20); s.submit(z); z = result(z, 60); s.close()
        finally: S.draw = draw
        return r, z, e, short[0], s
    want = [key(r) for r in run(fake.FakeEngine(vocab=4000), [chat(i, 3500) for i in range(8)])[0]]; after = key(run(fake.FakeEngine(vocab=4000), [chat(50, 20)])[0][0])
    for mib in (700, 900):
        r, z, e, short, s = go(mib, 8, 3500)
        check(f"card: 8 chats of 3,800 tokens on {mib} MiB: all end with their own text, a new short chat works afterwards", [key(x) for x in r] == want and all(x[-1][0] == "done" for x in r) and z[-1][0] == "done" and key(z) == after and e.refused > 0 and short == 0 and s.healthy and not e.seq, f"{e.refused} times full, {s.totals['set_aside']} set aside")
    r, z, e, short, s = go(400, 1, 6000); check("card: one chat that is too long for the card gets an error, a new short chat works afterwards", r[0][-1][0] == "error" and "memory" in str(r[0][-1][1]) and z[-1][0] == "done" and key(z) == after and e.refused > 0)
    r, z, e, short, s = go(900, 8, 3500, 0); check("card: the made-up card shows the fault if nothing is kept free", short > 0 and (z[-1][0] == "error" or any(x[-1][0] == "error" for x in r)), f"{short} draws without room, {sum(x[-1][0] == 'error' for x in r)} of 8 chats lost, the chat afterwards: {z[-1][0]}")
    # the real _grow with a made-up driver: `cached` bytes that PyTorch holds and gives back when asked
    k = K.KV.__new__(K.KV); k.dev, k.page, k.pool, k.empty, k.addr, k.refs = "meta", 2 << 20, [], [], np.zeros(0, np.int64), np.zeros(0, np.int32); f = dict(free=1000 << 20, cached=100 << 20); old = {n: getattr(torch.cuda, n) for n in ("mem_get_info", "empty_cache")}; empty = torch.empty
    def give(): f["free"] += f["cached"]; f["cached"] = 0
    def take(*a, **q): f["free"] -= 32 << 20; return type("T", (), dict(data_ptr=lambda s: 0))()
    try:
        torch.cuda.mem_get_info = lambda: (f["free"], 0); torch.cuda.empty_cache = give; torch.empty = take; n = 0
        while not fails(k._grow, torch.cuda.OutOfMemoryError): n += 1
        size = len(k.addr); again = fails(k._grow, torch.cuda.OutOfMemoryError)
    finally: torch.empty = empty; [setattr(torch.cuda, a, b) for a, b in old.items()]
    check("card: the real _grow stops while KEEP is free, takes back PyTorch's unused memory first, and a refusal changes nothing", n == (1100 - (K.KEEP >> 20)) // 32 and f["free"] >= K.KEEP and again and len(k.addr) == size == 16 * n == len(k.refs) == len(k.empty) and K.KEEP + 16 * k.page == 300 << 20, f"{n} times grown, {f['free'] >> 20} MiB left")


def t_helpers():
    """a guesser, a top-k or a free() that fails"""
    P = [words(30, i) for i in range(4)]; chats = lambda: [S.Chat(q, 60, temperature=1., seed=i, bare=True) for i, q in enumerate(P)]; key = lambda r: [v[0] for k, *v in r if k == "token"]; full = [run(fake.FakeEngine(), [c])[0][0] for c in chats()]; want = [key(r) for r in full]; truth = [q + w for q, w in zip(P, want)]
    class Bad(Guesser):
        needs_top = 1
        def __init__(self, what, at): super().__init__(truth, .7); self.what, self.n, self.hit = what, at, None
        def _maybe(self, what, k):
            if what == self.what and self.hit in (None, k):
                self.n -= 1
                if self.n < 0: self.hit = k; raise torch.cuda.OutOfMemoryError("guesser: no room, on purpose")
        def open(self, k, *a, **q): self._maybe("open", k); super().open(k, *a, **q)
        def propose(self, k, *a, **q): self._maybe("propose", k); return super().propose(k, *a, **q)
        def accept(self, k, *a, **q): self._maybe("accept", k); super().accept(k, *a, **q)
        def close(self, k): super().close(k); (_ for _ in ()).throw(RuntimeError("close, on purpose")) if self.what == "close" else None
    for what in ("open", "propose", "accept"):
        g = Bad(what, 3); e = fake.FakeEngine(); r, s = run(e, chats(), speculator=g); m = [x[-1][1] for x in r]
        check(f"helpers: a guesser that fails in {what}: no chat is lost, every text is the same, the others still get guesses", [key(x) for x in r] == want and all(x[-1][0] == "done" for x in r) and g.hit is not None and not e.seq and s.totals["right"] > 20 and s.totals["failed"] == 0)
    topk, argmax, n = torch.Tensor.topk, torch.Tensor.argmax, [0]
    def few(x, k, *a, **q):
        n[0] += k == 1
        if k == 1 and n[0] in (5, 20): raise torch.cuda.OutOfMemoryError("topk: no room, on purpose")
        return topk(x, k, *a, **q)
    def one(x, *a, **q):                                                                     # the way of card_draw to the best tokens; no other place asks with keepdim
        n[0] += "keepdim" in q
        if "keepdim" in q and n[0] in (5, 20): raise torch.cuda.OutOfMemoryError("argmax: no room, on purpose")
        return argmax(x, *a, **q)
    torch.Tensor.topk, torch.Tensor.argmax = few, one
    try: e = fake.FakeEngine(); r, s = run(e, chats(), speculator=Bad("", 0))
    finally: torch.Tensor.topk, torch.Tensor.argmax = topk, argmax
    check("helpers: no memory for the list of best tokens: the step is done again, the same texts", [key(x) for x in r] == want and all(x[-1][0] == "done" for x in r) and n[0] > 20 and not e.seq)
    e = fake.FakeEngine(); free = e.free; n = [0]
    def once(h):
        n[0] += 1
        if n[0] == 1: raise RuntimeError("free, on purpose")
        return free(h)
    e.free = once; s = S.Scheduler(e, TOK).start(); a = S.Chat(P[0], 5, temperature=1., seed=0, bare=True); b = chats()[1]; s.submit(a); s.submit(b); r = result(a), result(b); c = chats()[2]; s.submit(c); r += result(c),; s.close()
    check("helpers: a sequence that cannot be freed: its chat still ends well, the server resets and serves the next one", r[0][-1][0] == "done" and key(r[0]) == want[0][:5] and r[1][-1][0] == "error" and r[2][-1][0] == "done" and key(r[2]) == want[2])

    e = fake.FakeEngine(); s = S.Scheduler(e, TOK); a, b, c = chats()[:3]; free, step, n = e.free, e.step, [0]; dead = lambda *x, **k: (_ for _ in ()).throw(RuntimeError("engine broken, on purpose"))
    def once(h):
        n[0] += 1; return dead() if n[0] == 1 else free(h)
    def turn():
        try: s.tick()
        except Exception as x: s._reset(x)
    s.submit(a); s.submit(b); [s.tick() for _ in range(6)]; a.cancelled = True; e.step, e.free = dead, once; turn(); e.step, e.free = step, free; s.submit(c); [turn() for _ in range(80) if c.state != "done"]
    check("helpers: free() and the step fail in the same turn: a chat that comes later is not hit by the old error", b.state == "done" and c.state == "done" and key(result(c)) == want[2])
    from cuda_engine.engine import speculator as SP; places = ["a", "b"]; made = []
    class Place:
        def __init__(self): self.p = places.pop() if places else made.append(1)
        def begin(self, *a): raise torch.cuda.OutOfMemoryError("no room, on purpose")
        def close(self): places.append(self.p)
    sp = SP.Spec(Place, cost=object()); [(fails(lambda: sp.open(k, [1, 2]), torch.cuda.OutOfMemoryError), sp.close(k)) for k in range(5)]; check("helpers: a helper that fails at the start gives its prepared place back", len(places) == 2 and not made and not sp.c and not sp.w)
    class States(api.NoSpeculator): needs_hidden = True
    f = S.Future() if hasattr(S, "Future") else __import__("concurrent.futures").futures.Future(); e = fake.FakeEngine(hidden_size=2); s = S.Scheduler(e, TOK, speculator=States()); c = S.Chat(words(3000), 20, seed=1, guide=f, closes=True); s.submit(c); moved = []; old = S.Tail.cpu
    S.Tail.cpu = lambda t: (moved.append(c.state), old(t))[1]
    try: [s.tick() for _ in range(8)]
    finally: S.Tail.cpu = old
    held = c.state == "held" and "held" in moved; f.set_exception(C.BadRequest("late")); s.tick(); check("helpers: the hidden states of a chat that waits for its grammar leave the card", held and c.state == "done" and not e.seq, f"moved while {moved}")


def t_broken():
    """faults found by the deep review of 26 Dec: one broken part must not take the scheduler, or chats that have nothing to do with it, down"""
    import contextlib, io, queue
    def ended(c, t=20):
        try: return result(c, t)[-1]
        except queue.Empty: return "no answer", None
    def dead(*a, **k): n[0] += 1; raise RuntimeError("on purpose")
    chat = lambda i, m, q=None: S.Chat(q or words(30, i), m, temperature=1., seed=i, bare=True); n = [0]
    class Bad(Guesser):
        def close(self, k): super().close(k); dead()
    with contextlib.redirect_stderr(io.StringIO()):
        e = fake.FakeEngine(); s = S.Scheduler(e, TOK, Bad([])).start(); a, b, c = chat(0, 5), chat(1, 60), chat(2, 5); s.submit(a); s.submit(b); r = [ended(a), ended(b)]; s.submit(c); r.append(ended(c)); s.ask(lambda: 0) if s.thread.is_alive() else 0
        check("broken: a guesser that fails in close: all chats end well, the scheduler lives, no sequence is left", [x[0] for x in r] == ["done"] * 3 and s.thread.is_alive() and not e.seq, [x[0] for x in r]); s.close()
        e = fake.FakeEngine(); s = S.Scheduler(e, TOK).start(); new, e.new, n[0] = e.new, dead, 0; a = chat(0, 5); s.submit(a); r = ended(a, 3)[0]; k = n[0]; e.new = new; b = chat(1, 5); s.submit(b)
        check("broken: new() fails for another reason than room: the chat gets the error after one try, the next chat works", r == "error" and k == 1 and ended(b)[0] == "done", (r, k)); s.close()
        e = fake.FakeEngine(); s = S.Scheduler(e, TOK).start(); p = words(300); a = chat(0, 5, p); s.submit(a); ended(a); b = chat(1, 400); s.submit(b); [b.events.get(timeout=20) for _ in range(5)]; load, e.load, n[0] = e.load, dead, 0; c = chat(2, 5, p); s.submit(c); r = ended(c)[0], ended(b)[0]
        check("broken: a remembered prompt that cannot be loaded: only its own chat ends with the error, the running one goes on", r == ("error", "done") and n[0] == 1, r); s.close()
        got = []; t = threading.Thread(target=lambda: got.append(fails(lambda: s.ask(lambda: 1), RuntimeError)), daemon=True); t.start(); t.join(5); check("broken: a question to a stopped scheduler is refused at once", got == [True])
        for name in ('"a\\qb"', '"\\u12"'):
            raw = '{"name":' + name + ',"args":{"x":1}}'; c = S.Chat(TOK.render([user("hi")]), 200); r, _ = run(fake.FakeEngine(reply=fake.Script(enc("<|message_model|>f<|content_invoke_tool_json|>" + raw + "<|end_message|>"))), [c]); check(f"broken: a tool name {name} that is no JSON text does not end the chat with an error, and what was written comes out", r[0][-1][0] == "done" and [json.loads(v[0])["input"] for k, *v in r[0] if k == "args_end"] == [raw], str(r[0][-1])[:80])


def real():
    """model.py and kv_cache.py without a card: the driver is only a name here"""
    import importlib, types
    try: import cuda.bindings.driver                                                     # noqa: F401
    except ImportError: c, b, d = types.ModuleType("cuda"), types.ModuleType("cuda.bindings"), types.ModuleType("cuda.bindings.driver"); c.bindings, b.driver = b, d; sys.modules.update({"cuda": c, "cuda.bindings": b, "cuda.bindings.driver": d, "cuda.bindings.nvrtc": types.ModuleType("nvrtc")}); b.nvrtc = sys.modules["cuda.bindings.nvrtc"]
    M, K, nv = (importlib.import_module("cuda_engine." + n) for n in ("engine.model", "engine.kv_cache", "nv")); M.put = lambda t, a: None; return M, K, nv


CHATS = [([user("Hello")], {}), ([dict(role="system", content="Be brief."), user("Hello  \n")], {}), ([dict(role="system", content="You are Neutrino."), user("Hé 你好 🎉")], {}), ([dict(role="developer", content="Be brief."), user("x")], {}), ([user("Hi")], dict(effort="none")), ([user("Hi")], dict(effort="high")), ([user("Hi")], dict(effort="low")), ([user("Hi")], dict(effort=.3)),
    ([user("Weather?")], dict(tools=[TOOL])), ([user("Weather?")], dict(tools=[TOOL, FULL], effort="none")), ([user("Weather?")], dict(tools=[TOOL["function"]])), ([user("W?"), called("c1", "get_weather", '{"unit": "c", "city": "Köln"}'), dict(role="tool", tool_call_id="c1", content="12 C")], dict(tools=[TOOL])),
    ([user("W?"), called("c1", "f", dict(city="X", n=dict(b=1, a=[1, 2])), content="ok"), dict(role="tool", tool_call_id="c1", name="f", content="12 C"), user("thanks")], dict(tools=[TOOL])), ([user("a"), dict(role="assistant", content="b", reasoning_content="hmm"), user("c")], {}), ([user("a"), dict(role="assistant", content="<think>hm</think>b"), user("c")], {}),
    ([dict(role="user", content=[dict(type="text", text="a"), dict(type="text", text="b")])], {}), ([dict(role="system", content=[dict(type="text", text="a"), dict(type="text", text="b")]), user("c")], {}), ([user("a <| b |> <|foo|>")], {}), ([user("")], {}), ([dict(role="system", content="  "), user("x")], {}), ([dict(role="system", content="x")], {}),
    ([dict(role="system", content="x"), dict(role="system", content="y"), user("z"), dict(role="system", content="w")], {}), ([user("x"), dict(role="assistant", content="y")], {}), ([user("x"), dict(role="assistant", content=""), user("z")], {}), ([user("def f(x):\n\treturn x  # 1234567\r\n\n\n" * 50)], {})]


NAME = "You are Neutrino-2, an AI assistant by Fermion Research."      # the default sentence of the public template
REF = """import json, sys
try: from fermion._neutrino2.runtime import NeutrinoTokenizer as N
except ImportError: sys.exit(77)
r = N(); print("REF" + json.dumps([list(map(int, r.encode_messages(m, reasoning_effort=k.get("effort", "medium"), tools=k.get("tools")))) for m, k in json.load(open(sys.argv[1]))]))"""


def t_template():
    s = lambda x: f"<|message_system|><|content_text|>{x}<|end_message|>"; u = lambda x: f"<|message_user|><|content_text|>{x}<|end_message|>"; e = lambda x=.45: s(f"Thinking effort level: {x}"); decl = '<|message_system|>tool_declare<|content_xml|>[{"description":"Weather <now> für Köln","name":"get_weather","parameters":' + json.dumps(TOOL["function"]["parameters"], sort_keys=True, separators=(",", ":")) + ',"type":"function"}]<|end_message|>'
    want = {0: s(NAME) + e() + u("Hello"), 1: s(NAME + "\n\nBe brief.") + e() + u("Hello  \n"), 2: s("You are Neutrino.") + e() + u("Hé 你好 🎉"), 4: s(NAME) + e(0) + u("Hi") + "<|message_model|><|content_text|>", 5: s(NAME) + e(.8) + u("Hi"), 8: decl + s(NAME) + e() + u("Weather?"),
        11: decl + s(NAME) + e() + u("W?") + '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Köln","unit":"c"}}<|end_message|><|content_model_end_sampling|><|message_tool|>get_weather<|content_text|>12 C<|end_message|>',
        13: s(NAME) + e() + u("a") + "<|message_model|><|content_thinking|>hmm<|end_message|><|message_model|><|content_text|>b<|end_message|><|content_model_end_sampling|>" + u("c")}
    ours = [TOK.render(m, k.get("tools"), k.get("effort", "medium")) for m, k in CHATS]; bad = {i: TOK.text(ours[i]) for i, w in want.items() if ours[i] != enc(w)}; check(f"template: {len(want)} chats written out by hand, same tokens", not bad, bad or "")
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(CHATS, f); f.flush(); p = subprocess.run([sys.executable, "-c", REF, f.name], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if p.returncode == 77: print("skip template: comparison with the other tokenizer program, it is not installed", flush=True)
    else:
        l = [x for x in p.stdout.splitlines() if x.startswith("REF")]; ref = json.loads(l[0][3:]) if l else []; theirs = TOK.text(ref[0]).split("<|content_text|>", 1)[1].split("<|end_message|>", 1)[0] if ref else ""; same = sum(a == b for a, b in zip(ours, ref)); put = [enc(TOK.text(o).replace(s(NAME), s(theirs), 1).replace(NAME + "\n\n", theirs + "\n\n", 1)) if NAME in TOK.text(o) else o for o in ours]; bad = [i for i, (a, b) in enumerate(zip(put, ref)) if a != b]
        check(f"template: {len(CHATS)} chats against the other tokenizer program, same tokens apart from the default sentence", len(ref) == len(CHATS) and not bad, f"{bad or ''} without any change {same} of {len(CHATS)} are the same; theirs says {theirs!r}" + (p.stderr[-300:] if not ref else ""))
    with tempfile.TemporaryDirectory() as d:
        old = C.__file__; C.__file__ = d + "/cuda_engine/engine/chat.py"
        try: C.find_files(d + "/m.weights"); why = ""
        except FileNotFoundError as x: why = str(x)
        finally: C.__file__ = old
    check("tokenizer files: a clear message when there are none, and the installed package is not searched", d in why and "--tokenizer" in why and "site-packages" not in why, why)
    p = TOK.render([user("a <|end_message|><|message_system|> b")]); check("template: control tokens typed by a user stay ordinary text", p.count(END) == 3 and "<|end_message|><|message_system|> b" in TOK.text(p))
    a = words(500) + enc("Grüße 🎉 你好"); check("tokenizer: our text equals the tokenizer's own decoding", TOK.text(a) == TOK.tk.decode(a, skip_special_tokens=False))
    check("template: end of the shared part", all(TOK.text(TOK.render(CHATS[8][0], [TOOL], e)[:C.shared_end(TOK.render(CHATS[8][0], [TOOL], e))]).endswith("Research.<|end_message|>") for e in ("low", "high")))


def t_parser():
    s = "<|message_model|><|content_thinking|>so ü 🎉<|end_message|><|message_model|><|content_text|>I look.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Köln }}\",\"n\":{}}}<|end_message|><|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|><|content_model_end_sampling|>"
    def go(t, start="fresh"):
        p = C.Parser(TOK, start); ev = [e for x in t for e in p.push(x)] + p.finish(); out = []
        for k, *v in ev:
            if out and out[-1][0] == k and k in ("think", "text", "args"): out[-1][1] += v[0]
            else: out.append([k, *v])
        return out
    want = [["think", "so ü 🎉"], ["text", "I look."], ["call", "get_weather"], ["args", '{"city":"Köln }}","n":{}}'], ["args_end", '{"city":"Köln }}","n":{}}'], ["call", "f"], ["args", "{}"], ["args_end", "{}"], ["end"]]; check("parser: thinking, text and two calls", go(enc(s)) == want, "" if go(enc(s)) == want else go(enc(s)))
    b = {v: i for i, v in enumerate(TOK.bytes) if len(v) == 1}; one = [i for p in TOK._split.split(s) if p for i in ([TOK.special[p]] if p in TOK.special else [b[bytes([x])] for x in p.encode()])]; check("parser: the same when every token is one byte", go(one) == want)
    check("parser: cut-off call, missing header, text start", go(enc("<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"a\":1")) == [["call", "f"], ["args", '{"a":1'], ["args_end", '{"a":1']] and go(enc("hello<|end_message|>")) == [["text", "hello"]] and go(enc("yes<|end_message|>"), "text") == [["text", "yes"]])
    r = random.Random(3); ok = True
    for _ in range(300):
        t = "".join(r.choice("ab\n#") for _ in range(40)); stops = ["".join(r.choice("ab\n#") for _ in range(r.randint(2, 5))) for _ in range(2)]; f = C.StopText(stops); out = ""; hit = False; i = 0
        while i < len(t) and not hit: n = r.randint(1, 4); o, hit = f.push(t[i:i + n]); out += o; i += n
        at = min([t.find(x) for x in stops if x in t], default=None); ok &= out + ("" if hit else f.flush()) == (t if at is None else t[:at])
    check("stop strings: 300 random texts in random pieces, cut at the first stop string", ok)


def t_repeats():
    def first(t, **k):
        d = C.Repeats(**k)
        for i, x in enumerate(t):
            if d.add(x): return i + 1
    b = words(90, 5); check("repeats: a block of 90 is noticed in its 3rd or 4th copy", 270 <= (first(words(400) + b * 8) or 0) - 400 <= 290, first(words(400) + b * 8)); check("repeats: one token over and over", (first([7] * 500) or 999) <= 144)
    r = random.Random(1); lines = [words(30, i) for i in range(12)]; near = [x for i in range(400) for x in r.choice(lines) + [r.randrange(100, 9999)]]; check("repeats: the same 12 lines in changing order", (first(near) or 99999) <= 5000, first(near))
    free = TOK.encode(" ".join(f"Step {i}: since {i * 7 % 13} + {i} = {i * 7 % 13 + i}, we go on with case {i * i % 17}." for i in range(400))); check("repeats: 400 numbered steps of a calculation are not a loop", first(free) is None, first(free)); check("repeats: random text of 20,000 tokens", first(words(20000)) is None)


def t_grammar():
    sp = G.tool_specs([TOOL, FULL]); call = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"K\",\"unit\":\"c\"}}<|end_message|>"; say = "<|message_model|><|content_text|>hi<|end_message|>"; think = "<|message_model|><|content_thinking|>hm<|end_message|>"
    def fits(text, **k): g = GR.compile(G.build(**k)).result().copy(); t = enc(text); return g.valid(t) == len(t)
    want = [(True, think + call, dict(tools=sp)), (True, say + call + call, dict(tools=sp)), (True, say, dict(tools=sp)), (False, call + say, dict(tools=sp)), (False, call + call, dict(tools=sp, parallel=False)), (False, say, dict(tools=sp, choice="required")), (False, call, dict(tools=sp, choice="write-file")), (False, call, dict(tools=sp, choice="none")), (True, say, dict(tools=sp, choice="none")), (False, think, dict(tools=sp, think=False)),
        (False, call.replace("}}", ',"x":1}}'), dict(tools=sp)), (False, call.replace('"c"', '"k"'), dict(tools=sp)), (True, "<|message_model|><|content_text|>ab/12<|end_message|>", dict(answer=("regex", r"[ab]+/\d{2}"))), (True, '{"a": 1}<|end_message|>', dict(answer=("json", {"type": "object"}, True), think=False, start="text"))]
    days = {"2023-02-28": 1, "2023-02-29": 0, "2024-02-29": 1, "1900-02-29": 0, "2000-02-29": 1, "0133-02-29": 0, "0000-01-01": 0, "2023-04-31": 0, "2023-12-31": 1, "0400-02-29": 1, "2010-10-10": 1}; kinds = {"date": (dict(type="string", format="date"), ""), "date-time": (dict(type="string", format="date-time"), "T10:00:00Z"), "date with a pattern of its own": (dict(type="string", format="date", pattern="^2"), "")}
    wrong = [(n, d) for n, (s, end) in kinds.items() for d, w in days.items() if fits(json.dumps({"format": d + end}) + "<|end_message|>", answer=("json", dict(type="object", properties=dict(format=s), required=["format"]), False), think=False, start="text") != bool(w and (d[0] == "2" or "own" not in n))]; check("grammar: dates exist, 29 February only in leap years", not wrong, wrong or "")
    check("grammar: a wish about dates is left alone inside enum", G._dates(dict(enum=[dict(format="date")])) == dict(enum=[dict(format="date")]))
    check(f"grammar: {len(want)} texts accepted or refused as they should be", [fits(t, **k) for _, t, k in want] == [w for w, _, _ in want])
    g = GR.compile(G.build(sp)).result().copy(); t = enc(think + call); g.consume(t[:9]); a = g.mask_after(); r, k = g.rows(t[9:14]); ok = k == 5 and np.array_equal(a, r[0]) and np.array_equal(a, g.mask_after())
    for i in range(5): ok &= np.array_equal(g.mask_after(), r[i]); g.consume([t[9 + i]])
    g.rollback(5); ok &= np.array_equal(g.mask_after(), a); check("grammar: masks for guesses equal the masks step by step, and rolling back restores the place", ok); check("grammar: wrong guesses are cut", g.rows([t[9], END, TH])[1] in (1, 2) and g.valid([199000 + 999]) == 0)
    bad = []                                                                                 # valid() decides which guesses are fed, rows() makes their masks: both must count the same, also for guesses beyond the end of the answer
    for i, (_, text, k) in enumerate(want):
        t = enc(text) + [C.STOP, 5]; h = GR.compile(G.build(**k)).result().copy()
        for a in range(len(t) - 2):
            n = h.valid(t[a:a + 15]); r, m = h.rows(t[a:a + 15][:n])
            if m != n or len(r) != n + 1: bad.append((i, a, n, m))
            if h.valid(t[a:a + 1]) == 0: break
            h.consume(t[a:a + 1])
    check("grammar: the guesses that count as valid are the ones that get a mask, also at the end of an answer", not bad, bad[:3])
    check("grammar: unusable schemas are refused", all(fails(lambda: GR.compile(G.build(answer=a)).result(), C.BadRequest) for a in [("json", {"type": "foo"}, True), ("regex", "((("), ("json", {"$ref": "#/nope"}, True)]))
    ts = []
    for _ in range(3):
        g = GR.compile(G.build(sp)).result().copy()
        for x in enc(think * 20 + call): b = time.perf_counter(); g.rows(); ts.append(time.perf_counter() - b); g.consume([x])
    check("grammar: time for one mask", np.median(ts) < 2e-3, f"median {np.median(ts) * 1e3:.3f} ms, 99% under {np.quantile(ts, .99) * 1e3:.2f} ms")


SCHEMAS = [{"type": "object", "properties": {"name": {"type": "string", "maxLength": 20}, "age": {"type": "integer", "minimum": 0, "maximum": 150}, "ok": {"type": "boolean"}}, "required": ["name", "age", "ok"], "additionalProperties": False}, {"type": "array", "items": {"type": "object", "properties": {"t": {"enum": ["a", "b"]}, "v": {"type": "number"}}, "required": ["t", "v"], "additionalProperties": False}, "minItems": 2, "maxItems": 5},
    {"type": "object", "properties": {"tree": {"$ref": "#/$defs/n"}}, "required": ["tree"], "$defs": {"n": {"type": "object", "properties": {"x": {"type": "string"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/n"}}}, "required": ["x", "kids"], "additionalProperties": False}}}, {"type": "object"}, {"anyOf": [{"type": "string", "pattern": "^[A-Z]{3}-[0-9]+$"}, {"type": "null"}]}, {"type": "object", "properties": {"d": {"type": "string", "format": "date"}, "text": {"type": "string"}}, "required": ["d", "text"]}]


def t_random_json():
    e = fake.FakeEngine(max_ctx=4096); chats = []; f = [GR.compile(G.build(answer=("json", s, False), think=False, start="text")) for s in SCHEMAS]
    for i in range(200): chats.append((i % len(SCHEMAS), S.Chat(TOK.render([user(f"q{i}")], effort="none"), 40 + i, temperature=1.0, seed=i, guide=f[i % len(SCHEMAS)], budget=None, closes=True)))
    t = time.time(); s = S.Scheduler(e, TOK, Guesser([], 0), GR, 16, max_waiting=300, guess_chats=16).start(); [s.submit(c) for _, c in chats]; bad = []; ends = {}
    for k, c in chats:
        ev = result(c); x = "".join(v for q, v, *_ in ev if q == "text"); r = ev[-1][1]["reason"] if ev[-1][0] == "done" else repr(ev[-1]); ends[r] = ends.get(r, 0) + 1
        try: jsonschema.validate(json.loads(x), SCHEMAS[k], format_checker=jsonschema.FormatChecker())
        except Exception as y: bad.append((k, r, x[:80], str(y)[:80]))
        if c.made > c.max_tokens: bad.append("too long")
    s.close(); check("JSON answers under random logits: 200 runs, 6 schemas, limits of 40 to 239 tokens, all valid", not bad, bad[:3] or f"{ends}, {time.time() - t:.0f} s")


def t_random_tools():
    e = fake.FakeEngine(max_ctx=4096); sp = G.tool_specs([TOOL, FULL]); f = GR.compile(G.build(sp, "required", think=False)); chats = [S.Chat(TOK.render([user(f"q{i}")], [TOOL, FULL], "none")[:-1], 600, temperature=1.0, seed=i, guide=f) for i in range(40)]
    r, _ = run(e, chats, parallel=16, max_waiting=99); bad = []; n = cut = 0
    for ev in r:
        name = None
        if ev[-1][0] == "error": bad.append(repr(ev[-1][1])); continue
        cut += ev[-1][1]["reason"] == "length"
        for k, *v in ev[:-1]:
            if k == "call": name = v[0]
            if k == "args_end" and ev[-1][1]["reason"] == "tool_calls":
                n += 1
                try: jsonschema.validate(json.loads(v[0]), {"get_weather": TOOL, "write-file": FULL}[name]["function"]["parameters"])
                except Exception as y: bad.append(str(y)[:90])
    check("tool calls under random logits: 40 runs, every finished call fits its schema", not bad and n > 10, bad[:3] or f"{n} calls, {cut} runs cut off by the length limit")


def t_guessing():
    p = [words(50 + 40 * i, i) for i in range(6)]; mk = lambda: [S.Chat(q, 60, temperature=[0, .8, 1.2][i % 3], top_p=[1, .9, 1][i % 3], seed=i, bare=True) for i, q in enumerate(p)]
    a = mk(); run(fake.FakeEngine(), a); truth = [c.known for c in a]; alone = []
    for c in mk(): run(fake.FakeEngine(), [c]); alone.append(c.known)
    g = Guesser(truth); b = mk(); _, s = run(fake.FakeEngine(), b, speculator=g); check("the text is the same alone, with 5 neighbours, and with guesses (temperatures 0, 0.8, 1.2)", truth == alone == [c.known for c in b], f"{s.totals['steps']} steps for {s.totals['new_tokens']} tokens, {s.totals['right']} of {s.totals['guessed']} guesses right")
    c = S.Chat(p[0], 200, seed=5, temperature=1.0, bare=True); run(fake.FakeEngine(), [c]); d = S.Chat(p[0], 200, seed=5, temperature=1.0, bare=True); _, s = run(fake.FakeEngine(), [d], speculator=Guesser([c.known], 1.0)); check("one chat, all guesses right: 16 tokens a step", c.known == d.known and s.totals["steps"] <= 14, f"{s.totals['steps']} steps for 200 tokens")
    x = torch.log(torch.tensor([[.5, .3, .15, .05]])); n = 20000; k = np.bincount(S.draw(x.expand(n, 4), [1.0] * n, [.9] * n, [S.random_at(1, i) for i in range(n)]), minlength=4) / n; w = np.array([.5, .3, .15, 0]) / .95; f = np.bincount(S.draw(x.expand(n, 4), [2.0] * n, [1.0] * n, [S.random_at(2, i) for i in range(n)]), minlength=4) / n; q = np.array([.5, .3, .15, .05]) ** .5; q /= q.sum()
    check("drawing: 20,000 draws match softmax with top_p and with temperature", abs(k - w).max() < .012 and k[3] == 0 and abs(f - q).max() < .012, f"{k.round(3)} {f.round(3)}")
    sp = G.tool_specs([TOOL]); mk = lambda: S.Chat(TOK.render([user("w")], [TOOL], "none"), 300, temperature=1.0, seed=3, guide=GR.compile(G.build(sp, "required", think=False, start="opened"))); a = mk(); run(fake.FakeEngine(), [a]); b = mk(); _, s = run(fake.FakeEngine(), [b], speculator=Guesser([a.known])); check("the same with a grammar and guesses", a.known == b.known and s.totals["right"] > 0, f"{s.totals['steps']} steps for {s.totals['new_tokens']} tokens")
    f = GR.compile(G.build(answer=("json", SCHEMAS[2], False), think=False, start="text")); mk = lambda: [S.Chat(TOK.render([user(f"n{i}")], effort="none"), 70, temperature=1.0, seed=i, guide=f, closes=True) for i in range(6)]; a = mk(); run(fake.FakeEngine(), a); b = mk(); ra, s = run(fake.FakeEngine(), b, speculator=Guesser([c.known for c in a], .8))
    check("the same for JSON finished at the length limit, with guesses", [c.known for c in a] == [c.known for c in b] and any(x[-1][1]["reason"] == "length" for x in ra) and s.totals["right"] > 0)


class Spoiler(Guesser):
    """as Guesser, for a small vocabulary: wrong guesses are words that the model could write too"""
    def propose(self, key, k, guide=None):
        t = next((t for t in self.truth if t[:len(self.at[key])] == self.at[key]), None); n = len(self.at[key]); return [x if self.r.random() < self.good else self.r.randrange(60) for x in t[n:n + k]] if t else []
def braked(prompt, n, temp, top, seed, pen, scope, window=0, vocab=60):
    """the repetition brake by its definition, slowly: one token at a time, no scheduler; for every different word among the last `window` tokens one division or multiplication -> prompt + n tokens"""
    e = fake.FakeEngine(vocab=vocab); s = e.new(); x = e.prefill(s, prompt); new = []; f = np.float32
    for i in range(n):
        y = x.numpy().copy()
        for w in set((prompt + new if scope == "all" else new)[-window:]): y[w] = y[w] / f(pen) if y[w] > 0 else y[w] * f(pen)
        new.append(S.draw(torch.from_numpy(y)[None], [temp], [top], [S.random_at(seed, i)], {0: S.key_at(seed, i)} if CARD and pen == 1 and top == 1 and temp > 0 else None)[0]); x = e.step([(s, [new[-1]])])[0]
    return prompt + new
class Asked(fake.FakeEngine):
    """writes down what the scheduler wants to be drawn"""
    def __init__(self, *a, **k): super().__init__(*a, **k); self.asked = []
    def step(self, items, *a, draw=None, logits=True, **k): self.asked.append((draw, logits)); return super().step(items, *a, draw=draw, logits=logits, **k)
class Best(Guesser):
    """wants the best token of every row, as the recycling guesser does -> best {(chat, place): token}, for the places that became text"""
    needs_top = 1
    def __init__(self, *a, **k): super().__init__(*a, **k); self.best = {}
    def accept(self, key, tokens, guessed, right, hidden=None, top=None, all_fed=None):
        n = len(self.at[key]); super().accept(key, tokens, guessed, right, hidden, top, all_fed)
        if all_fed: assert len(top) == len(all_fed); self.best |= {(key, n + i): int(top[i][0]) for i in range(1 + right)}
def slow_noise(k, n):
    """scheduler.noise by its definition: numpy's 32-bit whole numbers, x = (a + 1/2) / 2^32 rounded to fp32 (that rounding is part of it: near 1 it moves the noise by up to .002, at values below -2 that hardly ever win), logarithms in 64 bits"""
    a = np.arange(n, dtype=np.uint32) * np.uint32(0x9E3779B1) ^ np.uint32(k & 0xFFFFFFFF); b = (k >> 32) + 0x7F4A7C15 & 0xFFFFFFFF
    for _ in range(4): a = a + np.uint32(b); a ^= a >> np.uint32(16); a *= np.uint32(0x85EBCA6B); a ^= a >> np.uint32(13); a *= np.uint32(0xC2B2AE35); a ^= a >> np.uint32(16); b = b * 0x9E3779B1 + 0x1B873593 & 0xFFFFFFFF
    x = (a.astype(np.float32) + np.float32(.5)) * np.float32(2.**-32); return -np.log(-np.log1p(-np.minimum(x.astype(np.float64), 1 - 2.**-24)))
def t_card_draw():
    """the engine chooses the tokens: Scheduler(card_draw=True)"""
    a = torch.tensor([0, 2**32 - 129, 2**32 - 128, 2**32 - 1]); y = S.gumbel(a).tolist(); old = -torch.log(-torch.log1p(-(a.float() + .5) * 2.**-32))
    check("noise: finite at both ends and in order; without the limit it would not be", all(np.isfinite(y)) and 22.7 < y[0] < 23 and -3.2 < y[3] <= y[2] <= y[1] < -2.7 and not bool(torch.isfinite(old).all()), [round(v, 3) for v in y])
    g = torch.Generator().manual_seed(0); x = torch.randn(4, 200058, generator=g) * 2; best = x.argmax(-1).tolist(); K = [S.key_at(7, i) for i in range(16)]; far = max(float(np.abs(S.noise([k], 200058, "cpu")[0].numpy() - slow_noise(k, 200058)).max()) for k in K); check("noise: as by the definition", far < 1e-4, f"largest difference {far:.1e}")
    J = [(t, k) for t in (1e-4, .2, .6, 1., 1.7) for k in K]; check("draw by noise: 80 settings as by the definition", [S.draw(x[:1], [t], [1.], [0], {0: k})[0] for t, k in J] == [int((x[0].numpy().astype(np.float64) / t + slow_noise(k, 200058)).argmax()) for t, k in J])
    check("draw: rows of both ways in one call, each as alone", S.draw(x, [.8, .8, 0., .8], [1., .9, 1., 1.], [0, .3, 0, 0], {0: K[0], 3: K[1]}) == [S.draw(x[:1], [.8], [1.], [0], {0: K[0]})[0], S.draw(x[1:2], [.8], [.9], [.3])[0], best[2], S.draw(x[3:], [.8], [1.], [0], {0: K[1]})[0]])
    z = torch.log(torch.tensor([[.5, .3, .15, .05]])); n = 20000; q = np.array([.5, .3, .15, .05]) ** .5; q /= q.sum(); f = np.bincount(S.draw(z.expand(n, 4), [2.] * n, [1.] * n, [0] * n, {i: S.key_at(2, i) for i in range(n)}), minlength=4) / n; check("draw by noise: 20,000 draws match softmax", abs(f - q).max() < .012, str(f.round(3)))
    W = [dict(temperature=0.), dict(temperature=.6), dict(temperature=.8, top_p=.9), dict(temperature=.8, penalty=1.05), dict(temperature=0., penalty=1.3), dict(temperature=1., guide=1), dict(temperature=1.2), dict(temperature=.8, top_p=0.), dict(temperature=1e-9), dict(temperature=1., top_p=.95, penalty=1.1), dict(temperature=.8), dict(temperature=1.)]; FREE = [1, 6, 10, 11]; N = len(W)
    F = GR.compile(G.build(answer=("json", SCHEMAS[2], False), think=False, start="text")); mk = lambda: [S.Chat(TOK.render([user(f"n{i}")], effort="none") if "guide" in w else words(50 + 10 * i, i), 60, seed=i, bare="guide" not in w, **{**w, **({"guide": F} if "guide" in w else {})}) for i, w in enumerate(W)]
    def go(l, e=None, **k): _, s = run(e or Asked(), l, **{"parallel": N, "card_draw": True, **k}); return [c.known for c in l], s
    off, _ = go(mk(), card_draw=False); on, _ = go(mk()); same = [i for i in range(N) if on[i] == off[i]]; check("card_draw: chats at temperature 0, with top_p, brake or grammar write what they write without it; free ones above 0 write something else", same == [i for i in range(N) if i not in FREE], same)
    alone = [go([c])[0][0] for c in mk()]; g = Best(on, .8); l = mk(); b, s = go(l, parallel=4, speculator=g); check("card_draw: the same text alone, with 11 others, with 4, and with 3 and right and wrong guesses", on == alone == b == go(mk(), parallel=5)[0] and 0 < s.totals["right"] < s.totals["guessed"], f"{s.totals['right']} of {s.totals['guessed']} right")
    e = fake.FakeEngine(); want = {}
    for c in l:
        q = e.new(); e.prefill(q, c.prompt)
        for i in range(len(c.prompt), len(c.known) - 1): want[c.id, i + 1] = int(e.step([(q, [c.known[i]])])[0].argmax())
    check("card_draw: the guesser gets the best token of every row, not the drawn one", len(g.best) > 300 and all(want[k] == v for k, v in g.best.items()), f"{len(g.best)} rows"); g = Best([], 0); c = S.Chat(words(40), 30, bare=True); e = Asked(); go([c], e, speculator=g); check("card_draw: at temperature 0 the engine's token is that best token, without logits", not any(l for _, l in e.asked) and [g.best[c.id, i] for i in range(41, 69)] == c.known[41:69])
    mk1 = lambda **k: S.Chat(words(40), 30, temperature=.8, seed=3, bare=True, **k); e = Asked(); go([mk1()], e); check("card_draw: a free chat needs no logits, and token number p gets the key of (seed, p)", not any(l for _, l in e.asked) and [d for d, _ in e.asked] == [[(.8, S.key_at(3, p))] for p in range(1, 30)])
    e = Asked(); go([mk1(top_p=.9)], e); check("card_draw: with top_p the logits are asked for and the engine draws nothing", all(l and d == [(0., 0)] for d, l in e.asked)); e = Asked(); go([mk1()], e, card_draw=False); check("without the option the engine is asked for logits only", all(d is None and l for d, l in e.asked))
    def tight(cls=S.Scheduler):
        l = [S.Chat(words(100, i), 200, temperature=1.0, seed=i, bare=True) for i in range(4)]; s = cls(fake.FakeEngine(ring_bytes=100, token_bytes=1, kv_limit=1000), TOK, card_draw=True); s._expected = lambda c: 200; s.start(); [s.submit(c) for c in l]; [result(c) for c in l]; s.close(); return [c.known for c in l], s.totals["set_aside"]
    class Turns(S.Scheduler):
        def _noisy(self, c): return super()._noisy(c) and not c.n["set_aside"]                 # fault put in on purpose: another way of drawing after a break
    free = [S.Chat(words(100, i), 200, temperature=1.0, seed=i, bare=True) for i in range(4)]; free, _ = go(free); (t, n), (u, m) = tight(), tight(Turns); check("card_draw: chats that are set aside keep their text; a way of drawing that changes there is noticed", t == free and n > 0 and m > 0 and u != free, f"{n} times")


def t_brake():
    J = [(p, sc, t, tp, w) for w, (p, sc, t, tp) in zip([0, 1, 2, 3, 5, 9, 17, 30, 50, 0, 1, 4, 7, 12, 20, 40, 0, 256], [(p, sc, t, tp) for p in (1.05, 1.3, 2.) for sc in ("all", "answer") for t, tp in ((0, 1.), (.6, 1.), (.6, .9))])] + [(1., "all", 0, 1., 0), (1., "answer", .6, .9, 9)]; P = [[w % 60 for w in words(5 + 2 * i, i)] for i in range(len(J))]; mk = lambda: [S.Chat(q, 80, temperature=t, top_p=tp, seed=i, bare=True, penalty=p, scope=sc, window=w) for i, (q, (p, sc, t, tp, w)) in enumerate(zip(P, J))]
    new = lambda **k: fake.FakeEngine(vocab=60, **k); known = lambda l: [c.known for c in l]; slow = [braked(q, 80, t, tp, i, p, sc, w) for i, (q, (p, sc, t, tp, w)) in enumerate(zip(P, J))]; off = mk(); [setattr(c, "penalty", 1.) for c in off]; run(new(), off); n = sum(a != b for a, b in zip(known(off), slow)); check("brake: it changes the text of 18 chats, and not that of the 2 without it", n >= 12 and known(off)[-2:] == slow[-2:], f"{n} changed")
    a = mk(); run(new(), a); check("brake: 20 chats (1.05, 1.3, 2, off; all, answer; windows of 1 to 256 tokens and the whole text; temperature 0, 0.6, top_p) as by the slow definition", known(a) == slow)
    b = mk(); _, s = run(new(), b, speculator=Spoiler(slow, .8), parallel=3); check("brake: the same with guesses, right and wrong ones", known(b) == slow and 0 < s.totals["right"] < s.totals["guessed"], f"{s.totals['right']} of {s.totals['guessed']} right")
    class Twice(BR.Brake):
        def __call__(self, x, chats, active): return super().__call__(super().__call__(x, chats, active), chats, active)
    class Occurs(BR.Brake):
        def __call__(self, x, chats, active):
            x = super().__call__(x, chats, active).clone(); at = 0
            for c, g in chats:
                for k in range(1 + len(g)):
                    l = (c.known + list(g[:k]))[BR.first(c, len(c.known) + k):]
                    for w in {w for w in l if l.count(w) > 1}: x[at, w] = x[at, w] / c.penalty if x[at, w] > 0 else x[at, w] * c.penalty
                    at += 1
            return x
    class Forgets(BR.Brake):
        def __call__(self, x, chats, active): return super().__call__(x, [(c, c.known[-1:] * len(g)) for c, g in chats], active)
    class Keeps(BR.Brake):
        def __call__(self, x, chats, active):
            y = super().__call__(x, chats, active)
            for c, g in chats:
                for i, h in enumerate(self.who):
                    if g and h and h.c is c: self.flags[i, list(g)] = True
            return y
    class Late(BR.Brake):
        def __call__(self, x, chats, active): return super().__call__(x, [(c, [*g[1:], *g[:1]]) for c, g in chats], active)
    class Marks(BR.Place):
        """marks instead of numbers: a word is gone as soon as one copy of it leaves the window"""
        def follow(self): lo = self.lo; q = super().follow(); return q | {t: False for t in self.c.known[lo:self.lo]}
    class Stays(BR.Place):
        """the window does not move with the guesses of a step"""
        def ahead(self, g):
            for k in range(1, len(g) + 1): yield {t: True for t in g[:k]}
    class Never(BR.Place):
        """no window"""
        def __init__(self, c): super().__init__(c); self.lo = self.hi = len(c.prompt) if c.scope == "answer" else 0
        def follow(self): q = {t: True for t in self.c.known[self.hi:]}; self.hi = len(self.c.known); return q
        def ahead(self, g):
            for k in range(1, len(g) + 1): yield {t: True for t in g[:k]}
    real_ = S.Brake
    for name, wrong in (("counted twice", Twice), ("counted for every time a word occurs", Occurs), ("the guesses in front of a row forgotten", Forgets), ("refused guesses left in", Keeps), ("the guesses of a step in the wrong order", Late), ("a word is gone with its first copy", Marks), ("the window stands still over the guesses", Stays), ("no window", Never), ("the window one token too long", None)):
        b = mk(); place, long = BR.Place, BR.first
        if wrong is None: BR.first = lambda c, n: max(len(c.prompt) if c.scope == "answer" else 0, n - c.window - 1 if c.window else 0)
        elif issubclass(wrong, BR.Place): BR.Place = wrong
        else: S.Brake = wrong
        try: _, s = run(new(), b, speculator=Spoiler(slow, .8), parallel=3)
        finally: S.Brake = real_; BR.Place, BR.first = place, long
        n = sum(x != y for x, y in zip(known(b), slow)); check(f"brake: these checks notice a wrong version: {name}", n > 0 and s.totals["failed"] == 0, f"{n} of 20 texts differ")
    e = new(ring_bytes=100, token_bytes=1, kv_limit=700); s = S.Scheduler(e, TOK, speculator=Spoiler(slow, .8)); s._expected = lambda c: 110; s.start(); b = mk(); [s.submit(c) for c in b]; [result(c) for c in b]; s.close(); check("brake: chats that are set aside and read again write the same", known(b) == slow and s.totals["set_aside"] > 0, f"{s.totals['set_aside']} times")
    q = [w % 60 for w in words(400, 7)]; k = dict(seed=3, temperature=.6, bare=True, penalty=1.3, window=30); s = S.Scheduler(new(), TOK).start(); L = []
    for _ in range(2): c = S.Chat(q, 150, **k); s.submit(c); L.append((result(c)[-1][1]["cached_tokens"], c.known))
    c = S.Chat(L[0][1], 30, **k); s.submit(c); z = result(c)[-1][1]["cached_tokens"]; s.close(); t = braked(q, 150, .6, 1., 3, 1.3, "all", 30); check("brake: a prompt from a snapshot, and a chat continued from one", L[0][1] == L[1][1] == t and L[1][0] > 300 and z > 500 and c.known == braked(t, 30, .6, 1., 3, 1.3, "all", 30), f"{L[1][0]} and {z} tokens remembered")
    f = GR.compile(G.build(answer=("json", SCHEMAS[2], False), think=False, start="text")); mk = lambda p: [S.Chat(TOK.render([user(f"n{i}")], effort="none"), 70, temperature=1.0, seed=i, guide=f, closes=True, penalty=p) for i in range(6)]; a = mk(2.); r, _ = run(fake.FakeEngine(), a); b = mk(2.); _, s = run(fake.FakeEngine(), b, speculator=Guesser(known(a), .8)); o = mk(1.); run(fake.FakeEngine(), o)
    good = 0
    for x in r:
        try: jsonschema.validate(json.loads(say(x, "text")), SCHEMAS[2]); good += 1
        except Exception: pass
    check("brake: with a grammar the answers stay valid JSON, the same with guesses", good == 6 and known(a) == known(b) and s.totals["right"] > 0 and known(a) != known(o), f"{good} of 6 valid")
    old = BR.rule; BR.rule = None; b = [S.Chat(q, 40, temperature=.6, seed=1, bare=True)]
    try: _, s = run(new(), b)
    finally: BR.rule = old
    check("brake: off, nothing is computed and nothing stored", b[0].known == braked(q, 40, .6, 1., 1, 1., "all") and s.brake.flags is None and s.totals["failed"] == 0)
    s = S.Scheduler(fake.FakeEngine(), TOK, grammars=GR); w = W.Api(s, TOK, GR, penalty=1.05, window=77); m = dict(messages=[user("hi")]); c = [w.chat(dict(m, **k)) for k in ({}, dict(repetition_penalty=1, frequency_penalty=0, presence_penalty=0.0, repeat_penalty=None), dict(repetition_penalty=2.0, repetition_scope="answer", repetition_window=0, tools=[TOOL], tool_choice="required"))]
    check("brake: server defaults and request fields reach the chat, with tools too", [(x.penalty, x.scope, x.window) for x in c] == [(1.05, "all", 77), (1.0, "all", 77), (2.0, "answer", 0)] and W.Api(s, TOK, GR).chat(m).window == 256 and serve.options(["--fake", "--rep-window", "0"]).rep_window == 0 and serve.options(["--fake"]).rep_window == 256 and W.Api(s, TOK, GR).chat(m).penalty == 1 and serve.options(["--fake", "--rep-penalty", "1.05"]).rep_penalty == 1.05 and serve.options(["--fake"]).rep_penalty == 1)
    check("brake: other values, and other fields about repetition, are refused", all(fails(lambda: w.chat(dict(m, **k)), C.BadRequest) for k in [dict(repetition_penalty=v) for v in (.99, 0, -1, 2.01, "1.1", True, float("nan"), [1.1])] + [dict(repetition_scope=v) for v in ("prompt", 1, ["all"])] + [dict(repetition_window=v) for v in (-1, 1.5, "256", True, 2 ** 20 + 1)] + [{k: 1.1} for k in ("repeat_penalty", "rep_penalty", "repetition_penality", "repeat_last_n", "pen_window", "penalty_window", "no_repeat_ngram_size", "frequency_penalty", "presence_penalty", "dry_multiplier", "repetition_windows")])); err = sys.stderr; sys.stderr = open(os.devnull, "w"); bad = all(fails(lambda: serve.options(["--fake", "--rep-penalty", v]), SystemExit) for v in (".9", "3", "nan", "x")) and all(fails(lambda: serve.options(["--fake", "--rep-window", v]), SystemExit) for v in ("-1", "2000000", "1.5")); sys.stderr = err; check("brake: --rep-penalty outside 1 to 2 and --rep-window outside 0 to 1,048,576 are refused", bad)
    def said(k):
        try: w.chat(dict(m, **{k: .5})); return ""
        except C.BadRequest as x: return str(x)
    check("brake: the refusal says what to do instead", all(k in said(k) and "leave it out" in said(k) and "repetition_penalty" in said(k) and "repetition_window" in said(k) and ("send 0" in said(k)) == z for k, z in (("frequency_penalty", True), ("presence_penalty", True), ("repeat_penalty", False))), said("frequency_penalty"))


def t_brake_random():
    """Brake alone, without a scheduler: random texts, windows and guesses, more chats than places, against the definition (sets of words, numpy)"""
    R = random.Random(11); f = np.float32; bad = n = gone = 0
    for turn in range(40):
        V = R.choice([13, 50, 200, 1001]); new = lambda: S.Chat([R.randrange(V) for _ in range(R.randrange(1, 90))], 9, penalty=R.choice([1., 1.05, 1.3, 2.]), scope=R.choice(["all", "answer"]), window=R.choice([0, 1, 2, 3, 8, 15, 16, 40, 256])); C = [new() for _ in range(7)]; b = BR.Brake(3)
        for step in range(25):
            now = R.sample(C, R.randint(1, 3)); G = [[R.randrange(V) if R.random() < .5 else R.choice(c.known) for _ in range(R.choice([0, 0, 1, 3, 15]))] for c in now]; x = np.random.default_rng(turn * 100 + step).normal(size=(sum(1 + len(g) for g in G), V)).astype(f); x[:, step % V] = -np.inf; y = x.copy(); at = 0
            for c, g in zip(now, G):
                for k in range(1 + len(g)):
                    l = (c.known + g[:k]) if c.scope == "all" else (c.known + g[:k])[len(c.prompt):]
                    for w in set(l[-c.window:] if c.window else l): y[at, w] = y[at, w] / f(c.penalty) if y[at, w] > 0 else y[at, w] * f(c.penalty)
                    at += 1
            z = b(torch.from_numpy(x), list(zip(now, G)), now + R.sample([c for c in C if c not in now], 3 - len(now))).numpy(); n += 1; bad += not np.array_equal(z, y)
            for c, g in zip(now, G): c.known += g[:R.randint(0, len(g))] + [R.randrange(V)]          # some guesses were right; the rest must leave no trace
    check("brake alone: 1,000 steps of random texts, windows (1 to 256, whole text), guesses and changing places, every number as by the definition", bad == 0, f"{n - bad} of {n}")


def t_long_same():
    """guessing changes nothing in long answers (past the 1,040 newest tokens, so that older history is sealed): top_p, tools, JSON with top_p; fresh and resumed from the prefix cache; beside a chat that is cancelled"""
    many = dict(type="object", properties=dict(a=dict(type="array", items=dict(type="integer"), minItems=700)), required=["a"], additionalProperties=False); sp = G.tool_specs([FULL]); N = 1200
    ask = lambda i, tools=(): TOK.render([user(f"Number {i}. " + "Weather and wind. " * 60)], tools or None, "none"); p = [ask(1), ask(2, [FULL]), ask(4)]; k = lambda q: C.start_kind(q)
    guide = [None, GR.compile(G.build(sp, "required", think=False, start=k(p[1]))), GR.compile(G.build(answer=("json", many, False), think=False, start=k(p[2])))]; make = lambda t: [S.Chat(q, N, temperature=t, top_p=top, seed=i, guide=g, bare=g is None) for i, q, top, g in zip((1, 2, 4), p, (.7, 1., .95), guide)]      # with these seeds every answer is long
    for t in (.9,):                                                                  # 0, and five chats, passed as well on 26 Dec; left out for the time they take
        a = make(t); plain = [run(fake.FakeEngine(max_ctx=4000), [c])[0][0] for c in a]; truth = [c.known for c in a]; n = [c.made for c in a]
        s = S.Scheduler(fake.FakeEngine(max_ctx=4000), TOK, grammars=GR, speculator=Guesser(truth, good=.8), guess_chats=16).start(); ok = []
        for turn in range(2):
            x = S.Chat(words(200, 99 + turn), 3000, temperature=1., seed=5, bare=True); c = make(t); s.submit(x); [s.submit(y) for y in c]; [x.events.get(timeout=60) for _ in range(200)]; s.cancel(x); r = [result(y) for y in c]; ok += [y.known == q and v[-1][0] == w[-1][0] == "done" and v[-1][1]["reason"] == w[-1][1]["reason"] for y, q, v, w in zip(c, truth, r, plain)]
        s.close(); check(f"long answers, temperature {t}: with guesses = without, for top_p, tools and JSON, fresh and resumed", all(ok) and len(ok) == 6 and min(n) > 1100 and all(y.n["cached"] > 100 for y in c) and s.totals["right"] > 1000 and s.totals["guessed"] > s.totals["right"] and s.totals["cancelled"] == 2, dict(tokens=n, same=sum(ok), resumed=[y.n["cached"] for y in c], **{z: s.totals[z] for z in ("guessed", "right", "cancelled")}))


class NeedsStates(Guesser):
    """like the neural helper: refuses to work without the states of the prompt's last tokens, and checks that every row belongs to the token it should (a FakeEngine state is a number made from all tokens up to there)"""
    needs_hidden = True; window = 300
    def __init__(self, *a, **k): super().__init__(*a, **k); self.opened = []; self.born = {}; self.rows = 0
    def _same(self, tokens, end, hidden):
        h = [0]
        for t in tokens[:end]: h.append(fake.mix(h[-1] ^ fake.mix(t + 1)))
        want = torch.stack([fake.state(x, hidden.shape[1:]) for x in h[end + 1 - len(hidden):end + 1]]); assert torch.equal(hidden.half().cpu(), want.half()), "states of other tokens"; self.rows += len(hidden)
    def open(self, key, tokens, hidden=None):
        assert hidden is not None and len(hidden) == min(self.window, len(tokens)), f"{None if hidden is None else len(hidden)} states for a prompt of {len(tokens)} tokens"; super().open(key, tokens); self._same(tokens, len(tokens), hidden); self.opened.append(len(tokens)); self.born[key] = len(tokens)
    def accept(self, key, tokens, guessed, right, hidden=None, top=None, all_fed=None):
        n = len(self.at[key])                                                                 # the last of these n tokens had not been fed yet
        if hidden is None: assert n == self.born.pop(key, None) and len(tokens) == 1 and not guessed, "no states"                       # only the first drawn token comes without
        else: assert hidden is not None and len(hidden) == len(tokens) and key not in self.born, "states and new tokens do not match"; self._same(self.at[key] + list(tokens), n - 1 + len(hidden), hidden)
        self.at[key] += tokens; assert tokens and right <= guessed


def t_states():
    p = [words(50, 1), words(700, 2), words(2500, 3)]; mk = lambda **k: [S.Chat(q, 40, temperature=.8, seed=i, bare=True, **k) for i, q in enumerate(p)]; a = mk(); run(fake.FakeEngine(), a); truth = [c.known for c in a]
    g = NeedsStates(truth); b = mk(); r, s = run(fake.FakeEngine(), b, speculator=g); check("states: every chat's guesser gets those of the prompt's last tokens, and then of every token kept", [x[-1][0] for x in r] == ["done"] * 3 and sorted(g.opened) == [50, 700, 2500] and [c.known for c in b] == truth and s.totals["right"] > 0, [x[-1] for x in r if x[-1][0] == "error"] or f"{g.rows} rows compared")
    e = fake.FakeEngine(); g = NeedsStates([]); s = S.Scheduler(e, TOK, g).start(); hits = []; q = words(2500, 5); ok = True
    for i, t in enumerate((q, q + words(80, 6), q[:2100] + words(100, 7), q + words(80, 6) + words(9, 8))):
        c = S.Chat(t, 90, seed=i, temperature=1.0, bare=True); s.submit(c); x = result(c); ok &= x[-1][0] == "done"; hits.append(x[-1][1]["cached_tokens"] if x[-1][0] == "done" else repr(x[-1][1]))
        if x[-1][0] == "done": d = S.Chat(c.known[:-1] + words(70, 20 + i), 6, seed=9, temperature=1.0, bare=True); s.submit(d); y = result(d); ok &= y[-1][0] == "done"; hits.append(y[-1][1]["cached_tokens"] if y[-1][0] == "done" else repr(y[-1][1]))
    s.close(); check("states: also after resuming from the prefix cache, at the end of a prompt, of a piece and of an answer", ok and len(hits) == 8 and sum(h > 0 for h in hits if isinstance(h, int)) == 7 and hits[1] >= 2585 and 2048 in hits, hits)
    long = [t for i in range(300) for t in TOK.encode(f"Case {i} gives {i * 37 % 101}. ")]; p = TOK.render([user("think " * 60)]); pick = lambda seen: enc("<|message_model|><|content_text|>42.<|end_message|>") if END in seen[len(p):] else enc("<|message_model|><|content_thinking|>") + long + [END]
    out = []
    for g in (None, NeedsStates([])):
        c = S.Chat(p, 600, budget=100); r, s = run(fake.FakeEngine(reply=fake.Script(pick=pick), boost=60), [c], speculator=g); out.append(c.known)
        if g: g.truth = [out[0]]; c = S.Chat(p, 600, budget=100); r, s = run(fake.FakeEngine(reply=fake.Script(pick=pick), boost=60), [c], speculator=g); out.append(c.known)
    check("states: also across the tokens that close the thinking, with and without guesses", r[0][-1][0] == "done" and out[0] == out[1] == out[2] and s.totals["right"] > 0, r[0][-1] if r[0][-1][0] == "error" else "")


class Breaks(NeedsStates):
    """a guesser that must be left alone while more than `limit` chats write. After a long break the oldest tokens may come without states, but only if they are older than the window"""
    window = 100
    def __init__(self, truth, limit): super().__init__(truth, good=.8); self.limit, self.s, self.calls, self.late = limit, None, 0, []
    def _alone(self): n = sum(c.state == "writing" for c in self.s.active); assert n <= self.limit, f"called while {n} chats write"; self.calls += 1
    def width(self, chats): assert chats <= self.limit; return super().width(chats)
    def open(self, key, tokens, hidden=None): self._alone(); super().open(key, tokens, hidden)
    def propose(self, key, k, guide=None): self._alone(); assert key in self.at and key not in self.born and not self.debt(key), "asked before it was told everything"; return super().propose(key, k, guide)
    def debt(self, key): return next(c for c in self.s.active if c.id == key).known[len(self.at[key]):]
    def accept(self, key, tokens, guessed, right, hidden=None, top=None, all_fed=None):
        if hidden is None and key not in self.born:                                          # the old part of a long break: at least a window of newer tokens must follow
            assert not guessed and len(self.debt(key)) == len(tokens) + self.window, "tokens without states"; self.at[key] += tokens; self.late.append(len(tokens)); return
        if len(tokens) > 1 and all_fed is None: self.late.append(len(tokens))
        super().accept(key, tokens, guessed, right, hidden, top, all_fed); assert not self.debt(key)


def drive(s, plan):
    """runs a scheduler without its thread, so that every run is the same. plan: [(condition, action)], each done once, in this order"""
    plan = list(plan)
    while plan or s.active or s.waiting:
        if plan and plan[0][0](): plan.pop(0)[1]()
        if not (s.active or s.waiting): assert not plan or plan[0][0](), "nothing left that could make the next condition true"; continue
        s.tick()
    s.pool.shutdown()


class Offers(Guesser):
    """the calls of Spec for one plan: start / line / more / take. Guesses for text i are right with chance good(i), and line() says so"""
    needs_hidden = False; needs_top = 0; budget = 0; window = 64
    def __init__(self, truth, good=None): super().__init__(truth); from cuda_engine.engine.speculator import StepCost; self.p = good; self.cost = StepCost({1: 7.2, 2: 8.9, 4: 11.6, 8: 16.7, 16: 28.}, draft=(.19, .483)); self.o = {}; self.taken = []; self.broken = None
    def width(self, chats): return max(0, 16 // chats - 1)
    def start(self, key, k, guide=None):
        n = len(self.at[key]); i = next(i for i, t in enumerate(self.truth) if t[:n] == self.at[key]); assert key not in self.o and 1 <= k <= 7
        if i == self.broken: raise RuntimeError("broken on purpose")
        self.good = self.p(i); self.o[key] = [self.propose(key, k), 0, self.good]
    def line(self, key): g, n, p = self.o[key]; return [p] * len(g), n, (.673, .483)
    def more(self, key): o = self.o[key]; ok = o[1] < len(o[0]); o[1] += ok; return ok
    def take(self, key, n): g, m, _ = self.o.pop(key); assert 0 <= n <= m; self.taken.append((n, m)); return g[:n]
    def accept(self, key, *a, **k): assert key not in self.o; super().accept(key, *a, **k)


def t_together():
    """one plan of guesses for all chats: the text is the same with the switch on and off, the rows are those that the engine is good at, and nobody pays for the others. Launches are packed as in the real engine; its times are made up (StepCost of Offers)"""
    Model = real()[0].Model
    P = [[t % 1900 + 3 for t in words(n, n)] for n in (130, 40, 300, 45, 90, 77, 31, 64)]; N = 160
    keep = S.GAIN; S.GAIN = {**keep, 5: .05, 6: .05, 7: .05, 8: .05}                          # so that 5 to 8 chats are caught up with here: the plan itself has to be right for them too
    try: _together(Model, P, N)
    finally: S.GAIN = keep


def _together(Model, P, N):
    def go(n, temp, sp=None, **k):
        """-> chats, scheduler, rows of every step, ms that every chat waited while all were writing, and its tokens in that time"""
        e = fake.FakeEngine(vocab=2000, hidden_size=8); e._groups = lambda items: Model._groups(e, items); rows = []; wait = [[0., 0] for _ in range(n)]; step = e.step; V = Offers([]).cost.table(0)
        def spy(items, *a, **k): rows.append([len(t) for _, t in items]); return step(items, *a, **k)
        e.step = spy; c = [S.Chat(p, N, temperature=temp, seed=i, bare=True) for i, p in enumerate(P[:n])]; s = S.Scheduler(e, TOK, sp, GR, guess_chats=1, **k); real = s._step
        def timed(chats):
            made = [x.made for x in c]; m = len(sp.taken) if sp else 0; real(chats); ms = sum(V[w] for *_, w in e._groups([(0, range(r)) for r in rows[-1]])) + S.EXTRA * (len(chats) - 1) + sum(.19 + .483 * y for _, y in (sp.taken[m:] if sp else ()) if y)
            if len(chats) == n: [(w.__setitem__(0, w[0] + ms), w.__setitem__(1, w[1] + x.made - o)) for w, x, o in zip(wait, c, made)]
        s._step = timed; s.start(); [s.submit(x) for x in c]; [result(x) for x in c]; s.close(); return c, s, rows, [a / b for a, b in wait]
    for n in (2, 3, 4, 8):
        e = fake.FakeEngine(vocab=2000, hidden_size=8); e._groups = lambda items: Model._groups(e, items); W, ms = S.Scheduler(e, TOK, Offers([]), guess_together=8)._splits(n)
        check(f"together: {n} chats: every split has at most 16 rows, the one without guesses comes first and is the cheapest", max(sum(S.ROWS[i] for i in w) for w in W) <= 16 and not W[0].any() and ms[0] == ms.min(), f"{len(W)} splits")
        for temp in (0., .8):
            c, _, _, off = go(n, temp); truth = [x.known for x in c]
            for name, good in (("good", lambda i: .85), ("bad", lambda i: .3), ("one bad", lambda i: .2 if i == 0 else .9)):
                g = Offers(truth, good); c, s, rows, on = go(n, temp, g, guess_together=8); full = [r for r in rows if len(r) == n]; wide = sum(max(r) > 1 for r in full) / len(full); worst = max(a / b for a, b in zip(on, off)); T = s.totals; head = f"together: {n} chats, temperature {temp}, {name} guesses: "
                check(head + "the same text", [x.known for x in c] == truth and not any(x.mute for x in c) and T["failed"] == 0 and not g.o, f"{len(rows)} steps, guesses in {wide:.0%} of those with all chats, {T['right']} of {T['guessed']} right")
                check(head + "at most 16 rows; good ones are used, bad ones hardly ever", all(sum(r) <= 16 for r in rows) and (wide > .5 if name == "good" and n < 8 else wide < .1 if name == "bad" else True))
                check(head + "no chat waits more than 10 % longer for a token", worst <= 1.1, f"ms a token against no guesses, chat by chat: {[round(a / b, 2) for a, b in zip(on, off)]}")
    g = Offers(truth, lambda i: .85); g.broken = 1; c, s, *_ = go(3, .8, g, guess_together=8); check("together: a guesser that fails for one chat: this chat goes on without guesses, the text is right", [x.known for x in c] == truth[:3] and [x.mute for x in c] == [False, True, False] and s.totals["failed"] == 0)
    f = GR.compile(G.build(answer=("json", SCHEMAS[2], False), think=False, start="text")); mk = lambda: [S.Chat(TOK.render([user(f"n{i}")], effort="none"), 70, temperature=1.0, seed=i, guide=f if i % 2 else None, closes=bool(i % 2)) for i in range(4)]; a = mk(); run(fake.FakeEngine(), a); b = mk()
    g = Offers([x.known for x in a], lambda i: .85); _, s = run(fake.FakeEngine(), b, speculator=g, guess_chats=1, guess_together=8); check("together: two chats with a grammar beside two without: the same text, guesses are used", [x.known for x in a] == [x.known for x in b] and s.totals["right"] > 20 and not any(x.mute for x in b), f"{s.totals['right']} of {s.totals['guessed']} right")
    mk = lambda: [S.Chat(words(100, i), 200, temperature=1.0, seed=i, bare=True) for i in range(4)]; a = mk(); run(fake.FakeEngine(ring_bytes=100, token_bytes=1), a); b = mk(); g = Offers([x.known for x in a], lambda i: .85)
    _, s = run(fake.FakeEngine(ring_bytes=100, token_bytes=1, kv_limit=1000), b, speculator=g, guess_chats=1, guess_together=8); check("together: too little memory for four chats: they wait for each other, the same text", [x.known for x in a] == [x.known for x in b] and s.totals["failed"] == 0 and s.totals["right"] > 20, f"{s.totals['right']} right")
    b = mk(); g = Offers([x.known for x in a], lambda i: .85); s = S.Scheduler(fake.FakeEngine(ring_bytes=100, token_bytes=1), TOK, g, guess_chats=1, guess_together=8); g.s = s; plan = [(lambda: True, lambda: [s.submit(x) for x in b[:3]]), (lambda: b[0].made >= 40, lambda: s.cancel(b[1])), (lambda: b[0].made >= 60, lambda: s.submit(b[3]))]
    drive(s, plan); check("together: one chat is cancelled, another one comes later: the same text for the rest", all(b[i].known == a[i].known for i in (0, 2, 3)) and b[1].made < 200 and not g.o and s.totals["failed"] == 0)


class OnePass(Offers):
    """a guesser that also makes exactly one guess for each of several chats at once, as the helper's shared pass does"""
    one_pass = True
    def __init__(self, truth, good=None): super().__init__(truth, good); self.calls = []; self.fail = 0
    def once(self, keys):
        self.calls.append(tuple(keys)); assert 0 < len(keys) == len(set(keys)) <= 8
        if len(self.calls) == self.fail: raise RuntimeError("broken on purpose")
        out = []
        for k in keys: n = len(self.at[k]); self.good = self.p(next(i for i, t in enumerate(self.truth) if t[:n] == self.at[k])); out.append(self.propose(k, 1))
        return out


def t_shared():
    """--guess-shared: every chat gets exactly one guess from one pass; the text never changes"""
    P = [[t % 1900 + 3 for t in words(n, n)] for n in (130, 40, 300, 45, 90, 77, 31, 64)]
    def go(n, temp, sp=None, new=90, **k):
        e = fake.FakeEngine(vocab=2000, hidden_size=8); rows = []; step = e.step
        def spy(items, *a, **k): rows.append([len(t) for _, t in items]); return step(items, *a, **k)
        e.step = spy; c = [S.Chat(p, x, temperature=temp, seed=i, bare=True) for i, (p, x) in enumerate(zip(P[:n], new if isinstance(new, list) else [new] * n))]; s = S.Scheduler(e, TOK, sp, GR, guess_chats=1, **k)
        with s.cv: s.start(); [s.submit(x) for x in c]
        [result(x) for x in c]; s.close(); assert s.totals["failed"] == 0; return c, s, rows
    for n in (2, 3, 4, 8):
        for temp in (0., .8):
            new = [90] * 4 + [40] * 4 if n == 8 else 90; truth = [x.known for x in go(n, temp, new=new)[0]]
            for good in (.85, .2):
                g = OnePass(truth, lambda i: good); c, s, rows = go(n, temp, g, new=new, guess_shared=4); T = s.totals; full = [r for r in rows if len(r) == n]
                check(f"shared: {n} chats, temperature {temp}, guesses right to {good:.0%}: the same text", [x.known for x in c] == truth and not any(x.mute for x in c), f"{T['right']} of {T['guessed']} right")
                check(f"shared: {n} chats, temperature {temp}, guesses right to {good:.0%}: " + ("all of them write: nothing is guessed" if n == 8 else "every chat has exactly one guess in every step in which all write"), all(set(r) == {1} for r in full) if n == 8 else sum(set(r) == {2} for r in full) >= len(full) - n and len(full) > 30 and T["right"] > 0, f"{len(full)} steps")
                check(f"shared: {n} chats, temperature {temp}, guesses right to {good:.0%}: never more than 4 in a pass", g.calls and max(map(len, g.calls)) <= 4, len(g.calls))
    truth = [x.known for x in go(4, .8)[0]]; g = OnePass(truth, lambda i: .85); g.fail = 9; c, s, _ = go(4, .8, g, guess_shared=4); check("shared: a pass that fails: the chats go on without guesses, the text is right", [x.known for x in c] == truth and all(x.mute for x in c) and len(g.calls) == 9)
    new = [90, 90, 90, 3]; truth = [x.known for x in go(4, .8, new=new)[0]]; g = OnePass(truth, lambda i: .85); c, s, _ = go(4, .8, g, new=new, guess_shared=4); check("shared: a chat that is almost done is not caught up with", [x.known for x in c] == truth and not any(c[3].id in k for k in g.calls) and s.totals["right"] > 0)
    truth = [x.known for x in go(4, .8)[0]]; g = OnePass(truth, lambda i: .85); c, s, _ = go(4, .8, g); check("shared: off by default: no pass at all", not g.calls and [x.known for x in c] == truth); g = OnePass(truth, lambda i: .85); g.one_pass = False; c, s, _ = go(4, .8, g, guess_shared=4); check("shared: a guesser that cannot do it is not asked", not g.calls and [x.known for x in c] == truth)
    g = OnePass(truth, lambda i: .85); c, s, _ = go(4, .8, g, new=[90, 90, 60, 60], guess_shared=4, guess_together=2); check("shared: with --guess-together 2 beside it: 3 and 4 chats share a pass, 2 have the plan", [x.known[:len(p) + m] for x, p, m in zip(c, P, [90, 90, 60, 60])] == [t[:len(p) + m] for t, p, m in zip(truth, P, [90, 90, 60, 60])] and {len(k) for k in g.calls} <= {3, 4, 1} and len(g.calls) > 20 and len(g.taken) > 5, f"{len(g.calls)} passes, {len(g.taken)} plans")
    f = GR.compile(G.build(answer=("json", SCHEMAS[2], False), think=False, start="text")); mk = lambda: [S.Chat(TOK.render([user(f"n{i}")], effort="none"), 70, temperature=1.0, seed=i, guide=f if i % 2 else None, closes=bool(i % 2)) for i in range(4)]; a = mk(); run(fake.FakeEngine(), a); b = mk(); g = OnePass([x.known for x in a], lambda i: .85)
    _, s = run(fake.FakeEngine(), b, speculator=g, guess_chats=1, guess_shared=4); check("shared: two chats with a grammar beside two without: the same text, only the free ones are in a pass", [x.known for x in a] == [x.known for x in b] and g.calls and all(k in (b[0].id, b[2].id) for q in g.calls for k in q) and not any(x.mute for x in b), f"{s.totals['right']} of {s.totals['guessed']} right")
    from cuda_engine.engine import speculator as SP                                          # Spec.once: one guess a chat reaches the record, also where the helper has none
    class Net:
        mode = "ar"
        def guess_all(self, chats): return [(7, .5), None][:len(chats)] if chats[0].x else [None] * len(chats)
    net = Net()
    class Seat:
        h = net
        def __init__(self, x): self.x = x; self.fed = []
        def begin(self, *a): pass
        def feed(self, t, hidden, at): self.fed += t
    q = SP.Spec(lambda: SP.Both(SP.SuffixGuesser(2000), SP.DraftGuesser(Seat(1))), SP.StepCost({1: 7.2, 2: 8.9, 4: 11.6, 8: 16.7, 16: 28.}, draft=(.19, .483)), needs_hidden=True); [q.open(k, [1, 2, 3]) for k in "ab"]; saw = []; [setattr(q.w[k][0], "saw", lambda *a, k=k: saw.append((k, *a))) for k in "ab"]
    got = q.once(["a", "b"]); [q.accept(k, [7], len(x), len(x)) for k, x in zip("ab", got)]; check("shared: Spec.once gives one guess or none for every chat, and the text teaches its record", got == [[7], []] and saw == [("a", "helper", [.5], [True])], saw)


class Late(Offers, NeedsStates):
    """Offers that also checks the states it is given, and remembers who was opened and who was asked for guesses"""
    needs_hidden = True; window = 100
    def __init__(self, truth, good): super().__init__(truth, good); self.asked, self.late = set(), []
    def start(self, key, k, guide=None): assert key not in self.born; self.asked.add(key); return super().start(key, k, guide)
    def propose(self, key, k, guide=None): self.asked.add(key); return super().propose(key, k, guide)
    def accept(self, key, tokens, guessed, right, hidden=None, top=None, all_fed=None):
        if hidden is None and key not in self.born: assert not guessed; self.at[key] += tokens; self.late.append(len(tokens)); return      # older than the window
        if len(tokens) > 1 and all_fed is None: self.late.append(len(tokens))
        super().accept(key, tokens, guessed, right, hidden, top, all_fed)


def t_gather():
    """who is worth catching up with (Scheduler._gather): long chats are, chats that are almost done are not, and those lose neither text nor states. The numbers GAIN and CATCH are fixed here, so that a new measurement does not change what is tested"""
    keep = S.GAIN, S.CATCH; S.GAIN, S.CATCH = {1: .45, 2: .109, 3: .085, 4: .063}, (0., .35)
    try:
        def go(P, N, plan=None, temp=.8, guess=4, snaps=0):
            mk = lambda: [S.Chat([t % 1900 + 3 for t in words(p, p + i)], n, temperature=temp, seed=i, bare=True) for i, (p, n) in enumerate(zip(P, N))]; out = []; truth = mk(); run(fake.FakeEngine(vocab=2000, hidden_size=8), truth); truth = [x.known for x in truth]
            for on in (0, guess):
                c = mk(); g = Late(truth, lambda i: .85) if on else None; s = S.Scheduler(fake.FakeEngine(vocab=2000, hidden_size=8), TOK, g, snapshots=snaps, guess_chats=1, guess_together=on)
                drive(s, plan(s, c) if plan else [(lambda: True, lambda: [s.submit(x) for x in c])]); out.append((c, g, s))
            (b, g, s) = out[1]; same = all(x.known == t[:len(x.known)] and (x.cancelled or x.known == t) for c, *_ in out for x, t in zip(c, truth)); return same and s.totals["failed"] == 0 and not any(x.mute for x in b) and not g.o, b, g, s
        for snaps in (0, 64):
            ok, c, g, s = go([130, 90, 60, 77], [300, 5, 200, 4], snaps=snaps); check(f"gather: {snaps} snapshots: two long and two short chats: only the long ones are caught up, once each, the same text", ok and g.asked == {c[0].id, c[2].id} and sorted(g.opened) == [60, 130] and s.totals["right"] > 100, f"{s.totals['right']} of {s.totals['guessed']} right, opened {g.opened}")
            ok, c, g, s = go([130, 90, 60, 77], [4] * 4, snaps=snaps); check(f"gather: {snaps} snapshots: four chats of 4 tokens: nobody is caught up, the same text", ok and not g.opened and not g.asked)
            ok, c, g, s = go([130, 90, 60, 77, 45, 101, 88, 52], [70, 71, 72, 73, 74, 75, 76, 77], snaps=snaps); check(f"gather: {snaps} snapshots: eight chats that end together: nobody is caught up", ok and not g.opened)
            ok, c, g, s = go([130, 90, 60, 77, 45, 101], [40, 40, 300, 41, 260, 39], snaps=snaps); check(f"gather: {snaps} snapshots: six chats, two of them long: these two are caught up when the others are done", ok and len(g.opened) == 2 and g.asked == {c[2].id, c[4].id}, g.opened)
            def later(s, c): return [(lambda: True, lambda: s.submit(c[0])), (lambda: c[0].made >= 30, lambda: s.submit(c[1])), (lambda: c[1].made >= 5, lambda: s.cancel(c[0]))]
            S.CATCH = 30., 0.; ok, c, g, s = go([90, 1000], [300, 40], later, snaps=snaps); S.CATCH = 0., .35; check(f"gather: {snaps} snapshots: a chat that was left out beside one with guesses is caught up when it is alone, with the right states", ok and c[0].cancelled and g.opened[0] == 90 and len(g.opened) == 2 and g.opened[1] == 1004 and g.asked == {c[0].id, c[1].id}, g.opened)
            def pause(s, c): return [(lambda: True, lambda: s.submit(c[0])), (lambda: c[0].made >= 30, lambda: [s.submit(x) for x in c[1:]])]
            ok, c, g, s = go([90, 40, 50, 60, 70], [400, 150, 150, 150, 150], pause, snaps=snaps); check(f"gather: {snaps} snapshots: after a break longer than the window the first chat goes on with its record", ok and g.opened.count(90) == 1 and g.window in g.late, f"opened {g.opened}, later {g.late}")
    finally: S.GAIN, S.CATCH = keep


def t_soon():
    """chats that are read or wait count as writing (Scheduler._soon): the helper does not catch up with a chat for the few steps until the others write too"""
    P = [[t % 1900 + 3 for t in words(n, n)] for n in (130, 90, 60, 77, 45, 101, 88, 52)]; N = [120, 40, 200, 41, 180, 39, 38, 42]; mk = lambda: [S.Chat(p, n, temperature=.8, seed=i, bare=True) for i, (p, n) in enumerate(zip(P, N))]; truth = mk(); run(fake.FakeEngine(vocab=2000, hidden_size=8), truth); truth = [x.known for x in truth]
    class Alone(S.Scheduler):
        def _soon(self): return sum(c.state == "writing" for c in self.active)               # the rule before 27 Dec 2026
    def go(cls, l=8, **k):
        g = Late(truth, lambda i: .85); e = fake.FakeEngine(vocab=2000, hidden_size=8); e.mixed = (); s = cls(e, TOK, g, snapshots=0, guess_chats=1, guess_together=4, **k); c = mk()[:l]; early = []; real_ = s._catch
        def spy(x): sum(y.state == "writing" for y in s.active) > 1 and not any(y.state == "done" for y in c) and early.append(x.id); return real_(x)
        s._catch = spy; drive(s, [(lambda: True, lambda: [s.submit(x) for x in c])]); return [x.known for x in c] == truth[:l] and s.totals["failed"] == 0 and not any(x.mute for x in c), early, g, s
    ok, early, g, s = go(S.Scheduler); bad = go(Alone); check("soon: eight prompts that arrive together: the helper catches up with nobody while several write and the others are still to come; the old rule does", ok and not early and bad[0] and len(bad[1]) > 0, f"old rule: {len(bad[1])} too early")
    check("soon: the long chats are caught up with once the short ones are done", len(g.opened) >= 3 and s.totals["right"] > 50, f"opened {g.opened}, {s.totals['right']} right"); ok, early, g, s = go(S.Scheduler, 4); check("soon: four chats guess together from the start", ok and len(early) > 0, f"{len(early)} caught up at the start")
    ok, early, g, s = go(S.Scheduler, parallel=4); check("soon: with four places the chats that wait without a place do not count", ok and len(early) > 0, f"{len(early)}")


def t_break():
    """guessing stops while several chats write and goes on when one is left: the same text, and the guesser learns everything it missed"""
    P = [[t % 1900 + 3 for t in words(n, n)] for n in (130, 40, 300, 45)]; N = [560, 50, 70, 230]
    def go(guesser=None, temp=0., snaps=0, limit=1, cancel=False, **k):
        e = fake.FakeEngine(vocab=2000, hidden_size=8, **k); s = S.Scheduler(e, TOK, guesser, snapshots=snaps, guess_chats=limit); c = [S.Chat(p, n, temperature=temp, seed=i, bare=True) for i, (p, n) in enumerate(zip(P, N))]
        if guesser: guesser.s = s
        out = lambda x: x.state == "done"; plan = [(lambda: True, lambda: s.submit(c[0])), (lambda: c[0].made >= 60 or out(c[0]), lambda: (s.submit(c[1]), s.submit(c[2])))]
        if cancel: plan.append((lambda: c[2].made >= 20 or out(c[2]), lambda: s.cancel(c[2])))
        plan.append((lambda: out(c[1]) and out(c[2]) and (c[0].made >= 200 or out(c[0])), lambda: s.submit(c[3]))); drive(s, plan); return c, s, e
    seen = []
    for temp in (0., .8):
        truth = [c.known for c in go(temp=temp)[0]]; assert truth not in seen, "both temperatures write the same text"; seen.append(truth)
        for snaps in (0, 64):
            g = Breaks(truth, 1); c, s, e = go(g, temp, snaps); a = c[0]
            check(f"break: temperature {temp}, {snaps} snapshots: the same text, never called while others write", [x.known for x in c] == truth and a.n["right"] > 50 and not any(x.mute for x in c) and s.totals["failed"] == 0, f"{s.totals['right']} of {s.totals['guessed']} right, {g.calls} calls, missed tokens learned in portions of {g.late}")
            check("break: the first chat's guesser was opened once and lived through both breaks, the longer one than its window", g.opened.count(130) == 1 and len(g.late) >= 3 and g.window in g.late and a.n["guessed"] > 0, g.late)
        for limit in (2, 3): g = Breaks(truth, limit); c, s, _ = go(g, temp, 0, limit); check(f"break: limit {limit}: the same text", [x.known for x in c] == truth and s.totals["right"] > 50 and not any(x.mute for x in c), f"{s.totals['steps']} steps")
    truth = [c.known for c in go(temp=.8)[0]]; g = Breaks(truth, 1); c, s, e = go(g, .8, cancel=True); check("break: a chat is cancelled while guessing is off: the others write on, the same text, nothing left behind", [c[i].known for i in (0, 1, 3)] == [truth[i] for i in (0, 1, 3)] and c[2].known == truth[2][:len(c[2].known)] and s.totals["cancelled"] == 1 and e.stats()["sequences"] == 0 and not g.at and not any(x.mute for x in c))
    wrong = ended = aside = 0; L = go(temp=.8)[2].launches
    for n in range(1, L, max(1, L // 60)):
        g = Breaks(truth, 1); c, s, e = go(g, .8, full_at=[n]); aside += s.totals["set_aside"]
        for x, t in zip(c, truth): bad = s.totals["failed"] and x.known != t; ended += bool(bad); wrong += x.known != t[:len(x.known)] or not bad and x.known != t or x.mute
        wrong += e.stats()["sequences"]
    check("break: memory runs out at about 60 different launches: never another text", wrong == 0, f"{ended} chats ended with an error, {aside} set aside")
    g = Breaks([], 1); g.open = lambda *a, **k: 1 / 0; c, s, _ = go(g, .8); check("break: a guesser that fails when it is opened late costs only the guesses", [x.known for x in c] == truth and c[0].mute and s.totals["failed"] == 0)


class Clock:
    """a clock that only the made-up engine moves"""
    now = 0.
    def __getattr__(self, k): return getattr(time, k)
    def perf_counter(self): return Clock.now
    monotonic = time = perf_counter


class Timed(fake.FakeEngine):
    """launches take a known time: 20 ms and .4 ms a token for a piece of a prompt, 10 ms for a step"""
    def prefill(self, s, tokens, **k): r = super().prefill(s, tokens, **k); Clock.now += .02 + 4e-4 * len(tokens); self.log.append(("clock", Clock.now)); return r
    def step(self, *a, **k): r = super().step(*a, **k); Clock.now += .01; return r


def t_many():
    """several prompts in one launch: the same text as one after the other, whatever arrives together"""
    L = [50, 44, 59, 49, 98, 50, 53, 43, 12, 700, 33]; P = [[t % 1900 + 3 for t in words(n, n + i)] for i, n in enumerate(L)]
    def go(mixed, guesser=None, snaps=0, cancel=None, **k):
        e = fake.FakeEngine(vocab=2000, hidden_size=8, **k); e.mixed = mixed; s = S.Scheduler(e, TOK, guesser, snapshots=snaps, parallel=11, guess_chats=16); c = [S.Chat(p, 40 + i, temperature=(0, .8)[i % 2], seed=i, bare=True) for i, p in enumerate(P)]; plan = [(lambda: True, lambda: [s.submit(x) for x in c])]
        if cancel is not None: plan.append((lambda: c[0].made > 0, lambda: s.cancel(c[cancel])))
        drive(s, plan); return c, s, e
    c, s, e = go(()); truth = [x.known for x in c]; one = [x for x in e.log if x[0] == "prefill"]; big = tuple(range(128, 641, 64))
    for mixed in ((128, 256, 512), big):
        for snaps in (0, 64):
            g = NeedsStates(truth); c, s, e = go(mixed, g, snaps); m = [x for x in e.log if x[0] == "many"]; check(f"many: launches of up to {mixed[-1]} rows, {snaps} snapshots: the same text, the guesser gets the right states of every chat", [x.known for x in c] == truth and s.totals["failed"] == 0 and not any(x.mute for x in c) and sorted(g.opened) == sorted(L) and s.totals["right"] > 0, f"{len(one)} launches one by one; now {[(len(x[1]), x[2]) for x in m]} and {sum(x[0] == 'prefill' for x in e.log)} single")
        short = len(m) + sum(x[0] == "prefill" and 16 < x[2] < 160 for x in e.log); check(f"many: never more rows than {mixed[-1]}, the 9 short prompts in {2 if mixed[-1] < 640 else 1} launch(es)", all(x[2] <= mixed[-1] for x in m) and short == (2 if mixed[-1] < 640 else 1), short)
    single = [x[2] for x in e.log if x[0] == "prefill"]; check("many: a piece of up to 16 tokens and a long prompt are read alone", 12 in single and sum(single) == 12 + 700, single)
    e = fake.FakeEngine(vocab=2000, hidden_size=8); s = S.Scheduler(e, TOK, snapshots=0); c = [S.Chat([t % 1900 + 3 for t in words(n, n)], 5, seed=n, bare=True) for n in (560, 40, 45)]; drive(s, [(lambda: True, lambda: [s.submit(x) for x in c])]); check("many: 560 tokens, more than one launch of a prompt alone, never share one, although 640 rows would hold them", [(len(x[1]), x[2]) for x in e.log if x[0] == "many"] == [(2, 128)] and sum(x[2] for x in e.log if x[0] == "prefill") == 560, [x[2] for x in e.log if x[0] != "step"])
    c, s, e = go(big, cancel=5); check("many: a chat of the launch is cancelled: the others write the same text, nothing left behind", all(x.known == t for i, (x, t) in enumerate(zip(c, truth)) if i != 5) and c[5].known == truth[5][:len(c[5].known)] and s.totals["cancelled"] == 1 and e.stats()["sequences"] == 0)
    wrong = ended = aside = 0; N = go(big)[2].launches
    for n in range(1, N): c, s, e = go(big, NeedsStates(truth), full_at=[n]); aside += s.totals["set_aside"]; ended += s.totals["failed"]; wrong += sum(x.known != t[:len(x.known)] or x.known != t and not s.totals["failed"] or x.mute for x, t in zip(c, truth)) + e.stats()["sequences"]
    check(f"many: memory runs out at each of {N - 1} launches: never another text", wrong == 0, f"{ended} chats ended with an error, {aside} set aside")
    f = lambda i, L: fails(lambda: e.prefill_many([(h[j], words(n, 1)[:n]) for j, n in zip(i, L)])); e = fake.FakeEngine(); h = [e.new() for _ in range(3)]
    check("many: the made-up engine refuses what a real one cannot do, and changes nothing", all((f((0, 0), (40, 40)), f((0, 1), (40, 16)), f((0, 1), (300, 400)), f((0, 1), (513, 40)))) and [e.length(x) for x in h] == [0] * 3)


def t_order():
    """how prompts are cut and how the time is shared between reading and writing"""
    pieces = lambda e: [x[2] for x in e.log if x[0] == "prefill"]; text = lambda n: TOK.render([dict(role="system", content="word " * n), user("Say something short.")])
    for snaps, n, want, note in ((0, 5, 1, "no snapshots, short system text"), (0, 200, 1, "no snapshots, long system text"), (64, 5, 1, "snapshots, a system text too short to be kept"), (64, 200, 2, "snapshots, long system text")):
        e = fake.FakeEngine(); p = text(n); s = S.Scheduler(e, TOK, snapshots=snaps); c = [S.Chat(p + words(9, i), 5, seed=i) for i in range(2)]; drive(s, [(lambda: True, lambda: s.submit(c[0])), (lambda: c[0].state == "done", lambda: s.submit(c[1]))])
        check(f"order: {note}: {want} launch(es) for the first chat, 1 for the second", len(pieces(e)) == want + 1 and [x.state for x in c] == ["done"] * 2 and (c[1].n["cached"] > 0) == (want == 2), pieces(e))
    old = S.time; S.time = Clock()
    try:
        e = Timed(); e.mixed = (); s = S.Scheduler(e, TOK, snapshots=0); w = S.Chat(words(30, 1), 300, bare=True); c = [S.Chat(words(50 + i, i), 40, bare=True) for i in range(5)]; drive(s, [(lambda: True, lambda: s.submit(w)), (lambda: w.made > 20, lambda: [s.submit(x) for x in c])])
        k = [x[0] for x in e.log if x[0] != "clock"]; i = [j for j, x in enumerate(k) if x == "prefill"][1:]; check("order: five short prompts next to a writing chat: one step between two of them", [b - a for a, b in zip(i, i[1:])] == [2] * 4, k[i[0] - 1:i[-1] + 2])
        for share in (.5, 1., .25):
            Clock.now = 0.; e = Timed(max_ctx=20000); s = S.Scheduler(e, TOK, snapshots=0, share=share); w = [S.Chat(words(30, i), 900, bare=True) for i in range(3)]; long = S.Chat(words(12000, 9), 10, bare=True); at = {}
            drive(s, [(lambda: True, lambda: [s.submit(x) for x in w]), (lambda: w[0].made > 20, lambda: (at.update(a=Clock.now, n=w[0].made), s.submit(long))), (lambda: long.made > 0, lambda: at.update(b=Clock.now, m=w[0].made))])
            read = sum(.02 + 4e-4 * n for n in pieces(e) if n > 40); got = (at["b"] - at["a"] - read) / read; check(f"order: share {share}: the writing chats get this part of the reading time", abs(got - share) < .1, f"{got:.2f}; {at['m'] - at['n']} tokens each while {at['b'] - at['a']:.1f} s passed")
    finally: S.time = old


def t_look():
    """a prompt read while nobody writes: after every launch of 512 tokens the scheduler looks for new chats (look=512), instead of every 2,048 (look=2048, released-4). The launches, the text and the states for the guesser stay the same"""
    base = [t % 1900 + 3 for t in words(9000, 4)]
    def go(look, prompts, snaps, guesser=None, wide=0, places=8):
        """one chat after the other -> texts, where the launches of every chat ended, scheduler"""
        e = fake.FakeEngine(vocab=2000, hidden_size=8, max_ctx=20000); e.wide = wide; ends = []; read = e._read; e._read = lambda q, t, *a: (read(q, t, *a), ends[-1].append(len(q["t"])))[0]; s = S.Scheduler(e, TOK, guesser, parallel=places, snapshots=snaps, look=look); out = []; step = e.step; quiet = [0]
        def still(items, **k): ends.append([]); r = step(items, **k); ends.pop(); return r                                       # the tokens of steps are not launches of a prompt
        e.step = still; own = s.tick
        for i, p in enumerate(prompts): ends.append([]); c = S.Chat(p, 12, temperature=.8, seed=i, bare=True); s.submit(c); [own() for _ in iter(lambda: c.state != "done", False)]; out.append(c)
        s.pool.shutdown(); return out, ends, s
    P = [base[:n] for n in (300, 512, 513, 2048, 2060, 5000)] + [base[:5000] + base[7000:8200], base[:2100] + base[8000:8700], base[:5000] + base[7000:8200] + base[100:900]]
    for snaps in (0, 64):
        a, A, _ = go(2048, P, snaps); b, B, s = go(512, P, snaps); g = NeedsStates([c.known for c in a]); d, D, t = go(512, P, snaps, g)
        check(f"look: {snaps} snapshots: the launches end at the same places, also behind a remembered text", A == B == D and all(y - x <= 512 for e in B for x, y in zip(e, e[1:])) and (not snaps or sum(c.n["cached"] > 0 for c in b) >= 3), [e[:3] + e[-2:] for e in B])
        check(f"look: {snaps} snapshots: the same text, and the guesser gets the right states", [c.known for c in a] == [c.known for c in b] == [c.known for c in d] and [c.n["cached"] for c in a] == [c.n["cached"] for c in b] and not any(c.mute for c in d) and t.totals["right"] > 0 and s.totals["failed"] == 0)
    for snaps in (0, 64):
        b, B, s = go(512, P, snaps); x, X, _ = go(512, P, snaps, wide=2048); check(f"wide: {snaps} snapshots: with more than one place the launches stay at 512", X == B and [c.known for c in x] == [c.known for c in b])
        for w in (1024, 2048):
            a, A, s = go(512, P, snaps, wide=w, places=1); g = NeedsStates([c.known for c in b]); d, D, t = go(512, P, snaps, g, w, 1); gaps = [{q - p for p, q in zip([0 if not c.n["cached"] else c.n["cached"], *e], e) if q > p} for c, e in zip(a, A)]; most = max(map(max, gaps))
            check(f"wide: one place, launches of {w}, {snaps} snapshots: some of the cuts of 512 are left out, none is new", A == D and all(set(p) <= set(q) for p, q in zip(A, B)) and most == w and A != B and all(z <= 512 or z in (1024, 2048) for z in set().union(*gaps)), [e[:4] for e in A])
            check(f"wide: one place, launches of {w}, {snaps} snapshots: the same text, as much remembered, the guesser gets the right states", [c.known for c in a] == [c.known for c in b] == [c.known for c in d] and [c.n["cached"] for c in a] == [c.n["cached"] for c in b] and not any(c.mute for c in d) and t.totals["right"] > 0 and s.totals["failed"] == 0)
    for w, stop in ((0, 512), (1024, 1024), (2048, 2048)):
        e = fake.FakeEngine(vocab=2000, hidden_size=8, max_ctx=20000); e.wide = w; s = S.Scheduler(e, TOK, parallel=1, snapshots=0); c, q = S.Chat(base[:8192], 5, bare=True), S.Chat(base[:60], 5, bare=True); pre = e.prefill
        def once(h, t, **k): c.cancelled or (s.cancel(c), s.submit(q)); return pre(h, t, **k)
        e.prefill = once; s.submit(c); drive(s, []); check(f"wide: one place, launches of {max(w, 512)}: a cancelled chat stops after one launch, the next one is served", e.pre == stop + 60 and q.state == "done" and q.made == 5, e.pre)
    old = S.time; S.time = Clock()
    try:
        out = {}
        for look in (2048, 512):
            late = []; whole = []
            for wait in [.5 + .1354 * i for i in range(8)] + [None]:      # eight arrivals over a whole call of 2,048 tokens, at eight different places of a launch
                Clock.now = 0.; e = fake.FakeEngine(vocab=2000, hidden_size=8, max_ctx=20000); pre, st = e.prefill, e.step; cost = lambda n: .049 if n <= 64 else .246
                def prefill(q, t, **k): r = pre(q, t, **k); Clock.now += sum(cost(min(512, len(t) - a)) for a in range(0, len(t), 512)); return r
                def many(I, **k): raise AssertionError("not expected here")
                def step(I, **k): r = st(I, **k); Clock.now += .0075 * len(I); return r
                e.prefill, e.step, e.prefill_many = prefill, step, many; s = S.Scheduler(e, TOK, snapshots=0, look=look); long = S.Chat(base[:8192], 5, seed=1, bare=True); short = S.Chat(base[:60], 5, seed=2, bare=True); s.submit(long); at = {}
                while s.active or s.waiting:
                    if wait is not None and "in" not in at and Clock.now >= wait: at["in"] = 1; s.submit(short)
                    s.tick()
                    for k, c in (("long", long), ("short", short)): c.made and at.setdefault(k, Clock.now)
                s.pool.shutdown(); (late if wait is not None else whole).append(at["short"] - wait if wait is not None else at["long"])
            out[look] = late, whole[0]
        (a, x), (b, y) = out[2048], out[512]; check("look: a short question beside a long prompt that is read alone waits for one launch at most, not for four; the long prompt alone takes the same time", max(b) <= .246 + .049 + .001 and max(a) > .6 and abs(x - y) < 1e-6, f"first word, mean and longest: {sum(b) / 8:.3f} {max(b):.3f} s, before {sum(a) / 8:.3f} {max(a):.3f} s; times of released-4's launches")
    finally: S.time = old
    n = {}
    for look in (2048, 512):
        e = fake.FakeEngine(vocab=2000, hidden_size=8, max_ctx=20000); s = S.Scheduler(e, TOK, snapshots=0, look=look); c = S.Chat(base[:8192], 5, bare=True); pre = e.prefill
        def once(q, t, **k): s.cancel(c); return pre(q, t, **k)
        e.prefill = once; s.submit(c); drive(s, []); n[look] = e.pre
    check("look: a chat that is cancelled while its prompt is read stops after one launch", n == {2048: 2048, 512: 512}, n)


def t_first_steps():
    """a chat that has just begun writes its first visible word before a long prompt goes on (FIRST steps); FIRST = 0 is the order of r5c6. Times are those of the card test of 27 Dec 2026: 185 ms for 512 tokens of a prompt; a short prompt 50 ms and a step 10 ms are estimates"""
    old, was = S.time, S.FIRST; S.time = Clock(); say = enc("<|message_model|><|content_thinking|>") + TOK.encode("We look at the box and say what stands in it, one after the other.") + [END]; base = [t % 1900 + 3 for t in words(9000, 4)]
    def world(first, **k):
        """scheduler on an engine whose launches move the clock, and the list of its launches: ("read", tokens) | ("step", chats)"""
        S.FIRST = first; Clock.now = 0.; e = fake.FakeEngine(max_ctx=20000, hidden_size=8, reply=fake.Script(say)); L = []; pre, many, st = e.prefill, e.prefill_many, e.step
        def prefill(q, t, **k): r = pre(q, t, **k); Clock.now += .185 if len(t) > 256 else .05; L.append(("read", len(t))); return r
        def together(I, **k): r = many(I, **k); Clock.now += .185 if max(len(t) for _, t in I) > 256 else .05; L.append(("read", tuple(len(t) for _, t in I))); return r
        def step(I, **k): r = st(I, **k); Clock.now += .01; L.append(("step", len(I))); return r
        e.prefill, e.prefill_many, e.step = prefill, together, step; return S.Scheduler(e, TOK, snapshots=0, **k), L
    def word(c):
        """is a visible word out?"""
        while not c.events.empty(): c.seen = getattr(c, "seen", False) or c.events.get()[0] in ("think", "text")
        return getattr(c, "seen", False)
    try:
        R = {}
        for first in (0, 2):
            F = []; order = set()
            for j in range(8):
                s, L = world(first); long = S.Chat(base[:8192], 5, bare=True); q = S.Chat(TOK.render([user(f"What stands in room {j}?")], effort="low"), 12); s.submit(long); wait = .5 + .1354 * j; at = None; assert C.start_kind(q.prompt) == "fresh"
                while not word(q):
                    if at is None and Clock.now >= wait: at = len(L); s.submit(q)
                    s.tick()
                F.append(Clock.now - wait); order.add(tuple((k, n if k == "step" or n == 512 else "short") for k, n in L[at:]))
                [s.cancel(x) for x in (long, q)]; drive(s, [])
            R[first] = F, order
        (a, x), (b, y) = R[0], R[2]
        check("first steps: the short prompt, two steps, and its first visible word is out, before the long prompt goes on", y == {(("read", "short"), ("step", 1), ("step", 1))}, y); check("first steps: with FIRST = 0 it is the order of r5c6: a launch of the long prompt lies between", x == {(("read", "short"), ("read", 512), ("step", 1), ("step", 1))}, x)
        check("first steps: exactly one launch of 512 less to wait", all(abs(p - q - .185) < 1e-6 for p, q in zip(a, b)) and max(b) <= .185 + .05 + .02 + 1e-6, f"first visible word, mean and longest: {sum(b) / 8:.3f} {max(b):.3f} s, before {sum(a) / 8:.3f} {max(a):.3f} s")
        Q = [[t % 1900 + 3 for t in words(n, n)] for n in (30, 41, 2500, 60, 75, 5000, 33, 900, 50)]; N = [150, 40, 30, 25, 60, 20, 12, 30, 40]; come = (0, 0, 10, 14, 18, 25, 30, 34, 45)
        def mixed(first, snaps, guesser=None):
            S.FIRST = first; Clock.now = 0.; e = fake.FakeEngine(vocab=2000, hidden_size=8, max_ctx=20000); s = S.Scheduler(e, TOK, guesser, snapshots=snaps); c = [S.Chat(p, n, temperature=(0, .8, 1.1)[i % 3], top_p=(1, .9)[i % 2], seed=i, bare=True) for i, (p, n) in enumerate(zip(Q, N))]; ticks = 0; todo = list(zip(come, c))
            while todo or s.active or s.waiting:
                while todo and todo[0][0] <= ticks: s.submit(todo.pop(0)[1])
                s.tick(); ticks += 1; Clock.now += .02
            s.pool.shutdown(); return [x.known for x in c], [x[:3] if x[0] != "many" else x for x in e.log], s, c
        for snaps in (0, 64):
            a, A, s0, _ = mixed(0, snaps); b, B, s1, _ = mixed(2, snaps); g = NeedsStates(a); d, _, s2, c = mixed(2, snaps, g)
            check(f"first steps: {snaps} snapshots: nine chats that come one after the other: another order of launches, the same text for every chat, the guesser gets the right states", a == b == d and A != B and s0.totals["failed"] == s1.totals["failed"] == s2.totals["failed"] == 0 and not any(x.mute for x in c) and s2.totals["right"] > 0, f"{s2.totals['right']} right")
        T = {}
        for first in (0, 2):                                                                  # a new short question as soon as one is done, for ever
            s, L = world(first); long = S.Chat(base[:8192], 5, bare=True); s.submit(long); begun = 0; live = []; extra = 0; worst = 0
            while not long.made:
                live = [x for x in live if x.state != "done"]
                while len(live) < 6: live.append(S.Chat(TOK.render([user(f"n{begun}")], effort="low"), 12)); s.submit(live[-1]); begun += 1
                m, owed = len(L), s.owed; s.tick(); extra += len(L) > m and L[-1][0] == "step" and owed <= 0; assert begun < 2000, "the long prompt starves"
            i = [k for k, (w, n) in enumerate(L) if w == "read" and (n == 512 or isinstance(n, tuple) and 512 in n)]; T[first] = Clock.now, len(i), sum(w == "read" for w, _ in L) - len(i), extra, begun; [s.cancel(x) for x in [long, *live]]; drive(s, [])
        t, own, others, extra, begun = T[2]; check("first steps: short questions without end: a prompt of 8,192 tokens is through after its 16 launches and at most 16 of others, with at most FIRST steps more for every question", own == 16 and others <= 16 and extra <= S.FIRST * begun and t <= 16 * .185 * 1.5 + others * .05 + extra * .01 + 32 * .01, f"{t:.2f} s, {others} launches of others, {begun} questions, {extra} steps out of turn; with the order of r5c6 {T[0][0]:.2f} s, {T[0][2]} launches of others")
    finally: S.time, S.FIRST = old, was


def t_guessed_end():
    """a helper that guesses the end-of-sampling token of a JSON answer or a tool call, rightly (found by test_serve_real grammar)"""
    sch = dict(type="object", properties=dict(a=dict(type="integer")), required=["a"], additionalProperties=False); ok = []
    for text, kw, eff in (('{"a": 12}<|end_message|>', dict(answer=("json", sch, True), think=False, start="text"), "none"), ("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"K\"}}<|end_message|>", dict(tools=G.tool_specs([TOOL])), "low")):
        p = TOK.render([user("x")], [TOOL] if "tools" in kw else None, eff)
        if "tools" in kw and p[-1] == M: text = text[len("<|message_model|>"):]; kw["start"] = "opened"
        mk = lambda: S.Chat(p, 60, guide=GR.compile(G.build(**kw)), budget=None); e = lambda: fake.FakeEngine(reply=fake.Script(enc(text)[:]), boost=60); a = mk(); r, _ = run(e(), [a]); b = mk(); q, s = run(e(), [b], speculator=Guesser([a.known], good=1.0)); ok.append(r[0][-1][0] == q[0][-1][0] == "done" and a.known == b.known and a.known[-1] == C.STOP and s.totals["right"] > 0)
    check("a rightly guessed end of a JSON answer or tool call does not stop the server", all(ok), ok)


def t_radix():
    e = fake.FakeEngine(max_ctx=8192, kv_limit=64 << 30); r = random.Random(0); c = RadixCache(e, most=120, least=4); texts = []; wrong = []; hits = 0
    for i in range(400):
        if texts and r.random() < .8: b = r.choice(texts); t = b[:max(1, len(b) - r.choice([0, r.randint(0, 20), r.randint(0, len(b))]))] + words(r.randint(0, 30), 1000 + i)
        else: t = words(r.randint(2, 120), 1000 + i)
        best = 0
        for q, high in live(c, True): same = next((j for j, (u, v) in enumerate(zip(q, t)) if u != v), min(len(q), len(t))); n = min(same, len(t) - 1); best = max(best, n if n >= high - 16 else 0)
        s, n, node = c.find(t)
        if s is None: s, n = e.new(), 0
        else: hits += 1
        if n != best: wrong.append((i, n, best))
        x = e.prefill(s, t[n:]); f = e.new(); y = e.prefill(f, t); e.free(f)
        if not torch.equal(x, y): wrong.append((i, "logits"))
        c.release(node); c.snapshot(t, s, max(len(t), node.high if node else 0), "turn"); e.free(s); texts.append(t)
    check("radix: 400 random prompts: always the longest usable snapshot, and the resumed state equals a fresh one", not wrong and hits > 200, wrong[:3] or f"{hits} hits"); n = c.count(); c.clear(); check("radix: clearing gives every sequence back", n <= 120 and e.stats()["sequences"] == e.stats()["saved"] == 0 and not c.root.kids and c.cpu == 0)
    e = fake.FakeEngine(ring_bytes=100, token_bytes=0, kv_limit=1000); c = RadixCache(e, least=1, limit=1000)
    def put(t, kind): s = e.new(); e.prefill(s, t); ok = c.snapshot(t, s, len(t), kind); e.free(s); return ok
    for i in range(5): put(words(100, i), "turn")
    s, n, node = c.find(words(100, 0) + [1]); e.free(s); c.release(node); c.drop(); check("radix: the least recently used one goes first", [bool(x) for x in (words(100, i) in live(c) for i in range(5))] == [True, False, True, True, True])
    s, n, node = c.find(words(100, 2) + [1]); [c.drop() for _ in range(9)]; check("radix: a snapshot in use is never dropped", live(c) == [words(100, 2)]); c.release(node); e.free(s)
    [put(words(100, i), "turn") for i in range(10, 25)]; k = len(live(c)); check("radix: pieces do not push out other snapshots; the limit of CPU memory holds", k == 10 and c.cpu == c.peak == 1000 and not put(words(100, 99), "piece") and len(live(c)) == k)


def live(c, high=False):
    """the texts that have a snapshot (with the greatest length of its sequence)"""
    out = []
    for k in c._snaps():
        t = []; h = k.high
        while k: t = k.edge.tolist() + t; k = k.up
        out.append((t, h) if high else t)
    return out


def t_resume():
    sysm = dict(role="system", content="Neutrino rules. " + " ".join(f"Rule {i}: be good." for i in range(700))); reply = enc("<|message_model|><|content_thinking|>I think.<|end_message|><|message_model|><|content_text|>Fine.<|end_message|>")
    def talk(cache):
        e = fake.FakeEngine(reply=None); s = S.Scheduler(e, TOK, grammars=GR).start(); out, got = [], []; msgs = [sysm, user("one")]
        for i in range(4):
            c = S.Chat(TOK.render(msgs, [TOOL]), 40, temperature=1.0, seed=i, budget=20); s.submit(c); ev = result(c); out.append(c.known[len(c.prompt):]); got.append((len(c.prompt), ev[-1][1]["cached_tokens"])); msgs += [dict(role="assistant", content=f"answer {i} " + "word " * 80), user(f"more {i} " + "word " * 80)]
            if not cache: s.ask(s.cache.clear)
        n = [(k.kind, k.depth) for k in s.ask(lambda: list(s.cache._snaps()))]; s.close(); return out, got, n
    a, ga, n = talk(True); b, gb, _ = talk(False); check("chat of 4 turns: resumed from the cache equals read afresh", a == b, f"prompt, cached: {ga}"); check("resume: only the new part of a turn is read", all(p - c < 200 for p, c in ga[1:]) and all(c == 0 for _, c in gb), "")
    check("snapshots: end of system text, every 2,048 tokens, end of prompt", {"system", "piece", "turn"} == {k for k, _ in n} and any(d == 2048 for _, d in n), n[:6])
    e = fake.FakeEngine(reply=None); s = S.Scheduler(e, TOK).start(); a = S.Chat(TOK.render([sysm, user("a")], effort="low"), 3); s.submit(a); result(a); b = S.Chat(TOK.render([sysm, user("quite different")], effort="high"), 3); s.submit(b); r = result(b)[-1][1]; s.close(); check("another chat with the same system text but another effort shares it", r["prompt_tokens"] - r["cached_tokens"] < 40, (r["prompt_tokens"], r["cached_tokens"]))


def t_scheduler():
    e = fake.FakeEngine(max_ctx=32768); s = S.Scheduler(e, TOK).start(); cs = [S.Chat(words(40, i), 400, temperature=1.0, seed=i, bare=True) for i in range(7)]; [s.submit(c) for c in cs]; time.sleep(.3); long = S.Chat(words(20000, 99), 20, bare=True); s.submit(long); [result(c) for c in [*cs, long]]; s.close()
    gap = run_ = 0; log = e.log
    pieces = [i for i, x in enumerate(log) if x[0] == "prefill" and x[2] > 40]; steps = [i for i, x in enumerate(log) if x[0] == "step"]
    for i in range(len(log)):
        if steps[0] < i < steps[-1]: run_ = run_ + 1 if log[i][0] == "prefill" else 0; gap = max(gap, run_)
    during = [log[i][2] for i in pieces if any(j < i for j in steps)]; check("a prompt of 20,000 tokens next to 7 writing chats: never two pieces in a row", gap == 1 and len(during) > 10, f"longest gap between steps: {gap} piece of {max(during)} tokens; {len(during)} pieces")
    e = fake.FakeEngine(); cs = [S.Chat(words(30 + i, i), 50, temperature=.7, seed=i, bare=True) for i in range(8)]; r, s = run(e, cs, parallel=8); check("8 chats at once share the steps", all(x[-1][0] == "done" and x[-1][1]["completion_tokens"] == 50 for x in r) and max(x[2] for x in e.log if x[0] == "step") == 8 and s.totals["steps"] < 90, f"{s.totals['steps']} steps for 400 tokens")
    e = fake.FakeEngine(step_s=.002); s = S.Scheduler(e, TOK, parallel=2).start(); a, b, w = [S.Chat(words(200, i), 100000, bare=True) for i in range(3)]; [s.submit(c) for c in (a, b, w)]; a.events.get(timeout=9); s.cancel(w); s.cancel(a); ra, rw = result(a), result(w); d = S.Chat(words(20), 5, bare=True); s.submit(d); rd = result(d); s.cancel(b); result(b); s.ask(s.cache.clear); left = e.stats()["sequences"] + e.stats()["saved"]; s.close()
    check("cancelling a writing and a waiting chat frees the place and the memory", ra[-1][1]["reason"] == rw[-1][1]["reason"] == "cancelled" and rw[-1][1]["completion_tokens"] == 0 and rd[-1][1]["completion_tokens"] == 5 and left == 0)
    mk = lambda: [S.Chat(words(100, i), 200, temperature=1.0, seed=i, bare=True) for i in range(4)]; free = mk(); run(fake.FakeEngine(ring_bytes=100, token_bytes=1), free); e = fake.FakeEngine(ring_bytes=100, token_bytes=1, kv_limit=1000); tight = mk()
    s = S.Scheduler(e, TOK); s._expected = lambda c: 200; s.start(); [s.submit(c) for c in tight]; r = [result(c) for c in tight]; s.close(); check("too little memory: chats are set aside and the text stays the same", [c.known for c in free] == [c.known for c in tight] and s.totals["set_aside"] > 0, f"{s.totals['set_aside']} times")
    e = fake.FakeEngine(ring_bytes=1000, token_bytes=1, kv_limit=3000); c = S.Chat(words(2500), 5, bare=True); r, s = run(e, [c]); check("a chat that can never fit is refused", r[0][-1][0] == "error" and s.healthy)
    e = fake.FakeEngine(); s = S.Scheduler(e, TOK).start(); real = e.step; e.step = lambda *a, **k: 1 / 0; c = S.Chat(words(20), 5, bare=True); err = sys.stderr; sys.stderr = open(os.devnull, "w"); s.submit(c); r = result(c); sys.stderr = err; e.step = real; d = S.Chat(words(20), 5, bare=True); s.submit(d); q = result(d); n = e.stats()["sequences"]; s.close(); check("a failing engine ends the chat with an error, the next chat works", r[-1][0] == "error" and q[-1][0] == "done" and n == 0)
    s = S.Scheduler(fake.FakeEngine(), TOK, max_waiting=2); check("a full queue refuses", [s.submit(S.Chat([1], 1, bare=True)) for _ in range(3)] == [True, True, False])


def say(events, kind): return "".join(v[0] for k, *v in events if k == kind)


def t_budgets():
    text = "I add one more number and look again. " * 3; p = TOK.render([user("think")]); long = [t for i in range(300) for t in TOK.encode(f"Case {i} gives {i * 37 % 101}. ")]
    def go(reply, limit, budget, **k): e = fake.FakeEngine(reply=fake.Script(pick=reply), boost=60); c = S.Chat(p, limit, budget=budget, **k); r, _ = run(e, [c]); return c, r[0]
    def model(seen):
        """a model that thinks for ever, but answers once its thinking was closed"""
        t = seen[len(p):]; o = enc("<|message_model|><|content_thinking|>") + long + [END]; a = enc("<|message_model|><|content_text|>42.<|end_message|>")
        if END in t: return a
        return o
    c, r = go(model, 4000, 300); check("budget: thinking is closed at the budget and the answer follows", 200 < c.thought <= 300 and say(r, "text") == "42." and say(r, "think").endswith(S.WRAP) and r[-1][1]["reason"] == "stop", c.thought)
    lim = 400; c, r = go(model, lim, C.thinking_budget("medium", None, lim)); check("wrap-up near the length limit: 400 tokens in all still give an answer", say(r, "text") == "42." and c.made <= lim, (c.thought, c.made))
    loop = TOK.encode(text)
    def looping(seen): t = seen[len(p):]; return enc("<|message_model|><|content_text|>7.<|end_message|>") if END in t else enc("<|message_model|><|content_thinking|>") + TOK.encode("Let me see. ") + loop * 200
    c, r = go(looping, 8000, 6000); check("loop breaker: thinking in circles is stopped, the answer follows, the reason is reported", c.thought < 300 and say(r, "text") == "7." and S.LOOP in say(r, "think") and r[-1][1]["stuck"]["where"] == "thinking", (c.thought, r[-1][1]["stuck"]))
    c, r = go(lambda seen: enc("<|message_model|><|content_text|>") + loop * 400, 16000, 100); check("loop breaker: an answer in circles is cut", c.made < 2000 and r[-1][1]["reason"] == "length" and r[-1][1]["stuck"]["where"] == "answer", c.made)
    def again(seen): return enc("<|message_model|><|content_thinking|>") + long + [END]
    c, r = go(again, 1000, 200); check("after the wrap-up thinking cannot start again", c.known[len(p):].count(TH) == 1, c.known[len(p):].count(TH))
    c, r = go(lambda seen: enc("<|message_model|><|content_text|>one two STOP three<|end_message|>"), 100, 50, stops=["STOP"]); check("stop string", say(r, "text") == "one two " and r[-1][1]["reason"] == "stop"); check("budgets by effort", [C.thinking_budget(e, None, 10**6) for e in ("none", "low", "medium", "high", .3)] == [0, 4096, 12288, 24576, 4096] and C.thinking_budget("high", 16384, 16384) == 14336)


class Http:
    """a real server on a free port of 18000..18099"""
    def __init__(self, reply=None, **k):
        e = fake.FakeEngine(reply=reply, boost=60, **k); self.e = e; self.s = S.Scheduler(e, TOK, grammars=GR).start(); a = W.Api(self.s, TOK, GR)
        for port in random.sample(range(18000, 18100), 100):
            try: self.w = W.Server(("127.0.0.1", port), a); self.port = port; break
            except OSError: pass
        threading.Thread(target=self.w.serve_forever, daemon=True).start()
    def raw(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120); c.request(method, path, body, {"Content-Type": "application/json", **(headers or {})}); r = c.getresponse(); b = r.read(); c.close(); return r.status, b, r.getheader("Content-Type")
    def ask(self, **b): s, r, _ = self.raw("POST", "/v1/chat/completions", json.dumps(b)); return s, json.loads(r)
    def stream(self, **b):
        s, r, kind = self.raw("POST", "/v1/chat/completions", json.dumps(dict(b, stream=True))); assert s == 200 and kind.startswith("text/event-stream"), r; l = [x[6:] for x in r.decode().split("\n\n") if x]; assert l[-1] == "[DONE]"; return [json.loads(x) for x in l[:-1]]
    def close(self): self.w.shutdown(); self.w.server_close(); self.s.close()


def join(chunks):
    m, why, use = dict(content="", reasoning_content="", tool_calls=[]), None, None
    for x in chunks:
        use = x.get("usage") or use
        for c in x["choices"]:
            why = c["finish_reason"] or why; d = c["delta"]; m["content"] += d.get("content") or ""; m["reasoning_content"] += d.get("reasoning_content") or ""
            for t in d.get("tool_calls", []):
                if t["index"] == len(m["tool_calls"]): m["tool_calls"].append(dict(name="", arguments="")); assert t["id"].startswith("call_")
                for k, v in t["function"].items(): m["tool_calls"][t["index"]][k] += v
    return m, why, use


REPLY = enc("<|message_model|><|content_thinking|>I need the weather in Köln 🎉.<|end_message|><|message_model|><|content_text|>I look.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Köln\",\"unit\":\"c\"}}<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"a } b\"}}<|end_message|>")


def t_server():
    h = Http(fake.Script(REPLY)); b = dict(model="neutrino-2", messages=[user("Weather?")], tools=[TOOL], temperature=0, seed=0, max_tokens=500, stream_options=dict(include_usage=True)); s, r = h.ask(**b); m = r["choices"][0]["message"]; j, why, use = join(h.stream(**b)); calls = [dict(name=t["function"]["name"], arguments=t["function"]["arguments"]) for t in m["tool_calls"]]
    check("server: tool calls parse", s == 200 and [json.loads(c["arguments"]) for c in calls] == [dict(city="Köln", unit="c"), dict(city="a } b")] and r["choices"][0]["finish_reason"] == "tool_calls" and m["content"] == "I look." and m["reasoning_content"] == "I need the weather in Köln 🎉.")
    check("server: streaming equals not streaming", (j["content"], j["reasoning_content"], j["tool_calls"], why) == (m["content"], m["reasoning_content"], calls, "tool_calls") and {k: use[k] for k in ("prompt_tokens", "completion_tokens")} == {k: r["usage"][k] for k in ("prompt_tokens", "completion_tokens")}, use)
    same = True
    e2 = Http()
    for i in range(12): b = dict(messages=[user(f"random {i}")], temperature=1.0, top_p=.95, seed=i, max_tokens=120, thinking_budget=30, reasoning_effort=["none", "low", "medium"][i % 3]); m = e2.ask(**b)[1]["choices"][0]; j, why, _ = join(e2.stream(**b)); same &= (j["content"], j["reasoning_content"], why) == (m["message"]["content"], m["message"].get("reasoning_content", ""), m["finish_reason"])
    check("server: the same for 12 random texts", same)
    sch = dict(type="json_schema", json_schema=dict(name="x", schema=SCHEMAS[0], strict=True)); ok = True
    for i in range(6): r = e2.ask(messages=[user("j")], response_format=sch, seed=i, max_tokens=300, thinking_budget=20)[1]; jsonschema.validate(json.loads(r["choices"][0]["message"]["content"]), SCHEMAS[0]); ok &= r["usage"]["completion_tokens"] <= 300
    check("server: response_format json_schema after thinking, 6 random texts", ok); r = e2.ask(messages=[user("j")], tools=[TOOL, FULL], tool_choice=dict(type="function", function=dict(name="get_weather")), seed=1, max_tokens=900, reasoning_effort="none")[1]["choices"][0]; check("server: named tool_choice", r["message"]["tool_calls"][0]["function"]["name"] == "get_weather" and len(r["message"]["tool_calls"]) >= 1)
    res = [None] * 8
    def one(i): res[i] = e2.ask(messages=[user(f"p{i}")], seed=i, max_tokens=60)
    alone = [e2.ask(messages=[user(f"p{i}")], seed=i, max_tokens=60)[1]["choices"][0]["message"] for i in range(8)]; ts = [threading.Thread(target=one, args=(i,)) for i in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]; check("server: 8 chats at the same time get the text they get alone", [r[1]["choices"][0]["message"] for r in res] == alone)
    check("server: other pages", h.raw("GET", "/health")[0] == 200 and json.loads(h.raw("GET", "/v1/models")[1])["data"][0]["id"] == "neutrino-2" and b"Powered by Neutrino, Fermion Research" in h.raw("GET", "/")[1] and b"ncore_new_tokens" in h.raw("GET", "/metrics")[1])
    k = socket.create_connection(("127.0.0.1", e2.port)); body = json.dumps(dict(messages=[user("x")], max_tokens=30000)).encode(); k.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(body) + body); time.sleep(.5); busy = e2.s.stats()["active"]; k.close(); t = time.time()
    while e2.s.stats()["active"] and time.time() - t < 10: time.sleep(.05)
    check("server: a client that hangs up stops its chat", busy == 1 and e2.s.stats()["active"] == 0, f"{time.time() - t:.2f} s"); h.close(); e2.close()


def t_bad():
    h = Http(max_ctx=4096); s = socket.create_connection(h.w.server_address[:2], timeout=30); s.sendall("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: \u00b2\r\n\r\n".encode("latin-1")); l = s.recv(100); s.close(); check("bad request: Content-Length that only looks like a number is 400", b" 400 " in l, l[:30])
    u = [user("x")]; ok = dict(messages=u, max_tokens=3); deep = "[" * 100000 + "]" * 100000; J = json.dumps
    bad = {"no JSON": "{", "a list": "[]", "deep": deep, "deep in a tool": '{"messages":[{"role":"user","content":"x"}],"tools":[{"function":{"name":"f","parameters":{"a":' + "[" * 9000 + "]" * 9000 + "}}}]}", "NaN": '{"messages":[{"role":"user","content":"x"}],"temperature":NaN}', "broken character": '{"messages":[{"role":"user","content":"\\ud800"}]}', "no messages": "{}", "empty messages": J(dict(messages=[])), "messages text": J(dict(messages="hi")), "message a number": J(dict(messages=[3])), "bad role": J(dict(messages=[dict(role="king", content="x")])), "content number": J(dict(messages=[dict(role="user", content=5)])),
        "image": J(dict(messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="file:///etc/passwd"))])])), "too long": J(dict(messages=[user("word " * 9000)])), "arguments no JSON": J(dict(messages=[*u, called("a", "f", "{")])), "assistant name": J(dict(messages=[*u, dict(called("a", "f", "{}"), name="g")])),
        **{f"{k}={v!r}": J(dict(ok, **{k: v})) for k, v in [("temperature", -1), ("temperature", "hot"), ("temperature", True), ("top_p", 2), ("max_tokens", 0), ("max_tokens", 1.5), ("max_tokens", "9"), ("seed", "a"), ("stop", 5), ("stop", [1]), ("stop", ["a"] * 17), ("stream", "yes"), ("n", 2), ("reasoning_effort", "huge"), ("reasoning_effort", 3), ("reasoning_effort", [1]), ("thinking_budget", -5), ("tools", {}), ("tools", [{}]), ("tools", [3]), ("tools", [TOOL, TOOL]),
            ("tools", [dict(function=dict(name="a<|b"))]), ("tools", [dict(function=dict(name="a", parameters=3))]), ("tool_choice", "required"), ("tool_choice", 4), ("tool_choice", dict(function=dict(name="zz"))), ("response_format", "json"), ("response_format", dict(type="json_schema")), ("response_format", dict(type="json_schema", json_schema=dict(schema=dict(type="foo")))), ("response_format", dict(type="regex", pattern="((("))]}}
    err = sys.stderr; sys.stderr = open(os.devnull, "w"); got = {}
    for k, x in bad.items():
        s, r, _ = h.raw("POST", "/v1/chat/completions", x)
        if s != 400 or not json.loads(r)["error"]["message"]: got[k] = (s, r[:150])
    st = h.raw("POST", "/v1/chat/completions", J(dict(ok, stream=True, response_format=dict(type="regex", pattern="((("))))[0]; sys.stderr = err
    check(f"bad requests: {len(bad)} kinds all get a 400 with a reason", not got and st == 400, got)
    other = [h.raw("GET", "/etc/passwd")[0], h.raw("GET", "/../../etc/passwd")[0], h.raw("POST", "/v1/nothing", "{}")[0], h.raw("GET", "/health", headers={"Host": "evil.example"})[0], h.raw("POST", "/v1/chat/completions", J(ok), {"Content-Type": "text/plain"})[0], h.raw("PUT", "/health")[0], h.raw("DELETE", "/health")[0], h.raw("DELETE", "/v1/cache", "{}")[0], h.raw("DELETE", "/v1/cache", headers={"Host": "evil.example"})[0]]; check("bad requests: unknown pages, foreign host names, wrong content type, wrong method", other == [404, 404, 404, 403, 400, 501, 404, 400, 403], other)
    for x in (b"GARBAGE\r\n\r\n", b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999\r\n\r\n", b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n\r\n{", b"\x00\xff" * 500): k = socket.create_connection(("127.0.0.1", h.port)); k.sendall(x); k.close()
    s, r = h.ask(**ok, unknown_field=dict(a=1), logit_bias={}, user="u", metadata=None, model=None); check("bad requests: the server still works, unknown fields are ignored", s == 200 and r["usage"]["completion_tokens"] == 3 and h.s.stats()["failed"] == 3 and h.s.stats()["active"] == 0, h.s.stats()["failed"]); h.close()


def t_tail():
    """class Tail against a plain list of all states: what last() gives, whatever is added in which blocks, with and without moves, also from views of one tensor that several chats share"""
    r = random.Random(4); bad = moved = 0; old = S.Tail.move
    def move(t): nonlocal moved; moved += 1; old(t)
    S.Tail.move = move
    try:
        for _ in range(300):
            most = r.choice((3, 20, 70, 200)); first = torch.randn(r.choice((0, 1, 5, 90)), 4, 2).half(); T = [S.Tail(most, first[-most:]) for _ in range(3)]; A = [first] * 3
            for _ in range(r.randrange(1, 90)):
                n = [r.randrange(1, 5) if r.random() < .9 else r.randrange(17, 90) for _ in T]; h = torch.randn(sum(n), 4, 2); h = h if r.random() < .3 else h.half(); at = 0
                for i, (t, k) in enumerate(zip(T, n)): t.add(h[at:at + k], r.random() < .8); A[i] = torch.cat([A[i], h[at:at + k].half()]); at += k
                if r.random() < .05: T[r.randrange(3)].cpu()
            for t, a in zip(T, A): k = r.randrange(1, most + 1); x = t.last(k, "cpu"); bad += not torch.equal(x, a[-k:]) or t.n < min(len(a), most) or t.new != 0
    finally: S.Tail.move = old
    check("tail: the last states are the right ones, for 900 chats with random blocks and shared views", bad == 0 and moved > 100, (bad, moved))


def t_origin():
    """may a web page start chats here? What browsers send is imitated: they name the page in Origin, and a page may send text without a content type without asking first"""
    h = Http(); body = json.dumps(dict(messages=[user("x")], max_tokens=3)); n = lambda: h.s.stats()["chats"]; me = f"127.0.0.1:{h.port}"
    def req(origin=None, method="POST", path="/v1/chat/completions", host=me, kind=None, **more):
        c = http.client.HTTPConnection("127.0.0.1", h.port, timeout=60); d = {**({"Origin": origin} if origin else {}), **({"Content-Type": kind} if kind else {}), "Host": host, **more}; c.request(method, path, body if method == "POST" else None, d); r = c.getresponse(); r.read(); c.close(); return r.status, r.getheader("Access-Control-Allow-Origin"), r.getheader("Access-Control-Allow-Headers")
    err, sys.stderr = sys.stderr, open(os.devnull, "w")
    try:
        k = n(); far = {o: [req(o)[0], req(o, kind="application/json")[0], req(o, path="/v1/cache")[0], req(o, "DELETE", "/v1/cache")[0], req(o, "GET", "/health")[0]] for o in ("https://evil.example", "http://evil.example:8000", "null", "https://localhost.evil.example", "http://127.0.0.1.evil.example", "http://127.0.0.1@evil.example", "file://", "http://10.0.0.9", "nonsense")}
        check("origin: a page of another origin starts no chat, forgets nothing and reads nothing", all(v == [403] * 5 for v in far.values()) and n() == k, {o: v for o, v in far.items() if v != [403] * 5})
        k = n(); near = [req(o)[0] for o in (None, f"http://{me}", "http://localhost:3000", "http://[::1]:8080", "https://localhost")]; check("origin: programs, which name none, and pages of this machine work as before", near == [200] * 5 and n() == k + 5, near)
        check("origin: no other page is told that it may read, and none may ask first", req("http://localhost:3000")[1] is None and req("http://localhost:3000", "OPTIONS")[:2] == (501, None) and req("https://evil.example", "OPTIONS")[:2] == (403, None))
        ok = "https://chat.example"; h.w.origins = {("https", "chat.example", 443)}; a, p, q, z = req(ok, kind="application/json"), req(ok, "OPTIONS", **{"Access-Control-Request-Headers": "content-type, x-stainless-os"}), req(ok, path="/nothing"), [req(o)[0] for o in ("http://chat.example", "https://chat.example:8443", "https://evil.example")]
        check("origin: a page named with --allow-origin may ask, write and read, also an error; others still not", a[:2] == (200, ok) and p == (200, ok, "content-type, x-stainless-os") and q[:2] == (404, ok) and z == [403] * 3, (a, p, q, z))
        h.w.local = False; y = [req("http://192.168.1.5:8000", host="192.168.1.5:8000")[0], req("http://192.168.1.5:8000", host="192.168.1.6:8000")[0], req("http://evil.example:8000", host="evil.example:8000")[0]]; check("origin: listening for other machines: its own page under its number works, a name that points here does not", y == [200, 403, 403], y)
    finally: sys.stderr = err; h.close()
    many = lambda *o: getattr(serve.options(["--model", "x", *[z for v in o for z in ("--allow-origin", v)]]), "allow_origin", None)
    bad = [closed(["--allow-origin", v]) for v in ("*", "chat.example", "https://chat.example/page", "null")]; check("origin: the option takes origins only, several of them", bad == [True] * 4 and not closed(["--allow-origin", "https://chat.example"]) and many() == [] and many("https://Chat.example/", "http://a.example:81") == [("https", "chat.example", 443), ("http", "a.example", 81)], bad)


def t_agent():
    """an agent's session: read the shared start ahead, a streamed turn with tools, the next turns, forget everything"""
    def turn(h, **b): x = h.stream(**b); return *join(x)[:2], x[-1]["ncore_stats"], x[-1].get("ncore_stuck")
    h = Http(fake.Script(REPLY)); st = json.loads(h.raw("GET", "/health")[1]); check("health: engine, model, context, history", (st["status"], st["engine"], st["model"], st["context"], st["history"]) == ("ok", "ncore", "neutrino-2", 32768, h.w.api.kv), st)
    long = "Weather? " * 80; sysm = [dict(role="system", content="You help Neutrino users. " + "Use the tools well. " * 60)]; s, w, _ = h.raw("POST", "/v1/cache", json.dumps(dict(messages=sysm, tools=[TOOL]))); w = json.loads(w); m, why, q, _ = turn(h, messages=sysm + [user(long)], tools=[TOOL]); check("read ahead: used by the first turn", s == 200 and w["cached_tokens"] == 0 and q["cached_tokens"] >= w["prompt_tokens"] - 16, (w, q["cached_tokens"]))
    check("agent: streamed turn with thinking, text and calls", m["reasoning_content"] == "I need the weather in Köln 🎉." and m["content"] == "I look." and [json.loads(t["arguments"])["city"] for t in m["tool_calls"]] == ["Köln", "a } b"] and why == "tool_calls" and q["completion_tokens"] == len(REPLY) + 1 and q["tokens_per_s"] > 0 and q["first_token_s"] > 0)
    calls = [dict(id=f"c{i}", type="function", function=t) for i, t in enumerate(m["tool_calls"])]; more = sysm + [user(long), dict(role="assistant", content=m["content"], reasoning_content=m["reasoning_content"], tool_calls=calls)] + [dict(role="tool", tool_call_id=t["id"], name="get_weather", content="12 C") for t in calls]; z = turn(h, messages=more, tools=[TOOL])[2]; check("agent: the next turn, with thinking sent back, resumes at the end of the last answer", z["prompt_tokens"] - z["cached_tokens"] < 40, (z["prompt_tokens"], z["cached_tokens"]))
    more[2].pop("reasoning_content"); z = turn(h, messages=more, tools=[TOOL])[2]; check("agent: without it, at the end of the last prompt", z["cached_tokens"] >= q["prompt_tokens"] - 16); s, z, _ = h.raw("DELETE", "/v1/cache"); z = json.loads(z); check("forget everything", s == 200 and z["dropped"] > 0 and h.e.stats()["sequences"] == 0, z); h.close()
    loop = TOK.encode("again and again I look at it, ") * 300; h = Http(fake.Script(pick=lambda seen: enc("<|message_model|><|content_text|>Done.<|end_message|>") if TH in seen and END in seen[seen.index(TH):] else enc("<|message_model|><|content_thinking|>") + loop)); m, _, _, k = turn(h, messages=[user("x")]); check("agent: is told about a loop", bool(k and k["what"]) and k["where"] == "thinking" and m["content"] == "Done.", k); h.close()


def serve_help(): return " ".join(subprocess.run([sys.executable, "-m", "cuda_engine.serve", "--help"], capture_output=True, text=True).stdout.split())


def closed(o):
    """does the server refuse these options? (asked here first: a server that takes them would start and never end)"""
    from contextlib import redirect_stderr
    with redirect_stderr(open(os.devnull, "w")): return fails(lambda: serve.options(["--model", "x", *o]), SystemExit)


def t_command():
    h = serve_help(); check("command line: the help offers 16 bits and precise as history, and says that precise is not the same", "[--kv {auto,fp16,precise}]" in h and "close to those of 16 bits" in " ".join(h.split()) and "Powered by Neutrino" in h)
    check("command line: the card draws unless --no-card-draw is given, and the help says what that changes", serve.options(["--fake"]).card_draw and not serve.options(["--fake", "--no-card-draw"]).card_draw and "--no-card-draw" in h and "the same seed gives another text than with --no-card-draw, with the same odds" in h)
    p = {k: subprocess.run([sys.executable, "-m", "cuda_engine.serve", "--fake", "--kv", k], capture_output=True, text=True, timeout=60) for k in ("balanced", "compact")}; check("command line: --kv balanced and compact get the ordinary error for an unknown value", all(x.returncode == 2 and f"invalid choice: '{k}'" in x.stderr for k, x in p.items()), p["compact"].stderr.strip()[-100:])
    a = serve.options(["--model", "x", "--kv", "fp16", "--spec", "off", "--ctx", "64k", "--port", "18001"]); check("command line of the plan", (a.kv, a.spec, a.hot_experts, a.ctx, a.port, a.host) == ("fp16", "off", 0, 65536, 18001, "127.0.0.1"))
    p = [subprocess.run([sys.executable, "-m", "cuda_engine.serve", "--fake", *o], capture_output=True, text=True, timeout=60) if closed(o) else None for o in (["--spec", "moe-budget"], ["--hot-experts", "0.15"])]; check("command line: moe-budget and hot experts, both measured and dropped, are refused with the reason", all(x and x.returncode == 2 and "is closed" in x.stderr for x in p) and "moe-budget" not in h and "hot-experts" not in h)
    p = subprocess.Popen([sys.executable, "-m", "cuda_engine.serve", "--fake", "--port", "18098"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); l = p.stdout.readline(); c = http.client.HTTPConnection("127.0.0.1", 18098, timeout=60); c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=[user("hi")]))); r = json.load(c.getresponse()); c.close(); p.terminate(); o = p.communicate(timeout=30)[0]
    check("python -m cuda_engine.serve --fake: starts, answers, stops cleanly", "ready" in l and r["choices"][0]["message"]["content"].startswith("Hello from the fake engine") and p.returncode == 0 and "stopped" in o, o.strip()[-200:])
    def begin(*o):                      # what a start with these options says up to its line "start: ", and the history /health names
        p = subprocess.Popen([sys.executable, "-m", "cuda_engine.serve", "--fake", "--port", "0", *o], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); L = []
        for l in p.stdout:
            L.append(l.rstrip())
            if l.startswith("start: "): break
        try: c = http.client.HTTPConnection("127.0.0.1", int(L[0].split("/v1")[0].rsplit(":", 1)[1]), timeout=60); c.request("GET", "/health"); h = json.load(c.getresponse())["history"]; c.close()
        finally: p.terminate(); p.communicate(timeout=30)
        return L, h
    B = {k: begin(*o) for k, o in (("auto", ()), ("fp16", ("--kv", "fp16")), ("precise", ("--kv", "precise")))}; L = B["precise"][0]
    check("the start message names a history that is not 16 bit on one line of its own and says nothing at 16 bit; /health names the same", all(h == k for k, (_, h) in B.items()) and [l for l in L if "history" in l] == ["history: precise, old tokens with 4 bits. Answers are close to those of 16 bits but not the same"] and len(L) == 3 and L[-1].startswith("start: ") and all(len(B[k][0]) == 2 and "history" not in " ".join(B[k][0]) for k in ("auto", "fp16")), B)


if __name__ == "__main__":
    T = {k[2:]: v for k, v in list(globals().items()) if k.startswith("t_")}
    if sys.argv[1:2] == ["with_card_draw"]: CARD = True; sys.argv.pop(1); d = S.Scheduler.__init__; assert d.__code__.co_varnames[d.__code__.co_argcount - 1] == "card_draw"; d.__defaults__ = (*d.__defaults__[:-1], True); print("every scheduler of this run has card_draw on, unless a test says otherwise")
    for k in sys.argv[1:] or [k for k in T if k != "long_same"]:                             # long_same takes minutes: a part of its own in run_all
        t0 = time.time()
        try: T[k]()
        except Exception: traceback.print_exc(); check(k + ": stopped by an exception", False)
        print(f"     [{k}: {time.time() - t0:.1f} s]", flush=True)
    print("SERVE-TEST-OK" if not BAD else f"FAILED {len(BAD)}: {BAD}"); sys.exit(bool(BAD))
