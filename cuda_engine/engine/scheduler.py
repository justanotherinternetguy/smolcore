"""scheduler.py : runs many chats on one engine. One thread owns the engine; other threads submit(Chat) and read chat.events.

Every turn of the loop does ONE thing: a decoding step for all writing chats together (at most 16 tokens: one or more for each chat, the rest for guesses), or one piece of one prompt.
Fairness: after a piece the writing chats get at least one step and at least as much time as the piece took, so a long prompt slows them down but never stops them. Pieces are 2,048 tokens, 512 while
others write. Of several waiting prompts the shortest remaining one is read first, but every time a prompt is passed over it counts as one piece shorter, so none waits for ever.
Memory: a chat starts when its expected size fits (old snapshots are dropped first); if the engine is full later, snapshots go first, then the youngest chat is set aside and read again when there is room.
Snapshots lie in CPU memory (radix_cache.py); one is taken after the first token of the answer is out, so nobody waits for it but the next step.
Guessing: see api.Speculator. A helper that needs hidden states gets those of the prompt's last tokens, read or remembered (class Tail). Token number p of a chat is drawn with a random number that depends only on (seed, p), so the text does not depend on guesses, on other chats or on being set aside.
Grammar masks are computed in CPU threads after the step was launched on the GPU, and joined before drawing."""
import hashlib, itertools, queue, re, threading, time, traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from . import chat as C
from .api import EngineFull, NoSpeculator, PIECE, REWIND, WIDTH
from .brake import Brake
from .radix_cache import RadixCache

SHORT = 256      # tokens: a piece of a prompt that is over soon
COLD = 1e-4      # a temperature below this is 0: logits / temperature would leave the range of the numbers
WRAP = "\n\nI have used the time I have for thinking. I will answer now with what I have."
LOOP = "\n\nI notice that I am repeating myself. I will stop thinking here and answer with what I have."


def random_at(seed, place): return int.from_bytes(hashlib.blake2b(f"{seed}/{place}".encode(), digest_size=8).digest(), "little") / 2**64


def draw(x, temps, tops, us):
    """logits [m, V] -> m tokens. temps below COLD or tops 0 = the best token; else softmax(x / temp), cut to the smallest set of best tokens that holds `top`, drawn with u in [0, 1)"""
    out = x.argmax(-1); hot = [i for i, t in enumerate(temps) if t >= COLD and tops[i] > 0]
    for cut in (False, True):
        h = [i for i in hot if (tops[i] < 1) == cut]
        if not h: continue
        col = lambda v: torch.tensor([v[i] for i in h], dtype=torch.float64, device=x.device)[:, None]
        p = torch.softmax(x[h].double() / col(temps), -1); ids = None
        if cut:
            q, ids = torch.topk(p, min(1024, p.shape[1]))
            if q.shape[1] < p.shape[1] and bool(((q * (q > q[:, -1:])).sum(-1, keepdim=True) < col(tops)).any()): q, ids = torch.sort(p, descending=True, stable=True)      # also if the cut falls among tokens as good as number 1,024
            else: ids, o = ids.sort(dim=-1); q, o = q.gather(1, o).sort(dim=-1, descending=True, stable=True); ids = ids.gather(1, o)      # equal tokens by rising id, as the stable sort has them: which of the two runs depends on the other rows, and a guess beside it must not change the token
            p = q * (q.cumsum(-1) - q < col(tops))                                           # keep a token if the better ones hold less than `top`
        c = p.cumsum(-1); k = torch.searchsorted(c, c[:, -1:] * col(us), right=True).clamp(max=c.shape[1] - 1); out[h] = (ids.gather(1, k) if cut else k)[:, 0]
    return out.tolist()


class Tail:
    """the hidden states of the last `most` tokens that a chat has read, fp16. New ones stay on the card; while the chat writes they go to CPU memory in blocks, and nobody waits for the copies before last()"""
    BLOCK = 64
    def __init__(self, most, start=None): self.most = most; self.parts = [start] if start is not None and len(start) else []; self.n = len(start) if start is not None else 0; self.event = None; self.new = sum(len(p) for p in self.parts if p.is_cuda)
    def add(self, h, writing=False):
        """h: the next states. fp16 while the chat writes: a view of the states of the whole step, kept as it is (at most WIDTH rows stay alive for it until move()). new: how many are still on the card"""
        h = h[-self.most:]; self.parts.append(h.half() if h.dtype != torch.float16 else h if writing else h.clone()); self.n += len(h); self.new += len(h) if h.is_cuda else 0
        while self.n - len(self.parts[0]) >= self.most: p = self.parts.pop(0); self.n -= len(p); self.new -= len(p) if p.is_cuda else 0
        if writing and self.new >= self.BLOCK: self.move()
    def move(self):
        """what is still on the card -> pinned memory, queued behind the work of the card"""
        self.new = 0; k = next((i for i, p in enumerate(self.parts) if p.is_cuda), len(self.parts)); p = self.parts[k:]
        if not p: return
        p = torch.cat(p)
        try: q = torch.empty(p.shape, dtype=p.dtype, pin_memory=True)
        except RuntimeError: self.parts[k:] = [p.cpu()]; return                              # no pinned memory left: the ordinary way, which waits
        self.parts[k:] = [q.copy_(p, non_blocking=True)]; self.event = torch.cuda.Event(); self.event.record()
    def last(self, n, device):
        if self.event: self.event.synchronize(); self.event = None
        out = []
        for p in reversed(self.parts):
            if n <= 0: break
            out.append(p[-n:].to(device)); n -= len(p)
        return torch.cat(out[::-1]) if out else None
    def cpu(self): self.move(); h = self.last(self.most, "cpu"); self.parts = [h]; self.n = len(h); return h


class Chat:
    """One request. events (a queue) gets ("think", text), ("text", text), ("call", name), ("args", text), ("args_end", whole), then one ("done", dict) or ("error", exception)."""
    count = itertools.count()

    def __init__(self, prompt, max_tokens, temperature=0.0, top_p=1.0, seed=0, stops=(), guide=None, budget=None, kv="auto", bare=False, closes=False, penalty=1.0, scope="all", window=256):
        """prompt: tokens. guide: Future of a grammar.Guide or None. budget: most thinking tokens or None. bare: raw tokens without the chat form (tests): no parser, stops only at the end token.
        closes: at the length limit finish the answer in the shortest valid way (JSON and pattern answers; never tool calls, whose arguments would be invented). penalty, scope, window: the repetition brake (brake.py), penalty 1 = off"""
        self.penalty, self.scope, self.window = penalty, scope, window; self.id = next(self.count); self.prompt, self.known, self.max_tokens, self.temperature, self.top_p, self.seed = list(prompt), list(prompt), max_tokens, temperature, top_p, seed
        self.stop, self.future, self.guide, self.budget, self.kv, self.bare, self.closes = C.StopText(stops), guide, None, budget, kv, bare, closes
        self.events, self.cancelled, self.state, self.seq, self.node = queue.SimpleQueue(), False, "waiting", None, None
        self.read = self.high = self.made = self.thought = self.passed = 0; self.opened = False; self.calls = 0; self.no_thinking = False; self.stuck = self.plan = self.tail = self.held = None; self.told = 0; self.mute = False
        self.parser = None; self.loop_think, self.loop_text = C.Repeats(), C.Repeats(least=1024, copies=8)
        self.t = dict(submitted=time.time()); self.n = dict(steps=0, guessed=0, right=0, cached=0, set_aside=0); self.read_s = 0.0


class Scheduler:
    def __init__(self, engine, tokenizer=None, speculator=None, grammars=None, parallel=8, max_waiting=64, busy_piece=512, snapshots=256, snapshot_bytes=2 << 30, share=.5, guess_chats=1):
        """share: while prompts wait, the writing chats get this part of the time that the last piece of a prompt took. guess_chats: with more writing chats than this nothing is guessed"""
        self.share, self.guess_chats = share, guess_chats; self.e, self.tok, self.spec, self.grammars, self.parallel, self.max_waiting, self.busy_piece = engine, tokenizer, speculator or NoSpeculator(), grammars, min(parallel, WIDTH), max_waiting, busy_piece
        self.cache = RadixCache(engine, snapshots, limit=snapshot_bytes); self.device = "cpu"; self.keep_states = self.spec.window + REWIND if self.spec.needs_hidden else 0; self.waiting, self.active = deque(), []; self.cv = threading.Condition(); self.jobs = deque(); self.pool = ThreadPoolExecutor(2, "mask"); self.stopping = False; self.healthy = True; self.brake = Brake(self.parallel)
        self.owed = 0.0; self.turn = 0; self.shown = {}; self.looked = 0.0; self.broken = None; self.blocked = False; self.on = True; self.bits = None; self.wrap = {k: tokenizer.encode(v) + [C.END] for k, v in (("wrap", WRAP), ("loop", LOOP))} if tokenizer else {}
        self.totals = dict(chats=0, finished=0, cancelled=0, failed=0, prompt_tokens=0, cached_tokens=0, new_tokens=0, steps=0, step_rows=0, guessed=0, right=0, set_aside=0, step_s=0.0, read_s=0.0, save_s=0.0, load_s=0.0)
        self.thread = threading.Thread(target=self._run, name="scheduler", daemon=True)

    # ---- called from other threads
    def start(self): self.thread.start(); return self
    def submit(self, chat):
        """-> False when too many are waiting already"""
        with self.cv:
            if self.stopping or len(self.waiting) >= self.max_waiting: return False
            self.waiting.append(chat); self.totals["chats"] += 1; self.cv.notify(); return True
    def cancel(self, chat):
        chat.cancelled = True
        with self.cv: self.cv.notify()
    def ask(self, f):
        """run f() in the scheduler's thread, between two steps -> result"""
        q = queue.SimpleQueue()
        with self.cv:
            if self.stopping: raise RuntimeError("the server is stopping")
            self.jobs.append((f, q)); self.cv.notify()
        ok, r = q.get(timeout=120)
        if not ok: raise r
        return r
    def close(self):
        with self.cv: self.stopping = True; self.cv.notify()
        self.thread.join(30); self.pool.shutdown(wait=False)
    def stats(self): return dict(self.totals, waiting=len(self.waiting), active=len(self.active), **self.shown)

    # ---- the loop
    def _look(self):
        """numbers of the engine and the cache for other threads, which may not touch either"""
        self.shown = {**{"cache_" + k: v for k, v in self.cache.stats().items()}, **{k: v for k, v in self.e.stats().items() if isinstance(v, (int, float)) and k not in self.totals}}; self.looked = time.monotonic()

    def _run(self):
        if torch.cuda.is_initialized(): torch.cuda.set_device(torch.cuda.current_device()); torch.cuda.synchronize()   # the driver calls in nv.py need PyTorch's context in this thread
        while True:
            if not self.active or time.monotonic() - self.looked > .5: self._look()
            with self.cv:
                while not (self.stopping or self.jobs or self.waiting or self.active): self.cv.wait()
                jobs = list(self.jobs); self.jobs.clear()
            if self.stopping: [q.put((False, RuntimeError("the server is stopping"))) for _, q in jobs]; break
            for f, q in jobs:
                try: q.put((True, f()))
                except Exception as x: q.put((False, x))
            try: self.tick(); self.healthy = True
            except Exception as x: traceback.print_exc(); self.healthy = False; self._reset(x)
        for c in [*self.active, *self.waiting]: self._end(c, error=RuntimeError("the server is stopping"))
        self.cache.clear()

    def _fail(self, c, x):
        """an error that belongs to one chat (its grammar, its guesses, its text): this chat ends, the others go on. If the engine itself is broken, its next call says so and _reset follows"""
        traceback.print_exception(x)
        if c.state != "done": self._end(c, error=x, keep=False)

    def _mute(self, c, x):
        """the guesser failed for this chat: its text is right all the same, so it goes on without guesses"""
        traceback.print_exception(x); c.mute = True
        try: self.spec.close(c.id)
        except Exception: traceback.print_exc()

    def _reset(self, x):
        """something unforeseen: every running chat ends with an error, all sequences are given back, the server goes on"""
        for c in list(self.active):
            try: self._end(c, error=x, keep=False)
            except Exception as y:                                                          # whatever else is broken: this thread lives on, and the client gets an answer
                traceback.print_exception(y)
                if c.state != "done": c.state = "done"; c.events.put(("error", x))
        for k in list(self.cache._snaps()): k.refs = 0
        try: self.cache.clear()
        except Exception: self.cache = RadixCache(self.e, self.cache.most, limit=self.cache.limit)
        self.broken = None                                                                  # dealt with; must not end chats that come later

    def tick(self):
        """one turn of the loop"""
        with self.cv: gone = [c for c in [*self.active, *self.waiting] if c.cancelled]
        for c in gone: self._end(c, "cancelled")
        self._admit(); [self._first(c) for c in list(self.active) if c.state == "held"]; reading = [c for c in self.active if c.state == "reading"]; writing = [c for c in self.active if c.state == "writing"]
        if writing and (not reading or self.owed > 0): t = time.perf_counter(); self._step(writing); self.owed -= max(time.perf_counter() - t, 1e-4)
        elif reading:
            c = min(reading, key=lambda c: (len(c.known) - c.read - c.passed * self.busy_piece, c.id)); t = time.perf_counter()
            for o in reading: o.passed += o is not c
            n = self._pieces(self._group(c, reading, bool(writing))); d = time.perf_counter() - t
            self.owed = 0.0 if not writing else 1e-6 if n <= SHORT else d * self.share      # after a short piece one step, so that several short prompts are read soon
        elif self.active:                                                                   # all wait for their grammars
            with self.cv: self.cv.wait(.002)
        if self.broken: x, self.broken = self.broken, None; raise x                         # a sequence could not be freed: _reset

    # ---- memory
    def _expected(self, c): return self.e.cost(min(self.e.max_ctx, len(c.known) + min(c.max_tokens - c.made, 2048)), c.kv)

    def _admit(self):
        while self.waiting and len(self.active) < self.parallel and not self.blocked:        # blocked: no room; try again when a chat has ended
            c = self.waiting[0]; others = sum(max(0, self._expected(o) - self.e.cost(o.read, o.kv)) for o in self.active); s, n, node = None, 0, None
            try:
                t = time.perf_counter(); s, n, node = self.cache.find(c.known, c.kv); self.totals["load_s"] += time.perf_counter() - t      # first, so that the snapshot it needs is not dropped for it
                if s is None: s = self.e.new(c.kv)
                fits = lambda: self._expected(c) - self.e.cost(n, c.kv) + others <= self.e.stats()["kv_limit"] - self.e.stats()["kv_used"]
                while not fits() and self.cache.drop(): pass
                ok = fits() or not self.active
            except EngineFull:
                if self.cache.drop(): continue
                if not self.active: self._end(c, error=C.BadRequest("not enough GPU memory for this chat")); continue
                ok = False
            except Exception as x:                                                          # not a lack of room: this chat ends with the error, or it would be tried again for ever. The running chats go on; if the engine is broken, their next step says so
                c.seq, c.node = s, node; self._fail(c, x)
                if self.active: continue
                raise
            if not ok:
                if s is not None: self.e.free(s); self.cache.release(node)
                self.blocked = True; return
            self.waiting.popleft(); c.seq, c.read, c.node = s, n, node; c.high = node.high if node else 0; c.state = "reading"; c.passed = 0; c.tail = Tail(self.keep_states, self.cache.known(node, n)) if self.keep_states else None
            if not c.made: c.n["cached"] = n; self.totals["prompt_tokens"] += len(c.prompt); self.totals["cached_tokens"] += n
            c.t.setdefault("started", time.time()); self.active.append(c)

    def _make_room(self, c):
        """the engine is full: drop a snapshot, or set the youngest chat aside, or give up on c"""
        if self.cache.drop(): return
        y = max(self.active, key=lambda c: c.id)
        if len(self.active) == 1: self._end(c, error=C.BadRequest("not enough GPU memory for a chat of this length")); return
        try: self.spec.close(y.id)
        except Exception: traceback.print_exc()
        self.e.free(y.seq); self.cache.release(y.node); y.seq = y.node = None; y.read = y.high = 0; y.opened = False; y.tail = y.held = None; y.state = "waiting"; y.n["set_aside"] += 1; self.totals["set_aside"] += 1
        self.active.remove(y); self.waiting.appendleft(y); self.blocked = True

    # ---- reading prompts
    def _cut(self, c, busy):
        """-> (where its next piece ends, end of the system text if a snapshot is kept there). Depends on nothing but this chat, busy and the snapshots"""
        shared, cuts = 0, [len(c.known)]                                                     # every cut costs a launch: only where a snapshot can be kept
        if self.cache.most:
            shared = C.shared_end(c.prompt) if not c.bare else 0; shared = shared if shared > c.read and self.cache.worth(c.prompt[:shared]) else 0; cuts += [(c.read // PIECE + 1) * PIECE] + [n for n in (shared, len(c.prompt)) if n > c.read]
        return min(min(cuts), c.read + (self.busy_piece if busy else PIECE)), shared

    def _group(self, c, reading, busy):
        """c and the other prompts whose next pieces fit into the same launch: [(chat, end, shared)]. Pieces of up to WIDTH tokens use the graphs of the steps, those above e.piece take several launches: both stay alone, so that a prompt is read in the same launches whoever is beside it"""
        g = [(c, *self._cut(c, busy))]; most = getattr(self.e, "mixed", ()); room = most[-1] if most else 0; rows = lambda o, n: -(-(n - o.read) // 32) * 32 if WIDTH < n - o.read <= self.e.piece else 1 << 30
        room -= rows(*g[0][:2])
        for o in sorted(reading, key=lambda o: (len(o.known) - o.read - o.passed * self.busy_piece, o.id)) if room >= 32 else ():
            if o is c or len(g) == WIDTH or room < 32 or len(o.known) - o.read > self.e.piece: continue      # a long prompt goes on by itself
            n, shared = self._cut(o, busy)
            if rows(o, n) <= room: g.append((o, n, shared)); room -= rows(o, n)
        return g

    def _pieces(self, g):
        """reads one piece of every chat of the group in one launch -> tokens read"""
        t = time.perf_counter(); I = [(c.seq, c.known[c.read:n]) for c, n, _ in g]; hidden = any(c.tail for c, *_ in g)
        try:
            if len(g) == 1: x = self.e.prefill(*I[0], hidden=True) if hidden else self.e.prefill(*I[0]); x = (x[0][None], [x[1]]) if hidden else x[None]
            else: x = self.e.prefill_many(I, hidden=True) if hidden else self.e.prefill_many(I)
        except (EngineFull, torch.cuda.OutOfMemoryError):
            for c, *_ in g[:]:
                if self.e.length(c.seq) != c.read: self._fail(c, RuntimeError("memory ran out in the middle of reading")); g = [y for y in g if y[0] is not c]      # some of the tokens are read, their hidden states are lost: never feed them twice
            if len(g) > 1: return self._pieces(g[:1])                                        # the first one alone needs less
            if g and g[0][0].state == "reading": self._make_room(g[0][0])
            return 0
        x, H = x if hidden else (x, None); self.device = x.device; float(x[0, 0]); d = time.perf_counter() - t; self.totals["read_s"] += d; k = 0      # wait for the GPU, so that the time is true
        for i, (c, n, shared) in enumerate(g):
            if H and c.tail: c.tail.add(H[i]); H[i] = None
            c.read_s += d; k += n - c.read; c.read = n; c.high = max(c.high, n); self._after(c, n, shared, x[i])
        return k

    def _after(self, c, n, shared, x):
        kind = "system" if n == shared or (n == len(c.known) and not c.max_tokens) else "turn" if n == len(c.prompt) else "piece" if n % PIECE == 0 else None
        last = n == len(c.known) and c.max_tokens > 0
        if kind and not last: self._snapshot(c, kind)
        if n < len(c.known): return
        if not c.max_tokens: return self._end(c, "length")
        c.state = "held"; c.held = x, kind, time.monotonic(); self._first(c)
        if c.state == "held" and c.tail: c.tail.cpu()                                         # its grammar is not ready: up to 37 MiB of hidden states do not wait on the card

    def _first(self, c):
        """the prompt is read: draw the first token as soon as the grammar is ready; until then the others go on"""
        if c.future and not c.guide:
            if not c.future.done() and time.monotonic() - c.held[2] < 60: return
            try: c.guide = c.future.result(timeout=0).copy()
            except Exception as x: return self._end(c, error=x if isinstance(x, C.BadRequest) else C.BadRequest("the grammar took too long to prepare"))
        (x, kind, _), c.held = c.held, None; c.state = "writing"
        try: m = self._masks(c, ()); self._commit(c, (), self._draw(x[None], [(c, 1)], [m] if m is not None else None, [()]))
        except Exception as x: return self._fail(c, x)
        if kind and c.seq is not None: self._snapshot(c, kind)                              # the first token is out already, and not fed yet: the engine's state is still that of the prompt

    def _snapshot(self, c, kind):
        """a snapshot only saves time later: if it fails, the chat goes on"""
        t = time.perf_counter()
        try: self.cache.snapshot(c.known[:c.read], c.seq, c.high, kind, c.tail.cpu if c.tail else None)
        except Exception: traceback.print_exc()
        self.totals["save_s"] += time.perf_counter() - t

    # ---- writing
    def _catch(self, c):
        """before a guess: the guesser learns what it missed. A chat that was never opened: its whole text. Else the tokens written while nothing was guessed, in one call, so that its record of right guesses lives on"""
        if c.mute or c.opened and c.told > c.read: return
        try:
            if not c.opened: c.opened = True; self.spec.open(c.id, c.known[:c.read], c.tail.last(self.spec.window, self.device) if c.tail else None); self.spec.accept(c.id, c.known[c.read:c.read + 1], 0, 0)
            else:
                new = c.known[c.told:c.read + 1]; h = c.tail.last(min(len(new), self.spec.window), self.device) if c.tail else None; old = len(new) - len(h) if h is not None else 0      # row 0: the state of the last token known before
                if old: self.spec.accept(c.id, new[:old], 0, 0)                              # so long ago that their states are gone
                self.spec.accept(c.id, new[old:], 0, 0, h)
            c.told = c.read + 1
            if c.tail: c.tail.move()
        except Exception as err: self._mute(c, err)

    def _guess(self, c, k, w):
        """at most k tokens that the grammar forces, else at most w guesses that it allows. The guesser knows the text up to the first token that is fed"""
        g = [int(t) for t in (c.guide.forced() if c.guide else [])[:k]]
        if not g and w > 0 and not c.mute:
            try: g = [int(t) for t in self.spec.propose(c.id, min(k, w), c.guide)[:min(k, w)]]
            except Exception as err: self._mute(c, err)
        return g[:c.guide.valid(g)] if c.guide and g else g

    def _again(self, plan, jobs):
        """memory ran out in this step: tokens that its first launches have read are taken back, like wrong guesses; then room is made and the next turn tries again"""
        for j in jobs: j and j.exception()
        for c, *_ in plan:
            if (n := self.e.length(c.seq)) != c.read: c.high = max(c.high, n); self.e.truncate(c.seq, c.read)
        self._make_room(plan[0][0])

    def _step(self, chats):
        self.turn += 1; k = self.turn % len(chats); chats = chats[k:] + chats[:k]; plan = []; room = WIDTH - len(chats); on = self.on = len(chats) <= self.guess_chats; w = self.spec.width(len(chats)) if on else 0
        if on: [self._catch(c) for c in chats]
        for i, c in enumerate(chats):                                                       # tokens that are certain, then guesses, shared out evenly
            fed = c.known[c.read:c.read + 1 + room]; room -= len(fed) - 1; g = []; whole = c.read + len(fed) == len(c.known)
            k = min(room // (len(chats) - i), c.max_tokens - c.made - 1, self.e.max_ctx - len(c.known) - 1)
            if whole and k > 0:
                try: g = self._guess(c, k, w if len(fed) == 1 else 0)
                except Exception as err: self._fail(c, err); continue
            room -= len(g); plan.append((c, fed, g, whole))
        if not plan: return
        jobs = [self.pool.submit(self._masks, c, g) if whole and (c.guide or c.no_thinking) else None for c, _, g, whole in plan]
        t = time.perf_counter(); any_guess = any(p[2] for p in plan); hidden = None
        try: x = self.e.step([(c.seq, fed + g) for c, fed, g, _ in plan], budget=self.spec.budget if any_guess else 0, hidden=self.spec.needs_hidden)
        except (EngineFull, torch.cuda.OutOfMemoryError): return self._again(plan, jobs)
        if self.spec.needs_hidden: x, hidden = x; hidden = hidden if on else hidden.half()      # nothing is guessed: they are only kept (class Tail), made fp16 once for all chats
        keep = []; at = 0; rows = []; bad = {}                                               # rows that are drawn from: the last certain token of every chat and its guesses
        for (c, fed, g, whole), j in zip(plan, jobs):
            n = len(fed) + len(g); rows.append(at)
            if j and (err := j.exception()): bad[c.id] = err
            elif whole: keep.append((c, 1 + len(g), at + len(fed) - 1, j.result() if j else None))
            at += n
        try:
            top = x.topk(self.spec.needs_top, -1).indices.int() if on and self.spec.needs_top else None
            out = self._draw(torch.cat([x[a:a + n] for _, n, a, _ in keep]), [(c, n) for c, n, _, _ in keep], [m for *_, m in keep], [g for c, _, g, whole in plan if whole and c.id not in bad]) if keep else []
        except torch.cuda.OutOfMemoryError: return self._again(plan, jobs)
        d = time.perf_counter() - t; T = self.totals; T["steps"] += 1; T["step_rows"] += at; T["step_s"] += d; o = 0
        for (c, fed, g, whole), a in zip(plan, rows):
            if c.id in bad: self._fail(c, bad[c.id]); continue
            c.n["steps"] += 1; n = c.read; c.read += len(fed); m = len(fed) + len(g); c.high = max(c.high, n + m); right = 0; h = None if hidden is None else hidden[a:a + m]
            if whole:
                got = out[o:o + 1 + len(g)]; o += 1 + len(g)
                try: right = self._commit(c, g, got, h, trim=True)
                except Exception as err: self._fail(c, err); continue
                c.n["guessed"] += len(g); c.n["right"] += right; T["guessed"] += len(g); T["right"] += right
            elif c.tail: c.tail.add(h, True)
            if on and c.state == "writing" and not c.mute:
                one = len(fed) == 1
                try: self.spec.accept(c.id, c.known[c.told:c.read + 1], len(g), right, None if h is None else h[:len(fed) + right], top[a:a + m] if one and top is not None else None, fed + g if one else None); c.told = c.read + 1
                except Exception as err: self._mute(c, err)

    def _masks(self, c, guesses):
        """-> uint32 [1 + guesses, words] or None (everything allowed)"""
        if not c.guide and not c.no_thinking: return None
        r = c.guide.rows(guesses)[0] if c.guide else np.full((1 + len(guesses), (self.e.vocab + 31) // 32), 0xFFFFFFFF, np.uint32)
        if len(r) != 1 + len(guesses): raise RuntimeError("grammar: guesses changed")
        if c.no_thinking: r[:, C.THINK >> 5] &= ~np.uint32(1 << (C.THINK & 31))
        return r

    def _draw(self, x, chats, masks, guesses):
        """x [rows, V]; chats [(chat, rows)] in order; masks: one entry a chat (None = free) or None; guesses: those of every chat, row i of a chat comes after its first i guesses"""
        x = self.brake(x[:, :self.e.vocab], [(c, g) for (c, _), g in zip(chats, guesses)], self.active)
        if masks and any(m is not None for m in masks):
            m = np.concatenate([m if m is not None else np.full((n, (self.e.vocab + 31) // 32), 0xFFFFFFFF, np.uint32) for m, (_, n) in zip(masks, chats)])
            if self.bits is None: self.bits = torch.arange(self.e.vocab, device=x.device)
            m = torch.from_numpy(m.view(np.int32)).to(x.device); x = x.masked_fill((m[:, self.bits >> 5] >> (self.bits & 31)) & 1 == 0, float("-inf"))
        return draw(x, [c.temperature for c, n in chats for _ in range(n)], [c.top_p for c, n in chats for _ in range(n)], [random_at(c.seed, c.made + i) if c.temperature > 0 else 0 for c, n in chats for i in range(n)])

    def _commit(self, c, guesses, drawn, hidden=None, trim=False):
        """take the drawn tokens as long as the guesses in front of them were right; -> number of right guesses that stay. Then rewind the engine past the wrong ones."""
        right, end = 0, None
        for i, t in enumerate(drawn):
            hit = i < len(guesses) and t == guesses[i]; before = len(c.known); end = self._take(c, t)
            right += hit and c.known[before:before + 1] == [t]                              # near the limit a token may be refused for a valid ending
            if end or not hit or len(c.known) != before + 1: break
        c.read += right
        if c.tail and hidden is not None and (self.cache.most or not self.on): c.tail.add(hidden[:len(hidden) - len(guesses) + right], True)      # for the snapshot at the end of the answer, and for a guesser that is switched off now
        if trim and right < len(guesses): self.e.truncate(c.seq, c.read)
        if end: self._end(c, end)
        return right

    def _take(self, c, t, forced=False):
        """one new token -> finish reason or None. May append more tokens (the end of the thinking)."""
        if not c.made: c.t["first"] = time.time()
        if self._fits(c, t): return "length"
        c.known.append(t); c.made += 1; self.totals["new_tokens"] += 1
        if c.guide and t not in C.STOPS: c.guide.consume([t])
        if c.bare: c.events.put(("token", t)); return "stop" if t in C.STOPS else "length" if self._full(c) else None
        if c.parser is None: c.parser = C.Parser(self.tok, C.start_kind(c.prompt))
        thinking = c.parser.where == "think"
        if self._show(c, c.parser.push(t)): return "stop"
        if t in C.STOPS: return "tool_calls" if c.calls else "stop"
        if self._full(c): return ("tool_calls" if c.calls else "stop") if c.guide and c.guide.complete() else "length"
        if forced: return None
        if thinking and c.parser.where == "think":
            c.thought += 1; n, soft = c.thought, c.budget - min(64, c.budget // 8) if c.budget else 0; why = None
            if d := c.loop_think.add(t): why = "loop"; c.stuck = dict(where="thinking", what=d)
            elif c.budget is not None and (n >= c.budget or n >= soft and re.search(r"[.!?\n]\s*$", self.tok.text([t]))): why = "wrap"
            if why:
                c.no_thinking = True
                for u in self.wrap[why]:
                    if e := self._take(c, u, True): return e
        elif c.parser.where == "text" and (d := c.loop_text.add(t)):
            c.stuck = dict(where="answer", what=d)
            if c.closes and (p := c.guide.closing(self._left(c))) and C.CALL not in p: self._finish_with(c, p)
            return "length"
        return None

    def _full(self, c): return self._left(c) <= 0

    def _left(self, c): return min(c.max_tokens - c.made, self.e.max_ctx - len(c.known))

    def _fits(self, c, t):
        """near the length limit, before token t is taken: can the answer still be finished after it? If not, the shortest valid ending known from before is written instead -> True when that happened"""
        left = self._left(c) - 1; old, c.plan = c.plan, None
        if not c.closes or t in C.STOPS or c.parser is None or c.parser.where in ("think", "call") or left > 256: return False
        c.guide.consume([t]); p = c.guide.closing(left); c.guide.rollback(1)
        if p is not None and len(p) <= left and C.CALL not in p: c.plan = p
        elif old is not None: self._finish_with(c, old); return True
        return False

    def _finish_with(self, c, plan):
        for t in plan: c.known.append(t); c.made += 1; self.totals["new_tokens"] += 1; self._show(c, c.parser.push(t))

    def _show(self, c, events):
        """parser events -> the chat's queue; -> True when a stop string was met"""
        for k, *v in events:
            if k == "text":
                s, hit = c.stop.push(v[0])
                if s: c.events.put(("text", s))
                if hit: return True
            elif k != "end":
                c.calls += k == "call"
                c.events.put((k, *v))
        return False

    # ---- the end
    def _end(self, c, reason=None, error=None, keep=True):
        with self.cv:
            for l in (self.active, self.waiting):
                if c in l: l.remove(c)
        self.blocked = False
        if c.seq is not None:
            try: self.spec.close(c.id)
            except Exception: traceback.print_exc()                                         # the guesser's trouble, not the chat's
            self.cache.release(c.node); c.node = None
            if keep and not error and c.state == "writing": self._snapshot(c, "turn")
            s, c.seq = c.seq, None; c.tail = c.held = None
            try: self.e.free(s)
            except Exception as x: self.broken = x if keep else None                         # after a failure of the engine its handles may be gone. Else: first tell the client; tick() then raises it
        c.state = "done"; now = time.time(); T = self.totals; T["failed" if error else "cancelled" if reason == "cancelled" else "finished"] += 1
        if error: c.events.put(("error", error))
        else: self._say_done(c, reason, now)

    def _say_done(self, c, reason, now):
        if c.parser and not c.stop.hit: self._show(c, c.parser.finish())
        if not c.stop.hit and (s := c.stop.flush()): c.events.put(("text", s))
        first = c.t.get("first", now); start = c.t.get("started", now)
        c.events.put(("done", dict(reason=reason, prompt_tokens=len(c.prompt), completion_tokens=c.made, cached_tokens=c.n["cached"], thinking_tokens=c.thought, stuck=c.stuck, queued_s=round(start - c.t["submitted"], 4), read_s=round(c.read_s, 4),
            first_token_s=round(first - c.t["submitted"], 4), write_s=round(now - first, 4), tokens_per_s=round((c.made - 1) / max(now - first, 1e-6), 1) if c.made > 1 else 0.0, steps=c.n["steps"], guessed=c.n["guessed"], right=c.n["right"], set_aside=c.n["set_aside"])))
