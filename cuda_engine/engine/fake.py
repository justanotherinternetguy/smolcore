"""fake.py : FakeEngine, a stand-in for the real model that needs no GPU and no weights. For tests of the scheduler, the cache, the server and the guessing.

The "model": the state of a sequence is a 64-bit number mixed from every token it has read, in order (so a lost, doubled or misplaced token changes everything after it).
Logits are pseudo-random numbers made from that state, about normal with spread 1. With reply=f, f(tokens) may name the token to write next; it gets +boost.
It enforces the limits of api.py (piece and width limits, rewinding at most 16 below the greatest length, context, memory) and raises on every misuse.
Like the real engine it reads a prompt in launches of 512 tokens and may split a step (here: one launch a chat). full_at = {numbers of launches, counted from 1} makes memory run out there: at the first launch of a call nothing
has changed, at a later one the tokens before it are already read. The real engine promises that this cannot happen (Model._reserve); the scheduler must not write wrong text if it does.
budget > 0 and loop_exit=True change the result a little, as in the real engine, so a test notices if they are on by mistake.

    e = FakeEngine(max_ctx=4096); s = e.new(); logits = e.prefill(s, [1, 2, 3]); logits = e.step([(s, [5, 6])])
    Script(reply_tokens) as reply: writes that text after any prompt, then the end token."""
import time
import numpy as np
import torch
from .api import Engine, EngineFull, PIECE, REWIND, WIDTH

M = (1 << 64) - 1
END = 200006


def mix(x):
    """splitmix64 finaliser (public domain, S. Vigna)"""
    x = (x + 0x9E3779B97F4A7C15) & M; x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M; x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M
    return x ^ (x >> 31)


def state(h, shape=(4, 2304)):
    """the made-up hidden state after the tokens that led to the number h"""
    return torch.from_numpy(np.random.Generator(np.random.PCG64(h)).standard_normal(shape, dtype=np.float32))


class Script:
    """reply function that writes `tokens` and then END. The place is found by comparing the end of the text with the start of the reply (longest match), so it survives forks and rewinds.
    pick(tokens) -> list or None: chooses among several scripts by looking at the text so far."""
    def __init__(self, tokens=None, pick=None): self.t, self.pick = list(tokens or []), pick

    def __call__(self, seen):
        r = self.pick(seen) if self.pick else self.t
        if r is None: return None
        r = list(r) + [END]
        for k in range(min(len(r) - 1, len(seen)), 0, -1):
            if seen[-1] == r[k - 1] and seen[-k:] == r[:k]: return r[k]
        return r[0]


class Blob:
    def __init__(self, q, cpu): self.q, self.cpu = q, cpu


class FakeEngine(Engine):
    def __init__(self, max_ctx=32768, vocab=200058, reply=None, boost=30.0, kv_limit=4 << 30, ring_bytes=40 << 20, token_bytes=8192, step_s=0.0, prefill_s=0.0, device="cpu", hidden_size=2304, full_at=()):
        self.max_ctx, self.vocab, self.reply, self.boost, self.kv_limit = max_ctx, vocab, reply, boost, kv_limit
        self.ring_bytes, self.token_bytes, self.step_s, self.prefill_s, self.device, self.hidden_size = ring_bytes, token_bytes, step_s, prefill_s, device, hidden_size
        self.seq = {}; self.blobs = set(); self.next = 0; self.log = []                                                    # seq: handle -> dict(t tokens, h state after each prefix, high)
        self.ids = np.arange(vocab, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15); self.steps = self.pre = self.launches = 0; self.full_at = set(full_at)

    # ---- memory: every sequence owns its rings; tokens shared by a fork are counted once per block owner, simply here: once per sequence
    def cost(self, n, kv="auto"): return self.ring_bytes + n * self.token_bytes // (4 if kv == "compact" else 1)
    def _used(self): return sum(self.cost(len(q["t"]), q["kv"]) for q in self.seq.values()) + sum(self.cost(len(b.q["t"]), b.q["kv"]) - self.ring_bytes for b in self.blobs)
    def _room(self, more):
        if self._used() + more > self.kv_limit: raise EngineFull(f"{more} bytes more than the limit of {self.kv_limit} allows")
    def _get(self, s):
        if s not in self.seq: raise ValueError(f"no sequence {s}")
        return self.seq[s]

    def new(self, kv="auto"):
        if kv not in ("auto", "compact", "fp16"): raise ValueError(f"kv {kv!r}")
        self._room(self.cost(0, kv)); s = self.next; self.next += 1; self.seq[s] = dict(t=[], h=[0], high=0, kv=kv); return s

    def free(self, s): self._get(s); del self.seq[s]
    def length(self, s): return len(self._get(s)["t"])

    def _rewind(self, q, n):
        if not isinstance(n, int) or n < 0 or n > len(q["t"]) or (n and n < q["high"] - REWIND): raise ValueError(f"cannot go back to {n}: length {len(q['t'])}, greatest length {q['high']}, at most {REWIND} back")

    def fork(self, s, n):
        q = self._get(s); self._rewind(q, n); self._room(self.cost(n, q["kv"])); f = self.next; self.next += 1
        self.seq[f] = dict(t=q["t"][:n], h=q["h"][:n + 1], high=q["high"] if n else 0, kv=q["kv"]); return f

    def saved_size(self, s): self._get(s); return self.ring_bytes
    def save(self, s): q = self._get(s); b = Blob(dict(q, t=list(q["t"]), h=list(q["h"])), self.ring_bytes); self._room(self.cost(len(q["t"]), q["kv"]) - self.ring_bytes); self.blobs.add(b); return b
    def load(self, b, n):
        if b not in self.blobs or n == 0: raise ValueError("no such blob, or nothing to load")
        self._rewind(b.q, n); self._room(self.cost(n, b.q["kv"])); f = self.next; self.next += 1; self.seq[f] = dict(b.q, t=b.q["t"][:n], h=b.q["h"][:n + 1]); return f
    def drop(self, b): self.blobs.remove(b)

    def truncate(self, s, n):
        q = self._get(s); self._rewind(q, n)
        if n == 0: q["high"] = 0
        del q["t"][n:]; del q["h"][n + 1:]

    def _check(self, q, tokens):
        if not tokens or any(not isinstance(t, int) or isinstance(t, bool) or not 0 <= t < self.vocab for t in tokens): raise ValueError("tokens must be whole numbers below the vocabulary size, at least one")
        if len(q["t"]) + len(tokens) > self.max_ctx: raise ValueError(f"context of {self.max_ctx} tokens is full")

    def _read(self, q, tokens, salt=0):
        self.launches += 1
        if self.launches in self.full_at: raise EngineFull(f"no memory at launch {self.launches}")
        for t in tokens: q["t"].append(t); q["h"].append(mix(q["h"][-1] ^ mix(t + 1) ^ salt))
        q["high"] = max(q["high"], len(q["t"]))

    def _logits(self, q, n, salt=0):
        x = self.ids ^ np.uint64(mix(q["h"][n] ^ salt)); x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9); x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB); x ^= x >> np.uint64(31)
        a = (x & np.uint64(0xFFFFFFFF)).astype(np.float32) / 2**32; b = (x >> np.uint64(32)).astype(np.float32) / 2**32; v = (a + b - 1) * 6**.5   # two uniforms: triangular, spread 1
        if self.reply is not None and (t := self.reply(q["t"][:n])) is not None: v[t] += self.boost
        return v

    def prefill(self, s, tokens, loop_exit=False, hidden=False, wide=0):
        q = self._get(s); tokens = list(tokens)
        if len(tokens) > PIECE: raise ValueError(f"at most {PIECE} tokens in one piece")
        self._check(q, tokens); self._room(len(tokens) * self.token_bytes // (4 if q["kv"] == "compact" else 1)); a = 0
        while a < len(tokens): k = next((x for x in (2048, 1024) if x <= min(len(tokens) - a, wide, self.wide)), 512); self._read(q, tokens[a:a + k], 1 if loop_exit else 0); a += k
        self.pre += len(tokens); self.log.append(("prefill", s, len(tokens)))
        if self.prefill_s: time.sleep(self.prefill_s * len(tokens))
        x = torch.from_numpy(self._logits(q, len(q["t"]))).to(self.device); return (x, torch.stack([state(h, (4, self.hidden_size)) for h in q["h"][-len(tokens):]]).to(self.device)) if hidden else x

    mixed = tuple(range(128, 641, 64))
    def prefill_many(self, items, hidden=False):
        items = [(s, list(t)) for s, t in items]; rows = sum(-(-len(t) // 32) * 32 for _, t in items)
        if not 1 <= len(items) <= WIDTH or len({s for s, _ in items}) != len(items) or any(not WIDTH < len(t) <= self.piece for _, t in items) or not self.mixed or rows > self.mixed[-1]: raise ValueError(f"{len(items)} pieces, {rows} rows")
        for s, t in items: self._check(self._get(s), t)
        self.launches += 1
        if self.launches in self.full_at: raise EngineFull(f"no memory at launch {self.launches}")
        self._room(sum(len(t) * self.token_bytes // (4 if self._get(s)["kv"] == "compact" else 1) for s, t in items)); X, H = [], []
        for s, t in items:
            q = self._get(s)
            for y in t: q["t"].append(y); q["h"].append(mix(q["h"][-1] ^ mix(y + 1)))
            q["high"] = max(q["high"], len(q["t"])); X.append(torch.from_numpy(self._logits(q, len(q["t"])))); hidden and H.append(torch.stack([state(h, (4, self.hidden_size)) for h in q["h"][-len(t):]]).to(self.device))
        self.pre += sum(len(t) for _, t in items); self.log.append(("many", tuple(s for s, _ in items), rows)); x = torch.stack(X).to(self.device); return (x, H) if hidden else x

    def step(self, items, mask=None, budget=0, hidden=False, draw=None, logits=True):
        items = [(s, list(t)) for s, t in items]; m = sum(len(t) for _, t in items)
        if not 1 <= m <= WIDTH: raise ValueError(f"{m} tokens in one step, allowed 1..{WIDTH}")
        if len({s for s, _ in items}) != len(items): raise ValueError("a sequence appears twice")
        for s, t in items: self._check(self._get(s), t)
        self._room(m * self.token_bytes); rows, hid = [], []
        for s, t in items:
            q = self.seq[s]; n = len(q["t"]); self._read(q, t)
            for i in range(n + 1, n + 1 + len(t)):
                v = self._logits(q, i)
                if budget: v = v + .05 * self._logits(q, i, budget)
                rows.append(v)
                if hidden: hid.append(state(q["h"][i], (4, self.hidden_size)))
        x = torch.from_numpy(np.stack(rows)).to(self.device)
        if mask is not None:
            k = torch.as_tensor(np.asarray(mask).astype(np.int64) if not torch.is_tensor(mask) else mask.to(torch.int64)).to(self.device)
            if tuple(k.shape) != (m, (self.vocab + 31) // 32): raise ValueError(f"mask {tuple(k.shape)}, needed {(m, (self.vocab + 31) // 32)}")
            i = torch.arange(self.vocab, device=self.device); x = x.masked_fill(((k[:, i >> 5] >> (i & 31)) & 1) == 0, float("-inf"))
        self.steps += 1; self.log.append(("step", tuple(s for s, _ in items), m, budget))
        if self.step_s: time.sleep(self.step_s)
        if draw is not None:
            from .scheduler import draw as pick
            if len(draw) != m: raise ValueError("draw: one entry for every token")
            t = pick(x, [T for T, _ in draw], [1.] * m, [0] * m, {i: k for i, (T, k) in enumerate(draw) if T > 0}); return x if logits else None, torch.stack(hid).to(self.device) if hidden else None, torch.tensor(t, dtype=torch.int32, device=self.device)
        return (x, torch.stack(hid).to(self.device)) if hidden else x

    def stats(self): return dict(kv_used=self._used(), kv_limit=self.kv_limit, launches=self.launches, steps=self.steps, prefill_tokens=self.pre, sequences=len(self.seq), saved=len(self.blobs))
