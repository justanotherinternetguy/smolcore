"""speculator.py : guess the next tokens cheaply, let the full model check them in one step. The text is exactly what the model would have written without guesses.

  load_speculator(engine, mode="exact", path=None) -> Spec      what the scheduler uses (api.Speculator)
  generate(engine, prompt, n, spec, ...)                        a loop for one chat, for tests and benchmarks
Parts
  SuffixTree, Recycler   csrc/suffix_tree.cpp through ctypes (built on first use with ziglang or g++)
  SuffixGuesser          copies what followed the same phrase before; where the tree is silent, the model's own last favourites (recycling)
  DraftGuesser           a neural helper (engine/draft_gpu.py: Neutrino-2-Draft or our own); Both = the tree when it promises more tokens per second, else the helper
  StepCost               the MEASURED time V(m) of a step with m tokens, and what a helper costs. Without a table nothing is guessed by a helper and the tree uses a cautious default
  Width                  turns promised into real probabilities (running counts of guesses that came true, also of guesses that were only thought of), then picks the width with the most tokens per second.
                         0 guesses is always a candidate, so by its own estimate guessing is never slower than not guessing
  draw, check, reject    exact checking. A fixed guess is right when it equals the token drawn from the model's distribution with the random number of that place: this IS rejection sampling for a fixed guess
                         (accepted with probability p(guess); otherwise the token follows p without the guess, renormalised) and gives the same text as without guesses for the same seed.
                         reject() is the general rule for guesses drawn from a helper's distribution q (Leviathan et al., arXiv:2211.17192)
  BudgetPick             the node of csrc/moe_spec_verify.cu for --spec moe-budget (inexact)"""
import ctypes as C, hashlib, inspect, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from .api import Speculator, WIDTH
HERE = Path(__file__).resolve().parent; SRC = HERE.parent / "csrc/suffix_tree.cpp"; LAB = HERE.parents[1]; COST = LAB / "results/ncore_stepcost.json"
A, B, DEPTH, MIN = 4.0, 1.25, 64, 3                                             # confidence of a copy: count / (all + A d^-B). Fitted on practice text: bench_phase3_spec.py fit


# ---------------------------------------------------------------- the C++ part
def _lib():
    b = SRC.with_name("libsuffix_tree.so")                                     # built by setup.py; otherwise built here, once per version of the source
    f = b if b.exists() and b.stat().st_mtime >= SRC.stat().st_mtime else Path(os.environ.get("NCORE_CACHE", Path.home() / ".cache/ncore")) / f"suffix_{hashlib.sha256(SRC.read_bytes()).hexdigest()[:16]}.so"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(f".{os.getpid()}.so"); o = ["-O3", "-std=c++17", "-shared", "-fPIC", "-o", str(t), str(SRC)]
        cc = [sys.executable, "-m", "ziglang", "c++"] if subprocess.run([sys.executable, "-c", "import ziglang"], capture_output=True).returncode == 0 else [shutil.which("g++") or "c++"]
        subprocess.run(cc + o, check=True); t.rename(f)
    L = C.CDLL(str(f)); P, I, F = C.c_void_p, C.c_int32, C.c_float; ip, fp = C.POINTER(I), C.POINTER(F)
    for n, r, a in (("st_new", P, [I, I]), ("st_free", None, [P]), ("st_append", None, [P, ip, I]), ("st_end", None, [P]), ("st_propose", I, [P, I, I, F, F, ip, fp, ip]), ("st_count", I, [P, ip, I]), ("st_bytes", C.c_int64, [P]),
                    ("rc_new", P, [I, I]), ("rc_free", None, [P]), ("rc_update", None, [P, ip, ip, I]), ("rc_chain", I, [P, I, I, ip])): g = getattr(L, n); g.restype, g.argtypes = r, a
    return L
_L = None
def lib():
    global _L
    if _L is None: _L = _lib()
    return _L
def _ia(x): return (C.c_int32 * len(x))(*x)


class SuffixTree:
    """append(tokens), end() closes a document, propose(k) -> (tokens, probability of each given the ones before, length of the matched phrase)"""
    def __init__(s, depth=DEPTH, reserve=8192): s.L = lib(); s.h = s.L.st_new(depth, reserve); s.o = (C.c_int32 * 64)(); s.p = (C.c_float * 64)(); s.m = C.c_int32()
    def append(s, t): s.L.st_append(s.h, _ia(t), len(t))
    def end(s): s.L.st_end(s.h)
    def propose(s, k, lo=MIN, a=None, b=None): n = s.L.st_propose(s.h, k, lo, A if a is None else a, B if b is None else b, s.o, s.p, C.byref(s.m)); return s.o[:n], s.p[:n], s.m.value
    def count(s, t): return s.L.st_count(s.h, _ia(t), len(t))
    def bytes(s): return s.L.st_bytes(s.h)
    def __del__(s):
        if getattr(s, "h", None): s.L.st_free(s.h); s.h = None


class Recycler:
    """update(tokens, top [m][k]): the k best followers the model named for each token; chain(last, k) follows the best one again and again"""
    def __init__(s, vocab=200058, k=8): s.L = lib(); s.k = k; s.h = s.L.rc_new(vocab, k); s.o = (C.c_int32 * 64)()
    def update(s, t, top): x = np.ascontiguousarray(top, dtype=np.int32); assert x.shape == (len(t), s.k); s.L.rc_update(s.h, _ia(t), x.ctypes.data_as(C.POINTER(C.c_int32)), len(t))
    def chain(s, last, k): n = s.L.rc_chain(s.h, last, k, s.o); return s.o[:n]
    def __del__(s):
        if getattr(s, "h", None): s.L.rc_free(s.h); s.h = None


# ---------------------------------------------------------------- what a step costs
class StepCost:
    """V[m] = milliseconds of Engine.step with m tokens, for the recorded widths; a step with m tokens runs the next larger width. Vb: the same with an expert budget. draft = (fixed ms, ms per guess) of a helper."""
    def __init__(s, V=None, Vb=None, draft=(0., 0.), measured=False): s.V = {int(k): float(v) for k, v in (V or {1: 1., 2: 1.35, 4: 1.9, 8: 2.9, 16: 4.9}).items()}; s.Vb = {int(k): float(v) for k, v in (Vb or {}).items()}; s.draft = tuple(draft); s.measured = measured; s._t = {}
    def table(s, budget=0):
        if budget not in s._t:
            T = s.Vb if budget and s.Vb else s.V; w = sorted(T); s._t[budget] = [0.] + [min(T[x] for x in w if x >= m) if m <= w[-1] else float("inf") for m in range(1, WIDTH + 1)]
        return s._t[budget]
    def pays(s):
        """is a step with an expert budget at least 1 % faster at every width from 2 to 8? Not measured = no"""
        w = [m for m in s.V if 2 <= m <= 8]; return bool(s.Vb) and all(s.Vb.get(m, float("inf")) < .99 * s.V[m] for m in w)
    def save(s, f=COST): Path(f).write_text(json.dumps(dict(V=s.V, Vb=s.Vb, draft=s.draft)))
    @classmethod
    def load(cls, f=COST): return cls(**json.loads(Path(f).read_text()), measured=True) if Path(f).exists() else cls()
    @classmethod
    def calibrate(cls, engine, budget=0, context=512, n=30, text=None):
        """times every width on the real engine, on a chat of `context` tokens; the logits are waited for, as in real use.
        text: tokens of ordinary text (context + 16 n or more). Without it random tokens are used; measured, they cost the same within 4 % (bench_phase3_spec experts)"""
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None); R = [{}, {}]; rg = random.Random(0); s = engine.new(); X = list(text or [rg.randrange(1000, 20000) for _ in range(context + 16 * n)]); assert len(X) >= context + 16 * n; engine.prefill(s, X[:context]); c = engine.length(s)
        for i, b in enumerate((0, budget) if budget else (0,)):
            for w in engine.widths:
                t = []
                for q in range(n): x = X[context + 16 * q:][:w]; sync(); a = time.perf_counter(); int(engine.step([(s, x)], budget=b if w > 1 else 0)[-1].argmax()); sync(); t.append(1e3 * (time.perf_counter() - a)); engine.truncate(s, c)
                R[i][w] = sorted(t[n // 5:])[len(t[n // 5:]) // 2]
        engine.free(s); return cls(R[0], R[1], measured=True)


class Width:
    """Real probability of a promised one (ten classes per kind of guess, old counts fade), and the best number of guesses."""
    FADE = .995
    def __init__(s, cost): s.cost = cost; s.n = {}; s.curve = {}
    def real(s, kind, p): h, n = s.n.get((kind, min(int(p * 10), 9)), (0., 0.)); return (h + 6 * p) / (n + 6)
    def saw(s, kind, probs, hits):
        """hits: for the guesses that were tested (up to and including the first wrong one) whether they came true"""
        for p, y in zip(probs, hits): k = (kind, min(int(p * 10), 9)); h, n = s.n.get(k, (0., 0.)); s.n[k] = (h * s.FADE + y, n * s.FADE + 1)
        for i, y in enumerate(hits): h, n = s.curve.get((kind, i), (0., 0.)); s.curve[kind, i] = (h * s.FADE + y, n * s.FADE + 1)
    def expect(s, kind, k, prior=.6):
        """chance of guess 1..k by its running record; a place with little record leans on the one before"""
        out = []
        for i in range(k): h, n = s.curve.get((kind, i), (0., 0.)); prior = (h + 4 * prior) / (n + 4); out.append(prior)
        return out
    def best(s, probs, chats=1, draft=(0., 0.), budget=0, made=0):
        """probs: chance of each guess if the ones before were right. -> (guesses, tokens per ms). chats - 1 others are taken to write one token each. draft: time of the helper; made: guesses it has made already, whose time is spent whatever is chosen"""
        plain, V = s.cost.table(0), s.cost.table(budget); o = min(chats, WIDTH) - 1; top = (0, (o + 1) / (plain[o + 1] + (draft[0] + draft[1] * made if made else 0))); c, e = 1., 1.
        for i, p in enumerate(probs[:WIDTH - 1 - o], 1):
            c *= p; e += c; r = (o + e) / (V[o + 1 + i] + draft[0] + draft[1] * max(i, made))
            if r > top[1]: top = (i, r)
        return top


# ---------------------------------------------------------------- guessers: begin(tokens, hidden), propose(k, width, chats, budget, guide) -> (tokens, probs, kind), feed(tokens, ...)
class SuffixGuesser:
    """k guesses at no GPU cost. docs: other texts that may be copied from (files, tool definitions, earlier turns that are not in the prompt)"""
    def __init__(s, vocab=200058, docs=(), recycle=1): s.t = SuffixTree(reserve=65536); s.r = Recycler(vocab, recycle) if recycle else None; s.last = -1; [(s.t.append(d), s.t.end()) for d in docs if len(d)]
    def begin(s, tokens, hidden=None, at=None): s.feed(tokens)
    def feed(s, tokens, hidden=None, at=None, fed=None, top=None):
        if s.r and top is not None and len(fed): s.r.update(fed, top.cpu().numpy() if torch.is_tensor(top) else top)
        elif s.r and len(tokens): x = np.full((len(tokens), s.r.k), -1, np.int32); x[:, 0] = tokens; s.r.update([s.last, *tokens[:-1]], x)      # in one call: token by token, a prompt of 130,000 tokens held every chat up for about a second
        if len(tokens): s.t.append(tokens); s.last = tokens[-1]
    def propose(s, k, width=None, chats=1, budget=0, guide=None):
        t, p, m = s.t.propose(k); s.match = m if t else 0
        if t: return t, p, "copy" if m > 6 else "short copy"
        t = s.r.chain(s.last, min(k, 4)) if s.r else []
        return t, [.4] * len(t), "recycled"


class DraftGuesser:
    """a neural helper. model: engine/draft_gpu.py (4-bit, recorded graphs) or drafters.py (PyTorch), with begin(tokens, hidden), feed(tokens, hidden), propose(k, guide) -> (tokens, probabilities)"""
    needs_hidden = True
    def __init__(s, model, every=64): s.m, s.every, s.idle = model, every, 0
    def begin(s, tokens, hidden=None, at=None): s.m.begin(tokens, hidden, at)
    def close(s): getattr(s.m, "close", int)()
    def feed(s, tokens, hidden=None, at=None, fed=None, top=None): s.m.feed(tokens, hidden, at)
    def propose(s, k, width=None, chats=1, budget=0, guide=None):
        """width: asks for as many guesses as its record makes worth their time, and one more to keep learning; if none are, only every 64th time"""
        if width:
            n = width.best(width.expect("helper", k), chats, width.cost.draft, budget)[0]
            if not n:
                s.idle += 1
                if s.idle < s.every: return [], [], "helper"
                n, s.idle = 3, 0
            if getattr(s.m, "one_by_one", False):                                              # goes on only while the next guesses are worth their time, given how sure it was of the ones made
                e = width.expect("helper", k); go = lambda p: width.best([width.real("helper", x) for x in p] + e[len(p):], chats, width.cost.draft, budget, len(p))[0] > len(p)
                t, p = s.m.propose(k, guide, go); return t, p, "helper"
            k = min(k, n + 1)
        t, p = s.m.propose(k, guide); return t, p, "helper"


class Both:
    """the helper guesses; the tree speaks only where text is being copied: a phrase of `least` tokens or more was seen before and its copy promises more tokens per second than the helper's running record.
    Shorter phrases promise too much: letting them speak cost 2 to 4 % on code and maths (bench_phase3_spec rules; 12 was chosen on practice answers of the tune part). The tree alone also serves while the helper does not pay"""
    needs_hidden = True
    def __init__(s, tree, helper, every=64, least=12, margin=1.): s.a, s.b, s.every, s.idle, s.least, s.margin = tree, helper, every, 0, least, margin
    def begin(s, tokens, hidden=None, at=None): s.a.begin(tokens); s.b.begin(tokens, hidden, at)
    def close(s): getattr(s.b, "close", int)()                                                                             # optional for a guesser, as in Spec.close
    def feed(s, *a, **k): s.a.feed(*a, **k); s.b.feed(*a, **k)
    def propose(s, k, width=None, chats=1, budget=0, guide=None):
        t, p, kind = s.a.propose(k); W = width
        if W is None: return (t, p, kind) if t else s.b.propose(k, guide=guide)
        ra = W.best([W.real(kind, x) for x in p], chats, budget=budget)[1]; rb = W.best(W.expect("helper", k), chats, W.cost.draft, budget)[1]; plain = W.best([], chats)[1]
        s.idle += 1
        if rb > plain and (rb * s.margin > ra or getattr(s.a, "match", 99) < s.least) or s.idle > s.every:
            if s.idle > s.every: s.b.idle = 10**9                                          # the look for its own sake
            s.idle = 0; g = s.b.propose(k, W, chats, budget, guide)
            if g[0]: return g
        return t, p, kind


# ---------------------------------------------------------------- what the scheduler calls
class Spec(Speculator):
    """api.Speculator. make() builds one guesser per chat. budget: value for Engine.step(budget=) whenever something is guessed (0 = exact)"""
    window = 1024               # states of the prompt that are worth passing to open()
    needs_top = 1               # the best token of every row, also after a wrong guess (recycling). More candidates only help guess trees, which Engine.step does not have
    def __init__(s, make, cost=None, budget=0, needs_hidden=False): s.make, s.cost, s.budget, s.needs_hidden = make, cost or StepCost(), budget, needs_hidden; s.c = {}; s.w = {}; s.r = {}; s.chats = 1; s.asked = 0; s.stat = dict(steps=0, tokens=0, guessed=0, right=0, cut=0)       # cut: guesses dropped because the grammar forbids them
    def open(s, key, tokens, hidden=None, read=None):
        """hidden [n, 4, 2304]: states of the last n of the first `read` tokens (None: of all tokens). The helper wants up to 1,024 of them"""
        g = s.c[key] = s.make(); s.w[key] = [Width(s.cost), None, len(tokens)]; g.begin(list(tokens), hidden, None if hidden is None else (len(tokens) if read is None else read) - len(hidden))      # entered first: if begin fails, close() gives the place back
    def close(s, key):
        g = s.c.pop(key, None); s.w.pop(key, None); s.r.pop(key, None)
        if hasattr(g, "close"): g.close()
    def width(s, chats): s.chats = max(1, chats); return max(0, WIDTH // s.chats - 1)
    def propose(s, key, k, guide=None):
        g, W = s.c[key], s.w[key][0]; k = min(k, WIDTH - 1)
        if k <= 0: s.w[key][1] = None; return []
        t, p, kind = g.propose(k, W, s.chats, s.budget, guide)
        if guide is not None and len(t): n = guide.valid(t); s.stat["cut"] += len(t) - n; t, p = t[:n], p[:n]
        s.asked = len(t); s.w[key][1] = (t, p, kind); n = W.best([W.real(kind, x) for x in p], s.chats, s.cost.draft if kind == "helper" else (0., 0.), s.budget, len(p) if kind == "helper" else 0)[0]; return list(t[:n])
    # ---- one plan for all chats of a step (the scheduler decides: Scheduler._together): start for every chat; then line / more as often as wanted; at the end take for EVERY chat, also with 0. In place of propose
    def start(s, key, k, guide=None):
        """at most k guesses for this chat. Where text is being copied the tree's guesses are there at once and cost nothing, else the helper stands ready and nothing is made yet"""
        g, W = s.c[key], s.w[key][0]; k = min(k, WIDTH - 1); r = s.r[key] = dict(k=max(0, k), t=[], p=[], kind="helper", more=None); s.w[key][1] = None
        if k <= 0: return
        tree, helper = (g.a, g.b) if isinstance(g, Both) else (g, None) if isinstance(g, SuffixGuesser) else (None, g); t, p, kind = tree.propose(k) if tree else ([], [], "")
        if t and helper:
            ra = W.best([W.real(kind, x) for x in p], s.chats)[1]; rb = W.best(W.expect("helper", k), s.chats, s.cost.draft)[1]
            if tree.match < g.least or ra <= rb: t = []                                      # as in Both: short phrases promise too much
        if t: n = guide.valid(t) if guide is not None else len(t); s.stat["cut"] += len(t) - n; r.update(t=list(t[:n]), p=list(p[:n]), kind=kind, k=n)
        elif helper: r["more"] = helper.m.guesses(k, guide)
        else: r["k"] = 0
    def line(s, key):
        """-> (chance of each guess if the ones before were right, how many of them are made already, ms for the first and for every further one that is not made)"""
        r, W = s.r[key], s.w[key][0]; n = len(r["t"]); f, d = s.cost.draft if r["more"] else (0., 0.); return [W.real(r["kind"], x) for x in r["p"]] + (W.expect("helper", r["k"])[n:] if r["more"] else []), n, (f + d, d)
    def more(s, key):
        """makes one more guess -> True; False: there is none (then line() ends with the made ones)"""
        r = s.r[key]; x = next(r["more"], None) if r["more"] and len(r["t"]) < r["k"] else None
        if x is None: r["more"] = None; return False
        r["t"].append(x[0]); r["p"].append(x[1]); return True
    def take(s, key, n):
        """-> the first n made guesses, for the step. The others teach too, once the text is known (accept)"""
        r = s.r.pop(key); s.asked = len(r["t"]); s.w[key][1] = (r["t"], r["p"], r["kind"]) if r["t"] else None; r["more"] = None; return r["t"][:n]
    one_pass = False            # can once() be called? Only with a helper that guesses one after the other
    def once(s, keys):
        """exactly one guess of the helper for each of these chats (at most 8, without a grammar), all in one pass (draft_gpu.py guess_all) -> [[token] or [] where it has none]. In place of propose, for the step that follows"""
        m = [getattr(s.c[k], "b", s.c[k]).m for k in keys]; got = m[0].h.guess_all(m); s.asked = 1
        for k, x in zip(keys, got): s.w[k][1] = ([x[0]], [x[1]], "helper") if x else None
        return [[x[0]] if x else [] for x in got]
    def accept(s, key, tokens, guessed, right, hidden=None, top=None, all_fed=None):
        W, last, told = s.w[key]; at = told - (len(all_fed) - guessed) if all_fed else None; s.w[key][2] += len(tokens)          # the first token of the step may be older than the newest one (tokens added by the grammar)
        if last and len(last[0]):                                                              # also learns from guesses that were not sent to the model: the text now shows whether they were right
            hits = []
            for a, b in zip(last[0], tokens):
                hits.append(a == b)
                if a != b: break
            W.saw(last[2], last[1], hits)
        s.w[key][1] = None; s.c[key].feed(list(tokens), hidden=hidden, at=at, fed=all_fed or [], top=top); s.stat["steps"] += 1; s.stat["tokens"] += len(tokens); s.stat["guessed"] += guessed; s.stat["right"] += right


def load_speculator(engine, mode="exact", path=None, budget=24, docs=(), cost=None, warm=0):
    """warm: chats of the helper to prepare now. mode exact | moe-budget. path: None = tree and recycling only; a Neutrino-2-Draft file or a checkpoint of train_drafter.py = that helper too"""
    assert mode in ("exact", "moe-budget"), mode; assert mode == "exact" or budget >= 8, "a token uses 8 experts: the budget must be 8 or more"; b = budget if mode == "moe-budget" else 0
    if cost is None: cost = StepCost.calibrate(engine, b, n=12) if hasattr(engine, "timings") else StepCost.load()          # a real engine is timed now (about 2 s): its speed depends on card, version and cache mode
    if b and not cost.pays(): print(f"moe-budget is experimental and not faster on this engine (ms a step, exact {cost.V}, at most {b} experts {cost.Vb}): the exact mode is used"); b = 0
    if not path: return Spec(lambda: SuffixGuesser(engine.vocab, docs), cost, b)
    from . import draft_gpu; D = draft_gpu.load(path, raw=getattr(engine, "raw", None)); cost.draft = D.measure()
    if warm: D.warm(warm)
    s = Spec(lambda: Both(SuffixGuesser(engine.vocab, docs), DraftGuesser(D.chat())), cost, b, needs_hidden=True); s.helper = D; s.one_pass = D.mode == "ar"; return s


# ---------------------------------------------------------------- exact checking
def warp(x, temp=1., top_k=0, top_p=1., min_p=0.):
    """logits [m, V] -> probabilities fp64 [m, V] after temperature, top-k, min-p, top-p"""
    x = x.double() / temp
    if top_k: x = x.masked_fill(x < x.topk(top_k, -1).values[:, -1:], float("-inf"))
    p = x.softmax(-1)
    if min_p: p = p * (p >= min_p * p.max(-1, keepdim=True).values)
    if top_p < 1: v, i = p.sort(-1, descending=True); v = v * (v.cumsum(-1) - v < top_p * v.sum(-1, keepdim=True)); p = torch.zeros_like(p).scatter(-1, i, v)
    return p / p.sum(-1, keepdim=True)
def place(seed, i): return random.Random(f"{seed}/{i}").random()                 # the random number of place i of a chat
def draw(p, u):
    """token of each row for the random numbers u [m]: inverse of the cumulative distribution"""
    c = p.cumsum(-1); u = torch.as_tensor(u, dtype=torch.float64, device=p.device)[:, None] * c[:, -1:]; i = torch.searchsorted(c, u, right=True).clamp_max(p.shape[-1] - 1)[:, 0]; return i
def check(guesses, drawn):
    """drawn[i] = the model's token after the text and the first i guesses -> number of right guesses; the new tokens are drawn[:right + 1]"""
    n = 0
    while n < len(guesses) and guesses[n] == drawn[n]: n += 1
    return n
def reject(p, q, x, rnd):
    """general rule for guesses x [n] drawn from q [n, V]; p [n + 1, V]; rnd() -> a random number. -> new tokens (right guesses, then one drawn from what is left of p)"""
    for i, t in enumerate(x):
        if rnd() * float(q[i, t]) >= float(p[i, t]): r = (p[i] - q[i]).clamp_min(0); return list(x[:i]) + [int(draw((r / r.sum())[None], [rnd()]))]
    return list(x) + [int(draw(p[len(x)][None], [rnd()]))]


def generate(engine, prompt, n, spec=None, temp=0., seed=0, stop=(200006,), kind=None, **kw):
    """one chat -> (tokens, dict(steps, guessed, right, seconds)). The same loop with and without guesses"""
    s = engine.new(); H = bool(spec and spec.needs_hidden); K = getattr(spec, "needs_top", 0) if spec else 0; prompt = list(prompt); x = None
    tell = H and "hidden" in inspect.signature(engine.prefill).parameters; states = []                                     # the states of the prompt, if this engine can give them
    for i in range(0, len(prompt), 2048):
        x = engine.prefill(s, prompt[i:i + 2048], **(dict(hidden=True) if tell else {}))
        if tell: x, z = x; states.append(z.clone())
    pick = (lambda l, at: l.argmax(-1).tolist()) if temp <= 0 else (lambda l, at: draw(warp(l, temp, **kw), [place(seed, at + j) for j in range(len(l))]).tolist())
    out = pick(x[None], 0); st = dict(steps=0, guessed=0, right=0)
    if spec: spec.open(0, prompt, torch.cat(states) if states else None); spec.accept(0, out, 0, 0)
    t0 = time.perf_counter()
    while len(out) < n and out[-1] not in stop:
        g = spec.propose(0, min(spec.width(1), n - len(out) - 1, engine.max_ctx - engine.length(s) - 1)) if spec else []; f = [out[-1]] + g; L = engine.length(s)
        r = engine.step([(s, f)], budget=spec.budget if g else 0, hidden=H) if spec else engine.step([(s, f)]); l, h = r if H else (r, None); y = pick(l, len(out)); a = check(g, y); new = y[:a + 1]
        new = new[:next((i + 1 for i, t in enumerate(new) if t in stop), len(new))]; engine.truncate(s, L + a + 1); out += new; st["steps"] += 1; st["guessed"] += len(g); st["right"] += a
        if spec: spec.accept(0, new, len(g), a, h[:a + 1] if H else None, top=l.topk(K, -1).indices.cpu().numpy() if K else None, all_fed=f)
    st["seconds"] = time.perf_counter() - t0; engine.free(s)
    if spec: spec.close(0)
    return out, st


class BudgetPick:
    """pick= for MoE.add: records csrc/moe_spec_verify.cu between router and experts. ctl: the engine's int32 block; [2] = budget, [6] = bit mask of exact tokens, [8] = bit mask of real tokens (not padding)"""
    def __init__(s, ctl): s.ctl = ctl; s.f = {}
    def __call__(s, g, j, sel, sig, ids, w, m):
        from .. import nv
        if m not in s.f: s.f[m] = nv.Module("csrc/moe_spec_verify.cu", D=dict(M=m)).fn("moe_spec_pick")
        g.add(s.f[m], (1, 1, 1), (128, 1, 1), [sel, sig, ids, w, s.ctl])
def pick_torch(sel, sig, ids, w, C, exact, live=None):
    """the same rule in PyTorch, for tests and for measuring its damage; any number of steps at once. sel, sig [.., m, 128]; ids, w [.., m, 8]; exact, live bool [.., m] (live: real tokens, not padding) -> ids, w, S bool [.., 128]"""
    ids = ids.long(); z = torch.zeros_like(sel); r = torch.ones_like(exact) if live is None else live; W = z.scatter(-1, ids, w) * r[..., None]; chosen = z.bool().scatter(-1, ids, True) & r[..., None]; exact = exact & r; top = ids.gather(-1, sel.gather(-1, ids).argmax(-1, keepdim=True)); e = exact[..., None]
    keep = ((chosen & e) | z.bool().scatter(-1, top, True) & r[..., None]).any(-2); seen = chosen.any(-2); score = W.sum(-2); key = torch.where(keep, 1e6 + score, torch.where(seen, score, -torch.ones_like(score)))
    r = key.sort(dim=-1, descending=True, stable=True).indices.argsort(-1); S = keep | (seen & (r < C)); T = S[..., None, :].expand_as(sel)
    i = sel.masked_fill(~T, -1e30).sort(dim=-1, descending=True, stable=True).indices[..., :8]; ok = T.gather(-1, i); v = sig.gather(-1, i) * ok; v = v / v.sum(-1, keepdim=True) * 8; i = torch.where(ok, i, i[..., :1]); return torch.where(e, ids, i), torch.where(e, w, v), S


# ---------------------------------------------------------------- shortlist for a helper's output layer (FR-Spec, arXiv:2502.14856)
def shortlist(counts, n, special=200000, vocab=200058):
    """counts int64 [vocab] of practice text -> ids int64 [n], rising: all special tokens (>= special), then the most frequent; ties and unseen tokens by rising id (low ids are the common ones in a merge-ordered vocabulary)"""
    c = counts.clone().double()[:vocab]; c[special:] = float("inf"); return c.sort(dim=0, descending=True, stable=True).indices[:n].sort().values
