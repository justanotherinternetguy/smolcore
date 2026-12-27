"""test_brake_long.py : the repetition brake in real chats that run far past its window. One visit of at most 60 s, from the folder that is to be used (compile its kernels first)
  ./nrun.sh "bash gpu.sh 60 'cd FOLDER && python -m cuda_engine.tests.test_brake_long'"        --fake: rehearsal with random logits on the processor; --fake --wrong: wrong versions, all of which it must notice
8 chats at once, temperature 0.6, penalty 1.05, window 256, no guesses. At EVERY step the logits of all rows are copied to the processor before and after the brake. The rule is worked out there anew from the whole text (a set of the last 256 tokens, numpy) and all numbers
must be the same bit for bit. At every 12th step the processor also draws the tokens itself. If time is left: the same with guesses, continued from the first 400 tokens of these chats, so that the window moves from the first step. Last line BRAKE-LONG-OK, or exit 1."""
import os, sys, time, numpy as np, torch
from pathlib import Path
from cuda_engine import nv, serve
from cuda_engine.engine import api, brake as BR, fake as FK, scheduler as S
from cuda_engine.tests.test_serve_real import DRAFT, W, user
T0 = time.time(); END = 56; P, TEMP, WIN, N, LEAST = 1.05, .6, 256, 600, 50; now = lambda: time.time() - T0
ASK = ["Write a long story about a lighthouse keeper who finds a map.", "Explain in detail how a refrigerator works, from the compressor to the thermostat.", "A train leaves at 9:40 and travels 312 km at 78 km/h, stops for 25 minutes and returns at 104 km/h. When is it back? Check your answer in two ways.", "Write a Python class for a priority queue with tests and explain every method.",
       "Compare the causes of the French and the Russian revolution at length.", "Plan a week of meals for four people with recipes.", "Prove that there are infinitely many primes, in three different ways.", "Describe the water cycle, then the carbon cycle, then compare them, in detail."]


class Watch:
    """stands in front of a scheduler's brake and checks every call"""
    def __init__(self, s):
        self.s, self.real, self.draw = s, s.brake, s._draw; self.steps = self.rows = self.bad = self.past = self.left = self.copy = self.guessed = self.drawn = self.wrong = 0; self.chat, self.first, self.ms, self.host, self.gaps, self.last = {}, None, 0., {}, [], 0.; s.brake, s._draw = self, self.drawing
    def cpu(self, x, k):
        if not x.is_cuda: return x.clone()
        if k not in self.host: self.host[k] = torch.empty(16, x.shape[1], pin_memory=True)
        return self.host[k][:len(x)].copy_(x)
    def __call__(self, x, chats, active):
        t = time.perf_counter(); self.gaps.append((t - self.last, self.steps)) if self.last else None; self.last = t; a = self.cpu(x, 0).numpy(); y = self.real(x, chats, active); b = self.cpu(y, 1).numpy(); q = 0; f = np.float32
        for c, g in chats:
            for i in range(1 + len(g)):
                text = c.known + list(g[:i]); last = set(text[-WIN:]); w = np.fromiter(last, np.int64); v = a[q, w]; a[q, w] = np.where(v > 0, v / f(P), v * f(P)); ok = np.array_equal(a[q].view(np.int32), b[q].view(np.int32)); self.bad += not ok; self.rows += 1; self.guessed += i > 0
                if not ok and self.first is None: self.first = f"chat {c.id}, {len(text)} tokens of text, {int((a[q].view(np.int32) != b[q].view(np.int32)).sum())} numbers differ"
                if len(text) > WIN:                                                            # the window has moved: is it more than "the whole text" and more than "marks"?
                    self.past += 1; self.left += len(last) < len(set(text)); self.copy += text[-WIN - 1] in last
                    if len(text) - len(c.prompt) > WIN: self.chat[c.id] = self.chat.get(c.id, 0) + 1
                q += 1
        self.steps += 1; self.after = a[:q]; self.ms += 1e3 * (time.perf_counter() - t); return y
    def drawing(self, x, chats, masks, guesses):
        out = self.draw(x, chats, masks, guesses)
        if self.steps % 12 == 0:
            j = 0
            for c, n in chats:
                for i in range(n):
                    p = np.exp((self.after[j].astype(np.float64) - self.after[j].max()) / c.temperature).cumsum(); k = int(np.searchsorted(p, p[-1] * S.random_at(c.seed, c.made + i), side="right")); self.drawn += 1; self.wrong += k != out[j]; j += 1
        return out
    def report(self, name, chats, tokens):
        few = [self.chat.get(c.id, 0) for c in chats]; ok = self.bad == 0 and self.wrong == 0 and self.drawn > 0 and self.left > 0 and self.copy > 0 and min(few) >= LEAST
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {self.rows - self.bad} of {self.rows} rows of logits as by the slow rule, bit for bit, in {self.steps} steps; {self.drawn - self.wrong} of {self.drawn} draws the same{'; first: ' + self.first if self.first else ''}\n     tokens written {tokens}\n     rows checked after the {WIN}th token of the answer, for each chat {few}\n"
              f"     {self.past} rows with more than {WIN} tokens of text: in {self.left} a word had left the window for good, in {self.copy} the token that had just left was still there as another copy; {self.guessed} rows behind guesses\n     {self.ms / max(1, self.steps):.1f} ms a step for this check; time from step to step: median {1e3 * sorted(self.gaps)[len(self.gaps) // 2][0]:.1f} ms, longest {', '.join(f'{1e3 * g:.0f} ms before step {i}' for g, i in sorted(self.gaps)[:-4:-1])}; now {now():.0f} s", flush=True); return ok


def run(e, tok, spec, prompts, n, seeds=0):
    s = S.Scheduler(e, tok, spec, None, 8, snapshots=0); w = Watch(s); C = [S.Chat(p, n, temperature=TEMP, seed=seeds + i, bare=True, penalty=P, window=WIN) for i, p in enumerate(prompts)]; [s.submit(c) for c in C]; s.start()
    for c in C:
        while (left := END - now()) > 0:
            try: x = c.events.get(timeout=left)
            except Exception: break
            if x[0] == "error": raise x[1]
            if x[0] == "done": break
    cut = now() >= END; [c.cancel() for c in C if cut and hasattr(c, "cancel")]; tokens = [len(c.known) - len(c.prompt) for c in C]; cut and print("     stopped by the clock", flush=True); t = dict(s.totals); cut or s.close(); return w, C, tokens, t, cut


def main(fake):
    if fake: e, tok = FK.FakeEngine(vocab=300, max_ctx=8192), None; Q = [[(7 * i + j) % 300 for j in range(20 + 9 * i)] for i in range(8)]
    else: a = serve.options(["--model", W, "--ctx", "8k", "--port", "0", "--spec", "off"]); web, s = serve.make(a); web.server_close(); e, tok = s.e, s.tok; print("engine", nv.ROOT, "start", s.started, f"{now():.0f} s", flush=True); Q = [tok.render([user(q)], effort="medium") for q in ASK]
    w, C, tokens, t, cut = run(e, tok, api.NoSpeculator(), Q, N); ok = w.report("8 chats, no guesses", C, tokens)
    if not cut and (fake or END - now() > 14):
        if fake: spec = FK_SPEC()
        else: from cuda_engine.engine import speculator; spec = speculator.load_speculator(e, mode="exact", path=DRAFT, warm=8); e.warm(); print(f"     helper loaded, {now():.0f} s", flush=True)
        w, C, tokens, t, cut = run(e, tok, spec, [c.known[:400] for c in C], 90, 50); few = min(w.chat.values(), default=0); w.chat = {c.id: 0 for c in C}; global LEAST; LEAST = 0; ok2 = w.report("8 chats with guesses", C, tokens) and w.guessed > 0; print(f"     {t['right']} of {t['guessed']} guesses right"); ok = ok and ok2
    else: print("NOT RUN, no time left: with guesses")
    return ok
def FK_SPEC():
    """guesses the last word again, and words from further back: some are refused, all go through the brake"""
    class Again(api.Speculator):
        def __init__(self): self.at = {}
        def open(self, key, tokens, hidden=None): self.at[key] = list(tokens)
        def propose(self, key, k, guide=None): return self.at[key][-40:][:min(k, 1)]
        def accept(self, key, tokens, guessed, right, hidden=None, top=None, all_fed=None): self.at[key] += tokens
        def close(self, key): self.at.pop(key, None)
    return Again()


def wrong():
    """every one of these must be noticed"""
    place, first, call = BR.Place, BR.first, BR.Brake.__call__; res = {}
    class Marks(BR.Place):
        def follow(self): lo = self.lo; q = super().follow(); return q | {t: False for t in self.c.known[lo:self.lo]}
    for name, do in dict(right=lambda: None, marks=lambda: setattr(BR, "Place", Marks), one_too_long=lambda: setattr(BR, "first", lambda c, n: max(0, n - WIN - 1)), whole_text=lambda: setattr(BR, "first", lambda c, n: 0), answer_only=lambda: setattr(BR, "first", lambda c, n: max(len(c.prompt), n - WIN)),
                         twice=lambda: setattr(BR.Brake, "__call__", lambda s, x, c, a: call(s, call(s, x, c, a), c, a))).items():
        global T0, LEAST; T0, LEAST = time.time(), 50; do(); res[name] = main(True); BR.Place, BR.first, BR.Brake.__call__ = place, first, call
    print("noticed:", {k: not v for k, v in res.items()}); return res.pop("right") and not any(res.values())


if __name__ == "__main__":
    torch.set_grad_enabled(False); ok = wrong() if "--wrong" in sys.argv else main("--fake" in sys.argv); print("BRAKE-LONG-OK" if ok else "FAILED", flush=True); os._exit(not ok)
