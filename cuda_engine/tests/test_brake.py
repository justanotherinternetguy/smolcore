"""test_brake.py : the repetition brake (engine/brake.py) on the card, with the real model and its helper. One visit of at most 60 s, the most important first; it says what it had no time for. --fake: a rehearsal without a card. The kernels must have been compiled for the installed engine
  MEM=9G ./nrun.sh "bash gpu.sh 60 'cd tmp/FOLDER && python -m cuda_engine.tests.test_brake [INSTALLED/cuda_engine]'"
1 csrc/brake.cu against the rule in PyTorch, bit for bit   2 off: the same text as the scheduler of the installed engine, on the same loaded model   3 penalty 1.05: the same text with and without guesses, temperature 0 and 0.6 (and, for comparison, the same with the brake off)
4 milliseconds: the brake alone, and whole steps of 8 chats with it on and off, turn about. What the brake does right by its definition is tested without a card: test_serve brake. Last line BRAKE-TEST-OK, or exit 1."""
import hashlib, importlib.util, json, sys, time, torch
from pathlib import Path
from types import SimpleNamespace as NS
from cuda_engine import nv, serve
from cuda_engine.engine import api, brake as BR, scheduler as S
from cuda_engine.tests.test_serve_real import DRAFT, W, user
BAD = []; T0 = time.time(); ROOT = Path(__file__).resolve().parents[1]
def check(name, ok, note=""): print(f"{'ok  ' if ok else 'FAIL'} {name}   {note}", flush=True); ok or BAD.append(name)
ASK = ["Write a short poem about the wind, with a refrain.", "Explain in five sentences why the sky is blue.", "Write a Python function that removes duplicates from a list and keeps the order.", "List ten animals and one fact about each."]


def kernel():
    torch.manual_seed(1); V = 200058; x = torch.randn(16, V, device="cuda") * 9; x[:, ::1001] = 0; x[:, 1::1003] = -0.; x[:, 2::1007] = -torch.inf; b = BR.Brake(8); p = [1.05, 1.3, 2., 1., 1.7, 1.01, 1.2, 1.5]
    C = [NS(penalty=p[i], scope=("all", "answer")[i % 2], window=[0, 256, 5000, 0, 1, 40, 0, 256][i], prompt=[1] * 9, known=torch.randint(0, V, (40 + 3000 * i,)).tolist() + [0, V - 1]) for i in range(8)]; F = torch.zeros(8, V, dtype=torch.bool)
    for i, c in enumerate(C): F[i, c.known[BR.first(c, len(c.known)):]] = True
    want = BR.rule(x[:8].clone(), F.cuda(), torch.tensor(p, device="cuda")[:, None]); y = b(x[:8].clone(), [(c, ()) for c in C], C); check("brake.cu against PyTorch, 8 chats, 40 to 21,000 tokens: bit-equal", torch.equal(y.view(torch.int32), want.view(torch.int32)) and not torch.equal(y, x[:8]))
    g = [c.known[-3] if i % 2 else 77 + i for i, c in enumerate(C)]; F = torch.zeros(16, V, dtype=torch.bool)
    for i, c in enumerate(C):
        for k in (0, 1): l = c.known + g[i:i + k]; F[2 * i + k, l[BR.first(c, len(l)):]] = True
    want = BR.rule(x, F.cuda(), torch.tensor(p, device="cuda").repeat_interleave(2)[:, None]); y = b(x.clone(), [(c, [t]) for c, t in zip(C, g)], C); check("the same with one guess for every chat", torch.equal(y.view(torch.int32), want.view(torch.int32)))
    check("off: the very same tensor comes back", all(b(x, [(NS(penalty=1.), ())] * 16, []) is x for _ in range(2)))
    for rows in (8, 16):
        def call(): [c.known.append(5) for c in C]; b(x[:rows], [(c, [7] * (rows // 8 - 1)) for c in C], C)
        busy = torch.randn(3000, 3000, device="cuda"); idle = nv.time_ms(call, 100); E = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(50)]
        for u, v in E: busy @ busy; u.record(); call(); v.record()                          # as in a step: queued while the card still works on something longer
        nv.sync(); ms = sorted(u.elapsed_time(v) for u, v in E)[25]; t = time.perf_counter(); [call() for _ in range(100)]; cpu = 10 * (time.perf_counter() - t); nv.sync(); check(f"the brake alone, 8 chats, {rows} rows: under 0.1 ms on the card", ms < .1, f"{ms:.4f} ms on the card when queued behind other work, {idle:.4f} when the card waits for the processor, {cpu:.4f} ms of the processor's time")


def installed(folder):
    """scheduler.py of another copy as a module of this package; every other file of the engine must be the same, so that only the scheduler differs"""
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); new = {"scheduler.py", "server.py", "brake.py", "brake.cu"}; f = [p for d in ("engine", "csrc") for p in (ROOT / d).glob("*") if p.suffix in (".py", ".cu", ".cuh", ".cpp")] + [ROOT / "nv.py"]
    differ = [p.name for p in f if p.name not in new and (not (q := folder / p.relative_to(ROOT)).exists() or sha(p) != sha(q))]; check("all other engine files are those of the installed engine", not differ, differ or f"{len(f) - len(new)} files")
    m = importlib.util.spec_from_file_location("cuda_engine.engine.scheduler_installed", folder / "engine/scheduler.py"); x = importlib.util.module_from_spec(m); sys.modules[m.name] = x; m.loader.exec_module(x); return x


def kernels_of(folder, note):
    """nv.compile finds its results by the folder's path too. The kernels of the installed engine are the same texts (installed() has checked it): take its results instead of compiling for minutes on the card. note: file that gets the list of all builds asked for"""
    real, seen, root = nv.compile, [], nv.ROOT
    def compile(src, defines=None, opts=(), name="k.cu", sm=None):
        seen.append([name, {k: str(v) for k, v in (defines or {}).items()}, list(opts)]); note.write_text(json.dumps(seen)); nv.ROOT = root if name == "brake.cu" else folder
        try: return real(src, defines, opts, name, sm)
        finally: nv.ROOT = root
    nv.compile = compile


def main(folder, fake=False):
    old = installed(folder); fake or (kernels_of(folder, Path("brake_builds.json")), kernel(), torch.cuda.empty_cache()); a = serve.options(["--fake", "--ctx", "8k", "--port", "0"] if fake else ["--model", W, "--drafter", DRAFT, "--ctx", "8k", "--port", "0"]); web, s = serve.make(a); print("start", s.started, f"{time.time() - T0:.0f} s", flush=True)
    e, spec, tok = s.e, s.spec, s.tok; web.server_close(); Q = [tok.render([user(q)], effort="low") for q in ASK]; X = {}; M = {1.: [], 1.05: []}
    def go(module, guess, together=False, n=80, **k):
        """-> texts, ms of every step, totals"""
        s = module.Scheduler(e, tok, spec if guess else api.NoSpeculator(), None, 8, snapshots=0); real, ms = s._step, []
        def step(c): t = time.perf_counter(); real(c); len(c) == (8 if together else 1) and ms.append(1e3 * (time.perf_counter() - t))
        s._step = step; s.start(); C = [module.Chat(q, n, seed=i, bare=True, **k) for i, q in enumerate(Q * 2 if together else Q)]
        for c in C:
            s.submit(c)
            if not together: end(c)
        together and [end(c) for c in C]; s.close(); return [c.known[len(c.prompt):] for c in C], ms, s.totals
    def end(c):
        while (x := c.events.get(timeout=50))[0] not in ("done", "error"): pass
        if x[0] == "error": raise x[1]
    def one(p, temp, guess):
        x, ms, t = go(S, guess, temperature=temp, penalty=p); X[p, temp, guess] = x
        print(f"     one chat, penalty {p}, temperature {temp}, {'with' if guess else 'without'} guesses: {t['new_tokens'] / max(t['step_s'], 1e-9):.1f} tokens/s, {t['new_tokens'] / max(t['steps'], 1):.2f} tokens a step, median step {sorted(ms)[len(ms) // 2]:.3f} ms, {t['right']} of {t['guessed']} guesses right   {time.time() - T0:.0f} s", flush=True)
    def same(p, temp):
        x, y = X[p, temp, True], X[p, temp, False]; n = sum(a == b for a, b in zip(x, y)); note = f"{n} of {len(Q)} texts" + "".join(f"; prompt {i} differs from token {next((j for j, (a, b) in enumerate(zip(x[i], y[i])) if a != b), -1)}" for i in range(len(Q)) if x[i] != y[i])
        if p == 1: print(f"     brake off, for comparison, temperature {temp}, with and without guesses: {note}", flush=True)
        else: check(f"penalty {p}, temperature {temp}: the same text with and without guesses", n == len(Q), note)
    def off(): A = go(old, True, temperature=0.)[0]; one(1., 0., True); B = X[1., 0., True]; check("off: the same text as the installed scheduler, 4 prompts, with guesses", A == B, f"{sum(map(len, B))} tokens")
    def on(): one(1.05, 0., True); one(1.05, 0., False); same(1.05, 0.); n = sum(a != b for a, b in zip(X[1., 0., True], X[1.05, 0., True])); fake or check("penalty 1.05 changes the text", n > 0, f"{n} of 4")
    def eight():
        for p in (1., 1.05, 1.05, 1.): M[p] += go(S, False, True, 40, temperature=0., penalty=p)[1]
        m = {p: sorted(v)[len(v) // 2] for p, v in M.items()}; check("8 chats: a step takes less than 0.1 ms more", fake or m[1.05] - m[1.] < .1, f"median {m[1.]:.3f} ms off, {m[1.05]:.3f} ms on, {len(M[1.])} and {len(M[1.05])} steps, no guesses; tokens/s of all 8 together {8e3 / m[1.]:.1f} and {8e3 / m[1.05]:.1f} from these medians")
    def both(): T = {p: go(S, True, True, 60, temperature=0., penalty=p)[2] for p in (1., 1.05)}; print("     8 chats with guesses, tokens/s of all together: " + ", ".join(f"penalty {p} {t['new_tokens'] / max(t['step_s'], 1e-9):.1f} ({t['right']} of {t['guessed']} guesses right)" for p, t in T.items()), flush=True)
    def warm(): one(1.05, .6, True); one(1.05, .6, False); same(1.05, .6)
    def ref(): one(1., 0., False); same(1., 0.)
    def ref6(): one(1., .6, True); one(1., .6, False); same(1., .6)
    for name, f in (("off", off), ("on", on), ("eight", eight), ("on, temperature 0.6", warm), ("off without guesses", ref), ("eight with guesses", both), ("off, temperature 0.6", ref6)):
        t = time.time(); left = 57 - (t - T0)
        if left < 5: print(f"NOT RUN, no time left: {name}", flush=True); continue
        f(); print(f"     [{name}: {time.time() - t:.1f} s, now {time.time() - T0:.0f} s]", flush=True)
    fake or print(f"largest memory {torch.cuda.max_memory_reserved() >> 20} MiB")


if __name__ == "__main__":
    torch.set_grad_enabled(False); A = [x for x in sys.argv[1:] if x != "--fake"]; main(Path(A[0]) if A else Path.home() / "lab/cuda_engine", "--fake" in sys.argv); print("BRAKE-TEST-OK" if not BAD else f"FAILED {len(BAD)}: {BAD}"); sys.exit(bool(BAD))
