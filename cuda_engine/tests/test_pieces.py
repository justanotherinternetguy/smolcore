"""test_pieces.py : bits of a prompt piece on the real engine (docs/PREFILL_MANY.md). On the card, at most 60 s, in the folder that holds cuda_engine:
  sizes    one prompt of n tokens, read in launches of every size that holds it, from the start and behind 300 tokens of history: logits, hidden states and the next 3 steps must be torch.equal
           to the smallest size. Printed for information, without a verdict: the same tokens cut in two, and up to 16 tokens with the graphs of the steps against a piece of 32
  many     the same prompt at up to 16 places of one launch, and mixes of 2 to 16 prompts in two orders, each against alone; needs Model.prefill_many
  prefix   the first n tokens of a prompt of 512 as a prompt of their own, alone and in a shared launch: every buffer the kernels write, the chosen experts and the final state must be torch.equal for every token
  cost     ms of a shared launch against one prompt with as many tokens: at most 5 % more
Last line PIECES-OK, or exit 1."""
import random, sys, time
import torch

BAD = []
def say(ok, name, note=""): print(("ok   " if ok else "FAIL ") + name + (f"   {note}" if note else ""), flush=True); ok or BAD.append(name)
def text(n, seed): r = random.Random(seed); return [r.randrange(1000, 150000) for _ in range(n)]
def differ(a, b): return [f"{k}: {int((x != y).sum())} of {x.numel()}, largest {float((x.float() - y.float()).abs().max()):.1e}" for k, x, y in zip(("logits", "hidden", "step 1", "step 2", "step 3"), a, b) if not torch.equal(x, y)]


def after(e, s, x, h):
    """what a sequence has become: logits, hidden states, and the logits of 3 more steps, which see the history and the convolution states"""
    out = [x.clone(), h.clone()]
    for t in (4242, 777, 31000): out.append(e.step([(s, [t])])[0].clone())
    e.free(s); return out


def sizes(e):
    real = e.sizes; S = [x for x in real() if x > 16]
    def read(t, m, past, cuts=()):
        s = e.new(); e.sizes = real
        if past: e.prefill(s, past)
        e.sizes = lambda: [m]; H = []
        for a, b in zip((0, *cuts), (*cuts, len(t))): x, h = e.prefill(s, t[a:b], hidden=True); H.append(h.clone())
        e.sizes = real; return after(e, s, x, torch.cat(H))
    for past in ([], text(300, 99)):
        for n in (17, 31, 50, 61, 98, 128, 155, 200, 250, 300, 350, 400, 470):
            t = text(n, n); M = [m for m in S if m >= n]; a = read(t, M[0], past); d = {m: x for m in M[1:] if (x := differ(a, read(t, m, past)))}
            say(not d, f"{n} tokens behind {len(past)}: the same bits in launches of {M}", d)
        t = text(155, 155); print("     for information: 155 tokens cut after 64:", differ(read(t, 256, past), read(t, 256, past, (64,))) or "same bits", flush=True)
        t = text(12, 12); print("     for information: 12 tokens as a step of 16 against a piece of 32:", differ(read(t, 16, past), read(t, 32, past)) or "same bits", flush=True)


def places(e):
    """the same prompt in several chats of one launch: its rows start at 0, 32, 64 ..., the bits must be those of reading it alone"""
    for n, copies in ((20, 16), (50, 10), (90, 6), (155, 4), (250, 2), (320, 2)):
        t = text(n, n); s = e.new(); a = after(e, s, *e.prefill(s, t, hidden=True)); S = [e.new() for _ in range(copies)]; x, H = e.prefill_many([(s, t) for s in S], hidden=True); x = x.clone(); H = [h.clone() for h in H]; run = -(-n // 32) * 32
        d = {f"row {i * run}": y for i, s in enumerate(S) if (y := differ(a, after(e, s, x[i], H[i])))}; say(not d, f"{n} tokens at {copies} places of one launch: the same bits as alone", d)


def many(e):
    places(e)
    r = random.Random(1); mixes = [[50, 44, 59, 49, 98, 50, 53, 43], [50, 51, 50, 43, 155, 52, 59, 53], [17, 32, 33, 64, 65], [300, 200], [512, 100], [90, 450, 33], [400, 17, 180], [17] * 16, [r.randint(17, 90) for _ in range(6)], [60, 64], [17, 60, 20, 50], [100, 120], [90, 33, 70, 100], [200, 40, 150]]      # the last five: launches of 128, 192, 256, 384 and 448 rows
    for k, L in enumerate(mixes):
        L = L[:e.chats]; T = [text(n, 100 * k + i) for i, n in enumerate(L)]; past = [text(300, 7 + i) if i % 3 == 2 else [] for i in range(len(L))]
        def start(i): s = e.new(); past[i] and e.prefill(s, past[i]); return s
        alone = []
        for i in range(len(L)): s = start(i); alone.append(after(e, s, *e.prefill(s, T[i], hidden=True)))
        for order in (list(range(len(L))), list(range(len(L)))[::-1]):
            S = {i: start(i) for i in order}; x, H = e.prefill_many([(S[i], T[i]) for i in order], hidden=True); x = x.clone(); H = [h.clone() for h in H]
            d = {L[i]: y for j, i in enumerate(order) if (y := differ(alone[i], after(e, S[i], x[j], H[j])))}
            say(not d, f"{len(L)} prompts of {[L[i] for i in order]} tokens in one launch: the same bits as alone", d)


def prefix(e):
    """a token in a prompt of n tokens against the same token in a prompt of 512 that begins with these n: what the kernels write for it, and the final state calculated with 512 rows both times. As taps gives the final state (as many rows as the prompt has tokens): for information"""
    from cuda_engine.engine import ref
    d, seen, taps = e.dense, [], e.taps; full = lambda t: torch.cat([t, t.new_zeros(512 - len(t), *t.shape[1:])])
    def watch(n, old=None, a=0):
        y = taps(n, old, a); z = slice(a, a + n); r = dict(E=d.E, F0=d.F[0], F1=d.F[1], H6=d.H6, H12=d.H12[2], H18=d.H18, R=d.R, moe=d.moe); r = {k: t[z].clone() for k, t in r.items()}
        h = full(r["R"]) + ref.conv(full(r["moe"]), old, e.fin[2]); r["final, 512 rows"] = (ref.rms(ref.residual(e.fin[0], torch.stack([full(r[k]) for k in ("E", "H6", "H12", "H18")], 1), h)) * e.fin[1])[:n]
        r.update({"experts": e.moe.ids[:, z].transpose(0, 1).clone(), "their weights": e.moe.w[:, z].transpose(0, 1).clone(), "taps": y[:, 3].clone()}); seen.append(r); return y
    e.taps = watch; t = text(512, 512)
    for past in ([], text(300, 99)):
        def read(n, beside):
            """beside: the prompt stands at row 64 of a shared launch, behind one of 40 tokens"""
            s = e.new(); past and e.prefill(s, past); seen.clear(); o = e.new() if beside else None; e.prefill_many([(o, text(40, 1)), (s, t[:n])], hidden=True) if beside else e.prefill(s, t[:n], hidden=True); [e.free(x) for x in (s, o) if x is not None]; assert len(seen) == 1 + beside; return seen[-1]
        whole = read(512, False)
        for n in (19, 32, 155, 256, 300, 350, 430, 496):
            for beside in (False, True):
                r = read(n, beside); bad = {k: int((r[k] != whole[k][:n]).flatten(1).any(1).sum()) for k in r}; info = bad.pop("taps"); where = "behind another prompt in one launch" if beside else "alone"
                say(not any(bad.values()), f"the first {n} of 512 tokens as a prompt of their own, {where}, behind {len(past)}: the same bits for every token", ({k: v for k, v in bad.items() if v} or "") if any(bad.values()) else f"for information, final state as taps gives it: other bits for {info} of {n}")
    e.taps = taps


def cost(e, runs=9):
    """limit of docs/PREFILL_MANY.md: a shared launch of m rows takes at most 5 % longer than one prompt of m tokens. The two take turns; middle of 9 runs. 640 rows have no single prompt to compare with: printed only"""
    def ms(items):
        S = [e.new() for _ in items]; torch.cuda.synchronize(); a = time.perf_counter(); x = e.prefill_many(list(zip(S, items)))[0] if len(items) > 1 else e.prefill(S[0], items[0]); int(x.reshape(-1, x.shape[-1])[0].argmax()); b = time.perf_counter(); [e.free(s) for s in S]; return 1e3 * (b - a)
    mid = lambda v: sorted(v)[len(v) // 2]
    for m, L in ((256, [64] * 4), (512, [64] * 8), (512, [32] * 16), (512, [256] * 2), (640, [80] * 6)):
        T = [text(n, i) for i, n in enumerate(L)]; one = [text(m, 5)]; ms(T); m <= 512 and ms(one); R = [(ms(T), ms(one) if m <= 512 else 0.) for _ in range(runs)]; a, b = mid([x for x, _ in R]), mid([y for _, y in R])
        if m <= 512: say(a <= 1.05 * b, f"time of {len(L)} prompts of {L[0]} tokens together, {m} rows: {a:.1f} ms, one prompt of {m}: {b:.1f} ms", f"x{a / b:.3f}")
        else: print(f"     time of {len(L)} prompts of {L[0]} tokens together, {m} rows: {a:.1f} ms", flush=True)


if __name__ == "__main__":
    t = time.time(); from cuda_engine import nv; from cuda_engine.engine import model; real = nv.compile; print(f"imports {time.time() - t:.1f} s", flush=True)
    def compile(src, defines=None, opts=(), name="k.cu", sm=None):
        a = time.time(); r = real(src, defines, opts, name, sm); time.time() - a > .5 and print(f"     compiled on the card's time: {name} {defines} {time.time() - a:.1f} s", flush=True); return r
    nv.compile = compile; e = model.load_engine(ctx=4096, kv="fp16", chats=16); print(f"loaded in {time.time() - t:.0f} s (weights and tables {e.n['load_seconds']} s); sizes {e.sizes()}, shared {e.mixed}", flush=True)
    [dict(sizes=sizes, many=many, prefix=prefix, cost=cost)[k](e) for k in sys.argv[1:]]; print(f"{time.time() - t:.0f} s"); print("PIECES-OK" if not BAD else f"FAILED {len(BAD)}"); sys.exit(bool(BAD))
