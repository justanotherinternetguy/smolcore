"""test_widths.py : do the numbers of one token depend on how many tokens share its step? Guessing ahead is only exact if they do not (docs/AUDIT_FIXES.md, item 2).
  python -m cuda_engine.tests.test_widths parts    # which part: the same 16 tokens one by one, then in steps of m; before every part all its inputs are replaced by those of the run one by one, so a difference belongs to that part alone
  python -m cuda_engine.tests.test_widths          # the whole engine: torch.equal of all logits for steps of 2, 4, 8, 16 right tokens, of right tokens with wrong ones behind them, and of 1, 3, 7 and 15 more chats that share the step (the chat looked at first, then last)
Last line WIDTHS-TEST-OK, or WIDTHS-TEST-FAILED with exit code 1. On the GPU: PRIO=1 bash gpu.sh 120 '...'"""
import gc, sys, torch
from cuda_engine import nv
from cuda_engine.engine import model
from cuda_engine.tests import golden
N, P = 16, 200                                                              # tokens compared, tokens read before them
def buffers(e):
    d, m = e.dense, e.moe; b = {k: getattr(d, k) for k in "q k v rel sink gate att x moe E H6 H18 cur R final".split()}; b.update({f"H12.{i}": x for i, x in enumerate(d.H12)}, **{f"F.{i}": x for i, x in enumerate(d.F)}); return b
def parts(widths=(2, 4, 8, 16)):
    """part by part: rows whose bits differ between a step of m tokens and m steps of one"""
    e = model.load_engine(ctx=1024, chats=1, piece=512); s = e.new(); i = e._slot(s); T = golden.tokens(3).tolist(); B = buffers(e); S = {}; now = {}
    def look(part, j):
        """what the part that just ran may have written (after the embedding the other buffers still hold rows of an earlier step)"""
        if part == "moe": return dict(moe=B["moe"], ids=e.moe.ids[j], w=e.moe.w[j])
        if part == "head": return dict(final=B["final"], logits=e.dense.head.logits)
        return {k: B[k] for k in dict(embed="E", attend="att", mid="x R").get(part, "q k v rel sink gate" + " E cur" * (j > 0) + " H6" * (j > 5) + " H12.0 F.0" * (j > 17) + " H12.1 F.1" * (j > 29) + " H12.2 H18" * (j > 41)).split()}
    def hook(name, j):
        last, now["last"] = now.get("last"), (name, j); m, t = now["m"], now["t"]
        if last is None: return
        for k, x in look(*last).items():
            if m == 1: S.setdefault((*last, k), []).append(x[0].clone()); continue
            if (*last, k) not in S: continue
            want = torch.stack(S[(*last, k)][t:t + m]); a = x[:m]; bad = (a != want).flatten(1).any(1)
            if bool(bad.any()): z = now["out"].setdefault((last[0], k), [0, set(), 0.]); z[0] += int(bad.sum()); z[1].add(last[1]); z[2] = max(z[2], float((a.float() - want.float()).norm() / want.float().norm()))
            a.copy_(want)
    e.graph = lambda m, *a: type("X", (), dict(launch=lambda s: e.chain(nv.Direct(), m, stage=hook)))()
    old = e._run
    for m in (1, *widths):
        e.truncate(s, 0); e.graph, g = type(e).graph.__get__(e), e.graph; e.prefill(s, T[:P]); e.graph = g; now["out"] = {}
        for t in range(0, N, m): now.update(m=m, t=t, last=None); old([(i, T[P + t:P + t + m])], m, m)
        if m == 1: print(f"{N} tokens one by one: {sum(x.numel() * 4 for v in S.values() for x in v) >> 20} MiB of buffers kept", flush=True); continue
        print(f"steps of {m}:", "every part gives the same bits" if not now["out"] else "")
        for (part, k), (n, L, r) in now["out"].items(): print(f"   {part:7s} {k:7s} {n:4d} rows of {N * (48 if part != 'head' and part != 'embed' else 1)} differ | relative {r:.1e} | layers {sorted(L)[:12]}{' ...' if len(L) > 12 else ''}", flush=True)
def whole(n=128, widths=(2, 4, 8, 16)):
    """two engines after another: 8 places, as the server has by default, then 16, the most it takes. Everything is compared with the first engine's steps of one token, one chat alone"""
    T = golden.tokens(3).tolist(); X = T[P:P + n]; ok = True; a = None; alone = [("one by one again", dict(m=1))]
    full = lambda c: [(f"one by one, {c} more chats, {w} in the step", dict(m=1, others=c, last=w == "last")) for w in ("first", "last")]
    eight = alone + [(f"{m} right tokens a step", dict(m=m)) for m in widths] + [(f"1 right token, {w} wrong ones behind it", dict(m=1, wrong=w)) for w in (1, 3, 7, 15)] + [("one by one, 1 more chat in the step", dict(m=1, others=1)), ("one by one, 3 more chats in the step", dict(m=1, others=3))] + full(7) + [("2 a step, 7 more chats with 2 each", dict(m=2, others=7, each=2, last=True))]
    for places, cases in ((8, eight), (16, [("one by one, engine with 16 places", dict(m=1))] + full(15))):
        e = model.load_engine(ctx=2048, chats=places)
        def read(m, wrong=0, others=0, last=False, each=1):
            """the logits of the n tokens, read m at a time. others: chats of other lengths in the same step, `each` tokens a step; last: the chat that is looked at stands behind them"""
            s = e.new(); e.prefill(s, T[:P]); out = []; o = [e.new() for _ in range(others)]; [e.prefill(x, T[50 * k:50 * k + 90 + k]) for k, x in enumerate(o)]
            for i in range(0, n, m):
                c = e.length(s); me = [(s, X[i:i + m] + [(x * 7 + 13) % 150000 + 1000 for x in X[i:i + wrong]])]; them = [(x, [777 + k + 16 * q for q in range(each)]) for k, x in enumerate(o)]; y = e.step(them + me if last else me + them); out.append((y[-m - wrong:] if last else y)[:m].cpu()); e.truncate(s, c + m) if wrong else None
            [e.free(x) for x in (s, *o)]; return torch.cat(out)
        if a is None: a = read(1); two = a.topk(2, -1).values; gap = two[:, 0] - two[:, 1]
        for name, k in cases:
            b = read(**k); d = (a - b).abs().amax(-1); f = a.argmax(-1) != b.argmax(-1); same = torch.equal(a, b); ok &= same; p, q = torch.log_softmax(a.double(), -1), torch.log_softmax(b.double(), -1)
            print(f"{'ok  ' if same else 'FAIL'} {name:40s} bit-equal at {int((d == 0).sum())} of {n} places | largest logit difference {float(d.max()):.1e} | KL mean {float((p.exp() * (p - q)).sum(-1).mean()):.1e} | best token changed {int(f.sum())}" + (f", there the best two were {[round(float(x), 4) for x in gap[f]][:6]} apart" if f.any() else ""), flush=True)
        del e; gc.collect(); torch.cuda.empty_cache()
    return ok
if __name__ == "__main__":
    if sys.argv[1:2] == ["parts"]: parts(); print("WIDTHS-PARTS-DONE")
    else: ok = whole(); print("WIDTHS-TEST-OK" if ok else "WIDTHS-TEST-FAILED"); sys.exit(not ok)
