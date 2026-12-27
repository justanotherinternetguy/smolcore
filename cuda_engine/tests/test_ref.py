"""test_ref.py : is engine/ref.py the same model as the reference engine? Two runs, because both do not fit on the card together.
  python -m cuda_engine.tests.test_ref theirs   # reference engine as a running program: final states and logits of the golden texts, twice (alone, and packed together = its own noise) -> results/ncore_theirs.pt
  python -m cuda_engine.tests.test_ref ours     # ref.py on the same texts: top-1 agreement, KL, error of the final state; and ref.py against itself with every weight rounded to bf16 (our own noise floor)
  python -m cuda_engine.tests.test_ref floor P  # how far ref.py moves by itself on golden prompt P (0..3) when only rounding changes; saves the fp16 K, V run as results/ncore_golden/p{P}/kv16.pt, the yardstick of test_model.py
All on the GPU (gpu.sh 120)."""
import sys, time, torch
from cuda_engine.engine import loader as L
F = L.SIDE.parent / "ncore_theirs.pt"; ROWS = 128     # long texts: logits of the last 128 tokens
def compare(name, a, b, say=True):
    """a, b [n, V] logits on the GPU: KL(b || a) per token, share of equal best tokens"""
    p, q = torch.log_softmax(b.float(), -1), torch.log_softmax(a.float(), -1); kl = (p.exp() * (p - q)).sum(-1); same = (a.argmax(-1) == b.argmax(-1)).float().mean(); top = p.exp().amax(-1); flip = (a.argmax(-1) != b.argmax(-1)) & (top > .5)
    if say: print(f"  {name:46s} KL mean {float(kl.mean()):.2e} largest {float(kl.max()):.2e} | same best token {float(same):.2%} of {len(a)} | flips where the best had over 50 %: {int(flip.sum())}", flush=True)
    return float(kl.mean()), float(same)
def theirs():
    from fermion._neutrino2._gpu import _model as M; from cuda_engine.tests import golden
    m = M.Neutrino2ForgeModel.from_packed(L.SRC, device="cuda", memory_mode="compact").eval(); T = golden.texts(); out = []
    def run(docs): c = lambda f: torch.cat([f(k, x) for k, x in enumerate(docs)])[None].cuda(); h = m.forward_hidden(c(lambda k, x: torch.tensor(x)), position_ids=c(lambda k, x: torch.arange(len(x))), seq_idx=c(lambda k, x: torch.full((len(x),), k)))[0]; return h.split([len(x) for x in docs])
    with torch.no_grad():
        alone = [run([t])[0] for t in T]; together = run(T)
        for t, h, g in zip(T, alone, together): lg = lambda x: torch.cat([m.lm_logits(y).float() for y in x[-ROWS:].split(64)]); a = lg(h); print(len(t), "tokens, final state", h.dtype, f"differs by {float((g.float() - h.float()).norm() / h.float().norm()):.2e}"); n = compare("reference packed together against alone", lg(g), a); out.append(dict(ids=t, h=h.cpu(), logits=a.half().cpu(), noise=n[0])); del a
    torch.save(out, F); print("THEIRS-SAVED")
def ours():
    from cuda_engine.engine import ref
    raw = L.Raw(device="cuda"); ok = True; r = ref.Ref(raw, keep_gb=5.); T = torch.load(F, weights_only=True); H = []
    for t in T:
        r.reset(); t0 = time.time(); h = r.hidden(t["ids"]); H.append(h); th = t["h"].cuda().float(); print(len(t["ids"]), f"tokens in {time.time() - t0:.1f}s | final state differs by {float((h - th).norm() / th.norm()):.2e}"); k, _ = compare("ref.py against the reference engine", r.logits(h[-ROWS:]), t["logits"].cuda()); ok &= k < max(3 * t["noise"], 5e-3)   # the reference repeats itself only up to its own noise
    r.keep.clear(); r.kept = 0; e0, a0, v0 = raw.expert, raw.attn, raw.vocab_rows; raw.expert = lambda *a, **k: e0(*a, **k).bfloat16().float(); raw.attn = lambda *a, **k: a0(*a, **k).bfloat16().float(); raw.vocab_rows = lambda *a, **k: v0(*a, **k).bfloat16().float()
    for t, h in zip(T[:3], H): r.reset(); g = r.hidden(t["ids"]); print(len(t["ids"]), f"tokens, noise floor: final state differs by {float((g - h).norm() / h.norm()):.2e}"); compare("ref.py with bf16 weights against ref.py", r.logits(g), r.logits(h))
    return ok
def floor(p):
    """ref.py against the golden values (= ref.py on the CPU): other order of fp32 sums; K and V kept in fp16 as the engine keeps them; that and an error of 5e-5 in the experts' output, as fp16 sums have it"""
    from cuda_engine.engine import ref; from cuda_engine.tests import golden
    raw = L.Raw(device="cuda"); ids = golden.tokens(p).tolist(); want = golden.load(48, "logits", p).cuda(); attend, moe = ref.attend, ref.Ref.moe
    def kv16(q, k, v, *a): return attend(q, k.half().float(), v.half().float(), *a)
    def noisy(s, *a): y = moe(s, *a); return y + 5e-5 * y.square().mean(-1, keepdim=True).sqrt() * torch.randn_like(y)
    for name, f, g in (("ref.py on the GPU against on the CPU", attend, moe), ("the same with K, V in fp16", kv16, moe), ("the same with K, V in fp16, experts 5e-5", kv16, noisy)):
        ref.attend, ref.Ref.moe = f, g; torch.manual_seed(0); r = ref.Ref(raw, keep_gb=5.); e = []; y = r.run(ids, last=len(want), tap=lambda j, n, x: e.append((lambda g: 1 - float((x[-len(g):].sort(-1).values.cpu() == g.long().sort(-1).values).float().mean()))(golden.load(j, "moe_ids", p))) if n == "moe_ids" else None); compare(name, y, want); g = golden.load(48, "taps", p).cuda(); h = r.taps[-len(g):]; f is kv16 and ref.Ref.moe is moe and torch.save(dict(logits=y.cpu(), taps=h.cpu().clone()), golden.OUT / f"p{p}/kv16.pt"); print("      taps differ by", " ".join(f"{float(x):.1e}" for x in (h - g).norm(dim=(0, 2)) / g.norm(dim=(0, 2)))); print(f"      share of tokens' experts that differ {sum(e) / 48:.2e}, first in layer {next((j for j, x in enumerate(e) if x), None)}", flush=True); del r; torch.cuda.empty_cache()
if __name__ == "__main__":
    if sys.argv[1] == "theirs": theirs()
    elif sys.argv[1] == "floor": floor(int(sys.argv[2])); print("FLOOR-DONE")
    else: ok = ours(); print("REF-TEST-OK" if ok else "REF-TEST-FAILED"); sys.exit(not ok)
