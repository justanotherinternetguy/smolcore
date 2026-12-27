"""test_snap.py : Model.save / load / drop on the real engine (audit items 9 and 10).  python -m cuda_engine.tests.test_snap [fp16 | compact | mixed] [places: only the first case]"""
import itertools, sys, time, statistics as st, torch
from cuda_engine import nv
from cuda_engine.engine import api, model
kv = sys.argv[1] if len(sys.argv) > 1 else "fp16"
if kv == "mixed":                                                                            # every kind of store that compact can use (LoopVQ, 2 and 1.5 bits, int8 ring), proposed by the owner of kv for tests only: its quality was never measured, it is not "compact"
    c, t = lambda g, p: dict(vq=g, p=p, k=(4, 1), v=(4, 1)), dict(k=2, v=1.5); kv = "compact"; model.MODE["compact"] = [t, c(0, 0), c(1, 0), c(0, 1), c(1, 1), c(0, 2), c(1, 2), t]
BAD = []; hw = lambda k: int(next(l.split()[1] for l in open("/proc/self/status") if l.startswith(k))) / 1024
def check(n, ok, note=""): print(("ok   " if ok else "FAIL ") + n + f"   {note}", flush=True); ok or BAD.append(n)
def ms(f, sync=True): nv.sync(); t = time.perf_counter(); r = f(); a = time.perf_counter() - t; nv.sync(); return r, a * 1e3, (time.perf_counter() - t) * 1e3
t = time.time(); e = model.load_engine(ctx=16384, kv=kv, chats=4, piece=512); print("load", round(time.time() - t, 1), "s; card MiB after loading", torch.cuda.memory_allocated() >> 20, "; stats", {k: v for k, v in e.stats().items() if k != "memory"})
import json; from cuda_engine.engine import chat as C; T = C.Tokenizer(C.find_files()); W = T.encode(" ".join(json.loads(l)["question"] + " " + json.loads(l)["answer"] for l in itertools.islice(open("data/gsm8k_train.jsonl"), 300))[:80000])
def go(h, x, n):
    out, L = [], []
    for _ in range(n): t = int(x.argmax()); out.append(t); x = e.step([(h, [t])])[0]; L.append(x.clone())
    return out, torch.stack(L)
def read(h, t):
    for a in range(0, len(t), 2048): x = e.prefill(h, t[a:a + 2048])
    return x
def others(seed):
    """other chats use every place on the card, more than 40 tokens each, and leave -> the places they had"""
    H = [e.new() for _ in range(4)]; P = {e.slot[h] for h in H}; [go(h, read(h, W[6000 + 500 * (4 * seed + i):][:60 + 150 * i]), 40) for i, h in enumerate(H)]; [e.free(h) for h in H]; return P
for q, n in enumerate((60, 700, 3000)):                                                      # first the case that matters most: between save and load, other chats have used every place. A store that save() forgets then holds their values
    p = W[3 * n:4 * n + 1]; a = e.new(); read(a, p[:n]); b = e.save(a); ref = {}; f = e.fork(a, n - 16)
    for k, h in ((n - 16, f), (n, a)): ref[k] = go(h, e.step([(h, [p[k]])])[0], 32); e.free(h)
    for k in (n, n - 16):
        P = others(2 * q + (k < n)); empty = not e.slot; h = e.load(b, k); mine = e.slot[h]; got = go(h, e.step([(h, [p[k]])])[0], 32); e.free(h)
        check(f"{n} tokens saved, all 4 places used by other chats, loaded at {k}: the next 32 steps as if it had never left", empty and len(P) == 4 and mine in P and got[0] == ref[k][0] and torch.equal(got[1], ref[k][1]), f"place {mine}, greatest difference of a logit {float((got[1] - ref[k][1]).abs().max()):.2g}")
    e.drop(b)
if "places" in sys.argv: print("PLACES-OK (only this part was run)" if not BAD else f"FAILED {BAD}"); sys.exit(bool(BAD))
for n in (60, 700, 1030, 3000, 9000):
    p = W[n:2 * n] if 2 * n < len(W) else W[:n]; a = e.new(); x = read(a, p); size = e.saved_size(a); m0 = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats(); b, q1, w1 = ms(lambda: e.save(a)); up = torch.cuda.max_memory_allocated() - m0
    ref = go(a, x, 100); e.free(a); o = e.new(); y = read(o, W[5000:7100]); go(o, y, 40)                                   # the first place is used again by another chat
    h, q2, w2 = ms(lambda: e.load(b, n)); got = go(h, x, 100); same = ref[0] == got[0] and torch.equal(ref[1], got[1]); e.free(h)
    k = n - 9; h = e.load(b, k); z = [e.step([(h, [t])])[0] for t in p[k:]][-1]; f = e.load(b, n); u = go(f, x, 5); e.free(f); e.free(h); a2 = e.new(); x2 = read(a2, p); f2 = e.fork(a2, k); z2 = [e.step([(f2, [t])])[0] for t in p[k:]][-1]
    check(f"{n} tokens: loaded, 100 greedy tokens and logits as if it had never left the card", same); check(f"{n} tokens: rewound by 9 after loading = fork and rewind; loading twice", torch.equal(z, z2) and u[0] == ref[0][:5])
    c1 = e.new(); read(c1, p[:n - 1]); y1 = e.prefill(c1, p[n - 1:]); e.free(c1); c2 = e.load(b, n - 1); y2 = e.prefill(c2, p[n - 1:]); e.free(c2); c3 = e.fork(a2, n - 1); y3 = e.prefill(c3, p[n - 1:]); e.free(c3); d = lambda u: f"{float((u - x).abs().max()):.4f}"      # the last token read again, alone, as every resumed prompt does
    check(f"{n} tokens: resumed at the last token = the same without a snapshot (fork)", torch.equal(y2, y3)); print(f"     greatest difference of a logit from the prompt read in one go: resumed {d(y2)}; never saved, read afresh with the same cut {d(y1)}; best token {int(x.argmax())}, {int(y2.argmax())}, {int(y1.argmax())}")
    b2, q3, w3 = ms(lambda: e.save(a2)); e.drop(b2); e.free(a2); e.free(f2); e.free(o); e.drop(b); s = e.stats(); check(f"{n} tokens: everything given back", s["saved"] == s["saved_cpu"] == s["saved_card"] == 0 and not (e.kv.refs > 0).any() and not e.slot)
    print(f"     {size / 2**20:.0f} MiB of CPU memory (really allocated {b.cpu / 2**20:.0f}); save: call {q1:.1f} ms, done {w1:.1f} ms (memory used again: {q3:.1f} / {w3:.1f}); load: call {q2:.1f}, done {w2:.1f} ms; extra memory on the card while saving {up / 2**20:.1f} MiB")
for hid in (False, True, False, True):
    a = e.new(); nv.sync(); t = time.perf_counter(); [e.prefill(a, W[i:i + 2048], hidden=hid) for i in range(0, 8192, 2048)]; nv.sync(); print(f"     reading 8,192 tokens {'with' if hid else 'without'} hidden states: {8192 / (time.perf_counter() - t):.0f} tokens/s"); e.free(a)
a = e.new(); x = read(a, W[:3000]); b0 = e.save(a); c = e.new(); y = read(c, W[4000:4600]); plain, stall = [], []
for i in range(120):
    if i % 10 == 5: e.drop(b0); b0 = None
    nv.sync(); t = time.perf_counter()
    if i % 10 == 5: b0 = e.save(a)
    e.step([(c, [100 + i])])[0].argmax().item(); (stall if i % 10 == 5 else plain).append((time.perf_counter() - t) * 1e3)
print(f"     another chat's step: {st.median(plain):.2f} ms, with a save of 3,000 tokens in front {st.median(stall):.2f} ms (most {max(stall):.2f})"); f = e.new(); f2 = e.new()
def full():
    try: e.load(b0, 3000)
    except api.EngineFull: return True
check("no place free: load raises EngineFull", full() and len(e.slot) == 4); [e.free(h) for h in list(e.slot)]; e.drop(b0)
print("     host memory by PyTorch's own count, MiB:", {k: v >> 20 for k, v in torch.cuda.host_memory_stats().items() if k in ("allocated_bytes.current", "segment_bytes.current", "allocated_bytes.peak", "segment_bytes.peak", "reserved_bytes.current", "reserved_bytes.peak")} if hasattr(torch.cuda, "host_memory_stats") else "not offered", "; process", round(hw("VmRSS")), "MiB")
if hasattr(e, "warm"): m = torch.cuda.mem_get_info()[0]; print("warm:", e.warm(), "for 4 chats")
print("SNAP-TEST-OK" if not BAD else f"FAILED {BAD}"); sys.exit(bool(BAD))
