"""test_cut.py : a cut model through the doors a user takes: load_engine(cut=MASK.pt) and load_engine("FILE.ncut3"). released-4 failed at the first one with every mask, and no test had gone through it.
  cpu                        without a card. load_engine, loader, Model and MoE are the real ones; only the driver, dense and kv are stand-ins, and MoE builds layers 0 and 23 on the processor
  card MASK.pt [FILE.ncut3]  at most 60 s on the card: the whole engine with the mask, and with the packed file if one is given: logits of a prompt and 24 written tokens torch.equal, and not those of the uncut model
The server with such a file, started as a user would: test_serve_real door FILE. Needs the original weights file. Last line CUT-OK, or exit 1."""
import contextlib, gc, sys, tempfile, time, types
from pathlib import Path
from unittest import mock
import torch

BAD = []
def check(name, ok, note=""): print(("ok   " if ok else "FAIL ") + name + (f"   {note}" if note != "" else ""), flush=True); ok or BAD.append(name)


@contextlib.contextmanager
def no_card(layers=(0, 23)):
    """load_engine as it is, on a machine without a card"""
    from cuda_engine.tests.test_serve import real
    M, K, nv = real(); from cuda_engine.engine import dense, moe
    zeros, MoE = torch.zeros, moe.MoE; here = lambda *a, device=None, **k: zeros(*a, **k)
    class Module:
        def __init__(s, *a): pass
        def fn(s, name): return types.SimpleNamespace(h=None)
    stand = lambda *a, **k: types.SimpleNamespace(a=a, k=k)
    with mock.patch.object(torch, "zeros", here), mock.patch.object(torch.Tensor, "cuda", lambda s, *a: s), mock.patch.object(torch.cuda, "init", lambda: None), mock.patch.object(torch.cuda, "memory_allocated", lambda *a: 0), mock.patch.object(torch.cuda, "empty_cache", lambda: None), \
         mock.patch.object(torch.cuda, "get_device_properties", lambda *a: types.SimpleNamespace(multi_processor_count=46)), mock.patch.object(nv, "Module", Module), mock.patch.object(moe, "shared_bytes", lambda *a: 0), mock.patch.object(dense, "Dense", stand), mock.patch.object(K, "KV", stand), \
         mock.patch.object(moe, "MoE", lambda *a, **k: MoE(*a, dev="cpu", layers=list(layers), **k)): yield M


def random_mask():
    """a third of the experts emptied, a third with some units cut, the rest whole"""
    g = torch.Generator().manual_seed(5); k = torch.ones(24, 128, 1152, dtype=torch.bool); kind = torch.rand(24, 128, generator=g); k &= (torch.rand(24, 128, 1152, generator=g) < .6) | (kind[..., None] > .66); k[kind < .33] = False; return k


def flat(L): return [x for l in sorted(L) for key in sorted(L[l]) for x in (L[l][key] if isinstance(L[l][key], tuple) else (L[l][key],))]
def equal(a, b): a, b = flat(a), flat(b); return len(a) == len(b) and all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b))


def cpu():
    from cuda_engine import pack_cut
    from cuda_engine.engine import loader
    k = random_mask(); raw = loader.Raw()
    with no_card() as M, tempfile.TemporaryDirectory() as t:
        t = Path(t); torch.save(k, t / "mask.pt"); torch.save(dict(mask=k, levels=torch.zeros(24, 128, dtype=torch.uint8)), t / "dict.pt"); L = {}
        for name, a in (("no mask", {}), ("a file with a bare mask", dict(cut=str(t / "mask.pt"))), ("a file with mask and levels 0", dict(cut=t / "dict.pt"))):
            try: L[name] = M.load_engine(ctx=4096, chats=2, **a).moe.L; check(f"load_engine, {name}", True)
            except Exception as x: check(f"load_engine, {name}", False, repr(x))
        if len(L) == 3:
            whole, bare, full = L.values(); direct = M.Model(raw, ctx=4096, chats=2, cut=k).moe.L; check("both files give the tables of a mask handed over directly", equal(bare, direct) and equal(full, direct)); check("they are not those of the whole model", not equal(bare, whole))
            for l in (0, 23):
                n = k[l].sum(1); e = int(((n > 0) & (n < 1152)).nonzero()[0]); meta, _, _, live = bare[l]["gu"]; rows, at = int(meta[e, 1]) >> 8, int(meta[e, 3]); u = live[at:at + 8 * rows].int(); u = u[u < 65535]
                check(f"layer {l}: emptied experts can not be chosen and take no room, the others keep their bias", torch.equal(bare[l]["bias"][n > 0], whole[l]["bias"][n > 0]) and bool((bare[l]["bias"][n == 0] < -1e5).all()) and bool((meta[n == 0, 1] >> 8 == 0).all())); check(f"layer {l}, expert {e}: the units of the mask, {len(u)} of 1,152", torch.equal(u.long(), k[l, e].nonzero().flatten()))
        def refused(x, word):
            torch.save(x, t / "bad.pt")
            try: M.load_engine(ctx=4096, chats=2, cut=t / "bad.pt"); return False
            except Exception as err: return isinstance(err, ValueError) and word in str(err)
        lv = torch.zeros(24, 128, dtype=torch.uint8); lv[3, 7] = 3; few = k.clone(); few[4, 7:] = False
        check("a cut with re-compressed tables is refused by name", refused(dict(mask=k, levels=lv), "re-compressed")); check("a wrong shape is refused", refused(k[:, :, :1000], "shape")); check("a layer with 7 experts is refused", refused(few, "8 experts"))
    # the way through a packed file, on two layers' worth of tables; pack_cut check does all 24 for a real file
    keep = k.numpy(); rates = {(f"L{l:02d}", s): raw.rates(l, s).numpy() for l in range(24) for s in ("gu", "dn")}; g, w = pack_cut.lines(keep, rates, "L03", "gu::alpha"); check("pack_cut keeps the size of a row for each gate and up unit of the mask", w == 2 and int(g.sum()) == 2 * int(k[3].sum()))
    check("pack_cut copies everything that is not an expert", all(pack_cut.lines(keep, rates, s, n) is None for s, n in raw.E if not (s.startswith("L") and "::" in n and not n.endswith("rates"))))


def card(mask, file=None):
    from cuda_engine.engine import chat as C, model
    tok = C.Tokenizer(C.find_files()); P = tok.render([dict(role="user", content="Name three rivers of Europe and say where each of them ends.")], effort="none"); R = {}
    for name, a in (("mask", dict(cut=mask)), *([("file", dict(path=file))] if file else []), ("uncut", {})):
        t = time.time(); e = model.load_engine(ctx=4096, chats=2, **a); s = e.new(); x = e.prefill(s, P); L = [x.clone()]; ids = []
        for _ in range(24): ids.append(int(L[-1].flatten().argmax())); L.append(e.step([(s, [ids[-1]])])[0].clone())
        R[name] = ids, [x.cpu() for x in L]; print(f"     {name}: experts {e.stats()['memory']['experts'] >> 20} MiB, {time.time() - t:.0f} s: {tok.text(ids)!r}", flush=True); del e, x, L; gc.collect(); torch.cuda.empty_cache()
    same = lambda a, b: R[a][0] == R[b][0] and all(map(torch.equal, R[a][1], R[b][1]))
    if file: check("packed file and mask on the original: 25 rows of logits torch.equal", same("mask", "file"))
    check("the cut model is not the uncut one", not same("mask", "uncut"))


if __name__ == "__main__":
    torch.set_num_threads(2); what, *a = sys.argv[1:]; dict(cpu=cpu, card=card)[what](*a); print("CUT-OK" if not BAD else f"FAILED {len(BAD)}"); sys.stdout.flush(); __import__("os")._exit(bool(BAD))
