"""setup.py : makes smolcore ready to run. No nvcc, no CUDA toolkit on the system, no GPU needed.
  python -m cuda_engine.setup [--arch sm_80,sm_89,sm_90,sm_120] [--only NAME]
  python -m cuda_engine.setup --arch sm_120 --record    at the freeze of a release, in the folder that is tested: writes the SHA-256 of every compiled kernel into kernel_sums.json (beside this file, no part of the fingerprint)
1 builds the host library csrc/suffix_tree.cpp with the zig C++ compiler (pip package ziglang), or g++ / clang++ if that is missing
2 compiles every csrc/*.cu for every card family with NVRTC (nv.compile) and keeps the result in ~/.cache/ncore, so the first start is quick. For cards we do not have this shows that the code COMPILES, not that it is right or fast there
A kernel file that needs settings lists them, one line per variant:   // build: NAME=VALUE NAME=VALUE        (sm_120: ... after "build" = only for that family). Words that start with - are compiler options of that build; the engine file must load it with the same ones. No such line = one plain build.
3 compares what it compiled with kernel_sums.json. The same source can give other bytes: another version of the compiler, and seldom even the same one (docs/RELEASE_RULE.md, list for released-6). Such a kernel is probably right, but it is not the one the release was tested with; setup.py names it and goes on. --strict: exit 1 then, and also if a build is not in the list or the list belongs to other sources (for the release tests)
Output: a table; last line SETUP-OK, exit 1 if anything failed."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time; from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parent; ARCH = ("sm_80", "sm_89", "sm_90", "sm_120")
SUMS = ROOT / "kernel_sums.json"
def library(src=ROOT / "csrc/suffix_tree.cpp"):
    """-> path of the built .so (next to the source: csrc/libsuffix_tree.so)"""
    try: import ziglang; cc = [sys.executable, "-m", "ziglang", "c++"]
    except ImportError: cc = [next(c for c in ("g++", "clang++") if shutil.which(c))]
    out = src.with_name(f"lib{src.stem}.so"); tmp = out.with_suffix(f".{os.getpid()}"); subprocess.run([*cc, "-O3", "-std=c++17", "-shared", "-fPIC", "-Wall", "-o", str(tmp), str(src)], check=True); tmp.rename(out); return out
def variants(text, arch):
    """the settings of a kernel file for one card family: [(defines, compiler options), ...]"""
    V = [(m[1], m[2]) for m in re.finditer(r"^// build(?: (sm_\w+))?:(.*)$", text, re.M)]; V = [v for a, v in V if a in (None, arch)]
    return [(dict(x.split("=", 1) for x in v.split() if x[0] != "-"), tuple(x for x in v.split() if x[0] == "-")) for v in V] or [({}, ())]
def one(job):
    from cuda_engine import nv; f, arch, D, o = job; t = time.time()
    try: b = nv.compile(f.read_text(), D, o, name=f.name, sm=arch); return job, len(b), time.time() - t, None, hashlib.sha256(b).hexdigest()
    except Exception as e: return job, 0, time.time() - t, str(e).strip(), None
def build(f, arch, D, o): return " ".join([f.name, arch, *(f"{k}={v}" for k, v in D.items()), *o])
def sources(src=ROOT / "csrc"): return hashlib.sha256("".join(f"{f.name} {hashlib.sha256(f.read_bytes()).hexdigest()}\n" for f in sorted(src.glob("*.cu*"))).encode()).hexdigest()
def compiler(): from cuda_engine import nv; return ".".join(map(str, nv.ck(nv.r.nvrtcVersion())))
def compare(S, got, src, version):
    """S: the list of the release, got: {build: sha256} of now -> (lines to print, are all the tested ones?)"""
    if not S: return ["no list of tested kernels here (kernel_sums.json)"], False
    if S["sources"] != src: return ["kernel_sums.json belongs to other kernel sources: compiled kernels not compared"], False
    L = [k for k in got if k in S["kernels"]]; bad = [k for k in L if got[k] != S["kernels"][k]]; new = [k for k in got if k not in S["kernels"] and k.split()[1] in {x.split()[1] for x in S["kernels"]}]
    if version != S["compiler"]: T = [f"NOTE: this compiler is NVRTC {version}, the release was tested with {S['compiler']}"]
    else: T = []
    if bad: T += [f"WARNING: {len(bad)} of {len(L)} kernels were compiled to other bytes than those this release was tested with. They are probably right, but untested:", *(f"  {k}" for k in bad)]
    elif L: T += [f"{len(L)} compiled kernels are byte for byte the tested ones"]
    if new: T += [f"{len(new)} builds are not in kernel_sums.json:", *(f"  {k}" for k in new)]
    if len(L) + len(new) < len(got): T += [f"{len(got) - len(L) - len(new)} builds are for card families this release was not tested on"]
    return T, not bad and not new and bool(L)
def main():
    p = argparse.ArgumentParser(); p.add_argument("--arch", default=",".join(ARCH)); p.add_argument("--only", default=""); p.add_argument("--record", action="store_true"); p.add_argument("--strict", action="store_true"); a = p.parse_args(); bad = 0; got = {}
    if a.only in "suffix_tree":
        try: print("host library", library())
        except Exception as e: bad += 1; print("host library FAILED:", e)
    J = [(f, s, D, o) for f in sorted((ROOT / "csrc").glob("*.cu")) if a.only in f.name for s in a.arch.split(",") for D, o in variants(f.read_text(), s)]
    with ThreadPoolExecutor(2) as ex:
        for (f, s, D, o), n, t, e, h in ex.map(one, J): bad += bool(e); got.update({build(f, s, D, o): h} if h else {}); print(f"{f.name:28s}{s:8s}{' '.join([*(f'{k}={v}' for k, v in D.items()), *o]):40s}" + (f"FAILED\n{e[:1500]}" if e else f"{n / 1024:8.0f} KB {t:6.1f} s"), flush=True)
    if a.record: assert not bad and not a.only, "only a whole and faultless run is recorded"; SUMS.write_text(json.dumps(dict(sources=sources(), compiler=compiler(), kernels=got), indent=0) + "\n"); print("recorded", len(got), "kernels in", SUMS)
    T, same = compare(json.loads(SUMS.read_text()) if SUMS.exists() else None, got, sources(), compiler()) if got else ([], not a.strict); print("\n".join(T)); other = a.strict and not same; print("--strict: these are not the tested kernels") if other else None
    print(f"{len(J)} builds, {bad} failed"); print("SETUP-FAILED" if bad or other else "SETUP-OK"); sys.exit(bool(bad or other))
if __name__ == "__main__": main()
