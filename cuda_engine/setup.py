"""setup.py : makes smolcore ready to run. No nvcc, no CUDA toolkit on the system, no GPU needed.
  python -m cuda_engine.setup [--arch sm_80,sm_89,sm_90,sm_120] [--only NAME]
1 builds the host library csrc/suffix_tree.cpp with the zig C++ compiler (pip package ziglang), or g++ / clang++ if that is missing
2 compiles every csrc/*.cu for every card family with NVRTC (nv.compile) and keeps the result in ~/.cache/ncore, so the first start is quick. For cards we do not have this shows that the code COMPILES, not that it is right or fast there
A kernel file that needs settings lists them, one line per variant:   // build: NAME=VALUE NAME=VALUE        (sm_120: ... after "build" = only for that family). Words that start with - are compiler options of that build; the engine file must load it with the same ones. No such line = one plain build.
Output: a table; last line SETUP-OK, exit 1 if anything failed."""
import argparse, os, re, shutil, subprocess, sys, time; from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT = Path(__file__).resolve().parent; ARCH = ("sm_80", "sm_89", "sm_90", "sm_120")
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
    try: n = len(nv.compile(f.read_text(), D, o, name=f.name, sm=arch)); return job, n, time.time() - t, None
    except Exception as e: return job, 0, time.time() - t, str(e).strip()
def main():
    p = argparse.ArgumentParser(); p.add_argument("--arch", default=",".join(ARCH)); p.add_argument("--only", default=""); a = p.parse_args(); bad = 0
    if a.only in "suffix_tree":
        try: print("host library", library())
        except Exception as e: bad += 1; print("host library FAILED:", e)
    J = [(f, s, D, o) for f in sorted((ROOT / "csrc").glob("*.cu")) if a.only in f.name for s in a.arch.split(",") for D, o in variants(f.read_text(), s)]
    with ThreadPoolExecutor(2) as ex:
        for (f, s, D, o), n, t, e in ex.map(one, J): bad += bool(e); print(f"{f.name:28s}{s:8s}{' '.join([*(f'{k}={v}' for k, v in D.items()), *o]):40s}" + (f"FAILED\n{e[:1500]}" if e else f"{n / 1024:8.0f} KB {t:6.1f} s"), flush=True)
    print(f"{len(J)} builds, {bad} failed"); print("SETUP-FAILED" if bad else "SETUP-OK"); sys.exit(bool(bad))
if __name__ == "__main__": main()
