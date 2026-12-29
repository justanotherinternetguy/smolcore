"""nv.py : the shared base of cuda_engine. Compiles CUDA C++ with NVRTC (no nvcc, no host compiler), loads it, launches it, times it, and records launches into a CUDA graph.
Memory is PyTorch's: pass torch tensors as pointers. All work shares PyTorch's CUDA context (torch.cuda.init() first).

    M = nv.Module("csrc/fused_moe_gemv.cu", D=dict(TILE=576))      # compiled once, cached in ~/.cache/ncore by content, options and driver
    M.fn("moe_gemv")(grid=(n, 1, 1), block=(256, 1, 1), args=[tensor, nv.i32(5), nv.f32(.5)], shared=0)
    g = nv.Graph(); g.add(fn, grid, block, args) ...; g.done(); g.launch(); nv.sync()
    ms = nv.time_ms(lambda: g.launch(), n=200)                     # GPU time by CUDA events, median
Nodes of a graph run in the order added (each depends on the one before) unless deps= is given."""
import ctypes as C, hashlib, os, statistics, numpy as np, torch
from pathlib import Path
from cuda.bindings import driver as d, nvrtc as r
ROOT = Path(__file__).resolve().parent; CACHE = Path(os.environ.get("NCORE_CACHE", Path.home() / ".cache/ncore")); SM = os.environ.get("NCORE_ARCH", "")
def ck(x, log=None):
    e, *v = x
    if int(e): raise RuntimeError(f"{e!r} {log() if log else ''}")
    return v[0] if len(v) == 1 else v or None
def arch():
    if SM: return SM
    a, b = torch.cuda.get_device_capability(); return f"sm_{a}{b}"
def compile(src, defines=None, opts=(), name="k.cu", sm=None):
    """source text -> cubin bytes. Works without a GPU if sm is given (for example "sm_120")"""
    sm = sm or arch(); inc = [ROOT / "csrc", *[Path(torch.__file__).parents[1] / "nvidia/cu13/include"]]
    o = [f"-arch={sm}", "-std=c++17", "-default-device", *[f"-I{i}" for i in inc], *[f"-D{k}={v}" for k, v in (defines or {}).items()], *opts]
    heads = "".join(f"{p.name}{p.read_text()}" for p in sorted((ROOT / "csrc").glob("*.cuh"))); key = hashlib.sha256(repr((src, o, heads, r.nvrtcVersion())).encode()).hexdigest()[:24]; f = CACHE / f"{key}.cubin"
    if f.exists(): return f.read_bytes()
    p = ck(r.nvrtcCreateProgram(src.encode(), name.encode(), 0, None, None))
    def log(): n = ck(r.nvrtcGetProgramLogSize(p)); b = bytearray(n); ck(r.nvrtcGetProgramLog(p, b)); return "\n" + bytes(b).decode(errors="replace")
    ck(r.nvrtcCompileProgram(p, len(o), [x.encode() for x in o]), log); b = bytearray(ck(r.nvrtcGetCUBINSize(p))); ck(r.nvrtcGetCUBIN(p, b)); CACHE.mkdir(parents=True, exist_ok=True); t = f.with_suffix(f".{os.getpid()}"); t.write_bytes(bytes(b)); t.rename(f); return bytes(b)
class i32(int): pass
class i64(int): pass
class f32(float): pass
def _args(a):
    v, t = [], []
    for x in a:
        if torch.is_tensor(x): assert x.is_cuda and (x.is_contiguous() or x.dim() == 0), "tensor must be contiguous and on the GPU"; v.append(x.data_ptr()); t.append(C.c_void_p)
        elif isinstance(x, i64): v.append(int(x)); t.append(C.c_int64)
        elif isinstance(x, (f32, float)): v.append(float(x)); t.append(C.c_float)
        elif isinstance(x, (i32, int)): v.append(int(x)); t.append(C.c_int32)
        elif isinstance(x, C.Structure): v.append(x); t.append(None)                       # by value
        else: raise TypeError(f"argument {type(x)}: use a tensor, nv.i32, nv.i64 or nv.f32")
    return tuple(v), tuple(t)
class Fn:
    def __init__(s, h, name): s.h, s.name = h, name
    def __call__(s, grid, block, args, shared=0): ck(d.cuLaunchKernel(s.h, *grid, *block, shared, stream(), _args(args), 0))
class Module:
    def __init__(s, src, D=None, opts=()):
        torch.cuda.init(); torch.cuda.current_stream(); p = ROOT / src if "\n" not in src else None; s.h = ck(d.cuModuleLoadData(compile(p.read_text() if p else src, D, opts, p.name if p else "inline.cu")))
    def fn(s, name): return Fn(ck(d.cuModuleGetFunction(s.h, name.encode())), name)
def stream(): return torch.cuda.current_stream().cuda_stream
def sync(): torch.cuda.synchronize()
class Direct:
    """same add() as Graph, but launches at once: for tests and for first runs before anything is recorded"""
    def add(s, fn, grid, block, args, shared=0, deps=None): fn(grid, block, args, shared)
    def done(s): return s
    def launch(s): pass
class Graph:
    """a recorded sequence of kernel launches. Addresses are fixed when recorded: change what the tensors hold, not where they are; update() swaps the arguments of one node"""
    def __init__(s): s.g = ck(d.cuGraphCreate(0)); s.last = None; s.n = []; s.x = None; s.keep = []
    def _p(s, fn, grid, block, args, shared):
        p = d.CUDA_KERNEL_NODE_PARAMS(); p.kern = None; p.func = fn.h; p.gridDimX, p.gridDimY, p.gridDimZ = grid; p.blockDimX, p.blockDimY, p.blockDimZ = block; p.sharedMemBytes = shared; p.kernelParams = _args(args); s.keep.append((p, args)); return p
    def add(s, fn, grid, block, args, shared=0, deps=None):
        dep = deps if deps is not None else ([s.last] if s.last is not None else []); s.last = ck(d.cuGraphAddKernelNode(s.g, dep, len(dep), s._p(fn, grid, block, args, shared))); s.n.append(s.last); return s.last
    def done(s): p = d.CUDA_GRAPH_INSTANTIATE_PARAMS(); s.x = ck(d.cuGraphInstantiateWithParams(s.g, p)); return s
    def update(s, node, fn, grid, block, args, shared=0): ck(d.cuGraphExecKernelNodeSetParams(s.x, node, s._p(fn, grid, block, args, shared)))
    def launch(s): ck(d.cuGraphLaunch(s.x, stream()))
def time_ms(f, n=100, warm=10):
    [f() for _ in range(warm)]; sync(); E = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(n)]
    for a, b in E: a.record(); f(); b.record()
    sync(); return statistics.median(a.elapsed_time(b) for a, b in E)
