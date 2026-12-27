"""the base works: compile, launch, graph, update, timing. Needs about 400 MB of GPU memory. python -m cuda_engine.tests.test_nv"""
import torch, time; from cuda_engine import nv
S = '''
extern "C" __global__ void axpy(float* y, const float* x, float a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] += a * x[i]; }
'''
t = time.time(); M = nv.Module(S); f = M.fn("axpy"); n = 1 << 20; x = torch.ones(n, device="cuda"); y = torch.zeros(n, device="cuda"); G = ((n + 255) // 256, 1, 1); B = (256, 1, 1)
f(G, B, [y, x, nv.f32(2.), nv.i32(n)]); nv.sync(); assert bool((y == 2).all()), y[:4]
g = nv.Graph(); k = [g.add(f, G, B, [y, x, nv.f32(1.), nv.i32(n)]) for _ in range(100)]; g.done(); g.launch(); nv.sync(); assert bool((y == 102).all()), y[:4]
g.update(k[0], f, G, B, [y, x, nv.f32(5.), nv.i32(n)]); g.launch(); nv.sync(); assert bool((y == 206).all()), y[:4]
s = lambda: f((1, 1, 1), B, [y, x, nv.f32(1.), nv.i32(1)]); h = nv.Graph(); [h.add(s_ := f, (1, 1, 1), B, [y, x, nv.f32(1.), nv.i32(1)]) for _ in range(500)]; h.done()
a = nv.time_ms(lambda: [s() for _ in range(500)], 20, 3); b = nv.time_ms(h.launch, 20, 3); print(f"500 tiny kernels one after another: separate launches {a:.3f} ms, as one graph {b:.3f} ms (GPU may be shared, so only a hint) | {nv.arch()} | {time.time() - t:.1f}s"); print("NV-TEST-OK")
