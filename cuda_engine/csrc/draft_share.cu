// draft_share.cu : the first guess of the helper for several chats in ONE pass (engine/draft_gpu.py: GHelper.guess_all). B = slots, one a chat; every row of the weights is read once for all of them. Loaded only when guess_all is used.
// mat4, gather, rot and the two functions before them are the text of draft.cu, letter by letter (tests/draft_emu/emu_share.py checks it): draft.cu itself must not change, and a common header would change the name of every stored kernel.
// front = start + gather, look = own + attn, pick = choose without a grammar: the same arithmetic as there for the first guess of a chat, in fewer launches. Nothing here writes to a chat.
// build: B=2 COLS=2304
// build: B=2 COLS=1536
// build: B=4 COLS=2304
// build: B=4 COLS=1536
// build: B=8 COLS=2304
// build: B=8 COLS=1536
#include <cuda_fp16.h>
struct __align__(8) half4 { __half x, y, z, w; };
#ifndef B
#define B 1
#endif
#define DEV __device__ __forceinline__

constexpr int C = 2304, KH = 8, QH = 24, HD = 128;
struct Slot { const half* emb; const float* inp; int at, first, on, pad; };   // one a chat, written by the CPU before every launch: embedding of the newest token, mixed state of the newest place, that place, the oldest place kept; on = 0: empty slot
struct Ring { const half* K; const half* V; };                                // one a layer and chat: the chat's own context keys and values
DEV float sum_all(float v, float* sh) {                        // sum over a block of 256 threads
  for (int f = 16; f; f >>= 1) v += __shfl_xor_sync(~0u, v, f);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v; __syncthreads(); v = 0; for (int i = 0; i < 8; i++) v += sh[i]; __syncthreads(); return v;
}
// y[seg][b][row] = sum over 32-weight words of levels[code] * size * x. Matrix [rows][words] of 32 codes, low half of a byte first; sizes [rows][words / 4].
// grid (rows / 64, segs, 1), block 128: 8 lanes share the words of a row, every thread does 4 rows, so an x is read once for 4 weights. The table has a column of its own for every lane and x lies word by word: no two lanes of a
// warp want the same bank of shared memory (three times as fast as a table of byte pairs). x [B][cols of all segs]; with up != 0 the input is silu(x) * up (the middle of the feed-forward part).
// COLS = columns of one segment (2304 or 1536), total = columns of the matrix, stride = distance of the slots in x
#ifndef COLS
#define COLS 2304
#endif
extern "C" __global__ void mat4(const uint4* __restrict__ w, const half* __restrict__ s, const float* __restrict__ lev, const float* __restrict__ x, const float* __restrict__ up, float* __restrict__ y, int total, int stride) {
  constexpr int W = COLS / 32;
#if B <= 4
  typedef float T;
#else
  typedef half T;
#endif
  __shared__ T xs[32][B][W]; __shared__ float tab[16][32]; const int i = threadIdx.x, l = i & 31, lane = i & 7, seg = blockIdx.y, rows = gridDim.x * 64, row = blockIdx.x * 64 + (i >> 3) * 4;
  for (int k = i; k < 512; k += 128) tab[k >> 5][l] = lev[k >> 5];
  for (int k = i; k < COLS * B; k += 128) { const int c = k % COLS, b = k / COLS; float v = x[b * stride + seg * COLS + c]; if (up) v = v / (1.f + __expf(-v)) * up[b * stride + seg * COLS + c]; xs[c & 31][b][c >> 5] = (T)v; }
  __syncthreads(); float a[4][B] = {}; const uint4* wr[4]; const half* sr[4]; for (int r = 0; r < 4; r++) { wr[r] = w + (size_t)(row + r) * (total / 32) + seg * W; sr[r] = s + (size_t)(row + r) * (total / 128) + seg * (W / 4); }
  for (int c = lane; c < W; c += 8) {
    unsigned q[4][4]; float t[4][B] = {}, z[4];
    #pragma unroll
    for (int r = 0; r < 4; r++) { const uint4 v = wr[r][c]; q[r][0] = v.x; q[r][1] = v.y; q[r][2] = v.z; q[r][3] = v.w; z[r] = (float)sr[r][c >> 2]; }
    #pragma unroll
    for (int j = 0; j < 32; j++) { float v[B];
      #pragma unroll
      for (int b = 0; b < B; b++) v[b] = (float)xs[j][b][c];
      #pragma unroll
      for (int r = 0; r < 4; r++) { const float f = tab[(q[r][j >> 3] >> (4 * (j & 7))) & 15][l];
        #pragma unroll
        for (int b = 0; b < B; b++) t[r][b] += f * v[b]; } }
    #pragma unroll
    for (int r = 0; r < 4; r++)
      #pragma unroll
      for (int b = 0; b < B; b++) a[r][b] += z[r] * t[r][b];
  }
  #pragma unroll
  for (int r = 0; r < 4; r++)
    #pragma unroll
    for (int b = 0; b < B; b++) { float v = a[r][b]; for (int f = 4; f; f >>= 1) v += __shfl_xor_sync(~0u, v, f); if (lane == 0) y[(size_t)(seg * B + b) * rows + row + r] = v; }
}
// res [B][C] += parts [P][B][C]; out [B][C] = rms-normalised res times weight nw. grid (B), block 256
extern "C" __global__ void gather(float* __restrict__ res, const float* __restrict__ parts, int P, const float* __restrict__ nw, float* __restrict__ out) {
  __shared__ float sh[8]; const int b = blockIdx.x; float v[C / 256], t = 0;
  for (int k = 0; k < C / 256; k++) { const int c = k * 256 + threadIdx.x; v[k] = res[b * C + c]; for (int p = 0; p < P; p++) v[k] += parts[(size_t)(p * B + b) * C + c]; res[b * C + c] = v[k]; t += v[k] * v[k]; }
  t = rsqrtf(sum_all(t, sh) / C + 1e-6f); for (int k = 0; k < C / 256; k++) { const int c = k * 256 + threadIdx.x; out[b * C + c] = v[k] * t * nw[c]; }
}
// one warp = one head vector of 128: rms norm, weight, rotary position
DEV void head_vec(const float* in, const float* nw, int pos, float (&v)[4]) {
  const int l = threadIdx.x & 31; float t = 0; for (int k = 0; k < 4; k++) { v[k] = in[k * 32 + l]; t += v[k] * v[k]; }
  for (int f = 16; f; f >>= 1) t += __shfl_xor_sync(~0u, t, f); t = rsqrtf(t / HD + 1e-6f); for (int k = 0; k < 4; k++) v[k] *= t * nw[k * 32 + l];
  for (int k = 0; k < 2; k++) { const int d = k * 32 + l; float sn, cs; const double f = pow(1e6, -(double)d / 64.); sincosf((float)fmod((double)pos * f, 6.283185307179586), &sn, &cs); const float a = v[k], c = v[k + 2]; v[k] = a * cs - c * sn; v[k + 2] = c * cs + a * sn; }
}
// Q^T x for the rotated rows of the output layer: x * sign, Hadamard in blocks of 256, 9 x 9 mix. x [B][C] (normalised) -> y [B][C]. grid (B), block 256
extern "C" __global__ void rot(const float* __restrict__ x, const float* __restrict__ sign, const float* __restrict__ O, float* __restrict__ y) {
  __shared__ float z[9][256]; const int i = threadIdx.x, b = blockIdx.x; for (int a = 0; a < 9; a++) z[a][i] = x[b * C + a * 256 + i] * sign[a * 256 + i] * .0625f; __syncthreads();
  for (int h = 1; h < 256; h <<= 1) { float v[9]; for (int a = 0; a < 9; a++) v[a] = (i & h) ? z[a][i ^ h] - z[a][i] : z[a][i] + z[a][i ^ h]; __syncthreads(); for (int a = 0; a < 9; a++) z[a][i] = v[a]; __syncthreads(); }
  for (int c = 0; c < 9; c++) { float t = 0; for (int a = 0; a < 9; a++) t += z[a][i] * O[a * 9 + c]; y[b * C + c * 256 + i] = t; }
}
// input of the pass -> x [B][C] and its normalised form out. grid (B), block 256
extern "C" __global__ void front(const Slot* __restrict__ slots, const float* __restrict__ gt, const float* __restrict__ bias, const float* __restrict__ nw, float* __restrict__ x, float* __restrict__ out) {
  __shared__ float sh[8]; const int b = blockIdx.x; const Slot s = slots[b]; if (!s.on) return; float v[C / 256], t = 0;
  for (int k = 0; k < C / 256; k++) { const int c = k * 256 + threadIdx.x; v[k] = ((float)s.emb[c] + (bias ? bias[c] : 0.f)) + gt[c] * s.inp[c]; x[b * C + c] = v[k]; t += v[k] * v[k]; }
  t = rsqrtf(sum_all(t, sh) / C + 1e-6f); for (int k = 0; k < C / 256; k++) { const int c = k * 256 + threadIdx.x; out[b * C + c] = v[k] * t * nw[c]; }
}
// y [B][5120] = q, k, v of the slots -> Z [B][24 * 128]: head h of chat b over the chat's context and its own new place. cap = places of the rings = window. grid (B, 24), block 256
extern "C" __global__ void look(const float* __restrict__ y, const float* __restrict__ qn, const float* __restrict__ kn, const Ring* __restrict__ rings, float* __restrict__ Z, int cap, const Slot* __restrict__ slots) {
  __shared__ float sc[8192 + 16]; __shared__ float sh[8]; __shared__ float part[8][128]; const int b = blockIdx.x, h = blockIdx.y, g = h / 3, l = threadIdx.x & 31, w = threadIdx.x >> 5; const Slot s_ = slots[b]; if (!s_.on) return; const float* in = y + b * 5120;
  if (w < 2) { float v[4]; head_vec(w ? in + 3072 + g * HD : in + h * HD, w ? kn : qn, s_.at + 1, v); for (int k = 0; k < 4; k++) part[w][k * 32 + l] = v[k]; } __syncthreads();
  int lo = s_.at - cap + 1; if (lo < s_.first) lo = s_.first; const int n = s_.at - lo + 1, m = n + 1; float q[4], mine[4]; for (int k = 0; k < 4; k++) { q[k] = part[0][l * 4 + k]; mine[k] = part[1][l * 4 + k]; } __syncthreads();
  const half4* Kg = (const half4*)(rings[b].K + (size_t)g * cap * HD); const half4* Vg = (const half4*)(rings[b].V + (size_t)g * cap * HD); float top = -1e30f; const int p0 = lo % cap;
  for (int i = w; i < m; i += 8) {
    float t; if (i < n) { int p = p0 + i; if (p >= cap) p -= cap; const half4 k = Kg[(size_t)p * 32 + l]; t = q[0] * (float)k.x + q[1] * (float)k.y + q[2] * (float)k.z + q[3] * (float)k.w; } else t = q[0] * mine[0] + q[1] * mine[1] + q[2] * mine[2] + q[3] * mine[3];
    for (int f = 16; f; f >>= 1) t += __shfl_xor_sync(~0u, t, f); t *= 0.08838834764831845f; if (l == 0) sc[i] = t; if (t > top) top = t;
  }
  if (l == 0) sh[w] = top; __syncthreads(); top = -1e30f; for (int i = 0; i < 8; i++) top = fmaxf(top, sh[i]); __syncthreads();
  float s = 0; for (int i = threadIdx.x; i < m; i += 256) { const float e = __expf(sc[i] - top); sc[i] = e; s += e; } s = 1.f / sum_all(s, sh); float o[4] = {0, 0, 0, 0};
  for (int i = w; i < m; i += 8) {
    const float a = sc[i] * s; if (i < n) { int p = p0 + i; if (p >= cap) p -= cap; const half4 v = Vg[(size_t)p * 32 + l]; o[0] += a * (float)v.x; o[1] += a * (float)v.y; o[2] += a * (float)v.z; o[3] += a * (float)v.w; } else { const float* v = in + 4096 + g * HD + l * 4; for (int k = 0; k < 4; k++) o[k] += a * v[k]; }
  }
  for (int k = 0; k < 4; k++) part[w][l * 4 + k] = o[k]; __syncthreads(); if (threadIdx.x < 128) { float z = 0; for (int i = 0; i < 8; i++) z += part[i][threadIdx.x]; Z[(b * QH + h) * HD + threadIdx.x] = z; }
}
// logits [B][rows] (before the soft cap) -> out[b] = best row, out[B + b] = the bits of its probability. S = rows in use. grid (B), block 256
extern "C" __global__ void pick(const float* __restrict__ y, int rows, int S, int* __restrict__ out, const Slot* __restrict__ slots) {
  __shared__ float mv[8]; __shared__ int mi[8]; __shared__ float sh[8]; const int b = blockIdx.x, l = threadIdx.x & 31; if (!slots[b].on) return; const float* v = y + (size_t)b * rows; float top = -1e30f; int at = 0;
  for (int i = threadIdx.x; i < S; i += 256) if (v[i] > top) { top = v[i]; at = i; }
  for (int f = 16; f; f >>= 1) { const float o = __shfl_xor_sync(~0u, top, f); const int j = __shfl_xor_sync(~0u, at, f); if (o > top || (o == top && j < at)) { top = o; at = j; } } if (l == 0) { mv[threadIdx.x >> 5] = top; mi[threadIdx.x >> 5] = at; } __syncthreads();
  for (int i = 0; i < 8; i++) if (mv[i] > top || (mv[i] == top && mi[i] < at)) { top = mv[i]; at = mi[i]; } const float cap = 30.f * tanhf(top / 30.f); float s = 0; for (int i = threadIdx.x; i < S; i += 256) s += __expf(30.f * tanhf(v[i] / 30.f) - cap); s = sum_all(s, sh);
  if (threadIdx.x == 0) { out[b] = at; ((float*)out)[B + b] = top > -1e29f ? 1.f / s : 0.f; }
}
