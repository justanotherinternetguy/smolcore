// draft.cu : a guess-ahead helper (engine/drafters.py: Net) on the GPU with its weights left at 4 bits. Used by engine/draft_gpu.py. B = slots computed at once (1: one guess after the other; 8: a block or new context places).
// Sources: our own drafters.py (shapes, order of operations); 4-bit codes and levels: docs/FORMAT.md.
// build: B=1 COLS=2304
// build: B=1 COLS=1536
// build: B=8 COLS=2304
// build: B=8 COLS=1536
#include <cuda_fp16.h>
struct __align__(8) half4 { __half x, y, z, w; };
#ifndef B
#define B 1
#endif
#define DEV __device__ __forceinline__

constexpr int C = 2304, KH = 8, QH = 24, HD = 128;
struct Ctl { int at, n, first, lo, cap, slot, step, masked; };   // at = newest place with known states; n = new places (ctxput); first = oldest place kept; cap = ring size; slot = own keys already there; step = 0 at the first guess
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
// new states taps [n][4][C] -> out [r][n][C]: per tap rms norm (tn [4][C]), mix r of 4 (fuse [r][4][C]), rms norm (mn [r][C]). grid (B, R), block 256
extern "C" __global__ void mix(const float* __restrict__ taps, const float* __restrict__ tn, const float* __restrict__ fuse, const float* __restrict__ mn, float* __restrict__ out, const Ctl* ctl) {
  __shared__ float sh[8]; const int b = blockIdx.x, r = blockIdx.y; if (b >= ctl->n) return; float v[C / 256]; for (int k = 0; k < C / 256; k++) v[k] = 0;
  for (int j = 0; j < 4; j++) { const float* x = taps + (size_t)(b * 4 + j) * C; float t = 0; for (int c = threadIdx.x; c < C; c += 256) t += x[c] * x[c]; t = rsqrtf(sum_all(t, sh) / C + 1e-6f); for (int k = 0; k < C / 256; k++) { const int c = k * 256 + threadIdx.x; v[k] += x[c] * t * tn[j * C + c] * fuse[(r * 4 + j) * C + c]; } }
  float t = 0; for (int k = 0; k < C / 256; k++) t += v[k] * v[k]; t = rsqrtf(sum_all(t, sh) / C + 1e-6f); for (int k = 0; k < C / 256; k++) { const int c = k * 256 + threadIdx.x; out[(size_t)(r * B + b) * C + c] = v[k] * t * mn[r * C + c]; }
}
// one warp = one head vector of 128: rms norm, weight, rotary position
DEV void head_vec(const float* in, const float* nw, int pos, float (&v)[4]) {
  const int l = threadIdx.x & 31; float t = 0; for (int k = 0; k < 4; k++) { v[k] = in[k * 32 + l]; t += v[k] * v[k]; }
  for (int f = 16; f; f >>= 1) t += __shfl_xor_sync(~0u, t, f); t = rsqrtf(t / HD + 1e-6f); for (int k = 0; k < 4; k++) v[k] *= t * nw[k * 32 + l];
  for (int k = 0; k < 2; k++) { const int d = k * 32 + l; float sn, cs; const double f = pow(1e6, -(double)d / 64.); sincosf((float)fmod((double)pos * f, 6.283185307179586), &sn, &cs); const float a = v[k], c = v[k + 2]; v[k] = a * cs - c * sn; v[k + 2] = c * cs + a * sn; }
}
// context keys and values y [B][2048] of new places at - n + 1 .. at -> rings K, V [8][cap][128]. grid (B), block 256 (a warp a head)
extern "C" __global__ void ctxput(const float* __restrict__ y, const float* __restrict__ kn, half* __restrict__ K, half* __restrict__ V, const Ctl* ctl) {
  const int b = blockIdx.x, h = threadIdx.x >> 5, l = threadIdx.x & 31; if (b >= ctl->n) return; const int pos = ctl->at - ctl->n + 1 + b, p = pos % ctl->cap; float v[4]; head_vec(y + b * 2048 + h * HD, kn, pos, v);
  for (int k = 0; k < 4; k++) { K[(size_t)(h * ctl->cap + p) * HD + k * 32 + l] = (half)v[k]; V[(size_t)(h * ctl->cap + p) * HD + k * 32 + l] = (half)y[b * 2048 + 1024 + h * HD + k * 32 + l]; }
}
// y [B][5120] = q (24 x 128), k (8 x 128), v (8 x 128) of the slots -> Q [B][24][128]; own keys and values OK, OV [16][8][128] at slot + b. grid (B, 5), block 256
extern "C" __global__ void own(const float* __restrict__ y, const float* __restrict__ qn, const float* __restrict__ kn, float* __restrict__ Q, float* __restrict__ OK, float* __restrict__ OV, const Ctl* ctl) {
  const int b = blockIdx.x, h = blockIdx.y * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31, slot = ctl->slot + b, pos = ctl->at + 1 + slot; const float* in = y + b * 5120 + h * HD;
  if (h >= 32) { for (int k = 0; k < 4; k++) OV[(slot * KH + h - 32) * HD + k * 32 + l] = in[k * 32 + l]; return; }
  float v[4]; head_vec(in, h < 24 ? qn : kn, pos, v); float* o = h < 24 ? Q + (b * QH + h) * HD : OK + (slot * KH + h - 24) * HD; for (int k = 0; k < 4; k++) o[k * 32 + l] = v[k];
}
// attention of slot b, head h over the context (at most `window` places back) and the own keys (causal: up to itself; else all B). Z [B][24 * 128]. grid (B, 24), block 256: warps share the places, a lane holds 4 of the 128 numbers
extern "C" __global__ void attn(const float* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V, const float* __restrict__ OK, const float* __restrict__ OV, float* __restrict__ Z, int window, int causal, const Ctl* ctl) {
  __shared__ float sc[8192 + 16]; __shared__ float sh[8]; __shared__ float part[8][128]; const int b = blockIdx.x, h = blockIdx.y, g = h / 3, l = threadIdx.x & 31, w = threadIdx.x >> 5, cap = ctl->cap;
  int lo = ctl->at - window + 1; if (lo < ctl->first) lo = ctl->first; const int n = ctl->at - lo + 1, m = n + ctl->slot + (causal ? b + 1 : B); float q[4]; for (int k = 0; k < 4; k++) q[k] = Q[(b * QH + h) * HD + l * 4 + k];
  const half4* Kg = (const half4*)(K + (size_t)g * cap * HD); const half4* Vg = (const half4*)(V + (size_t)g * cap * HD); float top = -1e30f; int p0 = lo % cap;
  for (int i = w; i < m; i += 8) {
    float t; if (i < n) { int p = p0 + i; if (p >= cap) p -= cap; const half4 k = Kg[(size_t)p * 32 + l]; t = q[0] * (float)k.x + q[1] * (float)k.y + q[2] * (float)k.z + q[3] * (float)k.w; } else { const float* k = OK + ((i - n) * KH + g) * HD + l * 4; t = q[0] * k[0] + q[1] * k[1] + q[2] * k[2] + q[3] * k[3]; }
    for (int f = 16; f; f >>= 1) t += __shfl_xor_sync(~0u, t, f); t *= 0.08838834764831845f; if (l == 0) sc[i] = t; if (t > top) top = t;
  }
  if (l == 0) sh[w] = top; __syncthreads(); top = -1e30f; for (int i = 0; i < 8; i++) top = fmaxf(top, sh[i]); __syncthreads();
  float s = 0; for (int i = threadIdx.x; i < m; i += 256) { const float e = __expf(sc[i] - top); sc[i] = e; s += e; } s = 1.f / sum_all(s, sh); float o[4] = {0, 0, 0, 0};
  for (int i = w; i < m; i += 8) {
    const float a = sc[i] * s; if (i < n) { int p = p0 + i; if (p >= cap) p -= cap; const half4 v = Vg[(size_t)p * 32 + l]; o[0] += a * (float)v.x; o[1] += a * (float)v.y; o[2] += a * (float)v.z; o[3] += a * (float)v.w; } else { const float* v = OV + ((i - n) * KH + g) * HD + l * 4; for (int k = 0; k < 4; k++) o[k] += a * v[k]; }
  }
  for (int k = 0; k < 4; k++) part[w][l * 4 + k] = o[k]; __syncthreads(); if (threadIdx.x < 128) { float z = 0; for (int i = 0; i < 8; i++) z += part[i][threadIdx.x]; Z[(b * QH + h) * HD + threadIdx.x] = z; }
}
// input of a pass -> x [B][C]. mode 0: slot 0 = emb + gt * mixed [+ bias], slot b = mask[b] + gt * mixed. mode 1 (a later step of the ar helper): emb + gr * rms(state) * rn + bias [+ gt * mixed if tl]. grid (B), block 256
extern "C" __global__ void start(const float* __restrict__ emb, const float* __restrict__ mixed, const float* __restrict__ gt, const float* __restrict__ add, const float* __restrict__ state, const float* __restrict__ rn, const float* __restrict__ gr, float* __restrict__ x, int mode, int tl, const float* __restrict__ bias) {
  __shared__ float sh[8]; const int b = blockIdx.x; float t = 0; if (mode) { for (int c = threadIdx.x; c < C; c += 256) t += state[c] * state[c]; t = rsqrtf(sum_all(t, sh) / C + 1e-6f); }
  for (int c = threadIdx.x; c < C; c += 256) x[b * C + c] = mode ? emb[c] + gr[c] * state[c] * t * rn[c] + (add ? add[c] : 0.f) + (tl ? gt[c] * mixed[c] : 0.f) : (b ? add[b * C + c] : emb[c] + (bias ? bias[c] : 0.f)) + gt[c] * mixed[c];
}
// Q^T x for the rotated rows of the output layer: x * sign, Hadamard in blocks of 256, 9 x 9 mix. x [B][C] (normalised) -> y [B][C]. grid (B), block 256
extern "C" __global__ void rot(const float* __restrict__ x, const float* __restrict__ sign, const float* __restrict__ O, float* __restrict__ y) {
  __shared__ float z[9][256]; const int i = threadIdx.x, b = blockIdx.x; for (int a = 0; a < 9; a++) z[a][i] = x[b * C + a * 256 + i] * sign[a * 256 + i] * .0625f; __syncthreads();
  for (int h = 1; h < 256; h <<= 1) { float v[9]; for (int a = 0; a < 9; a++) v[a] = (i & h) ? z[a][i ^ h] - z[a][i] : z[a][i] + z[a][i ^ h]; __syncthreads(); for (int a = 0; a < 9; a++) z[a][i] = v[a]; __syncthreads(); }
  for (int c = 0; c < 9; c++) { float t = 0; for (int a = 0; a < 9; a++) t += z[a][i] * O[a * 9 + c]; y[b * C + c * 256 + i] = t; }
}
// logits [B][rows] (before the soft cap) -> best entry and its probability at slot + b. S = rows in use. ctl->masked: slot 0 of the pass may only choose tokens whose bit is set in mask [vocabulary / 32] (grammar), and its probability is the share among those; 0 = nothing allowed in the shortlist. grid (B), block 256
extern "C" __global__ void choose(const float* __restrict__ y, int rows, int S, int* __restrict__ tok, float* __restrict__ prob, const int* __restrict__ ids, int* __restrict__ next, const unsigned* __restrict__ mask, const Ctl* ctl) {
  const bool all = !ctl->masked || blockIdx.x; auto ok = [&](int i) { return all || (mask[ids[i] >> 5] >> (ids[i] & 31) & 1); };
  __shared__ float mv[8]; __shared__ int mi[8]; __shared__ float sh[8]; const int b = blockIdx.x, l = threadIdx.x & 31; const float* v = y + (size_t)b * rows; float top = -1e30f; int at = 0;
  for (int i = threadIdx.x; i < S; i += 256) if (v[i] > top && ok(i)) { top = v[i]; at = i; }
  for (int f = 16; f; f >>= 1) { const float o = __shfl_xor_sync(~0u, top, f); const int j = __shfl_xor_sync(~0u, at, f); if (o > top || (o == top && j < at)) { top = o; at = j; } } if (l == 0) { mv[threadIdx.x >> 5] = top; mi[threadIdx.x >> 5] = at; } __syncthreads();
  for (int i = 0; i < 8; i++) if (mv[i] > top || (mv[i] == top && mi[i] < at)) { top = mv[i]; at = mi[i]; } const float cap = 30.f * tanhf(top / 30.f); float s = 0; for (int i = threadIdx.x; i < S; i += 256) if (ok(i)) s += __expf(30.f * tanhf(v[i] / 30.f) - cap); s = sum_all(s, sh);
  if (threadIdx.x == 0) { tok[ctl->slot + b] = at; prob[ctl->slot + b] = top > -1e29f ? 1.f / s : 0.f; if (b == B - 1) *next = ids[at]; }
}
extern "C" __global__ void embed_row(const half* __restrict__ E, const int* __restrict__ tok, float* __restrict__ emb, const Ctl* ctl) { const half* r = E + (size_t)tok[ctl->slot] * C; for (int c = threadIdx.x; c < C; c += 256) emb[c] = (float)r[c]; }   // the guess just made, for the next step. grid 1, block 256
extern "C" __global__ void advance(Ctl* ctl) { if (threadIdx.x == 0) ctl->slot++; }
