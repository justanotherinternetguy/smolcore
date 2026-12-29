// dense.cuh : device functions shared by fused_dense_fp4.cu, lm_head.cuh and glue.cu. Nothing here is a kernel.
//   grid_sync    all blocks of a (cooperative) launch wait for each other
//   bfly         turns "every lane has a part of N row sums" into "every lane has finished sums", with about one shuffle a row
//   rotate       y = Q^T x for one activation: signs, Hadamard 256, small mixing matrix between the 256-wide pieces (9 for 2,304 inputs, 12 for 3,072)
//   matmul       packed 3/4/5-bit codes x activations; codes are looked up, one or two at a time, in a level table in shared memory that has one copy for every lane; activations stay in registers
//   mix_sources  attention residual over the block states for one token and stream, in one block; finish_stream = norm and side products
//   gate_down, gate_up  message gates of a whole step, cut into tasks for all warps of the card
// Sources: transformers models/inkling2_loop (Apache-2.0) for what is computed; docs/FORMAT.md for the file; CUDA C++ Programming Guide (memory model, cooperative launches). Method is ours.
#pragma once
#include <cuda_fp16.h>
typedef unsigned u32; typedef unsigned long long u64; typedef long long i64; typedef signed char i8; typedef unsigned char u8; typedef unsigned short bf16;
#define DEV __device__ __forceinline__
#define UNROLL _Pragma("unroll")
// a * b + c. Prompt kernels (PREFILL) round once, by name, and are compiled with -fmad=false: the compiler may choose nothing (tests/test_rounding.py). Step kernels keep the text, and so the bits, of the release until all are converted together
#if PREFILL
#define MAD(a, b, c) fmaf(a, b, c)
#else
#define MAD(a, b, c) ((c) + (a) * (b))
#endif
#define INF __uint_as_float(0x7F800000u)
extern __shared__ float sm[];                                                 // shared memory of the launch
static constexpr int C = 2304, RING = 20; static constexpr float EPS = 1e-6f;
DEV int lane() { return threadIdx.x & 31; }
DEV int warp() { return threadIdx.x >> 5; }
DEV float bf(bf16 v) { return __uint_as_float((u32)v << 16); }
// all N blocks of the grid meet here. c counts arrivals over all launches (64 bit: never wraps), so nothing has to be reset
DEV void grid_sync(u64* c, u64 N) {
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); const u64 my = atomicAdd(c, 1ull), goal = my - my % N + N; while (__nv_atomic_load_n(c, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE) < goal) {} __threadfence(); }
    __syncthreads();
}
// a[N][M] per lane: every lane's part of N row sums. Sums over groups of G lanes. The lanes are always combined in the order bit 0, 1, 2, .. of the lane number, whatever N and M are:
// so a token's sum has the same rounding in every step width. After: lane l has rows first_row<N, G>(l) + k in a[k], k < N / min(N, G); with N < G several lanes hold the same row
template<int N, int G, int M> DEV void bfly(float (&a)[N][M]) {
    const int l = lane(); int n = N;
    UNROLL for (int st = 0; st < 5; st++) if ((1 << st) < G) {
        const int b = 1 << st;
        if (n > 1) { n >>= 1; const bool up = l & b; UNROLL for (int i = 0; i < N / 2; i++) if (i < n) UNROLL for (int t = 0; t < M; t++) { const float keep = up ? a[i + n][t] : a[i][t], give = up ? a[i][t] : a[i + n][t]; a[i][t] = keep + __shfl_xor_sync(~0u, give, b); } }
        else UNROLL for (int t = 0; t < M; t++) a[0][t] += __shfl_xor_sync(~0u, a[0][t], b);
    }
}
template<int N, int G> DEV int first_row(int l) { constexpr int K = N < G ? N : G; int r = 0; UNROLL for (int st = 0; st < 5; st++) if ((1 << st) < K && (l >> st & 1)) r += N >> (st + 1); return r; }
DEV int row32() { return warp() * 32 + first_row<32, 32>(lane()); }             // where a thread writes its row of bfly<32, 32, 1>
// sum of v over all threads of the block (W warps); R = shared scratch [W][M]
template<int M> DEV void block_sum(float (&v)[M], float* R, int W) {
    UNROLL for (int f = 16; f; f >>= 1) UNROLL for (int t = 0; t < M; t++) v[t] += __shfl_xor_sync(~0u, v[t], f);
    if (lane() == 0) UNROLL for (int t = 0; t < M; t++) R[warp() * M + t] = v[t];
    __syncthreads();
    UNROLL for (int t = 0; t < M; t++) { float s = 0; for (int w = 0; w < W; w++) s += R[w * M + t]; v[t] = s; }
    __syncthreads();
}
// LANE ORDER: a load is fast when the 32 lanes of a warp read neighbouring addresses; 32 lanes with 32 different cache lines take 32 turns. So weights are stored in the order [task][16-byte piece][lane], vectors of 2,304 floats are read as two float4 a thread
DEV void put8(float* to, const float (&v)[8]) { float4* o = (float4*)(to + threadIdx.x * 8); o[0] = make_float4(v[0], v[1], v[2], v[3]); o[1] = make_float4(v[4], v[5], v[6], v[7]); }      // thread i owns channels 8 i .. 8 i + 7
DEV void get8(const float* from, float (&v)[8]) { const float4* o = (const float4*)(from + threadIdx.x * 8); const float4 a = o[0], b = o[1]; v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w; }
// sums over 8 channels a thread, W warps: to[k] = sum of x[channel] * B[channel][k], k < 32. B in lane order: [warp][8 channels x 4 pieces][lane] uint4 = 8 values of 16 bits. BF: bf16, otherwise fp16. sm: 32 W floats of scratch; other warps only wait
template<int W, bool BF> DEV void side32(const uint4* B, const float (&x)[8], float* sm, float* to) {
    if (warp() < W) {
        const uint4* q = B + warp() * 1024 + lane(); float a[32][1]; UNROLL for (int k = 0; k < 32; k++) a[k][0] = 0;
        UNROLL for (int h = 0; h < 8; h += 2) {
            uint4 v[8]; UNROLL for (int b = 0; b < 8; b++) v[b] = q[(h * 4 + b) * 32];
            UNROLL for (int b = 0; b < 8; b++) { const u32 w[4] = {v[b].x, v[b].y, v[b].z, v[b].w}; UNROLL for (int j = 0; j < 4; j++) { const float f = BF ? bf(w[j] & 0xFFFF) : __low2float(*(const half2*)&w[j]), g = BF ? __uint_as_float(w[j] & 0xFFFF0000u) : __high2float(*(const half2*)&w[j]); const int k = (b & 3) * 8 + 2 * j; a[k][0] = MAD(f, x[h + (b >> 2)], a[k][0]); a[k + 1][0] = MAD(g, x[h + (b >> 2)], a[k + 1][0]); } }
        }
        bfly<32, 32, 1>(a); sm[row32()] = a[0][0];
    }
    __syncthreads(); if (threadIdx.x < 32) { float t = 0; UNROLL for (int w = 0; w < W; w++) t += sm[w * 32 + threadIdx.x]; to[threadIdx.x] = t; } __syncthreads();
}
struct half4 { half x, y, z, w; };
struct Mat { const uint4* w; const half* s; const float* sign; const float* mix; const half* A; const uint4* B; i64 bits, gs; };       // A [rows][32], B in lane order (side32)
// warp cw takes the 256 inputs of piece cw, 8 a lane. x(t, c) = input c of this thread's 8, times mul[t] -> o[8][M], ready to multiply with stored weights. Z = shared scratch [NW][256][min(M,4)]
template<int M, int NW, class X> DEV void rotate(X x, const Mat& q, const float* mul, float* Z, float (&o)[8][M]) {
    constexpr int MC = M < 4 ? M : 4; const int l = lane(), cw = warp(); const bool on = cw < NW;          // warps beyond the last piece only wait
    UNROLL for (int t0 = 0; t0 < M; t0 += MC) {
        float v[8][MC];
        if (on) {
            float sg[8]; get8(q.sign, sg); UNROLL for (int c = 0; c < 8; c++) UNROLL for (int t = 0; t < MC; t++) v[c][t] = x(t0 + t, c) * sg[c];
            UNROLL for (int b = 1; b < 8; b <<= 1) UNROLL for (int c = 0; c < 8; c++) if (!(c & b)) UNROLL for (int t = 0; t < MC; t++) { const float p = v[c][t], r = v[c + b][t]; v[c][t] = p + r; v[c + b][t] = p - r; }
            UNROLL for (int b = 1; b < 32; b <<= 1) UNROLL for (int c = 0; c < 8; c++) UNROLL for (int t = 0; t < MC; t++) { const float p = __shfl_xor_sync(~0u, v[c][t], b); v[c][t] = (l & b) ? p - v[c][t] : p + v[c][t]; }
            UNROLL for (int c = 0; c < 8; c++) UNROLL for (int t = 0; t < MC; t++) Z[(cw * 256 + l * 8 + c) * MC + t] = v[c][t];
        }
        __syncthreads();
        if (on) {
            UNROLL for (int c = 0; c < 8; c++) UNROLL for (int t = 0; t < MC; t++) v[c][t] = 0;
            UNROLL for (int s = 0; s < NW; s++) { const float k = q.mix[s * NW + cw]; UNROLL for (int c = 0; c < 8; c++) UNROLL for (int t = 0; t < MC; t++) v[c][t] = MAD(k, Z[(s * 256 + l * 8 + c) * MC + t], v[c][t]); }
            UNROLL for (int t = 0; t < MC; t++) { const float k = mul[t0 + t] * (1.f / 16.f); UNROLL for (int c = 0; c < 8; c++) o[c][t0 + t] = v[c][t] * k; }
        }
        __syncthreads();
    }
}
// PACKED LAYOUT (same bits as the file, another order). Rows in blocks of BR, columns in pieces of 256 (one warp), 16 rows at a time ("unit"), 8 columns a lane:
//   words [block][piece][unit][B][lane] uint4, scales [block][piece][unit][256 / gs][16] fp16.
// One lane's unit = 128 codes = 64 pairs (low code first), pair p = row p / 4, columns 2 (p % 4) and + 1. A word has n = 32 / 2B whole pairs; the two spare bits of 3- and 5-bit words make the last 4 pairs.
template<int B> DEV u32 pair_at(const u32* w, int p) {
    constexpr int P = 2 * B, n = 32 / P, full = n * 4 * B;
    if (p < full) return (w[p / n] >> (P * (p % n))) & ((1u << P) - 1);
    u32 v = 0; UNROLL for (int i = 0; i < B; i++) v |= (w[(p - full) * B + i] >> 30) << (2 * i); return v;
}
// Level tables in shared memory hold one copy for every lane: entry e of lane l stands at e * (32 lanes) + l, so the 32 lanes of a warp never ask one bank twice, whatever their codes are.
template<int B> DEV void level_table(const float* lev, float* T, int first = 0) { for (int i = threadIdx.x - first; i >= 0 && i < (32 << B); i += blockDim.x - first) T[i] = lev[i >> 5]; }                                              // one code: T [code][lane] (3 bit 1 KB, 4 bit 2 KB, 5 bit 4 KB)
template<int B> DEV void pair_table(const float* lev, float* T, int first = 0) { for (int i = threadIdx.x - first; i >= 0 && i < (32 << 2 * B); i += blockDim.x - first) ((float2*)T)[i] = make_float2(lev[(i >> 5) & ((1 << B) - 1)], lev[i >> (5 + B)]); }   // two codes: 3 bit 16 KB, 4 bit 64 KB
DEV u32 fixed(u32 v) { u32 r; asm volatile("mov.u32 %0, %1;" : "=r"(r) : "r"(v)); return r; }                                                                                                    // keeps the compiler from splitting (a & mask) | v into two operations
template<int LOG, int BITS> DEV u32 entry(u32 v, int s, u32 l) { return ((s >= LOG ? v >> (s >= LOG ? s - LOG : 0) : v << (s < LOG ? LOG - s : 0)) & (((1u << BITS) - 1) << LOG)) | l; }      // byte address of the entry whose number is bits s.. of v
// levels of the two codes of pair p (0..63) of a lane's unit
template<int B, bool PAIR> DEV float2 levels(const u32* w, int p, const float* T, u32 l4, u32 l8) {
    constexpr int P = 2 * B, n = 32 / P, full = n * 4 * B; const u32 v = p < full ? w[p / n] : pair_at<B>(w, p); const int s = p < full ? P * (p % n) : 0;
    if (PAIR) return *(const float2*)((const char*)T + entry<8, P>(v, s, l8));
    return make_float2(*(const float*)((const char*)T + entry<7, B>(v, s, l4)), *(const float*)((const char*)T + entry<7, B>(v, s + B, l4)));
}
// one unit = 16 rows x the 256 columns of a warp, words already in w. s = scales [256 / GS][16]. out [row * rs + t * ts] = partial sums of the 16 rows; add: on top of what is there
template<int B, int GS, int M, bool PAIR> DEV void unit(const u32* w, const half* s, const float (&x)[8][M], const float* T, float* out, int rs, int ts, bool add = false) {
    constexpr int RB = M <= 2 ? 16 : M == 4 ? 8 : 4, G = GS / 8, K = RB < G ? RB : G; const int l = lane(); const u32 l4 = fixed(l * 4), l8 = fixed(l * 8);
    float sc[16 / K]; UNROLL for (int k = 0; k < 16 / K; k++) sc[k] = __half2float(s[(l / G) * 16 + k / (RB / K) * RB + first_row<RB, G>(l) + k % (RB / K)]);
    UNROLL for (int r0 = 0; r0 < 16; r0 += RB) {
        float a[RB][M];
        UNROLL for (int r = 0; r < RB; r++) UNROLL for (int c = 0; c < 4; c++) { const float2 v = levels<B, PAIR>(w, (r0 + r) * 4 + c, T, l4, l8); UNROLL for (int t = 0; t < M; t++) { const float f = MAD(v.x, x[2 * c][t], c ? a[r][t] : 0.f); a[r][t] = MAD(v.y, x[2 * c + 1][t], f); } }
        bfly<RB, G, M>(a);
        UNROLL for (int k = 0; k < RB / K; k++) { const int row = r0 + first_row<RB, G>(l) + k; UNROLL for (int t = 0; t < M; t++) { float v = a[k][t] * sc[r0 / K + k]; UNROLL for (int f = G; f < 32; f <<= 1) v += __shfl_xor_sync(~0u, v, f); if (l < K) out[row * rs + t * ts] = add ? out[row * rs + t * ts] + v : v; } }
    }
}
template<int B> DEV void unit_load(const uint4* p, u32* w) { UNROLL for (int i = 0; i < B; i++) { const uint4 v = p[i * 32 + lane()]; w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w; } }
// out = shared [NW][BR][M]: partial sums of this block's rows over the 256 columns of each warp (caller adds the warps). T = level_table, or pair_table with PAIR
template<int B, int GS, int M, int BR, int NW, bool PAIR> DEV void matmul(const uint4* w, const half* s, int block, const float (&x)[8][M], const float* T, float* out) {
    constexpr int NU = BR / 16; const int cw = warp(); w += (size_t)(block * NW + cw) * NU * B * 32; s += (size_t)(block * NW + cw) * NU * (256 / GS) * 16; u32 cur[4 * B], nxt[4 * B]; unit_load<B>(w, nxt);
    for (int u = 0; u < NU; u++) { UNROLL for (int i = 0; i < 4 * B; i++) cur[i] = nxt[i]; if (u + 1 < NU) unit_load<B>(w + (u + 1) * B * 32, nxt); unit<B, GS, M, PAIR>(cur, s + u * (256 / GS) * 16, x, T, out + (cw * BR + u * 16) * M, M, 1); }
}
// ---- which token is where ----
struct Tok { int slot, pos, first; bool live; };
DEV Tok token(const int* ctl, const int4* tok, int i) { if (ctl[4]) { const int4 a = tok[i]; return {a.x, a.y, a.z, i < ctl[1] && !a.w}; } return {ctl[5], ctl[0] + i, 0, i < ctl[1]}; }
// the same for the 8 channels of a thread: raw8(token, v)
template<class F> DEV void past8(F raw8, const float* ring, const Tok& k, int i, int lag, float (&v)[8]) {
    if (i - lag >= k.first) raw8(i - lag, v); else { get8(ring + ((size_t)k.slot * RING + (k.pos + RING - lag) % RING) * C, v); if (k.pos < lag) UNROLL for (int c = 0; c < 8; c++) v[c] = 0.f; }
}
// past input `lag` steps before token i of channel ch. cur(i', ch) = inputs of this step; ring [slot][RING][width]
template<class F> DEV float past(F cur, const float* ring, int width, const Tok& k, int i, int ch, int lag) {
    if (i - lag >= k.first) return cur(i - lag, ch); if (k.pos < lag) return 0.f; return ring[((size_t)k.slot * RING + (k.pos - lag) % RING) * width + ch];
}
DEV void ring_put(float* ring, int width, const Tok& k, int ch, float v) { if (k.live) ring[((size_t)k.slot * RING + k.pos % RING) * width + ch] = v; }
// ---- attention residual, message gate, norm ----
// sources: raw (not normalised) block states; a pointer equal to tout means "the slice being computed now". S = input streams (q, k, v). Weights in lane order: D int8 [18 x 256 inputs][2 x 32 rows][16 pieces][lane], scales [18][2][lane][4]; F, G int8 [72 x 32 channels][4 pieces][lane], scales [2304]
struct Glue {
    const float *tr, *tu, *tw; float *tring, *tout;                            // tout = tr + conv(tu); tw [lag][channel]; tu = null: tout is already there
    const float* src[5]; i64 nsrc; const float* msg[2]; i64 nmsg;
    const float *aq[3], *ln[3], *mq[3]; const uint4* D[3]; const half* Ds[3]; const uint4* F[3]; const half* Fs[3]; const uint4* G[3]; const half* Gs[3];
    const uint4* side[3];                                                     // bf16, lane order of side32: sinks (stream 0), taps of k (1) and v (2); null: none
    i64 S, full;
};
// what the stages hand to each other, [token][stream] first: Y, MS [2304] = mixes of the block states and of the messages; PD [18][64] = D x (Y, MS), one partial sum for 256 inputs; P1 [72] = squares of the gated mix, one sum for 32 channels;
// co [16] = coefs(); so [32] = side products (sinks, taps of k and v); low [token][32] = B x of the low-rank part. bar = arrival counter of grid_sync
struct Parts { float *Y, *MS, *PD, *P1, *co, *so, *low; u64* bar; };
DEV float q8(u32 w, int b) { return (float)(int)(i8)(w >> (8 * b)); }
DEV int gram(int a, int b) { return 5 + (a * (9 - a)) / 2 + b; }               // a <= b < 5 -> 5..19
DEV void softmax(float* v, int n) { float m = v[0], z = 0; for (int k = 1; k < n; k++) m = fmaxf(m, v[k]); for (int k = 0; k < n; k++) z += v[k] = expf(v[k] - m); for (int k = 0; k < n; k++) v[k] /= z; }
// Q = the 32 finished dots of ph0 -> co: 0-4 weights of the raw sources, 5-6 of the raw messages, 7 = mean square of the mix, 8 / 9 = norm factors of the two gate inputs
DEV void coefs(const Glue& g, int s, const float* Q, float* co) {
    const int ns = g.nsrc; float w[5], r[5]; for (int k = 0; k < ns; k++) { r[k] = rsqrtf(Q[gram(k, k)] / C + EPS); w[k] = Q[k] * r[k] / 48.f; }
    if (g.aq[s]) { softmax(w, ns); for (int k = 0; k < ns; k++) w[k] *= r[k]; } else w[0] = 1.f;
    float n = 0; for (int k = 0; k < ns; k++) for (int l = k; l < ns; l++) n = MAD((k == l ? 1.f : 2.f) * w[k] * w[l], Q[gram(k, l)], n);
    for (int k = 0; k < 5; k++) co[k] = k < ns ? w[k] : 0.f; co[5] = co[6] = 0.f; co[7] = n / C; co[8] = rsqrtf(n / C + EPS);
    if (g.nmsg) { const float a = rsqrtf(Q[22] / C + EPS), b = rsqrtf(Q[24] / C + EPS); float v[2] = {Q[20] * a / 48.f, Q[21] * b / 48.f}; softmax(v, 2); co[5] = v[0] *= a; co[6] = v[1] *= b; co[9] = rsqrtf(fmaf(v[1] * v[1], Q[24], fmaf(2 * v[0] * v[1], Q[23], v[0] * v[0] * Q[22])) / C + EPS); }
}
#if PREFILL                                                                    // the attention residual in parts, for prompt kernels. Step kernels keep the text of released-4, and so its bits (tests/test_same_steps.py), until all are converted
// z = the 8 channels of a thread (0..287) of all sources of token i: block states 0-4, messages 5-6, zeros where there is none
// fresh: the newest source is tr + convolution of raw8(token, v), stream 0 also stores it in tout (and raw in the ring, with rings)
template<class U> DEV void sources(const Glue& g, int i, int s, const Tok& k, U raw8, bool fresh, bool rings, float (&z)[7][8]) {
    const int ns = g.nsrc, nm = g.nmsg; const size_t at = (size_t)i * C; float h[8]; UNROLL for (int c = 0; c < 8; c++) h[c] = 0;
        if (fresh) {
            float u[4][8], w[4][8]; UNROLL for (int lag = 0; lag < 4; lag++) get8(g.tw + lag * C, w[lag]); raw8(i, u[0]); UNROLL for (int lag = 1; lag < 4; lag++) past8(raw8, g.tring, k, i, lag, u[lag]); if (g.tr) get8(g.tr + at, h);
            UNROLL for (int c = 0; c < 8; c++) { float v = (w[0][c] + 1.f) * u[0][c]; UNROLL for (int lag = 1; lag < 4; lag++) v = MAD(w[lag][c], u[lag][c], v); h[c] = MAD(v, 0.4472135954999579f, h[c]); }
            if (s == 0) { put8(g.tout + at, h); if (rings && k.live) put8(g.tring + ((size_t)k.slot * RING + k.pos % RING) * C, u[0]); }
        }
        UNROLL for (int q = 0; q < 7; q++) { const float* p = q < 5 ? (q < ns ? g.src[q] : nullptr) : (q - 5 < nm ? g.msg[q - 5] : nullptr); if (p && !(p == g.tout && fresh)) get8(p + at, z[q]); else UNROLL for (int c = 0; c < 8; c++) z[q][c] = p ? h[c] : 0.f; }
}
// their dots with the queries of stream s -> a[0..4], a[20..21], and with each other -> the other places, see gram()
DEV void dots(const Glue& g, int s, const float (&z)[7][8], float (&a)[32][1]) {
    float aq[8], mq[8]; UNROLL for (int c = 0; c < 8; c++) aq[c] = mq[c] = 0.f; if (g.aq[s]) get8(g.aq[s], aq); if (g.nmsg) get8(g.mq[s], mq); UNROLL for (int q = 0; q < 32; q++) a[q][0] = 0;
    UNROLL for (int c = 0; c < 8; c++) {
        UNROLL for (int p = 0; p < 5; p++) { a[p][0] = MAD(aq[c], z[p][c], a[p][0]); UNROLL for (int q = p; q < 5; q++) a[gram(p, q)][0] = MAD(z[p][c], z[q][c], a[gram(p, q)][0]); }
        a[20][0] = MAD(mq[c], z[5][c], a[20][0]); a[21][0] = MAD(mq[c], z[6][c], a[21][0]); a[22][0] = MAD(z[5][c], z[5][c], a[22][0]); a[23][0] = MAD(z[5][c], z[6][c], a[23][0]); a[24][0] = MAD(z[6][c], z[6][c], a[24][0]);
    }
}
// y = mix of the raw block states, ms = mix of the raw messages
DEV void mix(const float (&z)[7][8], const float* co, float (&y)[8], float (&ms)[8]) {
    UNROLL for (int c = 0; c < 8; c++) { y[c] = 0; UNROLL for (int q = 0; q < 5; q++) y[c] = MAD(co[q], z[q][c], y[c]); ms[c] = fmaf(co[6], z[6][c], co[5] * z[5][c]); }   // fmaf: the compiler must not choose which product is rounded, or the widths would differ in the last bit
}
// Attention residual of token i, stream s, in one block: threads 0..287 have 8 channels each, more threads only wait. co = shared [16], see coefs(). sm: 64 + 512 floats of scratch. fresh, rings: see sources()
template<class U> DEV void mix_sources(const Glue& g, int i, int s, const Tok& k, U raw8, bool fresh, bool rings, float* sm, float* co, float (&y)[8], float (&ms)[8]) {
    const int T = threadIdx.x; const bool on = T < C / 8; float z[7][8]; float *Q = sm, *R = sm + 64;
    if (on) { float a[32][1]; sources(g, i, s, k, raw8, fresh, rings, z); dots(g, s, z, a); bfly<32, 32, 1>(a); R[row32()] = a[0][0]; }
    __syncthreads(); if (T < 32) { float t = 0; UNROLL for (int q = 0; q < 9; q++) t += R[q * 32 + T]; Q[T] = t; } __syncthreads(); if (T == 0) coefs(g, s, Q, co); __syncthreads();
    if (on) mix(z, co, y, ms);
}
#else
// Attention residual of token i, stream s, in one block: threads 0..287 have 8 channels each, more threads only wait. y = mix of the raw block states, ms = mix of the raw messages, co = shared [16], see coefs(). sm: 64 + 512 floats of scratch.
// fresh: the newest source is tr + convolution of raw8(token, v), stream 0 also stores it in tout (and raw in the ring, with rings)
template<class U> DEV void mix_sources(const Glue& g, int i, int s, const Tok& k, U raw8, bool fresh, bool rings, float* sm, float* co, float (&y)[8], float (&ms)[8]) {
    const int T = threadIdx.x, ns = g.nsrc, nm = g.nmsg; const bool on = T < C / 8; const size_t at = (size_t)i * C; float z[7][8], a[32][1], h[8]; float *Q = sm, *R = sm + 64;
    if (on) {
        UNROLL for (int c = 0; c < 8; c++) h[c] = 0;
        if (fresh) {
            float u[4][8], w[4][8]; UNROLL for (int lag = 0; lag < 4; lag++) get8(g.tw + lag * C, w[lag]); raw8(i, u[0]); UNROLL for (int lag = 1; lag < 4; lag++) past8(raw8, g.tring, k, i, lag, u[lag]); if (g.tr) get8(g.tr + at, h);
            UNROLL for (int c = 0; c < 8; c++) { float v = (w[0][c] + 1.f) * u[0][c]; UNROLL for (int lag = 1; lag < 4; lag++) v = w[lag][c] * u[lag][c] + v; h[c] = v * 0.4472135954999579f + h[c]; }
            if (s == 0) { put8(g.tout + at, h); if (rings && k.live) put8(g.tring + ((size_t)k.slot * RING + k.pos % RING) * C, u[0]); }
        }
        UNROLL for (int q = 0; q < 7; q++) { const float* p = q < 5 ? (q < ns ? g.src[q] : nullptr) : (q - 5 < nm ? g.msg[q - 5] : nullptr); if (p && !(p == g.tout && fresh)) get8(p + at, z[q]); else UNROLL for (int c = 0; c < 8; c++) z[q][c] = p ? h[c] : 0.f; }
        float aq[8], mq[8]; UNROLL for (int c = 0; c < 8; c++) aq[c] = mq[c] = 0.f; if (g.aq[s]) get8(g.aq[s], aq); if (nm) get8(g.mq[s], mq); UNROLL for (int q = 0; q < 32; q++) a[q][0] = 0;
        UNROLL for (int c = 0; c < 8; c++) {
            UNROLL for (int p = 0; p < 5; p++) { a[p][0] += aq[c] * z[p][c]; UNROLL for (int q = p; q < 5; q++) a[gram(p, q)][0] += z[p][c] * z[q][c]; }
            a[20][0] += mq[c] * z[5][c]; a[21][0] += mq[c] * z[6][c]; a[22][0] += z[5][c] * z[5][c]; a[23][0] += z[5][c] * z[6][c]; a[24][0] += z[6][c] * z[6][c];
        }
        bfly<32, 32, 1>(a); R[row32()] = a[0][0];
    }
    __syncthreads(); if (T < 32) { float t = 0; UNROLL for (int q = 0; q < 9; q++) t += R[q * 32 + T]; Q[T] = t; } __syncthreads(); if (T == 0) coefs(g, s, Q, co); __syncthreads();
    if (on) UNROLL for (int c = 0; c < 8; c++) { y[c] = 0; UNROLL for (int q = 0; q < 5; q++) y[c] += co[q] * z[q][c]; ms[c] = fmaf(co[6], z[6][c], co[5] * z[5][c]); }   // fmaf: the compiler must not choose which product is rounded, or the widths would differ in the last bit
}
#endif
// y x f x weight of the norm = normalised input; side products (sinks / taps) -> so[32] if the stream has them. sm: 288 floats of scratch
DEV void finish_stream(const Glue& g, int s, float f, float* sm, float (&y)[8], float* so) { if (threadIdx.x < C / 8) { float w[8]; get8(g.ln[s], w); UNROLL for (int c = 0; c < 8; c++) y[c] *= f * w[c]; } if (g.side[s] && so) side32<9, true>(g.side[s], y, sm, so); }
// Message gates of a whole step as tasks of one warp, dealt out over all blocks; the weights are decoded once for N tokens. down: D x Y and D x MS (32 rows x 256 inputs a task) -> PD. A grid_sync. up: F and G for 32 channels -> gated mix in Y, squares in P1
// Tasks of one warp are dealt out like cards: first one to every block, then the second .. A warp's first task is rank(..), its next ones follow in steps of deal_step. The first `busy` blocks still finish the stage before: they come last or, with idle = true, get nothing
DEV int deal_step(int busy, bool idle) { return (gridDim.x - (idle ? busy : 0)) * (blockDim.x / 32); }
DEV int rank(int busy, bool idle) { const int G = gridDim.x, b = blockIdx.x - busy; return b < 0 ? (idle ? 1 << 30 : warp() * G + b + G) : warp() * (idle ? G - busy : G) + b; }
// wait() = the barrier in front of this stage: the weights of a warp's first task are asked for before it
// A task = one piece of weights for N tokens (passes = how many times N: these are separate tasks)
template<int N, class A> DEV void gate_down(const Glue& g, const Parts& p, int m, int passes, int busy, bool idle, A wait) {
    const int l = lane(), step = deal_step(busy, idle), me = rank(busy, idle), one = g.S * 36, all = one * passes; uint4 v[16];
    auto load = [&](int q) { if (q < all) { const int k = q % one; const uint4* d = g.D[k / 36] + k % 36 * 512 + l; UNROLL for (int b = 0; b < 16; b++) v[b] = d[b * 32]; } };
    load(me); wait();
    for (int q = me; q < all; q += step, load(q)) {
        const int k = q % one, t0 = q / one * N, s = k / 36, c = k % 36 / 2, row = (k & 1) * 32 + l; const half4 sc = ((const half4*)g.Ds[s])[k % 36 * 32 + l]; const float sd[4] = {__half2float(sc.x), __half2float(sc.y), __half2float(sc.z), __half2float(sc.w)};
        const float4* X = (const float4*)((c < 9 ? p.Y : p.MS) + s * C + c % 9 * 256);
        constexpr bool STAGE = N > 4; float4* I = (float4*)sm + warp() * 64 * N;      // many tokens: the inputs go to shared memory first, all asked for at once
        if (t0 < m) {
            if (STAGE) { float4 in[2 * N]; UNROLL for (int n = 0; n < 2 * N; n++) in[n] = X[(size_t)(min(t0 + n / 2, m - 1)) * 3 * (C / 4) + (n & 1) * 32 + l]; UNROLL for (int n = 0; n < 2 * N; n++) I[n * 32 + l] = in[n]; __syncwarp(); }
            float r[N]; UNROLL for (int t = 0; t < N; t++) r[t] = 0;
            UNROLL for (int q = 0; q < 4; q++) {
                float a[N]; UNROLL for (int t = 0; t < N; t++) a[t] = 0;
                UNROLL for (int j = 0; j < 16; j++) {
                    const uint4& u = v[q * 4 + (j >> 2)]; const u32 e = (j & 3) == 0 ? u.x : (j & 3) == 1 ? u.y : (j & 3) == 2 ? u.z : u.w; const float f[4] = {q8(e, 0), q8(e, 1), q8(e, 2), q8(e, 3)};
                    UNROLL for (int t = 0; t < N; t++) { const float4 x = STAGE ? I[t * 64 + q * 16 + j] : X[(size_t)(t0 + t) * 3 * (C / 4) + q * 16 + j]; a[t] = MAD(f[0], x.x, a[t]); a[t] = MAD(f[1], x.y, a[t]); a[t] = MAD(f[2], x.z, a[t]); a[t] = MAD(f[3], x.w, a[t]); }
                }
                UNROLL for (int t = 0; t < N; t++) r[t] = a[t] * sd[q] + r[t];
            }
            UNROLL for (int t = 0; t < N; t++) if (t0 + t < m) p.PD[(((t0 + t) * 3 + s) * 18 + c) * 64 + row] = r[t];
            if (STAGE) __syncwarp();
        }
    }
}
#if PREFILL                                                                    // the same for the second gate stage
// one task of gate_up: F and G for 32 channels (w) and N tokens; cv = the 64 inputs of F and G, two a lane, handed round by shuffles
template<int N> DEV void gate_rows(const Glue& g, const Parts& p, int m, int s, int w, int t0, const uint4 (&F)[4], const uint4 (&H)[4], const float (&cv)[2][N]) {
    const int l = lane(), ch = w * 32 + l; const float fs = __half2float(g.Fs[s][ch]), gs = __half2float(g.Gs[s][ch]); float f[N], q[N]; UNROLL for (int t = 0; t < N; t++) f[t] = q[t] = 0;
    UNROLL for (int b = 0; b < 4; b++) {
        const u32 fw[4] = {F[b].x, F[b].y, F[b].z, F[b].w}, gw[4] = {H[b].x, H[b].y, H[b].z, H[b].w};
        UNROLL for (int j = 0; j < 16; j++) { const float u = q8(fw[j >> 2], j & 3), v = q8(gw[j >> 2], j & 3); UNROLL for (int t = 0; t < N; t++) { const float x = __shfl_sync(~0u, cv[b >> 1][t], (b & 1) * 16 + j); f[t] = MAD(u, x, f[t]); q[t] = MAD(v, x, q[t]); } }
    }
    UNROLL for (int t = 0; t < N; t++) if (t0 + t < m) {
        const int at = (t0 + t) * 3 + s; float* Y = p.Y + (size_t)at * C + ch; const float y = fmaf(tanhf(q[t] * gs), p.MS[(size_t)at * C + ch], *Y * (1.f - tanhf(f[t] * fs))); *Y = y;
        float n = y * y; UNROLL for (int e = 1; e < 32; e <<= 1) n += __shfl_xor_sync(~0u, n, e); if (l == 0) p.P1[at * 72 + w] = n;
    }
}
// two of the 64 inputs of F and G for token `at` = token x 3 + stream: the 9 partial sums of both D products, times the norm factors
DEV void gate_inputs(const Parts& p, int at, float (&v)[2]) {
    const float a = p.co[at * 16 + 8], b = p.co[at * 16 + 9]; UNROLL for (int e = 0; e < 2; e++) { const float* P = p.PD + at * 18 * 64 + e * 32 + lane(); float x = 0, y = 0; UNROLL for (int c = 0; c < 9; c++) { x += P[c * 64]; y += P[(c + 9) * 64]; } v[e] = fmaf(y, b, x * a); }
}
template<int N, class A> DEV void gate_up(const Glue& g, const Parts& p, int m, int passes, A wait) {
    const int l = lane(), step = deal_step(0, false), me = rank(0, false), one = g.S * 72, all = one * passes; uint4 F[4], H[4];
    auto load = [&](int q) { if (q < all) { const int k = q % one, at = k % 72 * 128 + l; UNROLL for (int b = 0; b < 4; b++) { F[b] = g.F[k / 72][at + b * 32]; H[b] = g.G[k / 72][at + b * 32]; } } };
    load(me); wait();
    for (int q = me; q < all; q += step, load(q)) {
        const int k = q % one, t0 = q / one * N, s = k / 72;
        if (t0 < m) { float cv[2][N]; UNROLL for (int t = 0; t < N; t++) { float v[2]; gate_inputs(p, (t0 + t) * 3 + s, v); cv[0][t] = v[0]; cv[1][t] = v[1]; } gate_rows<N>(g, p, m, s, k % 72, t0, F, H, cv); }
    }
}
#else
template<int N, class A> DEV void gate_up(const Glue& g, const Parts& p, int m, int passes, A wait) {
    const int l = lane(), step = deal_step(0, false), me = rank(0, false), one = g.S * 72, all = one * passes; uint4 F[4], H[4];
    auto load = [&](int q) { if (q < all) { const int k = q % one, at = k % 72 * 128 + l; UNROLL for (int b = 0; b < 4; b++) { F[b] = g.F[k / 72][at + b * 32]; H[b] = g.G[k / 72][at + b * 32]; } } };
    load(me); wait();
    for (int q = me; q < all; q += step, load(q)) {
        const int k = q % one, t0 = q / one * N, s = k / 72, w = k % 72, ch = w * 32 + l; const float fs = __half2float(g.Fs[s][ch]), gs = __half2float(g.Gs[s][ch]);
        if (t0 < m) {
            float cv[2][N], f[N], q[N];                                       // the 64 inputs of F and G: two a lane, handed round by shuffles
            UNROLL for (int t = 0; t < N; t++) { f[t] = q[t] = 0; const int at = (t0 + t) * 3 + s; const float a = p.co[at * 16 + 8], b = p.co[at * 16 + 9]; UNROLL for (int e = 0; e < 2; e++) { const float* P = p.PD + at * 18 * 64 + e * 32 + l; float x = 0, y = 0; UNROLL for (int c = 0; c < 9; c++) { x += P[c * 64]; y += P[(c + 9) * 64]; } cv[e][t] = fmaf(y, b, x * a); } }
            UNROLL for (int b = 0; b < 4; b++) {
                const u32 fw[4] = {F[b].x, F[b].y, F[b].z, F[b].w}, gw[4] = {H[b].x, H[b].y, H[b].z, H[b].w};
                UNROLL for (int j = 0; j < 16; j++) { const float u = q8(fw[j >> 2], j & 3), v = q8(gw[j >> 2], j & 3); UNROLL for (int t = 0; t < N; t++) { const float x = __shfl_sync(~0u, cv[b >> 1][t], (b & 1) * 16 + j); f[t] = u * x + f[t]; q[t] = v * x + q[t]; } }
            }
            UNROLL for (int t = 0; t < N; t++) if (t0 + t < m) {
                const int at = (t0 + t) * 3 + s; float* Y = p.Y + (size_t)at * C + ch; const float y = fmaf(tanhf(q[t] * gs), p.MS[(size_t)at * C + ch], *Y * (1.f - tanhf(f[t] * fs))); *Y = y;
                float n = y * y; UNROLL for (int e = 1; e < 32; e <<= 1) n += __shfl_xor_sync(~0u, n, e); if (l == 0) p.P1[at * 72 + w] = n;
            }
        }
    }
}
#endif
DEV float gate_norm(const Parts& p, int at) { float n = 0; const float4* v = (const float4*)(p.P1 + at * 72); UNROLL for (int w = 0; w < 18; w++) { const float4 q = v[w]; n += q.x; n += q.y; n += q.z; n += q.w; } return rsqrtf(n / C + EPS); }
// ---- choosing tokens ----
DEV float gumbel(uint2 seed, u32 id) {                                        // noise that depends only on (seed, token): argmax(logit / T + noise) is a draw from softmax(logit / T)
    u32 a = id * 0x9E3779B1u ^ seed.x, b = seed.y + 0x7F4A7C15u; UNROLL for (int r = 0; r < 4; r++) { a += b; a ^= a >> 16; a *= 0x85EBCA6Bu; a ^= a >> 13; a *= 0xC2B2AE35u; a ^= a >> 16; b = b * 0x9E3779B1u + 0x1B873593u; }
#ifdef CARD_DRAW                                                             // head of a server with --card-draw. Without it the released noise and, byte for byte, the released kernels
    return -logf(-log1pf(-fminf(((float)a + .5f) * (1.f / 4294967296.f), 0x1.fffffep-1f)));          // 32 bits, not 23: tokens down to a probability of 1e-10 can be drawn. The limit: the 128 highest a would round up to 1, noise minus infinity. The same in Python: scheduler.noise
#else
    const float u = ((a >> 9) + .5f) * (1.f / 8388608.f); return -logf(-logf(u));
#endif
}
DEV u64 rank_key(float v, u32 id) { const u32 f = __float_as_uint(v); return ((u64)(f & 0x80000000u ? ~f : f | 0x80000000u) << 32) | (0xFFFFFFFFu - id); }   // larger logit first, then the smaller id
