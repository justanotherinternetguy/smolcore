// formats_gemv.cu : test and timing kernels of the **formats** part: one side of several experts times M activation vectors, for every expert format, with the same outer code, so that only the decoders differ.
// In:  w = bytes of all experts, off[e] = byte offset, alpha fp16 [E, 2304], x fp32 [E or 1, M, N] (xs = floats from one expert to the next, 0 = shared), cnt[e] = live inputs (FMT 6, 7), tab = 1,024 x int8x4 (FMT 0, 3)
// Out: y fp32 [E, M, 2304]. Launch grid (E, 18, 1), block 256.
// warp_gemv: 16 rows per warp on matrix units. Weights stay int8 (or fp16 for 3INST, E2M1 for FMT 5) and are never turned into fp32. int8 formats: activation = whole number in two signed 8-bit digits, x ~ (256 hi + lo) * max / 32639;
//            3INST: activation in fp16; FMT 5: activation in four E2M1 digits with UE4M3 scales. Layouts: engine/formats.py *_warp.
// simt_gemv: one row per lane through tile_dot / row_dot, the common decoder interface of trellis_hyb.cuh.
// dct_apply: x' = DCT-II(n) (signs * a) for .ncut3 tables.
// FMT 0 HYB, 1 3INST, 2 HotI8, 3 HotW16, 4 HotFp4, 5 HotNv4 (sm_120), 6 Tern by table, 7 Tern computed
// build: FMT=0 COLS=2304 TOKENS=1 RATE=5
// build: FMT=1 COLS=1152 TOKENS=4 RATE=7
// build: FMT=2 COLS=2304 TOKENS=1
// build: FMT=3 COLS=2304 TOKENS=1
// build: FMT=4 COLS=1152 TOKENS=1
// build sm_120a: FMT=5 COLS=2304 TOKENS=1
// build: FMT=6 COLS=1152 TOKENS=1
// build: FMT=7 COLS=1152 TOKENS=1
// Sources: PTX ISA 9.x (mma.sync fragments, block scaling), CUDA math API (cuda_fp16.h).
#include <cuda_fp16.h>
#include "trellis_hyb.cuh"
#include "trellis_3inst.cuh"
#include "ternary_ncut3.cuh"
#include "hot_fp4.cuh"
#ifndef RATE
#define RATE 4
#endif
constexpr int N = COLS, M = TOKENS, R = RATE;
#define F16X (FMT == 1)
#define NV4 (FMT == 5)
#define TERN (FMT >= 6)
constexpr int NB = F16X ? (M + 7) / 8 : NV4 ? (4 * M + 7) / 8 : (2 * M + 7) / 8;                   // groups of 8 activation columns
#define LANE (threadIdx.x & 31)
#define UNROLL _Pragma("unroll")
__device__ __forceinline__ void mma_s8k32(int* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
__device__ __forceinline__ void mma_s8k16(int* c, const unsigned* a, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};" : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b)); }
__device__ __forceinline__ void mma_f16(float* c, const unsigned* a, const unsigned* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
#if NV4
__device__ __forceinline__ void mma_nv4(float* c, const unsigned* a, const unsigned* b, unsigned sa, unsigned sb) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb)); }
#endif
#if FMT == 0
using Fmt = Hyb;
#elif FMT == 1
using Fmt = Inst3;
#elif FMT == 2
using Fmt = HotI8;
#elif FMT == 3
using Fmt = HotW16;
#elif FMT == 4
using Fmt = HotFp4;
#else
using Fmt = Tern;
#endif
template<class F> __device__ __forceinline__ typename F::Aux aux(const unsigned* t) { if constexpr (sizeof(typename F::Aux) == sizeof(void*)) return typename F::Aux{t}; else return typename F::Aux{}; }

struct Shared {
#if F16X
    __half d[M][N];
#elif NV4
    unsigned d[4 * M][N / 8]; unsigned char s[4 * M][N / 16];              // E2M1 digits, UE4M3 scales
#elif TERN
    signed char d[2 * M][N + 80];
#else
    signed char d[2 * M][N];
#endif
#if FMT == 0 || FMT == 3
    unsigned tab[1024];
#else
    unsigned tab[256];                                                      // read by FMT 6 only
#endif
    float mx[8];
};
// activation -> digits in shared memory; returns the factor to put back
__device__ float digits(Shared& S, const float* x, int n) {
    float a = 0.f;
    for (int i = threadIdx.x; i < N * M; i += blockDim.x) if (i % N < n) a = fmaxf(a, fabsf(x[i]));
    UNROLL for (int k = 16; k; k >>= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, k));
    if (LANE == 0) S.mx[threadIdx.x >> 5] = a;
    __syncthreads(); UNROLL for (int k = 0; k < 8; k++) a = fmaxf(a, S.mx[k]);
    if (a == 0.f) a = 1.f;
#if NV4
    // every digit: scale = smallest UE4M3 (1.mmm 2^(e-7)) so that the block's largest rest fits 6 * scale; code = nearest of 0 .5 1 1.5 2 3 4 6; the rest goes to the next digit
    const float f = 64.f / a;
    for (int i = threadIdx.x; i < N * M / 16; i += blockDim.x) {
        const int m = i / (N / 16), k = i % (N / 16); float r[16]; UNROLL for (int j = 0; j < 16; j++) r[j] = x[m * N + 16 * k + j] * f;
        UNROLL for (int d = 0; d < 4; d++) {
            float t = 0.f; UNROLL for (int j = 0; j < 16; j++) t = fmaxf(t, fabsf(r[j]));
            const unsigned u = __float_as_uint(t * (1.f / 6.f)) + 0xFFFFFu; int c = (int)(u >> 20) - (120 << 3); c = c < 8 ? 8 : c > 126 ? 126 : c; const float s = __uint_as_float((unsigned)(c + (120 << 3)) << 20), q = 1.f / s; unsigned w[2] = {0, 0};
            UNROLL for (int j = 0; j < 16; j++) {
                const float v = fabsf(r[j]) * q; const int b = v < 2.f ? (int)(2.f * v + .5f) : v < 2.5f ? 4 : v < 3.5f ? 5 : v < 5.f ? 6 : 7; const float g = b < 5 ? .5f * b : b == 5 ? 3.f : b == 6 ? 4.f : 6.f;
                w[j >> 3] |= ((unsigned)b | (r[j] < 0.f ? 8u : 0u)) << (4 * (j & 7)); r[j] -= copysignf(g * s, r[j]);
            }
            S.d[4 * m + d][2 * k] = w[0]; S.d[4 * m + d][2 * k + 1] = w[1]; S.s[4 * m + d][k] = (unsigned char)c;
        }
    }
    __syncthreads(); return 1.f / f;
#elif F16X
    for (int i = threadIdx.x; i < N * M; i += blockDim.x) S.d[i / N][i % N] = __float2half(x[i] / a);
    __syncthreads(); return a;
#else
    const float f = 32639.f / a; constexpr int NP = sizeof(S.d[0]);
    for (int i = threadIdx.x; i < NP * M; i += blockDim.x) { const int m = i / NP, k = i % NP, q = k < n ? __float2int_rn(x[m * N + k] * f) : 0, h = (q + 128) >> 8; S.d[2 * m][k] = (signed char)h; S.d[2 * m + 1][k] = (signed char)(q - (h << 8)); }
    __syncthreads(); return a / 32639.f;
#endif
}
#if FMT <= 1
constexpr int STEPS = N / 16, WORDS = (R * STEPS + 31) / 32, PAD = 32 * WORDS - R * STEPS;          // one lane's stream: a quarter of a row, right-aligned in WORDS words
__device__ __forceinline__ unsigned weights_hyb(const Shared& S, unsigned top) {
    const unsigned p = Hyb::mix(top), g = Hyb::rotate(S.tab[Hyb::index(p)], p), b = ((p >> 26) * 0x00204081u) & 0x01010101u, m = b * 255u;
    return (((g ^ m) & 0x7F7F7F7Fu) + b) ^ ((g ^ m) & 0x80808080u);                                  // negate marked bytes without a carry, also for 0
}
// CNT steps from step 0 of this chunk; w[h] = words -1 .. of row half h
template<int CNT, class C> __device__ __forceinline__ void chunk(const Shared& S, const uint2* __restrict__ p, unsigned (*w)[R + 2], int col, C (*acc)[4]) {
    constexpr int FIRST = PAD > 0, LAST = (PAD + R * CNT - 1) >> 5;
    UNROLL for (int i = FIRST; i <= LAST; i++) { const uint2 v = p[32 * i]; w[0][i + 1] = v.x; w[1][i + 1] = v.y; }
    const int n0 = LANE >> 2;
    #define TOP(h, t) ((((PAD + R * ((t) + 1) + 16) & 31) > 16) ? __funnelshift_l(w[h][((PAD + R * ((t) + 1) + 16) >> 5) + 1], w[h][(PAD + R * ((t) + 1) + 16) >> 5], (PAD + R * ((t) + 1) + 16) & 31) : w[h][(PAD + R * ((t) + 1) + 16) >> 5] << ((PAD + R * ((t) + 1) + 16) & 31))
#if F16X
    UNROLL for (int t = 0; t < CNT; t++) {
        __half2 a[4]; UNROLL for (int h = 0; h < 2; h++) Inst3::step(TOP(h, t), a[h], a[2 + h]);
        UNROLL for (int nb = 0; nb < NB; nb++) { const int m = 8 * nb + n0; const uint2 b = m < M ? *reinterpret_cast<const uint2*>(&S.d[m][col + 4 * t]) : make_uint2(0, 0); mma_f16(acc[nb], reinterpret_cast<unsigned*>(a), reinterpret_cast<const unsigned*>(&b)); }
    }
#else
    UNROLL for (int t = 0; t < CNT; t += 2) {
        unsigned a[4]; UNROLL for (int h = 0; h < 2; h++) { a[h] = weights_hyb(S, TOP(h, t)); a[2 + h] = weights_hyb(S, TOP(h, t + 1)); }
        UNROLL for (int nb = 0; nb < NB; nb++) { const int n = 8 * nb + n0; const uint2 b = n < 2 * M ? *reinterpret_cast<const uint2*>(&S.d[n][col + 4 * t]) : make_uint2(0, 0); mma_s8k32(acc[nb], a, reinterpret_cast<const unsigned*>(&b)); }
    }
#endif
    w[0][0] = w[0][R]; w[1][0] = w[1][R]; w[0][1] = w[0][R + 1]; w[1][1] = w[1][R + 1];
}
#endif

extern "C" __global__ void warp_gemv(const unsigned char* __restrict__ wt, const int* __restrict__ off, const __half* __restrict__ alpha, const float* __restrict__ x, float* __restrict__ y, const unsigned* __restrict__ tab, const int* __restrict__ cnt, int xs) {
    __shared__ __align__(16) Shared S;
    const int e = blockIdx.x, G = blockIdx.y * 8 + (threadIdx.x >> 5), g = LANE >> 2, c = LANE & 3;      // expert, group of 16 rows, row in the group (and + 8), column quarter
#if FMT == 0 || FMT == 3
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) S.tab[i] = tab[i];
#elif FMT == 6
    S.tab[threadIdx.x] = Tern::lut_entry(threadIdx.x);
#endif
    const int n = TERN ? cnt[e] : N; const float back = digits(S, x + (size_t)xs * e, n); const unsigned char* base = wt + (unsigned)off[e];
#if F16X || NV4
    float acc[NB][4];
#else
    int acc[NB][4];
#endif
    UNROLL for (int i = 0; i < NB * 4; i++) acc[i >> 2][i & 3] = 0;
#if FMT <= 1
    const uint2* p = reinterpret_cast<const uint2*>(base) + (size_t)G * WORDS * 32 + LANE; unsigned w[2][R + 2]; { uint2 l = p[32 * (WORDS - 1)]; w[0][0] = l.x; w[1][0] = l.y; }
    if (N == 1152) { w[0][0] = __shfl_xor_sync(~0u, w[0][0], 1); w[1][0] = __shfl_xor_sync(~0u, w[1][0], 1); }
    w[0][0] >>= PAD; w[1][0] >>= PAD;                                       // the free bits of word 0 already repeat the last PAD bits
    if (PAD > 0) { const uint2 v = p[0]; w[0][1] = v.x; w[1][1] = v.y; } else { w[0][1] = w[1][1] = 0; }
    int col = c * (N / 4);
    #pragma unroll 1
    for (int k = 0; k < STEPS / 32; k++) { chunk<32>(S, p, w, col, acc); p += 32 * R; col += 128; }
    chunk<STEPS % 32>(S, p, w, col, acc);
#elif FMT == 2
    const uint4* p = reinterpret_cast<const uint4*>(base) + (size_t)G * (N / 32) * 32 + LANE; const int col = c * (N / 4);
    #pragma unroll 4
    for (int j = 0; j < N / 32; j++) { const uint4 a = p[32 * j]; UNROLL for (int nb = 0; nb < NB; nb++) { const int m = 8 * nb + g; const uint2 b = m < 2 * M ? *reinterpret_cast<const uint2*>(&S.d[m][col + 8 * j]) : make_uint2(0, 0); mma_s8k32(acc[nb], reinterpret_cast<const unsigned*>(&a), reinterpret_cast<const unsigned*>(&b)); } }
#elif FMT == 3
    const uint2* p = reinterpret_cast<const uint2*>(base) + (size_t)G * (N / 32) * 32 + LANE; const int col = c * (N / 4); const HotW16::Aux ax{S.tab};
    #pragma unroll 4
    for (int j = 0; j < N / 32; j++) { const uint2 v = p[32 * j]; unsigned a[4] = {HotW16::dec(v.x, ax), HotW16::dec(v.y, ax), HotW16::dec(v.x >> 16, ax), HotW16::dec(v.y >> 16, ax)};
        UNROLL for (int nb = 0; nb < NB; nb++) { const int m = 8 * nb + g; const uint2 b = m < 2 * M ? *reinterpret_cast<const uint2*>(&S.d[m][col + 8 * j]) : make_uint2(0, 0); mma_s8k32(acc[nb], a, reinterpret_cast<const unsigned*>(&b)); } }
#elif FMT == 4
    // 4 matrix steps: 4 x uint2 of codes, then one 16-bit piece with the scales of 2 blocks x 2 rows
    constexpr int CB = 32 * 34; const unsigned char* q = base + (size_t)G * (N / 128) * CB; const int col = c * (N / 4);
    #pragma unroll 1
    for (int k = 0; k < N / 128; k++, q += CB) {
        const unsigned sc = reinterpret_cast<const unsigned short*>(q + 1024)[LANE];
        UNROLL for (int j = 0; j < 4; j++) { const uint2 v = reinterpret_cast<const uint2*>(q)[32 * j + LANE]; const unsigned s0 = (sc >> (4 * (j >> 1))) & 15u, s1 = (sc >> (8 + 4 * (j >> 1))) & 15u;
            unsigned a[4] = {HotFp4::dec(v.x, s0), HotFp4::dec(v.y, s1), HotFp4::dec(v.x >> 16, s0), HotFp4::dec(v.y >> 16, s1)};
            UNROLL for (int nb = 0; nb < NB; nb++) { const int m = 8 * nb + g; const uint2 b = m < 2 * M ? *reinterpret_cast<const uint2*>(&S.d[m][col + 32 * k + 8 * j]) : make_uint2(0, 0); mma_s8k32(acc[nb], a, reinterpret_cast<const unsigned*>(&b)); } }
    }
#elif FMT == 5
    constexpr int CB = 512 + 64; const unsigned char* q = base + (size_t)G * (N / 64) * CB;
    #pragma unroll 2
    for (int j = 0; j < N / 64; j++, q += CB) { const uint4 a = reinterpret_cast<const uint4*>(q)[LANE]; const unsigned sa = reinterpret_cast<const unsigned*>(q + 512)[g + 8 * (c & 1)];
        UNROLL for (int nb = 0; nb < NB; nb++) { const int m = 8 * nb + g; unsigned b[2] = {0, 0}, sb = 0; if (m < 4 * M) { b[0] = S.d[m][8 * j + c]; b[1] = S.d[m][8 * j + 4 + c]; sb = *reinterpret_cast<const unsigned*>(&S.s[m][4 * j]); } mma_nv4(acc[nb], reinterpret_cast<const unsigned*>(&a), b, sa, sb); } }
#else
    const int Q = (n + 79) / 80; const uint2* p = reinterpret_cast<const uint2*>(base) + (size_t)G * Q * 32 + LANE; const Tern::Aux ax = aux<Tern>(S.tab);
    #pragma unroll 1
    for (int k = 0; k < Q; k++) { const uint2 v = p[32 * k]; unsigned r[2][5];
        UNROLL for (int h = 0; h < 2; h++) if (FMT == 6) Tern::dec_lut(h ? v.y : v.x, ax, r[h]); else Tern::dec_calc(h ? v.y : v.x, r[h]);
        const int col = 80 * k + 20 * c;
        UNROLL for (int nb = 0; nb < NB; nb++) { const int m = 8 * nb + g; const bool on = m < 2 * M; const unsigned* d = reinterpret_cast<const unsigned*>(&S.d[on ? m : 0][col]);
            UNROLL for (int i = 0; i < 4; i += 2) { unsigned a[4] = {r[0][i], r[1][i], r[0][i + 1], r[1][i + 1]}, b[2] = {on ? d[i] : 0u, on ? d[i + 1] : 0u}; mma_s8k32(acc[nb], a, b); }
            unsigned a[2] = {r[0][4], r[1][4]}; mma_s8k16(acc[nb], a, on ? d[4] : 0u); } }
#endif
    constexpr float SC = FMT == 0 || FMT == 2 || FMT == 3 ? 1.f / 36.f : 1.f;
    UNROLL for (int h = 0; h < 2; h++) { const int row = 16 * G + g + 8 * h; const float f = back * SC * __half2float(alpha[(size_t)e * 2304 + row]); float* o = y + ((size_t)e * M) * 2304 + row;
        UNROLL for (int nb = 0; nb < NB; nb++) {
#if F16X
            UNROLL for (int i = 0; i < 2; i++) { const int m = 8 * nb + 2 * c + i; if (m < M) o[m * 2304] = f * acc[nb][2 * h + i]; }
#elif NV4
            float s = acc[nb][2 * h] + acc[nb][2 * h + 1]; s += __shfl_xor_sync(~0u, s, 1); const int m = 2 * nb + (c >> 1); if (m < M && !(c & 1)) o[m * 2304] = f * s;
#else
            const int m = 4 * nb + c; if (m < M) o[m * 2304] = f * (256.f * (float)acc[nb][2 * h] + (float)acc[nb][2 * h + 1]);
#endif
        } }
}

// one row per lane, fp32 activations, common decoder interface; up to M = 4 for N = 2304. Rows in file order: FMT 0, 1: 4 or 2 tiles of 18 R bytes; others: row_dot bytes, rowb bytes apart
extern "C" __global__ void simt_gemv(const unsigned char* __restrict__ wt, const int* __restrict__ off, const __half* __restrict__ alpha, const float* __restrict__ x, float* __restrict__ y, const unsigned* __restrict__ tab, const int* __restrict__ cnt, int xs, int rowb) {
#if FMT != 5 && TOKENS * COLS <= 9300                                       // fp32 activations must fit the 48 KB of shared memory
    __shared__ __align__(16) float sx[M][N + 20]; __shared__ unsigned st[1024]; const int e = blockIdx.x, n = TERN ? cnt[e] : N;
    for (int i = threadIdx.x; i < M * (N + 20); i += blockDim.x) { const int m = i / (N + 20), k = i % (N + 20); sx[m][k] = k < n ? x[(size_t)xs * e + m * N + k] : 0.f; }
    if (FMT == 0 || FMT == 3) for (int i = threadIdx.x; i < 1024; i += blockDim.x) st[i] = tab[i];
    __syncthreads();
    #pragma unroll 1
    for (int row = blockIdx.y * 128 + threadIdx.x; row < (blockIdx.y + 1) * 128; row += blockDim.x) {
        const unsigned char* p = wt + (unsigned)off[e] + (size_t)row * rowb; float acc[M] = {};
        const Fmt::Aux a = aux<Fmt>(st);
#if FMT == 0 || FMT == 1
        #pragma unroll 1
        for (int t = 0; t < N / 576; t++) Fmt::tile_dot<R, M>(reinterpret_cast<const unsigned short*>(p) + 9 * R * t, &sx[0][576 * t], N + 20, a, acc);
#else
        Fmt::row_dot<M>(p, &sx[0][0], N + 20, n, a, acc);
#endif
        UNROLL for (int m = 0; m < M; m++) y[((size_t)e * M + m) * 2304 + row] = acc[m] * Fmt::SCALE * __half2float(alpha[(size_t)e * 2304 + row]);
    }
#endif
}

// a fp32 [E, 1152] live units first, sg uint32 [E, 36] sign bits (1 = minus) -> out fp32 [E, 1152]. grid (E, B): block b makes every B-th coefficient. 2 cos(k (2i+1) pi / 2n) by the three-term recurrence, restarted exactly every 16 terms;
// the input is folded first (even coefficients need a[i] + a[n-1-i], odd ones the difference), so n / 2 terms per coefficient.
extern "C" __global__ void dct_apply(const float* __restrict__ a, const unsigned* __restrict__ sg, const int* __restrict__ cnt, float* __restrict__ out) {
    __shared__ float s[2][580]; const int e = blockIdx.x, n = cnt[e], hf = (n + 1) / 2;
    for (int i = threadIdx.x; i < hf; i += blockDim.x) {
        const int j = n - 1 - i; float u = a[e * 1152 + i], v = a[e * 1152 + j]; if ((sg[e * 36 + (i >> 5)] >> (i & 31)) & 1) u = -u; if ((sg[e * 36 + (j >> 5)] >> (j & 31)) & 1) v = -v;
        if (i == j) { s[0][i] = u; s[1][i] = 0.f; } else { s[0][i] = u + v; s[1][i] = u - v; }
    }
    __syncthreads(); const float q = 1.f / (2 * n);
    for (int k = threadIdx.x * gridDim.y + blockIdx.y; k < n; k += blockDim.x * gridDim.y) {
        const float* z = s[k & 1]; const float w = 2.f * cospif((2 * k) * q); float r = 0.f;
        for (int i = 0; i < hf; i += 16) {
            float c0 = cospif(((2 * i + 1) * k % (4 * n)) * q), c1 = cospif(((2 * i + 3) * k % (4 * n)) * q);
            #pragma unroll
            for (int j = 0; j < 16; j++) { if (i + j < hf) r += z[i + j] * c0; const float c2 = w * c1 - c0; c0 = c1; c1 = c2; }
        }
        out[e * 1152 + k] = r * sqrtf((k ? 2.f : 1.f) / n);
    }
}
