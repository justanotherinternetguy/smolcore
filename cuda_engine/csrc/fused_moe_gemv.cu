// Up to 16 tokens (steps) the engine loads csrc/fused_moe_step.cu instead, released-4's text, until released-6; of this file it uses the GROUPED build.
// fused_moe_gemv.cu : the expert part of one logical layer. Regime 1 (WIDTH tokens, 1..16) and, with -DGROUPED, regime 2 (any number of tokens).
//   In : x fp32 [m, 2304] normalised hidden states. Out: out fp32 [m, 2304] = sum over the 8 chosen experts of w x expert(x).
// Launches, in order: moe_score (router logits; rotated input as BYTES signed bytes per value), moe_topk or moe_topk_budget, moe_gu, moe_dn, moe_sum. Merged launches (top 8 with gate/up, output rows with their sum, or all in one with global waiting) were measured and are slower at every m.
//   expert(x) = D h,  h = 4 tanh(g / 4) sigmoid(g) 25 tanh(u / 25),  g, u = gate and up rows. Stored matrices are rotated: they are multiplied with Q^T x (signs, Hadamard, 9 x 9).
// One block fills one SM (grid = number of SMs), one warp decodes 16 rows; a tile that several tokens need is decoded once. Activations are fixed point with BYTES = 3 (24 bits) or 2 (16 bits) signed bytes, sums are exact integers.
// Sources: HF transformers models/inkling2_loop (Apache-2.0) for the arithmetic of router and experts, docs/FORMAT.md, PTX ISA (mma.sync m16n8k32), QTIP (arXiv:2406.11235) for the idea of the code.
// build: WIDTH=1
// build: WIDTH=2
// build: WIDTH=4
// build: WIDTH=8
// build: GROUPED=1
// build sm_120: GROUPED=1 BYTES=3 LOOKUP=0 COPIES=2 CHUNK=48 HALVES=1 PART=16 INDEX=0 TABLE4=1 STRAIGHT=0 -maxrregcount=128 -fmad=false
// build sm_120: GROUPED=1 BYTES=3 LOOKUP=0 COPIES=1 CHUNK=48 HALVES=1 PART=16 INDEX=0 TABLE4=0 TERN=1.22402644f -maxrregcount=128
#ifndef WIDTH
#define WIDTH 1
#endif
#include "trellis_hyb.cuh"
#ifdef TERN
#include "ternary_ncut3.cuh"
#endif
#define M WIDTH                          // tokens in the step (after the headers: they use M as a template parameter)
#define NB Cols::products(M)             // most mma products per pair of steps
#ifndef PAIRS
#define PAIRS (M == 1 ? 2 : 5 * M / 2)   // most hidden vectors one SM may need in moe_dn (engine/moe.py works it out from the number of SMs)
#endif
#ifdef TERN                              // cut files: output tables of 3 levels (rate code 11), TERN = size of a level (float)
#define DN_ROW 1216                      // bytes of one digit row in moe_dn: 15 words x 80 columns fit
#else
#define DN_ROW DIGITS(1152)
#endif
struct Side { unsigned off, meta, alpha, live; };   // off: first byte / 128 of the expert's tiles; meta: rate code (see HybWarp::words) | blocks of 16 rows << 8; alpha: first fp16 of its row sizes, 16 per block; live: ~0 for a whole expert; else gu: first entry of its unit list, dn: row of its kept-unit bits
                                                    // rate code 11 (dn): meta bits 16.. = kept units n, live = row where its unit list starts (fp16-sized entries: unit | sign << 15)
__device__ __forceinline__ int blocks(const Side& s) { return s.meta >> 8 & 255; }
__device__ __forceinline__ int grain(const Side& s) { return (s.meta & 15) == 11 ? 4 : 1; }          // blocks of 16 rows that make one unit of work: narrow 3-level tables are cheap
__device__ __forceinline__ float half2f(const unsigned short h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }

__device__ __forceinline__ bool kept(const Side& S, const unsigned* bits, int u) { return S.live == ~0u || bits[S.live * 36 + (u >> 5)] >> (u & 31) & 1; }   // cut units keep old values in hid: they count as 0

// Rounding. The compiler may round a * b + c once or twice, for every copy of a loop anew. The many-token kernels (GROUPED) therefore say it: fmaf by name, compiled with -fmad=false. They say exactly what the compiler had chosen, so the bits
// are those of the builds before that change (tests/moe_w22/same_code.py compares the machine code), not those of the steps, which keep released-4's kernels and its other router. Still the compiler's choice: builds for 3-level tables (TERN), because of one line in dct whose copies it rounds differently
#ifdef GROUPED
__device__ __forceinline__ float madd(float c, float a, float b) { return fmaf(a, b, c); }
__device__ __forceinline__ float one_plus_exp(float x) {                      // 1 + 2^k 2^f with one rounding; k is kept in the low bits of t, x log2(e) = k + f in two steps
    const float t = __fmaf_rd(__saturatef(fmaf(x, 0x1.77313ap-8f, .5f)), 252.f, 12582913.f), k = t - 12583039.f, f = fmaf(x, 0x1.4ae0cp-26f, fmaf(x, 0x1.715476p+0f, -k)), scale = __uint_as_float(__float_as_uint(t) << 23); float e; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(f));
    return fmaf(e, scale, 1.f);
}
#else
#define madd(c, a, b) ((c) + (a) * (b))
#define one_plus_exp(x) (1.f + expf(x))
#endif

// ---- fast Hadamard transform and 9 x 9 mix in shared memory: v[pairs][9 H] -> y = Q^T v (signs already applied, scale 1/sqrt(H) left to the caller)
template<int N> __device__ __forceinline__ void fly(float* r) {
    #pragma unroll
    for (int s = 1; s < N; s *= 2)
        #pragma unroll
        for (int i = 0; i < N; i++) if (!(i & s)) { const float a = r[i], b = r[i + s]; r[i] = a + b; r[i + s] = a - b; }
}
template<int N> __device__ __forceinline__ void pass(float* v, int len, int stride, int nt) {     // radix-N butterflies over index bits stride .. stride N / 2
    for (int j = threadIdx.x; j < len / N; j += nt) {
        const int lo = j % stride, b = (j / stride) * stride * N + lo; float r[N];
        #pragma unroll
        for (int i = 0; i < N; i++) r[i] = v[b + i * stride];
        fly<N>(r);
        #pragma unroll
        for (int i = 0; i < N; i++) v[b + i * stride] = r[i];
    }
}
struct Mat { float m[81]; __device__ __forceinline__ float operator[](int i) const { return m[i]; } };      // the 9 x 9 matrix as an argument by value, in constant memory: read through a pointer its 81 values filled 94 registers a thread, and only 2 blocks of moe_hrot fitted into an SM instead of 7
template<int H, class MAT> __device__ __forceinline__ void rotate(float* v, int pairs, const MAT& O, int nt) {
    pass<16>(v, pairs * 9 * H, 1, nt); __syncthreads(); pass<H / 16>(v, pairs * 9 * H, 16, nt); __syncthreads();
    for (int j = threadIdx.x; j < pairs * H; j += nt) {
        float* p = v + (j / H) * 9 * H + j % H; float a[9], b[9];
        #pragma unroll
        for (int i = 0; i < 9; i++) { a[i] = p[i * H]; b[i] = 0; }
        #pragma unroll
        for (int i = 0; i < 9; i++)
            #pragma unroll
            for (int c = 0; c < 9; c++) b[c] = madd(b[c], O[i * 9 + c], a[i]);
        #pragma unroll
        for (int i = 0; i < 9; i++) p[i * H] = b[i];
    }
    __syncthreads();
}
// largest |v| of each pair -> step size see Cols::TOP
__device__ __forceinline__ void peak(const float* v, int pairs, int len, unsigned* mx, int nt) {
    for (int p = threadIdx.x; p < pairs; p += nt) mx[p] = 0;
    __syncthreads();
    for (int p = 0; p < pairs; p++) { float a = 0; for (int i = threadIdx.x; i < len; i += nt) a = fmaxf(a, fabsf(v[p * len + i])); const unsigned w = __reduce_max_sync(~0u, __float_as_uint(a)); if (!(threadIdx.x & 31)) atomicMax(mx + p, w); }
    __syncthreads();
}
__device__ __forceinline__ void split(const float* v, float inv, unsigned (&o)[BYTES], int* sum = 0) {      // 4 values -> their signed bytes, highest digit first, order of the values reversed; sum: each digit's values are added to it
    #pragma unroll
    for (int d = 0; d < BYTES; d++) o[d] = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int q = __float2int_rn(v[k] * inv);
        #pragma unroll
        for (int d = BYTES - 1; d >= 0; d--) { const int c = (int)(signed char)q; o[d] |= (unsigned)(c & 255) << 8 * (3 - k); q = (q - c) >> 8; if (sum) sum[d] += c; }
    }
}

// ---- router logits on the tensor cores. x (not rotated) becomes BYTES signed bytes per value like every other activation; the router's bytes are 8-bit already, with one fp16 size per expert and 64 inputs.
// A block takes 8 tokens and 1 / PARTS of the experts. The 36 runs of 64 inputs are added in 4 parts of 9, always in the same order, so that a token gets the same bits at every width.
// q = signed bytes in mma order [8 sets of 16 experts][72 steps of 32 inputs][32 lanes][16 bytes] and sc [36][128], both from engine/moe.py (`router_layout`)
extern __shared__ __align__(128) char shared[];          // dynamic (more than the 48 KB that static variables may use, at most 99 KB on consumer Blackwell: Blackwell tuning guide); the host reads the sizes from *_BYTES
#ifdef GROUPED
enum { SEATS = 8, PARTS = 1 };
#else
enum { SEATS = least(M, 8), PARTS = 2 };
#endif
struct ScoreShared {
    alignas(128) signed char X[SEATS * BYTES * 2304 + 256]; float part[4][SEATS][128 / PARTS]; unsigned mx[SEATS];
    __device__ __forceinline__ signed char* row(int u, int d) { return X + (u * BYTES + d) * 2304 + (u & 3) * 32 + (u >> 2) * 128; }      // the 4 users of a product 32 bytes apart modulo 128: no bank conflicts
};
extern "C" { __constant__ int SCORE_BYTES = sizeof(ScoreShared); }
__device__ __forceinline__ void router(int b, int m, const float* x, const uint4* q, const unsigned short* sc, const float* bias, float* sel, float* sig) {
    ScoreShared& Z = *(ScoreShared*)shared; enum { B = Cols::products(SEATS), SETS = 8 / PARTS }; const int t = threadIdx.x, lane = t & 31, g = lane >> 2, m0 = b / PARTS * 8, from = b % PARTS * SETS, n = least(SEATS, m - m0); x += (size_t)m0 * 2304;
    peak(x, n, 2304, Z.mx, 512);
    for (int i = t; i < n * 576; i += 512) { const int j = i / 576, r = i % 576; unsigned o[BYTES]; split(x + 4 * i, Cols::TOP / fmaxf(__uint_as_float(Z.mx[j]), 1e-30f), o); for (int d = 0; d < BYTES; d++) ((unsigned*)Z.row(j, d))[r] = o[d]; }
    __syncthreads(); const signed char* y[B];
    #pragma unroll
    for (int k = 0; k < B; k++) y[k] = Z.row(Cols::user(k, g, n), Cols::digit(k, g, n)) + 8 * (lane & 3);
    for (int u = t >> 5; u < 4 * SETS; u += 16) {
        const int set = u >> 2, p = u & 3; float a[(SEATS + 3) / 4][2] = {}; int k[(SEATS + 3) / 4]; bool mine[(SEATS + 3) / 4];
        for (int run = 9 * p; run < 9 * p + 9; run++) {
            int c[B][4] = {};
            #pragma unroll
            for (int h = 2 * run; h < 2 * run + 2; h++) {
                const uint4 w = q[((from + set) * 72 + h) * 32 + lane];
                #pragma unroll
                for (int j = 0; j < B; j++) HybWarp::mma(c[j], w.x, w.y, w.z, w.w, *(const uint2*)(y[j] + 32 * h));
            }
            #pragma unroll
            for (int v = 0; v < (SEATS + 3) / 4; v++) {
                float s[2]; mine[v] = Cols::get(c, lane, n, v, k[v], s);
                #pragma unroll
                for (int i = 0; i < 2; i++) if (mine[v]) a[v][i] = madd(a[v][i], s[i], half2f(sc[run * 128 + (from + set) * 16 + 8 * i + g]));
            }
        }
        #pragma unroll
        for (int v = 0; v < (SEATS + 3) / 4; v++) if (mine[v]) { Z.part[p][k[v]][set * 16 + g] = a[v][0]; Z.part[p][k[v]][set * 16 + 8 + g] = a[v][1]; }
    }
    __syncthreads();
    for (int i = t; i < n * SETS * 16; i += 512) {
        const int j = i / (SETS * 16), r = i % (SETS * 16), e = from * 16 + r; const float a = ((Z.part[0][j][r] + Z.part[1][j][r]) + (Z.part[2][j][r] + Z.part[3][j][r])) * (fmaxf(__uint_as_float(Z.mx[j]), 1e-30f) / Cols::TOP), s = 1.f / one_plus_exp(-a);
        sig[(m0 + j) * 128 + e] = s; sel[(m0 + j) * 128 + e] = s + bias[e];
    }
}
#ifndef FLIGHT
#define FLIGHT 4                         // a thread asks for so many pieces of 16 bytes of a tile's inputs before it waits for the first
#endif
#ifndef INDEX
#define INDEX 0                          // 1 (many tokens): moe_gemm_gu reads its inputs straight from the tokens' rows, which then lie as [step of 32 inputs][digit][quarter of a tile][8 bytes]
#endif
#if TABLE4                               // the kernels that write digits also write 127 x the sum of each digit of a vector, see TABLE4 in trellis_hyb.cuh
#define SUMS(x) , x
#else
#define SUMS(x)
#endif
// ---- rotated input of token m, BYTES signed bytes per value; block 512
template<class MAT> __device__ __forceinline__ void turn(int m, const float* x, const signed char* sign, const MAT& O, unsigned* xd, float* xs SUMS(int* xz)) {
    __shared__ float v[2304]; __shared__ unsigned mx[1]; const int t = threadIdx.x;
#if TABLE4
    __shared__ int all[BYTES]; int sum[BYTES] = {}; if (t < BYTES) all[t] = 0;
#endif
    float h[5], g[5];                                              // all loads of a thread are under way together
    #pragma unroll
    for (int k = 0; k < 5; k++) { const int i = min(t + 512 * k, 2303); h[k] = x[(size_t)m * 2304 + i]; g[k] = sign[i]; }
    #pragma unroll
    for (int k = 0; k < 5; k++) if (t + 512 * k < 2304) v[t + 512 * k] = h[k] * g[k];
    __syncthreads(); rotate<256>(v, 1, O, 512); peak(v, 1, 2304, mx, 512);
    const float top = fmaxf(__uint_as_float(mx[0]), 1e-30f), inv = Cols::TOP / top;
    for (int i = t; i < 576; i += 512) {
        unsigned o[BYTES]; split(v + 4 * i, inv, o SUMS(sum));
        for (int d = 0; d < BYTES; d++) xd[m * (BYTES * 576) + (INDEX ? ((i / 144 * 18 + i % 36 / 2) * BYTES + d) * 8 + i % 144 / 36 * 2 + (i & 1) : d * 576 + i)] = o[d];
    }
    if (t == 0) xs[m] = top / Cols::TOP / 16.f;                    // 1 / sqrt(256)
#if TABLE4
    for (int d = 0; d < BYTES; d++) { const int w = __reduce_add_sync(~0u, sum[d]); if (!(t & 31)) atomicAdd(all + d, w); }
    __syncthreads(); if (t < BYTES) xz[m * BYTES + t] = 127 * all[t];
#endif
}
// up to 16 tokens both in one launch, grid (PARTS x ceil(m / 8) + m); many tokens: two launches, because the router's shared memory lets only one block at a time into an SM
#ifndef GROUPED
extern "C" __global__ void moe_score(const float* __restrict__ x, int m, const uint4* __restrict__ q, const unsigned short* __restrict__ sc, const float* __restrict__ bias, const signed char* __restrict__ sign, const float* __restrict__ O,
                                     float* __restrict__ sel, float* __restrict__ sig, unsigned* __restrict__ xd, float* __restrict__ xs) {
    const int b = blockIdx.x, all = (m + 7) / 8 * PARTS; if (b < all) router(b, m, x, q, sc, bias, sel, sig); else turn(b - all, x, sign, O, xd, xs);
}
#else
extern "C" __global__ void moe_score(const float* __restrict__ x, int m, const uint4* __restrict__ q, const unsigned short* __restrict__ sc, const float* __restrict__ bias, float* __restrict__ sel, float* __restrict__ sig) { router(blockIdx.x, m, x, q, sc, bias, sel, sig); }
extern "C" __global__ void moe_turn(const float* __restrict__ x, const signed char* __restrict__ sign, const Mat O, unsigned* __restrict__ xd, float* __restrict__ xs SUMS(int* __restrict__ xz)) { turn(blockIdx.x, x, sign, O, xd, xs SUMS(xz)); }
#endif

// ---- 8 experts per token and their weights (sum 8). grid (m), block 128
extern "C" __global__ void moe_topk(const float* __restrict__ sel, const float* __restrict__ sig, int* __restrict__ ids, float* __restrict__ w) {
    __shared__ float k[128]; __shared__ float top[8]; const int e = threadIdx.x, m = blockIdx.x; const float mine = k[e] = sel[m * 128 + e], s = sig[m * 128 + e]; __syncthreads();
    int r = 0; for (int i = 0; i < 128; i++) r += k[i] > mine || (k[i] == mine && i < e);
    if (r < 8) top[r] = s;
    __syncthreads();
    if (r < 8) { float a = 0; for (int i = 0; i < 8; i++) a += top[i]; ids[m * 8 + r] = e; w[m * 8 + r] = s / (a + 1e-20f) * 8.f; }
}

#if TABLE4
#define TABLE(tab) for (int i = threadIdx.x; i < 1024 * COPIES; i += blockDim.x) ((unsigned*)tab)[i] = HybWarp::shifted((unsigned)lut[i / COPIES]); const HybWarp::Aux aux{tab, (int)(threadIdx.x % COPIES)};
#define TABSIZE (512 * COPIES)
#elif LOOKUP == 0
#define TABLE(tab) for (int i = threadIdx.x; i < 1024 * COPIES; i += blockDim.x) tab[i] = lut[i / COPIES]; if (threadIdx.x < 64) ((unsigned*)(tab + 1024 * COPIES))[threadIdx.x] = HybWarp::select(threadIdx.x << 26); const HybWarp::Aux aux{tab, (int)(threadIdx.x % COPIES)};
#define TABSIZE (1024 * COPIES + 32)
#else
#define TABLE(tab) const HybWarp::Aux aux{lut, 0};
#define TABSIZE 1
#endif
// one block of 16 rows with T tiles: integer sums of the rows of this lane's group for the tokens in x
#ifdef HOT                                // hot experts in rate codes 9 and 10: compiled in only when asked for
#define HOTCASES(C) C(HOT)
#else
#define HOTCASES(C)
#endif
template<int T, int B> __device__ __forceinline__ void rows(int rate, const unsigned* p, int lane, const signed char* const* x, const HybWarp::Aux& a, int (*c)[4]) {
    #define CASE(R) case R: _Pragma("unroll 1") for (int t = 0; t < T; t++) { const signed char* y[B]; for (int k = 0; k < B; k++) y[k] = x[k] + 576 * t + 144 * (lane & 3); HybWarp::tile<R, B>(p + t * 32 * HybWarp::words(R), lane, y, a, c); } break;
    switch (rate) { CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) HOTCASES(CASE) }
    #undef CASE
}
#define DIGITS(n) ((n) + 32)             // bytes per digit row: 32 more, so that the digits of a value lie in different banks

#ifdef TERN
// 16 rows of a 3-level table, columns 560 a .. 560 a + 80 nw - 1 (nw <= 7 words a lane and row): word w of row pair i at p[(2 w + i) * 32 + lane], 20 trits, columns 20 nw q + 20 w ... of lane q
template<int B> __device__ __forceinline__ void tern(const unsigned* p, int nw, int lane, const signed char* const* x, int (*c)[4]) {
    const int from = 20 * nw * (lane & 3);
    for (int w = 0; w < nw; w++) {
        unsigned r[2][6]; Tern::dec_calc(p[2 * w * 32 + lane], r[0]); Tern::dec_calc(p[(2 * w + 1) * 32 + lane], r[1]); r[0][5] = r[1][5] = 0;
        #pragma unroll
        for (int s = 0; s < 6; s += 2)
            #pragma unroll
            for (int k = 0; k < B; k++) {
                const unsigned* y = (const unsigned*)(x[k] + from + 20 * w + 4 * s); const unsigned y0 = y[0], y1 = s < 4 ? y[1] : 0u;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(c[k][0]), "+r"(c[k][1]), "+r"(c[k][2]), "+r"(c[k][3]) : "r"(r[0][s]), "r"(r[1][s]), "r"(r[0][s + 1]), "r"(r[1][s + 1]), "r"(y0), "r"(y1));
            }
    }
}
// input of a 3-level table: y = DCT-II(n) (signs x kept hidden values), times sqrt(128) because the caller scales every vector by 1 / sqrt(128)
__device__ __forceinline__ void dct(float* y, const float* h, const unsigned short* list, int n, float* a, int nt) {
    for (int j = threadIdx.x; j < n; j += nt) { const unsigned u = list[j]; a[j] = u >> 15 ? -h[u & 0x7FFF] : h[u & 0x7FFF]; }
    __syncthreads(); const float scale = sqrtf(256.f / n);
    for (int i = threadIdx.x; i < n; i += nt) {
        float s = 0, re = 1, im = 0, cs, sn; sincospif((float)i / n, &sn, &cs);
        for (int j = 0; j < n; j++) {
            if (!(j & 31)) sincospif((float)((2 * j + 1) * i % (4 * n)) / (2 * n), &im, &re);
            s += re * a[j]; const float q = re * cs - im * sn; im = im * cs + re * sn; re = q;
        }
        y[i] = s * scale * (i ? 1.f : 0.70710678118654752f);
    }
    __syncthreads();
}
__device__ __forceinline__ bool is_tern(const Side& s) { return (s.meta & 15) == 11; }
__device__ __forceinline__ const unsigned short* tern_list(const Side& s, const unsigned* keep) { return (const unsigned short*)(keep + s.live * 36); }
#else
__device__ __forceinline__ bool is_tern(const Side&) { return false; }
#endif

// ================= regime 1: m = 1..16 =================
#ifndef GROUPED
// ---- work list of one step: experts in use, who uses them, and where their blocks of 16 rows start in the common count
struct Plan { int first[129]; unsigned short slot[128][M]; unsigned char n[128]; };   // expert e: rows blocks first[e] .. first[e + 1] - 1; users slot = token * 8 + place, n of them
__device__ __forceinline__ void plan(Plan& P, const int* ids, const Side* S) {
    const int e = threadIdx.x;
    if (e < 128) {
        int n = 0;
        for (int s = 0; s < 8 * M; s++) if (ids[s] == e) P.slot[e][n++] = s;
        P.n[e] = n; P.first[e + 1] = n ? blocks(S[e]) / grain(S[e]) : 0; if (!e) P.first[0] = 0;
    }
    __syncthreads();
    for (int d = 1; d < 128; d *= 2) { const int v = e < 128 ? P.first[e + 1] + (e >= d ? P.first[e + 1 - d] : 0) : 0; __syncthreads(); if (e < 128) P.first[e + 1] = v; __syncthreads(); }
}
__device__ __forceinline__ int owner(const Plan& P, int u, int lane) {        // expert that owns row block u; called by a whole warp
    int hit = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) if (P.first[lane + 32 * k] <= u && u < P.first[lane + 32 * k + 1]) hit = lane + 32 * k + 1;
    const unsigned b = __ballot_sync(~0u, hit != 0); return __shfl_sync(~0u, hit, __ffs(b) - 1) - 1;
}

enum { ROUND = M == 2 || M == 4 ? 4 : 2 };         // hidden vectors rotated at the same time in moe_dn
enum { KEEP = BYTES == 3 && M > 8 ? 2 : 4 };           // input tiles in shared memory at a time: 16 tokens of 3 bytes have room for half of them
struct GuPart { signed char X[M][BYTES][DIGITS(576 * KEEP)]; };
#ifndef ROTATED
#define ROTATED 0                        // 1: hidden vectors come rotated from moe_hrot, 0: every SM rotates the ones it needs
#endif
struct DnPart { signed char X[PAIRS][BYTES][DN_ROW]; float v[ROTATED ? 1 : ROUND * 1152], xs[PAIRS];
#ifdef TERN
    float a[1152];
#endif
    unsigned mx[ROUND], use[4]; Side own[PAIRS]; short pair[PAIRS], at[128]; int np, end; };
struct Front { unsigned long long tab[TABSIZE]; Plan P; };
struct Shared : Front { union alignas(16) { GuPart g; DnPart d; }; }; struct GuShared : Front { alignas(16) GuPart g; };   // one layout for all kernels of regime 1
extern "C" { __constant__ int GU_BYTES = sizeof(GuShared), DN_BYTES = sizeof(Shared); }
struct Range { int a, z; };                       // this SM's share of the row blocks: a run, so that few hidden vectors are needed
__device__ __forceinline__ Range share(int N) { return {(int)((long long)N * blockIdx.x / gridDim.x), (int)((long long)N * (blockIdx.x + 1) / gridDim.x)}; }

// as many products as the n users of this expert need, out of the sizes compiled: 1, 2, 3 (for BYTES 3), NB
#define ROWS(T, n) { const int k = Cols::products(n); if (NB == 1 || k == 1) rows<T, 1>(rate, p, lane, x, aux, c); else if (NB == 2 || k == 2) rows<T, least(NB, 2)>(rate, p, lane, x, aux, c); else if (BYTES == 3 && k == 3) rows<T, least(NB, 3)>(rate, p, lane, x, aux, c); else rows<T, NB>(rate, p, lane, x, aux, c); }
// ---- gate and up rows -> hidden values
__device__ __forceinline__ void gu_side(Shared& Z, const HybWarp::Aux& aux, const int* ids, const Side* S, const unsigned* tiles, const unsigned short* alpha, const unsigned short* live, const unsigned* xd, const float* xs, float* hid) {
    Plan& P = Z.P; auto& X = Z.g.X; const int t = threadIdx.x, lane = t & 31, wp = t >> 5, nt = blockDim.x;
    auto load = [&](int a) { for (int i = t; i < M * 144 * KEEP; i += nt) { const int m = i / (144 * KEEP), r = i % (144 * KEEP); for (int d = 0; d < BYTES; d++) ((unsigned*)X[m][d])[r] = xd[m * (BYTES * 576) + d * 576 + a * 144 + r]; } };      // tiles a .. a + KEEP - 1 of all tokens
    if (KEEP == 4) load(0);
    plan(P, ids, S); const Range R = share(P.first[128]);
    for (int u = R.a + wp; KEEP == 4 ? u < R.z : u - wp < R.z; u += nt >> 5) {
        const bool on = u < R.z; const int e = on ? owner(P, u, lane) : 0, blk = u - P.first[e], n = P.n[e], rate = S[e].meta & 15, g = lane >> 2; const signed char* x[NB]; int c[NB][4] = {};
        #pragma unroll
        for (int b = 0; b < NB; b++) x[b] = X[on ? P.slot[e][Cols::user(b, g, n)] >> 3 : 0][Cols::digit(b, g, n)];
        for (int a = 0; a < 4; a += KEEP) {
            if (KEEP < 4) { __syncthreads(); load(a); __syncthreads(); }
            if (!on) continue;
            const unsigned* p = tiles + (size_t)S[e].off * 32 + (size_t)(blk * 4 + a) * 32 * HybWarp::words(rate);
            ROWS(KEEP, n)
        }
        if (!on) continue;
        const float ag = half2f(alpha[S[e].alpha + blk * 16 + g]) * (1.f / 36.f), au = half2f(alpha[S[e].alpha + blk * 16 + 8 + g]) * (1.f / 36.f); const int unit = S[e].live == ~0u ? blk * 8 + g : live[S[e].live + blk * 8 + g];
        #pragma unroll
        for (int v = 0; v < (M + 3) / 4; v++) {
            int k; float y[2]; if (!Cols::get(c, lane, n, v, k, y)) continue;
            const int s = P.slot[e][k]; const float f = xs[s >> 3], G = y[0] * f * ag, U = y[1] * f * au;
            if (unit < 1152) hid[s * 1152 + unit] = 4.f * tanhf(G * .25f) / (1.f + expf(-G)) * 25.f * tanhf(U * .04f);
        }
    }
}
// ---- hidden values -> weighted output rows, one line per place; moe_sum adds them up in the order of the places
__device__ __forceinline__ void dn_side(Shared& Z, const HybWarp::Aux& aux, const int* ids, const float* w, const Side* S, const unsigned* tiles, const unsigned short* alpha, const unsigned* keep, const signed char* sign, const float* O, const float* hid, const unsigned* hd, const float* hs, float* part) {
    Plan& P = Z.P; DnPart& D = Z.d; const int t = threadIdx.x, lane = t & 31, nt = blockDim.x; plan(P, ids, S); const Range R = share(P.first[128]);
    if (t < 128) { const unsigned b = __ballot_sync(~0u, P.n[t] && P.first[t] < R.z && P.first[t + 1] > R.a); if (!lane) D.use[t >> 5] = b; }      // experts whose rows fall into this SM's share
    __syncthreads();
    for (int from = R.a; from < R.z; from = D.end) {        // as many experts at a time as have room for their hidden vectors: up to 8 tokens always all of them
    __syncthreads();
    if (t == 0) {
        int c = 0, end = from; bool room = true;
        for (int h = 0; h < 4 && room; h++) for (unsigned b = D.use[h]; b; b &= b - 1) {
            const int e = 32 * h + __ffs(b) - 1; if (P.first[e + 1] <= from) continue;
            if (c + P.n[e] > PAIRS) { room = false; break; }
            const Side s = S[e]; D.at[e] = c; end = min(R.z, P.first[e + 1]); for (int j = 0; j < P.n[e]; j++) { D.own[c] = s; D.pair[c++] = P.slot[e][j]; }
        }
        D.np = c; D.end = end;
    }
    __syncthreads(); const int n = D.np;
#if ROTATED                              // moe_hrot has rotated every hidden vector once: only copy the bytes
    for (int i = t; i < n * 288; i += nt) { const int q = i / 288, j = i % 288, s = D.pair[q]; for (int d = 0; d < BYTES; d++) ((unsigned*)D.X[q][d])[j] = hd[s * (BYTES * 288) + d * 288 + j]; }
    if (t < n) D.xs[t] = hs[D.pair[t]];
    __syncthreads();
#else
    for (int r = 0; r < n; r += ROUND) {
        const int c = n - r < ROUND ? n - r : ROUND;
        for (int i = t; i < c * 1152; i += nt) { const int s = D.pair[r + i / 1152], u = i % 1152; const Side& E = D.own[r + i / 1152]; D.v[i] = !is_tern(E) && kept(E, keep, u) ? hid[s * 1152 + u] * sign[u] : 0.f; }
        __syncthreads(); rotate<128>(D.v, c, O, nt);
#ifdef TERN
        for (int q = 0; q < c; q++) { const int s = D.pair[r + q]; const Side& E = D.own[r + q]; if (is_tern(E)) dct(D.v + q * 1152, hid + s * 1152, tern_list(E, keep), E.meta >> 16, D.a, nt); }
#endif
        peak(D.v, c, 1152, D.mx, nt);
        for (int i = t; i < c * 288; i += nt) { const int q = i / 288, j = i % 288; unsigned o[BYTES]; split(D.v + 4 * i, Cols::TOP / fmaxf(__uint_as_float(D.mx[q]), 1e-30f), o); for (int d = 0; d < BYTES; d++) ((unsigned*)D.X[r + q][d])[j] = o[d]; }
        if (t < c) D.xs[r + t] = fmaxf(__uint_as_float(D.mx[t]), 1e-30f) / Cols::TOP * 0.08838834764831845f;    // 1 / sqrt(128)
        __syncthreads();
    }
#endif
    for (int u = from + (t >> 5); u < D.end; u += nt >> 5) {
        const int e = owner(P, u, lane), ne = P.n[e], rate = S[e].meta & 15, g = lane >> 2; const signed char* x[NB];
        #pragma unroll
        for (int b = 0; b < NB; b++) x[b] = D.X[D.at[e] + Cols::user(b, g, ne)][Cols::digit(b, g, ne)];
        for (int blk = (u - P.first[e]) * grain(S[e]), end = blk + grain(S[e]); blk < end; blk++) {
        int c[NB][4] = {}; float unit = 1.f / 36.f;
#ifdef TERN
        if (rate == 11) {
            const int nw = ((S[e].meta >> 16) + 79) / 80; unit = TERN;
            for (int a = 0; a < nw; a += 7) { const signed char* y[NB]; for (int q = 0; q < NB; q++) y[q] = x[q] + 80 * a; const unsigned* p = tiles + (size_t)S[e].off * 32 + (size_t)(blk * nw + a) * 64; const int f = least(7, nw - a); const int k = Cols::products(ne); if (NB == 1 || k == 1) tern<1>(p, f, lane, y, c); else if (BYTES == 3 && k <= 3) tern<least(NB, 3)>(p, f, lane, y, c); else tern<NB>(p, f, lane, y, c); }
        } else
#endif
        {
        const unsigned* p = tiles + (size_t)S[e].off * 32 + (size_t)blk * 2 * 32 * HybWarp::words(rate);
        ROWS(2, ne)
        }
        const float al[2] = {half2f(alpha[S[e].alpha + blk * 16 + g]) * unit, half2f(alpha[S[e].alpha + blk * 16 + 8 + g]) * unit};
        #pragma unroll
        for (int v = 0; v < (M + 3) / 4; v++) {
            int k; float y[2]; if (!Cols::get(c, lane, ne, v, k, y)) continue;
            const int s = P.slot[e][k];
            #pragma unroll
            for (int i = 0; i < 2; i++) part[s * 2304 + blk * 16 + 8 * i + g] = y[i] * D.xs[D.at[e] + k] * al[i] * w[s];
        }
        }
    }
    __syncthreads();
    }
}
// ---- top 8 of all tokens and the expert budget in one launch, instead of moe_topk. grid 1, block 1024
// ctl: the engine's int32 block; ctl[2] = C > 0 keeps at most C (8 or more) different experts for the step, same rule as csrc/moe_spec_verify.cu (after MoE-Spec, arXiv:2602.16052): protected are all experts of
// exact tokens (bits of ctl[6]) and every token's best one, then the highest sums of weights; each token takes its 8 best of the kept ones, weights again sum to 8. ctl[1] = tokens in the step, ctl[8] = bits of the real ones
// among them (0: all). The other rows are padding: they score and protect nothing and choose among the kept experts, so they cause no extra work
extern "C" __global__ void moe_topk_budget(const float* __restrict__ sel, const float* __restrict__ sig, const int* __restrict__ ctl, int* __restrict__ ids, float* __restrict__ w) {
    __shared__ float key[M][128], value[M][128], sum[128], best[M][8]; __shared__ int id[M][8]; __shared__ unsigned char in[128], next[128];
    const int t = threadIdx.x, nt = blockDim.x, C = M > 1 ? ctl[2] : 0; const unsigned real = (ctl[8] ? (unsigned)ctl[8] : ~0u) & (ctl[1] < M ? (1u << ctl[1]) - 1u : ~0u), exact = (unsigned)ctl[6] & real;
    for (int i = t; i < 128 * M; i += nt) { key[i >> 7][i & 127] = sel[i]; value[i >> 7][i & 127] = sig[i]; }
    if (t < 128) in[t] = 1;
    for (int round = 0; round < (C > 0 ? 2 : 1); round++) {      // round 1: again, among the kept experts only
        __syncthreads();
        for (int i = t; i < 128 * M; i += nt) {
            const int m = i >> 7, e = i & 127; if ((round && (exact >> m & 1)) || !in[e]) continue;
            const float* k = key[m]; const float v = k[e]; int r = 0;
            #pragma unroll 8
            for (int j = 0; j < 128; j++) r += in[j] && (k[j] > v || (k[j] == v && j < e));
            if (r < 8) { id[m][r] = e; best[m][r] = value[m][e]; }
        }
        __syncthreads();
        if (C <= 0 || round) break;
        if (t < 128) {                                           // sum of weights of expert t over the tokens, places in order
            float s = 0; bool first = false, any = false;
            for (int m = 0; m < M; m++) if (real >> m & 1) {
                float a = 0, mine = 0; bool hit = false; for (int k = 0; k < 8; k++) { a += best[m][k]; if (id[m][k] == t) { mine = best[m][k]; hit = true; } }
                if (hit) { any = true; s += mine / (a + 1e-20f) * 8.f; if ((exact >> m & 1) || id[m][0] == t) first = true; }
            }
            sum[t] = first ? 1e6f + s : any ? s : -1.f;
        }
        __syncthreads();
        if (t < 128) { const float v = sum[t]; int r = 0; for (int j = 0; j < 128; j++) r += sum[j] > v || (sum[j] == v && j < t); next[t] = v >= 1e6f || (v >= 0.f && r < (C < 8 ? 8 : C)); }
        __syncthreads(); if (t < 128) in[t] = next[t];
    }
    if (t < 8 * M) { float a = 0; for (int j = 0; j < 8; j++) a += best[t >> 3][j]; ids[t] = id[t >> 3][t & 7]; w[t] = best[t >> 3][t & 7] / (a + 1e-20f) * 8.f; }
}

// ---- gate/up and output side. grid (SMs), block (32 x warps) for moe_gu and moe_dn
extern "C" __global__ void moe_gu(const int* __restrict__ ids, const Side* __restrict__ S, const unsigned* __restrict__ tiles, const unsigned short* __restrict__ alpha, const unsigned short* __restrict__ live, const unsigned long long* __restrict__ lut,
                                  const unsigned* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ hid) { Shared& Z = *(Shared*)shared; TABLE(Z.tab) gu_side(Z, aux, ids, S, tiles, alpha, live, xd, xs, hid); }
extern "C" __global__ void moe_dn(const int* __restrict__ ids, const float* __restrict__ w, const Side* __restrict__ S, const unsigned* __restrict__ tiles, const unsigned short* __restrict__ alpha, const unsigned* __restrict__ keep, const unsigned long long* __restrict__ lut,
                                  const signed char* __restrict__ sign, const float* __restrict__ O, const float* __restrict__ hid, const unsigned* __restrict__ hd, const float* __restrict__ hs, float* __restrict__ part) { Shared& Z = *(Shared*)shared; TABLE(Z.tab) dn_side(Z, aux, ids, w, S, tiles, alpha, keep, sign, O, hid, hd, hs, part); }

#else
// ================= regime 2: many tokens (prompt reading), grouped by expert =================
// moe_score, moe_topk, moe_group, moe_gemm (side 0), moe_hrot, moe_gemm (side 1), moe_sum. A tile is decoded once for up to CHUNK tokens; the products run on the tensor cores.
#ifndef CHUNK
#define CHUNK (BYTES == 3 ? 48 : 64)     // most users per decoded tile, a multiple of 8
#endif
#ifndef HALVES
#define HALVES 1                         // 2: the inputs of a tile come in two halves, so shared memory (CHUNK x BYTES x 576 / HALVES bytes + table) has room for twice the users; not for 3-level tables
#endif
#ifndef PART
#define PART 16                          // blocks of 16 rows (= warps) per job; 32 x PART threads of up to 65,536 / (32 x PART) registers fill an SM
#endif
#ifndef STRAIGHT                         // 1: moe_hrot writes the hidden vectors in the order in which moe_gemm_dn reads them, so every warp loads its inputs itself: no copies, no waiting, no limit by shared memory. Not for 3-level tables
#ifdef TERN
#define STRAIGHT 0
#else
#define STRAIGHT 1
#endif
#endif
struct Groups { int first[129], order[128], next[2], set[129]; };   // set: number of the first set of 8 users of expert e (STRAIGHT); expert e: users list[first[e] .. first[e + 1] - 1]; order: experts with most users first, so that short jobs fill the end of a layer; next = work counters of the two sides
__device__ __forceinline__ int jobs(int n, int blocks) { return ((n + CHUNK - 1) / CHUNK) * ((blocks + PART - 1) / PART); }

// ---- users of every expert (order inside a group does not matter: sums are exact integers, results are stored by place). grid 1, block 1024
extern "C" __global__ void moe_group(const int* __restrict__ ids, int m, Groups* __restrict__ G, int* __restrict__ list, int* __restrict__ at) {      // at[place] = its number among the users of its expert
    __shared__ int n[128], p[129], f[128]; const int t = threadIdx.x; if (t < 128) n[t] = 0;
    __syncthreads(); for (int i = t; i < 8 * m; i += 1024) atomicAdd(n + ids[i], 1);
    __syncthreads(); if (t < 128) { int r = 0; for (int e = 0; e < 128; e++) r += n[e] > n[t] || (n[e] == n[t] && e < t); G->order[r] = t; }
    if (t == 0) { int a = 0, b = 0; for (int e = 0; e < 128; e++) { p[e] = a; G->set[e] = b; a += n[e]; b += (n[e] + 7) / 8; } p[128] = a; G->set[128] = b; G->next[0] = G->next[1] = 0; }
    __syncthreads(); if (t < 129) G->first[t] = p[t]; if (t < 128) f[t] = p[t];
    __syncthreads(); for (int i = t; i < 8 * m; i += 1024) { const int q = atomicAdd(p + ids[i], 1); list[q] = i; at[i] = q - f[ids[i]]; }
}
// STRAIGHT: sets of 8 users, a set = [36 steps of 32 inputs][products][32 lanes][8 bytes], so one read of a warp is 256 bytes in a row
enum { KINDS = Cols::products(8), READ = 256, SET = 36 * KINDS * READ };
// where digit d of user u (of n in the same group) goes: product k of its set and column g, the inverse of Cols::user and Cols::digit
__device__ __forceinline__ void place(int u, int d, int n, int& k, int& g) {
    if (BYTES == 3 && n <= 2) { k = 0; g = 4 * u + d; return; }
    const int z = BYTES * (u >> 2 & 1) + d; k = z >> 1; g = 2 * (u & 3) + (z & 1);
}
// Digit rows without gaps, HALVES 1: a warp reads 8 columns x 4 quarters of a row (144 bytes apart), 8 bytes each: every bank (32 x 4 bytes) is hit exactly twice if the rows of the 4 users of a product start at
// 0, 64, 8, 72 bytes modulo 128. So even users come first, rows of users u and u + 2 alternating (576 = 4 x 128 + 64), odd users the same way 8 bytes further on. HALVES 2: quarters are 72 bytes apart, the starts
// 0, 32, 64, 96 do it: rows of 4 users one after another (288 = 2 x 128 + 32). In both, the next 8 users lie SPAN bytes further on
enum { WIDE = 576 / HALVES, SPAN = 4 * HALVES * BYTES * WIDE };
struct GemmFront { unsigned long long tab[TABSIZE]; int first[129], job, e, from, slot[CHUNK] SUMS(high[CHUNK * BYTES]); };      // high: how much too high the sums of a user's digit are
struct GemmShared : GemmFront {
    alignas(128) signed char X[CHUNK * BYTES * WIDE + 16];
    __device__ __forceinline__ signed char* row(int u, int d) {
        return HALVES == 2 ? X + WIDE * ((u & 3) + 4 * ((u >> 2) * BYTES + d)) : X + (u & 1) * (CHUNK / 2 * BYTES * 576 + 8) + 576 * ((u >> 1 & 1) + 2 * ((u >> 2) * BYTES + d));
    }
};
static_assert(CHUNK % 8 == 0 && CHUNK / 2 * BYTES * 576 % 128 == 0, "start of the odd users' rows");
extern "C" { __constant__ int GEMM_BYTES = INDEX ? sizeof(GemmFront) : sizeof(GemmShared), STRAIGHT_BYTES = STRAIGHT ? sizeof(GemmFront) : sizeof(GemmShared); }      // moe_gemm_gu, moe_gemm_dn
// Where a tile's inputs come from. get(k, b): this lane's 8 bytes of product k at step b of the present half; half(h): bring the next half
template<class Load> struct Copied { const signed char* const* x; const Load& load;             // x[k] = this lane's column of product k of the first 8 users; load waits for all warps
    __device__ __forceinline__ void half(int h) const { load(h); }
    __device__ __forceinline__ uint2 get(int k, int h, int b) const { return *(const uint2*)(x[k % KINDS] + k / KINDS * SPAN + 8 * b); } };
struct InOrder { const char* p;                                                              // p = this lane's bytes of the group's first product at the tile's first step
    __device__ __forceinline__ void half(int) const {}
    __device__ __forceinline__ uint2 get(int k, int h, int b) const { return *(const uint2*)(p + k / KINDS * SET + ((b + h * (18 / HALVES)) * KINDS + k % KINDS) * READ); } };
struct ByToken { const char* p; const unsigned* at;                                            // at[k] = this lane's column of product k in its token's row, tile's first step
    __device__ __forceinline__ void half(int) const {}
    __device__ __forceinline__ uint2 get(int k, int h, int b) const { return *(const uint2*)(p + at[k] + (b + h * (18 / HALVES)) * (32 * BYTES)); } };
template<int R, int B, class From> __device__ __forceinline__ void onetile(const unsigned* p, int lane, const HybWarp::Aux& a, int (*c)[4], const From& x) {
    const HybWarp::Lane<R> l(p, lane);
    #pragma unroll
    for (int h = 0; h < HALVES; h++) {
        if (h) x.half(h);
        #pragma unroll
        for (int b = 0; b < 18 / HALVES; b++) {
            const int s = 2 * (b + h * 9); const unsigned a0 = l.value(0, s, a), a1 = l.value(1, s, a), a2 = l.value(0, s + 1, a), a3 = l.value(1, s + 1, a);
            #pragma unroll
            for (int k = 0; k < B; k++) HybWarp::product(c[k], a0, a1, a2, a3, x.get(k, h, b));
        }
    }
}
// the smallest compiled number of products that is enough for k: 1, then steps of 3 (BYTES 3) or 4 (BYTES 2), above 18 double steps
template<int R, int B, class From> __device__ __forceinline__ void enough(int k, const unsigned* p, int lane, const HybWarp::Aux& a, int (*c)[4], const From& x) {
    enum { MOST = Cols::products(CHUNK), STEP = BYTES == 3 ? 3 : 4, NEXT = least(MOST, B == 1 ? STEP : B < 18 ? B + STEP : B + 2 * STEP) };
    if constexpr (B == MOST) onetile<R, B>(p, lane, a, c, x); else if (k <= B) onetile<R, B>(p, lane, a, c, x); else enough<R, NEXT>(k, p, lane, a, c, x);
}
// ---- one side for all tokens. side 0: gate and up rows -> hid; side 1: output rows x weight -> part. xd = signed bytes [vectors][BYTES][N], N = 2304 or 1152; vector = token (side 0) or place (side 1). grid (SMs), block 32 x PART
template<int SIDE> __device__ __forceinline__ void gemm(const Side* S, const unsigned* tiles, const unsigned short* alpha, const unsigned short* live, const unsigned long long* lut, Groups* G, const int* list, const unsigned* xd, const float* xs, const float* w, float* out SUMS(const int* xz)) {
    enum { T = SIDE ? 2 : 4, N = 576 * T }; GemmShared& Z = *(GemmShared*)shared; TABLE(Z.tab) const int t = threadIdx.x, lane = t & 31, nt = blockDim.x, g = lane >> 2; enum { MOST = Cols::products(CHUNK) };
    if (t < 128) { const int e = G->order[t]; Z.first[t + 1] = jobs(G->first[e + 1] - G->first[e], blocks(S[e])); }       // Z.first: first job of the expert in place t of the order
    if (t == 0) Z.first[0] = 0;
    __syncthreads(); if (t == 0) for (int e = 0; e < 128; e++) Z.first[e + 1] += Z.first[e];
    constexpr bool STRAIT = STRAIGHT && SIDE == 1, TOKENS = INDEX && SIDE == 0;
    for (;;) {
        if (t == 0) Z.job = atomicAdd(&G->next[SIDE], 1);
        __syncthreads(); const int job = Z.job; if (job >= Z.first[128]) return;
        if (t < 128 && Z.first[t] <= job && job < Z.first[t + 1]) { Z.e = G->order[t]; Z.from = Z.first[t]; }
        __syncthreads(); const int e = Z.e, nblk = blocks(S[e]), rate = S[e].meta & 15, parts = (nblk + PART - 1) / PART, q = job - Z.from, blk = q % parts * PART + (t >> 5), from = G->first[e] + q / parts * CHUNK, n = min(CHUNK, G->first[e + 1] - from);
        if (t < n) Z.slot[t] = list[from + t];
#if TABLE4
        if (t < n * BYTES) { const int s = list[from + t / BYTES]; Z.high[t] = xz[(SIDE ? s : s >> 3) * BYTES + t % BYTES]; }
#endif
        if (STRAIT || TOKENS) __syncthreads();                         // otherwise the first load waits
        int c[MOST][4] = {}; const int W = HybWarp::words(rate);
        float unit = 1.f / 36.f; int steps = T, wide = 576;
#ifdef TERN
        const int nw = ((S[e].meta >> 16) + 79) / 80; if (SIDE && rate == 11) { unit = TERN; steps = (nw + 6) / 7; wide = 560; }
#endif
        const signed char* x[Cols::products(8)];
        #pragma unroll
        for (int b = 0; b < Cols::products(8); b++) x[b] = Z.row(Cols::user(b, g, n), Cols::digit(b, g, n));
        for (int a = 0; a < steps; a++) {
            auto load = [&](int h) {                                          // half h of tile a, all users: 8 bytes at a time
                __syncthreads();
#if HALVES == 1
                enum { ROW = 36, USER = BYTES * ROW }; const int all = n * USER;
                for (int i = t; i < all; i += nt * FLIGHT) {
                    uint4 v[FLIGHT]; uint2* to[FLIGHT];
                    #pragma unroll
                    for (int f = 0; f < FLIGHT; f++) { const int o = min(i + f * nt, all - 1), j = o / USER, r = o % USER, d = r / ROW, k = r % ROW; to[f] = (uint2*)(Z.row(j, d) + 16 * k); v[f] = *(const uint4*)((const char*)xd + (size_t)(SIDE ? Z.slot[j] : Z.slot[j] >> 3) * (BYTES * N) + d * N + a * wide + 16 * k); }
                    #pragma unroll
                    for (int f = 0; f < FLIGHT; f++) { to[f][0] = make_uint2(v[f].x, v[f].y); to[f][1] = make_uint2(v[f].z, v[f].w); }
                }
#else
                for (int i = t; i < n * BYTES * WIDE / 8; i += nt) {
                    const int j = i / (BYTES * WIDE / 8), r = i % (BYTES * WIDE / 8), d = r / (WIDE / 8), k = r % (WIDE / 8), q = k / (WIDE / 32), s = Z.slot[j]; const int from = HALVES == 2 ? 144 * q + 72 * h + 8 * (k % 9) : 8 * k;
                    ((uint2*)Z.row(j, d))[k] = *(const uint2*)((const char*)xd + (size_t)(SIDE ? s : s >> 3) * (BYTES * N) + d * N + a * wide + from);
                }
#endif
                __syncthreads();
            };
            if (!STRAIT && !TOKENS) load(0);
#ifdef TERN
            if (SIDE && rate == 11) {
                static_assert(HALVES == 1, "3-level tables need whole tiles");
                if (blk >= nblk) continue;
                const unsigned* y = tiles + (size_t)S[e].off * 32 + (size_t)(blk * nw + 7 * a) * 64; const int f = least(7, nw - 7 * a); const signed char* z[MOST];
                #pragma unroll
                for (int b = 0; b < MOST; b++) z[b] = x[b % Cols::products(8)] + b / Cols::products(8) * SPAN;
                if (n > 8) tern<MOST>(y, f, lane, z, c); else tern<Cols::products(8)>(y, f, lane, z, c);
                continue;
            }
#endif
            const unsigned* y = tiles + ((size_t)S[e].off + (size_t)(least(blk, nblk - 1) * T + a) * W) * 32; const int k = Cols::products(n);       // warps beyond the last row only keep step with the others
            const signed char* z[Cols::products(8)];
            #pragma unroll
            for (int b = 0; b < Cols::products(8); b++) z[b] = x[b] + WIDE / 4 * (lane & 3);
            const InOrder in{(const char*)xd + (size_t)(G->set[e] + q / parts * (CHUNK / 8)) * SET + a * 18 * KINDS * READ + 8 * lane}; const Copied<decltype(load)> copied{z, load};
            if ((STRAIT || TOKENS) && blk >= nblk) continue;
            unsigned at[TOKENS ? MOST : 1];
            #pragma unroll
            for (int b = 0; b < (TOKENS ? MOST : 0); b++) at[b] = (unsigned)(Z.slot[Cols::user(b, g, n)] >> 3) * (BYTES * N) + (a * 18 * BYTES + Cols::digit(b, g, n)) * 32 + 8 * (lane & 3);
            const ByToken rows{(const char*)xd, at};
            switch (rate) {
                #define CASE(R) case R: if constexpr (STRAIT) enough<R, 1>(k, y, lane, aux, c, in); else if constexpr (TOKENS) enough<R, 1>(k, y, lane, aux, c, rows); else enough<R, 1>(k, y, lane, aux, c, copied); break;
                CASE(4) CASE(5) CASE(6) CASE(7) CASE(8) HOTCASES(CASE)
                #undef CASE
            }
        }
#if TABLE4
        #pragma unroll
        for (int b = 0; b < MOST; b++) if (b < Cols::products(n)) for (int i = 0; i < 2; i++) { const int q = 2 * (lane & 3) + i, z = Z.high[Cols::user(b, q, n) * BYTES + Cols::digit(b, q, n)]; c[b][i] -= z; c[b][2 + i] -= z; }
#endif
        if (blk < nblk) {
            const float a0 = half2f(alpha[S[e].alpha + blk * 16 + g]) * unit, a1 = half2f(alpha[S[e].alpha + blk * 16 + 8 + g]) * unit; const int row = SIDE || S[e].live == ~0u ? blk * 8 + g : live[S[e].live + blk * 8 + g];
            #pragma unroll
            for (int b = 0; b < CHUNK / 4; b++) {
                int k; float y[2]; if (!Cols::get(c, lane, n, b, k, y)) continue;
                const int s = Z.slot[k]; const float f = xs[SIDE ? s : s >> 3], u = y[0] * f * a0, v = y[1] * f * a1;
                if (SIDE) { out[(size_t)s * 2304 + blk * 16 + g] = u * w[s]; out[(size_t)s * 2304 + blk * 16 + 8 + g] = v * w[s]; }
                else if (row < 1152) out[(size_t)s * 1152 + row] = 4.f * tanhf(u * .25f) / one_plus_exp(-u) * 25.f * tanhf(v * .04f);
            }
        }
        __syncthreads();
    }
}
extern "C" __global__ void moe_gemm_gu(const Side* __restrict__ S, const unsigned* __restrict__ tiles, const unsigned short* __restrict__ alpha, const unsigned short* __restrict__ live, const unsigned long long* __restrict__ lut, Groups* __restrict__ G, const int* __restrict__ list,
                                       const unsigned* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ hid SUMS(const int* __restrict__ xz)) { gemm<0>(S, tiles, alpha, live, lut, G, list, xd, xs, 0, hid SUMS(xz)); }
extern "C" __global__ void moe_gemm_dn(const Side* __restrict__ S, const unsigned* __restrict__ tiles, const unsigned short* __restrict__ alpha, const unsigned long long* __restrict__ lut, Groups* __restrict__ G, const int* __restrict__ list,
                                       const unsigned* __restrict__ hd, const float* __restrict__ hs, const float* __restrict__ w, float* __restrict__ part SUMS(const int* __restrict__ hz)) { gemm<1>(S, tiles, alpha, 0, lut, G, list, hd, hs, w, part SUMS(hz)); }
#endif

// ---- hidden vectors: signs, Hadamard 128, 9 x 9, BYTES bytes per value. grid (places / 2), block 288. For many tokens they are written in reading order, see STRAIGHT
extern "C" __global__ void moe_hrot(const int* __restrict__ ids, const Side* __restrict__ S, const unsigned* __restrict__ keep, const signed char* __restrict__ sign, const Mat O, const float* __restrict__ hid, unsigned* __restrict__ hd, float* __restrict__ hs
#ifdef GROUPED
    , const Groups* __restrict__ G, const int* __restrict__ at SUMS(int* __restrict__ hz)
#endif
    ) {
    __shared__ float v[2 * 1152]; __shared__ unsigned mx[2]; const int t = threadIdx.x, b = blockIdx.x * 2;
#if TABLE4
    __shared__ int all[2 * BYTES]; if (t < 2 * BYTES) all[t] = 0;
#endif
    const Side side[2] = {S[ids[b]], S[ids[b + 1]]}; float h[8], g[8];                 // all loads of a thread are under way together
    #pragma unroll
    for (int k = 0; k < 8; k++) { h[k] = hid[(size_t)b * 1152 + t + 288 * k]; g[k] = sign[t + 288 * (k & 3)]; }
    #pragma unroll
    for (int k = 0; k < 8; k++) v[t + 288 * k] = !is_tern(side[k >> 2]) && kept(side[k >> 2], keep, t + 288 * (k & 3)) ? h[k] * g[k] : 0.f;
    __syncthreads(); rotate<128>(v, 2, O, 288);
#ifdef TERN
    __shared__ float a[1152]; for (int q = 0; q < 2; q++) { const Side& E = S[ids[b + q]]; if (is_tern(E)) dct(v + q * 1152, hid + (size_t)(b + q) * 1152, tern_list(E, keep), E.meta >> 16, a, 288); }
#endif
    peak(v, 2, 1152, mx, 288);
    for (int i = t; i < 576; i += 288) {
        const int q = i / 288, j = i % 288; unsigned o[BYTES]; int sum[BYTES] = {}; split(v + 4 * i, Cols::TOP / fmaxf(__uint_as_float(mx[q]), 1e-30f), o, TABLE4 ? sum : 0);
#if TABLE4
        for (int d = 0; d < BYTES; d++) { const int w = __reduce_add_sync(~0u, sum[d]); if (!(t & 31)) atomicAdd(all + q * BYTES + d, w); }
#endif
#if defined(GROUPED) && STRAIGHT
        const int e = ids[b + q], u = at[b + q], n = min(CHUNK, G->first[e + 1] - G->first[e] - u / CHUNK * CHUNK), step = j / 144 * 18 + j % 36 / 2, quarter = j % 144 / 36; unsigned* y = hd + (size_t)(G->set[e] + u / 8) * (SET / 4);
        for (int d = 0; d < BYTES; d++) { int k, g; place(u % CHUNK, d, n, k, g); y[((step * KINDS + k) * READ + (4 * g + quarter) * 8) / 4 + (j & 1)] = o[d]; }
#else
        for (int d = 0; d < BYTES; d++) hd[(size_t)(b + q) * (BYTES * 288) + d * 288 + j] = o[d];
#endif
    }
    if (t < 2) hs[b + t] = fmaxf(__uint_as_float(mx[t]), 1e-30f) / Cols::TOP * 0.08838834764831845f;
#if TABLE4
    __syncthreads(); if (t < 2 * BYTES) hz[b * BYTES + t] = 127 * all[t];
#endif
}

// ---- sum over the 8 places, always in the same order. grid (9 m), block 256. A place whose expert has no output rows (deleted) adds nothing
extern "C" __global__ void moe_sum(const int* __restrict__ ids, const Side* __restrict__ S, const float* __restrict__ part, float* __restrict__ out) {
    const int i = blockIdx.x * 256 + threadIdx.x, m = i / 2304, r = i % 2304; float a = 0;
    for (int k = 0; k < 8; k++) if (blocks(S[ids[m * 8 + k]])) a += part[(m * 8 + k) * 2304 + r];
    out[i] = a;
}
