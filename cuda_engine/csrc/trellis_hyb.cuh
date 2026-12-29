// trellis_hyb.cuh : Neutrino-2's HYB trellis decoder without the 512 KB table (16-bit window -> hash -> 1,024 x int8x4 base table, rotate, flip signs).
//
// ===== DECODER INTERFACE for every csrc/*.cuh (owner: moe). FROZEN: the common form =====
//   struct FmtX {
//     static constexpr float SCALE;                     // weight = value * SCALE * alpha[row]; the caller multiplies once per row
//     struct Aux { ... };                               // small tables, normally in shared memory; empty if none
//     template<int R, int M> __device__ static void tile_dot(const unsigned short* tile, const float* x, int stride, const Aux&, float* acc);
//         tile = 18 R bytes, 2-byte aligned, file byte order, 576 weights. x = 576 activations of this tile for token 0 in shared memory, token k at x + k * stride.
//         acc[k] += sum(value * x_k), k < M. A tile is decoded ONCE for all M tokens; M = 1 must compile to the plain fast path.
//     // whole-row formats (.ncut3, int8, fp4) give this instead:
//     template<int M> __device__ static void row_dot(const unsigned char* row, const float* x, int stride, int n, const Aux&, float* acc);   // n = live inputs of the row
//   };
// The dispatcher runs one row per lane and picks the format per expert from its descriptor. A format MAY add a faster warp-level form later; the common form stays the
// fallback and the reference for tests, so nobody has to wait for it.
// =========================================================================================
//
// Sources: engine/codebook.py (our analysis of the decoded values), hash16_xm2 (C. Wellons, hash-prospector, public domain), PTX ISA.
#pragma once
#include "bitstream.cuh"
struct Hyb {
    static constexpr float SCALE = 1.f / 36.f;
    struct Aux { const unsigned* base; };                                   // 1,024 entries, byte k = value k (int8). A parameter on purpose: experts use lut::exp_lut_i8, the vocabulary tail lut::vocab_lut_i8
    // window in the top 16 bits (low bits: anything) -> mixed value p in the top 16 bits, low 16 bits zero. The last step of the hash (p ^ p >> 9) only touches the table index.
    __device__ __forceinline__ static unsigned mix(unsigned s) {
        s = (s ^ (s >> 8)) & 0xFFFF0000u; s *= 0x88B5u; s = (s ^ (s >> 7)) & 0xFFFF0000u; return s * 0xDB2Du;
    }
    __device__ __forceinline__ static unsigned index(unsigned p) { return ((p >> 16) ^ (p >> 25)) & 1023u; }
    __device__ __forceinline__ static unsigned rotate(unsigned g, unsigned p) { const unsigned s = (p >> 27) & 24u; return (g >> s) | (g << ((32u - s) & 31u)); }   // byte k <- byte (k + (p >> 30)) & 3
    __device__ __forceinline__ static float value(unsigned g, unsigned p, int k) {   // g already rotated
        const int v = (signed char)(g >> (8 * k)); return (p >> (26 + k)) & 1u ? -(float)v : (float)v;
    }
    template<int R, int M> __device__ __forceinline__ static void tile_dot(const unsigned short* tile, const float* x, int stride, const Aux& a, float* acc) {
        const TileBits<R> b(tile);
        #pragma unroll
        for (int t = 0; t < 144; t++) {
            const unsigned p = mix(b.top(t)), g = rotate(a.base[index(p)], p);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const float v = value(g, p, k);
                #pragma unroll
                for (int m = 0; m < M; m++) acc[m] += v * x[m * stride + 4 * t + k];
            }
        }
    }
};

// ===== warp-level form (the fast one). A warp decodes 16 rows x 1 tile straight into the A operand of mma.sync m16n8k32 (s8 x s8 -> s32) =====
// One lane register of A = 4 neighbouring inputs of one row = exactly one trellis step. Group g = lane / 4 owns mma rows g and g + 8, lane q = lane % 4 of the group owns steps 36 q .. 36 q + 35.
// Storage of one [16 rows][tile] (made by engine/moe.py, `interleave`): every lane has W = ceil(72 R / 32) words, stream bit 0 = highest bit of word 0:
//   36 R bits of row g, then 36 R bits of row g + 8. Words 0..3 of all 32 lanes, then 4..7, ..., then the last 1 or 2 words of all lanes: every load is coalesced.
// The 16 bits in front of a lane's steps are the end of the previous lane's steps in the same group (a ring, because tiles are tail-biting): one shuffle.
// Activations: BYTES signed bytes per input (3: x = scale * (65536 a + 256 b + c), relative rounding error 1.2e-7 on real states; 2: x = scale * (256 a + b), 3.2e-5), stored per digit in input order but reversed inside each group of 4 (position p holds input p ^ 3).
// Columns of B: see struct Cols. Every lane holds columns 2 q and 2 q + 1 of rows g and g + 8: c[2 i + column] for row i. All sums are exact integers.
#ifndef BYTES
#define BYTES 3             // digits per activation, the same for every kernel and width
#endif
#ifndef COPIES
#define COPIES 4            // interleaved copies of the {g, -g} table in shared memory: lanes of different copies never hit the same bank
#endif
#ifndef LOOKUP
#define LOOKUP 0            // 0 shared {g,-g} | 1 the same 8 KB through global memory / L1 | 2 full table int8x4 (256 KB) in global memory (the plan's table in 8 bits, about 5 times slower)
#endif
#ifndef SELECT
#define SELECT 0            // how the byte-permute selector (rotation + 4 signs) is made: 0 arithmetic | 1 table of 64 words in shared memory behind the {g, -g} table (slower: 23.6 against 21.7 us for the gate and up rows of one layer, shared memory becomes the limit)
#endif
#ifndef TABLE4
#define TABLE4 0            // 1: the shared table has 4 bytes an entry, {127 + g}; -g comes from it by one subtraction. A read then hits 1 bank of shared memory instead of 2. The decoded bytes are 127 too high and unsigned (HybWarp::product), so a
#endif                      // sum is too high by 127 x the sum of its digits: the kernels that write the digits also write their sums. For prompt kernels without 3-level tables: products 82.7 -> 77.9 ms at 512 tokens, 269.6 -> 255.8 at 2,048
#if LOOKUP || TABLE4
#undef SELECT
#define SELECT 0
#endif
__device__ __forceinline__ constexpr int least(int a, int b) { return a < b ? a : b; }
// Which user (token) and which digit column g of product b holds, for a group of n users.
// BYTES 2: a product serves 4 users, lane q holds both digits of user q.
// BYTES 3, n <= 2: one product, user = g / 4, digits in columns 0..2 of each half, so the low sum comes from the next lane. n > 2: 3 products serve 8 users, and lane q holds all three digits of users q and q + 4 (2 products
// are enough for up to 4 users): nothing has to be exchanged.
struct Cols {
    static constexpr float TOP = BYTES == 3 ? 127.f * 65536.f : 127.f * 256.f;          // the largest value of a vector becomes this, so every digit stays in range
    __device__ __forceinline__ static constexpr int products(int n) { return BYTES == 2 ? (n + 3) / 4 : n <= 2 ? 1 : n <= 4 ? 2 : (n + 7) / 8 * 3; }
    __device__ __forceinline__ static int user(int b, int g, int n) { const int u = BYTES == 2 ? 4 * b + (g >> 1) : n <= 2 ? g >> 2 : b / 3 * 8 + (g >> 1) + (2 * (b % 3) + (g & 1)) / 3 * 4; return u < n ? u : 0; }      // unused columns: user 0, result not read
    __device__ __forceinline__ static int digit(int b, int g, int n) { return BYTES == 2 ? g & 1 : n <= 2 ? min(g & 3, 2) : (2 * (b % 3) + (g & 1)) % 3; }
    __device__ __forceinline__ static float join(int a, int b) { return fmaf(256.f, (float)a, (float)b); }
    __device__ __forceinline__ static float join(int a, int b, int c) { return fmaf(65536.f, (float)a, join(b, c)); }
    // set v of 4 users: true if this lane has a user of it; then u = its number, y[i] = row i in units of the activation step. Called by a whole warp
    template<int B> __device__ __forceinline__ static bool get(const int (&c)[B][4], int lane, int n, int v, int& u, float (&y)[2]) {
        const int q = lane & 3; u = 4 * v + q; if (4 * v >= n) return false;
#if BYTES == 2
        y[0] = join(c[v][0], c[v][1]); y[1] = join(c[v][2], c[v][3]); return u < n;
#else
        if (n <= 2) {
            #pragma unroll
            for (int i = 0; i < 2; i++) y[i] = join(c[0][2 * i], c[0][2 * i + 1], __shfl_sync(~0u, c[0][2 * i], lane ^ 1));
            u = q >> 1; return !(q & 1) && u < n;
        }
        const int h = v / 2 * 3;
        #pragma unroll
        for (int i = 0; i < 2; i++) y[i] = v & 1 ? (h + 2 < B ? join(c[h + 1][2 * i + 1], c[(h + 2) % B][2 * i], c[(h + 2) % B][2 * i + 1]) : 0.f) : (h + 1 < B ? join(c[h][2 * i], c[h][2 * i + 1], c[(h + 1) % B][2 * i]) : 0.f);
        return u < n;
#endif
    }
};
struct HybWarp {
    // rate codes: 4..8 trellis with that many bits per step | 9 "W16": the window after its hash, 16 bits per step | 10 "I8": 4 signed bytes per step. 9 and 10 are exact copies for hot experts:
    // no window and no hash (9), no table either (10), for 4 and 8 bits per weight. Decoder idea of 9: hot_fp4.cuh (formats owner).
    __device__ __forceinline__ static constexpr int words(int rate) { return rate == 10 ? 72 : rate == 9 ? 36 : (72 * rate + 31) / 32; }                    // 32-bit words of one lane for one [16 rows][tile]
    struct Aux { const unsigned long long* tab; int lane; };                // LOOKUP 0: shared, entry i of copy k at tab[i * COPIES + k]; 1: global [1024]; 2: global, unsigned [65536] behind the same pointer
    __device__ __forceinline__ static unsigned step(unsigned s, const Aux& a) {   // window in the top 16 bits -> 4 signed bytes, byte j = weight 3 - j
#if LOOKUP == 2
        return ((const unsigned*)a.tab)[s >> 16];
#else
        return look(Hyb::mix(s), a);
#endif
    }
    __device__ __forceinline__ static unsigned look(unsigned p, const Aux& a) {   // mixed window in the top 16 bits, low bits zero
        const unsigned i = Hyb::index(p);
#if TABLE4
        const unsigned g = ((const unsigned*)a.tab)[i * COPIES + a.lane]; return __byte_perm(g, 0xFEFEFEFEu - g, select(p));
#endif
#if LOOKUP == 1
        const unsigned long long v = a.tab[i];
#else
        const unsigned long long v = a.tab[i * COPIES + a.lane];
#endif
#if SELECT
        const unsigned c = ((const unsigned*)(a.tab + 1024 * COPIES))[p >> 26];
#else
        const unsigned c = select(p);
#endif
        return __byte_perm((unsigned)v, (unsigned)(v >> 32), c);
    }
    // selector nibble j = ((3 - j + rotation) & 3) | sign of weight 3 - j << 2, so one byte permute of {g, -g} rotates and flips
    __device__ __forceinline__ static unsigned select(unsigned p) {
        const unsigned A = (p >> 30) * 0x1111u + 0x0123u, B = __umulhi(p & 0x3C000000u, 0x108420u); return (A & ~0x4444u) | (B & 0x4444u);                 // A has no other bits outside 0x3333: one lop3
    }
    template<int R> struct Lane {
        static constexpr int W = words(R), B = R == 9 ? 16 : R == 10 ? 32 : R, S = 36 * B; unsigned w[W + 1], e[2];
        __device__ __forceinline__ unsigned top(int b) const { const int i = b >> 5, s = b & 31; return s ? __funnelshift_l(w[i + 1], w[i], s) : w[i]; }
        __device__ __forceinline__ Lane(const unsigned* p, int lane) {
            #pragma unroll
            for (int c = 0; c < W / 4; c++) { const uint4 v = ((const uint4*)(p + 128 * c))[lane]; w[4 * c] = v.x; w[4 * c + 1] = v.y; w[4 * c + 2] = v.z; w[4 * c + 3] = v.w; }
            if (W % 4 == 1) w[W - 1] = p[128 * (W / 4) + lane];
            if (W % 4 == 2) { const uint2 v = ((const uint2*)(p + 128 * (W / 4)))[lane]; w[W - 2] = v.x; w[W - 1] = v.y; }
            w[W] = 0; if (R > 8) return;
            const unsigned h = __shfl_sync(~0u, (top(S - 16) & 0xFFFF0000u) | (top(2 * S - 16) >> 16), (lane & ~3) | ((lane + 3) & 3));
            e[0] = (h & 0xFFFF0000u) | (w[0] >> 16); e[1] = (h << 16) | (top(S) >> 16);
        }
        __device__ __forceinline__ unsigned value(int i, int n, const Aux& a) const {   // row i (0, 1), own step n -> 4 signed bytes, byte j = weight 3 - j
            return R == 10 ? shifted(w[(i * 36 + n) % (W + 1)]) : R == 9 ? look(top(S * i + 16 * n) & 0xFFFF0000u, a) : step(window(i, n), a);
        }
        __device__ __forceinline__ unsigned window(int i, int n) const { const int b = R * (n + 1); return b <= 16 ? e[i] << b : top(S * i + b - 16); }   // row i (0, 1), own step n
    };
    __device__ __forceinline__ static unsigned shifted(unsigned v) { return TABLE4 ? (v ^ 0x80808080u) - 0x01010101u : v; }        // 4 signed bytes (-127 .. 127) -> the form of the table
    // the same as mma for decoded weights, which are unsigned with TABLE4
    __device__ __forceinline__ static void product(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, uint2 v) {
#if TABLE4
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(v.x), "r"(v.y));
#else
        mma(c, a0, a1, a2, a3, v);
#endif
    }
    // c += 16 rows x 32 inputs times 32 inputs x 8 columns: a0, a2 = this lane's 8 inputs of its first row, a1, a3 of its second row
    __device__ __forceinline__ static void mma(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, uint2 v) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(v.x), "r"(v.y));
    }
    // c[k][4] += the 16 rows x 8 columns of product k. x[k] = address (shared) of this lane's column at the tile's first input + 144 q.
    template<int R, int NB> __device__ __forceinline__ static void tile(const unsigned* p, int lane, const signed char* const* x, const Aux& a, int (*c)[4]) {
        const Lane<R> l(p, lane);
        #pragma unroll
        for (int b = 0; b < 18; b++) {
            const unsigned a0 = l.value(0, 2 * b, a), a1 = l.value(1, 2 * b, a), a2 = l.value(0, 2 * b + 1, a), a3 = l.value(1, 2 * b + 1, a);
            #pragma unroll
            for (int k = 0; k < NB; k++) {
                mma(c[k], a0, a1, a2, a3, *(const uint2*)(x[k] + 8 * b));
            }
        }
    }
};
