// kv_attention.cu : the attention of Neutrino-2 on half-precision tensor cores: scores against the stored keys, position bias, sink, softmax, sum of the values, and (steps) storing the new tokens.
// In : q [m, 24, 128], k and v [m, 8, 128] of the new tokens, rel [m, 24, 16], sink [m, 24], all fp32 and after their norms; bank [1024, 16] fp16 = the layer's bias profiles, one row a distance;
//      runs [16, 8] int32, one row a chat: 0 slot, 1 P = position of the chat's first new token, 2 E = sealed blocks end here (a multiple of 64), 3 row of that token in q, k, v, 4 n = new tokens, 7 low: tokens before it have no entry in `near`, 6 base: tokens before it (at least 64) are only in sealed blocks.
// Out: out [m, 24, 128] fp32 = softmax([q.k / sqrt(128) + bias, sink]) [v, 0]. Rows past n are not written.
// Query head a reads key-value head a / 3. A sliding layer (WIN = 1) sees distances 0..1023, a full layer everything before it.
// Plain store [slot][key, value][8][RN][vector]: ring of RN = 1040 for sliding layers; for full layers the 64 first tokens + a ring of 336. Sealed blocks of 64 tokens: pt [slot][block] = address of a page.
// Unit of work: 16 rows (query, head) against 16 neighbouring tokens, one warp: 16 mma for the scores, 16 for the sum, running softmax (max, sum, 128 outputs a row) in registers.
//   STEP (PIECE = 0), m <= 16: every warp has its own tiles in shared memory and loads the next one while it works on this one. Grid (row groups G, CHUNKS, 8 heads) x 128 threads; the CHUNKS blocks of a (group, head) leave
//     partial sums in `part`, the last to finish merges them: one launch a layer. GP = row groups a chat = ceil(3 width / 16). APPEND: the new tokens are stored by the same launch; they never overwrite an entry a query of
//     this launch can see (1023 + 16 < 1040, 256 + 63 + 16 < 336).
//   PIECE = 1, prompt pieces (m a multiple of 32): 8 warps = 128 rows of one chat share tiles of 64 tokens. Up to 16 chats side by side, each in rows of its own; blocks are given out chat after chat. Grid (3 m / 128 + other chats, 8) x 256 threads. Sealing and storing come after it (kv_turboquant.cu).
// Same bits for every step width: tiles start at multiples of 16 and belong to a warp by their position alone, a query decides by its own position which tokens it reads from sealed blocks (those before edge()), and
//   new tokens go through the rounding of the store before they are read. So the numbers of a token do not depend on how many tokens or chats share its step (tests/test_kv.py widths). With 16-bit history prompt pieces keep them too (test_kv cuts); with coded history the cuts decide what is already sealed.
// Rounding: q / sqrt(128), rel and the softmax weights go in as two fp16 halves, x = fp16(x) + fp16(x - fp16(x)); they are so small that at most 2^-25 is lost. bank holds 16-bit numbers. Bias and all sums stay in fp32.
//   One rounding to fp16 instead costs, on real queries at 16,384 tokens: q 8e-5, bias (rel, and the product a second time) 4e-5, weights 2e-5 of the attention output. Now the median is about 1e-6 against fp64 with the same history (tests/test_kv.py exact).
// NEAR > 0: a query at position t reads those of the tokens t - NEAR + 1 .. t exactly, with what the store loses (fp16 halves) added: new ones from k, v, older ones from the ring `near`: chosen by distance, so still the
//   same bits for every width and every cut of the prompt. Tokens before runs[7] have none (the sequence went back by more than NEAR tokens, see kv_cache.truncate). int8 stores have the ring too: on real
//   queries it takes the error of a sliding layer from 7.4e-3 to 2.5e-3 (32 tokens; mean of 14 layers, CPU). int4 and coded history: not built.
// Limit of prompt pieces (65,536 tokens of history, 2,048 new, RTX 5070, kernel with parts taken out): the mma alone 27 ms a full layer, all of it 39 ms with fp16 history, 50 ms with 2-bit codes. So no form of history can make reading more than 1.45x as fast.
// Own code. Ideas: online softmax over split tokens (FlashAttention, FlashDecoding), last block merges (LoopKV, arXiv:2611.04137), rotated basis and fused decoding (SealKV, arXiv:2612.02036).
// build: PIECE=0 GP=1 ONE=1 CHUNKS=6 WIN=1 CODEC=0 TQ=0 NEAR=32
// build: PIECE=0 GP=1 ONE=0 CHUNKS=6 WIN=1 CODEC=0 TQ=0 NEAR=32
// build: PIECE=0 GP=2 ONE=0 CHUNKS=6 WIN=1 CODEC=0 TQ=0 NEAR=32
// build: PIECE=0 GP=3 ONE=0 CHUNKS=6 WIN=1 CODEC=0 TQ=0 NEAR=32
// build: PIECE=1 GP=1 CHUNKS=1 WIN=1 CODEC=0 TQ=0 NEAR=32
// build: PIECE=0 GP=1 ONE=1 CHUNKS=12 WIN=0 CODEC=0 TQ=0 NEAR=32
// build: PIECE=0 GP=1 ONE=0 CHUNKS=12 WIN=0 CODEC=0 TQ=0 NEAR=32
// build: PIECE=0 GP=2 ONE=0 CHUNKS=12 WIN=0 CODEC=0 TQ=0 NEAR=32
// build: PIECE=0 GP=3 ONE=0 CHUNKS=12 WIN=0 CODEC=0 TQ=0 NEAR=32
// build: PIECE=1 GP=1 CHUNKS=1 WIN=0 CODEC=0 TQ=0 NEAR=32
// build: PIECE=0 GP=1 ONE=1 CHUNKS=10 WIN=1 CODEC=1 TQ=0 NEAR=32 -fmad=false
// build: PIECE=0 GP=1 ONE=0 CHUNKS=10 WIN=1 CODEC=1 TQ=0 NEAR=32 -fmad=false
// build: PIECE=0 GP=2 ONE=0 CHUNKS=10 WIN=1 CODEC=1 TQ=0 NEAR=32 -fmad=false
// build: PIECE=0 GP=3 ONE=0 CHUNKS=10 WIN=1 CODEC=1 TQ=0 NEAR=32 -fmad=false
// build: PIECE=1 GP=1 CHUNKS=1 WIN=1 CODEC=1 TQ=0 NEAR=32 -fmad=false
// build: PIECE=0 GP=1 ONE=1 CHUNKS=46 WIN=0 CODEC=0 TQ=1 KC=3 KF=2 VC=3 VF=2 -fmad=false
// build: PIECE=0 GP=1 ONE=0 CHUNKS=46 WIN=0 CODEC=0 TQ=1 KC=3 KF=2 VC=3 VF=2 -fmad=false
// build: PIECE=0 GP=2 ONE=0 CHUNKS=46 WIN=0 CODEC=0 TQ=1 KC=3 KF=2 VC=3 VF=2 -fmad=false
// build: PIECE=0 GP=3 ONE=0 CHUNKS=46 WIN=0 CODEC=0 TQ=1 KC=3 KF=2 VC=3 VF=2 -fmad=false
// build: PIECE=1 GP=1 CHUNKS=1 WIN=0 CODEC=0 TQ=1 KC=3 KF=2 VC=3 VF=2 -fmad=false
// build: PIECE=0 GP=1 WIN=1 CODEC=2 TQ=0 CHUNKS=10 -fmad=false
// build: PIECE=0 GP=1 ONE=1 WIN=0 CODEC=0 TQ=1 KC=2 KF=2 VC=2 VF=1 CHUNKS=46 -fmad=false
// build: PIECE=0 GP=3 WIN=0 CODEC=0 TQ=1 KC=4 KF=1 VC=3 VF=2 CHUNKS=46 -fmad=false
// build: PIECE=0 GP=1 WIN=0 CODEC=0 TQ=1 KC=4 KF=2 VC=1 VF=0 CHUNKS=46 -fmad=false
// build: PIECE=0 GP=1 WIN=0 CODEC=0 TQ=2 KC=4 KS=2 VC=8 VS=1 VP=1 CHUNKS=46 -fmad=false
// build: PIECE=1 GP=1 WIN=1 CODEC=2 TQ=0 CHUNKS=1 -fmad=false
// build: PIECE=1 GP=1 WIN=0 CODEC=0 TQ=1 KC=2 KF=2 VC=2 VF=1 CHUNKS=1 -fmad=false
// build: PIECE=1 GP=1 WIN=0 CODEC=0 TQ=2 KC=4 KS=2 VC=8 VS=1 VP=1 CHUNKS=1 -fmad=false
#include "kv_codec.cuh"
#ifndef ONE
#define ONE 0                                                                // 1: all rows of a warp belong to one query (m = 1)
#endif
constexpr int T = 16, NW = PIECE ? 8 : 4, LD = PIECE ? 1 : 2;                // tokens of a unit, warps of a block, token pairs that a group of 8 lanes loads at a time
constexpr float RT = 0.08838834764831845f;                                   // 1 / sqrt(128)
struct Run { int slot, P, E, row, n, E2, base, low; };
__device__ __forceinline__ int edge(int t, int base) { return max(max(base, 64), (t - 256) & ~63); }      // a query at position t reads tokens 64 .. edge - 1 from sealed blocks
// A tile (16 tokens) in shared memory, 4 KB keys + 4 KB values as words of two halves, laid out so that the 32 lanes of every load of tile() read one line of 128 bytes = every bank once. (Token after token, 8 lanes met in the same bank: prompt pieces took 1.2x as long.)
//   keys   word ((c * 2 + n) * 2 + b) * 32 + (e % 8) * 4 + i     = coordinates 16 c + 8 b + 2 i, + 1 of token e, n = e / 8
//   values word (n * 2 + b) * 32 + p * 8 + r                     = coordinate 8 n + r of tokens 8 b + 2 p, + 1
constexpr int TW = T * D / 2;                                                // words of a tile, keys or values

__device__ __forceinline__ void mma(float* c, const u32* a, u32 b0, u32 b1) {   // 16 x 8 += (16 x 16) (16 x 8). Lane l: rows l / 4 and l / 4 + 8; c0 = 2 (l % 4), columns c0, c0 + 1 of c; depth c0, c0 + 1, c0 + 8, c0 + 9 of a and b; column l / 4 of b
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)); }
__device__ __forceinline__ float quad(float x, bool mx) { float o = __shfl_xor_sync(~0u, x, 1); x = mx ? fmaxf(x, o) : x + o; o = __shfl_xor_sync(~0u, x, 2); return mx ? fmaxf(x, o) : x + o; }

struct Rows {                                                                // 16 rows, the part of one lane: rows z = 0, 1 of it
  u32 A[2][8][4], B[2][4]; int pos[2], d0, from[2]; u32 span[2];                  // a row sees distances from .. from + span - 1
  float mx[2], l[2], O[16][4];
  // f = number of the first row counted within the chat (row = 3 query + head), qs = the 16 rows of q / sqrt(128) in shared memory
  __device__ __forceinline__ void init(const Run& R, int f, int h, int lane, const float* rel, const float* sink, float l0) {
    const int r4 = lane / 4, c4 = 2 * (lane & 3); d0 = R.P + f / 3;
    UN for (int z = 0; z < 2; z++) { const int y = r4 + 8 * z, t = (f + y) / 3, row = (R.row + min(t, R.n - 1)) * 24 + h * 3 + (f + y) % 3; pos[z] = t < R.n ? R.P + t : -1; mx[z] = sink[row]; l[z] = l0; const float* e = rel + row * 16;
      UN for (int i = 0; i < 2; i++) { const float a = e[c4 + 8 * i], b = e[c4 + 8 * i + 1]; B[0][z + 2 * i] = two(a, b); B[1][z + 2 * i] = rest(a, b, B[0][z + 2 * i]); } }
    UN for (int n = 0; n < 16; n++) UN for (int i = 0; i < 4; i++) O[n][i] = 0; }
  __device__ __forceinline__ void load(int part, int lane, const u16 (*qs)[D]) { const int r4 = lane / 4, c4 = 2 * (lane & 3); UN for (int z = 0; z < 2; z++) UN for (int s = 0; s < 8; s++) UN for (int i = 0; i < 2; i++) A[part][s][z + 2 * i] = *(const u32*)&qs[r4 + 8 * z][s * 16 + c4 + 8 * i]; }
  __device__ __forceinline__ void bias(float* c, bool in, const u32* b) const { const u32 x = in ? b[0] : 0, y = in ? b[4] : 0; UN for (int i = 0; i < 4; i++) c[i] = 0; mma(c, B[0], x, y); mma(c, B[1], x, y); }
  // O += weights x values of a tile. Not with O as the accumulator of the mma: its sums are cut off, not rounded, which adds up over the thousand tiles of a prompt piece (5e-5 at 16,384 tokens)
  __device__ __forceinline__ void add(int n, const u32* a, const u32* a2, u32 x, u32 y) { float c[4] = {0, 0, 0, 0}; mma(c, a, x, y); if (a2) mma(c, a2, x, y); UN for (int i = 0; i < 4; i++) O[n][i] += c[i]; }
  // the lost halves of the last NEAR tokens: scores of a tile of keys, sum of a tile of values with the weights wn of tile()
  __device__ __forceinline__ void nearkeys(const u32* k, int lane, float (*ck)[4]) const { UN for (int n = 0; n < 2; n++) { UN for (int i = 0; i < 4; i++) ck[n][i] = 0; UN for (int c = 0; c < 8; c++) { const u32* b = k + (c * 2 + n) * 64 + lane; mma(ck[n], A[0][c], b[0], b[32]); } } }
  __device__ __forceinline__ void nearvalues(const u32* v, int lane, const u32* wn) { const u32* b = v + (lane & 3) * 8 + lane / 4; UN for (int n = 0; n < 16; n++) add(n, wn, nullptr, b[n * 64], b[n * 64 + 32]); }
  // 16 tokens at positions p0 ..: keys k, values v; rk, rv: lengths of the tokens in this lane's columns or null; qm: q.mean of the two rows; w: gets the weight added to each row, scaled like l (null: not needed)
  __device__ __forceinline__ void tile(int p0, const u32* k, const u32* v, const u16* bank, float (*bt)[24], int lane, const float* rk, const float* rv, const float* qm, float* w, const float (*ck)[4] = nullptr, u32* wn = nullptr) {
    const int r4 = lane / 4, c4 = 2 * (lane & 3), lo = d0 - p0 - 15; const bool near = lo < 1024 && lo > -T - 6; float s[2][4], m[2] = {NINF, NINF}, sum[2] = {0, 0};
    UN for (int n = 0; n < 2; n++) { UN for (int i = 0; i < 4; i++) s[n][i] = 0; UN for (int c = 0; c < 8; c++) { const u32* b = k + (c * 2 + n) * 64 + lane; const u32 x = b[0], y = b[32]; mma(s[n], A[0][c], x, y); mma(s[n], A[1][c], x, y); }
      if (rk) UN for (int i = 0; i < 4; i++) s[n][i] = s[n][i] * rk[n * 2 + (i & 1)] + qm[i / 2]; }
    if (near) {                                                              // bias of a row at distance d = rel . bank[d]
      if constexpr (ONE) { UN for (int n = 0; n < 2; n++) { const int d = d0 - p0 - n * 8 - r4; const bool in = d >= 0 && d < 1024; const u32* b = (const u32*)(bank + (in ? d : 0) * 16 + c4); float c[4]; bias(c, in, b); UN for (int i = 0; i < 4; i++) s[n][i] += c[i]; } }
      else { UN for (int n = 0; n < 3; n++) { const int d = lo + n * 8 + r4; const bool in = d >= 0 && d < 1024; const u32* b = (const u32*)(bank + (in ? d : 0) * 16 + c4); float c[4]; bias(c, in, b);
          UN for (int z = 0; z < 2; z++) { bt[r4 + 8 * z][n * 8 + c4] = c[2 * z]; bt[r4 + 8 * z][n * 8 + c4 + 1] = c[2 * z + 1]; } }
        __syncwarp(); UN for (int n = 0; n < 2; n++) UN for (int i = 0; i < 4; i++) { const int d = pos[i / 2] - p0 - n * 8 - c4 - (i & 1) - lo; if (d >= 0 && d < 24) s[n][i] += bt[r4 + 8 * (i / 2)][d]; } } }
    if (ck) UN for (int n = 0; n < 2; n++) UN for (int i = 0; i < 4; i++) if ((u32)(pos[i / 2] - p0 - n * 8 - c4 - (i & 1)) < NEAR) s[n][i] += ck[n][i];
    UN for (int n = 0; n < 2; n++) UN for (int i = 0; i < 4; i++) { const int d = pos[i / 2] - p0 - n * 8 - c4 - (i & 1); if ((u32)(d - from[i / 2]) >= span[i / 2]) s[n][i] = NINF; m[i / 2] = fmaxf(m[i / 2], s[n][i]); }
    UN for (int z = 0; z < 2; z++) m[z] = quad(m[z], true);
    if (m[0] > mx[0] || m[1] > mx[1]) UN for (int z = 0; z < 2; z++) if (m[z] > mx[z]) { const float f = expf(mx[z] - m[z]); mx[z] = m[z]; l[z] *= f; if (w) w[z] *= f; UN for (int n = 0; n < 16; n++) { O[n][2 * z] *= f; O[n][2 * z + 1] *= f; } }
    UN for (int n = 0; n < 2; n++) UN for (int i = 0; i < 4; i++) { s[n][i] = expf(s[n][i] - mx[i / 2]); sum[i / 2] += s[n][i]; if (rv) s[n][i] *= rv[n * 2 + (i & 1)]; }
    UN for (int z = 0; z < 2; z++) { sum[z] = quad(sum[z], false); l[z] += sum[z]; if (w) w[z] += sum[z]; }
    u32 a[4], a2[4], any = 0; UN for (int n = 0; n < 2; n++) UN for (int z = 0; z < 2; z++) { u32& x = a[n * 2 + z]; x = two(s[n][z * 2], s[n][z * 2 + 1]); any |= a2[n * 2 + z] = rest(s[n][z * 2], s[n][z * 2 + 1], x); }
    if (wn) UN for (int n = 0; n < 2; n++) UN for (int z = 0; z < 2; z++) { const int d = pos[z] - p0 - n * 8 - c4; wn[n * 2 + z] = two((u32)d < NEAR ? s[n][z * 2] : 0.f, (u32)(d - 1) < NEAR ? s[n][z * 2 + 1] : 0.f); }
    const bool more = __any_sync(~0u, any & 0x7FFF7FFFu);                                      // weights below 2^-13 have no rest
    const u32* b = v + (lane & 3) * 8 + r4; UN for (int n = 0; n < 16; n++) add(n, a, more ? a2 : nullptr, b[n * 64], b[n * 64 + 32]); }
};
// ---- loading: 8 lanes (li) hold a pair of tokens, 16 coordinates each. Halves go to shared memory as they are
struct Pair { u32 k[2][8], v[2][8]; };
__device__ __forceinline__ void half16(const u8* p, u32* o) { const uint4 a = ((const uint4*)p)[0], b = ((const uint4*)p)[1]; o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w; }
// tokens 2 pr, 2 pr + 1 of a block, coordinates 16 li ..: where the lane's groups of 4 words go. t token of the pair, b 0..1 (keys) or 0..3 (values)
__device__ __forceinline__ uint4* kto(u32* k, int pr, int li, int t, int b) { return (uint4*)(k + pr / 8 * TW + ((li * 2 + pr / 4 % 2) * 2 + b) * 32) + (pr % 4 * 2 + t); }
__device__ __forceinline__ uint4* vto(u32* v, int pr, int li, int b) { return (uint4*)(v + pr / 8 * TW + ((li * 2 + b / 2) * 2 + pr / 4 % 2) * 32) + (pr % 4 * 2 + (b & 1)); }
__device__ __forceinline__ void keys16(const u32 (*a)[8], u32* k, int pr, int li) { UN for (int t = 0; t < 2; t++) UN for (int b = 0; b < 2; b++) *kto(k, pr, li, t, b) = make_uint4(a[t][4 * b], a[t][4 * b + 1], a[t][4 * b + 2], a[t][4 * b + 3]); }
__device__ __forceinline__ void values16(const u32 (*a)[8], u32* v, int pr, int li) { UN for (int b = 0; b < 4; b++) { const u32 x = a[0][2 * b], y = a[1][2 * b], z = a[0][2 * b + 1], w = a[1][2 * b + 1]; *vto(v, pr, li, b) = make_uint4((x & 0xFFFF) | y << 16, x >> 16 | (y & 0xFFFF0000u), (z & 0xFFFF) | w << 16, z >> 16 | (w & 0xFFFF0000u)); } }
__device__ __forceinline__ void put16(const Pair& a, u32* k, u32* v, int pr, int li) { keys16(a.k, k, pr, li); values16(a.v, v, pr, li); }
template <int KIND> __device__ __forceinline__ void as_stored(float* x) {       // what get() gives back after put(), for 8 lanes of 16 coordinates: the same operations in the same order
  float g[4]; UN for (int j = 0; j < 4; j++) { g[j] = 0; UN for (int i = 0; i < 4; i++) g[j] = KIND == 1 ? fmaxf(g[j], fabsf(x[4 * j + i])) : g[j] + x[4 * j + i] * x[4 * j + i]; }
  float a = KIND == 1 ? fmaxf(fmaxf(g[0], g[1]), fmaxf(g[2], g[3])) : (g[0] + g[1]) + (g[2] + g[3]); UN for (int s = 1; s < 8; s *= 2) { const float o = __shfl_xor_sync(~0u, a, s); a = KIND == 1 ? fmaxf(a, o) : a + o; }
  const float st = h2f(f2h(KIND == 1 ? a / 127.f : sqrtf(a / D) * STEP4)), inv = 1.f / fmaxf(st, 1e-7f);
  UN for (int i = 0; i < 16; i++) x[i] = KIND == 1 ? st * (float)max(-127, min(127, (int)rintf(x[i] * inv))) : st * ((float)max(0, min(15, (int)floorf(x[i] * inv) + 8)) - 7.5f); }
struct Plain {                                                               // tokens outside sealed blocks: from the store, or new ones from k, v
  const float *k, *v; const u8* store; const u16* scale; Run R; int h, end; size_t kb; const u16* near;
  __device__ __forceinline__ void lost(int p, int li, int z, u32* o) const {  // what the store lost of 16 coordinates of the key (z = 0) or value of token p; 0 if it is not known
    if constexpr (CODEC == 1) { const bool fresh = p >= R.P && p < end; if (__any_sync(~0u, fresh)) { const float* s = (z ? v : k) + ((size_t)(fresh ? R.row + p - R.P : 0) * NKV + h) * D + li * 16; u32 a[8]; loss<16>(s, a); if (fresh) UN for (int i = 0; i < 8; i++) o[i] = a[i]; } if (fresh) return; }
    else if (p >= R.P && p < end) { const float* s = (z ? v : k) + ((size_t)(R.row + p - R.P) * NKV + h) * D + li * 16; UN for (int i = 0; i < 8; i++) o[i] = rest(s[2 * i], s[2 * i + 1], two(s[2 * i], s[2 * i + 1])); return; }
    if (p >= max(R.low, max(0, R.P - LN)) && p < end) half16((const u8*)(near + (((size_t)(R.slot * 2 + z) * NKV + h) * LN + p % LN) * D + li * 16), o); else UN for (int i = 0; i < 8; i++) o[i] = 0; }
  __device__ __forceinline__ void one(int p, int li, u32* ok, u32* ov) const {
    const bool fresh = p >= R.P, in = p < end && p >= 0 && (fresh || !WIN || p >= R.P - 1040); const int j = in && !fresh ? place(p) : 0; const size_t vb = kb + (size_t)NKV * RN, f = ((size_t)(in && fresh ? R.row + p - R.P : 0) * NKV + h) * D + li * 16;
    UN for (int z = 0; z < 2; z++) { u32* o = z ? ov : ok; const size_t b = (z ? vb : kb) + j; const float* s = (z ? v : k) + f;
      if constexpr (!ROT && CODEC == 0) { if (!fresh || !in) half16(store + b * VB + li * 32, o); else UN for (int i = 0; i < 8; i++) o[i] = two(s[2 * i], s[2 * i + 1]); }
      else { float X[16]; if (!fresh || !in) get<CODEC, 16>(store + b * VB, scale + b, li, X); else UN for (int i = 0; i < 16; i++) X[i] = s[i];
        if constexpr (ROT) if (__any_sync(~0u, fresh)) { float Y[16]; UN for (int i = 0; i < 16; i++) Y[i] = X[i]; rot<16>(Y, li); if (fresh) UN for (int i = 0; i < 16; i++) X[i] = Y[i]; }
        if constexpr (CODEC != 0) if (__any_sync(~0u, fresh)) { float Y[16]; UN for (int i = 0; i < 16; i++) Y[i] = X[i]; as_stored<CODEC>(Y); if (fresh) UN for (int i = 0; i < 16; i++) X[i] = Y[i]; }
        UN for (int i = 0; i < 8; i++) o[i] = two(X[2 * i], X[2 * i + 1]); } } }
};
#if TQ == 1
// levels of two numbers at once, as two halves in a word, by bit logic alone: M[p] = bit plane p of both numbers spread over their halves; a tree of selects picks the size, plane 0 is the sign. (Against tables in shared memory, 65,536 tokens, one token a step: 2 bits 1.58 to 1.72 ms, 3 bits 1.75 to 1.83, 4 bits 2.15 to 2.01.)
template <int Z> struct Lev { static constexpr int C = Z ? VC : KC, F = Z ? VF : KF, NP = C + (F > 0), N = 1 << (NP - 1); u32 t[N];
  __device__ __forceinline__ void init(int li) { const bool fine = li < F * 4; UN for (int i = 0; i < N; i++) { const float x = !F ? LC[C - 1][i] : fine ? LF[C - 1][i] : LC[C - 1][i >> 1]; t[i] = two(x, x); } }
  __device__ __forceinline__ u32 at(const u32* w, int s) const {                                               // w[p] >> s: bit 0 = number 0, bit 16 = number 1
    u32 y[N]; UN for (int i = 0; i < N; i++) y[i] = t[i];
    UN for (int p = NP - 1; p > 0; p--) { const u32 m = ((w[p] >> s) & 0x10001u) * 0xFFFFu; UN for (int i = 0; i < 1 << (p - 1); i++) y[i] = (m & y[2 * i + 1]) | (~m & y[2 * i]); }
    return y[0] | (~((w[0] >> s) << 15) & 0x80008000u); }
};
struct Raw { u32 k[KC + 1], v[VC + 1]; };                                    // bit planes of a pair of tokens, 16 coordinates
template <int C, int F> __device__ __forceinline__ void planes(const u8* b, int pr, int li, u32* w) { const u32* p = (const u32*)b; UN for (int i = 0; i < C; i++) w[i] = p[i * 256 + pr * 8 + li]; w[C] = F && li < F * 4 ? p[C * 256 + pr * 4 * F + li] : 0; }
__device__ __forceinline__ void put16(const Raw& a, u32* k, u32* v, int pr, int li, const Lev<0>& lk, const Lev<1>& lv) {
  UN for (int t = 0; t < 2; t++) { u32 z[Lev<0>::NP]; UN for (int p = 0; p < Lev<0>::NP; p++) { const u32 b = a.k[p] >> (16 * t); z[p] = (b & 0x5555u) | (b & 0xAAAAu) << 15; }      // neighbours i, i + 1 -> bits i, i + 16
    UN for (int b = 0; b < 2; b++) *kto(k, pr, li, t, b) = make_uint4(lk.at(z, b * 8), lk.at(z, b * 8 + 2), lk.at(z, b * 8 + 4), lk.at(z, b * 8 + 6)); }
  UN for (int b = 0; b < 4; b++) *vto(v, pr, li, b) = make_uint4(lv.at(a.v, b * 4), lv.at(a.v, b * 4 + 1), lv.at(a.v, b * 4 + 2), lv.at(a.v, b * 4 + 3)); }
#endif
#if TQ == 2
template <int Z> __device__ __forceinline__ void book16(const u8* b, const u16* cb, int e, int li, u32* o) {    // LoopVQ: sum of the code book entries of token e, 16 coordinates, without its length
  typedef Vq<Z> A; UN for (int s = 0; s < A::S; s++) UN for (int n = 0; n < 16 / A::C; n++) { const int g = li * 16 / A::C + n; const u32* c = (const u32*)(cb + ((s * A::G + g) * 256 + b[(s * BT + e) * A::G + g]) * A::C);
      UN for (int i = 0; i < A::C / 2; i++) { u32& y = o[n * A::C / 2 + i]; if (s == 0) y = c[i]; else { __half2 t = __hadd2(*(const __half2*)&y, *(const __half2*)&c[i]); y = *(u32*)&t; } } } }
#endif
#if TQ
__device__ __forceinline__ void mean128(const u8* m, int lane, u16* o) { float x[4]; mean4<4>(m, lane, x); *(uint2*)&o[lane * 4] = make_uint2(two(x[0], x[1]), two(x[2], x[3])); }
#endif
// what a compressed block needs besides its tiles: the means in shared memory (ms), q . mean of the rows, and at the end weight x mean of the values
__device__ __forceinline__ void qmean(const Rows& W, const u16* mk, int lane, float* qm) { const int r4 = lane / 4, c4 = 2 * (lane & 3); float s[4] = {0, 0, 0, 0};
  UN for (int c = 0; c < 8; c++) { const u32* b = (const u32*)(mk + c * 16 + c4); UN for (int i = 0; i < 2; i++) mma(s, W.A[i][c], r4 ? 0 : b[0], r4 ? 0 : b[4]); } UN for (int z = 0; z < 2; z++) qm[z] = __shfl_sync(~0u, s[2 * z], lane & ~3); }
__device__ __forceinline__ void vmean(Rows& W, const u16* mv, int lane, const float* w) { const int c4 = 2 * (lane & 3); UN for (int n = 0; n < 16; n++) { const u32 x = *(const u32*)(mv + n * 8 + c4); const float a = h2f((u16)x), b = h2f((u16)(x >> 16)); UN for (int z = 0; z < 2; z++) { W.O[n][2 * z] += w[z] * a; W.O[n][2 * z + 1] += w[z] * b; } } }
// rows y0 .. of the chat, q / sqrt(128) in the basis of the layer -> fp16 in shared memory; one warp a row, `rows` rows shared by the warps of the block
__device__ __forceinline__ void rowsq(const Run& R, const float* q, int f, int h, int rows, int part, u16 (*qs)[D]) { const int lane = threadIdx.x & 31;
  for (int y = threadIdx.x >> 5; y < rows; y += NW) { const int t = min((f + y) / 3, R.n - 1); const float* p = q + ((size_t)((R.row + t) * 24 + h * 3 + (f + y) % 3)) * D + lane * 4; float X[4]; UN for (int i = 0; i < 4; i++) X[i] = p[i]; if constexpr (ROT) rot<4>(X, lane); u32 o[2]; UN for (int i = 0; i < 2; i++) { const float a = X[2 * i] * RT, b = X[2 * i + 1] * RT; o[i] = two(a, b); if (part) o[i] = rest(a, b, o[i]); } *(uint2*)&qs[y][lane * 4] = make_uint2(o[0], o[1]); } }
#define ARGS const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ rel, const float* __restrict__ sink, const u16* __restrict__ bank, float* __restrict__ out, const Run* runs, u8* store, u16* scale, const u64* pt, int ptw, int koff, int voff, const u16* cb, u16* near

#if !PIECE
extern "C" __global__ void attend(ARGS, float* part, int* cnt) {
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, li = lane & 7, gw = lane >> 3, g = blockIdx.x, c = blockIdx.y, h = blockIdx.z, r4 = lane / 4, c4 = 2 * (lane & 3);
  const Run R = runs[g / GP]; const int f = g % GP * 16, live = min(16, 3 * R.n - f); if (live <= 0) return;
  __shared__ __align__(16) union { struct { struct { u32 k[TW], v[TW]; } t[NW]; float bt[NW][16][24]; u16 mu[NW][2][D]; } a; u16 q[16][D]; float o[NW][16][D]; } sm; __shared__ float sl[NW][16][2];
#if TQ == 1
  Lev<0> lk; Lev<1> lv; lk.init(li); lv.init(li);
#endif
  Rows W; W.init(R, f, h, lane, rel, sink, 0.f); UN for (int i = 0; i < 2; i++) { rowsq(R, q, f, h, 16, i, sm.q); __syncthreads(); W.load(i, lane, sm.q); __syncthreads(); }
  auto& S = sm.a.t[w]; auto* bt = sm.a.bt[w];
  // 1. plain tokens in tiles of 16 that start at multiples of 16; tile a belongs to warp a % (CHUNKS NW). Sliding: the window. Full: the 64 first tokens, then from edge() of the first query to the last query
  const Plain L = {k, v, store, scale, R, h, R.P + R.n, (size_t)(R.slot * 2 * NKV + h) * RN, near}; const int step = CHUNKS * NW, me = c * NW + w, last = (R.P + (f + live - 1) / 3) / T, first = WIN ? max(0, R.P + f / 3 - 1023) / T : edge(R.P + f / 3, R.base) / T;
  int far[2]; UN for (int z = 0; z < 2; z++) { far[z] = max(0, W.pos[z] - edge(W.pos[z], R.base) + 1); W.from[z] = 0; W.span[z] = W.pos[z] < 0 ? 0 : WIN ? 1024 : 1 << 30; }
  { Pair N[LD]; auto fetch = [&](int a) { UN for (int j = 0; j < LD; j++) UN for (int t = 0; t < 2; t++) L.one(a * T + 2 * (gw + 4 * j) + t, li, N[j].k[t], N[j].v[t]); };
    const int a0 = first + (me - first % step + step) % step; int a = !WIN && me < 4 && me <= last ? me : a0; if (a <= last) fetch(a);
    auto lost = [&](int p0, int z) { u32 x[LD][2][8]; UN for (int j = 0; j < LD; j++) UN for (int t = 0; t < 2; t++) L.lost(p0 + 2 * (gw + 4 * j) + t, li, z, x[j][t]); __syncwarp(); UN for (int j = 0; j < LD; j++) if (z) values16(x[j], S.v, gw + 4 * j, li); else keys16(x[j], S.k, gw + 4 * j, li); __syncwarp(); };
    while (a <= last) { const bool nr = NEAR && a * T + T > W.d0 - NEAR + 1; float ck[2][4]; u32 wn[4]; if (nr) { lost(a * T, 0); W.nearkeys(S.k, lane, ck); }
      __syncwarp(); UN for (int j = 0; j < LD; j++) put16(N[j], S.k, S.v, gw + 4 * j, li); const int p0 = a * T; if (!WIN && a >= 4) UN for (int z = 0; z < 2; z++) W.span[z] = W.pos[z] < 0 ? 0 : far[z];
      a = !WIN && a < 4 ? a0 : a + step; if (a <= last) fetch(a); __syncwarp(); W.tile(p0, S.k, S.v, bank, bt, lane, nullptr, nullptr, nullptr, nullptr, nr ? ck : nullptr, nr ? wn : nullptr); if (nr) { lost(p0, 1); W.nearvalues(S.v, lane, wn); } } }
  // 2. sealed blocks, a warp takes whole ones
  if constexpr (!WIN) { int u = 1 + me; const int U = edge(R.P + (f + live - 1) / 3, R.base) / BT; UN for (int z = 0; z < 2; z++) { W.from[z] = far[z]; W.span[z] = W.pos[z] < 0 ? 0 : 1 << 30; }
#if TQ
    typedef Sealed<0, 4> SK; typedef Sealed<1, 4> SV;
#if TQ == 1
    Raw N[LD]; auto fetch = [&](const u8* a, const u8* b, int s) { UN for (int j = 0; j < LD; j++) { const int pr = s * 8 + gw + 4 * j; planes<KC, KF>(a, pr, li, N[j].k); planes<VC, VF>(b, pr, li, N[j].v); } };
#else
    Pair N[LD]; auto fetch = [&](const u8* a, const u8* b, int s) { UN for (int j = 0; j < LD; j++) UN for (int t = 0; t < 2; t++) { const int e = s * 16 + 2 * (gw + 4 * j) + t; book16<0>(a, CB(0, h), e, li, N[j].k[t]); book16<1>(b, CB(1, h), e, li, N[j].v[t]); } };
#endif
    float rk[4], rv[4], nk[4], nv[4]; auto lens = [&](const u8* a, const u8* b, int s) { UN for (int i = 0; i < 4; i++) { const int e = s * 16 + (i / 2) * 8 + c4 + (i & 1); nk[i] = len8(a[SK::len + e]); nv[i] = len8(b[SV::len + e]); } };
    const u8 *a, *b; auto page = [&](int x) { const u8* pg = (const u8*)pt[R.slot * ptw + x]; a = pg + koff + h * SK::bytes; b = pg + voff + h * SV::bytes; }; if (u < U) { page(u); fetch(a, b, 0); lens(a, b, 0); }
    for (; u < U; u += step) { __syncwarp(); mean128(a + SK::mu, lane, sm.a.mu[w][0]); mean128(b + SV::mu, lane, sm.a.mu[w][1]); __syncwarp(); float qm[2], wt[2] = {0, 0}; qmean(W, sm.a.mu[w][0], lane, qm);
      for (int s = 0; s < 4; s++) { __syncwarp(); UN for (int j = 0; j < LD; j++) put16(N[j], S.k, S.v, gw + 4 * j, li
#if TQ == 1
          , lk, lv
#endif
          ); UN for (int i = 0; i < 4; i++) { rk[i] = nk[i]; rv[i] = nv[i]; }
        if (s < 3) { fetch(a, b, s + 1); lens(a, b, s + 1); } else if (u + step < U) { page(u + step); fetch(a, b, 0); lens(a, b, 0); }
        __syncwarp(); W.tile(u * BT + s * T, S.k, S.v, bank, bt, lane, rk, rv, qm, wt); }
      vmean(W, sm.a.mu[w][1], lane, wt); }
#else
    Pair N[LD]; auto fetch = [&](int x, int s) { const u8 *pg = (const u8*)pt[R.slot * ptw + x], *a = pg + koff + h * BT * 256, *b = pg + voff + h * BT * 256; UN for (int j = 0; j < LD; j++) UN for (int t = 0; t < 2; t++) { const int e = s * 16 + 2 * (gw + 4 * j) + t; half16(a + e * 256 + li * 32, N[j].k[t]); half16(b + e * 256 + li * 32, N[j].v[t]); } };
    if (u < U) fetch(u, 0);
    for (; u < U; u += step) for (int s = 0; s < 4; s++) { __syncwarp(); UN for (int j = 0; j < LD; j++) put16(N[j], S.k, S.v, gw + 4 * j, li); if (s < 3) fetch(u, s + 1); else if (u + step < U) fetch(u + step, 0); __syncwarp(); W.tile(u * BT + s * T, S.k, S.v, bank, bt, lane, nullptr, nullptr, nullptr, nullptr); }
#endif
  }
  // 3. sum of this block -> part [16 rows][CHUNKS][128 outputs, max, sum]
  __syncthreads(); float* P = part + (size_t)((g * NKV + h) * 16) * CHUNKS * (D + 2);
  UN for (int z = 0; z < 2; z++) { if (c4 == 0) { sl[w][r4 + 8 * z][0] = W.mx[z]; sl[w][r4 + 8 * z][1] = W.l[z]; } UN for (int n = 0; n < 16; n++) { sm.o[w][r4 + 8 * z][n * 8 + c4] = W.O[n][2 * z]; sm.o[w][r4 + 8 * z][n * 8 + c4 + 1] = W.O[n][2 * z + 1]; } }
  __syncthreads();
  for (int y = 0; y < live; y++) { float M = NINF, l = 0, e[NW], x = 0; UN for (int o = 0; o < NW; o++) M = fmaxf(M, sl[o][y][0]); UN for (int o = 0; o < NW; o++) { e[o] = expf(sl[o][y][0] - M); l += e[o] * sl[o][y][1]; x += e[o] * sm.o[o][y][tid]; }
    float* p = P + (y * CHUNKS + c) * (D + 2); p[tid] = x; if (tid == 0) { p[D] = M; p[D + 1] = l; } }
  // 4. the last block of this (group, head) merges
  __shared__ int done; __threadfence(); __syncthreads();
  if (tid == 0) done = atomicAdd(cnt + g * NKV + h, 1) == CHUNKS - 1;
  __syncthreads();
  if (done) { __threadfence(); if (tid == 0) cnt[g * NKV + h] = 0;
    for (int y = w; y < live; y += NW) { const int row = (R.row + (f + y) / 3) * 24 + h * 3 + (f + y) % 3; const float* p = P + y * CHUNKS * (D + 2); const float z = sink[row]; float M = z, l = 0, X[4] = {0, 0, 0, 0}, m[CHUNKS];
      UN for (int o = 0; o < CHUNKS; o++) m[o] = p[o * (D + 2) + D]; UN for (int o = 0; o < CHUNKS; o++) M = fmaxf(M, m[o]);
      UN for (int o = 0; o < CHUNKS; o++) { const float e = expf(m[o] - M); const float* a = p + o * (D + 2); l += e * a[D + 1]; UN for (int i = 0; i < 4; i++) X[i] += e * a[lane * 4 + i]; }
      l += expf(z - M); if constexpr (ROT) unrot<4>(X, lane); UN for (int i = 0; i < 4; i++) out[(size_t)row * D + lane * 4 + i] = X[i] / l; } }
  // 5. store the new tokens: the first block of the chat's first group
  if (c == 0 && f == 0) for (int n = w; n < R.n; n += NW) { const int j = place(R.P + n); const size_t o = ((size_t)(R.row + n) * NKV + h) * D + lane * 4;
    UN for (int z = 0; z < 2; z++) { const float* src = (z ? v : k) + o; const size_t b = L.kb + (size_t)z * NKV * RN + j; float X[4]; UN for (int i = 0; i < 4; i++) X[i] = src[i];
      if constexpr (ROT) rot<4>(X, lane); put<CODEC>(store + b * VB, scale + b, lane, X);
      if constexpr (CODEC == 1) { if (NEAR) { u32 a[2]; loss<4>(X, a); *(uint2*)&near[(((size_t)(R.slot * 2 + z) * NKV + h) * LN + (R.P + n) % LN) * D + lane * 4] = make_uint2(a[0], a[1]); } }
      else if (NEAR) { const u32 a = two(X[0], X[1]), e = two(X[2], X[3]); *(uint2*)&near[(((size_t)(R.slot * 2 + z) * NKV + h) * LN + (R.P + n) % LN) * D + lane * 4] = make_uint2(rest(X[0], X[1], a), rest(X[2], X[3], e)); } } }
}
#else
extern "C" __global__ void attend(ARGS) {
  int bx = blockIdx.x; const int who = chat(bx, [&](int i) { return (3 * runs[i].n + NW * 16 - 1) / (NW * 16); }); if (who < 0) return;
  const Run R = runs[who]; const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, li = lane & 7, grp = tid >> 3, h = blockIdx.y, r4 = lane / 4, c4 = 2 * (lane & 3), f = bx * NW * 16;
  __shared__ __align__(16) union { u16 q[NW * 16][D]; struct { u32 k[4 * TW], v[4 * TW]; } t; float o[NW / 2][16][D]; } sm; __shared__ float bt[NW][16][24]; __shared__ u16 mu[2][D];
#if TQ == 1
  Lev<0> lk; Lev<1> lv; lk.init(li); lv.init(li);
#endif
  Rows W; W.init(R, f + w * 16, h, lane, rel, sink, 1.f); UN for (int z = 0; z < 2; z++) { W.from[z] = 0; W.span[z] = WIN ? 1024 : 1 << 30; }
  UN for (int i = 0; i < 2; i++) { rowsq(R, q, f, h, NW * 16, i, sm.q); __syncthreads(); W.load(i, lane, sm.q + w * 16); __syncthreads(); }
  const Plain L = {k, v, store, scale, R, h, R.P + R.n, (size_t)(R.slot * 2 * NKV + h) * RN, near};
  const int end = R.P + min(R.n, (f + NW * 16 - 1) / 3 + 1); int p0 = WIN ? max(0, R.P + f / 3 - 1023) & ~63 : 0; auto sealed = [&](int p) { return !WIN && p >= BT && p < R.E; }; auto close = [&](int p) { return NEAR && p + BT > R.P + f / 3 - NEAR + 1; };      // from the first block with a near token on: 32 tokens at a time, the other half of the tiles holds their lost halves
  Pair N;
#if TQ
  typedef Sealed<0, 4> SK; typedef Sealed<1, 4> SV; const u8 *a, *b; auto page = [&](int p) { const u8* pg = (const u8*)pt[R.slot * ptw + p / BT]; a = pg + koff + h * SK::bytes; b = pg + voff + h * SV::bytes; };
#if TQ == 1
  Raw C;
#endif
#endif
  auto fetch = [&](int p) {
    if (sealed(p)) {
#if TQ == 1
      page(p); planes<KC, KF>(a, grp, li, C.k); planes<VC, VF>(b, grp, li, C.v);
#elif TQ == 2
      page(p); UN for (int t = 0; t < 2; t++) { book16<0>(a, CB(0, h), 2 * grp + t, li, N.k[t]); book16<1>(b, CB(1, h), 2 * grp + t, li, N.v[t]); }
#else
      const u8* pg = (const u8*)pt[R.slot * ptw + p / BT]; UN for (int t = 0; t < 2; t++) { const int e = h * BT + 2 * grp + t; half16(pg + koff + (size_t)e * 256 + li * 32, N.k[t]); half16(pg + voff + (size_t)e * 256 + li * 32, N.v[t]); }
#endif
    } else if (!close(p)) UN for (int t = 0; t < 2; t++) L.one(p + 2 * grp + t, li, N.k[t], N.v[t]);
    else { const int e = p + 2 * (grp & 15); if (grp < 16) UN for (int t = 0; t < 2; t++) L.one(e + t, li, N.k[t], N.v[t]); else UN for (int t = 0; t < 2; t++) { L.lost(e + t, li, 0, N.k[t]); L.lost(e + t, li, 1, N.v[t]); } } };
  fetch(p0);
  for (int step; p0 < end; p0 += step) {
    __syncthreads(); const bool z = TQ && sealed(p0), nr = close(p0); step = nr ? BT / 2 : BT; float qm[2], wt[2] = {0, 0}, rk[4][4], rv[4][4];
#if TQ == 1
    if (z) put16(C, sm.t.k, sm.t.v, grp, li, lk, lv); else put16(N, sm.t.k, sm.t.v, grp, li);
#else
    put16(N, sm.t.k, sm.t.v, grp, li);
#endif
#if TQ
    if (z) { if (w == 0) mean128(a + SK::mu, lane, mu[0]); if (w == 1) mean128(b + SV::mu, lane, mu[1]); UN for (int s = 0; s < 4; s++) UN for (int i = 0; i < 4; i++) { const int e = s * 16 + (i / 2) * 8 + c4 + (i & 1); rk[s][i] = len8(a[SK::len + e]); rv[s][i] = len8(b[SV::len + e]); } }
#endif
    if (p0 + step < end) fetch(p0 + step);
    __syncthreads(); if (z) qmean(W, mu[0], lane, qm);
    if (nr) for (int s = 0; s < 2; s++) { float ck[2][4]; u32 wn[4]; W.nearkeys(sm.t.k + (s + 2) * TW, lane, ck); W.tile(p0 + s * T, sm.t.k + s * TW, sm.t.v + s * TW, bank, bt[w], lane, nullptr, nullptr, nullptr, nullptr, ck, wn); W.nearvalues(sm.t.v + (s + 2) * TW, lane, wn); }
    else for (int s = 0; s < 4; s++) W.tile(p0 + s * T, sm.t.k + s * TW, sm.t.v + s * TW, bank, bt[w], lane, z ? rk[s] : nullptr, z ? rv[s] : nullptr, qm, z ? wt : nullptr);
    if (z) vmean(W, mu[1], lane, wt); }
  if constexpr (!ROT) { UN for (int z = 0; z < 2; z++) if (W.pos[z] >= 0) { const int y = f + w * 16 + r4 + 8 * z; float* o = out + ((size_t)(R.row + y / 3) * 24 + h * 3 + y % 3) * D + c4; const float e = 1.f / W.l[z]; UN for (int n = 0; n < 16; n++) { o[n * 8] = W.O[n][2 * z] * e; o[n * 8 + 1] = W.O[n][2 * z + 1] * e; } } }
  else for (int H = 0; H < 2; H++) { __syncthreads(); if (w / 4 == H) UN for (int z = 0; z < 2; z++) { const float e = 1.f / W.l[z]; UN for (int n = 0; n < 16; n++) UN for (int i = 0; i < 2; i++) sm.o[w % 4][r4 + 8 * z][n * 8 + c4 + i] = W.O[n][2 * z + i] * e; }
    __syncthreads(); for (int x = w; x < 64; x += NW) { float X[4]; UN for (int i = 0; i < 4; i++) X[i] = sm.o[x / 16][x % 16][lane * 4 + i]; unrot<4>(X, lane); const int y = f + H * 64 + x; if (y < 3 * R.n) UN for (int i = 0; i < 4; i++) out[((size_t)(R.row + y / 3) * 24 + h * 3 + y % 3) * D + lane * 4 + i] = X[i]; } }
}
#endif
