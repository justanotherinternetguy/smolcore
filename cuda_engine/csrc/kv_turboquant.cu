// kv_turboquant.cu : moves tokens into long-term storage. append: new tokens -> plain store (prompt pieces; steps of up to 16 tokens store inside `attend`). seal: whole blocks of 64 tokens -> pages.
// In : k, v [m, 8, 128] fp32 of the new tokens; runs (see kv_attention.cu; 5 = E after sealing); the plain store of one layer. A token before P is read from the store, a later one from k, v.
// Out: append: store entries of the last RN tokens (and the first 64). seal: page + koff / voff + head * bytes: fp16 [64][128] if TQ = 0, else the block mean, the lengths and the bit planes of kv_codec.cuh.
// One block of a head: mean over its 64 tokens (4-bit, SealKV's idea: removes what all tokens share and a rotation cannot), rest divided by its length, coordinates rounded to the levels of kv_codec.cuh.
#include "kv_codec.cuh"
// build: WIN=1 CODEC=0 TQ=0 NEAR=32
// build: WIN=1 CODEC=1 TQ=0 NEAR=32 -fmad=false
// build: WIN=0 CODEC=0 TQ=1 EST=0 KC=3 KF=2 VC=3 VF=2 -fmad=false
// build: WIN=1 CODEC=2 TQ=0 -fmad=false
// build: WIN=0 CODEC=0 TQ=0
// build: WIN=0 CODEC=0 TQ=0 NEAR=32
// build: WIN=0 CODEC=0 TQ=1 EST=0 KC=2 KF=2 VC=2 VF=1 -fmad=false
// build: WIN=0 CODEC=0 TQ=1 EST=1 KC=2 KF=2 VC=2 VF=2 -fmad=false
// build: WIN=0 CODEC=0 TQ=2 KC=8 KS=1 VC=8 VS=1 VP=0 -fmad=false
// build: WIN=0 CODEC=0 TQ=2 KC=4 KS=2 VC=8 VS=1 VP=2 -fmad=false
struct Run { int slot, P, E, row, n, E2, r6, r7; };

// grid (rows / 8, 8 heads, 2), block 256: warp w stores row 8 x + w of k and v, whichever chat it belongs to
extern "C" __global__ void append(const float* k, const float* v, const Run* runs, u8* store, u16* scale, u16* near) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5); int i = 0; while (i < 16 && !(row >= runs[i].row && row < runs[i].row + runs[i].n)) i++; if (i == 16) return;
  const Run R = runs[i]; const int n = row - R.row, lane = threadIdx.x & 31, h = blockIdx.y, z = blockIdx.z, p = R.P + n, end = R.P + R.n;
  if ((WIN ? p < end - 1040 : p >= 64 && p < end - 336)) return;
  const float* s = (z ? v : k) + ((size_t)(R.row + n) * NKV + h) * D + lane * 4; float X[4] = {s[0], s[1], s[2], s[3]}; if constexpr (ROT) rot<4>(X, lane);
  const size_t b = ((size_t)(R.slot * 2 + z) * NKV + h) * RN + place(p); put<CODEC>(store + b * VB, scale + b, lane, X);
  if constexpr (CODEC == 1) { if (NEAR && p >= end - LN) { u32 o[2]; loss<4>(X, o); *(uint2*)&near[(((size_t)(R.slot * 2 + z) * NKV + h) * LN + p % LN) * D + lane * 4] = make_uint2(o[0], o[1]); } }
  else if (NEAR && p >= end - LN) { const u32 a = two(X[0], X[1]), c = two(X[2], X[3]); *(uint2*)&near[(((size_t)(R.slot * 2 + z) * NKV + h) * LN + p % LN) * D + lane * 4] = make_uint2(rest(X[0], X[1], a), rest(X[2], X[3], c)); }
}
#if TQ == 1
template <int C, int F> __device__ void encode(const float* k, const float* v, const Run& R, int u, int h, int z, const u8* src, u8* to) {
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31; __shared__ float sm[8][D]; float X[8][4], m[4] = {0, 0, 0, 0}; constexpr int L = tq_len(C, F);
  UN for (int i = 0; i < 8; i++) { const int p = u * BT + w * 8 + i;
    if (p < R.P) get<0, 4>(src + place(p) * VB, nullptr, lane, X[i]); else { const float* s = (z ? v : k) + ((size_t)(R.row + p - R.P) * NKV + h) * D + lane * 4; UN for (int n = 0; n < 4; n++) X[i][n] = s[n]; rot<4>(X[i], lane); }
    UN for (int n = 0; n < 4; n++) m[n] += X[i][n]; }
  UN for (int n = 0; n < 4; n++) sm[w][lane * 4 + n] = m[n];
  __syncthreads();
  float q = 0; UN for (int n = 0; n < 4; n++) { m[n] = 0; UN for (int o = 0; o < 8; o++) m[n] += sm[o][lane * 4 + n]; m[n] /= BT; q += m[n] * m[n]; } UN for (int o = 1; o < 32; o *= 2) q += __shfl_xor_sync(~0u, q, o);
  const u16 hs = f2h(fmaxf(sqrtf(q / D) * STEP4, 1e-6f)); const float st = h2f(hs); u32 mc = 0; UN for (int n = 0; n < 4; n++) { const int c = max(0, min(15, (int)floorf(m[n] / st) + 8)); mc |= c << (4 * n); m[n] = st * (c - 7.5f); }
  u8* M = to + L + 64 * (1 + EST); if (w == 0) { ((u16*)M)[lane] = (u16)mc; if (lane == 0) *(u16*)(M + 64) = hs; }
  u32 W[C + 1]; UN for (int i = 0; i < 8; i++) { const int e = w * 8 + i; float a = 0, d = 0, g = 0, y[4]; UN for (int n = 0; n < 4; n++) { X[i][n] -= m[n]; a += X[i][n] * X[i][n]; } UN for (int o = 1; o < 32; o *= 2) a += __shfl_xor_sync(~0u, a, o);
    const float s = fmaxf(sqrtf(a / D), 1e-6f); if (!(i & 1)) UN for (int c = 0; c <= C; c++) W[c] = 0;
    const float s8 = len8(to8(s)); const int sh = (lane & 3) * 4 + (i & 1) * 16; const bool has = F && lane * 4 < F * 64;
    UN for (int n = 0; n < 4; n++) { const float t = fabsf(X[i][n]) / s; int c = 0; UN for (int o = 0; o < (1 << (C - 1)) - 1; o++) c += t > LT[C - 1][o]; const int f = t > LC[C - 1][c]; const float l = !EST && has ? LF[C - 1][2 * c + f] : LC[C - 1][c];
      d += t * l; y[n] = X[i][n] - copysignf(l * s8, X[i][n]); W[0] |= (u32)(X[i][n] >= 0) << (sh + n); UN for (int o = 1; o < C; o++) W[o] |= ((c >> (C - 1 - o)) & 1u) << (sh + n); if (!EST) W[C] |= (u32)f << (sh + n); }
    if constexpr (EST) { rot<4>(y, lane, 1); UN for (int n = 0; n < 4; n++) { g += y[n] * y[n]; W[C] |= (u32)(y[n] >= 0) << (sh + n); } }
    UN for (int o = 1; o < 32; o *= 2) { d += __shfl_xor_sync(~0u, d, o); g += __shfl_xor_sync(~0u, g, o); }
    if (lane == 0) { to[L + e] = to8(EST ? s : s * D / fmaxf(d, 1e-6f)); if (EST) to[L + 64 + e] = to8(QJ * sqrtf(g / D)); }              // sum t^2 = 128, so x.x / (level.x) = s 128 / sum t l
    if (i & 1) UN for (int c = 0; c <= C; c++) { u32 a = W[c]; a |= __shfl_xor_sync(~0u, a, 1); a |= __shfl_xor_sync(~0u, a, 2); if ((lane & 3) == 0) { if (c < C) ((u32*)to)[c * 256 + (e >> 1) * 8 + lane / 4] = a; else if (has) ((u32*)to)[C * 256 + (e >> 1) * 4 * F + lane / 4] = a; } } }
}
#endif
#if !WIN && TQ != 2
// grid (blocks, 8 heads, 2), block 256: the blocks E / 64 .. E2 / 64 - 1 of all chats of the launch, chat after chat
extern "C" __global__ void seal(const float* k, const float* v, const Run* runs, const u8* store, const u16* scale, const u64* pt, int ptw, int koff, int voff) {
  int x = blockIdx.x; const int who = chat(x, [&](int i) { return max(0, runs[i].E2 - max(runs[i].E, 64)) / BT; }); if (who < 0) return;
  const Run R = runs[who]; const int u = max(R.E, 64) / BT + x, h = blockIdx.y, z = blockIdx.z;
  u8* to = (u8*)pt[R.slot * ptw + u] + (z ? voff : koff); const size_t b = ((size_t)(R.slot * 2 + z) * NKV + h) * RN;
#if TQ
  if (z) encode<VC, VF>(k, v, R, u, h, z, store + b * VB, to + (size_t)h * tq_bytes(VC, VF)); else encode<KC, KF>(k, v, R, u, h, z, store + b * VB, to + (size_t)h * tq_bytes(KC, KF));
#else
  const int lane = threadIdx.x & 31; for (int e = threadIdx.x >> 5; e < BT; e += 8) { const int p = u * BT + e; float X[4];
    if (p < R.P) get<0, 4>(store + (b + place(p)) * VB, nullptr, lane, X); else { const float* s = (z ? v : k) + ((size_t)(R.row + p - R.P) * NKV + h) * D + lane * 4; UN for (int i = 0; i < 4; i++) X[i] = s[i]; }
    put<0>(to + ((size_t)h * BT + e) * 256, nullptr, lane, X); }
#endif
}
#endif
#if TQ == 2
// Three passes of one looped layer. A prompt piece keeps the keys and values of passes 1 and 2 until pass 3 is there: stage [pass][keys, values][m][8][128] fp16.
// hold: grid (m / 8, 8, 2): k, v of pass VP -> stage. unhold: stage -> plain store of pass VP. seal3: grid (blocks, 8, 2): whole blocks of the three plain stores (tokens before P) and the stage -> page.
extern "C" __global__ void hold(const float* k, const float* v, const Run* runs, u16* stage, int m) {
  const Run R = runs[0]; const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, h = blockIdx.y, z = blockIdx.z; if (n >= R.n) return; const size_t f = ((size_t)n * NKV + h) * D + lane * 4;
  const float* s = (z ? v : k) + (size_t)R.row * NKV * D + f; float X[4] = {s[0], s[1], s[2], s[3]}; put<0>((u8*)(stage + ((size_t)(VP * 2 + z) * m) * NKV * D + ((size_t)n * NKV + h) * D), nullptr, lane, X); }
extern "C" __global__ void unhold(const u16* stage, const Run* runs, u8* store, int m) {
  const Run R = runs[0]; const int n = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, h = blockIdx.y, z = blockIdx.z, p = R.P + n, end = R.P + R.n; if (n >= R.n || (p >= 64 && p < end - 336)) return;
  float X[4]; get<0, 4>((const u8*)(stage + ((size_t)(VP * 2 + z) * m + n) * NKV * D + h * D), nullptr, lane, X); put<0>(store + (((size_t)(R.slot * 2 + z) * NKV + h) * RN + place(p)) * VB, nullptr, lane, X); }
template <int Z> __device__ __forceinline__ void seal3z(const u16* stage, int M, const Run* runs, const u8* s0, const u8* s1, const u8* s2, const u64* pt, int ptw, int koff, int voff, const u16* cb) {
  typedef Vq<Z> A; const Run R = runs[0]; const int u = max(R.E, 64) / BT + blockIdx.x, h = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31; if (u * BT >= R.E2) return; const u8* st[3] = {s0, s1, s2};
  u8* to = (u8*)pt[R.slot * ptw + u] + (Z ? voff : koff) + (size_t)h * A::bytes; __shared__ float sm[8][3][D]; float X[8][3][4], m[3][4]; const size_t b = ((size_t)(R.slot * 2 + Z) * NKV + h) * RN;
  UN for (int r = 0; r < 3; r++) { UN for (int n = 0; n < 4; n++) m[r][n] = 0; UN for (int i = 0; i < 8; i++) { const int p = u * BT + w * 8 + i; get<0, 4>(p < R.P ? st[r] + (b + place(p)) * VB : (const u8*)(stage + ((size_t)(r * 2 + Z) * M + p - R.P) * NKV * D + h * D), nullptr, lane, X[i][r]); UN for (int n = 0; n < 4; n++) m[r][n] += X[i][r][n]; }
    UN for (int n = 0; n < 4; n++) sm[w][r][lane * 4 + n] = m[r][n]; }
  __syncthreads();
  UN for (int r = 0; r < 3; r++) { float q = 0; UN for (int n = 0; n < 4; n++) { m[r][n] = 0; UN for (int o = 0; o < 8; o++) m[r][n] += sm[o][r][lane * 4 + n]; m[r][n] /= BT; q += m[r][n] * m[r][n]; } UN for (int o = 1; o < 32; o *= 2) q += __shfl_xor_sync(~0u, q, o);
    const u16 hs = f2h(fmaxf(sqrtf(q / D) * STEP4, 1e-6f)); const float t = h2f(hs); u32 mc = 0; UN for (int n = 0; n < 4; n++) { const int c = max(0, min(15, (int)floorf(m[r][n] / t) + 8)); mc |= c << (4 * n); m[r][n] = t * (c - 7.5f); }
    u8* M4 = to + A::L + r * 144 + 64; if (w == 0) { ((u16*)M4)[lane] = (u16)mc; if (lane == 0) *(u16*)(M4 + 64) = hs; }
    UN for (int i = 0; i < 8; i++) { float a = 0; UN for (int n = 0; n < 4; n++) { X[i][r][n] -= m[r][n]; a += X[i][r][n] * X[i][r][n]; } UN for (int o = 1; o < 32; o *= 2) a += __shfl_xor_sync(~0u, a, o); const u8 c = to8(sqrtf(a / D)); if (lane == 0) to[A::L + r * 144 + w * 8 + i] = c; const float f = 1.f / len8(c); UN for (int n = 0; n < 4; n++) X[i][r][n] *= f; } }
  const int g = lane * 4 / A::C, half = (lane * 4) % A::C; const size_t P = (size_t)NKV * (Vq<0>::book + Vq<1>::book); cb = CB(Z, h);
  for (int s = 0; s < A::S; s++) { float best[8]; int id[8]; UN for (int i = 0; i < 8; i++) { best[i] = 1e30f; id[i] = 0; } const u16* c = cb + (size_t)(s * A::G + g) * 256 * A::C + half;
    auto entry = [&](int e, float C[3][4]) { UN for (int r = 0; r < 3; r++) { const uint2 a = *(const uint2*)(c + r * P + e * A::C); C[r][0] = h2f((u16)a.x); C[r][1] = h2f((u16)(a.x >> 16)); C[r][2] = h2f((u16)a.y); C[r][3] = h2f((u16)(a.y >> 16)); } };
    for (int e = 0; e < 256; e++) { float C[3][4]; entry(e, C); UN for (int i = 0; i < 8; i++) { float d = 0; UN for (int r = 0; r < 3; r++) UN for (int n = 0; n < 4; n++) { const float f = X[i][r][n] - C[r][n]; d += f * f; } if constexpr (A::C == 8) d += __shfl_xor_sync(~0u, d, 1); if (d < best[i]) { best[i] = d; id[i] = e; } } }
    UN for (int i = 0; i < 8; i++) { if (half == 0) to[(s * BT + w * 8 + i) * A::G + g] = (u8)id[i]; if (A::S > 1) { float C[3][4]; entry(id[i], C); UN for (int r = 0; r < 3; r++) UN for (int n = 0; n < 4; n++) X[i][r][n] -= C[r][n]; } } }
}
extern "C" __global__ void seal3(const u16* stage, int M, const Run* runs, const u8* s0, const u8* s1, const u8* s2, const u64* pt, int ptw, int koff, int voff, const u16* cb) {
  if (blockIdx.z) seal3z<1>(stage, M, runs, s0, s1, s2, pt, ptw, koff, voff, cb); else seal3z<0>(stage, M, runs, s0, s1, s2, pt, ptw, koff, voff, cb); }
#endif
#if !WIN
// grid (1, 8, 2), block 256: sealed block E / 64 back to the plain store (after a cut in the middle of it)
extern "C" __global__ void unseal(const float*, const float*, const Run* runs, u8* store, u16* scale, const u64* pt, int ptw, int koff, int voff, const u16* cb) {
  const Run R = runs[0]; const int u = R.E / BT, h = blockIdx.y, z = blockIdx.z, lane = threadIdx.x & 31;
  const u8* pg = (const u8*)pt[R.slot * ptw + u] + (z ? voff : koff); const size_t b = ((size_t)(R.slot * 2 + z) * NKV + h) * RN;
  for (int e = threadIdx.x >> 5; e < BT; e += 8) { float X[4];
#if TQ
    float m[4], y[4];
    if (z) { typedef Sealed<1, 4> S; const u8* b = pg + (size_t)h * S::bytes; S::mean(b, lane, m); S::get(b, CB(1, h), e, lane, true, X, y); } else { typedef Sealed<0, 4> S; const u8* b = pg + (size_t)h * S::bytes; S::mean(b, lane, m); S::get(b, CB(0, h), e, lane, true, X, y); }
    if constexpr (TQ == 1 && EST) { unrot<4>(y, lane, 1); UN for (int i = 0; i < 4; i++) X[i] += y[i]; } UN for (int i = 0; i < 4; i++) X[i] += m[i];
#else
    get<0, 4>(pg + ((size_t)h * BT + e) * 256, nullptr, lane, X);
#endif
    put<0>(store + (b + place(u * BT + e)) * VB, nullptr, lane, X); }
}
#endif
