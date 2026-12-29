// kv_codec.cuh : how one key or value vector of 128 numbers is stored and read back. Shared by kv_attention.cu and kv_turboquant.cu.
// Plain stores (rings, first and last tokens): CODEC 0 = fp16, 1 = int8 with one fp16 scale a vector, 2 = int4 in the rotated basis with one fp16 step a vector.
// A lane works on CPL neighbouring coordinates; LPS = 128 / CPL lanes make a vector, so 32 / LPS vectors run side by side in a warp.
// Rotation R = H diag(sign) / sqrt(128), H = Sylvester +-1 Hadamard matrix: orthogonal, so q.k = Rq.Rk and an output is turned back by R^T.
// Own code. Papers: TurboQuant arXiv:2504.19874, QJL arXiv:2406.03482, SealKV arXiv:2612.02036 (attention in the rotated basis).
#pragma once
#include <cuda_fp16.h>
#ifndef EST
#define EST 0
#endif
#ifndef DYN
#define DYN 0
#endif
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned int u32; typedef unsigned long long u64;
#define UN _Pragma("unroll")
constexpr float NINF = -3e38f;
constexpr int D = 128, NKV = 8, BT = 64;                                   // head size, key-value heads, tokens in a sealed block
constexpr u32 SG[2][4] = {{0x9E3779B9u, 0x7F4A7C15u, 0xF39CC060u, 0x5CEDC834u}, {0x2545F491u, 0x4F6CDD1Du, 0xD1B54A32u, 0xD192ED03u}};   // two fixed random sign vectors
__device__ __forceinline__ float sgn(float x, int which, int i) { return __uint_as_float(__float_as_uint(x) ^ ((SG[which][i >> 5] >> (i & 31)) << 31)); }
__device__ __forceinline__ float h2f(u16 x) { __half h; *(u16*)&h = x; return __half2float(h); }
__device__ __forceinline__ u16 f2h(float x) { __half h = __float2half_rn(x); return *(u16*)&h; }

// x[CPL] of each lane <- Hadamard transform of the whole vector / sqrt(128)
template <int CPL> __device__ __forceinline__ void wht(float* x, int li) {
  UN for (int s = 1; s < CPL; s *= 2) UN for (int i = 0; i < CPL; i++) if (!(i & s)) { float a = x[i], b = x[i + s]; x[i] = a + b; x[i + s] = a - b; }
  UN for (int s = 1; s < D / CPL; s *= 2) UN for (int i = 0; i < CPL; i++) { float o = __shfl_xor_sync(~0u, x[i], s); x[i] = (li & s) ? o - x[i] : x[i] + o; }
  UN for (int i = 0; i < CPL; i++) x[i] *= 0.08838834764831845f;
}
template <int CPL> __device__ __forceinline__ void rot(float* x, int li, int which = 0) { UN for (int i = 0; i < CPL; i++) x[i] = sgn(x[i], which, li * CPL + i); wht<CPL>(x, li); }
template <int CPL> __device__ __forceinline__ void unrot(float* x, int li, int which = 0) { wht<CPL>(x, li); UN for (int i = 0; i < CPL; i++) x[i] = sgn(x[i], which, li * CPL + i); }

// WIN = 1 sliding layer, 0 full layer; CODEC of the plain store; TQ = 1: sealed blocks compressed one layer at a time, the whole layer works in the rotated basis; TQ = 2: sealed blocks hold one code for three passes (LoopVQ), natural basis
constexpr int RN = WIN ? 1040 : 400; constexpr bool ROT = CODEC == 2 || TQ == 1;
__device__ __forceinline__ int place(int p) { return WIN ? p % 1040 : p < 64 ? p : 64 + p % 336; }      // where the plain store keeps position p
constexpr int vbytes(int codec) { return codec == 0 ? 256 : codec == 1 ? 128 : 64; }
constexpr int VB = vbytes(CODEC);
__device__ __forceinline__ u32 two(float a, float b) { return f2h(a) | (u32)f2h(b) << 16; }
__device__ __forceinline__ u32 rest(float a, float b, u32 h) { return two(a - h2f((u16)h), b - h2f((u16)(h >> 16))); }      // what two(a, b) = h lost
// a launch for prompt pieces may hold several chats: which of the 16 rows of runs unit x belongs to, if row i has count(i) units; x becomes the number within that chat; -1: none
template <class F> __device__ __forceinline__ int chat(int& x, F count) { for (int i = 0; i < 16; i++) { const int c = count(i); if (x < c) return i; x -= c; } return -1; }
#ifndef NEAR
#define NEAR 0                                                               // > 0 (fp16 and int8 stores): a query reads keys and values of the last NEAR tokens, itself included, with what the store loses
#endif
constexpr int LN = NEAR ? 2 * NEAR : 1;                                      // entries of the ring of lost halves [slot][key, value][8][LN][D] fp16; a step of 16 after 16 tokens were taken back needs NEAR + 15
constexpr float STEP4 = 0.3352f;                                            // best step of a uniform 16-level quantiser for a unit normal
// read CPL coordinates, starting at li * CPL, of the vector stored at p; scale = its entry in the scale array (kinds 1, 2)
template <int KIND, int CPL> __device__ __forceinline__ void get(const u8* p, const u16* scale, int li, float* x) {
  if constexpr (KIND == 0) {
    if constexpr (CPL >= 8) UN for (int b = 0; b < CPL / 8; b++) { uint4 w = ((const uint4*)p)[li * CPL / 8 + b]; u32 a[4] = {w.x, w.y, w.z, w.w}; UN for (int i = 0; i < 8; i++) x[b * 8 + i] = h2f((u16)(a[i / 2] >> (16 * (i & 1)))); }
    else { uint2 w = ((const uint2*)p)[li]; x[0] = h2f((u16)w.x); x[1] = h2f((u16)(w.x >> 16)); x[2] = h2f((u16)w.y); x[3] = h2f((u16)(w.y >> 16)); }
  } else {
    float s = h2f(*scale); const u32* q = (const u32*)p;
    if constexpr (KIND == 1) UN for (int b = 0; b < CPL / 4; b++) { u32 w = q[li * CPL / 4 + b]; UN for (int i = 0; i < 4; i++) x[b * 4 + i] = s * (float)(signed char)(w >> (8 * i)); }
    else { u32 w[CPL > 8 ? 2 : 1]; UN for (int b = 0; b < (CPL > 8 ? 2 : 1); b++) w[b] = q[li * CPL / 8 + b]; int o = CPL < 8 ? (li & 1) * 16 : 0;
      UN for (int i = 0; i < CPL; i++) x[i] = s * ((float)((w[i / 8] >> (o + 4 * (i & 7))) & 15) - 7.5f); }
  }
}
// what an int8 store loses of a vector: x - fp16(what get() gives back), as halves; CPL coordinates a lane, all lanes of the warp take part. (fp16 stores: rest() of two())
template <int CPL> __device__ __forceinline__ void loss(const float* x, u32* o) {
  float a = 0, y[CPL]; UN for (int i = 0; i < CPL; i++) a = fmaxf(a, fabsf(x[i])); UN for (int s = 1; s < D / CPL; s *= 2) a = fmaxf(a, __shfl_xor_sync(~0u, a, s));
  const float st = h2f(f2h(a / 127.f)), inv = 1.f / fmaxf(st, 1e-7f); UN for (int i = 0; i < CPL; i++) y[i] = st * (float)max(-127, min(127, (int)rintf(x[i] * inv)));
  UN for (int i = 0; i < CPL / 2; i++) o[i] = rest(x[2 * i], x[2 * i + 1], two(y[2 * i], y[2 * i + 1])); }
// a whole warp (4 coordinates a lane, already in the basis of the codec) writes one vector
template <int KIND> __device__ __forceinline__ void put(u8* p, u16* scale, int lane, const float* x) {
  if constexpr (KIND == 0) ((uint2*)p)[lane] = make_uint2(f2h(x[0]) | (u32)f2h(x[1]) << 16, f2h(x[2]) | (u32)f2h(x[3]) << 16);
  else {
    float a = 0; UN for (int i = 0; i < 4; i++) a = KIND == 1 ? fmaxf(a, fabsf(x[i])) : a + x[i] * x[i];
    UN for (int s = 1; s < 32; s *= 2) { float o = __shfl_xor_sync(~0u, a, s); a = KIND == 1 ? fmaxf(a, o) : a + o; }
    u16 hs = f2h(KIND == 1 ? a / 127.f : sqrtf(a / D) * STEP4); if (lane == 0) *scale = hs;
    float inv = 1.f / fmaxf(h2f(hs), 1e-7f); u32 w = 0;
    if constexpr (KIND == 1) { UN for (int i = 0; i < 4; i++) w |= ((u32)max(-127, min(127, (int)rintf(x[i] * inv))) & 255u) << (8 * i); ((u32*)p)[lane] = w; }
    else { UN for (int i = 0; i < 4; i++) w |= (u32)max(0, min(15, (int)floorf(x[i] * inv) + 8)) << (4 * i); ((u16*)p)[lane] = (u16)w; }
  }
}

__device__ __forceinline__ float len8(u8 c) { return exp2f((c - 128) * .0625f); }                             // vector lengths as 8-bit logarithms, 4.4 % a step
__device__ __forceinline__ u8 to8(float x) { return (u8)max(0, min(255, (int)rintf(log2f(fmaxf(x, 1e-6f)) * 16.f) + 128)); }
#if TQ == 1
// Sealed blocks of 64 tokens, one head, keys or values, everything in the rotated basis: x = mean + rho * level.
// TurboQuant: a rotated vector divided by its length has coordinates of one known law (density (1 - x^2)^62.5), so one table of best levels (Lloyd-Max for that law, computed once) serves every vector.
// C coarse planes (sign, then size, high bit first) + F / 2 of a plane with one more bit a coordinate (F = 1: coordinates 0..63 only). Bits a number = C + F / 2 + 0.14 (length, mean).
// The extra bit, EST 0 (ours, default): is the coordinate above its coarse level; rho = x.x / (level.x), which makes the estimate of q.x unbiased (as in RaBitQ, arXiv:2405.12497).
//               EST 1 (TurboQuant's inner-product version, needs F = 2): sign of a second rotation of the rest r, decoded as sqrt(pi / 2) |r| / 128 S^T sign; unbiased, but twice the squared error of EST 0 (tests/test_kv.py).
// Bytes: planes [C][32 token pairs][8 words: 16 coordinates of the even token low, of the odd token high], extra plane [32][4 F words], 64 lengths (8-bit logarithm), [64 rest lengths if EST], mean 64 (4-bit) + its fp16 step.
constexpr float LC[4][8] = {{.7995f}, {.4525f, 1.5053f}, {.2446f, .7536f, 1.337f, 2.1318f}, {.1282f, .3872f, .6547f, .9384f, 1.2492f, 1.6057f, 2.0472f, 2.6899f}};
constexpr float LF[4][16] = {{.3794f, 1.3651f}, {.2226f, .6997f, 1.2142f, 1.9365f}, {.1217f, .3699f, .6231f, .8932f, 1.1829f, 1.5158f, 1.908f, 2.479f},
  {.064f, .1927f, .322f, .4534f, .587f, .7245f, .8661f, 1.0141f, 1.1692f, 1.3348f, 1.5126f, 1.7092f, 1.929f, 2.1888f, 2.5072f, 2.9804f}};
constexpr float LT[4][7] = {{}, {.9789f}, {.4991f, 1.0453f, 1.7344f}, {.2577f, .5209f, .7966f, 1.0938f, 1.4275f, 1.8265f, 2.3686f}};
constexpr float QJ = 1.2533141f;                                            // sqrt(pi / 2)
constexpr int tq_len(int C, int F) { return C * 1024 + F * 512; }           // where the lengths start
constexpr int tq_bytes(int C, int F) { return tq_len(C, F) + 64 * (1 + EST) + 80; }
// coordinates li * CPL ... of token e; fine = read the extra bit. EST 1: the extra bits go to x2 (basis 2) as +-1
template <int C, int F, int CPL> __device__ __forceinline__ void tq_get(const u8* b, int e, int li, float rho, bool fine, float* x, float* x2 = nullptr) {
  const int c0 = li * CPL, wi = c0 >> 4, sh = (e & 1) * 16 + (c0 & 15); const u32* p = (const u32*)b; u32 w[C], r = 0; const bool has = F && fine && c0 < F * 64;
  UN for (int i = 0; i < C; i++) w[i] = p[i * 256 + (e >> 1) * 8 + wi] >> sh;
  if (has) r = p[C * 256 + (e >> 1) * 4 * F + wi] >> sh;
  if constexpr (EST) if (x2) UN for (int i = 0; i < CPL; i++) x2[i] = has ? ((r >> i) & 1 ? 1.f : -1.f) : 0.f;
  const bool near = has && !EST;
  if constexpr (C <= 2) { float t[1 << (C - 1)][2]; UN for (int u = 0; u < 1 << (C - 1); u++) UN for (int f = 0; f < 2; f++) t[u][f] = rho * (near ? LF[C - 1][2 * u + f] : LC[C - 1][u]);
    UN for (int i = 0; i < CPL; i++) { const bool f = (r >> i) & 1; float a = f ? t[0][1] : t[0][0]; if constexpr (C == 2) { const float o = f ? t[1][1] : t[1][0]; a = (w[1] >> i) & 1 ? o : a; }
      x[i] = __uint_as_float(__float_as_uint(a) ^ ((~w[0] << (31 - i)) & 0x80000000u)); } }
  else UN for (int i = 0; i < CPL; i++) { u32 u = 0; UN for (int j = 1; j < C; j++) u = u << 1 | ((w[j] >> i) & 1); const float a = rho * (near ? LF[C - 1][2 * u + ((r >> i) & 1)] : LC[C - 1][u]);
      x[i] = __uint_as_float(__float_as_uint(a) ^ ((~w[0] << (31 - i)) & 0x80000000u)); }
}
template <int Z, int CPL> struct Sealed {                                    // Z 0 keys, 1 values; b = this head's part of the page
  static constexpr int C = Z ? VC : KC, F = Z ? VF : KF, L = tq_len(C, F), bytes = tq_bytes(C, F), len = L, mu = L + 64 * (1 + EST);      // len: 64 vector lengths, mu: block mean
  __device__ static __forceinline__ void mean(const u8* b, int li, float* x);
  __device__ static __forceinline__ void get(const u8* b, const u16*, int e, int li, bool fine, float* x, float* x2) { tq_get<C, F, CPL>(b, e, li, len8(b[L + e]), fine, x, x2); if constexpr (EST) if (x2) { const float f = len8(b[L + 64 + e]); UN for (int i = 0; i < CPL; i++) x2[i] *= f; } }
};
#endif
#if TQ
template <int CPL> __device__ __forceinline__ void mean4(const u8* m, int li, float* x) {                   // m = mean codes, then their step
  const float s = h2f(*(const u16*)(m + 64)); UN for (int i = 0; i < CPL; i++) { const int c = li * CPL + i; x[i] = s * ((float)((m[c >> 1] >> (4 * (c & 1))) & 15) - 7.5f); } }
#endif
#if TQ == 1
template <int Z, int CPL> __device__ __forceinline__ void Sealed<Z, CPL>::mean(const u8* b, int li, float* x) { mean4<CPL>(b + L + 64 * (1 + EST), li, x); }
#elif TQ == 2
// LoopVQ (idea: arXiv:2611.05304; codebooks by k-means on this model's own keys and values, no fine-tuning): C channels of the same token in all three passes of a looped layer = one vector of 3 C numbers = S codes of 8 bits.
// Keys have C = KC, S = KS, values VC, VS. Bytes of a head: codes [S][64 tokens][128 / C], then for each pass 64 lengths, 64 mean (4-bit), its step, pad to 144. VP = the pass that reads.
// Codebooks, fp16: cb [pass]{keys, values}[8 heads][S][128 / C][256][C]; readers get the part of their pass.
template <int Z> struct Vq { static constexpr int C = Z ? VC : KC, S = Z ? VS : KS, G = D / C, L = S * BT * G, bytes = L + 3 * 144, book = S * G * 256 * C; };
template <int Z, int CPL> struct Sealed {
  typedef Vq<Z> A; static constexpr int bytes = A::bytes, len = A::L + VP * 144, mu = len + 64;
  __device__ static __forceinline__ void mean(const u8* b, int li, float* x) { mean4<CPL>(b + A::L + VP * 144 + 64, li, x); }
  __device__ static __forceinline__ void get(const u8* b, const u16* cb, int e, int li, bool, float* x, float*) {          // cb = part of this head, keys or values
    constexpr int C = A::C, W = CPL < C ? CPL : C; const float rho = len8(b[A::L + VP * 144 + e]); UN for (int i = 0; i < CPL; i++) x[i] = 0;
    UN for (int s = 0; s < A::S; s++) UN for (int n = 0; n < CPL / W; n++) { const int g = li * CPL / C + n; const uint2* c = (const uint2*)(cb + ((s * A::G + g) * 256 + b[(s * BT + e) * A::G + g]) * C + (li * CPL) % C);
      UN for (int q = 0; q < W / 4; q++) { const uint2 a = c[q]; x[n * W + q * 4] += h2f((u16)a.x); x[n * W + q * 4 + 1] += h2f((u16)(a.x >> 16)); x[n * W + q * 4 + 2] += h2f((u16)a.y); x[n * W + q * 4 + 3] += h2f((u16)(a.y >> 16)); } }
    UN for (int i = 0; i < CPL; i++) x[i] *= rho; }
};
#define CB(z, h) (cb + (z) * NKV * Vq<0>::book + (h) * Vq<z>::book)          // codebooks of one head
#endif
#ifndef CB
#define CB(z, h) cb
#endif
