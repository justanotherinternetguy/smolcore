// kv_attention_fp32.cu : steps of up to 16 tokens, everything in fp32 without tensor cores: the exact yardstick for kv_attention.cu, and the only reader of EST 1 (QJL bit) and DYN 1 (LoopKV's second read). The attention of Neutrino-2 in one launch: scores against the stored keys, position bias, sink, softmax, sum of the values, and storing the new tokens.
// In : q [m, 24, 128], k and v [m, 8, 128] of the new tokens, rel [m, 24, 16], sink [m, 24], all fp32 and after their norms; bank [1024, 16] fp32 = the layer's bias profiles, one row a distance;
//      runs [16, 8] int32, one row a chat (GP groups of QT queries): 0 slot, 1 P = position of the sequence's first new token, 2 E = sealed blocks end here (a multiple of 64), 3 row of that token in q, k, v, 4 n = new tokens.
// Out: out [m, 24, 128] fp32 = softmax([q.k / sqrt(128) + bias, sink]) [v, 0]. Rows past n are not written.
// Query head a reads key-value head a / 3. A sliding layer (WIN = 1) sees distances 0..1023, a full layer everything before it.
// Plain store [slot][key, value][8][RN][vector]: ring of RN = 1040 for sliding layers; for full layers the 64 first tokens + a ring of 336. Sealed blocks of 64 tokens: pt [slot][block] = address of a page.
// Work: grid G x CHUNKS x 8 blocks of 256 threads. The CHUNKS blocks of one (group, key-value head) share the tokens and leave partial sums in `part`; the last to finish merges them, so a layer is one launch.
// A new token never overwrites an entry that a query of the same launch can see (1023 + 16 < 1040, 256 + 63 + 16 < 336), so storing is part of the launch if APPEND = 1.
// Own code. Ideas: online softmax over split tokens (FlashDecoding), last block merges (LoopKV, arXiv:2611.04137), attention in the rotated basis (SealKV, arXiv:2612.02036).
// build: QT=1 GP=1 WIN=1 CODEC=0 TQ=0 CHUNKS=16 APPEND=1
// build: QT=1 GP=1 WIN=1 CODEC=1 TQ=0 CHUNKS=16 APPEND=1
// build: QT=1 GP=1 WIN=1 CODEC=2 TQ=0 CHUNKS=16 APPEND=1
// build: QT=1 GP=1 WIN=0 CODEC=0 TQ=0 CHUNKS=16 APPEND=1
// build: QT=2 GP=1 WIN=1 CODEC=0 TQ=0 CHUNKS=16 APPEND=1
// build: QT=2 GP=1 WIN=1 CODEC=1 TQ=0 CHUNKS=16 APPEND=1
// build: QT=2 GP=1 WIN=1 CODEC=2 TQ=0 CHUNKS=16 APPEND=1
// build: QT=2 GP=1 WIN=0 CODEC=0 TQ=0 CHUNKS=16 APPEND=1
// build: QT=4 GP=1 WIN=1 CODEC=0 TQ=0 CHUNKS=16 APPEND=1
// build: QT=4 GP=1 WIN=1 CODEC=1 TQ=0 CHUNKS=16 APPEND=1
// build: QT=4 GP=1 WIN=1 CODEC=2 TQ=0 CHUNKS=16 APPEND=1
// build: QT=4 GP=1 WIN=0 CODEC=0 TQ=0 CHUNKS=16 APPEND=1
// build: QT=1 GP=1 WIN=0 CODEC=0 TQ=1 EST=0 KC=2 KF=2 VC=2 VF=1 DYN=1 CHUNKS=16 APPEND=1
// build: QT=2 GP=1 WIN=0 CODEC=0 TQ=1 EST=0 KC=2 KF=2 VC=2 VF=1 DYN=1 CHUNKS=16 APPEND=1
// build: QT=4 GP=1 WIN=0 CODEC=0 TQ=1 EST=0 KC=2 KF=2 VC=2 VF=1 DYN=1 CHUNKS=16 APPEND=1
// build: QT=1 GP=1 WIN=0 CODEC=0 TQ=1 EST=1 KC=2 KF=2 VC=2 VF=2 DYN=0 CHUNKS=16 APPEND=1
// build: QT=1 GP=1 WIN=0 CODEC=0 TQ=2 KC=8 KS=1 VC=8 VS=1 VP=1 CHUNKS=16 APPEND=1
// build: QT=4 GP=1 WIN=0 CODEC=0 TQ=2 KC=4 KS=1 VC=8 VS=1 VP=1 CHUNKS=16 APPEND=1
// build: QT=4 GP=1 WIN=0 CODEC=0 TQ=2 KC=8 KS=2 VC=8 VS=1 VP=1 CHUNKS=16 APPEND=1
#include "kv_codec.cuh"
constexpr int NH = 3 * QT, CPL = QT == 1 ? 16 : QT == 2 ? 8 : 4, LPS = D / CPL, GPW = 32 / LPS, NW = 8, NG = NW * GPW, RPL = LPS == 8 ? 2 : 1;
constexpr float RT = 0.08838834764831845f, CUT = 27.f, HOTCUT = 9.704f;                      // 1 / sqrt(128); values are not read for tokens under e^-27 of the best weight so far: at most 131,072 x 2e-12 of the sum
constexpr bool TQ2 = TQ == 1 && EST;                                              // the extra bit lives in a second rotated basis
// DYN = 1: the extra bit of a value is read only for tokens within 2^-14 of the best weight so far (LoopKV's rule)
struct Run { int slot, P, E, row, n, r5, r6, r7; };

extern "C" __global__ void attend(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ rel, const float* __restrict__ sink, const float* __restrict__ bank,
    float* __restrict__ out, const Run* runs, u8* store, u16* scale, const u64* pt, int ptw, int koff, int voff, const u16* cb, float* part, int* cnt) {
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, li = lane & (LPS - 1), gw = lane / LPS, g = blockIdx.x, c = blockIdx.y, h = blockIdx.z;
  const Run R = runs[g / GP]; const int first = g * QT, live = min(QT, R.row + R.n - first); if (live <= 0) return;
  __shared__ float sm[NW][3][D], sl[NW][NH][2];
  float Q[NH][CPL], O[NH][CPL], Q2[TQ2 ? NH : 1][CPL], O2[TQ2 ? NH : 1][CPL], r[NH][RPL], mx[NH], l[NH], s[NH]; int pos[QT];
  UN for (int t = 0; t < QT; t++) { const int row = first + (t < live ? t : 0); pos[t] = t < live ? R.P + row - R.row : -1;
    UN for (int a = 0; a < 3; a++) { const int y = t * 3 + a, H = h * 3 + a; const float *p = q + (row * 24 + H) * D + li * CPL, *e = rel + (row * 24 + H) * 16;
      UN for (int i = 0; i < CPL; i++) { Q[y][i] = p[i]; O[y][i] = 0; }
      if constexpr (ROT) rot<CPL>(Q[y], li);
      UN for (int i = 0; i < CPL; i++) Q[y][i] *= RT;
      if constexpr (TQ2) { UN for (int i = 0; i < CPL; i++) { Q2[y][i] = Q[y][i]; O2[y][i] = 0; } rot<CPL>(Q2[y], li, 1); }
      UN for (int i = 0; i < RPL; i++) r[y][i] = li * RPL < 16 ? e[li * RPL + i] : 0.f;
      mx[y] = sink[row * 24 + H]; l[y] = 0; } }
  // scores of the token at position p with key X; true if any head of the warp wants its value. All lanes of a warp run this together.
  auto score = [&](int p, const float* X, const float* base = nullptr, const float* X2 = nullptr) {
    bool any = false;
    UN for (int t = 0; t < QT; t++) { const int dt = pos[t] - p; const bool see = dt >= 0 && (!WIN || dt < 1024); float b[RPL];
      UN for (int i = 0; i < RPL; i++) b[i] = see && dt < 1024 && li * RPL < 16 ? bank[dt * 16 + li * RPL + i] : 0.f;
      UN for (int a = 0; a < 3; a++) { const int y = t * 3 + a; float z = 0;
        UN for (int i = 0; i < RPL; i++) z += r[y][i] * b[i];
        UN for (int i = 0; i < CPL; i++) z += Q[y][i] * X[i];
        if constexpr (TQ2) if (X2) UN for (int i = 0; i < CPL; i++) z += Q2[y][i] * X2[i];
        if (base) z += base[y];                                                                              // the part of q.mean that this lane holds
        UN for (int o = 1; o < LPS; o *= 2) z += __shfl_xor_sync(~0u, z, o);
        s[y] = see ? z : NINF; any |= s[y] > mx[y] - CUT; } }
    return __any_sync(~0u, any) != 0; };
  auto add = [&](const float* V, float* lu = nullptr, const float* V2 = nullptr) {                              // lu = weight of the current block, scaled like l
    UN for (int y = 0; y < NH; y++) { float f, e = 1.f;
      if (s[y] > mx[y]) { f = expf(mx[y] - s[y]); mx[y] = s[y]; l[y] *= f; UN for (int i = 0; i < CPL; i++) O[y][i] *= f; if (lu) lu[y] *= f; if constexpr (TQ2) UN for (int i = 0; i < CPL; i++) O2[y][i] *= f; }
      else e = expf(s[y] - mx[y]);
      l[y] += e; if (lu) lu[y] += e; UN for (int i = 0; i < CPL; i++) O[y][i] += e * V[i];
      if constexpr (TQ2) if (V2) UN for (int i = 0; i < CPL; i++) O2[y][i] += e * V2[i]; } };
  // 1. plain tokens, dealt out one by one: [the first 64,] the recent ones, the new ones
  const int S = WIN ? 0 : min(64, R.P), h0 = WIN ? max(0, R.P - 1023) : R.P > 64 ? max(64, R.E) : R.P, A = S + R.P - h0 + first + live - R.row;
  const size_t kb = (size_t)(R.slot * 2 * NKV + h) * RN, vb = kb + (size_t)NKV * RN;
  for (int i0 = (c * NW + w) * GPW; i0 < A; i0 += CHUNKS * NG) {
    const int i = i0 + gw; const bool on = i < A; const int p = on ? (i < S ? i : h0 + i - S) : 1 << 30, j = on ? place(p) : 0; const bool fresh = on && p >= R.P;
    const size_t f = ((size_t)(fresh ? R.row + p - R.P : 0) * NKV + h) * D + li * CPL;
    auto load = [&](const float* src, size_t b, float* X) {
      if (!fresh) get<CODEC, CPL>(store + (b + j) * VB, scale + b + j, li, X); else UN for (int n = 0; n < CPL; n++) X[n] = src[f + n];
      if constexpr (ROT) if (__any_sync(~0u, fresh)) { float Y[CPL]; UN for (int n = 0; n < CPL; n++) Y[n] = X[n]; rot<CPL>(Y, li); if (fresh) UN for (int n = 0; n < CPL; n++) X[n] = Y[n]; }
      if (fresh) UN for (int n = 0; n < CPL; n++) X[n] = h2f(f2h(X[n])); };
    float X[CPL]; load(k, kb, X); if (!score(p, X)) continue;
    float V[CPL]; load(v, vb, V); add(V); }
  // 2. sealed blocks: each warp takes whole blocks, its groups 64 / GPW tokens each
  if constexpr (!WIN) for (int u = 1 + c * NW + w; u < R.E / BT; u += CHUNKS * NW) {
    const u8* pg = (const u8*)pt[R.slot * ptw + u];
#if TQ
    typedef Sealed<0, CPL> SK; typedef Sealed<1, CPL> SV; const u8 *pk = pg + koff + h * SK::bytes, *pv = pg + voff + h * SV::bytes; const u16 *ck = CB(0, h), *cv = CB(1, h); float X[CPL], X2[CPL], base[NH], lu[NH]; bool used = false;
    SK::mean(pk, li, X); UN for (int y = 0; y < NH; y++) { lu[y] = base[y] = 0; UN for (int i = 0; i < CPL; i++) base[y] += Q[y][i] * X[i]; }
    for (int i = 0; i < BT / GPW; i++) { const int e = gw * (BT / GPW) + i; SK::get(pk, ck, e, li, true, X, X2); if (!score(u * BT + e, X, base, X2)) continue;
      bool hot = !DYN; if constexpr (DYN) { UN for (int y = 0; y < NH; y++) hot |= s[y] > mx[y] - HOTCUT; hot = __any_sync(~0u, hot); }
      SV::get(pv, cv, e, li, hot, X, X2); add(X, lu, X2); used = true; }
    if (used) { SV::mean(pv, li, X); UN for (int y = 0; y < NH; y++) UN for (int i = 0; i < CPL; i++) O[y][i] += lu[y] * X[i]; }
#else
    const u8 *pk = pg + koff + h * BT * 256, *pv = pg + voff + h * BT * 256;
    for (int i = 0; i < BT / GPW; i++) { const int e = gw * (BT / GPW) + i; float X[CPL]; get<0, CPL>(pk + e * 256, nullptr, li, X); if (!score(u * BT + e, X)) continue;
      float V[CPL]; get<0, CPL>(pv + e * 256, nullptr, li, V); add(V); }
#endif
  }
  // 3. sum of this block -> part
  if constexpr (TQ2) UN for (int y = 0; y < NH; y++) { unrot<CPL>(O2[y], li, 1); UN for (int i = 0; i < CPL; i++) O[y][i] += O2[y][i]; }
  float* P = part + (size_t)((g * NKV + h) * NH) * CHUNKS * (D + 2);
  UN for (int y = 0; y < NH; y++) { float a = mx[y]; UN for (int o = LPS; o < 32; o *= 2) a = fmaxf(a, __shfl_xor_sync(~0u, a, o)); if (!lane) sl[w][y][0] = a; }
  __syncthreads();
  UN for (int y = 0; y < NH; y++) { float a = sl[0][y][0]; UN for (int o = 1; o < NW; o++) a = fmaxf(a, sl[o][y][0]);
    const float f = expf(mx[y] - a); l[y] *= f; UN for (int o = LPS; o < 32; o *= 2) l[y] += __shfl_xor_sync(~0u, l[y], o);
    UN for (int i = 0; i < CPL; i++) { O[y][i] *= f; UN for (int o = LPS; o < 32; o *= 2) O[y][i] += __shfl_xor_sync(~0u, O[y][i], o); }
    if (!lane) sl[w][y][1] = l[y]; if (tid == 0) P[(y * CHUNKS + c) * (D + 2) + D] = a; }
  __syncthreads();
  if (tid < NH) { float a = 0; UN for (int o = 0; o < NW; o++) a += sl[o][tid][1]; P[(tid * CHUNKS + c) * (D + 2) + D + 1] = a; }
  UN for (int t = 0; t < QT; t++) {
    if (gw == 0) UN for (int a = 0; a < 3; a++) UN for (int i = 0; i < CPL; i++) sm[w][a][li * CPL + i] = O[t * 3 + a][i];
    __syncthreads();
    if (tid < D) UN for (int a = 0; a < 3; a++) { float z = 0; UN for (int o = 0; o < NW; o++) z += sm[o][a][tid]; P[((t * 3 + a) * CHUNKS + c) * (D + 2) + tid] = z; }
    __syncthreads(); }
  // 4. the last block of this key-value head merges
  __shared__ int last; __threadfence(); __syncthreads();
  if (tid == 0) last = atomicAdd(cnt + g * NKV + h, 1) == CHUNKS - 1;
  __syncthreads();
  if (last) { __threadfence(); if (tid == 0) cnt[g * NKV + h] = 0;
    for (int y = w; y < 3 * live; y += NW) { const int row = first + y / 3, H = h * 3 + y % 3; const volatile float* p = P + y * CHUNKS * (D + 2); const float z = sink[row * 24 + H]; float M = z, L = 0, X[4] = {0, 0, 0, 0};
      for (int o = 0; o < CHUNKS; o++) M = fmaxf(M, p[o * (D + 2) + D]);
      for (int o = 0; o < CHUNKS; o++) { const float f = expf(p[o * (D + 2) + D] - M); L += f * p[o * (D + 2) + D + 1]; UN for (int i = 0; i < 4; i++) X[i] += f * p[o * (D + 2) + lane * 4 + i]; }
      L += expf(z - M); if constexpr (ROT) unrot<4>(X, lane);
      UN for (int i = 0; i < 4; i++) out[(row * 24 + H) * D + lane * 4 + i] = X[i] / L; } }
  // 5. store the new tokens (once a sequence: the first block of the group that starts it)
#if APPEND
  if (c == 0 && first == R.row) for (int n = w; n < R.n; n += NW) { const int j = place(R.P + n); const size_t f = ((size_t)(R.row + n) * NKV + h) * D + lane * 4;
    UN for (int z = 0; z < 2; z++) { const float* src = z ? v : k; const size_t b = (z ? vb : kb) + j; float X[4]; UN for (int i = 0; i < 4; i++) X[i] = src[f + i];
      if constexpr (ROT) rot<4>(X, lane); put<CODEC>(store + b * VB, scale + b, lane, X); } }
#endif
}
