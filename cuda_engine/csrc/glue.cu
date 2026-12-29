// glue.cu : the first step of a pass through the model, and choosing tokens.
// embed   in: ids [m]. out: block state 0 [m][2304] fp32 = embed_norm(row of the packed embedding). Only the rows asked for are decoded (4 bit, 3 bit, trellis r = 7, or plain bf16). One block a token.
// choose  in: logits [m][V], how [m] = (1 / T, -, top_p, top_k; 0 = off), seed [m]. out: best [m] = the drawn token (same key as in kernel head), how[m].y = smallest logit allowed to be drawn,
//         top values / ids [m][K], sorted. One block a row: a histogram of 4,096 slices between the largest logit and 60 below it, then the slice that matters once more in 4,096 parts, so the
//         limit is exact to 4e-6 in the logit. Order of the rules: temperature, top_k, top_p over what is left. The draw is argmax(logit / T + Gumbel noise), which is a draw from the softmax.
// Sources: docs/FORMAT.md for the packing, engine/codebook.py for the table rule; transformers models/inkling2_loop (Apache-2.0) for the norm.
// build: WIDTH=1 PREFILL=0
#include "dense.cuh"
struct Emb { const u32* where; const u8* q4; const half* s4; const u8* q3; const half* s3; const u8* tail; const half* alpha; const bf16* plain; const u32* lut; const float *lev3, *lev4, *sign, *mix, *norm; };   // where [token] = tier << 30 | row in the tier
extern __shared__ float sm[];
DEV u32 mix16(u32 s) { s = (s ^ (s >> 8)) & 0xFFFF; s = (s * 0x88B5) & 0xFFFF; s = (s ^ (s >> 7)) & 0xFFFF; return (s * 0xDB2D) & 0xFFFF; }
extern "C" __global__ void embed(const Emb* Ep, const int* ids, float* out, const int* ctl) {
    const Emb& E = *Ep; const int b = blockIdx.x, i = threadIdx.x, l = lane(), cw = warp(); if (b >= ctl[1]) return; const u32 a = E.where[ids[b]], tier = a >> 30, row = a & 0x3FFFFFFF; float v[8], *Z = sm;
    UNROLL for (int c = 0; c < 8; c++) {
        const int ch = i * 8 + c;
        if (tier == 3) v[c] = bf(E.plain[row * C + ch]);
        else if (tier == 0) v[c] = E.lev4[(E.q4[(size_t)row * 1152 + (ch >> 1)] >> (4 * (ch & 1))) & 15] * __half2float(E.s4[row * 18 + (ch >> 7)]);
        else if (tier == 1) { const u8* q = E.q3 + (size_t)row * 864 + (ch * 3 >> 3); const int s = (ch * 3) & 7; const u32 w = q[0] | (s > 5 ? (u32)q[1] << 8 : 0u); v[c] = E.lev3[(w >> s) & 7] * __half2float(E.s3[row * 18 + (ch >> 7)]); }
        else {
            const int tile = ch / 576, t = ch % 576 / 4, end = 7 * (t + 1); const u8* q = E.tail + ((size_t)row * 4 + tile) * 126; u32 w = 0; const int first = (end - 16 + 1008) % 1008; for (int k = 0; k < 3; k++) w = (w << 8) | q[(first / 8 + k) % 126];
            const u32 p = mix16((w >> (8 - first % 8)) & 0xFFFF), h = p ^ (p >> 9), e = E.lut[h & 1023]; const float f = (float)(int)(i8)(e >> (8 * ((ch + (h >> 14)) & 3))); v[c] = ((h >> (10 + (ch & 3))) & 1 ? -f : f) * __half2float(E.alpha[row]) * (1.f / 36.f);
        }
    }
    if (tier != 3) {                                                          // back to true coordinates: w = Q s : mix (sum over the second index), Hadamard, signs
        UNROLL for (int c = 0; c < 8; c++) Z[i * 8 + c] = v[c]; __syncthreads(); UNROLL for (int c = 0; c < 8; c++) { v[c] = 0; for (int s = 0; s < 9; s++) v[c] += E.mix[cw * 9 + s] * Z[(s * 32 + l) * 8 + c]; }
        UNROLL for (int q = 1; q < 8; q <<= 1) UNROLL for (int c = 0; c < 8; c++) if (!(c & q)) { const float p = v[c], r = v[c + q]; v[c] = p + r; v[c + q] = p - r; }
        UNROLL for (int q = 1; q < 32; q <<= 1) UNROLL for (int c = 0; c < 8; c++) { const float p = __shfl_xor_sync(~0u, v[c], q); v[c] = (l & q) ? p - v[c] : p + v[c]; }
        UNROLL for (int c = 0; c < 8; c++) v[c] *= E.sign[i * 8 + c] * (1.f / 16.f);
    }
    float n[1] = {0.f}; UNROLL for (int c = 0; c < 8; c++) n[0] += v[c] * v[c]; __syncthreads(); block_sum<1>(n, sm, 9); const float f = rsqrtf(n[0] / C + EPS); UNROLL for (int c = 0; c < 8; c++) out[b * C + i * 8 + c] = v[c] * f * E.norm[i * 8 + c];
}
static constexpr int BINS = 4096;
// histogram of [hi - BINS * w, hi]: slice (hi - v) / w. count and mass (fixed point, 2^-32 of the largest token) of the slices -> cnt, sum
DEV void slices(const float* v, int V, float hi, float w, float top, float beta, u32* cnt, u64* sum) {
    for (int k = threadIdx.x; k < BINS; k += blockDim.x) { cnt[k] = 0; sum[k] = 0; } __syncthreads();
    for (int k = threadIdx.x; k < V; k += blockDim.x) { const float x = v[k], d = (hi - x) / w; if (d >= 0.f && d < BINS) { atomicAdd(cnt + (int)d, 1u); atomicAdd(sum + (int)d, (u64)(expf((x - top) * beta) * 4294967296.f)); } }
    __syncthreads();
}
extern "C" __global__ void choose(const float* logits, int V, float4* how, const uint2* seed, u64* best, float* tv, int* ti, int K, const int* ctl) {
    const int r = blockIdx.x, T = threadIdx.x; if (r >= ctl[1]) return; const float* v = logits + (size_t)r * V; const float4 h = how[r]; const float beta = h.x > 0.f ? h.x : 1.f; float* S = sm; u32* cnt = (u32*)(sm + 64); u64* sum = (u64*)(sm + 64 + BINS); float2* list = (float2*)(sm + 64);
    float m = -INF; for (int k = T; k < V; k += blockDim.x) m = fmaxf(m, v[k]); UNROLL for (int f = 16; f; f >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, f)); if (lane() == 0) S[warp()] = m; __syncthreads(); for (int w = 0; w < blockDim.x / 32; w++) m = fmaxf(m, S[w]); __syncthreads();
    // limit(want tokens) and limit(p of the mass above `floor`): S[40] = value limit; S[41..44] = work
    auto limit = [&](int want, float p, float floor) {                        // smallest value v0 so that the tokens >= v0 are at least `want` (want > 0) or hold at least p of the mass of tokens >= floor
        float hi = m, w = 60.f / BINS; u64 before = 0, need = 0; u32 seen = 0; float out = floor;
        for (int round = 0; round < 2; round++) {
            slices(v, V, hi, w, m, beta, cnt, sum);
            if (T == 0) {
                if (round == 0 && want <= 0) { u64 all = 0; for (int k = 0; k < BINS; k++) if (hi - (k + 1) * w >= floor - w) all += sum[k]; need = (u64)((double)all * p); }
                int k = 0; for (; k < BINS - 1; k++) { if (want > 0 ? seen + cnt[k] >= (u32)want : before + sum[k] >= need) break; seen += cnt[k]; before += sum[k]; } hi -= k * w; w /= BINS; S[41] = hi; S[42] = w;
            }
            __syncthreads(); hi = S[41]; w = S[42]; __syncthreads();
        }
        out = fmaxf(floor, hi - w * BINS); return out;                        // lower edge of the found part: it stays in
    };
    float low = -INF; const int tk = (int)h.w; if (tk > 0 && tk < V) low = limit(tk, 0.f, low); if (h.z > 0.f && h.z < 1.f) low = limit(0, h.z, low); if (T == 0) how[r].y = low;
    u64 top = 0; for (int k = T; k < V; k += blockDim.x) if (v[k] >= low && v[k] > -INF) { const u64 q = rank_key(h.x > 0.f ? v[k] * h.x + gumbel(seed[r], k) : v[k], k); if (q > top) top = q; }
    if (T == 0) best[r] = 0; __syncthreads(); UNROLL for (int f = 16; f; f >>= 1) { const u64 o = __shfl_xor_sync(~0u, top, f); if (o > top) top = o; } if (lane() == 0) atomicMax(best + r, top);
    if (K > 0) {                                                              // K best, sorted: all tokens >= limit(K) go to a list (ties and the last thin slice may add a few), then each finds its rank
        const float lo = limit(K, 0.f, -INF); u32* n = (u32*)S + 50; if (T == 0) *n = 0; __syncthreads(); for (int k = T; k < V; k += blockDim.x) if (v[k] >= lo) { const u32 a = atomicAdd(n, 1u); if (a < 4096) list[a] = make_float2(v[k], __int_as_float(k)); }
        __syncthreads(); const int N = min(*n, 4096u); for (int a = T; a < N; a += blockDim.x) { const u64 q = rank_key(list[a].x, __float_as_int(list[a].y)); int place = 0; for (int b = 0; b < N && place < K; b++) place += rank_key(list[b].x, __float_as_int(list[b].y)) > q; if (place < K) { tv[r * K + place] = list[a].x; ti[r * K + place] = __float_as_int(list[a].y); } }
    }
}
