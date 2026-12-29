// prefill.cuh : the dense part for many tokens (m = 17..2,048), used by fused_dense_fp4.cu. The same arithmetic as for small m, cut the other way: one block per token for the small work,
// one block per (128 rows x 64 tokens) for the products. Launches of a layer: big_mix [, big_down, big_up, big_done], big_side, products, big_post, ring_save, [attention], big_o, big_side, products, big_mix [, big_down, big_up, big_done], ring_save.
// Products run on the tensor cores in whole numbers (mma.sync m16n8k32, s8 x s8 -> s32) or, for comparison, with plain FMA (prod_fma). An input x (with one scale for a token and 128 columns) and a level w are each three signed digits
// to the base 256: x w = 2^32 x2 w2 + 2^24 (x2 w1 + x1 w2) + 2^16 (x2 w0 + x1 w1 + x0 w2); what is missing is about 2e-7 of a sum (measured against fp64: 3e-7 to 5e-7 in all, plain fp32 sums 9e-7). Sums over a scale group are exact.
// The engine takes DIGITS 32 (dense.py): levels with two digits and a searched scale (w0 falls away), five products: 6e-6 (4 bit) and 1.4e-5 (5 bit), judged by the forced test (docs/READING.md). Option: inputs with two digits as well, three products: 5e-5 (made-up normal inputs, processor).
// Source for the fragment layout: PTX ISA, "mma.sync ... Matrix Fragments for mma.m16n8k32 with integer data types"; for the idea of digits: the Ozaki scheme (error-free splitting of matrix products).
#pragma once
struct Big { float *xr, *xo, *cq, *co, *so, *kraw, *vraw, *oraw; Parts p; u32* dig[4]; float* unit; i64 m8; u32* gd; float *gu, *gn; };       // xr [m][3][2304], xo [m][3072], low-rank inputs [m][32], side products [m][3][32], raw k, v [m][1024], raw o product [m][2304]
// dig[s] = rotated inputs of stream s (3 = the o product) as digits, [m / 8][groups of 128 columns][4 x 32 columns][digit, highest first][token % 8][4 places][2 halves] words of 4 columns; unit [s][m / 8][24][token % 8] = value of digit 1 of the highest place / 65536
// They lie in buffers that are free at that moment: attention output, xo, oraw, and xr for the o product
// gd [s][m / 8][2 x 32 columns][digit][token % 8][4 places][2 halves] = inputs of F and G as digits, gu [s][m / 8][token % 8] = value of the lowest one, gn [m][3][144] = squares of the gated mix, one sum for 16 channels
// p = working space of the message gates: Y is xr; MS and PD lie in buffers that are free at that moment (MS: attention output + output gate + 768 floats; PD: xo + kraw)
// The small work of a stage: big_mix (attention residual, one block a token) and, in layers with message gates, gate_a, gate_b, gate_c (tensor cores; with plain FMA big_down, big_up = the stages of small steps, weights decoded once for GT tokens) and big_done.
// Without gates big_mix does the last part, too. With gates these launches run over CUT tokens after another (dense.py): first = the first of them, a multiple of 64. mid = 0: before the attention, inputs of the q, k, v products -> xr; mid = 1: after it, input of router and experts -> x
#ifndef DIGITS
#define DIGITS 33                                                             // digits of an input, digits of a level: 33 = 6 products, 32 = 5, 22 = 3. LOW = 1 with 22: a 4th product, low x low
#endif
#ifndef LOW
#define LOW 0
#endif
#ifndef K4
#define K4 0.f                                                                // K4, K5: whole number of a 4 / 5 bit level = level x this (dense.py: level_scale); 0 = the largest level becomes the largest number
#define K5 0.f
#endif
// KV_ONLY (docs/READ_SKIP.md): a build of big_side, prod_int and big_post for rows that only write keys and values: the streams are k = 0, v = 1 (or one for both), the launches cover block rows 48..63 of the 67. Without it every kernel is compiled to the same bytes as before
#ifdef KV_ONLY
#define ROW0 48 +
#define POST0 48 +
#define LESS - 1
#define FIRST
#else
#define ROW0
#define POST0 first +
#define LESS
#define FIRST , int first
#endif
static constexpr int GT = 8, ND = DIGITS / 10, WD = DIGITS % 10, DIG = 4 * ND * 64; static constexpr float TOP = ND == 3 ? 8355711.f : 32639.f, WTOP = WD == 3 ? 8355711.f : 32639.f;      // digits of an input and of a level; the largest numbers whose digits all fit in -128 .. 127
// rotated inputs of token t -> digits (fp32 = false) or fp32 values (for prod_fma)
template<int NW> DEV void inputs(const Mat& q, const Big& G, int s, int t, const float (&x)[8], float* to, bool fp32) {
    if (fp32) return rotate8<NW>(q, x, sm, to); float v[8][1]; const float one[1] = {1.f}; rotate<1, NW>([&](int, int c) { return x[c]; }, q, one, sm, v); const int i = threadIdx.x, gr = i >> 4; if (i >= NW * 32) return;
    float a = 0; UNROLL for (int c = 0; c < 8; c++) a = fmaxf(a, fabsf(v[c][0])); UNROLL for (int e = 1; e < 16; e <<= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, e));
    float up = a > 0 ? __uint_as_float((276u << 23) - (__float_as_uint(a) & 0x7F800000u)) : 1.f; if (a * up > TOP) up *= .5f; if (ND == 2) up = a > 0 ? TOP / a : 1.f;     // a power of two that brings the largest value to 2^22 .. 127 x 65793, so all three digits fit in -128 .. 127
    u32 w[2][ND] = {}; UNROLL for (int c = 0; c < 8; c++) { int n = __float2int_rn(v[c][0] * up); UNROLL for (int d = ND - 1; d >= 0; d--) { const int b = (i8)n; n = (n - b) >> 8; w[c >> 2][d] |= (u32)(b & 255) << (8 * (c & 3)); } }
    u32* D = G.dig[s] + (size_t)((t >> 3) * NW * 2 + gr) * DIG + (i >> 2 & 3) * 64 * ND + (t & 7) * 8 + (i & 1) * 4 + (i >> 1 & 1); UNROLL for (int d = 0; d < ND; d++) { D[d * 64] = w[0][d]; D[d * 64 + 2] = w[1][d]; }
    if (!(i & 15)) G.unit[((s * G.m8 + (t >> 3)) * 24 + gr) * 8 + (t & 7)] = (ND + WD == 6 ? 65536.f : ND + WD == 5 ? 256.f : 1.f) / up;
}
// normalised input of a stream -> digits. Its side products follow in big_side, which reads it from xr; with plain FMA, where xr takes the rotated inputs, they are made here
DEV void done(const Glue& g, const Mat& q, const Bufs& B, const Big& G, int t, int s, int mid, bool fp32, float f, float (&y)[8]) {
    finish_stream(g, s, f, sm, y, mid || !fp32 ? nullptr : G.p.so + (t * 3 + s) * 32); if (mid) { if (threadIdx.x < C / 8) put8(B.x + (size_t)t * C, y); return; }
    float* to = G.xr + ((size_t)t * 3 + s) * C; if (fp32) { if (s == 0 && q.A) side32<9, false>(q.B, y, sm, G.cq + t * 32); } else if (g.side[s] && threadIdx.x < C / 8) put8(to, y);
    inputs<9>(q, G, s, t, y, to, fp32);
}
// one block = one token, all streams: they have the same sources, only the queries differ. sm: 2,304 floats of scratch, then dots [3][32] and coefficients [3][16]
extern "C" __global__ void big_mix(const __grid_constant__ Glue g, const __grid_constant__ Mat q, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int mid, int fp32, int first) {
    const int t = first + blockIdx.x, i = threadIdx.x, S = g.S; if (t >= B.ctl[1]) return; const float* raw = mid ? G.oraw : g.tu; float *Q = sm + 2304, *co = Q + 96; auto raw8 = [&](int j, float (&v)[8]) { get8(raw + (size_t)j * C, v); };
    if (S == 1) {                                                             // the sources need not be kept: fewer registers, two blocks an SM
        float y[8], ms[8]; mix_sources(g, t, 0, token(B.ctl, B.tok, t), raw8, raw != nullptr, false, sm, co, y, ms); const float f = co[8]; const size_t at = (size_t)t * 3;
        if (g.nmsg) { put8(G.p.Y + at * C, y); put8(G.p.MS + at * C, ms); if (i < 10) G.p.co[at * 16 + i] = co[i]; } else done(g, q, B, G, t, 0, mid, fp32, f, y);
        return;
    }
    float z[7][8]; sources(g, t, 0, token(B.ctl, B.tok, t), raw8, raw != nullptr, false, z);
    for (int s = 0; s < S; s++) { float a[32][1]; dots(g, s, z, a); bfly<32, 32, 1>(a); sm[s * 288 + row32()] = a[0][0]; } __syncthreads();
    if (i < S * 32) { float q = 0; UNROLL for (int w = 0; w < 9; w++) q += sm[(i >> 5) * 288 + w * 32 + (i & 31)]; Q[i] = q; } __syncthreads(); if (i < S) coefs(g, i, Q + i * 32, co + i * 16); __syncthreads();
    for (int s = 0; s < S; s++) {
        const size_t at = (size_t)t * 3 + s; float y[8], ms[8]; mix(z, co + s * 16, y, ms);
        if (g.nmsg) { put8(G.p.Y + at * C, y); put8(G.p.MS + at * C, ms); if (i < 10) G.p.co[at * 16 + i] = co[s * 16 + i]; } else done(g, q, B, G, t, s, mid, fp32, co[s * 16 + 8], y);
    }
}
extern "C" __global__ void big_down(const __grid_constant__ Glue g, const __grid_constant__ Bufs B, const __grid_constant__ Big G) { const int m = B.ctl[1]; gate_down<GT>(g, G.p, m, (m + GT - 1) / GT, 0, false, []() {}); }
// one block = GT tokens of one stream, all channels: the 64 inputs of F and G are summed once, by warp t for token t, and shared
extern "C" __global__ void big_up(const __grid_constant__ Glue g, const __grid_constant__ Bufs B, const __grid_constant__ Big G) {
    const int m = B.ctl[1], t0 = blockIdx.x * GT, s = blockIdx.y, l = lane(); if (t0 >= m) return; const Parts& p = G.p; float cv[2][GT];
    if (warp() < GT) { float v[2]; gate_inputs(p, min(t0 + warp(), m - 1) * 3 + s, v); sm[warp() * 64 + l] = v[0]; sm[warp() * 64 + 32 + l] = v[1]; } __syncthreads();
    UNROLL for (int t = 0; t < GT; t++) { cv[0][t] = sm[t * 64 + l]; cv[1][t] = sm[t * 64 + 32 + l]; }
    for (int w = warp(); w < 72; w += blockDim.x / 32) { uint4 F[4], H[4]; UNROLL for (int b = 0; b < 4; b++) { F[b] = g.F[s][w * 128 + l + b * 32]; H[b] = g.G[s][w * 128 + l + b * 32]; } gate_rows<GT>(g, p, m, s, w, t0, F, H, cv); }
}
DEV void mma(int (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// ---- message gates on the tensor cores: weights are bytes already, inputs three digits, so three products. Used with prod_int; big_down and big_up above belong to prod_fma ----
// digits of 4 values, each times up (a power of two): word d = digit d of all four, highest first
DEV void digits3(const float4& x, float up, u32 (&w)[3]) {
    const float v[4] = {x.x, x.y, x.z, x.w}; UNROLL for (int d = 0; d < 3; d++) w[d] = 0;
    UNROLL for (int c = 0; c < 4; c++) { int n = __float2int_rn(v[c] * up); UNROLL for (int d = 2; d >= 0; d--) { const int b = (i8)n; n = (n - b) >> 8; w[d] |= (u32)(b & 255) << (8 * c); } }
}
DEV float scale3(float a) { float up = a > 0 ? __uint_as_float((276u << 23) - (__float_as_uint(a) & 0x7F800000u)) : 1.f; return a * up > 8355711.f ? up * .5f : up; }      // as in inputs(): brings the largest value a to 2^22 .. 127 x 65793
DEV float whole3(const int (&A)[3][4], int k) { return fmaf((float)A[0][k], 65536.f, fmaf((float)A[1][k], 256.f, (float)A[2][k])); }
DEV u32 word_of(const uint4* w, int row, int quad) { return ((const u32*)w)[((quad >> 2) * 32 + row) * 4 + (quad & 3)]; }      // 4 weights of a row (0..31) from the layout of D, F and G; the 32 lanes of a tensor instruction read 128 bytes in a row
// PD = D x (Y, MS): one block = 32 tokens of one stream, 256 of the 4,608 inputs, 64 rows; warp = 16 rows. sm: digits [4 x 8 tokens][8 x 32 columns][digit][token % 8][4 places][2 halves], then 1 / up of 32 tokens
extern "C" __global__ void gate_a(const __grid_constant__ Glue g, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int first) {
    const Parts& p = G.p; const int m = B.ctl[1], t0 = first + blockIdx.x * 32, s = blockIdx.y / 18, c = blockIdx.y % 18, l = lane(), u = warp(), gr = l >> 2, q = l & 3; if (t0 >= m) return; u32* X = (u32*)sm; float* U = sm + 4 * 8 * 3 * 64;
    const float* from = (c < 9 ? p.Y : p.MS) + s * C + c % 9 * 256; float4 x[8][2];
    UNROLL for (int t = 0; t < 8; t++) UNROLL for (int e = 0; e < 2; e++) x[t][e] = ((const float4*)(from + (size_t)min(t0 + u * 8 + t, m - 1) * 3 * C))[e * 32 + l];
    UNROLL for (int t = 0; t < 8; t++) {
        float a = 0; UNROLL for (int e = 0; e < 2; e++) a = fmaxf(a, fmaxf(fmaxf(fabsf(x[t][e].x), fabsf(x[t][e].y)), fmaxf(fabsf(x[t][e].z), fabsf(x[t][e].w)))); UNROLL for (int e = 1; e < 32; e <<= 1) a = fmaxf(a, __shfl_xor_sync(~0u, a, e));
        const float up = scale3(a); if (l == 0) U[u * 8 + t] = 1.f / up;
        UNROLL for (int e = 0; e < 2; e++) { u32 w[3]; digits3(x[t][e], up, w); UNROLL for (int d = 0; d < 3; d++) X[((u * 8 + e * 4 + (l >> 3)) * 3 + d) * 64 + t * 8 + q * 2 + (l >> 2 & 1)] = w[d]; }
    }
    __syncthreads();
    const uint4* D = g.D[s] + (c * 2 + (u >> 1)) * 512; const half* sc = g.Ds[s] + (c * 2 + (u >> 1)) * 128; const int row = (u & 1) * 16 + gr; float r[4][4]; UNROLL for (int n = 0; n < 4; n++) UNROLL for (int k = 0; k < 4; k++) r[n][k] = 0;
    UNROLL for (int sg = 0; sg < 4; sg++) {
        u32 a[2][4]; UNROLL for (int h = 0; h < 2; h++) UNROLL for (int e = 0; e < 4; e++) a[h][e] = word_of(D, row + (e & 1) * 8, (sg * 2 + h) * 8 + (e >> 1) * 4 + q);
        const float s0 = __half2float(sc[row * 4 + sg]), s1 = __half2float(sc[(row + 8) * 4 + sg]);
        UNROLL for (int n = 0; n < 4; n++) {
            int A[3][4] = {}; UNROLL for (int h = 0; h < 2; h++) UNROLL for (int d = 0; d < 3; d++) { const uint2 y = *(const uint2*)(X + ((n * 8 + sg * 2 + h) * 3 + d) * 64 + gr * 8 + q * 2); const u32 b[2] = {y.x, y.y}; mma(A[d], a[h], b); }
            UNROLL for (int k = 0; k < 4; k++) r[n][k] = fmaf(whole3(A, k), k < 2 ? s0 : s1, r[n][k]);
        }
    }
    UNROLL for (int n = 0; n < 4; n++) UNROLL for (int k = 0; k < 4; k++) { const int t = n * 8 + 2 * q + (k & 1); if (t0 + t < m) p.PD[(((size_t)(t0 + t) * 3 + s) * 18 + c) * 64 + u * 16 + gr + 8 * (k >> 1)] = r[n][k] * U[t]; }
}
// the 64 inputs of F and G: the partial sums of D x Y and D x MS with their coefficients (gate_inputs), as digits. One block = 8 tokens of a stream, warp = token
extern "C" __global__ void gate_b(const __grid_constant__ Glue g, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int first) {
    const Parts& p = G.p; const int m = B.ctl[1], n8 = first / 8 + blockIdx.x, s = blockIdx.y, u = warp(), l = lane(), at = min(n8 * 8 + u, m - 1) * 3 + s; float v[2], top = 0;
    gate_inputs(p, at, v); UNROLL for (int e = 0; e < 2; e++) top = fmaxf(top, fabsf(v[e])); UNROLL for (int e = 1; e < 32; e <<= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, e)); const float up = scale3(top);
    float4 x[2]; UNROLL for (int e = 0; e < 2; e++) { x[e].x = v[e]; x[e].y = __shfl_xor_sync(~0u, v[e], 1); x[e].z = __shfl_xor_sync(~0u, v[e], 2); x[e].w = __shfl_xor_sync(~0u, v[e], 3); }
    u32* X = G.gd + (size_t)(s * G.m8 + n8) * 384; if (l == 0) G.gu[(s * G.m8 + n8) * 8 + u] = 1.f / up;
    if (!(l & 3)) UNROLL for (int e = 0; e < 2; e++) { u32 w[3]; digits3(x[e], up, w); const int quad = l >> 2; UNROLL for (int d = 0; d < 3; d++) X[(e * 3 + d) * 64 + u * 8 + (quad & 3) * 2 + (quad >> 2)] = w[d]; }
}
// Y = the gated mix of 128 channels for 64 tokens of a stream, gn = its squares, one sum for 16 channels. warp = 16 channels; sm: the digits of gate_b for 64 tokens
extern "C" __global__ void gate_c(const __grid_constant__ Glue g, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int first) {
    const Parts& p = G.p; const int m = B.ctl[1], t0 = first + blockIdx.x * 64, s = blockIdx.y / 18, c = blockIdx.y % 18, l = lane(), u = warp(), gr = l >> 2, q = l & 3, i = threadIdx.x; if (t0 >= m) return; u32* X = (u32*)sm; float* U = sm + 8 * 384; const int n0 = s * G.m8 + (t0 >> 3);
    UNROLL for (int k = 0; k < 3; k++) { const int e = k * 256 + i; ((uint4*)X)[e] = t0 + e / 96 * 8 < m ? ((const uint4*)(G.gd + (size_t)n0 * 384))[e] : make_uint4(0, 0, 0, 0); } if (i < 64) U[i] = t0 + i < m ? G.gu[n0 * 8 + i] : 0.f;
    const int w32 = c * 4 + (u >> 1), row = (u & 1) * 16 + gr, ch = c * 128 + u * 16 + gr; u32 a[2][2][4];
    UNROLL for (int h = 0; h < 2; h++) UNROLL for (int e = 0; e < 4; e++) { const int r = row + (e & 1) * 8, quad = h * 8 + (e >> 1) * 4 + q; a[0][h][e] = word_of(g.F[s] + w32 * 128, r, quad); a[1][h][e] = word_of(g.G[s] + w32 * 128, r, quad); }
    const float fs[2] = {__half2float(g.Fs[s][ch]), __half2float(g.Fs[s][ch + 8])}, gs[2] = {__half2float(g.Gs[s][ch]), __half2float(g.Gs[s][ch + 8])}; __syncthreads();
    for (int n = 0; n < 8; n++) {
        if (t0 + n * 8 >= m) break; int A[2][3][4] = {}; float nn[2] = {0, 0};
        UNROLL for (int h = 0; h < 2; h++) UNROLL for (int d = 0; d < 3; d++) { const uint2 y = *(const uint2*)(X + n * 384 + (h * 3 + d) * 64 + gr * 8 + q * 2); const u32 b[2] = {y.x, y.y}; mma(A[0][d], a[0][h], b); mma(A[1][d], a[1][h], b); }
        UNROLL for (int k = 0; k < 4; k++) {
            const int t = n * 8 + 2 * q + (k & 1), r = k >> 1; if (t0 + t >= m) continue; const size_t at = ((size_t)(t0 + t) * 3 + s) * C + ch + 8 * r; const float f = whole3(A[0], k) * U[t] * fs[r], z = whole3(A[1], k) * U[t] * gs[r];
            const float y = fmaf(tanhf(z), p.MS[at], p.Y[at] * (1.f - tanhf(f))); p.Y[at] = y; nn[k & 1] = fmaf(y, y, nn[k & 1]);
        }
        UNROLL for (int k = 0; k < 2; k++) { UNROLL for (int e = 4; e < 32; e <<= 1) nn[k] += __shfl_xor_sync(~0u, nn[k], e); const int t = t0 + n * 8 + 2 * q + k; if (gr == 0 && t < m) G.gn[(t * 3 + s) * 144 + c * 8 + u] = nn[k]; }
    }
}
DEV float gate_norm16(const float* gn) { float n = 0; const float4* v = (const float4*)gn; UNROLL for (int w = 0; w < 36; w++) { const float4 q = v[w]; n += q.x; n += q.y; n += q.z; n += q.w; } return rsqrtf(n / C + EPS); }
extern "C" __global__ void big_done(const __grid_constant__ Glue g, const __grid_constant__ Mat q, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int mid, int fp32, int first) {
    const int t = first + blockIdx.x, s = blockIdx.y, at = t * 3 + s; if (t >= B.ctl[1]) return; float y[8]; get8(G.p.Y + (size_t)at * C, y); done(g, q, B, G, t, s, mid, fp32, fp32 ? gate_norm(G.p, at) : gate_norm16(G.gn + at * 144), y);
}
extern "C" __global__ void big_o(const __grid_constant__ Mat q, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int fp32) {
    const int i = blockIdx.x; if (i >= B.ctl[1]) return; float x[8], y[8]; get8(B.att + (size_t)i * 3072, x); get8(B.gate + (size_t)i * 3072, y); UNROLL for (int c = 0; c < 8; c++) x[c] *= y[c];
    if (fp32 && q.A) side32<12, false>(q.B, x, sm, G.co + i * 32); inputs<12>(q, G, 3, i, x, G.xo + (size_t)i * 3072, fp32);
}
struct Part { const Mat* q; const float* x; int stride, step, h; float* out; int width; const float* c; int s, kind; const float* norm; };   // which matrix a block row belongs to; kind and norm: see finish_rows
DEV Part part_of(const Lay& L, const Bufs& B, const Big& G, int b, bool o) {
    if (o) return {&L.o, G.xo, 3072, 1, b, G.oraw, C, G.co, 3, 2, nullptr}; const int S = L.pre.S == 1 ? 0 : 1;
#ifdef KV_ONLY
    if (b < 56) return {&L.k, G.xr, C, 3, b - 48, G.kraw, 1024, nullptr, 0, 2, nullptr}; return {&L.v, G.xr + S * C, C, 3, b - 56, G.vraw, 1024, nullptr, S, 2, nullptr};
#endif
    return b < 24 ? Part{&L.q, G.xr, C, 3, b, B.q, 3072, G.cq, 0, 0, L.qs} : b < 48 ? Part{&L.g, G.xr, C, 3, b - 24, B.gate, 3072, nullptr, 0, 1, nullptr} : b < 56 ? Part{&L.k, G.xr + S * C, C, 3, b - 48, G.kraw, 1024, nullptr, S, 2, nullptr} : b < 64 ? Part{&L.v, G.xr + 2 * S * C, C, 3, b - 56, G.vraw, 1024, nullptr, 2 * S, 2, nullptr} : Part{&L.rel, G.xr, C, 3, b - 64, B.rel, 384, nullptr, 0, 4, L.rs};
}
// fmaf by name: left to the compiler, copies of an unrolled loop round differently, and a token's bits would depend on its place in the launch
DEV float lowrank_row(const half* A, int row, const float* c) { float t = 0; const half2* a = (const half2*)A + row * 16; UNROLL for (int k = 0; k < 16; k++) { const half2 h = a[k]; t += fmaf(__low2float(h), c[2 * k], __high2float(h) * c[2 * k + 1]); } return t; }
// plain FMA: 8 tokens a block, weights read again for every 8 tokens
template<int B_, int GS, int BR, int NW> DEV void fma_part(const Part& p, const float* lev, int t0, int m) {
    float x[8][8], *W = sm + TAB; const int i = threadIdx.x; level_table<B_>(lev, sm); UNROLL for (int t = 0; t < 8; t++) { float v[8]; get8(p.x + (size_t)min(t0 + t, m - 1) * p.step * p.stride, v); UNROLL for (int c = 0; c < 8; c++) x[c][t] = v[c]; } __syncthreads();
    matmul<B_, GS, 8, BR, NW, false>(p.q->w, p.q->s, p.h, x, sm, W); __syncthreads();
    if (i < BR) for (int t = 0; t < 8; t++) if (t0 + t < m) { float y = 0; UNROLL for (int w = 0; w < NW; w++) y += W[(w * BR + i) * 8 + t]; const int row = p.h * BR + i; if (p.q->A) y += lowrank_row(p.q->A, row, p.c + (t0 + t) * 32); p.out[(size_t)(t0 + t) * p.width + row] = y; }
}
extern "C" __global__ void prod_fma(const __grid_constant__ Lay L, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int o) {
    const Part p = part_of(L, B, G, blockIdx.x, o); const int t0 = blockIdx.y * 8, m = B.ctl[1]; if (t0 >= m) return;
    if (o) fma_part<4, 128, 64, 12>(p, B.lev4, t0, m); else if (p.q->bits == 5) fma_part<5, 64, 128, 9>(p, B.lev5, t0, m); else fma_part<4, 128, 128, 9>(p, B.lev4, t0, m);
}
DEV u32 prmt(u32 a, u32 b, u32 c) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }    // byte k of the result = byte (nibble k of c) & 7 of (a, b); nibbles above 7 copy that byte's sign bit 8 times
DEV u32 msb4(u32 v) { return prmt(v, v << 4, 0x9D8Cu); }                                                                         // highest bit of the 4 nibbles of v & 0xFFFF as byte masks
#ifndef H4
#define H4 4
#define H5 4
#endif
#ifndef HO
#define HO 8                                                                  // H4, H5, HO = groups of 8 tokens a decoded tile serves at once: 4 bit, 5 bit, output matrix (measured, docs/READING.md)
#endif
DEV u32 pick(u32 m, u32 a, u32 b) { return (a & m) | (b & ~m); }
// The end of a query (kind 0), output gate (1) and relative state (4), where its 128 rows are still in registers: the same steps in the same order as post_in, so the same bits. Keys and values (2) need the tokens before them and follow in big_post, the o product needs nothing.
// S [8 x 8 tokens][2 rows x 2 tokens] = finished products of a thread; sm: 512 sums over 16 rows, then the factor of 64 tokens. Nobody reads sm[0 .. 575] any more when this begins
DEV void finish_rows(const Part& p, const Bufs& B, bool full, int t0, int m, float (&S)[8][4]) {
    const int l = lane(), u = warp(), g = l >> 2, q = l & 3, i = threadIdx.x; if (p.kind == 2) return;
    if (p.kind == 1) { UNROLL for (int n = 0; n < 8; n++) UNROLL for (int k = 0; k < 4; k++) S[n][k] = 1.f / (1.f + expf(-S[n][k])); return; }
    const float w[2] = {p.norm[p.h * 128 + u * 16 + g], p.norm[p.h * 128 + u * 16 + g + 8]}; float *N = sm, *F = sm + 512; const float top = p.kind == 4 ? 8.f : 22.627416997969522f;
    auto factor = [&](int t, float n) { return fminf(top / (sqrtf(n) + 1e-6f), 1.f) * (full ? log_scale(token(B.ctl, B.tok, t).pos) : 1.f); };
    UNROLL for (int n = 0; n < 8; n++) UNROLL for (int e = 0; e < 2; e++) {
        float a[2]; UNROLL for (int r = 0; r < 2; r++) { float& y = S[n][r * 2 + e]; y *= w[r]; a[r] = y * y; UNROLL for (int f = 4; f < 32; f <<= 1) a[r] += __shfl_xor_sync(~0u, a[r], f); }
        const int t = n * 8 + 2 * q + e; const float s = a[0] + a[1]; if (p.kind == 4) { const float f = t0 + t < m ? factor(t0 + t, s) : 0.f; S[n][e] *= f; S[n][2 + e] *= f; } else if (g == 0) N[u * 64 + t] = s;
    }
    if (p.kind == 4) return; __syncthreads();
    if (i < 64 && t0 + i < m) { float n = 0; UNROLL for (int w = 0; w < 8; w++) n += N[w * 64 + i]; F[i] = factor(t0 + i, n); } __syncthreads();
    UNROLL for (int n = 0; n < 8; n++) UNROLL for (int k = 0; k < 4; k++) S[n][k] *= F[n * 8 + 2 * q + (k & 1)];
}
// 64 tokens and 64 rows a block, warp w = rows 16 w .. 16 w + 15, 128 columns at a time. In shared memory: the digits of the inputs (24 KB) and the packed codes, sorted so that every lane of a tensor instruction finds its 16 codes in 4 (5 bit: 8) half words;
// codes become digits in registers: the 16 or 32 levels x 3 digits are a table of 12 or 24 registers. One such block fills an SM: 256 threads x 255 registers are its whole register file, so nothing else multiplies while the block waits (docs/READING.md). PB = rows of a block in the packed layout
template<int B_, int GS, int NW, int PB> DEV void int_part(const Part& p, const Bufs& B, const Big& G, bool full, const float* lev, int t0, int m) {
    constexpr int NU = 8, NT = 8, LV = NT * DIG / 4 / (NU * 32), HT = B_ == 4 ? (NW == 12 ? HO : H4) : H5, NL = 1 << B_, PL = ND + WD > 4 || LOW ? 3 : 2, PU = PB / 16, RW = B_ == 4 ? 32 : 16; const int i = threadIdx.x, l = lane(), u = warp(), g = l >> 2, q = l & 3; u32 *X2 = (u32*)sm, *W = X2 + 2 * NT * DIG + u * 512; float* U2 = sm + 2 * NT * DIG + NU * 512;
    constexpr float KL = B_ == 4 ? K4 : K5; const float scale = KL > 0 ? KL : WTOP / lev[NL - 1];
    u32 T[WD][NL / 4] = {}; UNROLL for (int v = 0; v < NL; v++) { int n = max(-(int)WTOP, min((int)WTOP, __float2int_rn(lev[v] * scale))); UNROLL for (int d = WD - 1; d >= 0; d--) { const int b = (i8)n; n = (n - b) >> 8; T[d][v >> 2] |= (u32)(b & 255) << (8 * (v & 3)); } }
    const int unit = p.h * NU + u, n8 = t0 >> 3; const size_t first = (size_t)(unit / PU) * NW * PU + unit % PU;   // unit of piece 0; the next piece is PU units on
    const half* sc = p.q->s; float S[NT][4]; UNROLL for (int n = 0; n < NT; n++) UNROLL for (int k = 0; k < 4; k++) S[n][k] = 0; u32 cur[4 * B_];
    auto at = [](int r, int c) { return r * RW + ((c + 4 * ((r & 7) / (32 / RW))) & (RW - 1)); };                 // place of 8 columns c of row r: turned so that the 32 lanes read 32 different banks
    uint4 v[LV]; float un; u32 nxt[4 * B_];
    auto ask = [&](int gr) {                                                  // inputs of a group: asked for one group ahead
        un = 0; UNROLL for (int k = 0; k < LV; k++) { const int e = k * NU * 32 + i, n = e / (DIG / 4); v[k] = t0 + n * 8 < m ? ((const uint4*)(G.dig[p.s] + (size_t)((n8 + n) * NW * 2 + gr) * DIG))[e % (DIG / 4)] : make_uint4(0, 0, 0, 0); }
        if (i < NT * 8 && t0 + i < m) un = G.unit[((p.s * G.m8 + n8 + (i >> 3)) * 24 + gr) * 8 + (i & 7)]; };
    auto keep = [&](int gr) { u32* X = X2 + (gr & 1) * NT * DIG; UNROLL for (int k = 0; k < LV; k++) ((uint4*)X)[k * NU * 32 + i] = v[k]; if (i < NT * 8) U2[(gr & 1) * NT * 8 + i] = un; };
    unit_load<B_>(p.q->w + first * B_ * 32, nxt); ask(0); keep(0);
    for (int gr = 0; gr < NW * 2; gr++) {
        const size_t unit = first + (gr >> 1) * PU; const u32* X = X2 + (gr & 1) * NT * DIG; const float* U = U2 + (gr & 1) * NT * 8; if (!(gr & 1)) UNROLL for (int k = 0; k < 4 * B_; k++) cur[k] = nxt[k]; else if (gr + 1 < NW * 2) unit_load<B_>(p.q->w + (unit + PU) * B_ * 32, nxt);
        if (gr + 1 < NW * 2) ask(gr + 1);
        if (B_ == 5 && l >> 4 == (gr & 1)) { const int c = (l & 12) + (l & 1) * 2 + (l >> 1 & 1); UNROLL for (int r = 0; r < 16; r++) { u32 lo = 0, hi = 0; UNROLL for (int k = 0; k < 4; k++) { const u32 a = pair_at<B_>(cur, r * 4 + k); lo |= ((a & 15) | (a >> 5 & 15) << 4) << (8 * k); hi |= ((a >> 4 & 1) << 3 | (a >> 9 & 1) << 7) << (8 * k); } W[at(r, c)] = lo; W[256 + at(r, c)] = hi; } }   // 5 bit: low four bits, highest bit
        if (B_ == 4) { if (!(gr & 1)) { const int c = (l & ~3) + (l & 1) * 2 + (l >> 1 & 1); UNROLL for (int r = 0; r < 16; r++) W[at(r, c)] = cur[r]; } }      // a word = 8 columns of a row; columns 0-7 and 16-23 of 32 stand side by side, so do 8-15 and 24-31
        __syncthreads();
        for (int h = 0; h < NT / HT; h++) for (int sg = 0; sg < 128 / GS; sg++) {
            int A[HT][PL][4]; UNROLL for (int n = 0; n < HT; n++) UNROLL for (int d = 0; d < PL; d++) UNROLL for (int k = 0; k < 4; k++) A[n][d][k] = 0;
            UNROLL for (int k32 = sg * GS / 32; k32 < (sg + 1) * GS / 32; k32++) {
                const int c = (B_ == 4 ? (k32 + (gr & 1) * 4) * 4 : k32 * 4) + (q & 2); u32 a[WD][4];
                UNROLL for (int r = 0; r < 2; r++) {
                    const uint2 lo = *(const uint2*)(W + at(g + 8 * r, c)); uint2 hi; if (B_ == 5) hi = *(const uint2*)(W + 256 + at(g + 8 * r, c));
                    UNROLL for (int e = 0; e < 2; e++) {
                        const u32 n = (e ? lo.y : lo.x) >> ((q & 1) * 16), s7 = n & 0x7777u, k3 = msb4(n), k4 = B_ == 5 ? msb4((e ? hi.y : hi.x) >> ((q & 1) * 16)) : 0u;
                        UNROLL for (int d = 0; d < WD; d++) { u32 x = pick(k3, prmt(T[d][2], T[d][3], s7), prmt(T[d][0], T[d][1], s7)); if (B_ == 5) x = pick(k4, pick(k3, prmt(T[d][NL / 4 - 2], T[d][NL / 4 - 1], s7), prmt(T[d][NL / 4 - 4], T[d][NL / 4 - 3], s7)), x); a[d][e * 2 + r] = x; }
                    }
                }
                UNROLL for (int n = 0; n < HT; n++) {
                    u32 x[ND][2]; UNROLL for (int d = 0; d < ND; d++) { const uint2 y = *(const uint2*)(X + ((h * HT + n) * 4 + k32) * 64 * ND + d * 64 + g * 8 + q * 2); x[d][0] = y.x; x[d][1] = y.y; }
                    // input digit i x level digit w goes to sum A[i + w]; places below the last one are left out
                    if (WD == 3) mma(A[n][PL - 1], a[WD - 1], x[0]);
                    mma(A[n][1], a[1], x[0]); mma(A[n][0], a[0], x[0]); if (PL == 3) mma(A[n][PL - 1], a[1], x[1]); mma(A[n][1], a[0], x[1]); if (ND == 3) mma(A[n][PL - 1], a[0], x[ND - 1]);
                }
            }
            const half* z = sc + (unit * (256 / GS) + (gr & 1) * (128 / GS) + sg) * 16; const float s0 = __half2float(z[g]), s1 = __half2float(z[g + 8]);
            UNROLL for (int n = 0; n < HT; n++) { const float2 uv = ((const float2*)U)[(h * HT + n) * 4 + q]; UNROLL for (int k = 0; k < 4; k++) S[h * HT + n][k] = fmaf(fmaf((float)A[n][0][k], 65536.f, fmaf((float)A[n][1][k], 256.f, PL == 3 ? (float)A[n][PL - 1][k] : 0.f)), (k & 1 ? uv.y : uv.x) * (k < 2 ? s0 : s1), S[h * HT + n][k]); }
        }
        if (gr + 1 < NW * 2) keep(gr + 1);                                    // nobody reads this buffer any more: all warps have passed the barrier of this group
    }
    const float one = 1.f / scale;
#ifdef KV_ONLY
    UNROLL for (int n = 0; n < NT; n++) UNROLL for (int k = 0; k < 4; k++) { const int t = t0 + n * 8 + 2 * q + (k & 1), row = p.h * 128 + u * 16 + g + 8 * (k >> 1); if (t < m) { float& y = p.out[(size_t)t * p.width + row]; y = fmaf(S[n][k], one, p.q->A ? y : 0.f); } }     // with a low-rank part its sums already stand there (prod_low)
#else
    auto each = [&](auto f) { UNROLL for (int n = 0; n < NT; n++) UNROLL for (int k = 0; k < 4; k++) { const int t = t0 + n * 8 + 2 * q + (k & 1), row = p.h * 128 + u * 16 + g + 8 * (k >> 1); if (t < m) f(S[n][k], p.out[(size_t)t * p.width + row]); } };
    each([&](float& s, float& y) { s = fmaf(s, one, p.q->A ? y : 0.f); });        // with a low-rank part its sums already stand there (prod_low)
    if (NW == 9) finish_rows(p, B, full, t0, m, S);
    each([](float& s, float& y) { y = s; });
#endif
}
// Side products of a piece, before prod_low and big_post: the sums of side32, bit for bit, but a matrix (147 KB, output 197 KB) is read once for ts tokens, not for every one. NC of the 32 columns at a time, so that a thread's weights fit in registers.
// ask(t, r) asks for the thread's R numbers of token t, one token ahead; in(r, x) makes the 8 inputs of them; sm [tokens][W][32]; to [token x step][32]
template<int W, bool BF, int R, class A, class I> DEV void side_many(const uint4* B, A ask, I in, int t0, int n, float* to, int step) {
    constexpr int NC = 16, NG = NC / 8;
    for (int c0 = 0; c0 < 32; c0 += NC) {
        uint4 v[NC]; float r[R]; UNROLL for (int b = 0; b < NC; b++) v[b] = B[warp() * 1024 + (b / NG * 4 + b % NG + c0 / 8) * 32 + lane()]; ask(t0, r);
        for (int t = 0; t < n; t++) {
            float x[8], a[NC][1]; in(r, x); if (t + 1 < n) ask(t0 + t + 1, r); UNROLL for (int k = 0; k < NC; k++) a[k][0] = 0;
            UNROLL for (int b = 0; b < NC; b++) { const u32 w[4] = {v[b].x, v[b].y, v[b].z, v[b].w}; UNROLL for (int j = 0; j < 4; j++) { const float f = BF ? bf(w[j] & 0xFFFF) : __low2float(*(const half2*)&w[j]), g = BF ? __uint_as_float(w[j] & 0xFFFF0000u) : __high2float(*(const half2*)&w[j]); const int k = b % NG * 8 + 2 * j; a[k][0] = MAD(f, x[b / NG], a[k][0]); a[k + 1][0] = MAD(g, x[b / NG], a[k + 1][0]); } }
            bfly<NC, 32, 1>(a); if (lane() < NC) sm[(t * W + warp()) * 32 + c0 + first_row<NC, 32>(lane())] = a[0][0];
        }
    }
    __syncthreads(); for (int e = threadIdx.x; e < n * 32; e += blockDim.x) { float s = 0; UNROLL for (int w = 0; w < W; w++) s += sm[(e / 32 * W + w) * 32 + e % 32]; to[(size_t)(t0 + e / 32) * step + e % 32] = s; }
}
// one block = ts tokens, blockIdx.y = matrix. o = 0: sinks, low-rank inputs of the query matrix if it has them, taps of k and v in full layers; o = 1: low-rank inputs of the output matrix, whose inputs (attention x gate) are made again
extern "C" __global__ void big_side(const __grid_constant__ Lay L, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int o, int ts) {
    const int t0 = blockIdx.x * ts, n = min(B.ctl[1] - t0, ts), y = blockIdx.y; if (n <= 0) return;
    auto two = [](const float* a, const float* b, float* r) { float (&p)[8] = *(float (*)[8])r, (&q)[8] = *(float (*)[8])(r + 8); get8(a, p); get8(b, q); };
    if (o) return side_many<12, false, 16>(L.o.B, [&](int t, float* r) { two(B.att + (size_t)t * 3072, B.gate + (size_t)t * 3072, r); }, [](const float* r, float* x) { UNROLL for (int c = 0; c < 8; c++) x[c] = r[c] * r[8 + c]; }, t0, n, G.co, 32);
#ifdef KV_ONLY
    const bool low = false; const int s = y;
#else
    const bool low = L.q.A && y == 1; const int s = low || !y ? 0 : L.q.A ? y - 1 : y;
#endif
    auto ask = [&](int t, float* r) { get8(G.xr + ((size_t)t * 3 + s) * C, *(float (*)[8])r); }; auto in = [](const float* r, float* x) { UNROLL for (int c = 0; c < 8; c++) x[c] = r[c]; };
    if (low) side_many<9, false, 8>(L.q.B, ask, in, t0, n, G.cq, 32); else side_many<9, true, 8>(L.pre.side[s], ask, in, t0, n, G.so + s * 32, 96);
}
// low-rank part A c of the query and output matrices, before prod_int, which adds its product to it. 64 tokens and 256 rows a block, a thread has rows i and i + 128: a row of A is read once for 64 tokens, the tokens' 32 inputs lie in shared memory. Same sums in the same order as lowrank_row
struct alignas(16) Half8 { half v[8]; };
extern "C" __global__ void prod_low(const __grid_constant__ Lay L, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int o) {
    const Part p = part_of(L, B, G, 0, o); const int t0 = blockIdx.y * 64, n = min(B.ctl[1] - t0, 64), i = threadIdx.x; if (n <= 0) return; float a[2][32]; float4* c = (float4*)sm;
    UNROLL for (int r = 0; r < 2; r++) UNROLL for (int k = 0; k < 4; k++) { const Half8 h = ((const Half8*)p.q->A)[(size_t)(blockIdx.x * 256 + r * 128 + i) * 4 + k]; UNROLL for (int e = 0; e < 8; e++) a[r][k * 8 + e] = __half2float(h.v[e]); }
    UNROLL for (int e = i; e < 512; e += 128) if (e < n * 8) c[e] = ((const float4*)(p.c + (size_t)t0 * 32))[e];
    __syncthreads();
    for (int t = 0; t < n; t++) {
        float s[2] = {0, 0}; UNROLL for (int k = 0; k < 8; k++) { const float4 v = c[t * 8 + k]; UNROLL for (int r = 0; r < 2; r++) { const float* w = a[r] + k * 4; s[r] += fmaf(w[0], v.x, w[1] * v.y); s[r] += fmaf(w[2], v.z, w[3] * v.w); } }
        UNROLL for (int r = 0; r < 2; r++) p.out[(size_t)(t0 + t) * p.width + blockIdx.x * 256 + r * 128 + i] = s[r];
    }
}
extern "C" __global__ void prod_int(const __grid_constant__ Lay L, const __grid_constant__ Bufs B, const __grid_constant__ Big G, int o) {
    const Part p = part_of(L, B, G, ROW0 blockIdx.x, o); const int t0 = blockIdx.y * 64, m = B.ctl[1]; if (t0 >= m) return;
    if (o) int_part<4, 128, 12, 64>(p, B, G, L.pre.full, B.lev4, t0, m); else if (p.q->bits == 5) int_part<5, 64, 9, 128>(p, B, G, L.pre.full, B.lev5, t0, m); else int_part<4, 128, 9, 128>(p, B, G, L.pre.full, B.lev4, t0, m);
}
// finishing of the matrix rows b = first .. (post_in), 4 tokens a block of 128 threads: k and v (first = 48) and the sinks, the rest was finished in prod_int; after prod_fma all of them (first = 0)
extern "C" __global__ void big_post(const __grid_constant__ Lay L, const __grid_constant__ Bufs B, const __grid_constant__ Big G FIRST) {
    const int m = B.ctl[1]; const float* so = G.so;
    for (int t = blockIdx.y * 4; t < min((int)blockIdx.y * 4 + 4, m); t++) {
#ifndef KV_ONLY
        if (first && blockIdx.x == 0 && threadIdx.x < 24) B.sink[t * 24 + threadIdx.x] = so[t * 96 + threadIdx.x];
#endif
        post_in(L, B, POST0 blockIdx.x, t, threadIdx.x, 0, true, false,
        [&](int j, int b, int r) { return b < 24 ? B.q[(size_t)j * 3072 + b * 128 + r] : b < 48 ? B.gate[(size_t)j * 3072 + (b - 24) * 128 + r] : b < 56 ? G.kraw[(size_t)j * 1024 + (b - 48) * 128 + r] : b < 64 ? G.vraw[(size_t)j * 1024 + (b - 56) * 128 + r] : B.rel[(size_t)j * 384 + (b - 64) * 128 + r]; },
        [&](int j, int s, int q) { return so[(j * 3 + s LESS) * 32 + q]; });
    }
}
// after the launches that read the rings: the last RING inputs of the piece. one block per saved token. last: null, or the row of the last token of every chat of a shared launch (blockIdx.y = chat, -1 = none); a chat with fewer rows keeps its older inputs
extern "C" __global__ void ring_save(const float* src, float* ring, int width, const int* ctl, const int4* tok, const int* last) {
    const int e = last ? last[blockIdx.y] : ctl[1] - 1, t = e - (int)blockIdx.x; if (e < 0 || t < (last ? tok[e].z : 0)) return; const Tok k = token(ctl, tok, t); for (int c = threadIdx.x; c < width; c += blockDim.x) ring_put(ring, width, k, c, src[(size_t)t * width + c]);
}
