// prefill.cuh : the dense part for many tokens (m = 17..2,048), used by fused_dense_fp4.cu. The same arithmetic as for small m, cut the other way: one block per token for the small work,
// one block per (128 rows x 64 tokens) for the products. Launches of a layer: big_mix [, big_down, big_up, big_done], products, big_post, ring_save, [attention], big_o, products, big_mix [, big_down, big_up, big_done], ring_save.
// Products run on the tensor cores (mma.sync m16n8k16, fp16 x fp16 -> fp32) or, for comparison, with plain FMA (prod_fma). One fp16 a value is too coarse (errors up to 1.8e-3 of a token's v), so on the tensor cores
// an input x and a level w are each the sum of two fp16 values: x w = xh wh + xl wh + xh wl (the missing xl wl is below 1e-7 of x w).
// Source for the fragment layout: PTX ISA, "mma.sync ... Matrix Fragments for mma.m16n8k16 with floating point data types".
#pragma once
struct Big { float *xr, *xo, *cq, *co, *so, *kraw, *vraw, *oraw; Parts p; };       // xr [m][3][2304], xo [m][3072], low-rank inputs [m][32], side products [m][3][32], raw k, v [m][1024], raw o product [m][2304]
// p = working space of the message gates: Y is xr; MS and PD lie in buffers that are free at that moment (MS: attention output + output gate + 768 floats; PD: xo + kraw)
// The small work of a stage: big_mix (attention residual, one block a token and stream) and, in layers with message gates, big_down, big_up (the stages of small steps, weights decoded once for GT tokens) and big_done.
// Without gates big_mix does the last part, too. mid = 0: before the attention, inputs of the q, k, v products -> xr; mid = 1: after it, input of router and experts -> x
static constexpr int GT = 8;
DEV void done(const Lay& L, const Bufs& B, const Big& G, int t, int s, int mid, float f, float (&y)[8]) {
    finish_stream(mid ? L.mid : L.pre, s, f, sm, y, mid ? nullptr : G.p.so + (t * 3 + s) * 32); if (mid) { if (threadIdx.x < C / 8) put8(B.x + (size_t)t * C, y); return; }
    if (s == 0 && L.q.A) side32<9, false>(L.q.B, y, sm, G.cq + t * 32); rotate8<9>(L.q, y, sm, G.xr + ((size_t)t * 3 + s) * C);
}
extern "C" __global__ void big_mix(const Lay* Lp, const Bufs* Bp, const Big* Gp, int mid) {
    const Bufs& B = *Bp; const Big& G = *Gp; const Glue& g = mid ? Lp->mid : Lp->pre; const int t = blockIdx.x, s = blockIdx.y, i = threadIdx.x; if (t >= B.ctl[1]) return; const float* raw = mid ? G.oraw : g.tu; const size_t at = (size_t)t * 3 + s; float y[8], ms[8], *co = sm + 48;
    mix_sources(g, t, s, token(B.ctl, B.tok, t), [&](int j, float (&v)[8]) { get8(raw + (size_t)j * C, v); }, raw != nullptr, false, sm, co, y, ms);
    if (g.nmsg) { put8(G.p.Y + at * C, y); put8(G.p.MS + at * C, ms); if (i < 10) G.p.co[at * 16 + i] = co[i]; return; }
    const float f = co[8]; __syncthreads(); done(*Lp, B, G, t, s, mid, f, y);
}
extern "C" __global__ void big_down(const Lay* Lp, const Bufs* Bp, const Big* Gp, int mid) { const int m = Bp->ctl[1]; gate_down<GT>(mid ? Lp->mid : Lp->pre, Gp->p, m, (m + GT - 1) / GT, 0, false, []() {}); }
extern "C" __global__ void big_up(const Lay* Lp, const Bufs* Bp, const Big* Gp, int mid) { const int m = Bp->ctl[1]; gate_up<GT>(mid ? Lp->mid : Lp->pre, Gp->p, m, (m + GT - 1) / GT, []() {}); }
extern "C" __global__ void big_done(const Lay* Lp, const Bufs* Bp, const Big* Gp, int mid) {
    const Big& G = *Gp; const int t = blockIdx.x, s = blockIdx.y, at = t * 3 + s; if (t >= Bp->ctl[1]) return; float y[8]; get8(G.p.Y + (size_t)at * C, y); done(*Lp, *Bp, G, t, s, mid, gate_norm(G.p, at), y);
}
extern "C" __global__ void big_o(const Lay* Lp, const Bufs* Bp, const Big* Gp) {
    const Bufs& B = *Bp; const Big& G = *Gp; const int i = blockIdx.x; if (i >= B.ctl[1]) return; float x[8], y[8]; get8(B.att + (size_t)i * 3072, x); get8(B.gate + (size_t)i * 3072, y); UNROLL for (int c = 0; c < 8; c++) x[c] *= y[c];
    if (Lp->o.A) side32<12, false>(Lp->o.B, x, sm, G.co + i * 32); rotate8<12>(Lp->o, x, sm, G.xo + (size_t)i * 3072);
}
struct Part { const Mat* q; const float* x; int stride, step, h; float* out; int width; const float* c; };   // which matrix a block row belongs to
DEV Part part_of(const Lay& L, const Bufs& B, const Big& G, int b, bool o) {
    if (o) return {&L.o, G.xo, 3072, 1, b, G.oraw, C, G.co}; const int S = L.pre.S == 1 ? 0 : 1;
    return b < 24 ? Part{&L.q, G.xr, C, 3, b, B.q, 3072, G.cq} : b < 48 ? Part{&L.g, G.xr, C, 3, b - 24, B.gate, 3072, nullptr} : b < 56 ? Part{&L.k, G.xr + S * C, C, 3, b - 48, G.kraw, 1024, nullptr} : b < 64 ? Part{&L.v, G.xr + 2 * S * C, C, 3, b - 56, G.vraw, 1024, nullptr} : Part{&L.rel, G.xr, C, 3, b - 64, B.rel, 384, nullptr};
}
DEV float lowrank_row(const half* A, int row, const float* c) { float t = 0; const half2* a = (const half2*)A + row * 16; UNROLL for (int k = 0; k < 16; k++) { const half2 h = a[k]; t += __low2float(h) * c[2 * k] + __high2float(h) * c[2 * k + 1]; } return t; }
// plain FMA: 8 tokens a block, weights read again for every 8 tokens
template<int B_, int GS, int BR, int NW> DEV void fma_part(const Part& p, const float* lev, int t0, int m) {
    float x[8][8], *W = sm + TAB; const int i = threadIdx.x; level_table<B_>(lev, sm); UNROLL for (int t = 0; t < 8; t++) { float v[8]; get8(p.x + (size_t)min(t0 + t, m - 1) * p.step * p.stride, v); UNROLL for (int c = 0; c < 8; c++) x[c][t] = v[c]; } __syncthreads();
    matmul<B_, GS, 8, BR, NW, false>(p.q->w, p.q->s, p.h, x, sm, W); __syncthreads();
    if (i < BR) for (int t = 0; t < 8; t++) if (t0 + t < m) { float y = 0; UNROLL for (int w = 0; w < NW; w++) y += W[(w * BR + i) * 8 + t]; const int row = p.h * BR + i; if (p.q->A) y += lowrank_row(p.q->A, row, p.c + (t0 + t) * 32); p.out[(size_t)(t0 + t) * p.width + row] = y; }
}
extern "C" __global__ void prod_fma(const Lay* Lp, const Bufs* Bp, const Big* Gp, int o) {
    const Bufs& B = *Bp; const Part p = part_of(*Lp, B, *Gp, blockIdx.x, o); const int t0 = blockIdx.y * 8, m = B.ctl[1]; if (t0 >= m) return;
    if (o) fma_part<4, 128, 64, 12>(p, B.lev4, t0, m); else if (p.q->bits == 5) fma_part<5, 64, 128, 9>(p, B.lev5, t0, m); else fma_part<4, 128, 128, 9>(p, B.lev4, t0, m);
}
DEV void mma(float (&d)[4], const u32 (&a)[4], const u32 (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// place of column pair e in row r of W or X: every row is turned by 4 places more than the one before it, so that the 32 lanes of a warp (8 rows x 4 places) read 32 different memory banks
DEV int turned(int r, int e) { return r * 64 + ((e + 4 * (r & 7)) & 63); }
DEV half2 low2(float a, float b, half2 h) { return __floats2half2_rn(a - __low2float(h), b - __high2float(h)); }                                  // what fp16 lost of (a, b)
// tensor cores: 64 tokens a block, warp w = rows 16 w .. 16 w + 15; 128 columns at a time: weights are decoded to fp16 levels in shared memory (8 KB a warp, high and low parts), group scales are applied to the fp32 sums. PB = rows of a block in the packed layout
template<int B_, int GS, int BR, int NW, int PB> DEV void mma_part(const Part& p, const float* lev, int t0, int m) {
    constexpr int NU = BR / 16, TT = 64, NT = TT / 8; const int i = threadIdx.x, l = lane(), u = warp(), g = l >> 2, q = l & 3; half2* T = (half2*)sm + l; uint2 *X = (uint2*)(sm + 512), *W = X + TT * 64 + u * 16 * 64;              // X, W: a place holds two columns: (high parts, low parts)
    constexpr int HL = 1 << (B_ - 1); for (int k = i; k < 512; k += blockDim.x) { const float v = lev[HL + (k >> 5) % HL]; const half h = __float2half_rn(v); ((half2*)sm)[k] = __halves2half2(h, __float2half_rn(v - __half2float(h))); } __syncthreads();   // the positive levels as (high, low), one copy a lane; the negative ones mirror them (dense.py checks it)
    auto level = [&](u32 a) { const u32 n = a >> (B_ - 1); return *(const u32*)&T[(n ? a - HL : HL - 1 - a) * 32] ^ (n ? 0u : 0x80008000u); };
    constexpr int PU = PB / 16; const size_t first = (size_t)(p.h * (NU / PU) + u / PU) * NW * PU + u % PU;   // unit of piece 0; the next piece is PU units on
    const uint4* w = p.q->w; const half* sc = p.q->s; float S[NT][4]; UNROLL for (int n = 0; n < NT; n++) UNROLL for (int k = 0; k < 4; k++) S[n][k] = 0; u32 cur[4 * B_];
    for (int c = 0; c < NW * 2; c++) {
        if (!(c & 1)) unit_load<B_>(w + (first + (c >> 1) * PU) * B_ * 32, cur);
        float4 v[8]; UNROLL for (int n = 0; n < 8; n++) { const int t = t0 + n * 8 + u; v[n] = t < m ? ((const float4*)(p.x + (size_t)t * p.step * p.stride + c * 128))[l] : make_float4(0, 0, 0, 0); }       // all asked for before the first one is needed
        UNROLL for (int n = 0; n < 8; n++) { const half2 a = __floats2half2_rn(v[n].x, v[n].y), b = __floats2half2_rn(v[n].z, v[n].w); const half2 al = low2(v[n].x, v[n].y, a), bl = low2(v[n].z, v[n].w, b); *(uint4*)(X + turned(n * 8 + u, l * 2)) = make_uint4(*(const u32*)&a, *(const u32*)&al, *(const u32*)&b, *(const u32*)&bl); }
        const bool hi = l >> 4; u32 w2[4 * B_]; UNROLL for (int k = 0; k < 4 * B_; k++) w2[k] = __shfl_sync(~0u, cur[k], (c & 1) * 16 + (l & 15)); // the 16 lanes that own these columns share the work with the other 16: a lane decodes columns 0-3 or 4-7 of eight
        if (B_ == 4) UNROLL for (int k = 0; k < 16; k++) w2[k] >>= hi * 16;    // 4 bit: a word is a row, so columns 4-7 move to the place of 0-3
        UNROLL for (int k = 0; k < 64; k++) if ((k & 3) < 2) { const u32 a = B_ != 4 && hi ? pair_at<B_>(w2, k + 2) : pair_at<B_>(w2, k), y = level(a & ((1 << B_) - 1)), z = level(a >> B_); W[turned(k >> 2, (l & 15) * 4 + (l >> 4) * 2 + (k & 3))] = make_uint2((y & 0xFFFF) | (z << 16), (y >> 16) | (z & 0xFFFF0000u)); }
        __syncthreads();
        UNROLL for (int gr = 0; gr < 128 / GS; gr++) {
            float d[NT][4]; UNROLL for (int n = 0; n < NT; n++) UNROLL for (int k = 0; k < 4; k++) d[n][k] = 0;
            for (int k = gr * GS / 16; k < (gr + 1) * GS / 16; k++) {
                const int e = turned(g, k * 8 + q), f = turned(g, k * 8 + 4 + q); const uint2 p0 = W[e], p1 = W[8 * 64 + e], p2 = W[f], p3 = W[8 * 64 + f]; const u32 a[4] = {p0.x, p1.x, p2.x, p3.x}, b[4] = {p0.y, p1.y, p2.y, p3.y};
                UNROLL for (int n = 0; n < NT; n++) { const uint2 q0 = X[n * 8 * 64 + e], q1 = X[n * 8 * 64 + f]; const u32 x[2] = {q0.x, q1.x}, z[2] = {q0.y, q1.y}; mma(d[n], a, x); mma(d[n], b, x); mma(d[n], a, z); }
            }
            const half* z = sc + ((first + (c >> 1) * PU) * (256 / GS) + (c & 1) * (128 / GS) + gr) * 16; const float s0 = __half2float(z[g]), s1 = __half2float(z[g + 8]); UNROLL for (int n = 0; n < NT; n++) { S[n][0] += d[n][0] * s0; S[n][1] += d[n][1] * s0; S[n][2] += d[n][2] * s1; S[n][3] += d[n][3] * s1; }
        }
        __syncthreads();
    }
    UNROLL for (int n = 0; n < NT; n++) UNROLL for (int k = 0; k < 4; k++) { const int t = t0 + n * 8 + 2 * q + (k & 1), row = p.h * BR + u * 16 + g + 8 * (k >> 1); if (t < m) p.out[(size_t)t * p.width + row] = S[n][k] + (p.q->A ? lowrank_row(p.q->A, row, p.c + (size_t)t * 32) : 0.f); }
}
extern "C" __global__ void prod_mma(const Lay* Lp, const Bufs* Bp, const Big* Gp, int o) {
    const Bufs& B = *Bp; const Part p = part_of(*Lp, B, *Gp, blockIdx.x, o); const int t0 = blockIdx.y * 64, m = B.ctl[1]; if (t0 >= m) return;
    if (o) mma_part<4, 128, 128, 12, 64>(p, B.lev4, t0, m); else if (p.q->bits == 5) mma_part<5, 64, 128, 9, 128>(p, B.lev5, t0, m); else mma_part<4, 128, 128, 9, 128>(p, B.lev4, t0, m);
}
// finishing of q, k, v, gate, relative states, sinks (post_in): 4 tokens a block of 128 threads
extern "C" __global__ void big_post(const Lay* Lp, const Bufs* Bp, const Big* Gp) {
    const Bufs& B = *Bp; const Big& G = *Gp; const int m = B.ctl[1]; const float* so = G.so;
    for (int t = blockIdx.y * 4; t < min((int)blockIdx.y * 4 + 4, m); t++) post_in(*Lp, B, blockIdx.x, t, threadIdx.x, 0, true, false,
        [&](int j, int b, int r) { return b < 24 ? B.q[(size_t)j * 3072 + b * 128 + r] : b < 48 ? B.gate[(size_t)j * 3072 + (b - 24) * 128 + r] : b < 56 ? G.kraw[(size_t)j * 1024 + (b - 48) * 128 + r] : b < 64 ? G.vraw[(size_t)j * 1024 + (b - 56) * 128 + r] : B.rel[(size_t)j * 384 + (b - 64) * 128 + r]; },
        [&](int j, int s, int q) { return so[(j * 3 + s) * 32 + q]; });
}
// after the launches that read the rings: the last RING inputs of the piece. one block per saved token. last: null, or the row of the last token of every chat of a shared launch (blockIdx.y = chat, -1 = none); a chat with fewer rows keeps its older inputs
extern "C" __global__ void ring_save(const float* src, float* ring, int width, const int* ctl, const int4* tok, const int* last) {
    const int e = last ? last[blockIdx.y] : ctl[1] - 1, t = e - (int)blockIdx.x; if (e < 0 || t < (last ? tok[e].z : 0)) return; const Tok k = token(ctl, tok, t); for (int c = threadIdx.x; c < width; c += blockDim.x) ring_put(ring, width, k, c, src[(size_t)t * width + c]);
}
