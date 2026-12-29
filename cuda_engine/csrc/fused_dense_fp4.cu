// fused_dense_fp4.cu : the two launches a logical layer needs from us for m <= 16 tokens, and the output layer. Weights stay packed as in the file (3, 4, 5 bit and trellis), nothing is expanded.
// attn_in  in: residual + experts' output of the layer before, block states. out: q, k, v (after clip / convolution / norm), relative states, sinks, output gate.
// attn_out in: attention output [m,24,128]. out: normalised input of router and experts.
//          Both: one block of 16 warps on every SM; the blocks work in stages and wait for each other in between (grid_sync), so these are COOPERATIVE launches (dense.py sets the attribute). Stages of attn_in, "|" = everybody waits:
//          attention residual, one block for a token and stream [| gate_down | gate_up | with message gates], norm, side products, rotation | products, cut into tasks of 16 rows x 256 columns that are dealt out evenly to all warps | sums of the partial results, convolutions, norms.
//          attn_out: gate, low-rank input, rotation | products | sums, convolution, residual, attention residual [| gate_down | gate_up |], norm.
// head_in  final norm and rotation for the head, one block a token. head: 1,564 blocks of 128 vocabulary rows, softcap, mask, best token or a draw.
// attn_in and attn_out get their structs by value (dense.py: coop); the other kernels get pointers to the same structs.
// Defines: PREFILL = 1: with the kernels for more than 16 tokens. WIDTH = M = tokens in the step (1, 2, 4, 8, 16). Tokens beyond ctl[1] cost time but change no state.
// build: WIDTH=1 PREFILL=1 DIGITS=32 K4=10140.6544f K5=9914.18291f -fmad=false
// build sm_120: WIDTH=1 PREFILL=1 DIGITS=32 K4=10140.6544f K5=9914.18291f --maxrregcount=80 -fmad=false
// build sm_120: WIDTH=1 PREFILL=1 DIGITS=32 K4=10140.6544f K5=9914.18291f --maxrregcount=96 -fmad=false
// build sm_120: WIDTH=1 PREFILL=1 DIGITS=32 K4=10140.6544f K5=9914.18291f --maxrregcount=168 -fmad=false
// build sm_120: WIDTH=1 PREFILL=1 DIGITS=32 K4=10140.6544f K5=9914.18291f KV_ONLY=1 -fmad=false
// build sm_120: WIDTH=1 PREFILL=1 DIGITS=32 K4=10140.6544f K5=9914.18291f KV_ONLY=1 --maxrregcount=168 -fmad=false
// build sm_120: WIDTH=1 PREFILL=0 --maxrregcount=128
// build sm_120: WIDTH=2 PREFILL=0 --maxrregcount=128
// build sm_120: WIDTH=4 PREFILL=0 --maxrregcount=128
// build sm_120: WIDTH=8 PREFILL=0 --maxrregcount=128
// build sm_120: WIDTH=16 PREFILL=0 --maxrregcount=128
// build sm_120: WIDTH=1 PREFILL=0 CARD_DRAW=1 --maxrregcount=128
// build sm_120: WIDTH=2 PREFILL=0 CARD_DRAW=1 --maxrregcount=128
// build sm_120: WIDTH=4 PREFILL=0 CARD_DRAW=1 --maxrregcount=128
// build sm_120: WIDTH=8 PREFILL=0 CARD_DRAW=1 --maxrregcount=128
// build sm_120: WIDTH=16 PREFILL=0 CARD_DRAW=1 --maxrregcount=128
// Sources: see dense.cuh.
#include "dense.cuh"
static constexpr int M = WIDTH;
struct Lay { Glue pre; Mat q, g, k, v, rel; const float *qs, *rs, *kw, *vw; float *kring, *vring; Glue mid; Mat o; };
struct Bufs { float *q, *k, *v, *rel, *sink, *gate; const float* att; float* x; Parts a, b; const int* ctl; const int4* tok; const float *lev3, *lev4, *lev5; float *final, *hx, *xr, *xo, *part; };   // xr [m][3][2304], xo [m][3072] rotated inputs; part = partial sums of the products
static constexpr int TAB = 1024;                                              // floats of the level table for single codes (5 bit: 1,024)
static constexpr int SCR = 4096, N = M > 8 ? 8 : M;                           // floats of scratch in front of the tables of attn_in / attn_out; tokens per pass over the weights (16 tokens: two passes, the registers of an SM do not hold more)
DEV float log_scale(int pos) { return 1.f + .1f * logf(fmaxf((pos + 1) / 8192.f, 1.f)); }
// the matrix that owns block row b of attn_in (128 rows each): 24 q heads, 24 gate heads, 8 k heads, 8 v heads, 3 x 8 heads of relative states. h = row block inside it, s = input stream
struct Row { const Mat* q; int h, s; };
DEV Row row_of(const Lay& L, int b) { const int two = L.pre.S > 1; return b < 24 ? Row{&L.q, b, 0} : b < 48 ? Row{&L.g, b - 24, 0} : b < 56 ? Row{&L.k, b - 48, two} : b < 64 ? Row{&L.v, b - 56, 2 * two} : Row{&L.rel, b - 64, 0}; }
// where task (unit u, column piece c) has its weights. attn_in: 67 x 8 units of 16 rows, 9 pieces; attn_out: 36 x 4 units, 12 pieces
struct Task { const uint4* w; const half* s; int bits, stream; };
template<bool O> DEV Task task_of(const Lay& L, int u, int c) {
    constexpr int NW = O ? 12 : 9, NU = O ? 4 : 8; const Row r = O ? Row{&L.o, u / NU, 0} : row_of(L, u / NU); const Mat& q = *r.q; const int k = (r.h * NW + c) * NU + u % NU, bits = q.bits; return {q.w + (size_t)k * bits * 32, q.s + (size_t)k * (bits == 5 ? 64 : 32), bits, r.s};
}
// all products of one launch. A task = 16 rows x SP pieces. part [token][unit][NP + 1][16 rows] = partial sums; place NP = low-rank part A (B x)
template<bool O> struct Cut { static constexpr int NW = O ? 12 : 9, SP = O ? 3 : 1, NP = NW / SP, U = O ? 144 : 536; };
template<bool O, class A> DEV void run_tasks(const Lay& L, const Bufs& B, int m, int busy, A wait) {
    using K = Cut<O>; constexpr int TS = K::U * (K::NP + 1) * 16; const int l = lane(), W = blockDim.x / 32, step = deal_step(0, false), me = rank(busy, false); const Mat& Q = O ? L.o : L.q; const float *T1 = sm + SCR, *T2 = sm + SCR + TAB; u32 cur[20], nxt[20]; constexpr int all = K::U * K::NW;
    auto load = [&](int k, u32* w) { const Task t = task_of<O>(L, k / K::NW, k % K::NW); unit_load<4>(t.w, w); if (t.bits == 5) { const uint4 v = t.w[128 + l]; w[16] = v.x; w[17] = v.y; w[18] = v.z; w[19] = v.w; } };
    auto next = [&](int k) { return (k + 1) % K::SP ? k + 1 : k + 1 + (step - 1) * K::SP; };                      // the pieces of a task stand next to each other
    if (N <= 4 && me * K::SP < all) load(me * K::SP, nxt);                    // asked for before the barrier in front of this stage; one pass only for N <= 4
    wait();
    for (int t0 = 0; t0 < min(M, m); t0 += N) {
        for (int k = me * K::SP; k < all; k = next(k)) {
            const int c = k % K::NW, sp = k % K::SP; const Task tk = task_of<O>(L, k / K::NW, c);
            if (N <= 4) { UNROLL for (int i = 0; i < 20; i++) cur[i] = nxt[i]; if (next(k) < all) load(next(k), nxt); } else load(k, cur);   // the next piece's weights are on their way while this one is worked on
            float x[8][N]; UNROLL for (int t = 0; t < N; t++) { const float4* f = (const float4*)((O ? B.xo + (t0 + t) * 3072 : B.xr + ((t0 + t) * 3 + tk.stream) * C) + c * 256 + l * 8); const float4 a = f[0], b = f[1]; x[0][t] = a.x; x[1][t] = a.y; x[2][t] = a.z; x[3][t] = a.w; x[4][t] = b.x; x[5][t] = b.y; x[6][t] = b.z; x[7][t] = b.w; }
            float *to = B.part + (size_t)t0 * TS + (k / K::NW * (K::NP + 1) + c / K::SP) * 16, *acc = sm + warp() * 16 * N;
            if (K::SP > 1) { unit<4, 128, N, true>(cur, tk.s, x, T2, acc, 1, 16, sp > 0); __syncwarp(); if (sp == K::SP - 1) for (int q = l; q < 16 * N; q += 32) to[(size_t)(q >> 4) * TS + (q & 15)] = acc[q]; __syncwarp(); }
            else if (tk.bits == 5) unit<5, 64, N, false>(cur, tk.s, x, T1, to, 1, TS); else unit<4, 128, N, true>(cur, tk.s, x, T2, to, 1, TS);
        }
    }
    if (Q.A) for (int u = me; u < (O ? 144 : 192); u += step) {               // low-rank part: 16 rows
        float* c = sm + W * 16 * N + warp() * 32;                             // behind the partial sums: other warps may still be at their products
        for (int t = 0; t < m; t++) {
            c[l] = (O ? B.b : B.a).low[t * 32 + l]; __syncwarp();
            if (l < 16) { const uint4* a = (const uint4*)Q.A + (u * 16 + l) * 4; float y = 0; UNROLL for (int b = 0; b < 4; b++) { const uint4 v = a[b]; const u32 w[4] = {v.x, v.y, v.z, v.w}; UNROLL for (int q = 0; q < 4; q++) { const half2 h = *(const half2*)&w[q]; y = __low2float(h) * c[b * 8 + 2 * q] + y; y = __high2float(h) * c[b * 8 + 2 * q + 1] + y; } } B.part[(size_t)t * TS + (u * (K::NP + 1) + K::NP) * 16 + l] = y; } __syncwarp();
        }
    }
}
template<int NP, int U> DEV float part_sum(const float* part, int row, int t, bool low) { float y = 0; const float* p = part + (size_t)t * U * (NP + 1) * 16 + (row >> 4) * (NP + 1) * 16 + (row & 15); UNROLL for (int c = 0; c < NP; c++) y += p[c * 16]; return low ? y + p[NP * 16] : y; }
// the same for the 8 rows of a thread (attn_out)
template<int NP> DEV void part8(const float* part, int t, bool low, float (&y)[8]) {
    const int row = threadIdx.x * 8; const float4* p = (const float4*)(part + (size_t)t * 144 * (NP + 1) * 16 + (row >> 4) * (NP + 1) * 16 + (row & 15)); UNROLL for (int c = 0; c < 8; c++) y[c] = 0;
    UNROLL for (int n = 0; n <= NP; n++) if (n < NP || low) { const float4 a = p[n * 4], b = p[n * 4 + 1]; y[0] += a.x; y[1] += a.y; y[2] += a.z; y[3] += a.w; y[4] += b.x; y[5] += b.y; y[6] += b.z; y[7] += b.w; }
}
// level tables; in a block that also has a token to work on, only the threads from `first` on fill them while the others already load their inputs
DEV void tables(const Bufs& B, bool five, int first) { pair_table<4>(B.lev4, sm + SCR + TAB, first); if (five) level_table<5>(B.lev5, sm + SCR, first); }
template<int NW> DEV void rotate8(const Mat& q, const float (&x)[8], float* sm, float* to) { float v[8][1], w[8]; const float one[1] = {1.f}; rotate<1, NW>([&](int, int c) { return x[c]; }, q, one, sm, v); UNROLL for (int c = 0; c < 8; c++) w[c] = v[c][0]; if (threadIdx.x < NW * 32) put8(to, w); }
// attention residual + message gates of all streams of a step; done(token, stream, y, f) gets the mix of a token and stream in one block, f = factor of its norm
template<class U, class F> DEV void small_work(const Glue& g, const Bufs& B, const Parts& p, int m, U raw8, bool fresh, F done) {
    const int S = g.S, G = gridDim.x, i = threadIdx.x; float y[8], ms[8], *co = sm + 48;
    for (int u = blockIdx.x; u < m * S; u += G) {
        const int t = u / S, s = u % S, at = t * 3 + s; mix_sources(g, t, s, token(B.ctl, B.tok, t), raw8, fresh, true, sm, co, y, ms); if (!g.nmsg) { const float f = co[8]; __syncthreads(); done(t, s, y, f); continue; }
        if (i < C / 8) { put8(p.Y + (size_t)at * C, y); put8(p.MS + (size_t)at * C, ms); } if (i < 10) p.co[at * 16 + i] = co[i]; __syncthreads();
    }
    if (!g.nmsg) return; constexpr int GN = M > 4 ? 4 : M; const bool few = m * S * 4 <= G;       // few: enough other blocks for the first gate stage
    auto wait = [&]() { grid_sync(p.bar, G); }; gate_down<GN>(g, p, m, M / GN, few ? m * S : 0, few, wait); gate_up<GN>(g, p, m, M / GN, wait); wait();
    for (int u = blockIdx.x; u < m * S; u += G) { const int at = u / S * 3 + u % S; if (i < C / 8) get8(p.Y + (size_t)at * C, y); done(u / S, u % S, y, gate_norm(p, at)); }
}
// last stage of attn_in for block row b of token t: thread i < 128 of team `team` has row i. raw(t, b, i) = product, side(t, s, k) = side product k of stream s. on = false: this team has nothing to do, but takes part in the barriers
template<class R, class D> DEV void post_in(const Lay& L, const Bufs& B, int b, int t, int i, int team, bool on, bool rings, R raw, D side) {
    const bool full = L.pre.full; const int kind = b < 24 ? 0 : b < 48 ? 1 : b < 56 ? 2 : b < 64 ? 3 : 4; float y = 0, n = 0; Row r{}; Tok k{}; float* N8 = sm + team * 8;
    if (on) {
        r = row_of(L, b); k = token(B.ctl, B.tok, t); const float u = raw(t, b, i); const int row = r.h * 128 + i;
        if (kind == 1) y = 1.f / (1.f + expf(-u));
        else if (kind == 2 || kind == 3) {
            const float* w = (kind == 2 ? L.kw : L.vw) + row * 4; float* ring = kind == 2 ? L.kring : L.vring; auto cur = [&](int j, int) { return raw(j, b, i); }; auto d = [&](int lag) { return full ? side(t, r.s, r.h * 4 + lag) : 0.f; };
            y = (w[0] + d(0) + 1.f) * u; UNROLL for (int lag = 1; lag < 4; lag++) y += (w[lag] + d(lag)) * past(cur, ring, 1024, k, t, row, lag); y *= full ? 1.f / 3.f : 0.4472135954999579f; if (rings) ring_put(ring, 1024, k, row, u);
        } else y = u * (kind == 0 ? L.qs : L.rs)[row];
        n = y * y; UNROLL for (int f = 1; f < 16; f <<= 1) n += __shfl_xor_sync(~0u, n, f); if (!(i & 15)) N8[i >> 4] = n;      // sums over 16 rows: enough for a relative state
    }
    __syncthreads();
    if (on) {
        if (kind < 4) { n = 0; UNROLL for (int w = 0; w < 8; w++) n += N8[w]; } const float tau = full ? log_scale(k.pos) : 1.f, f = kind == 1 ? 1.f : kind == 3 ? rsqrtf(n / 128.f + EPS) : fminf((kind == 4 ? 8.f : 22.627416997969522f) / (sqrtf(n) + 1e-6f), 1.f) * (kind == 2 ? 1.f : tau);
        (kind == 0 ? B.q : kind == 1 ? B.gate : kind == 2 ? B.k : kind == 3 ? B.v : B.rel)[(size_t)t * (kind < 2 ? 3072 : kind == 4 ? 384 : 1024) + r.h * 128 + i] = y * f; if (b == 64 && i < 24) B.sink[t * 24 + i] = side(t, 0, i);
    }
    __syncthreads();
}
extern "C" __global__ void attn_in(const __grid_constant__ Lay L, const __grid_constant__ Bufs B) {
    const Glue& g = L.pre; const Parts& p = B.a; const int m = min(M, B.ctl[1]), G = gridDim.x; tables(B, L.k.bits == 5, blockIdx.x < m * g.S ? C / 8 : 0);
    small_work(g, B, p, m, [&](int j, float (&v)[8]) { get8(g.tu + (size_t)j * C, v); }, g.tu != nullptr, [&](int t, int s, float (&y)[8], float f) {
        finish_stream(g, s, f, sm, y, p.so + (t * 3 + s) * 32); if (s == 0 && L.q.A) side32<9, false>(L.q.B, y, sm, p.low + t * 32); rotate8<9>(L.q, y, sm, B.xr + (size_t)(t * 3 + s) * C); });
    auto wait = [&]() { grid_sync(p.bar, G); }; run_tasks<false>(L, B, m, min(m * (int)g.S, G - 1), wait); wait();
    const int teams = blockDim.x / 128, slots = G * teams, team = threadIdx.x / 128; const bool low = L.q.A;
    for (int u = blockIdx.x * teams; u < 67 * m; u += slots) post_in(L, B, (u + team) % 67, (u + team) / 67, threadIdx.x % 128, team, u + team < 67 * m, true,
        [&](int t, int b, int r) { return part_sum<9, 536>(B.part, b * 128 + r, t, low && b < 24); }, [&](int t, int s, int q) { return p.so[(t * 3 + s) * 32 + q]; });
}
extern "C" __global__ void attn_out(const __grid_constant__ Lay L, const __grid_constant__ Bufs B) {
    const Parts& p = B.b; const int m = min(M, B.ctl[1]), G = gridDim.x, i = threadIdx.x; const bool low = L.o.A; tables(B, false, blockIdx.x < m ? 384 : 0);
    for (int t = blockIdx.x; t < m; t += G) { float x[8]; if (i < 384) { float y[8]; get8(B.att + t * 3072, x); get8(B.gate + t * 3072, y); UNROLL for (int c = 0; c < 8; c++) x[c] *= y[c]; } if (low) side32<12, false>(L.o.B, x, sm, p.low + t * 32); rotate8<12>(L.o, x, sm, B.xo + t * 3072); }
    auto wait = [&]() { grid_sync(p.bar, G); }; run_tasks<true>(L, B, m, min(m, G - 1), wait); wait();
    small_work(L.mid, B, p, m, [&](int j, float (&v)[8]) { part8<4>(B.part, j, low, v); }, true, [&](int t, int s, float (&y)[8], float f) { finish_stream(L.mid, 0, f, sm, y, nullptr); if (i < C / 8) put8(B.x + t * C, y); });
}
#if PREFILL
#include "prefill.cuh"                                                        // not templated on M: compiled once, with the M = 1 module
#endif
// ---------------- output layer ----------------
// hx [m][2304] = Q_head^T final, final [m][2304] = normalised last state. One block a token; last: only the last token of the step, as row 0 (m > 16, where ring_save fills the ring), or, with rows, row r = the token in row rows[r] (shared launch: last token of chat r, -1 = none)
extern "C" __global__ void head_in(const Glue* gp, const Bufs* Bp, const Mat* rot, u64* best, int last, const int* rows) {
    const Glue& g = *gp; const Bufs& B = *Bp; const int m = B.ctl[1], r = blockIdx.x, t = rows ? rows[r] : last ? m - 1 : r, i = threadIdx.x; if (t >= m) return; float y[8], ms[8], *co = sm + 48; if (i == 0) best[r] = 0; if (t < 0) return;
    mix_sources(g, t, 0, token(B.ctl, B.tok, t), [&](int j, float (&v)[8]) { get8(g.tu + (size_t)j * C, v); }, true, !last, sm, co, y, ms); const float f = co[8]; __syncthreads(); finish_stream(g, 0, f, sm, y, nullptr); put8(B.final + r * C, y); rotate8<9>(*rot, y, sm, B.hx + r * C);
}
// packed rows: tail (trellis r = 8, base table lut), 3 bit, 4 bit, each in blocks of 128, then up to 64 plain bf16 rows. ids [blocks x 128] = where a row's logit goes (token id, or place in a short list), -1 = padding.
// Tail layout: words [block][piece][8 rows][lane] uint4: 2 bytes a row (2 steps = 8 weights a lane); more [block][piece][8 rows][2] uint2: the byte before lane 0 and before lane 4 * piece (first lane of a tile in pieces 2, 4, 6)
struct Head { const uint4* tw; const uint2* tm; const half* ta; const u32* lut; const uint4* w3; const half* s3; const uint4* w4; const half* s4; const bf16* plain; const int* ids; i64 nt, n3, n4, np, V; };
#ifdef CARD_DRAW
#define DRAWN(t) ((flags & 2) && D.how[t].x > 0)                              // rows at temperature 0 take the best token beside rows that are drawn
#else
#define DRAWN(t) (flags & 2)
#endif
struct Draw { float* logits; u64* best; const u32* mask; const float4* how; const uint2* seed; i64 words; };   // how [m] = (1 / temperature or 0 = the best token, smallest logit allowed, -, -)
DEV u32 mix(u32 s) { s = (s ^ (s >> 8)) & 0xFFFF0000u; s *= 0x88B5u; s = (s ^ (s >> 7)) & 0xFFFF0000u; return s * 0xDB2Du; }   // engine/codebook.py; hash16_xm2, public domain
template<int N> DEV void step(u32 win, const u32* lut, const float (&x)[8][N], int c0, float (&a)[N]) {
    const u32 p = mix(win), e = lut[((p >> 16) ^ (p >> 25)) & 1023u], s = (p >> 27) & 24u, r = __funnelshift_r(e, e, s);
    UNROLL for (int k = 0; k < 4; k++) { const float v = __uint_as_float(__float_as_uint((float)(int)(i8)(r >> (8 * k))) ^ ((p << (5 - k)) & 0x80000000u)); UNROLL for (int t = 0; t < N; t++) a[t] += v * x[c0 + k][t]; }
}
DEV void tail_rows(const Head& H, int b, const float (&x)[8][N], float* out) {
    constexpr int RB = N <= 4 ? 8 : 4, K = RB; const int l = lane(), cw = warp(); const u32* lut = (const u32*)sm; const uint4* w = H.tw + (size_t)(b * 9 + cw) * 16 * 32; const uint2* e = H.tm + (size_t)(b * 9 + cw) * 32;
    const bool tile = cw && cw < 8 && !(cw & 1) && l == 4 * cw, special = tile || l == 0; uint4 nxt = w[l];
    for (int u = 0; u < 16; u++) {
        const uint4 q = nxt; if (u < 15) nxt = w[(u + 1) * 32 + l]; u32 pv[2] = {((q.x >> 8) & 0x00FF00FFu) | (q.y & 0xFF00FF00u), ((q.z >> 8) & 0x00FF00FFu) | (q.w & 0xFF00FF00u)};
        pv[0] = __shfl_up_sync(~0u, pv[0], 1); pv[1] = __shfl_up_sync(~0u, pv[1], 1); if (special) { const uint2 z = e[u * 2 + tile]; pv[0] = z.x; pv[1] = z.y; } const u32 ww[4] = {q.x, q.y, q.z, q.w};
        UNROLL for (int r0 = 0; r0 < 8; r0 += RB) {
            float a[RB][N]; UNROLL for (int r = 0; r < RB; r++) {
                const int R = r0 + r; const u32 two = ww[R >> 1] >> (16 * (R & 1)), p = pv[R >> 2] >> ((R & 1) * 16 + ((R >> 1) & 1) * 8), b0 = two & 255, b1 = (two >> 8) & 255; UNROLL for (int t = 0; t < N; t++) a[r][t] = 0;
                step<N>((p << 24) | (b0 << 16), lut, x, 0, a[r]); step<N>((b0 << 24) | (b1 << 16), lut, x, 4, a[r]);
            }
            bfly<RB, 32, N>(a); if (l < K) UNROLL for (int t = 0; t < N; t++) out[(cw * 128 + u * 8 + r0 + first_row<RB, 32>(l)) * N + t] = a[0][t];
        }
    }
}
extern "C" __global__ void head(const Head* Hp, const Bufs* Bp, const Draw* Dp) {
    const Head& H = *Hp; const Bufs& B = *Bp; const Draw& D = *Dp; int b = blockIdx.x; const int i = threadIdx.x, flags = B.ctl[7], *ids = H.ids + b * 128; float x[8][N], y[M], *out = sm + 4096; const int n = b < H.nt + H.n3 + H.n4 ? 128 : 64, id = i < n ? ids[i] : -1; const bool plain = n == 64; UNROLL for (int t = 0; t < M; t++) y[t] = 0;
    if (b < H.nt) { for (int k = i; k < 1024; k += blockDim.x) ((u32*)sm)[k] = H.lut[k]; } else if (b < H.nt + H.n3) pair_table<3>(B.lev3, sm); else level_table<4>(B.lev4, sm);
    const float al = id >= 0 && b < H.nt ? __half2float(H.ta[b * 128 + i]) * (1.f / 36.f) : 1.f; __syncthreads();
    for (int t0 = 0; t0 < M; t0 += N) {
        UNROLL for (int c = 0; c < 8; c++) UNROLL for (int t = 0; t < N; t++) x[c][t] = (plain ? B.final : B.hx)[(t0 + t) * C + i * 8 + c];
        if (b < H.nt) tail_rows(H, b, x, out);
        else if (b < H.nt + H.n3) matmul<3, 128, N, 128, 9, true>(H.w3, H.s3, b - H.nt, x, sm, out);
        else if (!plain) matmul<4, 128, N, 128, 9, false>(H.w4, H.s4, b - H.nt - H.n3, x, sm, out);
        else for (int r0 = 0; r0 < 64; r0 += 32) for (int t = 0; t < N; t++) { float a[32][1]; UNROLL for (int r = 0; r < 32; r++) { a[r][0] = 0; for (int c = 0; c < 8; c++) a[r][0] += bf(H.plain[(r0 + r) * C + i * 8 + c]) * x[c][t]; } bfly<32, 32, 1>(a); out[(warp() * 64 + r0 + first_row<32, 32>(lane())) * N + t] = a[0][0]; }
        __syncthreads(); if (id >= 0) UNROLL for (int t = 0; t < M; t++) if (t >= t0 && t < t0 + N) { float s = 0; for (int w = 0; w < 9; w++) s += out[(w * n + i) * N + t % N]; y[t] = s; }
        __syncthreads();
    }
    u64 top[M]; UNROLL for (int t = 0; t < M; t++) top[t] = 0;
    if (id >= 0) {
        UNROLL for (int t = 0; t < M; t++) { float v = 30.f * tanhf(y[t] * al / 30.f); if ((flags & 1) && !((D.mask[t * D.words + (id >> 5)] >> (id & 31)) & 1)) v = -INF; if (!(flags & 4)) D.logits[t * H.V + id] = v; if (v > -INF) { if (DRAWN(t)) v = v >= D.how[t].y ? v * D.how[t].x + gumbel(D.seed[t], id) : -INF; top[t] = rank_key(v, id); } }
    }
    UNROLL for (int t = 0; t < M; t++) { UNROLL for (int f = 16; f; f >>= 1) { const u64 o = __shfl_xor_sync(~0u, top[t], f); if (o > top[t]) top[t] = o; } if (lane() == 0 && top[t]) atomicMax(D.best + t, top[t]); }
}
