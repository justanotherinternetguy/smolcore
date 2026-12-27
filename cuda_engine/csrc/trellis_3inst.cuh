// trellis_3inst.cuh : QTIP's lookup-free "3INST" code for the engine's 16-bit-window trellis: the window IS the seed of the weights, no table in memory.
// In:  the same bits as trellis_hyb.cuh (tile = 18 R bytes, 144 steps, tail-biting). Out: 4 fp16 values per window; weight = value * SCALE * alpha[row].
// Source of the arithmetic: the PAPER, "QTIP: Quantization with Trellises and Incoherence Processing", Tseng, Sun, Hou, De Sa, NeurIPS 2024 (arXiv:2406.11235v3), Algorithm "3INST":
//     x <- (a x + b) mod 2^32;   x <- (x & 0x8FFF8FFF) ^ (m16 repeated twice);   value = fp16(low half) + fp16(high half);   a = 89226354, b = 64248484, m = 0.922 (fp16 0x3B60)
// The authors' repository (Cornell-RelaxML/qtip) is GPL-3.0. Nothing was read or copied from it: this file is written from the formula in the paper.
// Our own addition (the paper makes one weight per window, our container needs four): a second generator with other constants gives y, and
//     v0 = xl + xh (exactly the paper's value), v1 = yl + yh, v2 = xl - xh, v3 = yl - yh        = 2 mad, 2 lop3, 2 prmt, 2 hadd2 for 4 weights.
// Measured on Gaussian numbers (beam 64): same error as HYB at R = 4, 5, 6, about 5% more at R = 8. engine/formats.py inst3_table() is the plain version.
#pragma once
#include <cuda_fp16.h>
#include "bitstream.cuh"
struct Inst3 {
    static constexpr float SCALE = 1.f;
    struct Aux {};
    static constexpr unsigned MASK = 0x8FFF8FFFu, MAGIC = 0x3B603B60u;
    // window in the TOP 16 bits of s, low bits anything -> values 0,1 in a and 2,3 in b
    __device__ __forceinline__ static void step(unsigned s, __half2& a, __half2& b) {
        s >>= 16; const unsigned x = ((s * 89226354u + 64248484u) & MASK) ^ MAGIC, y = ((s * 0x9E3779B1u + 0x7F4A7C15u) & MASK) ^ MAGIC;
        const unsigned lo = __byte_perm(x, y, 0x5410), hi = __byte_perm(x, y, 0x7632); __half2 l, h; reinterpret_cast<unsigned&>(l) = lo; reinterpret_cast<unsigned&>(h) = hi; a = __hadd2(l, h); b = __hsub2(l, h);
    }
    template<int R, int M> __device__ __forceinline__ static void tile_dot(const unsigned short* tile, const float* x, int stride, const Aux&, float* acc) {
        const TileBits<R> w(tile);
        #pragma unroll
        for (int t = 0; t < 144; t++) {
            __half2 a, b; step(w.top(t), a, b); const float v[4] = {__low2float(a), __high2float(a), __low2float(b), __high2float(b)};
            #pragma unroll
            for (int k = 0; k < 4; k++)
                #pragma unroll
                for (int m = 0; m < M; m++) acc[m] += v[k] * x[m * stride + 4 * t + k];
        }
    }
};
