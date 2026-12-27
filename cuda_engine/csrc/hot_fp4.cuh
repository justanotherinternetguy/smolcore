// hot_fp4.cuh : formats for experts that are unpacked at load. Four ways to store the same rows, from exact to lossy (sizes per weight without the 16-bit row size):
//   HotI8    8 bits, exact   : the whole number -127..127 of the trellis value
//   HotW16   4 bits, exact   : 16 bits per 4 weights = table number (10) | signs (4) | rotation (2), i.e. the trellis window after its hash. Our own; the plan has no such format.
//   HotFp4   4.25 bits, lossy: E2M1 code (sign, 8 sizes 0 .5 1 1.5 2 3 4 6) with a whole-number scale 1..10 for 16 weights: 2 * size * scale <= 120 fits int8, so it runs on int8 matrix units of sm_80 and later
//   HotNv4   4.5 bits, lossy : the same codes with a UE4M3 scale byte for 16 weights = NVIDIA's NVFP4, for mma.sync mxf4nvf4 (sm_120 only); no unpacking at all, but the activation must be split into E2M1 digits too
// In: bytes laid out by engine/formats.py (row order for row_dot, warp order for formats_gemv.cu). Out: int8x4 in one register, value = int8 * SCALE * row size.
// Sources: PTX ISA (prmt, mma.sync, ue4m3), engine/codebook.py. No third-party code.
#pragma once
__device__ __forceinline__ unsigned negate_bytes(unsigned v, unsigned b01) { return (v ^ (b01 * 255u)) + b01; }     // b01: 1 in every byte to negate. A byte that is 0 must not be marked (carry): the converters guarantee it
struct HotI8 {
    static constexpr float SCALE = 1.f / 36.f; struct Aux {};
    template<int M> __device__ __forceinline__ static void row_dot(const unsigned char* row, const float* x, int stride, int n, const Aux&, float* acc) {
        const unsigned* w = reinterpret_cast<const unsigned*>(row);
        for (int q = 0; q * 4 < n; q++) { const unsigned v = w[q];
            #pragma unroll
            for (int k = 0; k < 4; k++) { const float f = (float)(signed char)(v >> (8 * k));
                #pragma unroll
                for (int m = 0; m < M; m++) acc[m] += f * x[m * stride + 4 * q + k]; } }
    }
};
struct HotW16 {
    static constexpr float SCALE = 1.f / 36.f; struct Aux { const unsigned* base; };                                 // the 1,024 x int8x4 table of trellis_hyb.cuh
    // c (low 16 bits): bits 0..9 table number, 10..13 signs (never set for a value 0), 14..15 rotation. Upper bits anything.
    __device__ __forceinline__ static unsigned dec(unsigned c, const Aux& a) {
        const unsigned g = a.base[c & 1023u], s = (c >> 11) & 24u, v = __funnelshift_r(g, g, s), b = (((c >> 10) & 15u) * 0x00204081u) & 0x01010101u; return negate_bytes(v, b);
    }
    template<int M> __device__ __forceinline__ static void row_dot(const unsigned char* row, const float* x, int stride, int n, const Aux& a, float* acc) {
        const unsigned short* w = reinterpret_cast<const unsigned short*>(row);
        for (int q = 0; q * 4 < n; q++) { const unsigned v = dec(w[q], a);
            #pragma unroll
            for (int k = 0; k < 4; k++) { const float f = (float)(signed char)(v >> (8 * k));
                #pragma unroll
                for (int m = 0; m < M; m++) acc[m] += f * x[m * stride + 4 * q + k]; } }
    }
};
struct HotFp4 {
    static constexpr float SCALE = 1.f; struct Aux {};
    // c (low 16 bits): 4 E2M1 codes, code 8 (minus zero) must not occur; s = 1..10. Result = 2 * value * s
    __device__ __forceinline__ static unsigned dec(unsigned c, unsigned s) {
        const unsigned v = __byte_perm(0x03020100u, 0x0C080604u, c & 0x7777u) * s, b = __byte_perm(0x00000100u, 0u, (c >> 3) & 0x1111u); return negate_bytes(v, b);
    }
    // row = codes of 16 weights (8 bytes) for n / 16 blocks, then one scale nibble per block
    template<int M> __device__ __forceinline__ static void row_dot(const unsigned char* row, const float* x, int stride, int n, const Aux&, float* acc) {
        const unsigned short* w = reinterpret_cast<const unsigned short*>(row); const unsigned char* sc = row + n / 2;
        for (int q = 0; q * 4 < n; q++) { const int blk = q >> 2; const unsigned v = dec(w[q], (sc[blk >> 1] >> (4 * (blk & 1))) & 15u);
            #pragma unroll
            for (int k = 0; k < 4; k++) { const float f = (float)(signed char)(v >> (8 * k));
                #pragma unroll
                for (int m = 0; m < M; m++) acc[m] += f * x[m * stride + 4 * q + k]; } }
    }
};
