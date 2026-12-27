// bitstream.cuh : reads the bits of one trellis tile (18 R bytes = 144 steps of R bits, R = 4..8, most significant bit first, tail-biting).
// In:  tile = the 18 R bytes as they are in the weights file, 2-byte aligned.
// Out: window<t>-style access: top(t) has the 16-bit window of step t in its TOP 16 bits; the low 16 bits are later stream bits (garbage: mask them once).
// The stream kept in registers is [last 16 bits of the tile][the tile], so step t starts at bit R (t + 1) and needs no special case for the first steps.
// Sources: our own analysis of the file (docs/DESIGN.md, ../../trellis.py); PTX ISA shf (funnel shift).
#pragma once
template<int R> struct TileBits {
    static_assert(R >= 4 && R <= 8, "rate");
    static constexpr int H = 9 * R + 1, N = (H + 1) / 2 + 1;               // 16-bit pieces with the 16 repeated ones in front; 32-bit words, one spare so top() may read w[i + 1]
    unsigned w[N];
    __device__ __forceinline__ static unsigned be16(const unsigned short* p) { unsigned v = *p; return ((v & 255) << 8) | (v >> 8); }
    __device__ __forceinline__ explicit TileBits(const unsigned short* tile) {
        #pragma unroll
        for (int i = 0; i < N; i++) {
            const int a = 2 * i - 1, b = 2 * i;                             // pieces of the file in this word
            const unsigned hi = a < 0 ? be16(tile + 9 * R - 1) : a < 9 * R ? be16(tile + a) : 0u, lo = b < 9 * R ? be16(tile + b) : 0u; w[i] = (hi << 16) | lo;
        }
    }
    __device__ __forceinline__ unsigned top(int t) const { const int b = R * (t + 1), i = b >> 5, s = b & 31; return s ? (w[i] << s) | (w[i + 1] >> (32 - s)) : w[i]; }
};
