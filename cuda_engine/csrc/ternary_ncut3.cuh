// ternary_ncut3.cuh : 3-level output tables of .ncut3 files. weight = (trit - 1) * c * row size; c = 1.2240 (Lloyd-Max level) is folded into the row size by formats.py, so a weight only adds, subtracts or does nothing.
// In: 5 trits a byte, re-packed per row (formats.py tern_rows / tern_warp): byte = ceil(v * 256 / 243), v = 81 d0 + 27 d1 + 9 d2 + 3 d3 + d4, d in {0,1,2}. Same size as the file's plain base 3, but the digits come out
//     from the top with multiplications only: b * 3 -> digit in bits 8,9, rest in bits 0..7. (Public idea: ternary packing of llama.cpp TQ1_0, MIT; written here from the arithmetic, no code taken.)
// Two decoders of 4 bytes -> 20 int8 weights, both exact: by 256-entry table (nibble per trit, shared memory) and computed. Column order inside the 20 weights differs, see DIGIT ORDER.
#pragma once
struct Tern {
    static constexpr float SCALE = 1.f;
    struct Aux { const unsigned* lut; };                                    // 256 entries: nibbles 0..3 = d0..d3, nibbles 4..7 = d4 repeated; only the table decoder reads it
    __device__ __forceinline__ static unsigned lut_entry(unsigned b) { unsigned e = 0, d = 0; for (int i = 0; i < 5; i++) { b *= 3; d = b >> 8; b &= 255; e |= d << (4 * i); } return e | d * 0x11100000u; }
    // DIGIT ORDER computed: register r holds digit r of the four bytes (weight 4 r + i <- byte i)
    __device__ __forceinline__ static void dec_calc(unsigned w, unsigned r[5]) {
        unsigned a = w & 0x00FF00FFu, b = (w >> 8) & 0x00FF00FFu;
        #pragma unroll
        for (int k = 0; k < 5; k++) { a *= 3; b *= 3; const unsigned d = ((a >> 8) & 0x00030003u) | (b & 0x03000300u); r[k] = (d + 0x7F7F7F7Fu) ^ 0x80808080u; a &= 0x00FF00FFu; b &= 0x00FF00FFu; }
    }
    // DIGIT ORDER table: register r < 4 holds digits 0..3 of byte r; register 4 holds digit 4 of the four bytes
    __device__ __forceinline__ static void dec_lut(unsigned w, const Aux& x, unsigned r[5]) {
        const unsigned e0 = x.lut[w & 255], e1 = x.lut[(w >> 8) & 255], e2 = x.lut[(w >> 16) & 255], e3 = x.lut[w >> 24], T = 0x000100FFu;       // byte 0: -1, byte 1: 0, byte 2: +1
        r[0] = __byte_perm(T, 0, e0 & 0x7777u); r[1] = __byte_perm(T, 0, e1 & 0x7777u); r[2] = __byte_perm(T, 0, e2 & 0x7777u); r[3] = __byte_perm(T, 0, e3 & 0x7777u);
        const unsigned h = (e0 & 0x000F0000u) | (e1 & 0x00F00000u) | (e2 & 0x0F000000u) | (e3 & 0xF0000000u); r[4] = __byte_perm(T, 0, (h >> 16) & 0x7777u);
    }
    // common whole-row form: row = 4 ceil(n / 20) bytes in computed digit order; x beyond n up to the next multiple of 20 must be 0. Adds and subtracts only, no multiplication by a weight.
    template<int M> __device__ __forceinline__ static void row_dot(const unsigned char* row, const float* x, int stride, int n, const Aux&, float* acc) {
        const unsigned* w = reinterpret_cast<const unsigned*>(row);
        for (int q = 0; q * 20 < n; q++) {
            unsigned r[5]; dec_calc(w[q], r);
            #pragma unroll
            for (int k = 0; k < 20; k++) {
                const int v = (signed char)(r[k >> 2] >> (8 * (k & 3)));
                #pragma unroll
                for (int m = 0; m < M; m++) { const float z = x[m * stride + 20 * q + k]; acc[m] += v == 0 ? 0.f : v < 0 ? -z : z; }
            }
        }
    }
};
