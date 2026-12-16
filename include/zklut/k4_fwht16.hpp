#pragma once
// ZKLUT-Frontier: Exact 8x Sign-Twisted FWHT16 K(4) LUT, Batch-Commuting Fold &
// Stage-Collapsed Signed Weighted Histogram over KoalaBear F_p / F_{p^4}.
// Zero external dependencies; AVX-512F single-ZMM FWHT16 + scalar fallback with 0 mod-p drift.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "koalabear.hpp"

namespace zklut {

// Exact 8 Nordstrom-Robinson / Kerdock K(4) bent coset masks (matches Lean ZKLUT.T1.kMask)
inline constexpr uint16_t kK4Masks[8] = {
    0x0000u, 0x6AC0u, 0xC6A0u, 0x24E8u,
    0x7228u, 0xB848u, 0x1E88u, 0x5C60u,
};

// Scalar exact 16-point FWHT modulo KoalaBear P (4 butterfly stages, 0 multiplications)
inline void fwht16_fp_scalar(const uint32_t in[16], uint32_t out[16]) noexcept {
    uint32_t a[16];
    for (int i = 0; i < 16; ++i) a[i] = in[i];
    for (int h = 1; h < 16; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < 16; i += step) {
            for (int j = 0; j < h; ++j) {
                uint32_t u = a[i + j];
                uint32_t v = a[i + j + h];
                a[i + j] = fp_add(u, v);
                a[i + j + h] = fp_sub(u, v);
            }
        }
    }
    for (int i = 0; i < 16; ++i) out[i] = a[i];
}

// Single-ZMM AVX-512F 16-point FWHT modulo KoalaBear P (all 16 lanes in 1 register, 0 memory traffic!)
#if ZKLUT_HAS_AVX512
inline __m512i fwht16_fp_zmm(__m512i v) noexcept {
    // Stage 1 (h=1): pair swap (0<->1, 2<->3, ...); mask 0xAAAA selects odd lanes for subtraction
    {
        __m512i sw = _mm512_shuffle_epi32(v, _MM_PERM_CDAB);  // 0xB1: swap adjacent pairs
        __m512i add = kb_add_zmm(v, sw);
        __m512i sub = kb_sub_zmm(sw, v);
        v = _mm512_mask_blend_epi32(static_cast<__mmask16>(0xAAAAu), add, sub);
    }
    // Stage 2 (h=2): swap pairs of 2 (0,1 <-> 2,3); mask 0xCCCC selects upper pair of each 4
    {
        __m512i sw = _mm512_shuffle_epi32(v, _MM_PERM_BADC);  // 0x4E: swap low/high 64-bit halves
        __m512i add = kb_add_zmm(v, sw);
        __m512i sub = kb_sub_zmm(sw, v);
        v = _mm512_mask_blend_epi32(static_cast<__mmask16>(0xCCCCu), add, sub);
    }
    // Stage 3 (h=4): swap 128-bit lanes (0..3 <-> 4..7, 8..11 <-> 12..15); mask 0xF0F0
    {
        __m512i sw = _mm512_shuffle_i32x4(v, v, _MM_PERM_CDAB);  // 0xB1
        __m512i add = kb_add_zmm(v, sw);
        __m512i sub = kb_sub_zmm(sw, v);
        v = _mm512_mask_blend_epi32(static_cast<__mmask16>(0xF0F0u), add, sub);
    }
    // Stage 4 (h=8): swap 256-bit halves (0..7 <-> 8..15); mask 0xFF00
    {
        __m512i sw = _mm512_shuffle_i32x4(v, v, _MM_PERM_BADC);  // 0x4E
        __m512i add = kb_add_zmm(v, sw);
        __m512i sub = kb_sub_zmm(sw, v);
        v = _mm512_mask_blend_epi32(static_cast<__mmask16>(0xFF00u), add, sub);
    }
    return v;
}
#endif

// Exact 256-entry KoalaBear F_p K(4) LUT [T_0..127, -T_0..127] via 8x sign-twisted FWHT16
inline void k4_lut256_fp_scalar(const uint32_t x16[16], uint32_t out256[256]) noexcept {
    uint32_t twisted[16];
    for (int r = 0; r < 8; ++r) {
        uint16_t mask = kK4Masks[r];
        for (int j = 0; j < 16; ++j) {
            twisted[j] = ((mask >> j) & 1u) ? fp_neg(x16[j]) : x16[j];
        }
        fwht16_fp_scalar(twisted, out256 + r * 16);
    }
    for (int k = 0; k < 128; ++k) {
        out256[128 + k] = fp_neg(out256[k]);
    }
}

inline void k4_lut256_fp(const uint32_t x16[16], uint32_t out256[256]) noexcept {
#if ZKLUT_HAS_AVX512
    __m512i vx = _mm512_loadu_si512(reinterpret_cast<const void*>(x16));
    __m512i vnegx = kb_neg_zmm(vx);
    for (int r = 0; r < 8; ++r) {
        __mmask16 m = static_cast<__mmask16>(kK4Masks[r]);
        __m512i tw = _mm512_mask_blend_epi32(m, vx, vnegx);
        __m512i w = fwht16_fp_zmm(tw);
        __m512i wn = kb_neg_zmm(w);
        _mm512_storeu_si512(reinterpret_cast<void*>(out256 + r * 16), w);
        _mm512_storeu_si512(reinterpret_cast<void*>(out256 + 128 + r * 16), wn);
    }
#else
    k4_lut256_fp_scalar(x16, out256);
#endif
}

// Exact 256-entry F_{p^4} K(4) LUT (4 independent KoalaBear lanes via AVX-512 single-ZMM FWHT16!)
inline void k4_lut256_fp4(const Fp4 x16[16], Fp4 out256[256]) noexcept {
    alignas(64) uint32_t lane_in[4][16];
    alignas(64) uint32_t lane_out[4][256];
    for (int j = 0; j < 16; ++j) {
        lane_in[0][j] = x16[j].c[0];
        lane_in[1][j] = x16[j].c[1];
        lane_in[2][j] = x16[j].c[2];
        lane_in[3][j] = x16[j].c[3];
    }
    for (int d = 0; d < 4; ++d) {
        k4_lut256_fp(lane_in[d], lane_out[d]);
    }
    for (int k = 0; k < 256; ++k) {
        out256[k] = Fp4{{lane_out[0][k], lane_out[1][k], lane_out[2][k], lane_out[3][k]}};
    }
}

// Batch-Commuting 8x FWHT16: collapse B tokens into ONE O(G) pass (Lean T1.batch_commuting_k4_fwht16_mod_koalaBear)
// x_batch: [B, 16*G] canonical KoalaBear F_p values
// eq_t: [B] Fp4 batch sumcheck weights
// luts_out: [G * 256] Fp4 output LUTs
inline void batch_commuting_k4_lut_fp4(
    const uint32_t* x_batch,
    size_t B,
    size_t G,
    const Fp4* eq_t,
    Fp4* luts_out
) {
    const size_t K = G * 16;
    std::vector<Fp4> folded(K, Fp4::zero());
    for (size_t t = 0; t < B; ++t) {
        const uint32_t* xt = x_batch + t * K;
        const Fp4 wt = eq_t[t];
        for (size_t k = 0; k < K; ++k) {
            uint32_t xk = xt[k];
            if (xk != 0u) {
                folded[k] = folded[k] + wt.mul_fp(xk);
            }
        }
    }
    for (size_t g = 0; g < G; ++g) {
        k4_lut256_fp4(folded.data() + g * 16, luts_out + g * 256);
    }
}

// Stage-Collapsed Signed Weighted Histogram (Lean T2.stage_collapsed_histogram_identity):
// codes_u8: [M, G, S] row-major uint8 in [0..255]
// eq_i: [M] Fp4 row eq weights
// gammas_fp: [S] KoalaBear stage weights
// row_group_scales_fp: optional [M * (G / group_blocks)] KoalaBear scales (nullptr => all 1s)
// hist_out: [G * 256] Fp4 stage-collapsed histogram
inline void build_stage_collapsed_histogram_fp4(
    const uint8_t* codes_u8,
    size_t M,
    size_t G,
    size_t S,
    const Fp4* eq_i,
    const uint32_t* gammas_fp,
    const uint32_t* row_group_scales_fp,
    size_t group_blocks,
    Fp4* hist_out
) {
    std::fill(hist_out, hist_out + G * 256, Fp4::zero());
    const size_t n_grp = (group_blocks > 0) ? (G / group_blocks) : 0;
    for (size_t i = 0; i < M; ++i) {
        const Fp4 wi = eq_i[i];
        const uint8_t* row_codes = codes_u8 + i * G * S;
        for (size_t g = 0; g < G; ++g) {
            Fp4 w_ig = wi;
            if (row_group_scales_fp != nullptr && n_grp > 0) {
                uint32_t sc = row_group_scales_fp[i * n_grp + (g / group_blocks)];
                w_ig = w_ig.mul_fp(sc);
            }
            Fp4* hist_g = hist_out + g * 256;
            const uint8_t* cg = row_codes + g * S;
            for (size_t s = 0; s < S; ++s) {
                uint8_t c = cg[s];
                hist_g[c] = hist_g[c] + w_ig.mul_fp(gammas_fp[s]);
            }
        }
    }
}

}  // namespace zklut
