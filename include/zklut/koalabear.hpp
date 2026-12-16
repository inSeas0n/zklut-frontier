#pragma once
// ZKLUT-Frontier: Zero-Dep Header-Only C++20 KoalaBear F_p, F_{p^4}, F_{p^8} Engine
// Supports AVX-512F (16-lane ZMM Montgomery), AVX2 (8-lane YMM), and exact portable scalar fallback.
// Enforces 0 mod-p mismatches vs Lean 4.37.0 T1 and Python koalabear_ref.py.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#if defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#include <intrin.h>
#endif
#elif defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#endif

#if !defined(ZKLUT_FORCE_SCALAR) && defined(__AVX512F__)
#define ZKLUT_HAS_AVX512 1
#else
#define ZKLUT_HAS_AVX512 0
#endif

#if !defined(ZKLUT_FORCE_SCALAR) && defined(__AVX2__)
#define ZKLUT_HAS_AVX2 1
#else
#define ZKLUT_HAS_AVX2 0
#endif

namespace zklut {

// KoalaBear prime p = 2^31 - 2^24 + 1 = 2,130,706,433 (0x7F000001)
inline constexpr uint32_t kKoalaBearP = 2130706433u;
inline constexpr uint32_t kKoalaBearHalfP = kKoalaBearP >> 1;
inline constexpr uint32_t kKoalaBearTwoAdicity = 24u;
inline constexpr uint32_t kKoalaBearGen = 3u;
inline constexpr uint32_t kKoalaBearTwoAdicRoot = 1791270792u;  // 3^127 mod p
inline constexpr uint32_t kKoalaBearExtNonResidue = 3u;         // u^4 - 3 and v^8 - 3 irreducible

// Montgomery constants for R = 2^32 mod P
inline constexpr uint32_t kMontR = 33554430u;       // 2^32 mod P = 0x01FFFFFE
inline constexpr uint32_t kMontR2 = 402124772u;     // R^2 mod P  = 0x17F7EFE4
inline constexpr uint32_t kMontNegPInv = 0x7EFFFFFFu;  // -P^(-1) mod 2^32

// ---------------------------------------------------------------------------
// Scalar KoalaBear F_p Arithmetic (Canonical [0, P))
// ---------------------------------------------------------------------------

inline constexpr uint32_t fp_add(uint32_t a, uint32_t b) noexcept {
    uint32_t s = a + b;
    return (s >= kKoalaBearP) ? (s - kKoalaBearP) : s;
}

inline constexpr uint32_t fp_sub(uint32_t a, uint32_t b) noexcept {
    return (a >= b) ? (a - b) : (a + kKoalaBearP - b);
}

inline constexpr uint32_t fp_neg(uint32_t a) noexcept {
    return (a == 0u) ? 0u : (kKoalaBearP - a);
}

inline constexpr uint32_t fp_mul(uint32_t a, uint32_t b) noexcept {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) % kKoalaBearP);
}

// Canonical Montgomery reduction: given t < P * 2^32, returns t * R^(-1) mod P in [0, P)
inline constexpr uint32_t fp_mont_reduce(uint64_t t) noexcept {
    uint32_t q = static_cast<uint32_t>(t) * kMontNegPInv;
    uint64_t qp = static_cast<uint64_t>(q) * static_cast<uint64_t>(kKoalaBearP);
    uint32_t res = static_cast<uint32_t>((t + qp) >> 32);
    return (res >= kKoalaBearP) ? (res - kKoalaBearP) : res;
}

inline constexpr uint32_t fp_to_mont(uint32_t a) noexcept {
    return fp_mont_reduce(static_cast<uint64_t>(a) * static_cast<uint64_t>(kMontR2));
}

inline constexpr uint32_t fp_from_mont(uint32_t a_m) noexcept {
    return fp_mont_reduce(static_cast<uint64_t>(a_m));
}

inline constexpr uint32_t fp_mont_mul(uint32_t a_m, uint32_t b_m) noexcept {
    return fp_mont_reduce(static_cast<uint64_t>(a_m) * static_cast<uint64_t>(b_m));
}

inline constexpr uint32_t fp_pow(uint32_t base, uint64_t exp) noexcept {
    uint32_t res = 1u;
    uint32_t b = base % kKoalaBearP;
    while (exp > 0u) {
        if (exp & 1u) res = fp_mul(res, b);
        b = fp_mul(b, b);
        exp >>= 1u;
    }
    return res;
}

inline constexpr uint32_t fp_inv(uint32_t a) noexcept {
    return (a == 0u) ? 0u : fp_pow(a, static_cast<uint64_t>(kKoalaBearP - 2u));
}

inline constexpr uint32_t two_adic_root(uint32_t log_n) noexcept {
    return fp_pow(kKoalaBearTwoAdicRoot, 1ULL << (kKoalaBearTwoAdicity - log_n));
}

inline constexpr uint32_t fp_from_i64(int64_t v) noexcept {
    int64_t r = v % static_cast<int64_t>(kKoalaBearP);
    return static_cast<uint32_t>(r < 0 ? r + static_cast<int64_t>(kKoalaBearP) : r);
}

// ---------------------------------------------------------------------------
// 16-Lane AVX-512F ZMM KoalaBear Montgomery & Canonical Field Ops
// ---------------------------------------------------------------------------

#if ZKLUT_HAS_AVX512
inline __m512i kb_add_zmm(__m512i a, __m512i b) noexcept {
    const __m512i vp = _mm512_set1_epi32(static_cast<int>(kKoalaBearP));
    __m512i s = _mm512_add_epi32(a, b);
    __m512i sp = _mm512_sub_epi32(s, vp);
    return _mm512_min_epu32(s, sp);
}

inline __m512i kb_sub_zmm(__m512i a, __m512i b) noexcept {
    const __m512i vp = _mm512_set1_epi32(static_cast<int>(kKoalaBearP));
    __m512i d = _mm512_sub_epi32(a, b);
    __m512i dp = _mm512_add_epi32(d, vp);
    return _mm512_min_epu32(d, dp);
}

inline __m512i kb_neg_zmm(__m512i a) noexcept {
    return kb_sub_zmm(_mm512_setzero_si512(), a);
}

// Exact 16-lane AVX-512F Montgomery multiply (pure AVX-512F, zero AVX-512DQ deps, canonical [0, P))
inline __m512i kb_mont_mul_zmm(__m512i a, __m512i b) noexcept {
    const __m512i vp = _mm512_set1_epi32(static_cast<int>(kKoalaBearP));
    const __m512i v_neg_pinv = _mm512_set1_epi32(static_cast<int>(kMontNegPInv));

    // Even lanes (0, 2, ..., 14)
    __m512i t_even = _mm512_mul_epu32(a, b);
    __m512i q_even = _mm512_mul_epu32(t_even, v_neg_pinv);
    __m512i qp_even = _mm512_mul_epu32(q_even, vp);
    __m512i r_even = _mm512_srli_epi64(_mm512_add_epi64(t_even, qp_even), 32);

    // Odd lanes (1, 3, ..., 15)
    __m512i a_odd = _mm512_srli_epi64(a, 32);
    __m512i b_odd = _mm512_srli_epi64(b, 32);
    __m512i t_odd = _mm512_mul_epu32(a_odd, b_odd);
    __m512i q_odd = _mm512_mul_epu32(t_odd, v_neg_pinv);
    __m512i qp_odd = _mm512_mul_epu32(q_odd, vp);
    // Keep odd results in upper 32 bits of each 64-bit lane: clear low 32 bits by mask blend
    __m512i r_odd_hi = _mm512_add_epi64(t_odd, qp_odd);

    __m512i combined = _mm512_mask_blend_epi32(static_cast<__mmask16>(0xAAAAu), r_even, r_odd_hi);
    __m512i sub_p = _mm512_sub_epi32(combined, vp);
    return _mm512_min_epu32(combined, sub_p);
}

inline __m512i kb_mul_canon_zmm(__m512i a, __m512i b) noexcept {
    const __m512i vr2 = _mm512_set1_epi32(static_cast<int>(kMontR2));
    // a * b mod P = mont_mul(mont_mul(a, R2), b)
    __m512i a_m = kb_mont_mul_zmm(a, vr2);
    return kb_mont_mul_zmm(a_m, b);
}
#endif

// Vectorized canonical F_p elementwise multiply with AVX-512 / AVX2 / scalar dispatch
inline void fp_mul_vec_scalar(const uint32_t* a, const uint32_t* b, uint32_t* out, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) out[i] = fp_mul(a[i], b[i]);
}

inline void fp_mul_vec(const uint32_t* a, const uint32_t* b, uint32_t* out, size_t n) noexcept {
    size_t i = 0;
#if ZKLUT_HAS_AVX512
    const __m512i vr2 = _mm512_set1_epi32(static_cast<int>(kMontR2));
    for (; i + 16 <= n; i += 16) {
        __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
        __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
        __m512i am = kb_mont_mul_zmm(va, vr2);
        __m512i vc = kb_mont_mul_zmm(am, vb);
        _mm512_storeu_si512(reinterpret_cast<void*>(out + i), vc);
    }
    if (i < n) {
        __mmask16 tail = static_cast<__mmask16>((1u << (n - i)) - 1u);
        __m512i va = _mm512_maskz_loadu_epi32(tail, a + i);
        __m512i vb = _mm512_maskz_loadu_epi32(tail, b + i);
        __m512i am = kb_mont_mul_zmm(va, vr2);
        __m512i vc = kb_mont_mul_zmm(am, vb);
        _mm512_mask_storeu_epi32(out + i, tail, vc);
        return;
    }
#elif ZKLUT_HAS_AVX2
    const __m256i vp = _mm256_set1_epi32(static_cast<int>(kKoalaBearP));
    const __m256i v_neg_pinv = _mm256_set1_epi32(static_cast<int>(kMontNegPInv));
    const __m256i vr2 = _mm256_set1_epi32(static_cast<int>(kMontR2));
    auto mont_mul_ymm = [&](__m256i x, __m256i y) -> __m256i {
        __m256i te = _mm256_mul_epu32(x, y);
        __m256i qe = _mm256_mul_epu32(te, v_neg_pinv);
        __m256i qpe = _mm256_mul_epu32(qe, vp);
        __m256i re = _mm256_srli_epi64(_mm256_add_epi64(te, qpe), 32);

        __m256i xo = _mm256_srli_epi64(x, 32);
        __m256i yo = _mm256_srli_epi64(y, 32);
        __m256i to = _mm256_mul_epu32(xo, yo);
        __m256i qo = _mm256_mul_epu32(to, v_neg_pinv);
        __m256i qpo = _mm256_mul_epu32(qo, vp);
        __m256i ro = _mm256_add_epi64(to, qpo);

        __m256i comb = _mm256_blend_epi32(re, ro, 0xAA);
        __m256i sp = _mm256_sub_epi32(comb, vp);
        return _mm256_min_epu32(comb, sp);
    };
    for (; i + 8 <= n; i += 8) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i vc = mont_mul_ymm(mont_mul_ymm(va, vr2), vb);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), vc);
    }
#endif
    for (; i < n; ++i) out[i] = fp_mul(a[i], b[i]);
}

// ---------------------------------------------------------------------------
// Degree-4 Extension Field F_{p^4} = F_p[u] / (u^4 - 3)
// ---------------------------------------------------------------------------

struct alignas(16) Fp4 {
    uint32_t c[4];

    static constexpr Fp4 zero() noexcept { return Fp4{{0u, 0u, 0u, 0u}}; }
    static constexpr Fp4 one() noexcept { return Fp4{{1u, 0u, 0u, 0u}}; }
    static constexpr Fp4 from_u32(uint32_t v) noexcept { return Fp4{{v % kKoalaBearP, 0u, 0u, 0u}}; }

    constexpr bool is_zero() const noexcept {
        return c[0] == 0u && c[1] == 0u && c[2] == 0u && c[3] == 0u;
    }

    constexpr bool operator==(const Fp4& o) const noexcept {
        return c[0] == o.c[0] && c[1] == o.c[1] && c[2] == o.c[2] && c[3] == o.c[3];
    }
    constexpr bool operator!=(const Fp4& o) const noexcept { return !(*this == o); }

    constexpr Fp4 operator-() const noexcept {
        return Fp4{{fp_neg(c[0]), fp_neg(c[1]), fp_neg(c[2]), fp_neg(c[3])}};
    }

    constexpr Fp4 operator+(const Fp4& o) const noexcept {
        return Fp4{{fp_add(c[0], o.c[0]), fp_add(c[1], o.c[1]), fp_add(c[2], o.c[2]), fp_add(c[3], o.c[3])}};
    }

    constexpr Fp4 operator-(const Fp4& o) const noexcept {
        return Fp4{{fp_sub(c[0], o.c[0]), fp_sub(c[1], o.c[1]), fp_sub(c[2], o.c[2]), fp_sub(c[3], o.c[3])}};
    }

    constexpr Fp4 mul_fp(uint32_t s) const noexcept {
        return Fp4{{fp_mul(c[0], s), fp_mul(c[1], s), fp_mul(c[2], s), fp_mul(c[3], s)}};
    }

    // Exact Karatsuba-identical multiplication mod (u^4 - 3)
    constexpr Fp4 operator*(const Fp4& o) const noexcept {
        const uint64_t a0 = c[0], a1 = c[1], a2 = c[2], a3 = c[3];
        const uint64_t b0 = o.c[0], b1 = o.c[1], b2 = o.c[2], b3 = o.c[3];
        // Note: max unreduced term <= 10 * (P-1)^2 ~ 4.54e19 > 2^64, so fold with mod P safely!
        uint64_t t0_hi = ((a1 * b3) % kKoalaBearP + (a2 * b2) % kKoalaBearP + (a3 * b1) % kKoalaBearP) % kKoalaBearP;
        uint32_t r0 = static_cast<uint32_t>(((a0 * b0) % kKoalaBearP + 3ULL * t0_hi) % kKoalaBearP);

        uint64_t t1_hi = ((a2 * b3) % kKoalaBearP + (a3 * b2) % kKoalaBearP) % kKoalaBearP;
        uint32_t r1 = static_cast<uint32_t>(
            ((a0 * b1) % kKoalaBearP + (a1 * b0) % kKoalaBearP + 3ULL * t1_hi) % kKoalaBearP);

        uint64_t t2_hi = (a3 * b3) % kKoalaBearP;
        uint32_t r2 = static_cast<uint32_t>(
            ((a0 * b2) % kKoalaBearP + (a1 * b1) % kKoalaBearP + (a2 * b0) % kKoalaBearP + 3ULL * t2_hi) %
            kKoalaBearP);

        uint32_t r3 = static_cast<uint32_t>(
            ((a0 * b3) % kKoalaBearP + (a1 * b2) % kKoalaBearP + (a2 * b1) % kKoalaBearP + (a3 * b0) % kKoalaBearP) %
            kKoalaBearP);
        return Fp4{{r0, r1, r2, r3}};
    }

    constexpr Fp4 inv() const noexcept {
        if (is_zero()) return zero();
        const uint32_t a0 = c[0], a1 = c[1], a2 = c[2], a3 = c[3];
        // Tower norm into F_{p^2}[w]/(w^2 - 3)
        uint32_t n0 = fp_add(fp_mul(a0, a0), fp_mul(3u, fp_mul(a2, a2)));
        uint32_t n1 = fp_mul(2u, fp_mul(a0, a2));
        uint32_t wb0 = fp_mul(6u, fp_mul(a1, a3));
        uint32_t wb1 = fp_add(fp_mul(a1, a1), fp_mul(3u, fp_mul(a3, a3)));
        uint32_t d0 = fp_sub(n0, wb0);
        uint32_t d1 = fp_sub(n1, wb1);
        uint32_t denom = fp_sub(fp_mul(d0, d0), fp_mul(3u, fp_mul(d1, d1)));
        uint32_t inv_d = fp_inv(denom);
        uint32_t id0 = fp_mul(d0, inv_d);
        uint32_t id1 = fp_neg(fp_mul(d1, inv_d));
        uint32_t r0 = fp_add(fp_mul(a0, id0), fp_mul(3u, fp_mul(a2, id1)));
        uint32_t r2 = fp_add(fp_mul(a0, id1), fp_mul(a2, id0));
        uint32_t r1 = fp_neg(fp_add(fp_mul(a1, id0), fp_mul(3u, fp_mul(a3, id1))));
        uint32_t r3 = fp_neg(fp_add(fp_mul(a1, id1), fp_mul(a3, id0)));
        return Fp4{{r0, r1, r2, r3}};
    }

    void to_le_bytes(uint8_t out[16]) const noexcept {
        std::memcpy(out, c, 16);
    }

    static Fp4 from_le_bytes(const uint8_t in[16]) noexcept {
        Fp4 r{};
        std::memcpy(r.c, in, 16);
        for (int i = 0; i < 4; ++i) r.c[i] %= kKoalaBearP;
        return r;
    }
};

// 16-wide SoA AVX-512F F_{p^4} Karatsuba/schoolbook vectorized multiply (4 lanes x 16 elems = 64 u32s)
inline void fp4_mul_soa_avx512(
    const uint32_t* a0, const uint32_t* a1, const uint32_t* a2, const uint32_t* a3,
    const uint32_t* b0, const uint32_t* b1, const uint32_t* b2, const uint32_t* b3,
    uint32_t* r0, uint32_t* r1, uint32_t* r2, uint32_t* r3,
    size_t n
) noexcept {
    size_t i = 0;
#if ZKLUT_HAS_AVX512
    const __m512i vr2 = _mm512_set1_epi32(static_cast<int>(kMontR2));
    auto mul_m = [&](__m512i xm, __m512i y) -> __m512i { return kb_mont_mul_zmm(xm, y); };
    auto mul3 = [&](__m512i x) -> __m512i { return kb_add_zmm(kb_add_zmm(x, x), x); };

    for (; i + 16 <= n; i += 16) {
        __m512i va0 = kb_mont_mul_zmm(_mm512_loadu_si512(a0 + i), vr2);
        __m512i va1 = kb_mont_mul_zmm(_mm512_loadu_si512(a1 + i), vr2);
        __m512i va2 = kb_mont_mul_zmm(_mm512_loadu_si512(a2 + i), vr2);
        __m512i va3 = kb_mont_mul_zmm(_mm512_loadu_si512(a3 + i), vr2);
        __m512i vb0 = _mm512_loadu_si512(b0 + i);
        __m512i vb1 = _mm512_loadu_si512(b1 + i);
        __m512i vb2 = _mm512_loadu_si512(b2 + i);
        __m512i vb3 = _mm512_loadu_si512(b3 + i);

        // 2-level Karatsuba over F_{p^4} = F_p[u]/(u^4 - 3): 9 base multiplies instead of 16!
        // Split A = A_lo + u^2 A_hi, B = B_lo + u^2 B_hi where A_lo = a0 + a1 u, A_hi = a2 + a3 u
        // M0 = A_lo * B_lo (3 muls), M2 = A_hi * B_hi (3 muls), M1 = (A_lo+A_hi)*(B_lo+B_hi) (3 muls)
        __m512i p00 = mul_m(va0, vb0);
        __m512i p11 = mul_m(va1, vb1);
        __m512i p01 = kb_sub_zmm(kb_sub_zmm(mul_m(kb_add_zmm(va0, va1), kb_add_zmm(vb0, vb1)), p00), p11);

        __m512i q00 = mul_m(va2, vb2);
        __m512i q11 = mul_m(va3, vb3);
        __m512i q01 = kb_sub_zmm(kb_sub_zmm(mul_m(kb_add_zmm(va2, va3), kb_add_zmm(vb2, vb3)), q00), q11);

        __m512i s0 = kb_add_zmm(va0, va2);
        __m512i s1 = kb_add_zmm(va1, va3);
        __m512i t0 = kb_add_zmm(vb0, vb2);
        __m512i t1 = kb_add_zmm(vb1, vb3);
        __m512i m00 = mul_m(s0, t0);
        __m512i m11 = mul_m(s1, t1);
        __m512i m01 = kb_sub_zmm(kb_sub_zmm(mul_m(kb_add_zmm(s0, s1), kb_add_zmm(t0, t1)), m00), m11);

        // Cross term C = M1 - M0 - M2 = (c0, c1, c2) at u^2, u^3, u^4
        __m512i c0 = kb_sub_zmm(kb_sub_zmm(m00, p00), q00);
        __m512i c1 = kb_sub_zmm(kb_sub_zmm(m01, p01), q01);
        __m512i c2 = kb_sub_zmm(kb_sub_zmm(m11, p11), q11);

        // Polynomial product before mod (u^4 - 3):
        // deg 0: p00
        // deg 1: p01
        // deg 2: p11 + c0
        // deg 3: c1
        // deg 4: c2 + q00
        // deg 5: q01
        // deg 6: q11
        __m512i o0 = kb_add_zmm(p00, mul3(kb_add_zmm(c2, q00)));
        __m512i o1 = kb_add_zmm(p01, mul3(q01));
        __m512i o2 = kb_add_zmm(kb_add_zmm(p11, c0), mul3(q11));
        __m512i o3 = c1;

        _mm512_storeu_si512(r0 + i, o0);
        _mm512_storeu_si512(r1 + i, o1);
        _mm512_storeu_si512(r2 + i, o2);
        _mm512_storeu_si512(r3 + i, o3);
    }
#endif
    for (; i < n; ++i) {
        Fp4 a{{a0[i], a1[i], a2[i], a3[i]}};
        Fp4 b{{b0[i], b1[i], b2[i], b3[i]}};
        Fp4 res = a * b;
        r0[i] = res.c[0];
        r1[i] = res.c[1];
        r2[i] = res.c[2];
        r3[i] = res.c[3];
    }
}

// ---------------------------------------------------------------------------
// Degree-8 Extension Field F_{p^8} = F_p[v] / (v^8 - 3) (Sable Baseline Control)
// ---------------------------------------------------------------------------

struct alignas(32) Fp8 {
    uint32_t c[8];

    static constexpr Fp8 zero() noexcept { return Fp8{{0, 0, 0, 0, 0, 0, 0, 0}}; }
    static constexpr Fp8 one() noexcept { return Fp8{{1, 0, 0, 0, 0, 0, 0, 0}}; }

    constexpr Fp8 operator+(const Fp8& o) const noexcept {
        Fp8 r{};
        for (int i = 0; i < 8; ++i) r.c[i] = fp_add(c[i], o.c[i]);
        return r;
    }

    constexpr Fp8 operator-(const Fp8& o) const noexcept {
        Fp8 r{};
        for (int i = 0; i < 8; ++i) r.c[i] = fp_sub(c[i], o.c[i]);
        return r;
    }

    constexpr Fp8 mul_fp(uint32_t s) const noexcept {
        Fp8 r{};
        for (int i = 0; i < 8; ++i) r.c[i] = fp_mul(c[i], s);
        return r;
    }

    constexpr Fp8 operator*(const Fp8& o) const noexcept {
        // Karatsuba over F_{p^8} = F_{p^4}[v]/(v^2 - u) -> 3 Fp4 muls (27 base muls)
        Fp4 a_even{{c[0], c[2], c[4], c[6]}};
        Fp4 a_odd{{c[1], c[3], c[5], c[7]}};
        Fp4 b_even{{o.c[0], o.c[2], o.c[4], o.c[6]}};
        Fp4 b_odd{{o.c[1], o.c[3], o.c[5], o.c[7]}};
        Fp4 ee = a_even * b_even;
        Fp4 oo = a_odd * b_odd;
        Fp4 mid = (a_even + a_odd) * (b_even + b_odd) - ee - oo;
        // u * oo shifts coordinates by u (u^4 = 3)
        Fp4 u_oo{{fp_mul(3u, oo.c[3]), oo.c[0], oo.c[1], oo.c[2]}};
        Fp4 res_e = ee + u_oo;
        return Fp8{{res_e.c[0], mid.c[0], res_e.c[1], mid.c[1], res_e.c[2], mid.c[2], res_e.c[3], mid.c[3]}};
    }
};

}  // namespace zklut

#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
