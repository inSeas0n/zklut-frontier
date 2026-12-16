#pragma once
// ZKLUT-Frontier: Standalone GF(2^128) Characteristic-2 Carry-Tax Control (PCLMULQDQ/GFNI + Scalar)
// Explicitly quantifies the characteristic-2 binary carry-adder circuit tax for integer K(4)
// accumulation versus carry-free wrap-free prime KoalaBear (Spec Branch 2 falsification control).

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "koalabear.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#include <wmmintrin.h>
#endif

namespace zklut {

struct alignas(16) Gf128 {
    uint64_t lo;
    uint64_t hi;

    constexpr Gf128 operator^(const Gf128& o) const noexcept { return Gf128{lo ^ o.lo, hi ^ o.hi}; }
    constexpr bool operator==(const Gf128& o) const noexcept { return lo == o.lo && hi == o.hi; }
};

// Exact carry-less multiply modulo AES/GHASH irreducible polynomial P(x) = x^128 + x^7 + x^2 + x + 1
inline Gf128 gf128_mul_scalar(Gf128 a, Gf128 b) noexcept {
    uint64_t zlo = 0, zhi = 0;
    uint64_t vlo = a.lo, vhi = a.hi;
    for (int bit = 0; bit < 128; ++bit) {
        uint64_t bbit = (bit < 64) ? ((b.lo >> bit) & 1ULL) : ((b.hi >> (bit - 64)) & 1ULL);
        uint64_t mask = 0ULL - bbit;
        zlo ^= (vlo & mask);
        zhi ^= (vhi & mask);
        uint64_t msb = vhi >> 63;
        vhi = (vhi << 1) | (vlo >> 63);
        vlo = (vlo << 1) ^ ((0ULL - msb) & 0x87ULL);
    }
    return Gf128{zlo, zhi};
}

#if (defined(__PCLMUL__) || defined(_MSC_VER)) && (defined(_M_X64) || defined(__x86_64__))
inline Gf128 gf128_mul_clmul(Gf128 a, Gf128 b) noexcept {
    __m128i va = _mm_set_epi64x(static_cast<long long>(a.hi), static_cast<long long>(a.lo));
    __m128i vb = _mm_set_epi64x(static_cast<long long>(b.hi), static_cast<long long>(b.lo));

    __m128i c0 = _mm_clmulepi64_si128(va, vb, 0x00);  // a.lo * b.lo
    __m128i c2 = _mm_clmulepi64_si128(va, vb, 0x11);  // a.hi * b.hi
    __m128i c1a = _mm_clmulepi64_si128(va, vb, 0x01);
    __m128i c1b = _mm_clmulepi64_si128(va, vb, 0x10);
    __m128i c1 = _mm_xor_si128(c1a, c1b);

    // Combine 256-bit carry-less product into (lo128, hi128)
    __m128i lo128 = _mm_xor_si128(c0, _mm_slli_si128(c1, 8));
    __m128i hi128 = _mm_xor_si128(c2, _mm_srli_si128(c1, 8));

    // Reduce hi128 mod (x^128 + x^7 + x^2 + x + 1): multiply hi128 by 0x87 (x^7+x^2+x+1)
    __m128i poly = _mm_set_epi64x(0, 0x87);
    __m128i r_lo = _mm_clmulepi64_si128(hi128, poly, 0x00);
    __m128i r_hi = _mm_clmulepi64_si128(hi128, poly, 0x01);
    // Shift r_hi left 64 bits; top 7 bits of r_hi fold back via 0x87 once more
    __m128i r_hi_top = _mm_srli_si128(r_hi, 8);
    __m128i r_fold = _mm_clmulepi64_si128(r_hi_top, poly, 0x00);
    __m128i res = _mm_xor_si128(lo128, _mm_xor_si128(r_lo, _mm_xor_si128(_mm_slli_si128(r_hi, 8), r_fold)));

    Gf128 out{};
    out.lo = static_cast<uint64_t>(_mm_cvtsi128_si64(res));
    out.hi = static_cast<uint64_t>(_mm_extract_epi64(res, 1));
    return out;
}
#else
inline Gf128 gf128_mul_clmul(Gf128 a, Gf128 b) noexcept {
    return gf128_mul_scalar(a, b);
}
#endif

// Characteristic-2 bit-sliced full-adder circuit for 1 signed integer addition of width W bits:
// Requires W XOR sums + W carry-propagation nonlinear AND constraints:
//   carry_{b+1} = (x_b & y_b) ^ (carry_b & (x_b ^ y_b))  -> 2 binary multiplications per bit!
// So 1 W-bit integer addition inside a char=2 SNARK costs 2*W field multiplications (vs 0 in KoalaBear!).
struct Gf128CarryTaxReport {
    uint32_t int_width_bits = 24;
    uint64_t num_int_adds = 0;
    uint64_t char2_field_muls_per_add = 0;
    uint64_t koalabear_field_muls_per_add = 0;
    double gf128_raw_mul_ns = 0.0;
    double koalabear_fp4_mul_ns = 0.0;
    double gf128_int_add_circuit_ns = 0.0;
    double koalabear_int_add_ns = 0.0;
    double carry_tax_wall_ratio = 0.0;
    uint32_t clmul_vs_scalar_mismatches = 0;
    uint64_t checksum = 0;
};

inline Gf128CarryTaxReport benchmark_gf128_carry_tax(uint32_t int_width_bits = 24, size_t num_adds = 200000) {
    Gf128CarryTaxReport rep{};
    rep.int_width_bits = int_width_bits;
    rep.num_int_adds = num_adds;
    rep.char2_field_muls_per_add = static_cast<uint64_t>(2u * int_width_bits);
    rep.koalabear_field_muls_per_add = 0;

    // 1. Exact parity check: CLMUL vs scalar GF(2^128) across 256 deterministic pairs
    uint32_t mismatches = 0;
    uint64_t s = 0x123456789ABCDEF0ULL;
    auto nxt = [&]() -> uint64_t {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };
    for (int i = 0; i < 256; ++i) {
        Gf128 a{nxt(), nxt()};
        Gf128 b{nxt(), nxt()};
        if (!(gf128_mul_clmul(a, b) == gf128_mul_scalar(a, b))) ++mismatches;
    }
    rep.clmul_vs_scalar_mismatches = mismatches;

    // 2. Benchmark raw GF(2^128) CLMUL throughput
    constexpr size_t kRawIters = 2000000;
    Gf128 acc_g{0xDEADBEEFCAFEBABEULL, 0x0123456789ABCDEFULL};
    Gf128 step_g{0xFEDCBA9876543210ULL, 0x1122334455667788ULL};
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < kRawIters; ++i) acc_g = gf128_mul_clmul(acc_g, step_g);
    auto t1 = std::chrono::steady_clock::now();
    rep.gf128_raw_mul_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kRawIters);

    // 3. Benchmark KoalaBear F_{p^4} Karatsuba throughput (16-wide SoA AVX-512)
    constexpr size_t kVecN = 4096;
    std::vector<uint32_t> a0(kVecN, 12345u), a1(kVecN, 67890u), a2(kVecN, 11111u), a3(kVecN, 22222u);
    std::vector<uint32_t> b0(kVecN, 33333u), b1(kVecN, 44444u), b2(kVecN, 55555u), b3(kVecN, 66666u);
    std::vector<uint32_t> r0(kVecN), r1(kVecN), r2(kVecN), r3(kVecN);
    constexpr size_t kFp4Reps = 500;
    auto t2 = std::chrono::steady_clock::now();
    for (size_t rep_i = 0; rep_i < kFp4Reps; ++rep_i) {
        fp4_mul_soa_avx512(a0.data(), a1.data(), a2.data(), a3.data(),
                           b0.data(), b1.data(), b2.data(), b3.data(),
                           r0.data(), r1.data(), r2.data(), r3.data(), kVecN);
        a0[0] = r0[0];
    }
    auto t3 = std::chrono::steady_clock::now();
    rep.koalabear_fp4_mul_ns =
        std::chrono::duration<double, std::nano>(t3 - t2).count() / static_cast<double>(kFp4Reps * kVecN);

    // 4. Benchmark actual char=2 ripple-carry integer addition circuit (2*W GF(2^128) muls per int add)
    //    vs KoalaBear carry-free prime addition (1 F_p add per int add!)
    Gf128 carry{1ULL, 0ULL};
    Gf128 xb{0x13579BDF2468ACE0ULL, 0x0F1E2D3C4B5A6978ULL};
    Gf128 yb{0x2468ACE013579BDFULL, 0x8796A5B4C3D2E1F0ULL};
    auto t4 = std::chrono::steady_clock::now();
    for (size_t n = 0; n < num_adds; ++n) {
        Gf128 c = carry;
        for (uint32_t bit = 0; bit < int_width_bits; ++bit) {
            Gf128 p = xb ^ yb;
            Gf128 g = gf128_mul_clmul(xb, yb);
            Gf128 pc = gf128_mul_clmul(p, c);
            c = g ^ pc;
        }
        carry = c ^ Gf128{n, 0};
    }
    auto t5 = std::chrono::steady_clock::now();
    rep.gf128_int_add_circuit_ns =
        std::chrono::duration<double, std::nano>(t5 - t4).count() / static_cast<double>(num_adds);

    // KoalaBear carry-free prime integer addition (16-lane AVX-512F ZMM)
    std::vector<uint32_t> ka(kVecN, 100000u), kb(kVecN, 200000u), kc(kVecN, 0u);
    const size_t kAddReps = std::max<size_t>(1, (num_adds * 4) / kVecN);
    auto t6 = std::chrono::steady_clock::now();
    for (size_t rp = 0; rp < kAddReps; ++rp) {
        size_t i = 0;
#if ZKLUT_HAS_AVX512
        for (; i + 16 <= kVecN; i += 16) {
            __m512i va = _mm512_loadu_si512(ka.data() + i);
            __m512i vb = _mm512_loadu_si512(kb.data() + i);
            _mm512_storeu_si512(kc.data() + i, kb_add_zmm(va, vb));
        }
#endif
        for (; i < kVecN; ++i) kc[i] = fp_add(ka[i], kb[i]);
        ka[0] = kc[0];
    }
    auto t7 = std::chrono::steady_clock::now();
    rep.koalabear_int_add_ns =
        std::chrono::duration<double, std::nano>(t7 - t6).count() / static_cast<double>(kAddReps * kVecN);

    rep.carry_tax_wall_ratio = rep.gf128_int_add_circuit_ns / std::max(1e-6, rep.koalabear_int_add_ns);
    rep.checksum = acc_g.lo ^ carry.lo ^ static_cast<uint64_t>(r0[0]) ^ static_cast<uint64_t>(kc[0]);
    return rep;
}

}  // namespace zklut
