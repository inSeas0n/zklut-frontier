// ZKLUT-Frontier Native C-ABI Bridge (Zero External Runtime Dependencies)
// Compiled with MSVC /O2 /arch:AVX512 /std:c++20 /fp:precise (and scalar fallback DLL)

#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "zklut/affine_basefold.hpp"
#include "zklut/gf128_control.hpp"
#include "zklut/k4_fwht16.hpp"
#include "zklut/koalabear.hpp"
#include "zklut/wh_logup_gkr.hpp"

#if defined(_WIN32)
#define ZKLUT_API extern "C" __declspec(dllexport)
#else
#define ZKLUT_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

inline double elapsed_us(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1
) noexcept {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

}  // namespace

struct CWhLogUpStats {
    int32_t verified;
    uint32_t claimed_eval[4];
    uint32_t entry_frac[4];
    uint32_t hist_frac[4];
    uint64_t blake3_compressions;
    uint64_t committed_weight_elems;
    uint64_t proof_bytes;
    double elapsed_us;
};

struct CBaseFoldStats {
    int32_t verified;
    uint8_t commit_root[32];
    uint32_t eval_val[4];
    uint64_t pow_nonce;
    uint64_t proof_bytes;
    uint64_t prover_b3;
    uint64_t verifier_b3;
    double commit_us;
    double prove_us;
    double verify_us;
};

struct CCrossoverStats {
    double zklut_prove_us;
    double sable_fp8_prove_us;
    double sable_fp4_prove_us;
    uint64_t zklut_b3;
    uint64_t sable_fp8_b3;
    uint64_t sable_fp4_b3;
    uint64_t zklut_committed_elems;
    uint64_t dense_committed_elems;
    uint64_t zklut_proof_bytes;
    int32_t zklut_verified;
    uint32_t checksum;
};

struct CGf128Report {
    uint32_t int_width_bits;
    uint32_t clmul_vs_scalar_mismatches;
    uint64_t num_int_adds;
    uint64_t char2_field_muls_per_add;
    uint64_t koalabear_field_muls_per_add;
    double gf128_raw_mul_ns;
    double koalabear_fp4_mul_ns;
    double gf128_int_add_circuit_ns;
    double koalabear_int_add_ns;
    double carry_tax_wall_ratio;
    uint64_t checksum;
};

ZKLUT_API int32_t zklut_simd_level() {
#if ZKLUT_HAS_AVX512
    return 512;
#elif ZKLUT_HAS_AVX2
    return 256;
#else
    return 0;
#endif
}

ZKLUT_API void zklut_fp_mul_vec(const uint32_t* a, const uint32_t* b, uint32_t* out, size_t n) {
    zklut::fp_mul_vec(a, b, out, n);
}

ZKLUT_API void zklut_fp_mul_vec_scalar(const uint32_t* a, const uint32_t* b, uint32_t* out, size_t n) {
    zklut::fp_mul_vec_scalar(a, b, out, n);
}

ZKLUT_API void zklut_fp4_mul_soa(
    const uint32_t* a0, const uint32_t* a1, const uint32_t* a2, const uint32_t* a3,
    const uint32_t* b0, const uint32_t* b1, const uint32_t* b2, const uint32_t* b3,
    uint32_t* r0, uint32_t* r1, uint32_t* r2, uint32_t* r3,
    size_t n
) {
    zklut::fp4_mul_soa_avx512(a0, a1, a2, a3, b0, b1, b2, b3, r0, r1, r2, r3, n);
}

ZKLUT_API void zklut_k4_lut256_fp(const uint32_t x16[16], uint32_t out256[256]) {
    zklut::k4_lut256_fp(x16, out256);
}

ZKLUT_API void zklut_k4_lut256_fp_scalar(const uint32_t x16[16], uint32_t out256[256]) {
    zklut::k4_lut256_fp_scalar(x16, out256);
}

ZKLUT_API void zklut_blake3_hash(
    const uint8_t* data,
    size_t len,
    uint8_t out32[32],
    uint64_t* out_compressions
) {
    zklut::Blake3Metrics m{};
    auto dig = zklut::blake3_hash(data, len, &m);
    std::memcpy(out32, dig.data(), 32);
    if (out_compressions != nullptr) *out_compressions = m.compressions;
}

ZKLUT_API void zklut_ntt_fp(uint32_t* values, size_t n, int32_t inverse) {
    std::vector<uint32_t> buf(values, values + n);
    zklut::ntt_fp_inplace(buf, inverse != 0);
    std::memcpy(values, buf.data(), n * sizeof(uint32_t));
}

ZKLUT_API void zklut_fs_transcript_parity(
    const uint8_t* domain,
    size_t domain_len,
    const uint8_t* payload,
    size_t payload_len,
    uint32_t out_fp4[4],
    uint8_t out_state32[32],
    uint64_t* out_compressions
) {
    zklut::Blake3Metrics m{};
    std::string_view dom(reinterpret_cast<const char*>(domain), domain_len);
    zklut::FiatShamirTranscript tr(dom, &m);
    tr.absorb_bytes("payload", payload, payload_len);
    tr.absorb_u64("tag_u64", 0x20261215ULL);
    zklut::Fp4 chal = tr.squeeze_fp4("chal_fp4");
    std::memcpy(out_fp4, chal.c, 16);
    std::memcpy(out_state32, tr.state().data(), 32);
    if (out_compressions != nullptr) *out_compressions = m.compressions;
}

ZKLUT_API void zklut_wh_logup_bench(
    const uint8_t* codes_u8,
    const uint32_t* x_batch,
    const uint32_t* gammas_fp,
    size_t M,
    size_t G,
    size_t S,
    size_t B,
    int32_t zk_blinded,
    CWhLogUpStats* out
) {
    auto t0 = std::chrono::steady_clock::now();
    auto res = zklut::run_wh_logup_linear_prove_and_verify(
        codes_u8, x_batch, gammas_fp, M, G, S, B, zk_blinded != 0);
    auto t1 = std::chrono::steady_clock::now();
    out->verified = res.verified ? 1 : 0;
    std::memcpy(out->claimed_eval, res.claimed_eval.c, 16);
    std::memcpy(out->entry_frac, res.entry_frac.c, 16);
    std::memcpy(out->hist_frac, res.hist_frac.c, 16);
    out->blake3_compressions = res.blake3_compressions;
    out->committed_weight_elems = res.committed_weight_elems;
    out->proof_bytes = static_cast<uint64_t>(res.proof_bytes);
    out->elapsed_us = elapsed_us(t0, t1);
}

ZKLUT_API void zklut_basefold_bench(
    const uint32_t* evals_fp4_u32,
    size_t num_evals,
    const uint32_t* point_z_u32,
    size_t num_vars,
    uint32_t rate_inv,
    uint32_t num_queries,
    uint32_t pow_bits,
    int32_t zk_blinded,
    uint64_t seed,
    CBaseFoldStats* out
) {
    std::vector<zklut::Fp4> evals(num_evals);
    for (size_t i = 0; i < num_evals; ++i) {
        evals[i] = zklut::Fp4{{
            evals_fp4_u32[i * 4 + 0] % zklut::kKoalaBearP,
            evals_fp4_u32[i * 4 + 1] % zklut::kKoalaBearP,
            evals_fp4_u32[i * 4 + 2] % zklut::kKoalaBearP,
            evals_fp4_u32[i * 4 + 3] % zklut::kKoalaBearP,
        }};
    }
    std::vector<zklut::Fp4> z_pt(num_vars);
    for (size_t i = 0; i < num_vars; ++i) {
        z_pt[i] = zklut::Fp4{{
            point_z_u32[i * 4 + 0] % zklut::kKoalaBearP,
            point_z_u32[i * 4 + 1] % zklut::kKoalaBearP,
            point_z_u32[i * 4 + 2] % zklut::kKoalaBearP,
            point_z_u32[i * 4 + 3] % zklut::kKoalaBearP,
        }};
    }

    zklut::BaseFoldConfig cfg{};
    cfg.rate_inv = rate_inv;
    cfg.num_queries = num_queries;
    cfg.pow_bits = pow_bits;
    cfg.zk_blinded = (zk_blinded != 0);

    zklut::SplitMix64 rng(seed);
    zklut::Blake3Metrics commit_m{};
    auto t0 = std::chrono::steady_clock::now();
    auto comm = zklut::commit_multilinear_fp4(evals, cfg, rng, &commit_m);
    auto t1 = std::chrono::steady_clock::now();
    auto prf = zklut::prove_affine_basefold(comm, z_pt, cfg, rng);
    auto t2 = std::chrono::steady_clock::now();
    bool ok = zklut::verify_affine_basefold(
        comm.root, comm.num_vars, comm.poly_len, comm.domain_size, z_pt, prf, cfg);
    auto t3 = std::chrono::steady_clock::now();

    out->verified = ok ? 1 : 0;
    std::memcpy(out->commit_root, comm.root.data(), 32);
    std::memcpy(out->eval_val, prf.eval_value.c, 16);
    out->pow_nonce = prf.pow_nonce;
    out->proof_bytes = static_cast<uint64_t>(prf.serialized_bytes());
    out->prover_b3 = commit_m.compressions + prf.prover_b3;
    out->verifier_b3 = prf.verifier_b3;
    out->commit_us = elapsed_us(t0, t1);
    out->prove_us = elapsed_us(t1, t2);
    out->verify_us = elapsed_us(t2, t3);
}

ZKLUT_API void zklut_crossover_bench(
    size_t M,
    size_t K,
    size_t S,
    size_t B,
    uint32_t zk_blinded,
    uint32_t threads,
    uint64_t seed,
    CCrossoverStats* out
) {
    const size_t G = K / 16;
    zklut::SplitMix64 rng(seed);
    std::vector<uint8_t> codes(M * G * S);
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
    std::vector<uint32_t> x_batch(B * K);
    for (size_t i = 0; i < x_batch.size(); ++i) x_batch[i] = static_cast<uint32_t>(rng.next_u64() % 256u);
    std::vector<uint32_t> w_dense(M * K);
    for (size_t i = 0; i < w_dense.size(); ++i) w_dense[i] = static_cast<uint32_t>(rng.next_u64() % 256u);
    std::vector<uint32_t> gammas(S);
    for (size_t s = 0; s < S; ++s) gammas[s] = static_cast<uint32_t>(256u >> std::min<size_t>(s, 6));

    // Precompute forward inference output Y_fp [B, M] BEFORE starting prover timers
    // (100% apples-to-apples: BOTH ZKLUT and Sable prove a given (X, W, Y) inference pass!)
    std::vector<uint32_t> y_fp_full(B * M, 0u);
    zklut::compute_k4_forward_y(codes.data(), x_batch.data(), gammas.data(), M, G, S, B, y_fp_full.data());

    uint32_t n_thr = (threads <= 1u) ? 1u : std::min<uint32_t>(threads, 8u);
    // Partition output rows M across threads using C++20 std::barrier so thread-spawn overhead is excluded!
    // Pre-slice y_fp per thread shard [B, m_sub] outside the timed region.
    std::vector<std::vector<uint32_t>> y_shards(n_thr);
    for (uint32_t tid = 0; tid < n_thr; ++tid) {
        size_t m0 = (M * tid) / n_thr;
        size_t m1 = (M * (tid + 1)) / n_thr;
        size_t m_sub = m1 - m0;
        y_shards[tid].resize(B * m_sub);
        for (size_t t = 0; t < B; ++t) {
            std::memcpy(y_shards[tid].data() + t * m_sub, y_fp_full.data() + t * M + m0, m_sub * sizeof(uint32_t));
        }
    }

    auto run_par = [&](auto fn) -> double {
        if (n_thr == 1u) {
            auto t0 = std::chrono::steady_clock::now();
            fn(0u, 1u);
            auto t1 = std::chrono::steady_clock::now();
            return elapsed_us(t0, t1);
        }
        std::barrier<> start_bar(static_cast<std::ptrdiff_t>(n_thr + 1));
        std::barrier<> end_bar(static_cast<std::ptrdiff_t>(n_thr + 1));
        std::vector<std::thread> pool;
        pool.reserve(n_thr);
        for (uint32_t tid = 0; tid < n_thr; ++tid) {
            pool.emplace_back([&, tid]() {
                start_bar.arrive_and_wait();
                fn(tid, n_thr);
                end_bar.arrive_and_wait();
            });
        }
        start_bar.arrive_and_wait();
        auto t0 = std::chrono::steady_clock::now();
        end_bar.arrive_and_wait();
        auto t1 = std::chrono::steady_clock::now();
        for (auto& th : pool) th.join();
        return elapsed_us(t0, t1);
    };

    std::atomic<uint64_t> zklut_b3{0}, fp8_b3{0}, fp4_b3{0};
    std::atomic<uint64_t> zklut_bytes{0};
    std::atomic<int32_t> zklut_ok{1};
    std::atomic<uint32_t> csum{0};

    out->zklut_prove_us = run_par([&](uint32_t tid, uint32_t nt) {
        size_t m0 = (M * tid) / nt;
        size_t m1 = (M * (tid + 1)) / nt;
        size_t m_sub = m1 - m0;
        if (m_sub == 0) return;
        auto r = zklut::run_wh_logup_prove_given_y(
            codes.data() + m0 * G * S, x_batch.data(), y_shards[tid].data(), gammas.data(), m_sub, G, S, B, zk_blinded != 0);
        zklut_b3.fetch_add(r.blake3_compressions, std::memory_order_relaxed);
        zklut_bytes.fetch_add(r.proof_bytes, std::memory_order_relaxed);
        if (!r.verified) zklut_ok.store(0, std::memory_order_relaxed);
        csum.fetch_xor(r.claimed_eval.c[0], std::memory_order_relaxed);
    });

    out->sable_fp8_prove_us = run_par([&](uint32_t tid, uint32_t nt) {
        size_t m0 = (M * tid) / nt;
        size_t m1 = (M * (tid + 1)) / nt;
        size_t m_sub = m1 - m0;
        if (m_sub == 0) return;
        auto r = zklut::run_sable_fp8_dense_sumcheck(w_dense.data() + m0 * K, x_batch.data(), m_sub, K, B);
        fp8_b3.fetch_add(r.blake3_compressions, std::memory_order_relaxed);
        csum.fetch_xor(r.checksum, std::memory_order_relaxed);
    });

    out->sable_fp4_prove_us = run_par([&](uint32_t tid, uint32_t nt) {
        size_t m0 = (M * tid) / nt;
        size_t m1 = (M * (tid + 1)) / nt;
        size_t m_sub = m1 - m0;
        if (m_sub == 0) return;
        auto r = zklut::run_sable_fp4_dense_sumcheck(w_dense.data() + m0 * K, x_batch.data(), m_sub, K, B);
        fp4_b3.fetch_add(r.blake3_compressions, std::memory_order_relaxed);
        csum.fetch_xor(r.checksum, std::memory_order_relaxed);
    });

    out->zklut_b3 = zklut_b3.load();
    out->sable_fp8_b3 = fp8_b3.load();
    out->sable_fp4_b3 = fp4_b3.load();
    out->zklut_committed_elems = static_cast<uint64_t>(M) * G * S;
    out->dense_committed_elems = static_cast<uint64_t>(M) * K;
    out->zklut_proof_bytes = zklut_bytes.load();
    out->zklut_verified = zklut_ok.load();
    out->checksum = csum.load();
}

ZKLUT_API void zklut_gf128_carry_tax_bench(uint32_t int_width_bits, size_t num_adds, CGf128Report* out) {
    auto r = zklut::benchmark_gf128_carry_tax(int_width_bits, num_adds);
    out->int_width_bits = r.int_width_bits;
    out->clmul_vs_scalar_mismatches = r.clmul_vs_scalar_mismatches;
    out->num_int_adds = r.num_int_adds;
    out->char2_field_muls_per_add = r.char2_field_muls_per_add;
    out->koalabear_field_muls_per_add = r.koalabear_field_muls_per_add;
    out->gf128_raw_mul_ns = r.gf128_raw_mul_ns;
    out->koalabear_fp4_mul_ns = r.koalabear_fp4_mul_ns;
    out->gf128_int_add_circuit_ns = r.gf128_int_add_circuit_ns;
    out->koalabear_int_add_ns = r.koalabear_int_add_ns;
    out->carry_tax_wall_ratio = r.carry_tax_wall_ratio;
    out->checksum = r.checksum;
}
