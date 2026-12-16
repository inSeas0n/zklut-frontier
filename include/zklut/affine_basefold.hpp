#pragma once
// ZKLUT-Frontier: Radix-2 KoalaBear RS-NTT, Salted BLAKE3 Merkle Trees &
// Dual-Mode (open_weight + zk_blinded) F_{p^4} Affine-Combiner BaseFold PCS
// (Bit-exact parity with Python koalabear_ref.py, plus F_{p^8} Sable PCS control).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "koalabear.hpp"
#include "wh_logup_gkr.hpp"

namespace zklut {

// ---------------------------------------------------------------------------
// 1. Exact Radix-2 KoalaBear NTT & Coset RS Encoding
// ---------------------------------------------------------------------------

inline void ntt_fp_inplace(std::vector<uint32_t>& a, bool inverse = false) {
    const size_t n = a.size();
    if (n <= 1) return;
    uint32_t log_n = 0;
    while ((size_t(1) << log_n) < n) ++log_n;

    // Bit-reversal permutation
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }

    uint32_t w_root = two_adic_root(log_n);
    if (inverse) w_root = fp_inv(w_root);

    for (size_t len = 2; len <= n; len <<= 1) {
        size_t half = len >> 1;
        uint32_t wlen = fp_pow(w_root, n / len);
        std::vector<uint32_t> twiddles(half);
        uint32_t cur_w = 1u;
        for (size_t j = 0; j < half; ++j) {
            twiddles[j] = cur_w;
            cur_w = fp_mul(cur_w, wlen);
        }
        for (size_t i = 0; i < n; i += len) {
            size_t j = 0;
#if ZKLUT_HAS_AVX512
            if (half >= 16) {
                const __m512i vr2 = _mm512_set1_epi32(static_cast<int>(kMontR2));
                for (; j + 16 <= half; j += 16) {
                    __m512i vu = _mm512_loadu_si512(reinterpret_cast<const void*>(a.data() + i + j));
                    __m512i vv_raw = _mm512_loadu_si512(reinterpret_cast<const void*>(a.data() + i + j + half));
                    __m512i vw = _mm512_loadu_si512(reinterpret_cast<const void*>(twiddles.data() + j));
                    __m512i vv = kb_mont_mul_zmm(kb_mont_mul_zmm(vv_raw, vr2), vw);
                    _mm512_storeu_si512(reinterpret_cast<void*>(a.data() + i + j), kb_add_zmm(vu, vv));
                    _mm512_storeu_si512(reinterpret_cast<void*>(a.data() + i + j + half), kb_sub_zmm(vu, vv));
                }
            }
#endif
            for (; j < half; ++j) {
                uint32_t u = a[i + j];
                uint32_t v = fp_mul(a[i + j + half], twiddles[j]);
                a[i + j] = fp_add(u, v);
                a[i + j + half] = fp_sub(u, v);
            }
        }
    }

    if (inverse) {
        uint32_t inv_n = fp_inv(static_cast<uint32_t>(n));
        for (size_t i = 0; i < n; ++i) a[i] = fp_mul(a[i], inv_n);
    }
}

inline std::vector<Fp4> rs_encode_coset_fp4(
    const std::vector<Fp4>& coeffs,
    size_t domain_size,
    uint32_t coset_shift = kKoalaBearGen
) {
    std::vector<uint32_t> lanes[4];
    for (int d = 0; d < 4; ++d) lanes[d].assign(domain_size, 0u);
    uint32_t g_pow = 1u;
    for (size_t j = 0; j < coeffs.size(); ++j) {
        for (int d = 0; d < 4; ++d) lanes[d][j] = fp_mul(coeffs[j].c[d], g_pow);
        g_pow = fp_mul(g_pow, coset_shift);
    }
    for (int d = 0; d < 4; ++d) ntt_fp_inplace(lanes[d], false);
    std::vector<Fp4> out(domain_size);
    for (size_t i = 0; i < domain_size; ++i) {
        out[i] = Fp4{{lanes[0][i], lanes[1][i], lanes[2][i], lanes[3][i]}};
    }
    return out;
}

inline std::vector<uint32_t> coset_domain_points(size_t domain_size, uint32_t coset_shift = kKoalaBearGen) {
    uint32_t log_n = 0;
    while ((size_t(1) << log_n) < domain_size) ++log_n;
    uint32_t w = two_adic_root(log_n);
    std::vector<uint32_t> pts(domain_size);
    uint32_t cur = coset_shift % kKoalaBearP;
    for (size_t i = 0; i < domain_size; ++i) {
        pts[i] = cur;
        cur = fp_mul(cur, w);
    }
    return pts;
}

// ---------------------------------------------------------------------------
// 2. Salted BLAKE3 Binary Merkle Tree (Bit-Exact Parity w/ Python)
// ---------------------------------------------------------------------------

struct MerkleOpening {
    uint32_t index = 0;
    std::vector<uint8_t> payload;
    std::vector<uint8_t> salt;
    std::vector<Hash32> siblings;
};

inline Hash32 merkle_leaf_hash(const uint8_t* payload, size_t plen, const uint8_t* salt, size_t slen, Blake3Metrics* m) {
    std::vector<uint8_t> buf;
    buf.reserve(1 + slen + plen);
    buf.push_back(0x00u);
    if (slen > 0) buf.insert(buf.end(), salt, salt + slen);
    if (plen > 0) buf.insert(buf.end(), payload, payload + plen);
    return blake3_hash(buf.data(), buf.size(), m);
}

inline Hash32 merkle_parent_hash(const Hash32& left, const Hash32& right, Blake3Metrics* m) {
    uint8_t buf[65];
    buf[0] = 0x01u;
    std::memcpy(buf + 1, left.data(), 32);
    std::memcpy(buf + 33, right.data(), 32);
    return blake3_hash(buf, 65, m);
}

class Blake3MerkleTree {
public:
    Blake3MerkleTree() = default;

    void build(
        const std::vector<std::vector<uint8_t>>& payloads,
        const std::vector<std::vector<uint8_t>>& salts,
        Blake3Metrics* metrics = nullptr
    ) {
        n_ = payloads.size();
        payloads_ = payloads;
        salts_ = salts;
        nodes_.assign(2 * n_, Hash32{});
        for (size_t i = 0; i < n_; ++i) {
            const uint8_t* sp = salts_.empty() ? nullptr : salts_[i].data();
            size_t sl = salts_.empty() ? 0 : salts_[i].size();
            nodes_[n_ + i] = merkle_leaf_hash(payloads_[i].data(), payloads_[i].size(), sp, sl, metrics);
        }
        for (size_t i = n_; --i >= 1;) {
            nodes_[i] = merkle_parent_hash(nodes_[2 * i], nodes_[2 * i + 1], metrics);
        }
    }

    const Hash32& root() const noexcept { return nodes_[1]; }

    MerkleOpening open(uint32_t index) const {
        MerkleOpening op{};
        op.index = index;
        op.payload = payloads_[index];
        if (!salts_.empty()) op.salt = salts_[index];
        size_t pos = n_ + index;
        while (pos > 1) {
            op.siblings.push_back(nodes_[pos ^ 1]);
            pos >>= 1;
        }
        return op;
    }

    static bool verify(const Hash32& root, const MerkleOpening& op, Blake3Metrics* metrics = nullptr) {
        Hash32 cur = merkle_leaf_hash(op.payload.data(), op.payload.size(), op.salt.data(), op.salt.size(), metrics);
        uint32_t idx = op.index;
        for (const auto& sib : op.siblings) {
            if ((idx & 1u) == 0u) cur = merkle_parent_hash(cur, sib, metrics);
            else cur = merkle_parent_hash(sib, cur, metrics);
            idx >>= 1;
        }
        return cur == root;
    }

private:
    size_t n_ = 0;
    std::vector<std::vector<uint8_t>> payloads_;
    std::vector<std::vector<uint8_t>> salts_;
    std::vector<Hash32> nodes_;
};

// ---------------------------------------------------------------------------
// 3. Dual-Mode F_{p^4} Affine-Combiner BaseFold PCS (Open + ZK)
// ---------------------------------------------------------------------------

struct BaseFoldConfig {
    uint32_t rate_inv = 2;       // 2 => rho=1/2 (q=162); 4 => rho=1/4 (q=81)
    uint32_t num_queries = 162;
    uint32_t pow_bits = 8;
    bool zk_blinded = false;
    uint32_t coset_shift = kKoalaBearGen;
    std::string domain_tag = "ZKLUT-AffineBaseFold-Fp4-v1";
};

struct BaseFoldCommitment {
    Hash32 root{};
    uint32_t num_vars = 0;
    uint32_t poly_len = 0;
    uint32_t data_len = 0;
    uint32_t domain_size = 0;
    bool zk_blinded = false;
    std::vector<Fp4> padded_coeffs;
    std::vector<Fp4> codeword;
    Blake3MerkleTree tree;
};

struct BaseFoldQueryPath {
    uint32_t init_idx = 0;
    MerkleOpening p_even;
    MerkleOpening p_odd;
    bool has_mask = false;
    MerkleOpening r_even;
    MerkleOpening r_odd;
    std::vector<MerkleOpening> round_even;
    std::vector<MerkleOpening> round_odd;
};

struct BaseFoldProof {
    Fp4 eval_value = Fp4::zero();
    bool zk_blinded = false;
    Hash32 mask_root{};
    Fp4 mask_eval = Fp4::zero();
    std::vector<std::array<Fp4, 3>> round_triples;
    std::vector<Hash32> round_roots;
    std::vector<Fp4> final_coeffs;
    uint64_t pow_nonce = 0;
    std::vector<BaseFoldQueryPath> query_paths;
    uint64_t prover_b3 = 0;
    uint64_t verifier_b3 = 0;

    size_t serialized_bytes() const noexcept {
        size_t sz = 16 + (zk_blinded ? 48 : 0) + round_triples.size() * 48 + round_roots.size() * 32 + 4 +
                    final_coeffs.size() * 16 + 8;
        auto op_sz = [](const MerkleOpening& op) -> size_t {
            return op.payload.size() + op.salt.size() + op.siblings.size() * 32;
        };
        for (const auto& qp : query_paths) {
            sz += 4 + op_sz(qp.p_even) + op_sz(qp.p_odd);
            if (qp.has_mask) sz += op_sz(qp.r_even) + op_sz(qp.r_odd);
            for (const auto& op : qp.round_even) sz += op_sz(op);
            for (const auto& op : qp.round_odd) sz += op_sz(op);
        }
        return sz;
    }
};

// Deterministic SplitMix64 PRNG for repeatable ZK blinding benchmarks (seeded per call)
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    Fp4 next_fp4() noexcept {
        return Fp4{{
            static_cast<uint32_t>(next_u64() % kKoalaBearP),
            static_cast<uint32_t>(next_u64() % kKoalaBearP),
            static_cast<uint32_t>(next_u64() % kKoalaBearP),
            static_cast<uint32_t>(next_u64() % kKoalaBearP),
        }};
    }
    std::vector<uint8_t> next_salt16() {
        std::vector<uint8_t> out(16);
        uint64_t a = next_u64(), b = next_u64();
        std::memcpy(out.data(), &a, 8);
        std::memcpy(out.data() + 8, &b, 8);
        return out;
    }
};

inline uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < x) p <<= 1u;
    return p;
}

inline Fp4 eval_multilinear_fp4(const std::vector<Fp4>& coeffs, const std::vector<Fp4>& point) {
    size_t n = size_t(1) << point.size();
    std::vector<Fp4> cur(n, Fp4::zero());
    for (size_t i = 0; i < coeffs.size() && i < n; ++i) cur[i] = coeffs[i];
    for (const auto& ri : point) {
        Fp4 om = Fp4::one() - ri;
        size_t half = cur.size() >> 1;
        std::vector<Fp4> nxt(half);
        for (size_t j = 0; j < half; ++j) nxt[j] = cur[2 * j] * om + cur[2 * j + 1] * ri;
        cur = std::move(nxt);
    }
    return cur[0];
}

inline Fp4 eval_univariate_fp4(const std::vector<Fp4>& coeffs, uint32_t x_fp) {
    Fp4 acc = Fp4::zero();
    Fp4 x_ext = Fp4::from_u32(x_fp);
    for (size_t i = coeffs.size(); i-- > 0;) acc = acc * x_ext + coeffs[i];
    return acc;
}

inline BaseFoldCommitment commit_multilinear_fp4(
    const std::vector<Fp4>& evals,
    const BaseFoldConfig& cfg,
    SplitMix64& rng,
    Blake3Metrics* metrics = nullptr
) {
    uint32_t data_len = next_pow2_u32(static_cast<uint32_t>(std::max<size_t>(1, evals.size())));
    uint32_t num_vars = 0;
    while ((1u << num_vars) < data_len) ++num_vars;

    std::vector<Fp4> coeffs(data_len, Fp4::zero());
    for (size_t i = 0; i < evals.size(); ++i) coeffs[i] = evals[i];

    uint32_t total_len = data_len;
    if (cfg.zk_blinded) {
        uint32_t q_pad = std::max(cfg.num_queries + 4u, 16u);
        total_len = next_pow2_u32(data_len + q_pad);
        coeffs.reserve(total_len);
        while (coeffs.size() < total_len) coeffs.push_back(rng.next_fp4());
    }

    uint32_t domain_size = std::max(4u, total_len * cfg.rate_inv);
    std::vector<Fp4> codeword = rs_encode_coset_fp4(coeffs, domain_size, cfg.coset_shift);
    std::vector<std::vector<uint8_t>> payloads(domain_size, std::vector<uint8_t>(16));
    std::vector<std::vector<uint8_t>> salts;
    if (cfg.zk_blinded) salts.reserve(domain_size);
    for (uint32_t i = 0; i < domain_size; ++i) {
        codeword[i].to_le_bytes(payloads[i].data());
        if (cfg.zk_blinded) salts.push_back(rng.next_salt16());
    }

    BaseFoldCommitment comm{};
    comm.num_vars = num_vars;
    comm.poly_len = total_len;
    comm.data_len = data_len;
    comm.domain_size = domain_size;
    comm.zk_blinded = cfg.zk_blinded;
    comm.padded_coeffs = std::move(coeffs);
    comm.codeword = std::move(codeword);
    comm.tree.build(payloads, salts, metrics);
    comm.root = comm.tree.root();
    return comm;
}

inline BaseFoldProof prove_affine_basefold(
    const BaseFoldCommitment& comm,
    const std::vector<Fp4>& point_z,
    const BaseFoldConfig& cfg,
    SplitMix64& rng
) {
    Blake3Metrics metrics{};
    FiatShamirTranscript tr(cfg.domain_tag, &metrics);
    tr.absorb_bytes("commit_root", comm.root.data(), 32);
    tr.absorb_u64("num_vars", comm.num_vars);
    tr.absorb_u64("poly_len", comm.poly_len);
    tr.absorb_u64("domain_size", comm.domain_size);
    tr.absorb_u64("zk_blinded", cfg.zk_blinded ? 1ULL : 0ULL);
    for (size_t i = 0; i < point_z.size(); ++i) tr.absorb_fp4("z_" + std::to_string(i), point_z[i]);

    std::vector<Fp4> data_c(comm.padded_coeffs.begin(), comm.padded_coeffs.begin() + comm.data_len);
    Fp4 eval_val = eval_multilinear_fp4(data_c, point_z);
    tr.absorb_fp4("eval_val", eval_val);

    std::vector<Fp4> cur_coeffs = comm.padded_coeffs;
    std::vector<Fp4> cur_word = comm.codeword;

    bool has_mask = cfg.zk_blinded;
    BaseFoldCommitment mask_comm{};
    Fp4 mask_eval = Fp4::zero();
    if (has_mask) {
        std::vector<Fp4> r_data(comm.data_len);
        for (uint32_t i = 0; i < comm.data_len; ++i) r_data[i] = rng.next_fp4();
        mask_comm = commit_multilinear_fp4(r_data, cfg, rng, &metrics);
        mask_eval = eval_multilinear_fp4(r_data, point_z);
        tr.absorb_bytes("mask_root", mask_comm.root.data(), 32);
        tr.absorb_fp4("mask_eval", mask_eval);
        Fp4 rho_zk = tr.squeeze_fp4("rho_zk");
        for (size_t i = 0; i < cur_coeffs.size(); ++i) cur_coeffs[i] = cur_coeffs[i] + rho_zk * mask_comm.padded_coeffs[i];
        for (size_t i = 0; i < cur_word.size(); ++i) cur_word[i] = cur_word[i] + rho_zk * mask_comm.codeword[i];
    }

    const uint32_t k_rounds = comm.num_vars;
    std::vector<std::vector<Fp4>> eq_suffix(k_rounds + 1);
    for (uint32_t i = 0; i <= k_rounds; ++i) {
        std::vector<Fp4> tail(point_z.begin() + i, point_z.end());
        eq_suffix[i] = eq_evals_fp4(tail);
    }

    BaseFoldProof proof{};
    proof.eval_value = eval_val;
    proof.zk_blinded = cfg.zk_blinded;
    proof.mask_root = mask_comm.root;
    proof.mask_eval = mask_eval;
    proof.round_triples.reserve(k_rounds);
    proof.round_roots.reserve(k_rounds > 0 ? k_rounds - 1 : 0);

    std::vector<Blake3MerkleTree> round_trees;
    round_trees.reserve(k_rounds > 0 ? k_rounds - 1 : 0);

    const uint32_t inv2 = fp_inv(2u);
    uint32_t cur_dom = comm.domain_size;
    uint32_t cur_shift = cfg.coset_shift % kKoalaBearP;

    for (uint32_t rnd = 0; rnd < k_rounds; ++rnd) {
        const auto& u_next = eq_suffix[rnd + 1];
        const size_t half_data = u_next.size();
        Fp4 s0 = Fp4::zero(), s1 = Fp4::zero(), s_sh = Fp4::zero();
        for (size_t m = 0; m < half_data; ++m) {
            Fp4 ce = (2 * m < cur_coeffs.size()) ? cur_coeffs[2 * m] : Fp4::zero();
            Fp4 co = (2 * m + 1 < cur_coeffs.size()) ? cur_coeffs[2 * m + 1] : Fp4::zero();
            s0 = s0 + ce * u_next[m];
            s1 = s1 + co * u_next[m];
            if (m + 1 < half_data) s_sh = s_sh + co * u_next[m + 1];
        }
        proof.round_triples.push_back({s0, s1, s_sh});
        tr.absorb_fp4("s0_" + std::to_string(rnd), s0);
        tr.absorb_fp4("s1_" + std::to_string(rnd), s1);
        tr.absorb_fp4("ssh_" + std::to_string(rnd), s_sh);

        Fp4 alpha = tr.squeeze_fp4("alpha_" + std::to_string(rnd));
        Fp4 beta = tr.squeeze_fp4("beta_" + std::to_string(rnd));

        size_t n_even = (cur_coeffs.size() + 1) / 2;
        size_t n_odd = cur_coeffs.size() / 2;
        std::vector<Fp4> next_c(std::max(n_even, n_odd + 1), Fp4::zero());
        for (size_t m = 0; m < n_even; ++m) next_c[m] = cur_coeffs[2 * m];
        for (size_t m = 0; m < n_odd; ++m) {
            Fp4 co = cur_coeffs[2 * m + 1];
            next_c[m] = next_c[m] + alpha * co;
            next_c[m + 1] = next_c[m + 1] + beta * co;
        }

        uint32_t half_dom = cur_dom >> 1;
        auto pts = coset_domain_points(cur_dom, cur_shift);
        // Batch-invert x points using scalar/Mont (1 inv + 3N muls) -> fast!
        std::vector<uint32_t> inv_x(half_dom);
        {
            std::vector<uint32_t> pref(half_dom);
            pref[0] = pts[0];
            for (uint32_t i = 1; i < half_dom; ++i) pref[i] = fp_mul(pref[i - 1], pts[i]);
            uint32_t ip = fp_inv(pref[half_dom - 1]);
            for (uint32_t i = half_dom; i-- > 1;) {
                inv_x[i] = fp_mul(ip, pref[i - 1]);
                ip = fp_mul(ip, pts[i]);
            }
            inv_x[0] = ip;
        }

        std::vector<Fp4> next_w(half_dom);
        for (uint32_t i = 0; i < half_dom; ++i) {
            uint32_t x = pts[i];
            uint32_t y = fp_mul(x, x);
            Fp4 wp = cur_word[i];
            Fp4 wn = cur_word[i + half_dom];
            Fp4 even_y = (wp + wn).mul_fp(inv2);
            Fp4 odd_y = (wp - wn).mul_fp(fp_mul(inv2, inv_x[i]));
            next_w[i] = even_y + (alpha + beta.mul_fp(y)) * odd_y;
        }

        cur_coeffs = std::move(next_c);
        cur_word = std::move(next_w);
        cur_dom = half_dom;
        cur_shift = fp_mul(cur_shift, cur_shift);

        if (rnd < k_rounds - 1) {
            std::vector<std::vector<uint8_t>> payloads(cur_dom, std::vector<uint8_t>(16));
            std::vector<std::vector<uint8_t>> salts;
            if (cfg.zk_blinded) salts.reserve(cur_dom);
            for (uint32_t i = 0; i < cur_dom; ++i) {
                cur_word[i].to_le_bytes(payloads[i].data());
                if (cfg.zk_blinded) salts.push_back(rng.next_salt16());
            }
            Blake3MerkleTree rtree;
            rtree.build(payloads, salts, &metrics);
            proof.round_roots.push_back(rtree.root());
            tr.absorb_bytes("round_root_" + std::to_string(rnd), rtree.root().data(), 32);
            round_trees.push_back(std::move(rtree));
        }
    }

    proof.final_coeffs = std::move(cur_coeffs);
    for (size_t j = 0; j < proof.final_coeffs.size(); ++j) {
        tr.absorb_fp4("final_c_" + std::to_string(j), proof.final_coeffs[j]);
    }
    proof.pow_nonce = tr.grind_pow(cfg.pow_bits);

    uint32_t half_init = comm.domain_size >> 1;
    auto q_indices = tr.squeeze_indices("queries", cfg.num_queries, half_init);
    proof.query_paths.reserve(cfg.num_queries);
    for (uint32_t q_idx : q_indices) {
        BaseFoldQueryPath qp{};
        qp.init_idx = q_idx;
        qp.p_even = comm.tree.open(q_idx);
        qp.p_odd = comm.tree.open(q_idx + half_init);
        qp.has_mask = has_mask;
        if (has_mask) {
            qp.r_even = mask_comm.tree.open(q_idx);
            qp.r_odd = mask_comm.tree.open(q_idx + half_init);
        }
        uint32_t cur_i = q_idx;
        uint32_t cur_d = half_init;
        for (const auto& rt : round_trees) {
            uint32_t hd = cur_d >> 1;
            uint32_t pe = cur_i % hd;
            uint32_t po = pe + hd;
            qp.round_even.push_back(rt.open(pe));
            qp.round_odd.push_back(rt.open(po));
            cur_i = pe;
            cur_d = hd;
        }
        proof.query_paths.push_back(std::move(qp));
    }

    proof.prover_b3 = metrics.compressions;
    return proof;
}

inline bool verify_affine_basefold(
    const Hash32& commit_root,
    uint32_t num_vars,
    uint32_t poly_len,
    uint32_t domain_size,
    const std::vector<Fp4>& point_z,
    BaseFoldProof& proof,
    const BaseFoldConfig& cfg
) {
    if (point_z.size() != num_vars || proof.zk_blinded != cfg.zk_blinded) return false;
    if (proof.round_triples.size() != num_vars) return false;
    if (proof.round_roots.size() != (num_vars > 0 ? num_vars - 1 : 0)) return false;
    if (proof.query_paths.size() != cfg.num_queries || proof.final_coeffs.empty()) return false;
    uint32_t max_final_len = std::max(2u, (poly_len >> num_vars) + 2u);
    if (proof.final_coeffs.size() > max_final_len) return false;

    Blake3Metrics metrics{};
    FiatShamirTranscript tr(cfg.domain_tag, &metrics);
    tr.absorb_bytes("commit_root", commit_root.data(), 32);
    tr.absorb_u64("num_vars", num_vars);
    tr.absorb_u64("poly_len", poly_len);
    tr.absorb_u64("domain_size", domain_size);
    tr.absorb_u64("zk_blinded", cfg.zk_blinded ? 1ULL : 0ULL);
    for (size_t i = 0; i < point_z.size(); ++i) tr.absorb_fp4("z_" + std::to_string(i), point_z[i]);
    tr.absorb_fp4("eval_val", proof.eval_value);

    Fp4 rho_zk = Fp4::zero();
    Fp4 cur_claim = proof.eval_value;
    if (cfg.zk_blinded) {
        tr.absorb_bytes("mask_root", proof.mask_root.data(), 32);
        tr.absorb_fp4("mask_eval", proof.mask_eval);
        rho_zk = tr.squeeze_fp4("rho_zk");
        cur_claim = proof.eval_value + rho_zk * proof.mask_eval;
    }

    std::vector<Fp4> alphas(num_vars), betas(num_vars);
    for (uint32_t rnd = 0; rnd < num_vars; ++rnd) {
        Fp4 s0 = proof.round_triples[rnd][0];
        Fp4 s1 = proof.round_triples[rnd][1];
        Fp4 s_sh = proof.round_triples[rnd][2];
        Fp4 zi = point_z[rnd];
        if ((Fp4::one() - zi) * s0 + zi * s1 != cur_claim) return false;
        tr.absorb_fp4("s0_" + std::to_string(rnd), s0);
        tr.absorb_fp4("s1_" + std::to_string(rnd), s1);
        tr.absorb_fp4("ssh_" + std::to_string(rnd), s_sh);
        alphas[rnd] = tr.squeeze_fp4("alpha_" + std::to_string(rnd));
        betas[rnd] = tr.squeeze_fp4("beta_" + std::to_string(rnd));
        cur_claim = s0 + alphas[rnd] * s1 + betas[rnd] * s_sh;
        if (rnd < num_vars - 1) {
            tr.absorb_bytes("round_root_" + std::to_string(rnd), proof.round_roots[rnd].data(), 32);
        }
    }
    if (proof.final_coeffs[0] != cur_claim) return false;
    for (size_t j = 0; j < proof.final_coeffs.size(); ++j) {
        tr.absorb_fp4("final_c_" + std::to_string(j), proof.final_coeffs[j]);
    }
    if (!tr.verify_pow(cfg.pow_bits, proof.pow_nonce)) return false;

    uint32_t half_init = domain_size >> 1;
    auto expected_q = tr.squeeze_indices("queries", cfg.num_queries, half_init);
    const uint32_t inv2 = fp_inv(2u);

    std::vector<uint32_t> dom_sizes(num_vars + 1), roots_u(num_vars + 1), shifts(num_vars + 1);
    shifts[0] = cfg.coset_shift % kKoalaBearP;
    for (uint32_t r = 0; r <= num_vars; ++r) {
        dom_sizes[r] = domain_size >> r;
        uint32_t lg = 0;
        while ((1u << lg) < dom_sizes[r]) ++lg;
        roots_u[r] = two_adic_root(lg);
        if (r > 0) shifts[r] = fp_mul(shifts[r - 1], shifts[r - 1]);
    }

    for (size_t qi = 0; qi < cfg.num_queries; ++qi) {
        const auto& qp = proof.query_paths[qi];
        uint32_t q_idx = expected_q[qi];
        if (qp.init_idx != q_idx || qp.p_even.index != q_idx || qp.p_odd.index != q_idx + half_init) return false;
        if (!Blake3MerkleTree::verify(commit_root, qp.p_even, &metrics)) return false;
        if (!Blake3MerkleTree::verify(commit_root, qp.p_odd, &metrics)) return false;
        if (qp.p_even.payload.size() != 16 || qp.p_odd.payload.size() != 16) return false;

        Fp4 wp = Fp4::from_le_bytes(qp.p_even.payload.data());
        Fp4 wn = Fp4::from_le_bytes(qp.p_odd.payload.data());
        if (cfg.zk_blinded) {
            if (!qp.has_mask || qp.r_even.index != q_idx || qp.r_odd.index != q_idx + half_init) return false;
            if (!Blake3MerkleTree::verify(proof.mask_root, qp.r_even, &metrics)) return false;
            if (!Blake3MerkleTree::verify(proof.mask_root, qp.r_odd, &metrics)) return false;
            wp = wp + rho_zk * Fp4::from_le_bytes(qp.r_even.payload.data());
            wn = wn + rho_zk * Fp4::from_le_bytes(qp.r_odd.payload.data());
        }

        uint32_t cur_i = q_idx;
        for (uint32_t rnd = 0; rnd < num_vars; ++rnd) {
            uint32_t x = fp_mul(shifts[rnd], fp_pow(roots_u[rnd], cur_i));
            uint32_t y = fp_mul(x, x);
            Fp4 even_y = (wp + wn).mul_fp(inv2);
            Fp4 odd_y = (wp - wn).mul_fp(fp_mul(inv2, fp_inv(x)));
            Fp4 folded = even_y + (alphas[rnd] + betas[rnd].mul_fp(y)) * odd_y;

            if (rnd < num_vars - 1) {
                uint32_t next_half = dom_sizes[rnd + 1] >> 1;
                uint32_t pe = cur_i % next_half;
                uint32_t po = pe + next_half;
                const auto& ope = qp.round_even[rnd];
                const auto& opo = qp.round_odd[rnd];
                if (ope.index != pe || opo.index != po) return false;
                if (!Blake3MerkleTree::verify(proof.round_roots[rnd], ope, &metrics)) return false;
                if (!Blake3MerkleTree::verify(proof.round_roots[rnd], opo, &metrics)) return false;
                Fp4 ve = Fp4::from_le_bytes(ope.payload.data());
                Fp4 vo = Fp4::from_le_bytes(opo.payload.data());
                if (folded != ((cur_i < next_half) ? ve : vo)) return false;
                wp = ve;
                wn = vo;
                cur_i = pe;
            } else {
                if (folded != eval_univariate_fp4(proof.final_coeffs, y)) return false;
            }
        }
    }
    proof.verifier_b3 = metrics.compressions;
    return true;
}

}  // namespace zklut
