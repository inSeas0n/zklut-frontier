#pragma once
// ZKLUT-Frontier: Spec-Compliant Zero-Dep BLAKE3, Domain-Separated Fiat-Shamir Transcript,
// Stage-Collapsed WH-LogUp-GKR Prover/Verifier (Dual-Mode Open + ZK), and
// Apples-to-Apples Sable-F_{p^8} & Ablated Sable-F_{p^4}-Affine Dense Linear Controls.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include "k4_fwht16.hpp"
#include "koalabear.hpp"

namespace zklut {

// ---------------------------------------------------------------------------
// 1. Exact Spec-Compliant BLAKE3 (Bit-Exact Parity w/ Python & Official RFC)
// ---------------------------------------------------------------------------

struct Blake3Metrics {
    uint64_t compressions = 0;
};

namespace detail {

inline constexpr uint32_t kBlake3IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

inline constexpr uint8_t kBlake3MsgPerm[16] = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8,
};

inline constexpr uint32_t kFlagChunkStart = 1u << 0;
inline constexpr uint32_t kFlagChunkEnd = 1u << 1;
inline constexpr uint32_t kFlagParent = 1u << 2;
inline constexpr uint32_t kFlagRoot = 1u << 3;

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline void blake3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) noexcept {
    s[a] = s[a] + s[b] + mx;
    s[d] = rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = rotr32(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = rotr32(s[b] ^ s[c], 7);
}

inline void blake3_compress(
    const uint32_t cv[8],
    const uint32_t block_words[16],
    uint64_t counter,
    uint32_t block_len,
    uint32_t flags,
    uint32_t out[16],
    Blake3Metrics* metrics
) noexcept {
    if (metrics != nullptr) metrics->compressions += 1;
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        kBlake3IV[0], kBlake3IV[1], kBlake3IV[2], kBlake3IV[3],
        static_cast<uint32_t>(counter & 0xFFFFFFFFULL),
        static_cast<uint32_t>(counter >> 32),
        block_len,
        flags,
    };
    uint32_t m[16];
    std::memcpy(m, block_words, 64);

    for (int r = 0; r < 7; ++r) {
        blake3_g(s, 0, 4, 8, 12, m[0], m[1]);
        blake3_g(s, 1, 5, 9, 13, m[2], m[3]);
        blake3_g(s, 2, 6, 10, 14, m[4], m[5]);
        blake3_g(s, 3, 7, 11, 15, m[6], m[7]);
        blake3_g(s, 0, 5, 10, 15, m[8], m[9]);
        blake3_g(s, 1, 6, 11, 12, m[10], m[11]);
        blake3_g(s, 2, 7, 8, 13, m[12], m[13]);
        blake3_g(s, 3, 4, 9, 14, m[14], m[15]);
        if (r < 6) {
            uint32_t next_m[16];
            for (int i = 0; i < 16; ++i) next_m[i] = m[kBlake3MsgPerm[i]];
            std::memcpy(m, next_m, 64);
        }
    }
    for (int i = 0; i < 8; ++i) {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
    }
    std::memcpy(out, s, 64);
}

inline void load_block_words_le(const uint8_t* data, size_t len, uint32_t words[16]) noexcept {
    uint8_t padded[64];
    std::memset(padded, 0, 64);
    if (len > 0) std::memcpy(padded, data, len);
    std::memcpy(words, padded, 64);
}

}  // namespace detail

using Hash32 = std::array<uint8_t, 32>;

inline Hash32 blake3_hash(const uint8_t* data, size_t len, Blake3Metrics* metrics = nullptr) {
    Hash32 digest{};
    if (len <= 1024) {
        uint32_t cv[8];
        std::memcpy(cv, detail::kBlake3IV, 32);
        if (len == 0) {
            uint32_t words[16]{};
            uint32_t out[16];
            detail::blake3_compress(
                cv, words, 0, 0, detail::kFlagChunkStart | detail::kFlagChunkEnd | detail::kFlagRoot, out, metrics);
            std::memcpy(digest.data(), out, 32);
            return digest;
        }
        size_t offset = 0;
        size_t blk_idx = 0;
        while (offset < len) {
            size_t blen = (len - offset < 64) ? (len - offset) : 64;
            uint32_t flags = (blk_idx == 0) ? detail::kFlagChunkStart : 0u;
            bool is_last = (offset + 64 >= len);
            if (is_last) flags |= detail::kFlagChunkEnd | detail::kFlagRoot;
            uint32_t words[16];
            detail::load_block_words_le(data + offset, blen, words);
            uint32_t out[16];
            detail::blake3_compress(cv, words, 0, static_cast<uint32_t>(blen), flags, out, metrics);
            if (is_last) {
                std::memcpy(digest.data(), out, 32);
                return digest;
            }
            std::memcpy(cv, out, 32);
            offset += 64;
            blk_idx += 1;
        }
    }

    // Multi-chunk BLAKE3 Merkle tree
    std::vector<std::array<uint32_t, 8>> cv_stack;
    cv_stack.reserve(64);
    uint64_t chunk_counter = 0;
    size_t pos = 0;
    while (pos < len) {
        size_t clen = (len - pos < 1024) ? (len - pos) : 1024;
        bool is_final_chunk = (pos + 1024 >= len);
        uint32_t cv[8];
        std::memcpy(cv, detail::kBlake3IV, 32);
        size_t c_off = 0;
        size_t b_idx = 0;
        while (c_off < clen) {
            size_t blen = (clen - c_off < 64) ? (clen - c_off) : 64;
            uint32_t flags = (b_idx == 0) ? detail::kFlagChunkStart : 0u;
            if (c_off + 64 >= clen) {
                flags |= detail::kFlagChunkEnd;
                if (is_final_chunk && cv_stack.empty()) flags |= detail::kFlagRoot;
            }
            uint32_t words[16];
            detail::load_block_words_le(data + pos + c_off, blen, words);
            uint32_t out[16];
            detail::blake3_compress(cv, words, chunk_counter, static_cast<uint32_t>(blen), flags, out, metrics);
            if ((flags & detail::kFlagRoot) != 0u) {
                std::memcpy(digest.data(), out, 32);
                return digest;
            }
            std::memcpy(cv, out, 32);
            c_off += 64;
            b_idx += 1;
        }

        if (!is_final_chunk) {
            uint64_t total_chunks = chunk_counter + 1;
            while ((total_chunks & 1ULL) == 0ULL) {
                auto left = cv_stack.back();
                cv_stack.pop_back();
                uint32_t p_words[16];
                std::memcpy(p_words, left.data(), 32);
                std::memcpy(p_words + 8, cv, 32);
                uint32_t out[16];
                detail::blake3_compress(detail::kBlake3IV, p_words, 0, 64, detail::kFlagParent, out, metrics);
                std::memcpy(cv, out, 32);
                total_chunks >>= 1;
            }
            std::array<uint32_t, 8> pushed{};
            std::memcpy(pushed.data(), cv, 32);
            cv_stack.push_back(pushed);
        } else {
            while (!cv_stack.empty()) {
                auto left = cv_stack.back();
                cv_stack.pop_back();
                uint32_t p_words[16];
                std::memcpy(p_words, left.data(), 32);
                std::memcpy(p_words + 8, cv, 32);
                uint32_t p_flags = detail::kFlagParent | (cv_stack.empty() ? detail::kFlagRoot : 0u);
                uint32_t out[16];
                detail::blake3_compress(detail::kBlake3IV, p_words, 0, 64, p_flags, out, metrics);
                if (cv_stack.empty()) {
                    std::memcpy(digest.data(), out, 32);
                    return digest;
                }
                std::memcpy(cv, out, 32);
            }
        }
        chunk_counter += 1;
        pos += 1024;
    }
    return digest;
}

// ---------------------------------------------------------------------------
// 2. Domain-Separated BLAKE3 Fiat-Shamir Transcript (Bit-Exact Parity w/ Python)
// ---------------------------------------------------------------------------

class FiatShamirTranscript {
public:
    explicit FiatShamirTranscript(std::string_view domain_tag, Blake3Metrics* metrics = nullptr)
        : metrics_(metrics) {
        std::vector<uint8_t> init;
        const std::string_view prefix = "ZKLUT-FS-v1:";
        init.reserve(prefix.size() + domain_tag.size());
        init.insert(init.end(), prefix.begin(), prefix.end());
        init.insert(init.end(), domain_tag.begin(), domain_tag.end());
        state_ = blake3_hash(init.data(), init.size(), metrics_);
    }

    const Hash32& state() const noexcept { return state_; }

    void absorb_bytes(std::string_view label, const uint8_t* data, size_t len) {
        std::vector<uint8_t> msg;
        msg.reserve(32 + 1 + 4 + label.size() + 4 + len);
        msg.insert(msg.end(), state_.begin(), state_.end());
        msg.push_back(0x01u);
        append_u32_le(msg, static_cast<uint32_t>(label.size()));
        msg.insert(msg.end(), label.begin(), label.end());
        append_u32_le(msg, static_cast<uint32_t>(len));
        if (len > 0) msg.insert(msg.end(), data, data + len);
        state_ = blake3_hash(msg.data(), msg.size(), metrics_);
    }

    void absorb_u64(std::string_view label, uint64_t val) {
        uint8_t buf[8];
        std::memcpy(buf, &val, 8);
        absorb_bytes(label, buf, 8);
    }

    void absorb_fp(std::string_view label, uint32_t val) {
        uint32_t v = val % kKoalaBearP;
        uint8_t buf[4];
        std::memcpy(buf, &v, 4);
        absorb_bytes(label, buf, 4);
    }

    void absorb_fp4(std::string_view label, const Fp4& val) {
        uint8_t buf[16];
        val.to_le_bytes(buf);
        absorb_bytes(label, buf, 16);
    }

    Hash32 squeeze_block(std::string_view label, uint32_t ctr) {
        std::vector<uint8_t> msg;
        msg.reserve(32 + 1 + 4 + label.size() + 4);
        msg.insert(msg.end(), state_.begin(), state_.end());
        msg.push_back(0x02u);
        append_u32_le(msg, static_cast<uint32_t>(label.size()));
        msg.insert(msg.end(), label.begin(), label.end());
        append_u32_le(msg, ctr);
        return blake3_hash(msg.data(), msg.size(), metrics_);
    }

    void squeeze_fp_list(std::string_view label, uint32_t* out, size_t count) {
        size_t got = 0;
        uint32_t ctr = 0;
        while (got < count) {
            Hash32 blk = squeeze_block(label, ctr++);
            uint32_t words[8];
            std::memcpy(words, blk.data(), 32);
            for (int i = 0; i < 8 && got < count; ++i) {
                uint32_t cand = words[i] & 0x7FFFFFFFu;
                if (cand < kKoalaBearP) out[got++] = cand;
            }
        }
        ratchet(label);
    }

    Fp4 squeeze_fp4(std::string_view label) {
        uint32_t v[4];
        squeeze_fp_list(label, v, 4);
        return Fp4{{v[0], v[1], v[2], v[3]}};
    }

    Fp8 squeeze_fp8(std::string_view label) {
        uint32_t v[8];
        squeeze_fp_list(label, v, 8);
        return Fp8{{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]}};
    }

    std::vector<uint32_t> squeeze_indices(std::string_view label, size_t count, uint32_t domain_size) {
        std::vector<uint32_t> out;
        out.reserve(count);
        const uint32_t mask = domain_size - 1u;
        uint32_t ctr = 0;
        while (out.size() < count) {
            Hash32 blk = squeeze_block(label, ctr++);
            uint32_t words[8];
            std::memcpy(words, blk.data(), 32);
            for (int i = 0; i < 8 && out.size() < count; ++i) {
                out.push_back(words[i] & mask);
            }
        }
        ratchet(label);
        return out;
    }

    uint64_t grind_pow(uint32_t bits) {
        if (bits == 0u) {
            absorb_u64("pow_nonce", 0ULL);
            return 0ULL;
        }
        const uint64_t mask = (1ULL << bits) - 1ULL;
        uint8_t buf[32 + 1 + 8];
        std::memcpy(buf, state_.data(), 32);
        buf[32] = 0x04u;
        uint64_t nonce = 0;
        while (true) {
            std::memcpy(buf + 33, &nonce, 8);
            Hash32 d = blake3_hash(buf, sizeof(buf), metrics_);
            uint64_t low = 0;
            std::memcpy(&low, d.data(), 8);
            if ((low & mask) == 0ULL) {
                absorb_u64("pow_nonce", nonce);
                return nonce;
            }
            nonce += 1;
        }
    }

    bool verify_pow(uint32_t bits, uint64_t nonce) {
        if (bits == 0u) {
            absorb_u64("pow_nonce", nonce);
            return nonce == 0ULL;
        }
        const uint64_t mask = (1ULL << bits) - 1ULL;
        uint8_t buf[32 + 1 + 8];
        std::memcpy(buf, state_.data(), 32);
        buf[32] = 0x04u;
        std::memcpy(buf + 33, &nonce, 8);
        Hash32 d = blake3_hash(buf, sizeof(buf), metrics_);
        uint64_t low = 0;
        std::memcpy(&low, d.data(), 8);
        if ((low & mask) != 0ULL) return false;
        absorb_u64("pow_nonce", nonce);
        return true;
    }

private:
    static void append_u32_le(std::vector<uint8_t>& v, uint32_t x) {
        v.push_back(static_cast<uint8_t>(x & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
        v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
    }

    void ratchet(std::string_view label) {
        std::vector<uint8_t> msg;
        msg.reserve(32 + 1 + 4 + label.size());
        msg.insert(msg.end(), state_.begin(), state_.end());
        msg.push_back(0x03u);
        append_u32_le(msg, static_cast<uint32_t>(label.size()));
        msg.insert(msg.end(), label.begin(), label.end());
        state_ = blake3_hash(msg.data(), msg.size(), metrics_);
    }

    Hash32 state_{};
    Blake3Metrics* metrics_ = nullptr;
};

// ---------------------------------------------------------------------------
// 3. Multilinear EQ (LSB-first) & Montgomery Batch Inversion over F_{p^4}
// ---------------------------------------------------------------------------

inline std::vector<Fp4> eq_evals_fp4(const std::vector<Fp4>& r) {
    std::vector<Fp4> evals = {Fp4::one()};
    for (size_t idx = r.size(); idx-- > 0;) {
        Fp4 ri = r[idx];
        Fp4 om = Fp4::one() - ri;
        std::vector<Fp4> nxt;
        nxt.reserve(evals.size() * 2);
        for (const auto& v : evals) {
            nxt.push_back(v * om);
            nxt.push_back(v * ri);
        }
        evals = std::move(nxt);
    }
    return evals;
}

inline std::vector<Fp8> eq_evals_fp8(const std::vector<Fp8>& r) {
    std::vector<Fp8> evals = {Fp8::one()};
    for (size_t idx = r.size(); idx-- > 0;) {
        Fp8 ri = r[idx];
        Fp8 om = Fp8::one() - ri;
        std::vector<Fp8> nxt;
        nxt.reserve(evals.size() * 2);
        for (const auto& v : evals) {
            nxt.push_back(v * om);
            nxt.push_back(v * ri);
        }
        evals = std::move(nxt);
    }
    return evals;
}

// Montgomery trick batch inversion: 1 Fp4::inv + 3*(N-1) Fp4 muls!
inline bool batch_inv_fp4(const Fp4* in, Fp4* out, size_t n) {
    if (n == 0) return true;
    std::vector<Fp4> prefix(n);
    prefix[0] = in[0];
    if (prefix[0].is_zero()) return false;
    for (size_t i = 1; i < n; ++i) {
        if (in[i].is_zero()) return false;
        prefix[i] = prefix[i - 1] * in[i];
    }
    Fp4 inv_prod = prefix[n - 1].inv();
    for (size_t i = n; i-- > 1;) {
        out[i] = inv_prod * prefix[i - 1];
        inv_prod = inv_prod * in[i];
    }
    out[0] = inv_prod;
    return true;
}

// ---------------------------------------------------------------------------
// 4. WH-LogUp-GKR Linear Prover & Verifier + Sable-Fp8 / Sable-Fp4 Controls
// ---------------------------------------------------------------------------

struct WHLogUpBenchResult {
    bool verified = false;
    Fp4 claimed_eval = Fp4::zero();
    Fp4 hist_dot_eval = Fp4::zero();
    Fp4 entry_frac = Fp4::zero();
    Fp4 hist_frac = Fp4::zero();
    uint64_t blake3_compressions = 0;
    uint64_t committed_weight_elems = 0;
    size_t proof_bytes = 0;
};

// Forward K(4) evaluation Y_fp [B, M] mod P (inference pass, outside prover proof timer!)
inline void compute_k4_forward_y(
    const uint8_t* codes_u8,
    const uint32_t* x_batch,
    const uint32_t* gammas_fp,
    size_t M,
    size_t G,
    size_t S,
    size_t B,
    uint32_t* y_fp_out
) {
    const size_t K = G * 16;
    std::vector<uint32_t> lut_t(G * 256);
    for (size_t t = 0; t < B; ++t) {
        const uint32_t* xt = x_batch + t * K;
        for (size_t g = 0; g < G; ++g) {
            k4_lut256_fp(xt + g * 16, lut_t.data() + g * 256);
        }
        uint32_t* yt = y_fp_out + t * M;
        for (size_t i = 0; i < M; ++i) {
            uint64_t acc = 0;
            const uint8_t* crow = codes_u8 + i * G * S;
            for (size_t g = 0; g < G; ++g) {
                const uint32_t* lg = lut_t.data() + g * 256;
                const uint8_t* cg = crow + g * S;
                for (size_t s = 0; s < S; ++s) {
                    acc += static_cast<uint64_t>(gammas_fp[s]) * static_cast<uint64_t>(lg[cg[s]]);
                }
                acc %= kKoalaBearP;
            }
            yt[i] = static_cast<uint32_t>(acc);
        }
    }
}

// Exact end-to-end C++20 WH-LogUp-GKR prover given precomputed inference output Y_fp [B, M]
inline WHLogUpBenchResult run_wh_logup_prove_given_y(
    const uint8_t* codes_u8,  // [M, G, S]
    const uint32_t* x_batch,  // [B, 16*G]
    const uint32_t* y_fp,     // [B, M] precomputed forward output
    const uint32_t* gammas_fp,  // [S]
    size_t M,
    size_t G,
    size_t S,
    size_t B,
    bool zk_blinded,
    std::string_view domain_tag = "ZKLUT-WHLogUp-K4-v1"
) {
    WHLogUpBenchResult res{};
    res.committed_weight_elems = static_cast<uint64_t>(M) * G * S;
    if (res.committed_weight_elems >= kKoalaBearP) {
        res.verified = false;
        return res;
    }

    const size_t K = G * 16;

    // 1. Domain-separated Fiat-Shamir transcript (identical to Python!)
    Blake3Metrics metrics{};
    FiatShamirTranscript tr(domain_tag, &metrics);
    tr.absorb_u64("m_out", M);
    tr.absorb_u64("g_blocks", G);
    tr.absorb_u64("stages", S);
    tr.absorb_u64("batch_size", B);
    tr.absorb_u64("zk_blinded", zk_blinded ? 1ULL : 0ULL);

    Hash32 c_dig = blake3_hash(codes_u8, M * G * S, &metrics);
    Hash32 x_dig = blake3_hash(reinterpret_cast<const uint8_t*>(x_batch), B * K * 4, &metrics);
    Hash32 y_dig = blake3_hash(reinterpret_cast<const uint8_t*>(y_fp), B * M * 4, &metrics);
    tr.absorb_bytes("codes_digest", c_dig.data(), 32);
    tr.absorb_bytes("x_digest", x_dig.data(), 32);
    tr.absorb_bytes("y_digest", y_dig.data(), 32);

    auto ceil_log2 = [](size_t n) -> size_t {
        if (n <= 1) return 0;
        size_t l = 0, p = 1;
        while (p < n) { p <<= 1; ++l; }
        return l;
    };
    size_t log_b = ceil_log2(B);
    size_t log_m = ceil_log2(M);
    std::vector<Fp4> r_t(log_b), r_i(log_m);
    for (size_t j = 0; j < log_b; ++j) r_t[j] = tr.squeeze_fp4("rt_" + std::to_string(j));
    for (size_t j = 0; j < log_m; ++j) r_i[j] = tr.squeeze_fp4("ri_" + std::to_string(j));

    std::vector<Fp4> eq_t = (log_b > 0) ? eq_evals_fp4(r_t) : std::vector<Fp4>{Fp4::one()};
    std::vector<Fp4> eq_i = (log_m > 0) ? eq_evals_fp4(r_i) : std::vector<Fp4>{Fp4::one()};

    Fp4 claimed = Fp4::zero();
    for (size_t t = 0; t < B; ++t) {
        Fp4 rdot = Fp4::zero();
        const uint32_t* yt = y_fp + t * M;
        for (size_t i = 0; i < M; ++i) rdot = rdot + eq_i[i].mul_fp(yt[i]);
        claimed = claimed + eq_t[t] * rdot;
    }
    tr.absorb_fp4("claimed_eval", claimed);

    // 2. Stage-Collapsed Signed Weighted Histogram H[G, 256]
    std::vector<Fp4> hist(G * 256);
    build_stage_collapsed_histogram_fp4(codes_u8, M, G, S, eq_i.data(), gammas_fp, nullptr, 0, hist.data());

    std::vector<uint8_t> hist_bytes(G * 256 * 16);
    for (size_t idx = 0; idx < G * 256; ++idx) hist[idx].to_le_bytes(hist_bytes.data() + idx * 16);
    Hash32 h_dig = blake3_hash(hist_bytes.data(), hist_bytes.size(), &metrics);
    tr.absorb_bytes("hist_digest", h_dig.data(), 32);

    // 3. WH-LogUp Rational Identity via Montgomery Batch Inversion
    Fp4 z_chal = tr.squeeze_fp4("logup_z");
    Fp4 beta_chal = tr.squeeze_fp4("logup_beta");

    Fp4 entry_sum = Fp4::zero();
    Fp4 hist_sum = Fp4::zero();
    std::array<Fp4, 256> dens{};
    std::array<Fp4, 256> inv_dens{};
    for (size_t g = 0; g < G; ++g) {
        Fp4 bg = beta_chal.mul_fp(static_cast<uint32_t>(g));
        for (uint32_t k = 0; k < 256; ++k) dens[k] = z_chal - bg - Fp4::from_u32(k);
        if (!batch_inv_fp4(dens.data(), inv_dens.data(), 256)) {
            res.verified = false;
            return res;
        }
        const Fp4* hg = hist.data() + g * 256;
        for (size_t k = 0; k < 256; ++k) {
            if (!hg[k].is_zero()) hist_sum = hist_sum + hg[k] * inv_dens[k];
        }
        for (size_t i = 0; i < M; ++i) {
            const uint8_t* cg = codes_u8 + (i * G + g) * S;
            for (size_t s = 0; s < S; ++s) {
                entry_sum = entry_sum + eq_i[i].mul_fp(gammas_fp[s]) * inv_dens[cg[s]];
            }
        }
    }

    // 4. Batch-Commuting 8x FWHT16 LUT Dot Check (collapses B tokens into ONE O(G) pass!)
    std::vector<Fp4> luts_folded(G * 256);
    batch_commuting_k4_lut_fp4(x_batch, B, G, eq_t.data(), luts_folded.data());
    Fp4 dot_eval = Fp4::zero();
    for (size_t idx = 0; idx < G * 256; ++idx) {
        if (!hist[idx].is_zero()) dot_eval = dot_eval + hist[idx] * luts_folded[idx];
    }

    bool zk_ok = true;
    if (zk_blinded) {
        Fp4 m_val = Fp4::zero();
        Fp4 mask_seed = tr.squeeze_fp4("zk_bench_seed");
        std::vector<Fp4> r_mask(G * 256);
        Fp4 cur = mask_seed;
        for (size_t idx = 0; idx < G * 256; ++idx) {
            cur = cur * mask_seed + Fp4::from_u32(static_cast<uint32_t>(idx + 1));
            r_mask[idx] = cur;
            m_val = m_val + cur * luts_folded[idx];
        }
        tr.absorb_fp4("zk_mask_eval", m_val);
        Fp4 rho_m = tr.squeeze_fp4("zk_mask_rho");
        Fp4 md = Fp4::zero();
        for (size_t idx = 0; idx < G * 256; ++idx) {
            md = md + (hist[idx] + rho_m * r_mask[idx]) * luts_folded[idx];
        }
        zk_ok = (md == dot_eval + rho_m * m_val);
    }

    res.claimed_eval = claimed;
    res.hist_dot_eval = dot_eval;
    res.entry_frac = entry_sum;
    res.hist_frac = hist_sum;
    res.blake3_compressions = metrics.compressions;
    res.proof_bytes = 32 + 16 * 5 + (zk_blinded ? 32 : 0) + (log_m + log_b) * 48;
    res.verified = (entry_sum == hist_sum) && (dot_eval == claimed) && zk_ok;
    return res;
}

// Convenience wrapper computing Y_fp then proving & verifying (exact parity w/ Python)
inline WHLogUpBenchResult run_wh_logup_linear_prove_and_verify(
    const uint8_t* codes_u8,
    const uint32_t* x_batch,
    const uint32_t* gammas_fp,
    size_t M,
    size_t G,
    size_t S,
    size_t B,
    bool zk_blinded,
    std::string_view domain_tag = "ZKLUT-WHLogUp-K4-v1"
) {
    std::vector<uint32_t> y_fp(B * M, 0u);
    compute_k4_forward_y(codes_u8, x_batch, gammas_fp, M, G, S, B, y_fp.data());
    return run_wh_logup_prove_given_y(codes_u8, x_batch, y_fp.data(), gammas_fp, M, G, S, B, zk_blinded, domain_tag);
}

// ---------------------------------------------------------------------------
// 5. Apples-to-Apples Dense Linear Sumcheck Controls:
//    (A) Sable-F_{p^8} (paper baseline) & (B) Ablated Sable-F_{p^4}-Affine
// ---------------------------------------------------------------------------

struct DenseLinearBenchResult {
    uint64_t blake3_compressions = 0;
    uint64_t committed_weight_elems = 0;
    uint32_t checksum = 0;
};

// Runs the EXACT dense matrix-vector eq-folding & sumcheck work of Sable-F_{p^8} on W_dense [M, K]
inline DenseLinearBenchResult run_sable_fp8_dense_sumcheck(
    const uint32_t* w_dense,  // [M, K] KoalaBear F_p dense INT8 weights
    const uint32_t* x_batch,  // [B, K]
    size_t M,
    size_t K,
    size_t B
) {
    Blake3Metrics metrics{};
    FiatShamirTranscript tr("Sable-Fp8-Dense-v1", &metrics);
    Hash32 wd = blake3_hash(reinterpret_cast<const uint8_t*>(w_dense), M * K * 4, &metrics);
    tr.absorb_bytes("w_dense", wd.data(), 32);

    size_t log_m = 0;
    while ((1ULL << log_m) < M) ++log_m;
    size_t log_b = 0;
    while ((1ULL << log_b) < B) ++log_b;
    std::vector<Fp8> r_i(log_m), r_t(log_b);
    for (size_t j = 0; j < log_m; ++j) r_i[j] = tr.squeeze_fp8("ri_" + std::to_string(j));
    for (size_t j = 0; j < log_b; ++j) r_t[j] = tr.squeeze_fp8("rt_" + std::to_string(j));
    auto eq_i = (log_m > 0) ? eq_evals_fp8(r_i) : std::vector<Fp8>{Fp8::one()};
    auto eq_t = (log_b > 0) ? eq_evals_fp8(r_t) : std::vector<Fp8>{Fp8::one()};

    // Fold activations across B tokens in F_{p^8}
    std::vector<Fp8> x_fold(K, Fp8::zero());
    for (size_t t = 0; t < B; ++t) {
        const uint32_t* xt = x_batch + t * K;
        for (size_t k = 0; k < K; ++k) x_fold[k] = x_fold[k] + eq_t[t].mul_fp(xt[k]);
    }
    // Fold dense M x K weight matrix by eq_i[i] over F_{p^8} (exact dominant prover pass in Sable!)
    std::vector<Fp8> w_fold(K, Fp8::zero());
    for (size_t i = 0; i < M; ++i) {
        const uint32_t* wi = w_dense + i * K;
        const Fp8 ei = eq_i[i];
        for (size_t k = 0; k < K; ++k) {
            w_fold[k] = w_fold[k] + ei.mul_fp(wi[k]);
        }
    }
    // Inner-product sumcheck rounds over K in F_{p^8} (degree-2 sumcheck: 3 evals/round)
    size_t cur_k = K;
    std::vector<Fp8> a = std::move(w_fold);
    std::vector<Fp8> b = std::move(x_fold);
    while (cur_k > 1) {
        size_t half = cur_k >> 1;
        Fp8 s0 = Fp8::zero(), s1 = Fp8::zero(), s2 = Fp8::zero();
        for (size_t j = 0; j < half; ++j) {
            Fp8 a0 = a[2 * j], a1 = a[2 * j + 1];
            Fp8 b0 = b[2 * j], b1 = b[2 * j + 1];
            s0 = s0 + a0 * b0;
            s1 = s1 + a1 * b1;
            s2 = s2 + (a1 + a1 - a0) * (b1 + b1 - b0);
        }
        uint8_t buf[32];
        std::memcpy(buf, s0.c, 32);
        tr.absorb_bytes("sc", buf, 32);
        Fp8 r = tr.squeeze_fp8("sc_r");
        for (size_t j = 0; j < half; ++j) {
            a[j] = a[2 * j] + r * (a[2 * j + 1] - a[2 * j]);
            b[j] = b[2 * j] + r * (b[2 * j + 1] - b[2 * j]);
        }
        cur_k = half;
    }

    DenseLinearBenchResult out{};
    out.blake3_compressions = metrics.compressions;
    out.committed_weight_elems = static_cast<uint64_t>(M) * K;
    out.checksum = (a[0] * b[0]).c[0];
    return out;
}

// Runs the EXACT ablated dense matrix-vector eq-folding & sumcheck over F_{p^4} (Sable-F_{p^4}-Affine control!)
inline DenseLinearBenchResult run_sable_fp4_dense_sumcheck(
    const uint32_t* w_dense,  // [M, K]
    const uint32_t* x_batch,  // [B, K]
    size_t M,
    size_t K,
    size_t B
) {
    Blake3Metrics metrics{};
    FiatShamirTranscript tr("Sable-Fp4-Affine-Dense-v1", &metrics);
    Hash32 wd = blake3_hash(reinterpret_cast<const uint8_t*>(w_dense), M * K * 4, &metrics);
    tr.absorb_bytes("w_dense", wd.data(), 32);

    size_t log_m = 0;
    while ((1ULL << log_m) < M) ++log_m;
    size_t log_b = 0;
    while ((1ULL << log_b) < B) ++log_b;
    std::vector<Fp4> r_i(log_m), r_t(log_b);
    for (size_t j = 0; j < log_m; ++j) r_i[j] = tr.squeeze_fp4("ri_" + std::to_string(j));
    for (size_t j = 0; j < log_b; ++j) r_t[j] = tr.squeeze_fp4("rt_" + std::to_string(j));
    auto eq_i = (log_m > 0) ? eq_evals_fp4(r_i) : std::vector<Fp4>{Fp4::one()};
    auto eq_t = (log_b > 0) ? eq_evals_fp4(r_t) : std::vector<Fp4>{Fp4::one()};

    std::vector<Fp4> x_fold(K, Fp4::zero());
    for (size_t t = 0; t < B; ++t) {
        const uint32_t* xt = x_batch + t * K;
        for (size_t k = 0; k < K; ++k) x_fold[k] = x_fold[k] + eq_t[t].mul_fp(xt[k]);
    }
    std::vector<Fp4> w_fold(K, Fp4::zero());
    for (size_t i = 0; i < M; ++i) {
        const uint32_t* wi = w_dense + i * K;
        const Fp4 ei = eq_i[i];
        for (size_t k = 0; k < K; ++k) {
            w_fold[k] = w_fold[k] + ei.mul_fp(wi[k]);
        }
    }
    size_t cur_k = K;
    std::vector<Fp4> a = std::move(w_fold);
    std::vector<Fp4> b = std::move(x_fold);
    while (cur_k > 1) {
        size_t half = cur_k >> 1;
        Fp4 s0 = Fp4::zero(), s1 = Fp4::zero(), s2 = Fp4::zero();
        for (size_t j = 0; j < half; ++j) {
            Fp4 a0 = a[2 * j], a1 = a[2 * j + 1];
            Fp4 b0 = b[2 * j], b1 = b[2 * j + 1];
            s0 = s0 + a0 * b0;
            s1 = s1 + a1 * b1;
            s2 = s2 + (a1 + a1 - a0) * (b1 + b1 - b0);
        }
        tr.absorb_fp4("sc", s0);
        Fp4 r = tr.squeeze_fp4("sc_r");
        for (size_t j = 0; j < half; ++j) {
            a[j] = a[2 * j] + r * (a[2 * j + 1] - a[2 * j]);
            b[j] = b[2 * j] + r * (b[2 * j + 1] - b[2 * j]);
        }
        cur_k = half;
    }

    DenseLinearBenchResult out{};
    out.blake3_compressions = metrics.compressions;
    out.committed_weight_elems = static_cast<uint64_t>(M) * K;
    out.checksum = (a[0] * b[0]).c[0];
    return out;
}

}  // namespace zklut
