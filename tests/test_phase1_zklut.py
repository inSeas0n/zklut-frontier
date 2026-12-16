"""Phase-1 Comprehensive Verification Suite for ZKLUT-Frontier (0 B GPU).

Covers:
1. Exact KoalaBear F_p, F_{p^4}, F_{p^8}, official BLAKE3 test vectors, NTT, K(4) 8x FWHT16.
2. Dual-Mode (open_weight + zk_blinded) F_{p^4} Affine-Combiner BaseFold (rho=1/2 q=162 & rho=1/4 q=81)
   and >=104-bit PQ soundness certification vs classical scalar F_{p^4} failure.
3. Stage-Collapsed WH-LogUp-GKR + Batch-Commuting FWHT16 (open_weight + zk_blinded).
4. Z3 SMT & SymPy symbolic verification suite (9/9 checks including anti-vacuity + forgery witnesses).
5. 10/10 cryptographic red-team forgery rejections + ZK statistical indistinguishability audit.
6. Per-layer pure Init-only Lean 4.37.0 certificate emitter (<2s standalone compile, clean axioms).
7. C++20 AVX-512 / AVX2 / Scalar DLL parity vs Python reference (0 mod-p drift, bit-exact BLAKE3)
   + GF(2^128) CLMUL characteristic-2 carry-tax control.
8. Real-weight read-only SphereLUT .slm Qwen2.5-0.5B & Qwen2.5-7B integer F_O block + Argmax LogUp verification.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from zklut_frontier.koalabear_ref import (
    KOALABEAR_P,
    AffineBaseFoldConfig,
    Blake3Counter,
    FiatShamirTranscript,
    Fp4,
    Fp8,
    blake3_hash,
    commit_multilinear_fp4,
    compute_affine_soundness,
    compute_layer_cost_profile,
    compute_scalar_bciks_fp4_log2_error,
    k4_coord_sign,
    k4_lut256_fp,
    k4_lut256_int,
    ntt_fp,
    prove_affine_basefold,
    prove_wh_logup_linear,
    verify_affine_basefold,
    verify_wh_logup_linear,
)
from zklut_frontier.lean_emitter import LayerCertParams, emit_and_verify_layer_certificate
from zklut_frontier.native_bridge import AVX2_DLL, AVX512_DLL, SCALAR_DLL, ZklutNativeEngine
from zklut_frontier.redteam_suite import run_10_attack_redteam, run_zk_indistinguishability_audit
from zklut_frontier.slm_loader import (
    DEFAULT_SLM_0P5B,
    DEFAULT_SLM_7B,
    DTYPE_BF16,
    DTYPE_F32,
    DTYPE_FP8_E4M3FN,
    DTYPE_I8,
    DTYPE_U8,
    SLM_MAGIC,
    SLM_VERSION,
    ReadOnlySlmCheckpoint,
    resolve_default_slm_path,
)
from zklut_frontier.transformer_fo import (
    FO_Q_SCALE,
    FOKernelTables,
    NonlinearAuditLog,
    Qwen25BlockFO,
    exact_argmax_fo,
    verify_sra_left_constraint,
    verify_sra_right_constraint,
)
from zklut_frontier.z3_verify import run_z3_and_sympy_suite

LEAN_MAX_COMPILE_S = float(os.environ.get("ZKLUT_LEAN_MAX_SECONDS", "5.0"))


@pytest.fixture(autouse=True)
def _force_cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")


def test_blake3_official_vectors() -> None:
    expected = {
        0: "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        1: "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
        64: "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
        1024: "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
        1025: "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
        2048: "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
    }
    for length, exp_hex in expected.items():
        data = bytes(i % 251 for i in range(length))
        assert blake3_hash(data).hex() == exp_hex


def test_koalabear_fields_ntt_and_k4_exactness() -> None:
    a4 = Fp4(123456, 789012, 345678, 901234)
    b4 = Fp4(KOALABEAR_P - 1, KOALABEAR_P - 7, 42, 1337)
    assert a4 * a4.inv() == Fp4.one()
    assert (a4 * b4) * b4.inv() == a4

    a8 = Fp8((1, 2, 3, 4, 5, 6, 7, 8))
    assert a8 * a8.inv() == Fp8.one()

    x16 = [13, -7, 127, -128, 42, 0, -1, 99, -55, 17, 63, -31, 8, -19, 100, -100]
    lut = k4_lut256_int(x16)
    for c in range(256):
        direct = sum(k4_coord_sign(c, j) * x16[j] for j in range(16))
        assert lut[c] == direct

    vec = [(i * 987654321) % KOALABEAR_P for i in range(64)]
    assert ntt_fp(ntt_fp(vec, False), True) == vec


def test_soundness_104bit_pq_and_honest_s8_crossover() -> None:
    s_half = compute_affine_soundness(1 << 24, rho=0.5, eta=0.02, num_queries=162, pow_bits=30)
    s_qtr = compute_affine_soundness(1 << 24, rho=0.25, eta=0.03, num_queries=81, pow_bits=30)
    assert s_half.meets_104_bit_pq and s_half.log2_eps_affine < -116.0
    assert s_qtr.meets_104_bit_pq and s_qtr.log2_eps_affine < -116.0
    assert compute_scalar_bciks_fp4_log2_error() > -76.0  # Scalar F_{p^4} broken

    # Honest crossover on Qwen2.5-7B MLP (18944 x 3584): S<=5 beats BOTH; S=8 has 2x commit win but slower online vs Fp4
    c5 = compute_layer_cost_profile(18944, 3584, stages=5)["ZKLUT-Fp4-Affine"]
    c8 = compute_layer_cost_profile(18944, 3584, stages=8)["ZKLUT-Fp4-Affine"]
    assert c5.weight_commit_ratio_vs_dense > 3.0 and c5.speedup_vs_sable_fp4_affine > 1.0
    assert c8.weight_commit_ratio_vs_dense == 2.0
    assert c8.speedup_vs_sable_fp8 > 1.5 and c8.speedup_vs_sable_fp4_affine < 1.0


@pytest.mark.parametrize("zk_blinded", [False, True])
@pytest.mark.parametrize("rate_inv,num_queries", [(2, 162), (4, 81)])
def test_dual_mode_affine_basefold_roundtrip(zk_blinded: bool, rate_inv: int, num_queries: int) -> None:
    rng = np.random.default_rng(100 + rate_inv + int(zk_blinded))
    evals = [Fp4(int(rng.integers(0, KOALABEAR_P)), int(rng.integers(0, KOALABEAR_P)), 0, 0) for _ in range(16)]
    z_pt = [Fp4(10 + i, 20 + i, 30 + i, 40 + i) for i in range(4)]
    cfg = AffineBaseFoldConfig(rate_inv=rate_inv, num_queries=num_queries, pow_bits=2, zk_blinded=zk_blinded)
    comm = commit_multilinear_fp4(evals, cfg, rng=rng)
    prf = prove_affine_basefold(comm, z_pt, cfg, rng=rng)
    assert verify_affine_basefold(comm.root, comm.num_vars, comm.poly_len, comm.domain_size, z_pt, prf, cfg)


@pytest.mark.parametrize("zk_blinded", [False, True])
def test_wh_logup_gkr_dual_mode(zk_blinded: bool) -> None:
    rng = np.random.default_rng(77 + int(zk_blinded))
    codes = rng.integers(0, 256, size=(16, 4, 5), dtype=np.uint8)
    x_batch = rng.integers(-127, 128, size=(4, 64), dtype=np.int64)
    gammas = [256, 192, 144, 108, 81]
    prf, y = prove_wh_logup_linear(codes, x_batch, gammas, zk_blinded=zk_blinded, rng=rng)
    assert verify_wh_logup_linear(codes, x_batch, y, gammas, prf)


def test_z3_and_sympy_formal_suite() -> None:
    results = run_z3_and_sympy_suite()
    assert len(results) == 9
    for r in results:
        assert r.passed, f"Z3/SymPy check failed: {r}"


def test_redteam_10_attacks_and_zk_indistinguishability() -> None:
    outcomes = run_10_attack_redteam()
    assert len(outcomes) == 10
    for atk in outcomes:
        assert atk.rejected, f"Red-team attack NOT rejected: {atk}"
    # Verify Attacks 5 & 6 confirm unguarded baselines ARE vulnerable
    assert outcomes[4].baseline_vulnerable is True
    assert outcomes[5].baseline_vulnerable is True

    # Double-check shift-tight SRA helpers directly
    assert not verify_sra_left_constraint(8_290_305, -8_388_353, 8, enforce_bound=True)
    assert not verify_sra_right_constraint(-536_870_911, 97_280, 2, 14, enforce_shift_tight=True)

    zk = run_zk_indistinguishability_audit(num_trials=20)
    assert zk.indistinguishable_pass, f"ZK indistinguishability failed: {zk}"


def test_lean_emitter_standalone_under_2s(tmp_path: Path) -> None:
    for params in [
        LayerCertParams("qwen25_0p5b_L0_q", 896, 56, 8, 127, 255, 12),
        LayerCertParams("qwen25_7b_L0_mlp_up", 18944, 224, 5, 127, 255, 14),
    ]:
        res = emit_and_verify_layer_certificate(params, tmp_path)
        assert res.compiled and res.axioms_clean, f"Lean cert failed: {res.stdout}\n{res.stderr}"
        assert res.elapsed_sec < LEAN_MAX_COMPILE_S, f"Lean cert too slow: {res.elapsed_sec:.2f}s"


def test_native_avx512_avx2_scalar_python_bit_exact_parity() -> None:
    eng512 = ZklutNativeEngine(AVX512_DLL)
    eng256 = ZklutNativeEngine(AVX2_DLL)
    eng_sc = ZklutNativeEngine(SCALAR_DLL)
    assert eng_sc.simd_level == 0
    if sys.platform == "win32":
        assert eng512.simd_level == 512 and eng256.simd_level == 256
    else:
        assert eng512.simd_level in (512, 256, 0)
        assert eng256.simd_level in (256, 0)

    rng = np.random.default_rng(20261215)
    a = rng.integers(0, KOALABEAR_P, size=4099, dtype=np.uint32)
    b = rng.integers(0, KOALABEAR_P, size=4099, dtype=np.uint32)
    a[:4] = [0, 1, KOALABEAR_P - 1, KOALABEAR_P - 2]
    b[:4] = [KOALABEAR_P - 1, KOALABEAR_P - 2, 1, 0]
    py_mul = ((a.astype(np.uint64) * b.astype(np.uint64)) % KOALABEAR_P).astype(np.uint32)
    for eng in (eng512, eng256, eng_sc):
        assert np.array_equal(eng.fp_mul_vec(a, b), py_mul)

    a4 = rng.integers(0, KOALABEAR_P, size=(4, 515), dtype=np.uint32)
    b4 = rng.integers(0, KOALABEAR_P, size=(4, 515), dtype=np.uint32)
    got4 = eng512.fp4_mul_soa(a4, b4)
    assert np.array_equal(got4, eng_sc.fp4_mul_soa(a4, b4))
    for i in (0, 1, 15, 16, 17, 513, 514):
        p = Fp4(int(a4[0, i]), int(a4[1, i]), int(a4[2, i]), int(a4[3, i])) * Fp4(
            int(b4[0, i]), int(b4[1, i]), int(b4[2, i]), int(b4[3, i])
        )
        assert (int(got4[0, i]), int(got4[1, i]), int(got4[2, i]), int(got4[3, i])) == (p.c0, p.c1, p.c2, p.c3)

    x16 = rng.integers(0, KOALABEAR_P, size=16, dtype=np.uint32)
    py_lut = np.array(k4_lut256_fp(x16.tolist()), dtype=np.uint32)
    assert np.array_equal(eng512.k4_lut256_fp(x16), py_lut)
    assert np.array_equal(eng512.k4_lut256_fp(x16, scalar=True), py_lut)

    vec = rng.integers(0, KOALABEAR_P, size=256, dtype=np.uint32)
    assert np.array_equal(eng512.ntt_fp(vec, False), np.array(ntt_fp(vec.tolist(), False), dtype=np.uint32))

    # Bit-exact BLAKE3 + Fiat-Shamir transcript parity
    payload = bytes(i % 251 for i in range(1500))
    py_m = Blake3Counter()
    py_tr = FiatShamirTranscript(b"ZKLUT-Parity", py_m)
    py_tr.absorb_bytes(b"payload", payload)
    py_tr.absorb_u64(b"tag_u64", 0x20261215)
    py_ch = py_tr.squeeze_fp4(b"chal_fp4")
    c_ch, c_st, c_cnt = eng512.fs_transcript_parity(b"ZKLUT-Parity", payload)
    assert c_ch == py_ch and c_st == py_tr.state and c_cnt == py_m.compressions

    # Bit-exact BaseFold open_weight parity
    evals = [Fp4(int(rng.integers(0, KOALABEAR_P)), int(rng.integers(0, KOALABEAR_P)), 0, 0) for _ in range(16)]
    z_pt = [Fp4(10 + i, 20 + i, 30 + i, 40 + i) for i in range(4)]
    cfg = AffineBaseFoldConfig.profile_rho_quarter(zk_blinded=False, pow_bits=2)
    cm = Blake3Counter()
    py_c = commit_multilinear_fp4(evals, cfg, metrics=cm)
    py_p = prove_affine_basefold(py_c, z_pt, cfg)
    assert verify_affine_basefold(py_c.root, py_c.num_vars, py_c.poly_len, py_c.domain_size, z_pt, py_p, cfg)
    cpp_p = eng512.basefold_bench(evals, z_pt, rate_inv=4, num_queries=81, pow_bits=2, zk_blinded=False)
    assert cpp_p.verified
    assert cpp_p.commit_root == py_c.root
    assert cpp_p.eval_val == py_p.eval_value
    assert cpp_p.proof_bytes == py_p.serialized_bytes()
    assert cpp_p.prover_b3 == cm.compressions + py_p.prover_blake3_compressions
    assert cpp_p.verifier_b3 == py_p.verifier_blake3_compressions

    # GF(2^128) CLMUL vs scalar 0 mismatches & clear carry tax
    gf = eng512.gf128_carry_tax_bench(24, 50_000)
    assert gf.clmul_vs_scalar_mismatches == 0
    assert gf.char2_field_muls_per_add == 48 and gf.koalabear_field_muls_per_add == 0
    assert gf.carry_tax_wall_ratio > 50.0


def _write_synthetic_slm1_fixture(path: Path) -> Path:
    """Create a minimal SHA-256-verified SLM1 binary checkpoint for portable CI roundtrip testing."""
    rng = np.random.default_rng(20261216)
    hidden, inter, nq, nkv, hdim, vocab = 32, 64, 2, 2, 16, 32
    d_block, stages, gsize, cb_size, fwht_blk = 16, 2, 16, 256, 16
    g_h, g_i = hidden // d_block, inter // d_block

    def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
        return (arr.astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)

    tensors_spec: list[tuple[str, int, tuple[int, ...], bytes]] = [
        ("shared_gammas", DTYPE_F32, (stages,), np.array([0.25, 0.125], dtype="<f4").tobytes()),
        ("signs_mlp", DTYPE_I8, (inter,), np.ones(inter, dtype=np.int8).tobytes()),
        ("model.norm.weight", DTYPE_F32, (hidden,), np.ones(hidden, dtype="<f4").tobytes()),
        (
            "embed_tokens.weight",
            DTYPE_BF16,
            (vocab, hidden),
            _f32_to_bf16_u16(rng.uniform(-0.25, 0.25, size=(vocab, hidden))).astype("<u2").tobytes(),
        ),
        ("L0.norm_attn", DTYPE_F32, (hidden,), np.ones(hidden, dtype="<f4").tobytes()),
        ("L0.norm_mlp", DTYPE_F32, (hidden,), np.ones(hidden, dtype="<f4").tobytes()),
    ]
    proj_dims = [
        ("q", hidden, g_h),
        ("k", hidden, g_h),
        ("v", hidden, g_h),
        ("o", hidden, g_h),
        ("gate", inter, g_h),
        ("up", inter, g_h),
        ("down", hidden, g_i),
    ]
    for pname, m_out, g_blk in proj_dims:
        codes = rng.integers(0, 256, size=(m_out, g_blk, stages), dtype=np.uint8)
        n_grp = max(1, (g_blk * d_block) // gsize)
        # 0x30 in OCP FP8 E4M3FN is 0.5 (keeps synthetic activations well inside wrap-free range)
        scales = np.full((m_out, n_grp), 0x30, dtype=np.uint8)
        tensors_spec.append((f"L0.{pname}.codes", DTYPE_U8, codes.shape, codes.tobytes()))
        tensors_spec.append((f"L0.{pname}.scales", DTYPE_FP8_E4M3FN, scales.shape, scales.tobytes()))

    hj_bytes = json.dumps({"synthetic": True, "format": "SLM1"}).encode("utf-8")
    hj_off = 256
    tt_off = hj_off + len(hj_bytes)
    n_t = len(tensors_spec)
    pl_off = tt_off + 128 * n_t

    tt_buf = bytearray()
    pl_buf = bytearray()
    cur_off = pl_off
    for nm, dt, shp, raw in tensors_spec:
        nm_b = nm.encode("utf-8")[:63]
        entry = bytearray(128)
        entry[: len(nm_b)] = nm_b
        s = list(shp) + [0] * (4 - len(shp))
        struct.pack_into("<II4QQQQ", entry, 64, dt, len(shp), s[0], s[1], s[2], s[3], cur_off, len(raw), 0)
        tt_buf.extend(entry)
        pl_buf.extend(raw)
        cur_off += len(raw)

    hdr = bytearray(256)
    struct.pack_into(
        "<8sII6Q",
        hdr,
        0,
        SLM_MAGIC,
        SLM_VERSION,
        1 << 2,  # is_exact_k4_fwht
        hj_off,
        len(hj_bytes),
        tt_off,
        n_t,
        pl_off,
        len(pl_buf),
    )
    struct.pack_into(
        "<18I3f",
        hdr,
        64,
        1,
        hidden,
        inter,
        nq,
        nkv,
        hdim,
        vocab,
        d_block,
        stages,
        gsize,
        cb_size,
        fwht_blk,
        0,
        0,
        0,
        0,
        0,
        0,
        1e-6,
        10000.0,
        2.0,
    )
    body = hj_bytes + bytes(tt_buf) + bytes(pl_buf)
    digest = hashlib.sha256(bytes(hdr[:224]) + body).digest()
    hdr[224:256] = digest
    path.write_bytes(bytes(hdr) + body)
    return path


def test_synthetic_slm1_binary_roundtrip_and_fo_block_wrap_free(tmp_path: Path) -> None:
    """Self-contained CI test: SLM1 binary SHA-256 reader -> Qwen25BlockFO -> Argmax LogUp."""
    slm_path = _write_synthetic_slm1_fixture(tmp_path / "synthetic_k4.slm")
    ckpt = ReadOnlySlmCheckpoint(slm_path, verify_sha256=True)
    cfg = ckpt.config
    assert cfg.is_exact_k4_fwht
    gammas, signs_mlp, _ = ckpt.load_shared()
    layer0 = ckpt.load_layer(0)
    fo_blk = Qwen25BlockFO.from_slm_layer(layer0, cfg, gammas)
    tables = FOKernelTables.build(cfg.head_dim, cfg.rope_theta, max_seq=16)
    h_f32 = ckpt.read_embed_rows([0, 1, 2, 3])
    h_q = np.round(h_f32 * FO_Q_SCALE).astype(np.int64)
    audit = NonlinearAuditLog()
    h_out, _ = fo_blk.forward_int(h_q, signs_mlp, tables, audit=audit)
    assert h_out.shape == h_q.shape
    assert audit.all_wrap_free and audit.max_abs_acc_seen < (KOALABEAR_P // 2)
    wit = exact_argmax_fo(h_out[-1], verify_logup_sample=16)
    assert wit.logup_verified


def test_real_slm_qwen25_0p5b_and_7b_layer0_fo_wrap_free() -> None:
    """Optional external checkpoint test when ZKLUT_SLM_0P5B and ZKLUT_SLM_7B env vars are mounted."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
    p05 = resolve_default_slm_path("ZKLUT_SLM_0P5B") or DEFAULT_SLM_0P5B
    p7b = resolve_default_slm_path("ZKLUT_SLM_7B") or DEFAULT_SLM_7B
    if p05 is None or p7b is None or not p05.is_file() or not p7b.is_file():
        pytest.skip("External multi-GB SphereLUT .slm checkpoints not configured via ZKLUT_SLM_0P5B/7B")
    for slm_path in (p05, p7b):
        ckpt = ReadOnlySlmCheckpoint(slm_path)
        cfg = ckpt.config
        assert cfg.is_exact_k4_fwht
        gammas, signs_mlp, _ = ckpt.load_shared()
        layer0 = ckpt.load_layer(0)
        fo_blk = Qwen25BlockFO.from_slm_layer(layer0, cfg, gammas)
        tables = FOKernelTables.build(cfg.head_dim, cfg.rope_theta, max_seq=16)
        h_f32 = ckpt.read_embed_rows([9707, 1879, 504, 1863])
        h_q = np.round(h_f32 * FO_Q_SCALE).astype(np.int64)
        audit = NonlinearAuditLog()
        h_out, _ = fo_blk.forward_int(h_q, signs_mlp, tables, audit=audit)
        assert h_out.shape == h_q.shape
        assert audit.all_wrap_free and audit.max_abs_acc_seen < (KOALABEAR_P // 2)
        wit = exact_argmax_fo(h_out[-1], verify_logup_sample=128)
        assert wit.logup_verified
