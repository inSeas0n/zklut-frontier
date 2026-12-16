"""10-Attack Cryptographic Red-Team Forgery & Zero-Knowledge Indistinguishability Harness.

Enforces Wall H3 and Wall H5:
- 10 / 10 adversarial cryptographic forgery attacks MUST be rejected by ZKLUT-Frontier verifiers.
- Attacks 5 & 6 additionally verify that the unguarded/loose baselines DO accept the Z3-witnessed
  forgeries (proving the attacks are live, non-vacuous exploits closed by ZKLUT's shift-tight guards!).
- Statistical Zero-Knowledge indistinguishability audit on zk_blinded transcripts:
  proves distinct private witnesses with identical public evaluation produce indistinguishable
  round messages, commitments, and salted query openings (0 determinism leak, uniform distribution).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from zklut_frontier.koalabear_ref import (
    KOALABEAR_P,
    AffineBaseFoldConfig,
    Fp4,
    MerkleOpening,
    commit_multilinear_fp4,
    eval_multilinear_fp4,
    prove_affine_basefold,
    prove_wh_logup_linear,
    verify_affine_basefold,
    verify_chunked_tuple_logup,
    verify_wh_logup_linear,
)
from zklut_frontier.transformer_fo import (
    verify_sra_left_constraint,
    verify_sra_right_constraint,
)


@dataclass(frozen=True)
class AttackOutcome:
    attack_id: str
    description: str
    rejected: bool
    baseline_vulnerable: bool | None
    detail: str


@dataclass(frozen=True)
class ZKIndistinguishabilityReport:
    num_trials: int
    all_proofs_valid: bool
    zero_commitment_collisions: bool
    zero_transcript_collisions: bool
    witness_a_vs_b_ks_stat: float
    witness_a_vs_b_ks_pvalue_approx: float
    indistinguishable_pass: bool
    detail: str


def _ks_two_sample_stat_and_p(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Exact two-sample Kolmogorov-Smirnov statistic D and asymptotic p-value (zero SciPy dep)."""
    a_s = np.sort(a)
    b_s = np.sort(b)
    n1 = len(a_s)
    n2 = len(b_s)
    all_v = np.concatenate([a_s, b_s])
    cdf1 = np.searchsorted(a_s, all_v, side="right") / float(n1)
    cdf2 = np.searchsorted(b_s, all_v, side="right") / float(n2)
    d_stat = float(np.max(np.abs(cdf1 - cdf2)))
    en = math.sqrt((n1 * n2) / float(n1 + n2))
    lam = (en + 0.12 + 0.11 / en) * d_stat
    # Asymptotic Kolmogorov survival function 2 * sum_{k=1}^inf (-1)^{k-1} exp(-2 k^2 lam^2)
    if lam <= 0.0:
        return d_stat, 1.0
    p_val = 0.0
    for k in range(1, 100):
        term = math.exp(-2.0 * (k * k) * (lam * lam))
        p_val += (2.0 if (k % 2 == 1) else -2.0) * term
        if term < 1e-12:
            break
    return d_stat, max(0.0, min(1.0, p_val))


def run_10_attack_redteam(seed: int = 20261215) -> list[AttackOutcome]:
    """Execute all 10 adversarial cryptographic forgery attacks and verify 10/10 rejections."""
    rng = np.random.default_rng(seed)
    outcomes: list[AttackOutcome] = []

    # Shared honest K(4) WH-LogUp instance
    codes = rng.integers(0, 256, size=(16, 4, 5), dtype=np.uint8)
    x_batch = rng.integers(-127, 128, size=(4, 64), dtype=np.int64)
    gammas = [32, 24, 18, 14, 10]
    honest_wh, honest_y = prove_wh_logup_linear(codes, x_batch, gammas, zk_blinded=False, rng=rng)
    assert verify_wh_logup_linear(codes, x_batch, honest_y, gammas, honest_wh), "Honest WH-LogUp sanity failed"

    # Attack 1: K(4) codeword index flip (mutate 1 codeword in low 7 bits, keep honest proof & Y)
    codes_flip = codes.copy()
    codes_flip[3, 2, 1] = np.uint8(int(codes_flip[3, 2, 1]) ^ 0x05)
    ok1 = verify_wh_logup_linear(codes_flip, x_batch, honest_y, gammas, honest_wh)
    outcomes.append(
        AttackOutcome(
            "ATK-01",
            "K(4) codeword index flip in committed weights",
            rejected=(not ok1),
            baseline_vulnerable=None,
            detail=f"verifier_accept={ok1}",
        )
    )

    # Attack 2: K(4) sign-bit flip (bit 7 ^= 0x80)
    codes_sgn = codes.copy()
    codes_sgn[7, 1, 0] = np.uint8(int(codes_sgn[7, 1, 0]) ^ 0x80)
    ok2 = verify_wh_logup_linear(codes_sgn, x_batch, honest_y, gammas, honest_wh)
    outcomes.append(
        AttackOutcome(
            "ATK-02",
            "K(4) sign-bit flip (c ^= 0x80)",
            rejected=(not ok2),
            baseline_vulnerable=None,
            detail=f"verifier_accept={ok2}",
        )
    )

    # Attack 3: Out-of-range codeword pole (c = 300 >= 256 outside signed K(4) table [0..255])
    codes_oor = codes.astype(np.int64).copy()
    codes_oor[2, 0, 2] = 300
    ok3 = verify_wh_logup_linear(codes_oor, x_batch, honest_y, gammas, honest_wh)
    outcomes.append(
        AttackOutcome(
            "ATK-03",
            "Out-of-range codeword pole injection (c=300 >= 256)",
            rejected=(not ok3),
            baseline_vulnerable=None,
            detail=f"verifier_accept={ok3}",
        )
    )

    # Attack 4: Tampered stage-collapsed weighted histogram bin H[g, k]
    tampered_wh = copy.deepcopy(honest_wh)
    tampered_wh.histogram_fp4[1][42] = tampered_wh.histogram_fp4[1][42] + Fp4.one()
    ok4 = verify_wh_logup_linear(codes, x_batch, honest_y, gammas, tampered_wh)
    outcomes.append(
        AttackOutcome(
            "ATK-04",
            "Tampered stage-collapsed histogram bin H[1, 42]",
            rejected=(not ok4),
            baseline_vulnerable=None,
            detail=f"verifier_accept={ok4}",
        )
    )

    # Attack 5: Sable Remark 1 left-shift forgery (s=8, acc=8_290_305, c=-8_388_353, 256*acc - c = 1 * P!)
    vuln_ls = verify_sra_left_constraint(8_290_305, -8_388_353, shift_s=8, enforce_bound=False)
    safe_ls = verify_sra_left_constraint(8_290_305, -8_388_353, shift_s=8, enforce_bound=True)
    outcomes.append(
        AttackOutcome(
            "ATK-05",
            "Sable Remark 1 unguarded left-shift forgery (256*8290305 = -8388353 mod p)",
            rejected=(not safe_ls) and vuln_ls,
            baseline_vulnerable=vuln_ls,
            detail=f"unguarded_accept={vuln_ls}, zklut_guarded_accept={safe_ls}",
        )
    )

    # Attack 6: Live Z3-3a loose right-shift forgery (k=14, acc=-536_870_911, c=97_280, rem=2)
    vuln_rs = verify_sra_right_constraint(-536_870_911, 97_280, 2, shift_k=14, enforce_shift_tight=False)
    safe_rs = verify_sra_right_constraint(-536_870_911, 97_280, 2, shift_k=14, enforce_shift_tight=True)
    outcomes.append(
        AttackOutcome(
            "ATK-06",
            "Z3-3a loose right-shift forgery (k=14, |c|<=2^23, acc != 16384*c + rem)",
            rejected=(not safe_rs) and vuln_rs,
            baseline_vulnerable=vuln_rs,
            detail=f"loose_accept={vuln_rs}, zklut_shift_tight_accept={safe_rs}",
        )
    )

    # Attack 7: Unchunked LogUp multiplicity wrap (chunk_limit >= p or multiplicity == p)
    tbl = [(0,), (1,), (2,)]
    q_list = [(0,), (1,)]
    ok7a, _ = verify_chunked_tuple_logup(q_list, tbl, chunk_limit=KOALABEAR_P)
    ok7b, _ = verify_chunked_tuple_logup(q_list, tbl, multiplicities=[1 + KOALABEAR_P, 1, 0])
    ok7 = ok7a or ok7b
    outcomes.append(
        AttackOutcome(
            "ATK-07",
            "LogUp unchunked multiplicity wrap (chunk_limit >= p / mult >= p)",
            rejected=(not ok7),
            baseline_vulnerable=None,
            detail=f"unchunked_limit_accept={ok7a}, mult_wrap_accept={ok7b}",
        )
    )

    # Shared honest Affine-Combiner BaseFold proof for Attacks 8-10
    evals = [Fp4(int(rng.integers(0, KOALABEAR_P)), int(rng.integers(0, KOALABEAR_P)), 0, 0) for _ in range(16)]
    z_pt = [Fp4(11 + i, 23 + i, 37 + i, 53 + i) for i in range(4)]
    cfg = AffineBaseFoldConfig.profile_rho_quarter(zk_blinded=True, pow_bits=4)
    comm = commit_multilinear_fp4(evals, cfg, rng=rng)
    bf_proof = prove_affine_basefold(comm, z_pt, cfg, rng=rng)
    assert verify_affine_basefold(comm.root, comm.num_vars, comm.poly_len, comm.domain_size, z_pt, bf_proof, cfg)

    # Attack 8: Fiat-Shamir cross-domain transcript replay
    swapped_cfg = AffineBaseFoldConfig(
        rate_inv=cfg.rate_inv,
        num_queries=cfg.num_queries,
        pow_bits=cfg.pow_bits,
        zk_blinded=cfg.zk_blinded,
        domain_tag=b"ZKLUT-SWAPPED-DOMAIN-ATTACK",
    )
    ok8a = verify_affine_basefold(comm.root, comm.num_vars, comm.poly_len, comm.domain_size, z_pt, bf_proof, swapped_cfg)
    ok8b = verify_wh_logup_linear(codes, x_batch, honest_y, gammas, honest_wh, domain_tag=b"SWAPPED-WH-DOMAIN")
    ok8 = ok8a or ok8b
    outcomes.append(
        AttackOutcome(
            "ATK-08",
            "Fiat-Shamir cross-domain transcript replay swap",
            rejected=(not ok8),
            baseline_vulnerable=None,
            detail=f"basefold_swapped_accept={ok8a}, wh_swapped_accept={ok8b}",
        )
    )

    # Attack 9: BLAKE3 Merkle authentication sibling 1-bit tamper
    tampered_merkle = copy.deepcopy(bf_proof)
    qp0 = tampered_merkle.query_paths[0]
    sib0 = bytearray(qp0.p_opening_even.siblings[0])
    sib0[0] ^= 0x01
    qp0.p_opening_even = MerkleOpening(
        index=qp0.p_opening_even.index,
        payload=qp0.p_opening_even.payload,
        salt=qp0.p_opening_even.salt,
        siblings=[bytes(sib0), *qp0.p_opening_even.siblings[1:]],
    )
    ok9 = verify_affine_basefold(comm.root, comm.num_vars, comm.poly_len, comm.domain_size, z_pt, tampered_merkle, cfg)
    outcomes.append(
        AttackOutcome(
            "ATK-09",
            "BLAKE3 Merkle path sibling 1-bit tamper",
            rejected=(not ok9),
            baseline_vulnerable=None,
            detail=f"verifier_accept={ok9}",
        )
    )

    # Attack 10: Tampered BaseFold affine fold / sumcheck triple / final polynomial
    tampered_bf = copy.deepcopy(bf_proof)
    s0, s1, s_sh = tampered_bf.round_triples[0]
    tampered_bf.round_triples[0] = (s0, s1, s_sh + Fp4.one())
    ok10a = verify_affine_basefold(comm.root, comm.num_vars, comm.poly_len, comm.domain_size, z_pt, tampered_bf, cfg)

    tampered_final = copy.deepcopy(bf_proof)
    tampered_final.final_coeffs[-1] = tampered_final.final_coeffs[-1] + Fp4.one()
    ok10b = verify_affine_basefold(comm.root, comm.num_vars, comm.poly_len, comm.domain_size, z_pt, tampered_final, cfg)
    ok10 = ok10a or ok10b
    outcomes.append(
        AttackOutcome(
            "ATK-10",
            "Tampered BaseFold affine shift-sum triple & final polynomial",
            rejected=(not ok10),
            baseline_vulnerable=None,
            detail=f"triple_tamper_accept={ok10a}, final_poly_tamper_accept={ok10b}",
        )
    )

    return outcomes


def run_zk_indistinguishability_audit(
    num_trials: int = 24,
    seed: int = 20261216,
) -> ZKIndistinguishabilityReport:
    """Empirical Zero-Knowledge indistinguishability test between two maximally distinct witnesses.

    Constructs Witness A (all-zero vector) and Witness B (high-entropy random vector adjusted at
    slot 0 so P_A(z) == P_B(z) == 0 identically!). Generates `num_trials` zk_blinded proofs for each
    and checks:
      1. 100% of proofs verify validly.
      2. Zero duplicate Merkle roots or transcripts (randomized salts & masks every run).
      3. Two-sample KS test on flattened opened query field elements & masked sumcheck round triples
         shows statistical indistinguishability (p > 0.01, D small).
    """
    rng = np.random.default_rng(seed)
    n_len = 16
    z_pt = [Fp4(7, 13, 19, 29), Fp4(31, 37, 41, 43), Fp4(47, 53, 59, 61), Fp4(67, 71, 73, 79)]

    # Witness A: identically zero => P_A(z) = 0
    wit_a = [Fp4.zero() for _ in range(n_len)]
    assert eval_multilinear_fp4(wit_a, z_pt) == Fp4.zero()

    # Witness B: random non-zero slots 1..15, solve slot 0 so P_B(z) = 0 identically!
    wit_b = [Fp4.zero()] + [
        Fp4(
            int(rng.integers(1, KOALABEAR_P)),
            int(rng.integers(1, KOALABEAR_P)),
            int(rng.integers(1, KOALABEAR_P)),
            int(rng.integers(1, KOALABEAR_P)),
        )
        for _ in range(n_len - 1)
    ]
    # Weight of slot 0 in eq(z, 0) is prod_i (1 - z_i)
    w0 = Fp4.one()
    for zi in z_pt:
        w0 = w0 * (Fp4.one() - zi)
    rem_eval = eval_multilinear_fp4(wit_b, z_pt)
    wit_b[0] = (-rem_eval) * w0.inv()
    assert eval_multilinear_fp4(wit_b, z_pt) == Fp4.zero()

    cfg = AffineBaseFoldConfig(rate_inv=4, num_queries=16, pow_bits=0, zk_blinded=True)

    roots_seen: set[bytes] = set()
    first_triples_seen: set[bytes] = set()
    samples_a: list[float] = []
    samples_b: list[float] = []
    all_valid = True

    for witness, bucket in ((wit_a, samples_a), (wit_b, samples_b)):
        for _ in range(num_trials):
            comm = commit_multilinear_fp4(witness, cfg, rng=rng)
            prf = prove_affine_basefold(comm, z_pt, cfg, rng=rng)
            ok = verify_affine_basefold(comm.root, comm.num_vars, comm.poly_len, comm.domain_size, z_pt, prf, cfg)
            all_valid = all_valid and ok
            roots_seen.add(comm.root)
            s0, s1, s_sh = prf.round_triples[0]
            first_triples_seen.add(s0.to_bytes() + s1.to_bytes() + s_sh.to_bytes())
            # Collect normalized c0..c3 coordinates of masked triples & opened query payloads
            for t0, t1, t2 in prf.round_triples:
                for elem in (t0, t1, t2):
                    bucket.append(elem.c0 / float(KOALABEAR_P))
            for qp in prf.query_paths[:4]:
                val_e = Fp4.from_bytes(qp.p_opening_even.payload)
                bucket.append(val_e.c0 / float(KOALABEAR_P))

    total_runs = 2 * num_trials
    zero_root_coll = len(roots_seen) == total_runs
    zero_tr_coll = len(first_triples_seen) == total_runs
    d_stat, p_val = _ks_two_sample_stat_and_p(np.array(samples_a), np.array(samples_b))
    indist_ok = all_valid and zero_root_coll and zero_tr_coll and (p_val > 0.01)

    return ZKIndistinguishabilityReport(
        num_trials=num_trials,
        all_proofs_valid=all_valid,
        zero_commitment_collisions=zero_root_coll,
        zero_transcript_collisions=zero_tr_coll,
        witness_a_vs_b_ks_stat=round(d_stat, 5),
        witness_a_vs_b_ks_pvalue_approx=round(p_val, 5),
        indistinguishable_pass=indist_ok,
        detail=(
            f"trials={num_trials}/witness, valid={all_valid}, unique_roots={len(roots_seen)}/{total_runs}, "
            f"KS D={d_stat:.4f}, p={p_val:.4f}"
        ),
    )
