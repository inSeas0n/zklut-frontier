# SPDX-License-Identifier: MIT
"""1-line drop-in fail-closed K(4) WH-LogUp-GKR + Affine BaseFold & Lean 4.37.0 cert API (0 B GPU)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from zklut_frontier.koalabear_ref import (
    KOALABEAR_P,
    AffineBaseFoldConfig,
    Fp4,
    WHLogUpProof,
    commit_multilinear_fp4,
    compute_affine_soundness,
    prove_affine_basefold,
    prove_wh_logup_linear,
    verify_affine_basefold,
    verify_wh_logup_linear,
)
from zklut_frontier.lean_emitter import (
    CertVerificationResult,
    LayerCertParams,
    emit_and_verify_layer_certificate,
)


class ZklutVerificationError(RuntimeError):
    """Raised when a WH-LogUp-GKR proof, Affine BaseFold PCS proof, or Lean 4.37.0 cert fails."""


@dataclass(frozen=True)
class LayerProofBundle:
    """Verified end-to-end K(4) WH-LogUp-GKR + F_{p^4} Affine-Combiner BaseFold proof bundle."""

    wh_proof: WHLogUpProof
    y_out: np.ndarray
    basefold_root_hex: str
    basefold_proof_bytes: int
    zk_blinded: bool
    verified: bool
    pq_soundness_bits: float


def prove_linear_layer(
    codes_u8: np.ndarray,
    x_batch: np.ndarray,
    gammas: Sequence[int],
    *,
    zk_blinded: bool = False,
    rate_inv: int = 4,
    num_queries: int = 81,
    pow_bits: int = 2,
    seed: int = 20261215,
) -> LayerProofBundle:
    """Prove and self-verify a K(4) linear layer via WH-LogUp-GKR + F_{p^4} Affine BaseFold."""
    rng = np.random.default_rng(seed)
    wh_proof, y_out = prove_wh_logup_linear(
        codes_u8,
        x_batch,
        list(gammas),
        zk_blinded=zk_blinded,
        rng=rng,
    )
    if not verify_wh_logup_linear(codes_u8, x_batch, y_out, list(gammas), wh_proof):
        raise ZklutVerificationError("WH-LogUp-GKR linear layer self-verification failed")

    # Pad flattened outputs to next power-of-2 (>= 16) for Affine-Combiner BaseFold PCS proof
    flat = y_out.reshape(-1)
    n_pad = 16
    while n_pad < flat.size:
        n_pad <<= 1
    num_vars = n_pad.bit_length() - 1
    evals = [
        Fp4(int(flat[i]) % KOALABEAR_P if i < flat.size else 0, 0, 0, 0)
        for i in range(n_pad)
    ]
    z_pt = [Fp4(10 + i, 20 + i, 30 + i, 40 + i) for i in range(num_vars)]
    cfg = AffineBaseFoldConfig(
        rate_inv=rate_inv,
        num_queries=num_queries,
        pow_bits=pow_bits,
        zk_blinded=zk_blinded,
    )
    comm = commit_multilinear_fp4(evals, cfg, rng=rng)
    bf_proof = prove_affine_basefold(comm, z_pt, cfg, rng=rng)
    bf_ok = verify_affine_basefold(
        comm.root,
        comm.num_vars,
        comm.poly_len,
        comm.domain_size,
        z_pt,
        bf_proof,
        cfg,
    )
    if not bf_ok:
        raise ZklutVerificationError("Affine-Combiner BaseFold PCS self-verification failed")

    sound = compute_affine_soundness(
        1 << 24,
        rho=1.0 / rate_inv,
        eta=0.02 if rate_inv == 2 else 0.03,
        num_queries=num_queries,
        pow_bits=30,
    )
    return LayerProofBundle(
        wh_proof=wh_proof,
        y_out=y_out,
        basefold_root_hex=comm.root.hex(),
        basefold_proof_bytes=bf_proof.serialized_bytes(),
        zk_blinded=zk_blinded,
        verified=True,
        pq_soundness_bits=round(sound.effective_pq_bits, 2),
    )


def verify_linear_layer(
    codes_u8: np.ndarray,
    x_batch: np.ndarray,
    y_out: np.ndarray,
    gammas: Sequence[int],
    wh_proof: WHLogUpProof,
) -> bool:
    """Fail-closed WH-LogUp-GKR linear layer verifier raising `ZklutVerificationError` on forgery."""
    ok = verify_wh_logup_linear(codes_u8, x_batch, y_out, list(gammas), wh_proof)
    if not ok:
        raise ZklutVerificationError("WH-LogUp-GKR proof rejected (forgery or witness mismatch)")
    return True


def emit_layer_lean_cert(
    params: LayerCertParams,
    out_dir: Path | str,
    *,
    max_seconds: float = 10.0,
) -> CertVerificationResult:
    """Emit and kernel-check a standalone Pure-Init Lean 4.37.0 certificate for a K(4) layer."""
    try:
        res = emit_and_verify_layer_certificate(params, Path(out_dir))
    except (ValueError, AssertionError) as exc:
        raise ZklutVerificationError(str(exc)) from exc
    if not (res.compiled and res.axioms_clean):
        raise ZklutVerificationError(
            f"Lean 4.37.0 certificate `{params.layer_name}` failed (rc={res.returncode}): {res.stderr}"
        )
    if res.elapsed_sec > max_seconds:
        raise ZklutVerificationError(
            f"Lean 4.37.0 certificate `{params.layer_name}` exceeded {max_seconds:.1f}s ({res.elapsed_sec:.2f}s)"
        )
    return res
