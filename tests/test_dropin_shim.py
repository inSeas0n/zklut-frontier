# SPDX-License-Identifier: MIT
"""Drop-in Python shim & `zklut` CLI tests (strictly 0 B GPU)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from zklut_frontier import (
    LayerCertParams,
    ZklutVerificationError,
    __version__,
    emit_layer_lean_cert,
    prove_linear_layer,
    verify_linear_layer,
)
from zklut_frontier.cli import main as cli_main

LEAN_MAX_COMPILE_S = float(os.environ.get("ZKLUT_LEAN_MAX_SECONDS", "5.0"))


@pytest.mark.parametrize("zk_blinded", [False, True])
def test_dropin_prove_and_verify_linear_layer_and_reject_forgery(zk_blinded: bool) -> None:
    assert __version__ == "1.0.0"
    rng = np.random.default_rng(20261216 + int(zk_blinded))
    codes = rng.integers(0, 256, size=(16, 4, 4), dtype=np.uint8)
    x_batch = rng.integers(-64, 65, size=(2, 64), dtype=np.int64)
    gammas = [256, 192, 144, 108]

    bundle = prove_linear_layer(codes, x_batch, gammas, zk_blinded=zk_blinded, seed=123)
    assert bundle.verified is True
    assert bundle.pq_soundness_bits >= 104.0
    assert bundle.basefold_proof_bytes > 0
    assert verify_linear_layer(codes, x_batch, bundle.y_out, gammas, bundle.wh_proof) is True

    # Tampered output MUST fail closed with ZklutVerificationError
    bad_y = bundle.y_out.copy()
    bad_y[0, 0] = (int(bad_y[0, 0]) + 1) % 2130706433
    with pytest.raises(ZklutVerificationError):
        verify_linear_layer(codes, x_batch, bad_y, gammas, bundle.wh_proof)


def test_dropin_emit_layer_lean_cert_and_reject_wrap_overflow(tmp_path: Path) -> None:
    params = LayerCertParams("dropin_smoke_L0", 896, 56, 4, 127, 255, 12)
    res = emit_layer_lean_cert(params, tmp_path, max_seconds=max(LEAN_MAX_COMPILE_S, 10.0))
    assert res.compiled and res.axioms_clean
    assert res.cert_path.is_file()

    # Over-wide layer violating 2 * max_abs_acc < p MUST fail closed
    bad_params = LayerCertParams("overflow_bad", 896, 10000, 8, 127, 255, 12)
    with pytest.raises(ZklutVerificationError):
        emit_layer_lean_cert(bad_params, tmp_path)


def test_zklut_cli_all_subcommands_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc_snd = cli_main(["soundness", "--json"])
    assert rc_snd == 0
    snd = json.loads(capsys.readouterr().out)
    assert snd["rho_half_meets_104bit"] is True
    assert snd["rho_quarter_meets_104bit"] is True
    assert snd["classical_scalar_fp4_log2_err"] > -76.0

    rc_rt = cli_main(["redteam", "--json"])
    assert rc_rt == 0
    rt = json.loads(capsys.readouterr().out)
    assert rt["all_rejected"] is True
    assert rt["rejected"] == 10

    rc_sum = cli_main(["audit-summary", "--json"])
    assert rc_sum == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["manifest_intact"] is True
    assert summary["gpu_vram_bytes"] == 0
    assert summary["z3_sympy_passed"] == 9
    assert summary["redteam_rejected"] == 10
    assert summary["emitted_lean_certs"] == 3

    rc_certs = cli_main(["verify-certs", "--max-seconds", str(max(LEAN_MAX_COMPILE_S, 10.0)), "--json"])
    assert rc_certs == 0
    certs = json.loads(capsys.readouterr().out)
    assert certs["all_passed"] is True
    assert certs["passed"] == 3
