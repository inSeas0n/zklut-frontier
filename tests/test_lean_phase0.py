"""Phase-0 Pure Init-Only Lean 4.37.0 Tower & Negative-Control Gate (0 B GPU)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
NEG_DIR = LEAN_DIR / "neg"

POSITIVE_FILES = [
    "KoalaBearAndK4.lean",
    "WeightedHistogramLogUp.lean",
    "WrapFreeAndSRABounds.lean",
    "AffineBaseFoldSoundness.lean",
    "VerifyAxioms.lean",
]

NEGATIVE_FILES = [
    "neg_t1_wrong_bent_mask.lean",
    "neg_t2_tampered_histogram_bin.lean",
    "neg_t2_oor_codeword_pole.lean",
    "neg_t2_logup_unchunked_wrap_p.lean",
    "neg_t3_sra_leftshift_forgery.lean",
    "neg_t3_rightshift_loose_c_forgery.lean",
    "neg_t4_scalar_fp4_claims_100bit.lean",
    "neg_t4_zk_mask_sum_mismatch.lean",
]

FORBIDDEN_TOKENS = [
    "import Mathlib",
    "sorry",
    "native_decide",
    "Lean.ofReduceBool",
    "grind",
    "axiom ",
]

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _lean_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    return env


def test_lake_build_positive_tower() -> None:
    proc = subprocess.run(
        ["lake", "build"],
        cwd=LEAN_DIR,
        env=_lean_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode == 0, f"lake build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-[\s\S]*?-/", "", src)
    return re.sub(r"--[^\n]*", "", no_block)


@pytest.mark.parametrize("filename", POSITIVE_FILES)
def test_positive_file_hygiene_and_standalone_strict(filename: str) -> None:
    path = LEAN_DIR / filename
    code = _strip_lean_comments(path.read_text(encoding="utf-8"))
    for tok in FORBIDDEN_TOKENS:
        assert tok not in code, f"Forbidden token {tok!r} found in code of {filename}"

    proc = subprocess.run(
        ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(path)],
        cwd=LEAN_DIR,
        env=_lean_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, f"Strict lean check failed on {filename}:\n{proc.stdout}\n{proc.stderr}"


def test_verify_axioms_clean_footprint() -> None:
    path = LEAN_DIR / "VerifyAxioms.lean"
    proc = subprocess.run(
        ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(path)],
        cwd=LEAN_DIR,
        env=_lean_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, f"VerifyAxioms failed:\n{proc.stdout}\n{proc.stderr}"
    out = proc.stdout
    assert "sorryAx" not in out
    assert "Lean.ofReduceBool" not in out
    assert "native_decide" not in out

    lines = [ln.strip() for ln in out.splitlines() if "depends on axioms:" in ln or "does not depend on any axioms" in ln]
    assert len(lines) >= 20, f"Expected >=20 audited theorems in VerifyAxioms, got {len(lines)}:\n{out}"
    for ln in lines:
        m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", ln)
        if m:
            used = {a.strip() for a in m.group(1).split(",") if a.strip()}
            disallowed = used - ALLOWED_AXIOMS
            assert not disallowed, f"Disallowed axioms {disallowed} in: {ln}"


@pytest.mark.parametrize("filename", NEGATIVE_FILES)
def test_negative_controls_fail_elaboration(filename: str) -> None:
    path = NEG_DIR / filename
    assert path.is_file(), f"Missing negative control: {path}"
    proc = subprocess.run(
        ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(path)],
        cwd=LEAN_DIR,
        env=_lean_env(),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 1, f"Expected rc=1 elaboration failure on {filename}, got rc={proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
    combined = proc.stdout + proc.stderr
    assert "unknown module" not in combined.lower()
    assert "expected token" not in combined.lower()
    assert ("error:" in combined) or ("proved that the proposition" in combined)
