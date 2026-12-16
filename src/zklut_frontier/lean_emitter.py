"""Per-Layer Pure Init-Only Lean 4.37.0 Proof-Carrying Parameter Certificate Emitter.

Emits standalone, zero-Mathlib, zero-sorryAx, zero-native_decide, zero-grind Lean 4.37.0
certificates for any transformer K(4) layer tuple (m, G, S, max_x, scale_bits, shift_k)
and optionally kernel-verifies them via `lean -D warningAsError=true -D warn.sorry=true`.
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from zklut_frontier.koalabear_ref import KOALABEAR_P

ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
FORBIDDEN_TOKENS: tuple[str, ...] = (
    "import Mathlib",
    "sorry",
    "native_decide",
    "Lean.ofReduceBool",
    "grind",
    "axiom ",
)


@dataclass(frozen=True)
class LayerCertParams:
    layer_name: str
    m_out: int
    g_blocks: int
    stages: int
    max_abs_x: int
    max_abs_scale_or_gamma: int
    shift_k: int
    sra_left_a_max: int = 1 << 23  # 8,388,608
    sra_right_acc_bound: int = 1 << 29  # 536,870,912

    @property
    def max_abs_acc(self) -> int:
        # 16 lanes per K(4) block * G blocks * max_x * max_scale_gamma (or stage-collapsed bound)
        return 16 * self.g_blocks * self.max_abs_x * self.max_abs_scale_or_gamma

    @property
    def total_logup_entries(self) -> int:
        return self.m_out * self.g_blocks * self.stages

    @property
    def shift_multiplier(self) -> int:
        return 1 << self.shift_k

    @property
    def right_shift_c_bound(self) -> int:
        return self.sra_right_acc_bound // self.shift_multiplier


@dataclass(frozen=True)
class CertVerificationResult:
    layer_name: str
    cert_path: Path
    compiled: bool
    returncode: int
    elapsed_sec: float
    axioms_clean: bool
    axioms_lines: list[str]
    stdout: str
    stderr: str


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = "L_" + cleaned
    return cleaned


def render_layer_certificate_lean(params: LayerCertParams) -> str:
    """Render a standalone pure Init-only Lean 4.37.0 certificate for a single K(4) layer.

    Proves:
    1. Wrap-free K(4) accumulation: 2 * max_abs_acc < koalaBearP, and mod-p congruence => Int equality.
    2. Chunked LogUp guard: M * G * S < koalaBearP (no multiplicity wrap mod p).
    3. Shift-tight right-shift anti-forgery (T3): |acc| < 2^29, |2^k * c| <= 2^29, 0 <= rem < 2^k
       => acc = 2^k * c + rem identically over Int.
    4. Guarded left-shift anti-forgery (Sable Remark 1): |2^k * acc| <= A_max, |c| <= A_max
       => 2^k * acc = c identically over Int.
    5. Automated `#print axioms` footer for every certified theorem.
    """
    if not (0 <= params.shift_k <= 14):
        raise ValueError(f"shift_k={params.shift_k} outside [0, 14]")
    if params.max_abs_acc * 2 >= KOALABEAR_P:
        raise ValueError(
            f"Layer {params.layer_name} violates wrap-free bound: 2 * {params.max_abs_acc} >= {KOALABEAR_P}"
        )
    if params.total_logup_entries >= KOALABEAR_P:
        raise ValueError(
            f"Layer {params.layer_name} requires LogUp chunking: M*G*S={params.total_logup_entries} >= {KOALABEAR_P}"
        )

    ns = f"ZKLUT.Cert.{_sanitize_ident(params.layer_name)}"
    max_acc = params.max_abs_acc
    n_entries = params.total_logup_entries
    s_mul = params.shift_multiplier
    a_max = params.sra_left_a_max
    r_bound = params.sra_right_acc_bound

    return f"""/-
  SPDX-License-Identifier: CC0-1.0
  Auto-emitted Pure Init-Only Lean 4.37.0 Layer Certificate for `{params.layer_name}`.
  Parameters: m_out={params.m_out}, G={params.g_blocks}, S={params.stages},
              max_x={params.max_abs_x}, max_scale_gamma={params.max_abs_scale_or_gamma},
              shift_k={params.shift_k} (2^k={s_mul}).
  Zero Mathlib, zero sorryAx, zero native_decide, zero grind.
-/

namespace {ns}

def koalaBearP : Nat := {KOALABEAR_P}
def mOut : Nat := {params.m_out}
def gBlocks : Nat := {params.g_blocks}
def nStages : Nat := {params.stages}
def maxAbsX : Nat := {params.max_abs_x}
def maxScaleGamma : Nat := {params.max_abs_scale_or_gamma}
def maxAbsAcc : Nat := 16 * gBlocks * maxAbsX * maxScaleGamma
def shiftK : Nat := {params.shift_k}
def shiftMul : Int := {s_mul}

theorem mod_eq_implies_int_eq (p a b q : Int)
    (hp : p > 0)
    (hlo : -p < a - b)
    (hhi : a - b < p)
    (hdiv : a - b = q * p) :
    a = b := by
  have hq0 : q = 0 := by
    by_cases hq_pos : q ≥ 1
    · have h1 : (1 : Int) * p ≤ q * p := Int.mul_le_mul_of_nonneg_right hq_pos (by omega)
      omega
    · by_cases hq_neg : q ≤ -1
      · have h2 : q * p ≤ (-1 : Int) * p := Int.mul_le_mul_of_nonneg_right hq_neg (by omega)
        omega
      · omega
  subst hq0
  omega

/-- 1. Concrete Layer Wrap-Free Accumulation Margin: 2 * maxAbsAcc < koalaBearP. -/
theorem layer_max_acc_lt_half_p : 2 * maxAbsAcc < koalaBearP := by decide

/-- 2. Layer Accumulation Congruence Soundness over KoalaBear F_p. -/
theorem layer_acc_wrap_free (a b q : Int)
    (ha_lo : -({max_acc} : Int) ≤ a) (ha_hi : a ≤ ({max_acc} : Int))
    (hb_lo : -({max_acc} : Int) ≤ b) (hb_hi : b ≤ ({max_acc} : Int))
    (hdiv : a - b = q * (koalaBearP : Int)) :
    a = b := by
  apply mod_eq_implies_int_eq (koalaBearP : Int) a b q (by decide) _ _ hdiv
  · change -({KOALABEAR_P} : Int) < a - b; omega
  · change a - b < ({KOALABEAR_P} : Int); omega

/-- 3. Stage-Collapsed LogUp Non-Wrap Entry Guard: M * G * S < koalaBearP. -/
theorem layer_logup_entries_lt_p : mOut * gBlocks * nStages < koalaBearP := by decide

theorem layer_logup_nonzero_cnt_no_wrap (cnt : Nat)
    (hpos : 1 ≤ cnt) (hle : cnt ≤ {n_entries}) :
    cnt % koalaBearP ≠ 0 := by
  have hlt : cnt < koalaBearP := by
    have hbound : {n_entries} < koalaBearP := by decide
    omega
  rw [Nat.mod_eq_of_lt hlt]
  omega

/-- 4. Shift-Tight Right-Shift Anti-Forgery Theorem for shift_k={params.shift_k} (closes Z3-3a). -/
theorem layer_sra_right_shift_tight_sound (acc c rem q : Int)
    (hacc_lo : -({r_bound} : Int) < acc) (hacc_hi : acc < ({r_bound} : Int))
    (hSc_lo : -({r_bound} : Int) ≤ shiftMul * c) (hSc_hi : shiftMul * c ≤ ({r_bound} : Int))
    (hrem_lo : 0 ≤ rem) (hrem_hi : rem < shiftMul)
    (hdiv : acc - (shiftMul * c + rem) = q * (koalaBearP : Int)) :
    acc = shiftMul * c + rem := by
  apply mod_eq_implies_int_eq (koalaBearP : Int) acc (shiftMul * c + rem) q (by decide) _ _ hdiv
  · change -({KOALABEAR_P} : Int) < acc - (({s_mul} : Int) * c + rem)
    change -({r_bound} : Int) ≤ ({s_mul} : Int) * c at hSc_lo
    change ({s_mul} : Int) * c ≤ ({r_bound} : Int) at hSc_hi
    change rem < ({s_mul} : Int) at hrem_hi
    omega
  · change acc - (({s_mul} : Int) * c + rem) < ({KOALABEAR_P} : Int)
    change -({r_bound} : Int) ≤ ({s_mul} : Int) * c at hSc_lo
    change ({s_mul} : Int) * c ≤ ({r_bound} : Int) at hSc_hi
    change rem < ({s_mul} : Int) at hrem_hi
    omega

/-- 5. Guarded Left-Shift Anti-Forgery Theorem for shift_k={params.shift_k} (closes Sable Remark 1). -/
theorem layer_sra_left_shift_sound (acc c q : Int)
    (hacc_lo : -({a_max} : Int) ≤ shiftMul * acc) (hacc_hi : shiftMul * acc ≤ ({a_max} : Int))
    (hc_lo : -({a_max} : Int) ≤ c) (hc_hi : c ≤ ({a_max} : Int))
    (hdiv : shiftMul * acc - c = q * (koalaBearP : Int)) :
    shiftMul * acc = c := by
  apply mod_eq_implies_int_eq (koalaBearP : Int) (shiftMul * acc) c q (by decide) _ _ hdiv
  · change -({KOALABEAR_P} : Int) < ({s_mul} : Int) * acc - c
    change -({a_max} : Int) ≤ ({s_mul} : Int) * acc at hacc_lo
    change ({s_mul} : Int) * acc ≤ ({a_max} : Int) at hacc_hi
    omega
  · change ({s_mul} : Int) * acc - c < ({KOALABEAR_P} : Int)
    change -({a_max} : Int) ≤ ({s_mul} : Int) * acc at hacc_lo
    change ({s_mul} : Int) * acc ≤ ({a_max} : Int) at hacc_hi
    omega

#print axioms layer_max_acc_lt_half_p
#print axioms layer_acc_wrap_free
#print axioms layer_logup_entries_lt_p
#print axioms layer_logup_nonzero_cnt_no_wrap
#print axioms layer_sra_right_shift_tight_sound
#print axioms layer_sra_left_shift_sound

end {ns}
"""


def _strip_comments(src: str) -> str:
    no_blk = re.sub(r"/-[\s\S]*?-/", "", src)
    return re.sub(r"--[^\n]*", "", no_blk)


def verify_existing_layer_certificate(
    cert_path: Path,
    timeout_sec: int = 30,
) -> CertVerificationResult:
    """Kernel-verify an existing standalone Pure-Init Lean 4.37.0 layer certificate."""
    source = cert_path.read_text(encoding="utf-8")
    code_only = _strip_comments(source)
    for tok in FORBIDDEN_TOKENS:
        if tok in code_only:
            raise AssertionError(f"Lean cert {cert_path.name} contained forbidden token {tok!r}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(cert_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout_sec,
    )
    elapsed = time.perf_counter() - t0

    ax_lines = [
        ln.strip()
        for ln in proc.stdout.splitlines()
        if "depends on axioms:" in ln or "does not depend on any axioms" in ln
    ]
    axioms_clean = (
        proc.returncode == 0
        and len(ax_lines) == 6
        and "sorryAx" not in proc.stdout
        and "Lean.ofReduceBool" not in proc.stdout
        and "native_decide" not in proc.stdout
    )
    if axioms_clean:
        for ln in ax_lines:
            m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", ln)
            if m:
                used = {a.strip() for a in m.group(1).split(",") if a.strip()}
                if used - ALLOWED_AXIOMS:
                    axioms_clean = False
                    break

    return CertVerificationResult(
        layer_name=cert_path.stem.removeprefix("cert_"),
        cert_path=cert_path,
        compiled=proc.returncode == 0,
        returncode=proc.returncode,
        elapsed_sec=elapsed,
        axioms_clean=axioms_clean,
        axioms_lines=ax_lines,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def emit_and_verify_layer_certificate(
    params: LayerCertParams,
    out_dir: Path,
    timeout_sec: int = 30,
) -> CertVerificationResult:
    """Write standalone Init-only Lean 4.37.0 certificate and kernel-verify with strict flags."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_path = out_dir / f"cert_{_sanitize_ident(params.layer_name)}.lean"
    source = render_layer_certificate_lean(params)
    code_only = _strip_comments(source)
    for tok in FORBIDDEN_TOKENS:
        if tok in code_only:
            raise AssertionError(f"Emitted Lean cert contained forbidden token {tok!r}")

    cert_path.write_text(source, encoding="utf-8", newline="\n")
    res = verify_existing_layer_certificate(cert_path, timeout_sec=timeout_sec)
    return CertVerificationResult(
        layer_name=params.layer_name,
        cert_path=res.cert_path,
        compiled=res.compiled,
        returncode=res.returncode,
        elapsed_sec=res.elapsed_sec,
        axioms_clean=res.axioms_clean,
        axioms_lines=res.axioms_lines,
        stdout=res.stdout,
        stderr=res.stderr,
    )
