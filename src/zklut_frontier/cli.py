# SPDX-License-Identifier: MIT
"""Drop-in CLI for ZKLUT-Frontier (`zklut`, strictly 0 B GPU)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from zklut_frontier.koalabear_ref import (
    compute_affine_soundness,
    compute_scalar_bciks_fp4_log2_error,
)
from zklut_frontier.lean_emitter import verify_existing_layer_certificate
from zklut_frontier.native_bridge import REPO_ROOT
from zklut_frontier.redteam_suite import run_10_attack_redteam


def _cmd_verify_certs(args: argparse.Namespace) -> int:
    certs_dir = Path(args.certs_dir)
    if not certs_dir.is_dir():
        print(f"error: certificates directory not found: {certs_dir}", file=sys.stderr)
        return 1
    files = sorted(certs_dir.glob("*.lean"))
    if not files:
        print(f"error: no .lean certificates found in {certs_dir}", file=sys.stderr)
        return 1

    max_sec = float(args.max_seconds)
    items: list[dict[str, Any]] = []
    all_ok = True
    for p in files:
        res = verify_existing_layer_certificate(p)
        ok = res.compiled and res.axioms_clean and (res.elapsed_sec <= max_sec)
        if not ok:
            all_ok = False
        items.append(
            {
                "file": p.name,
                "layer": res.layer_name,
                "passed": ok,
                "compile_seconds": round(res.elapsed_sec, 4),
                "axioms_checked": len(res.axioms_lines),
                "axioms_clean": res.axioms_clean,
            }
        )

    payload = {
        "certs_dir": str(certs_dir),
        "total": len(items),
        "passed": sum(1 for x in items if x["passed"]),
        "all_passed": all_ok,
        "certificates": items,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"ZKLUT-Frontier Lean 4.37.0 Layer Certificates: {payload['passed']}/{payload['total']} PASS")
        for x in items:
            tag = "PASS" if x["passed"] else "FAIL"
            print(f"  [{tag}] {x['file']} ({x['compile_seconds']:.3f}s, {x['axioms_checked']} axioms clean)")
    return 0 if all_ok else 1


def _cmd_redteam(args: argparse.Namespace) -> int:
    outcomes = run_10_attack_redteam(seed=int(args.seed))
    passed = sum(1 for a in outcomes if a.rejected)
    all_ok = passed == len(outcomes)
    payload = {
        "total": len(outcomes),
        "rejected": passed,
        "all_rejected": all_ok,
        "attacks": [
            {
                "attack_id": a.attack_id,
                "description": a.description,
                "rejected": a.rejected,
                "baseline_vulnerable": a.baseline_vulnerable,
                "detail": a.detail,
            }
            for a in outcomes
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"ZKLUT-Frontier Cryptographic Red-Team Suite: {passed}/{len(outcomes)} REJECTED")
        for a in outcomes:
            tag = "PASS" if a.rejected else "FAIL"
            print(f"  [{tag}] {a.attack_id} {a.description}: {a.detail}")
    return 0 if all_ok else 1


def _cmd_soundness(args: argparse.Namespace) -> int:
    n_rs = 1 << int(args.n_log2)
    pow_bits = int(args.pow_bits)
    s_half = compute_affine_soundness(n_rs, rho=0.5, eta=0.02, num_queries=162, pow_bits=pow_bits)
    s_qtr = compute_affine_soundness(n_rs, rho=0.25, eta=0.03, num_queries=81, pow_bits=pow_bits)
    sc_fp4 = compute_scalar_bciks_fp4_log2_error()
    payload = {
        "n_rs": n_rs,
        "pow_bits": pow_bits,
        "rho_half_q162_pq_bits": round(s_half.effective_pq_bits, 2),
        "rho_half_meets_104bit": s_half.meets_104_bit_pq,
        "rho_quarter_q81_pq_bits": round(s_qtr.effective_pq_bits, 2),
        "rho_quarter_meets_104bit": s_qtr.meets_104_bit_pq,
        "classical_scalar_fp4_log2_err": round(sc_fp4, 2),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"ZKLUT-Frontier Post-Quantum Soundness (n=2^{args.n_log2}, PoW={pow_bits}b):")
        print(f"  rho=1/2 q=162 : {payload['rho_half_q162_pq_bits']:.2f}-bit PQ (>=104b: {s_half.meets_104_bit_pq})")
        print(f"  rho=1/4 q=81  : {payload['rho_quarter_q81_pq_bits']:.2f}-bit PQ (>=104b: {s_qtr.meets_104_bit_pq})")
        print(f"  Scalar F_p4   : {payload['classical_scalar_fp4_log2_err']:.2f}-bit (broken baseline)")
    return 0 if (s_half.meets_104_bit_pq and s_qtr.meets_104_bit_pq) else 1


def _cmd_audit_summary(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest)
    results_path = Path(args.results)
    if not manifest_path.is_file() or not results_path.is_file():
        print(f"error: sealed files missing ({manifest_path}, {results_path})", file=sys.stderr)
        return 1

    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    results = json.loads(results_path.read_text(encoding="utf-8"))
    intact = results.get("manifest_sha256") == manifest_sha
    gates = results.get("formal_and_redteam_gates", {})
    sound = results.get("soundness_pq_104bit", {})
    gf = results.get("gf128_carry_tax_control", {})
    q05 = results.get("qwen25_0p5b_wikitext2_24L", {})
    payload = {
        "manifest_sha256": manifest_sha,
        "manifest_intact": intact,
        "gpu_vram_bytes": results.get("gpu_vram_bytes"),
        "pq_bits_rho_half": round(float(sound.get("rho_half_q162", {}).get("effective_pq_bits", 0.0)), 2),
        "pq_bits_rho_quarter": round(float(sound.get("rho_quarter_q81", {}).get("effective_pq_bits", 0.0)), 2),
        "gf128_carry_tax_ratio": round(float(gf.get("carry_tax_wall_ratio", 0.0)), 1),
        "z3_sympy_passed": gates.get("z3_sympy_passed"),
        "z3_sympy_total": gates.get("z3_sympy_total"),
        "redteam_rejected": gates.get("redteam_rejected"),
        "redteam_total": gates.get("redteam_total"),
        "emitted_lean_certs": len(gates.get("emitted_lean437_certs", [])),
        "qwen25_0p5b_greedy_match": q05.get("greedy_match_fo_vs_slm_float"),
        "qwen25_0p5b_ppl_fo": q05.get("ppl_zklut_fo_int"),
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print("ZKLUT-Frontier Sealed Phase-1 Audit Summary (0 B GPU)")
        print(f"  Manifest SHA-256 : {manifest_sha} ({'INTACT' if intact else 'MISMATCH'})")
        print(
            f"  PQ Soundness     : {payload['pq_bits_rho_half']:.2f}b (rho=1/2) / "
            f"{payload['pq_bits_rho_quarter']:.2f}b (rho=1/4)"
        )
        print(
            f"  Formal Gates     : Z3/SymPy {payload['z3_sympy_passed']}/{payload['z3_sympy_total']} | "
            f"Red-Team {payload['redteam_rejected']}/{payload['redteam_total']} | "
            f"Lean Certs {payload['emitted_lean_certs']}/3"
        )
        print(f"  GF(2^128) Tax    : {payload['gf128_carry_tax_ratio']}x carry tax vs KoalaBear")
    return 0 if intact else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zklut",
        description="ZKLUT-Frontier: Proof-Carrying Post-Quantum Lookup-Native zkML (0 B GPU).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_certs = sub.add_parser("verify-certs", help="Verify standalone Pure-Init Lean 4.37.0 certs in lean/certs/.")
    p_certs.add_argument("--certs-dir", default=str(REPO_ROOT / "lean" / "certs"))
    p_certs.add_argument("--max-seconds", type=float, default=10.0)
    p_certs.add_argument("--json", action="store_true")
    p_certs.set_defaults(func=_cmd_verify_certs)

    p_rt = sub.add_parser("redteam", help="Run all 10 cryptographic forgery red-team attacks.")
    p_rt.add_argument("--seed", type=int, default=20261215)
    p_rt.add_argument("--json", action="store_true")
    p_rt.set_defaults(func=_cmd_redteam)

    p_snd = sub.add_parser("soundness", help="Compute 104-bit PQ Affine-Combiner BaseFold soundness bounds.")
    p_snd.add_argument("--n-log2", type=int, default=24)
    p_snd.add_argument("--pow-bits", type=int, default=30)
    p_snd.add_argument("--json", action="store_true")
    p_snd.set_defaults(func=_cmd_soundness)

    p_sum = sub.add_parser("audit-summary", help="Verify and print sealed Phase-1 benchmark audit summary.")
    p_sum.add_argument("--manifest", default=str(REPO_ROOT / "bench" / "sealed_manifest.json"))
    p_sum.add_argument("--results", default=str(REPO_ROOT / "bench" / "phase1_results.json"))
    p_sum.add_argument("--json", action="store_true")
    p_sum.set_defaults(func=_cmd_audit_summary)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
