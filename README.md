<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="ZKLUT-Frontier v1.0.0: Proof-Carrying Post-Quantum Lookup-Native zkML" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/zklut-frontier/releases/tag/v1.0.0"><img src="https://img.shields.io/github/v/release/inSeas0n/zklut-frontier?style=flat-square&color=1a73e8&label=Release" alt="Release v1.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25274222"><img src="https://img.shields.io/badge/v1.0.0_DOI-10.5281%2Fzenodo.25274222-1a73e8?style=flat-square" alt="v1.0.0 DOI"></a>
  <a href="https://github.com/inSeas0n/zklut-frontier/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/zklut-frontier/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-188038?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/systems"><img src="https://img.shields.io/badge/Hub-jordanendres.com-7472fe?style=flat-square" alt="Systems Hub"></a>
  <a href="llms.txt"><img src="https://img.shields.io/badge/Agent_Index-llms.txt-0f9d58?style=flat-square" alt="Agent Index"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar III · Formal Verification & Silicon](https://jordanendres.com/systems) · Related: [`kernelguard-frontier`](https://github.com/inSeas0n/kernelguard-frontier) · [`bpfcert-frontier`](https://github.com/inSeas0n/bpfcert-frontier) · [`safebarrier-av`](https://github.com/inSeas0n/safebarrier-av) · [Agent Index](llms.txt) · [All Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# ZKLUT-Frontier (`v1.0.0`): Proof-Carrying Post-Quantum Lookup-Native zkML

**Kerdock `K(4)` `FWHT16` + Stage-Collapsed `WH-LogUp-GKR` + Dual-Mode KoalaBear `F_{p^4}` Affine-Combiner BaseFold (`>= 104`-bit PQ) + Header-Only `C++20 AVX-512` + Pure-`Init` Lean 4.37.0 (Strictly `0 B` GPU)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com)) · **Preprint:** [v1.0.0 Technical Monograph (PDF)](https://github.com/inSeas0n/zklut-frontier/releases/download/v1.0.0/zklut-frontier-v1.0.0.pdf) ([LaTeX source](paper/main.tex))

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## Why ZKLUT-Frontier?

Post-quantum verifiable LLM inference faces four hard walls: (1) dense matrix-vector polynomial commitments scale with full weight dimensions, (2) characteristic-2 binary fields (`GF(2^128)`) incur a severe carry-adder circuit tax on signed integer accumulation (`48` field muls per 24-bit add), (3) classical scalar `F_{p^4}` FRI/BaseFold loses post-quantum soundness (`-57.52`-bit broken), and (4) unguarded fixed-point right/left shifts admit silent mod-`p` wrap forgeries.

**ZKLUT-Frontier** closes all four walls strictly on CPU (`0 B` GPU):
1. **Header-Only `C++20 AVX-512` / `AVX2` / Scalar Engine (`include/zklut/`):** Canonical KoalaBear `F_p` / `F_{p^4}` / `F_{p^8}` Montgomery arithmetic, single-`ZMM` 16-lane `K(4)` sign-twisted `FWHT16`, stage-collapsed `WH-LogUp-GKR`, dual-mode (`open_weight` & `zk_blinded`) Affine-Combiner BaseFold PCS with bit-exact BLAKE3, and a `GF(2^128)` `PCLMULQDQ` carry-tax falsification control (`0` mod-`p` drift).
2. **Pure-`Init` Lean 4.37.0 Tower + Per-Layer Certificate Emitter (`lean/` + `lean/certs/`):** `24/24` audited `T1`–`T4` theorems (`0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind`), `8/8` failing negative controls (`rc = 1`), and `3/3` emitted standalone per-layer certificates proving wrap-free accumulation, LogUp non-wrap, and shift-tight SRA anti-forgery (`< 0.6 s` compile each).
3. **Fail-Closed Drop-In Prover/Verifier & CLI (`src/zklut_frontier/shim.py`, `cli.py`):** 1-line `prove_linear_layer` / `verify_linear_layer` / `emit_layer_lean_cert` gates plus `zklut` CLI.

---

## 1-Line Drop-In Quickstart (CLI & Python Gate)

```bash
# Install (CPU-only, zero GPU)
uv sync --extra dev

# Verify all 3 emitted standalone Pure-Init Lean 4.37.0 Qwen2.5 layer certs
uv run --no-sync zklut verify-certs

# Run all 10 cryptographic forgery red-team attacks & PQ soundness audit
uv run --no-sync zklut redteam
uv run --no-sync zklut soundness

# Verify sealed Phase-1 manifest & print benchmark summary
uv run --no-sync zklut audit-summary
```

```python
import numpy as np
from zklut_frontier import LayerCertParams, emit_layer_lean_cert, prove_linear_layer, verify_linear_layer

# 1. Prove & verify a K(4) linear layer via WH-LogUp-GKR + F_{p^4} Affine BaseFold (open or ZK):
codes = np.random.default_rng(0).integers(0, 256, size=(16, 4, 4), dtype=np.uint8)
x = np.random.default_rng(1).integers(-64, 65, size=(2, 64), dtype=np.int64)
bundle = prove_linear_layer(codes, x, [256, 192, 144, 108], zk_blinded=True)
assert verify_linear_layer(codes, x, bundle.y_out, [256, 192, 144, 108], bundle.wh_proof)

# 2. Emit & kernel-verify a standalone Pure-Init Lean 4.37.0 wrap-free + SRA layer certificate:
cert = emit_layer_lean_cert(LayerCertParams("my_L0_q", 896, 56, 4, 127, 255, 12), "certs/")
```

---

## Sealed Phase-0 & Phase-1 Verification Results (`0 B` GPU)

Pinned by manifest SHA-256 `adeaada600510096bd1682447cfc468061129348531cd6887cc2b4a536159078` (`n_boot = 5,000` paired cluster bootstrap) in `bench/sealed_manifest.json`, `bench/phase1_results.json`, and `bench/phase1_report.md`:

| Verification Axis | Measured Outcome |
| :--- | :--- |
| **Phase-0 Lean 4.37.0 Tower (`T1`–`T4`)** | **`24 / 24`** Pure-`Init` theorems (`<= {propext, Classical.choice, Quot.sound}`, `0` Mathlib, `0` `sorryAx`) + **`8 / 8`** failing negative controls (`rc = 1`) |
| **Emitted Per-Layer Lean 4.37.0 Certs** | **`3 / 3` PASS** (`qwen25_0p5b_L0_gate_S8`, `qwen25_7b_L0_mlp_up_S5`, `qwen25_7b_L0_attn_q_S4`) · `6/6` clean axioms/cert · `0.43–0.54 s` compile |
| **PQ Soundness (`n = 2^24`, `30b` PoW)** | `rho = 1/2, q = 162`: **`104.48`-bit PQ** · `rho = 1/4, q = 81`: **`104.19`-bit PQ** (vs classical scalar `F_{p^4}` `-57.52`-bit broken baseline) |
| **Dual-Baseline `512x512` AVX-512 Sweep** | Up to **`3.92x`** vs `Sable-Fp8` (`[2.45, 6.34]`) & **`2.01x`** vs `Sable-Fp4-Affine` (`[1.29, 3.32]`), **`16.0x` weight-commit reduction** (`S=1`); honest crossover reported at `S=8` (`2.0x` commit win) |
| **`GF(2^128)` CLMUL Carry-Tax Control** | 24-bit integer add: `48` char-2 field muls (`265.17 ns`) vs `0` in KoalaBear (`0.054 ns`) -> **`4,902.7x` wall-clock carry tax** (`0` CLMUL/scalar mismatches) |
| **Real-Weight Qwen2.5-0.5B & 7B Fidelity** | **Qwen2.5-0.5B (24L, `S=8`):** **`93.65%`** greedy match, WikiText-2 PPL **`31.5038`** (`-4.11%` vs `.slm` f32 `32.8542`), `all_wrap_free = True` · **Qwen2.5-7B (`S=5`):** **`0.998642`** hidden cosine |
| **Z3/SymPy, Red-Team & ZK Audit** | Z3/SymPy **`9 / 9` PASS** · Cryptographic Red-Team **`10 / 10` rejected** · ZK Indistinguishability KS **`p = 0.7246`** |

---

## Reproducing All Checks Locally (`0 B` GPU)

```bash
# 1. Lean 4.37.0 Pure-Init T1-T4 tower & axiom audit
lake -d lean build
lake -d lean env lean -D warningAsError=true -D warn.sorry=true lean/VerifyAxioms.lean

# 2. Python + Z3/SymPy + C++20 native parity + synthetic SLM1 + drop-in shim & CLI
#    (auto-compiles MSVC DLLs on Windows or g++ .so libraries on Linux)
uv sync --extra dev
uv run --no-sync ruff check src tests bench
uv run --no-sync ty check src tests bench
uv run --no-sync python -m pytest -v
uv run --no-sync zklut verify-certs
uv run --no-sync zklut audit-summary
```

*(Optional: mount external `SphereLUT` `.slm` checkpoints via `ZKLUT_SLM_0P5B` and `ZKLUT_SLM_7B` environment variables to run the multi-GB Qwen2.5-0.5B/7B Layer-0 test in addition to the built-in self-contained `SLM1` binary roundtrip test.)*

---

## Licensing & Acknowledgments

- **Code (`include/`, `src/`, `bench/*.py`, `tests/`):** `MIT` (verbatim SPDX in [LICENSE](LICENSE)).
- **Formal Proofs, Emitted Certificates & Sealed Audit Data (`lean/`, `bench/sealed_manifest.json`, `bench/phase1_results.json`, `bench/phase1_report.md`):** `CC0-1.0` (verbatim SPDX in [LICENSE-DATA-CC0](LICENSE-DATA-CC0)).
- **Technical Monograph & Figures (`paper/`):** `CC-BY-4.0` (verbatim SPDX in [LICENSE-DOCS-CC-BY-4.0](LICENSE-DOCS-CC-BY-4.0)).
- **AI Assistance Disclosure:** Developed with AI assistance from **Gemini 4 Neon xHigh**; all mathematical theorems, Z3/SymPy proofs, emitted Pure-`Init` Lean 4.37.0 certificates, cryptographic red-team tests, and C++20/Python verification suites were machine-checked independently on CPU.
