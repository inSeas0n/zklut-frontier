# ZKLUT-Frontier Agent Invariants

- **Strict `0 B` GPU Wall (`H1`):** Run all C++20, Z3/SymPy, Python, and Lean 4.37.0 checks strictly on CPU (`CUDA_VISIBLE_DEVICES="-1"`).
- **Zero-TCB Pure-`Init` Lean 4.37.0 (`H2`):** Every `.lean` proof and emitted layer cert compiles standalone under `lean -D warningAsError=true -D warn.sorry=true` with `0` Mathlib, `0` `sorryAx`, `0` `native_decide`, `0` `grind`; `#print axioms` must stay within `{propext, Classical.choice, Quot.sound}` or empty.
- **Cryptographic & Arithmetic Soundness (`H3`):** Enforce KoalaBear `2 * max_abs_acc < p` wrap-free bounds, chunked LogUp `M*G*S < p`, shift-tight right-shift (`|2^k * c| <= 2^29`) & guarded left-shift (`|2^k * acc| <= 2^23`) anti-forgery guards, and `>= 104`-bit PQ Affine-Combiner BaseFold soundness (never claim 100-bit security on scalar `F_{p^4}`).
- **Zero-Dep Native Kernel & Portable Checkpoints (`H4`):** Keep `include/zklut/` header-only C++20 (`-ffp-contract=off` / `/fp:precise`) with scalar/AVX2 fallback and `0` mod-`p` drift; never hardcode local `.slm` paths (use `ZKLUT_SLM_0P5B` / `ZKLUT_SLM_7B`).
- **Verify:** `lake -d lean build`, `uv run --no-sync ruff check src tests bench`, `uv run --no-sync ty check src tests bench`, `uv run --no-sync python -m pytest -v`.
