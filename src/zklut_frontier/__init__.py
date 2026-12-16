# SPDX-License-Identifier: MIT
"""ZKLUT-Frontier: Proof-Carrying Post-Quantum Lookup-Native zkML."""

from __future__ import annotations

from zklut_frontier.lean_emitter import LayerCertParams
from zklut_frontier.shim import (
    LayerProofBundle,
    ZklutVerificationError,
    emit_layer_lean_cert,
    prove_linear_layer,
    verify_linear_layer,
)

__all__ = [
    "LayerCertParams",
    "LayerProofBundle",
    "ZklutVerificationError",
    "__version__",
    "emit_layer_lean_cert",
    "prove_linear_layer",
    "verify_linear_layer",
]
__version__ = "1.0.0"
