"""Strictly read-only loader for cached SphereLUT .slm checkpoints, HF Qwen2.5 weights & WikiText-2.

NEVER modifies any sibling repo (SphereLUT, Research, HF cache). Opens all external files strictly 'rb'.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SLM_MAGIC = b"SLM1\x00\x00\x00\x00"
SLM_VERSION = 1

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_BF16 = 2
DTYPE_U8 = 3
DTYPE_I8 = 4
DTYPE_FP8_E4M3FN = 5
DTYPE_I32 = 6

def resolve_default_slm_path(env_var: str) -> Path | None:
    """Resolve optional external SphereLUT .slm checkpoint path from environment variable."""
    raw = os.environ.get(env_var, "").strip()
    return Path(raw) if raw else None


DEFAULT_SLM_0P5B: Path | None = resolve_default_slm_path("ZKLUT_SLM_0P5B")
DEFAULT_SLM_7B: Path | None = resolve_default_slm_path("ZKLUT_SLM_7B")
DEFAULT_HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"


def build_fp8_e4m3fn_lut() -> np.ndarray:
    """Exact 256-entry OCP FP8 E4M3FN -> float32 decoding table."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 0:
            # Subnormal / zero: (-1)^s * 2^-6 * (man / 8) = (-1)^s * man * 2^-9
            val = sign * (man * (2.0**-9))
        elif exp == 15 and man == 7:
            val = 0.0  # NaN mapped to 0.0 for deterministic integer safety
        else:
            val = sign * (2.0 ** (exp - 7)) * (1.0 + man / 8.0)
        lut[b] = np.float32(val)
    return lut


FP8_E4M3FN_LUT: np.ndarray = build_fp8_e4m3fn_lut()


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    """Exact bit-shift BF16 uint16 -> float32 conversion (zero PyTorch dependency)."""
    u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


@dataclass(frozen=True)
class SlmConfig:
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    d_block: int
    m_stages: int
    group_size: int
    codebook_size: int
    mlp_fwht_block: int
    rms_norm_eps: float
    rope_theta: float
    bpd_eff: float
    flags: int
    is_exact_k4_fwht: bool


@dataclass(frozen=True)
class SlmTensorMeta:
    name: str
    dtype: int
    shape: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass
class SlmProjWeights:
    name: str
    codes_u8: np.ndarray  # [M, G, S] uint8
    scales_fp8_u8: np.ndarray  # [M, n_grp] uint8
    scales_f32: np.ndarray  # [M, n_grp] float32
    bias_f32: np.ndarray | None  # [M] float32 or None


@dataclass
class SlmLayerWeights:
    layer_idx: int
    norm_attn: np.ndarray  # [D] float32
    norm_mlp: np.ndarray  # [D] float32
    q: SlmProjWeights
    k: SlmProjWeights
    v: SlmProjWeights
    o: SlmProjWeights
    gate: SlmProjWeights
    up: SlmProjWeights
    down: SlmProjWeights


class ReadOnlySlmCheckpoint:
    """Zero-copy read-only reader for SphereLUT .slm v1 binaries."""

    def __init__(self, path: Path, verify_sha256: bool = False) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"SLM checkpoint not found: {self.path}")

        with self.path.open("rb") as f:
            hdr = f.read(256)
            if len(hdr) != 256:
                raise ValueError(f"Truncated SLM header in {self.path}")
            magic, ver, flags, hj_off, hj_len, tt_off, n_t, pl_off, pl_len = struct.unpack_from("<8sII6Q", hdr, 0)
            if magic != SLM_MAGIC or ver != SLM_VERSION:
                raise ValueError(f"Invalid SLM magic/version in {self.path}: {magic!r} v{ver}")
            cfg_vals = struct.unpack_from("<18I3f", hdr, 64)
            self.file_sha256_hex: str = hdr[224:256].hex()

            f.seek(hj_off)
            self.header_json: dict[str, Any] = json.loads(f.read(hj_len).decode("utf-8"))

            self.tensors: dict[str, SlmTensorMeta] = {}
            f.seek(tt_off)
            for _ in range(n_t):
                e = f.read(128)
                nm = e[:64].split(b"\x00", 1)[0].decode("utf-8")
                dt, nd, s0, s1, s2, s3, off, nb, _ = struct.unpack_from("<II4QQQQ", e, 64)
                shp = tuple(int(x) for x in (s0, s1, s2, s3)[:nd])
                self.tensors[nm] = SlmTensorMeta(name=nm, dtype=dt, shape=shp, offset=off, nbytes=nb)

        if verify_sha256:
            h = hashlib.sha256()
            with self.path.open("rb") as f:
                h.update(f.read(224))
                f.seek(256)
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            got = h.hexdigest()
            if got != self.file_sha256_hex:
                raise ValueError(f"SLM SHA-256 mismatch on {self.path}: expected {self.file_sha256_hex}, got {got}")

        self.config = SlmConfig(
            num_layers=int(cfg_vals[0]),
            hidden_size=int(cfg_vals[1]),
            intermediate_size=int(cfg_vals[2]),
            num_q_heads=int(cfg_vals[3]),
            num_kv_heads=int(cfg_vals[4]),
            head_dim=int(cfg_vals[5]),
            vocab_size=int(cfg_vals[6]),
            d_block=int(cfg_vals[7]),
            m_stages=int(cfg_vals[8]),
            group_size=int(cfg_vals[9]),
            codebook_size=int(cfg_vals[10]),
            mlp_fwht_block=int(cfg_vals[11]),
            rms_norm_eps=float(cfg_vals[18]),
            rope_theta=float(cfg_vals[19]),
            bpd_eff=float(cfg_vals[20]),
            flags=int(flags),
            is_exact_k4_fwht=bool(flags & (1 << 2)),
        )
        self.payload_offset = int(pl_off)
        self.payload_bytes = int(pl_len)

    def read_tensor(self, name: str) -> np.ndarray:
        """Read a tensor strictly read-only into a NumPy array (BF16 returned as float32, FP8 as uint8)."""
        if name not in self.tensors:
            raise KeyError(f"Tensor {name!r} not found in {self.path.name}")
        meta = self.tensors[name]
        with self.path.open("rb") as f:
            f.seek(meta.offset)
            raw = f.read(meta.nbytes)
        if meta.dtype == DTYPE_F32:
            return np.frombuffer(raw, dtype="<f4").reshape(meta.shape).copy()
        if meta.dtype == DTYPE_F16:
            return np.frombuffer(raw, dtype="<f2").reshape(meta.shape).astype(np.float32)
        if meta.dtype == DTYPE_BF16:
            u16 = np.frombuffer(raw, dtype="<u2").reshape(meta.shape)
            return bf16_u16_to_f32(u16)
        if meta.dtype in (DTYPE_U8, DTYPE_FP8_E4M3FN):
            return np.frombuffer(raw, dtype=np.uint8).reshape(meta.shape).copy()
        if meta.dtype == DTYPE_I8:
            return np.frombuffer(raw, dtype=np.int8).reshape(meta.shape).copy()
        if meta.dtype == DTYPE_I32:
            return np.frombuffer(raw, dtype="<i4").reshape(meta.shape).copy()
        raise ValueError(f"Unsupported SLM dtype {meta.dtype} for {name}")

    def read_embed_rows(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        """Read only requested embedding rows [T, D] without loading the full 152k-vocab table."""
        meta = self.tensors["embed_tokens.weight"]
        hidden = meta.shape[1]
        row_bytes = hidden * 2  # BF16
        out = np.empty((len(token_ids), hidden), dtype=np.float32)
        with self.path.open("rb") as f:
            for idx, tid in enumerate(token_ids):
                f.seek(meta.offset + int(tid) * row_bytes)
                raw = f.read(row_bytes)
                u16 = np.frombuffer(raw, dtype="<u2")
                out[idx] = bf16_u16_to_f32(u16)
        return out

    def load_shared(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (shared_gammas [S], signs_mlp [I], final_norm [D])."""
        return (
            self.read_tensor("shared_gammas"),
            self.read_tensor("signs_mlp"),
            self.read_tensor("model.norm.weight"),
        )

    def load_proj(self, layer_idx: int, proj: str, max_stages: int | None = None) -> SlmProjWeights:
        pfx = f"L{layer_idx}.{proj}"
        codes = self.read_tensor(f"{pfx}.codes")
        if max_stages is not None and max_stages < codes.shape[2]:
            codes = codes[:, :, :max_stages].copy()
        scales_u8 = self.read_tensor(f"{pfx}.scales")
        scales_f32 = FP8_E4M3FN_LUT[scales_u8]
        bias_key = f"{pfx}.bias"
        bias = self.read_tensor(bias_key) if bias_key in self.tensors else None
        return SlmProjWeights(
            name=pfx,
            codes_u8=codes,
            scales_fp8_u8=scales_u8,
            scales_f32=scales_f32,
            bias_f32=bias,
        )

    def load_layer(self, layer_idx: int, max_stages: int | None = None) -> SlmLayerWeights:
        return SlmLayerWeights(
            layer_idx=layer_idx,
            norm_attn=self.read_tensor(f"L{layer_idx}.norm_attn"),
            norm_mlp=self.read_tensor(f"L{layer_idx}.norm_mlp"),
            q=self.load_proj(layer_idx, "q", max_stages=max_stages),
            k=self.load_proj(layer_idx, "k", max_stages=max_stages),
            v=self.load_proj(layer_idx, "v", max_stages=max_stages),
            o=self.load_proj(layer_idx, "o", max_stages=max_stages),
            gate=self.load_proj(layer_idx, "gate", max_stages=max_stages),
            up=self.load_proj(layer_idx, "up", max_stages=max_stages),
            down=self.load_proj(layer_idx, "down", max_stages=max_stages),
        )


def find_hf_snapshot(repo_folder_name: str, hf_hub_dir: Path = DEFAULT_HF_HUB) -> Path | None:
    """Locate a read-only local HuggingFace hub snapshot directory (never downloads)."""
    snaps_dir = hf_hub_dir / repo_folder_name / "snapshots"
    if not snaps_dir.is_dir():
        return None
    snaps = sorted(p for p in snaps_dir.iterdir() if p.is_dir())
    return snaps[0] if snaps else None


def load_wikitext2_test_tokens(
    model_repo_folder: str = "models--Qwen--Qwen2.5-0.5B",
    max_tokens: int = 512,
    hf_hub_dir: Path = DEFAULT_HF_HUB,
) -> tuple[list[int], str]:
    """Load real WikiText-2 test tokens from local HF cache (strictly read-only, 0 network)."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    wt_snap = find_hf_snapshot("datasets--Salesforce--wikitext", hf_hub_dir)
    if wt_snap is None:
        raise FileNotFoundError("Cached datasets--Salesforce--wikitext snapshot not found")
    parquet_path = wt_snap / "wikitext-2-raw-v1" / "test-00000-of-00001.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"WikiText-2 test parquet not found: {parquet_path}")

    model_snap = find_hf_snapshot(model_repo_folder, hf_hub_dir)
    if model_snap is None:
        raise FileNotFoundError(f"Cached {model_repo_folder} snapshot not found")
    tok_path = model_snap / "tokenizer.json"
    raw_tok: Any = Tokenizer.from_file(str(tok_path))
    tokenizer: Any = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok

    table = pq.read_table(str(parquet_path), columns=["text"])
    texts = [t for t in table.column("text").to_pylist() if isinstance(t, str) and t.strip()]
    joined = "\n\n".join(texts[:64])
    ids = tokenizer.encode(joined).ids[:max_tokens]
    return [int(x) for x in ids], str(parquet_path)


def _read_safetensors_tensor_f32(path: Path, tensor_name: str) -> np.ndarray:
    """Read a single BF16/F16/F32 tensor strictly read-only from a .safetensors file (no torch/ml_dtypes)."""
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        if tensor_name not in hdr:
            raise KeyError(f"Tensor {tensor_name!r} not in {path.name}")
        meta = hdr[tensor_name]
        dtype_s = str(meta["dtype"])
        shape = tuple(int(x) for x in meta["shape"])
        start_off, end_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        f.seek(8 + hdr_len + start_off)
        raw = f.read(end_off - start_off)
    if dtype_s == "BF16":
        return bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2").reshape(shape))
    if dtype_s == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype_s == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported safetensors dtype {dtype_s!r} for {tensor_name}")


def load_hf_bf16_tensor(
    model_repo_folder: str,
    tensor_name: str,
    hf_hub_dir: Path = DEFAULT_HF_HUB,
) -> np.ndarray:
    """Read a single tensor as float32 from local HF safetensors cache (strictly read-only)."""
    snap = find_hf_snapshot(model_repo_folder, hf_hub_dir)
    if snap is None:
        raise FileNotFoundError(f"Cached {model_repo_folder} snapshot not found")

    single = snap / "model.safetensors"
    if single.is_file():
        return _read_safetensors_tensor_f32(single, tensor_name)

    index_path = snap / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"No model.safetensors or index in {snap}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shard = index["weight_map"][tensor_name]
    return _read_safetensors_tensor_f32(snap / shard, tensor_name)


def reconstruct_k4_projection_f32(
    proj: SlmProjWeights,
    gammas_f32: np.ndarray,
    group_size: int = 128,
) -> np.ndarray:
    """Reconstruct exact float32 weight matrix [M, K] from K(4) codes, FP8 scales, and gammas.

    Matches SphereLUT exact K(4) formula:
      W[i, 16*g : 16*(g+1)] = scales[i, g // S_blk] * sum_s gammas[s] * (0.25 * k4_vec(c[i, g, s]))
    """
    from zklut_frontier.koalabear_ref import k4_coord_sign

    m_out, g_blocks, stages = proj.codes_u8.shape
    s_blk = group_size // 16
    # Precompute [256, 16] exact bipolar K(4) matrix scaled by 0.25 (unit norm on S^15)
    cb256 = np.empty((256, 16), dtype=np.float32)
    for c in range(256):
        for j in range(16):
            cb256[c, j] = np.float32(0.25 * k4_coord_sign(c, j))

    # Accumulate stages: [M, G, 16]
    acc = np.zeros((m_out, g_blocks, 16), dtype=np.float32)
    for s in range(stages):
        acc += np.float32(gammas_f32[s]) * cb256[proj.codes_u8[:, :, s]]

    # Apply per-group scales [M, G // s_blk] -> repeat along G
    sc_exp = np.repeat(proj.scales_f32, s_blk, axis=1)[:, :g_blocks]
    acc *= sc_exp[:, :, None]
    return acc.reshape(m_out, g_blocks * 16)
