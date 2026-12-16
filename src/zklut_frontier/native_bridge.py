"""Python ctypes bridge to the zero-dependency C++20 AVX-512 / AVX2 / Scalar ZKLUT DLLs.

Provides bit-exact parity verification against Python koalabear_ref.py and drives native
benchmarks (S-crossover, BaseFold open/zk, GF(2^128) carry-tax control).
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zklut_frontier.koalabear_ref import Fp4

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = REPO_ROOT / "build"
_LIB_EXT = ".dll" if sys.platform == "win32" else ".so"
AVX512_DLL = BUILD_DIR / f"zklut_native_avx512{_LIB_EXT}"
AVX2_DLL = BUILD_DIR / f"zklut_native_avx2{_LIB_EXT}"
SCALAR_DLL = BUILD_DIR / f"zklut_native_scalar{_LIB_EXT}"
MSVC_VCVARS64 = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")


class _CWhLogUpStats(ctypes.Structure):
    _fields_ = [
        ("verified", ctypes.c_int32),
        ("claimed_eval", ctypes.c_uint32 * 4),
        ("entry_frac", ctypes.c_uint32 * 4),
        ("hist_frac", ctypes.c_uint32 * 4),
        ("blake3_compressions", ctypes.c_uint64),
        ("committed_weight_elems", ctypes.c_uint64),
        ("proof_bytes", ctypes.c_uint64),
        ("elapsed_us", ctypes.c_double),
    ]


class _CBaseFoldStats(ctypes.Structure):
    _fields_ = [
        ("verified", ctypes.c_int32),
        ("commit_root", ctypes.c_uint8 * 32),
        ("eval_val", ctypes.c_uint32 * 4),
        ("pow_nonce", ctypes.c_uint64),
        ("proof_bytes", ctypes.c_uint64),
        ("prover_b3", ctypes.c_uint64),
        ("verifier_b3", ctypes.c_uint64),
        ("commit_us", ctypes.c_double),
        ("prove_us", ctypes.c_double),
        ("verify_us", ctypes.c_double),
    ]


class _CCrossoverStats(ctypes.Structure):
    _fields_ = [
        ("zklut_prove_us", ctypes.c_double),
        ("sable_fp8_prove_us", ctypes.c_double),
        ("sable_fp4_prove_us", ctypes.c_double),
        ("zklut_b3", ctypes.c_uint64),
        ("sable_fp8_b3", ctypes.c_uint64),
        ("sable_fp4_b3", ctypes.c_uint64),
        ("zklut_committed_elems", ctypes.c_uint64),
        ("dense_committed_elems", ctypes.c_uint64),
        ("zklut_proof_bytes", ctypes.c_uint64),
        ("zklut_verified", ctypes.c_int32),
        ("checksum", ctypes.c_uint32),
    ]


class _CGf128Report(ctypes.Structure):
    _fields_ = [
        ("int_width_bits", ctypes.c_uint32),
        ("clmul_vs_scalar_mismatches", ctypes.c_uint32),
        ("num_int_adds", ctypes.c_uint64),
        ("char2_field_muls_per_add", ctypes.c_uint64),
        ("koalabear_field_muls_per_add", ctypes.c_uint64),
        ("gf128_raw_mul_ns", ctypes.c_double),
        ("koalabear_fp4_mul_ns", ctypes.c_double),
        ("gf128_int_add_circuit_ns", ctypes.c_double),
        ("koalabear_int_add_ns", ctypes.c_double),
        ("carry_tax_wall_ratio", ctypes.c_double),
        ("checksum", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class NativeWhResult:
    verified: bool
    claimed_eval: Fp4
    entry_frac: Fp4
    hist_frac: Fp4
    blake3_compressions: int
    committed_weight_elems: int
    proof_bytes: int
    elapsed_us: float


@dataclass(frozen=True)
class NativeBaseFoldResult:
    verified: bool
    commit_root: bytes
    eval_val: Fp4
    pow_nonce: int
    proof_bytes: int
    prover_b3: int
    verifier_b3: int
    commit_us: float
    prove_us: float
    verify_us: float


@dataclass(frozen=True)
class NativeCrossoverResult:
    zklut_prove_us: float
    sable_fp8_prove_us: float
    sable_fp4_prove_us: float
    zklut_b3: int
    sable_fp8_b3: int
    sable_fp4_b3: int
    zklut_committed_elems: int
    dense_committed_elems: int
    zklut_proof_bytes: int
    zklut_verified: bool
    checksum: int


@dataclass(frozen=True)
class NativeGf128Report:
    int_width_bits: int
    clmul_vs_scalar_mismatches: int
    num_int_adds: int
    char2_field_muls_per_add: int
    koalabear_field_muls_per_add: int
    gf128_raw_mul_ns: float
    koalabear_fp4_mul_ns: float
    gf128_int_add_circuit_ns: float
    koalabear_int_add_ns: float
    carry_tax_wall_ratio: float
    checksum: int


def _posix_cpu_flags() -> set[str]:
    flags: set[str] = set()
    cpuinfo = Path("/proc/cpuinfo")
    if sys.platform.startswith("linux") and cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("flags"):
                _, _, rhs = line.partition(":")
                flags.update(rhs.strip().split())
                break
    return flags


def build_native_dlls(force: bool = False) -> dict[str, Path]:
    """Compile AVX-512, AVX2, and scalar C++20 shared libraries (MSVC on Windows, g++/clang++ on POSIX; 0 deps)."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    src = REPO_ROOT / "src" / "native" / "zklut_native.cpp"
    inc = REPO_ROOT / "include"
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    if sys.platform == "win32":
        targets = {
            "avx512": (AVX512_DLL, "/arch:AVX512", "zklut_avx512.obj"),
            "avx2": (AVX2_DLL, "/arch:AVX2", "zklut_avx2.obj"),
            "scalar": (SCALAR_DLL, "", "zklut_scalar.obj"),
        }
        for _name, (dll_path, arch_flag, obj_name) in targets.items():
            if dll_path.is_file() and not force:
                continue
            cmd = (
                f'"{MSVC_VCVARS64}" >nul && '
                f'cl /nologo /O2 {arch_flag} /std:c++20 /fp:precise /EHsc /W3 /LD '
                f'/I"{inc}" "{src}" '
                f'/Fo:"{BUILD_DIR / obj_name}" /Fe:"{dll_path}"'
            )
            proc = subprocess.run(["cmd", "/c", cmd], env=env, capture_output=True, text=True, check=False, timeout=120)
            if proc.returncode != 0:
                raise RuntimeError(f"MSVC build failed for {dll_path.name}:\n{proc.stdout}\n{proc.stderr}")
        return {k: v[0] for k, v in targets.items()}

    cxx = shutil.which("g++") or shutil.which("clang++") or "g++"
    cpu_flags = _posix_cpu_flags()
    clmul_flags = ["-mpclmul", "-msse4.1"] if {"pclmulqdq", "sse4_1"} <= cpu_flags else []
    avx2_flags = ["-mavx2"] if "avx2" in cpu_flags else []
    if {"avx512f", "avx512dq", "avx512vl"} <= cpu_flags:
        avx512_flags = ["-mavx512f", "-mavx512dq", "-mavx512vl"]
    else:
        avx512_flags = list(avx2_flags)

    posix_targets: dict[str, tuple[Path, list[str]]] = {
        "avx512": (AVX512_DLL, avx512_flags + clmul_flags),
        "avx2": (AVX2_DLL, avx2_flags + clmul_flags),
        "scalar": (SCALAR_DLL, ["-DZKLUT_FORCE_SCALAR", *clmul_flags]),
    }
    for _name, (so_path, arch_flags) in posix_targets.items():
        if so_path.is_file() and not force:
            continue
        cmd_list = [
            cxx,
            "-O3",
            "-std=c++20",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-Wl,-Bsymbolic",
            f"-I{inc}",
            *arch_flags,
            str(src),
            "-o",
            str(so_path),
            "-pthread",
        ]
        proc = subprocess.run(cmd_list, env=env, capture_output=True, text=True, check=False, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(
                f"POSIX C++20 build failed for {so_path.name} ({cmd_list}):\n{proc.stdout}\n{proc.stderr}"
            )
    return {k: v[0] for k, v in posix_targets.items()}


class ZklutNativeEngine:
    """Thin ctypes wrapper around a compiled ZKLUT C++20 DLL."""

    def __init__(self, dll_path: Path = AVX512_DLL) -> None:
        self.dll_path = Path(dll_path)
        if not self.dll_path.is_file():
            build_native_dlls(force=False)
        lib: Any = ctypes.CDLL(str(self.dll_path))
        self._lib = lib

        u32_p = ctypes.POINTER(ctypes.c_uint32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        u64_p = ctypes.POINTER(ctypes.c_uint64)

        lib.zklut_simd_level.restype = ctypes.c_int32
        lib.zklut_fp_mul_vec.argtypes = [u32_p, u32_p, u32_p, ctypes.c_size_t]
        lib.zklut_fp_mul_vec_scalar.argtypes = [u32_p, u32_p, u32_p, ctypes.c_size_t]
        lib.zklut_fp4_mul_soa.argtypes = [u32_p] * 12 + [ctypes.c_size_t]
        lib.zklut_k4_lut256_fp.argtypes = [u32_p, u32_p]
        lib.zklut_k4_lut256_fp_scalar.argtypes = [u32_p, u32_p]
        lib.zklut_blake3_hash.argtypes = [u8_p, ctypes.c_size_t, u8_p, u64_p]
        lib.zklut_ntt_fp.argtypes = [u32_p, ctypes.c_size_t, ctypes.c_int32]
        lib.zklut_fs_transcript_parity.argtypes = [u8_p, ctypes.c_size_t, u8_p, ctypes.c_size_t, u32_p, u8_p, u64_p]
        lib.zklut_wh_logup_bench.argtypes = [
            u8_p,
            u32_p,
            u32_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int32,
            ctypes.POINTER(_CWhLogUpStats),
        ]
        lib.zklut_basefold_bench.argtypes = [
            u32_p,
            ctypes.c_size_t,
            u32_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(_CBaseFoldStats),
        ]
        lib.zklut_crossover_bench.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint64,
            ctypes.POINTER(_CCrossoverStats),
        ]
        lib.zklut_gf128_carry_tax_bench.argtypes = [
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.POINTER(_CGf128Report),
        ]

    @property
    def simd_level(self) -> int:
        return int(self._lib.zklut_simd_level())

    def fp_mul_vec(self, a: np.ndarray, b: np.ndarray, *, scalar: bool = False) -> np.ndarray:
        aa = np.ascontiguousarray(a, dtype=np.uint32)
        bb = np.ascontiguousarray(b, dtype=np.uint32)
        out = np.empty_like(aa)
        fn = self._lib.zklut_fp_mul_vec_scalar if scalar else self._lib.zklut_fp_mul_vec
        fn(
            aa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            bb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            aa.size,
        )
        return out

    def fp4_mul_soa(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """a, b: shape [4, N] uint32 SoA F_{p^4} arrays -> [4, N] uint32."""
        aa = np.ascontiguousarray(a, dtype=np.uint32)
        bb = np.ascontiguousarray(b, dtype=np.uint32)
        n = aa.shape[1]
        out = np.empty((4, n), dtype=np.uint32)
        u32_p = ctypes.POINTER(ctypes.c_uint32)
        self._lib.zklut_fp4_mul_soa(
            aa[0].ctypes.data_as(u32_p),
            aa[1].ctypes.data_as(u32_p),
            aa[2].ctypes.data_as(u32_p),
            aa[3].ctypes.data_as(u32_p),
            bb[0].ctypes.data_as(u32_p),
            bb[1].ctypes.data_as(u32_p),
            bb[2].ctypes.data_as(u32_p),
            bb[3].ctypes.data_as(u32_p),
            out[0].ctypes.data_as(u32_p),
            out[1].ctypes.data_as(u32_p),
            out[2].ctypes.data_as(u32_p),
            out[3].ctypes.data_as(u32_p),
            n,
        )
        return out

    def k4_lut256_fp(self, x16: np.ndarray, *, scalar: bool = False) -> np.ndarray:
        xx = np.ascontiguousarray(x16, dtype=np.uint32)
        out = np.empty(256, dtype=np.uint32)
        fn = self._lib.zklut_k4_lut256_fp_scalar if scalar else self._lib.zklut_k4_lut256_fp
        fn(
            xx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        return out

    def blake3_hash(self, data: bytes) -> tuple[bytes, int]:
        buf = (ctypes.c_uint8 * max(1, len(data))).from_buffer_copy(data if data else b"\x00")
        out = (ctypes.c_uint8 * 32)()
        comp = ctypes.c_uint64(0)
        self._lib.zklut_blake3_hash(buf, len(data), out, ctypes.byref(comp))
        return bytes(out), int(comp.value)

    def ntt_fp(self, values: np.ndarray, inverse: bool = False) -> np.ndarray:
        arr = np.ascontiguousarray(values, dtype=np.uint32).copy()
        self._lib.zklut_ntt_fp(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), arr.size, 1 if inverse else 0)
        return arr

    def fs_transcript_parity(self, domain: bytes, payload: bytes) -> tuple[Fp4, bytes, int]:
        d_buf = (ctypes.c_uint8 * max(1, len(domain))).from_buffer_copy(domain if domain else b"\x00")
        p_buf = (ctypes.c_uint8 * max(1, len(payload))).from_buffer_copy(payload if payload else b"\x00")
        out_fp4 = (ctypes.c_uint32 * 4)()
        out_st = (ctypes.c_uint8 * 32)()
        comp = ctypes.c_uint64(0)
        self._lib.zklut_fs_transcript_parity(
            d_buf, len(domain), p_buf, len(payload), out_fp4, out_st, ctypes.byref(comp)
        )
        return Fp4(int(out_fp4[0]), int(out_fp4[1]), int(out_fp4[2]), int(out_fp4[3])), bytes(out_st), int(comp.value)

    def wh_logup_bench(
        self,
        codes_u8: np.ndarray,
        x_batch: np.ndarray,
        gammas_fp: np.ndarray,
        *,
        zk_blinded: bool = False,
    ) -> NativeWhResult:
        c = np.ascontiguousarray(codes_u8, dtype=np.uint8)
        x = np.ascontiguousarray(x_batch, dtype=np.uint32)
        g = np.ascontiguousarray(gammas_fp, dtype=np.uint32)
        m_out, g_blk, stages = c.shape
        b_dim = x.shape[0]
        st = _CWhLogUpStats()
        self._lib.zklut_wh_logup_bench(
            c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            g.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            m_out,
            g_blk,
            stages,
            b_dim,
            1 if zk_blinded else 0,
            ctypes.byref(st),
        )
        return NativeWhResult(
            verified=bool(st.verified),
            claimed_eval=Fp4(int(st.claimed_eval[0]), int(st.claimed_eval[1]), int(st.claimed_eval[2]), int(st.claimed_eval[3])),
            entry_frac=Fp4(int(st.entry_frac[0]), int(st.entry_frac[1]), int(st.entry_frac[2]), int(st.entry_frac[3])),
            hist_frac=Fp4(int(st.hist_frac[0]), int(st.hist_frac[1]), int(st.hist_frac[2]), int(st.hist_frac[3])),
            blake3_compressions=int(st.blake3_compressions),
            committed_weight_elems=int(st.committed_weight_elems),
            proof_bytes=int(st.proof_bytes),
            elapsed_us=float(st.elapsed_us),
        )

    def basefold_bench(
        self,
        evals: list[Fp4],
        point_z: list[Fp4],
        *,
        rate_inv: int = 2,
        num_queries: int = 162,
        pow_bits: int = 4,
        zk_blinded: bool = False,
        seed: int = 20261215,
    ) -> NativeBaseFoldResult:
        ev_arr = np.array([[e.c0, e.c1, e.c2, e.c3] for e in evals], dtype=np.uint32)
        z_arr = np.array([[e.c0, e.c1, e.c2, e.c3] for e in point_z], dtype=np.uint32)
        st = _CBaseFoldStats()
        self._lib.zklut_basefold_bench(
            ev_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            len(evals),
            z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            len(point_z),
            rate_inv,
            num_queries,
            pow_bits,
            1 if zk_blinded else 0,
            seed,
            ctypes.byref(st),
        )
        return NativeBaseFoldResult(
            verified=bool(st.verified),
            commit_root=bytes(st.commit_root),
            eval_val=Fp4(int(st.eval_val[0]), int(st.eval_val[1]), int(st.eval_val[2]), int(st.eval_val[3])),
            pow_nonce=int(st.pow_nonce),
            proof_bytes=int(st.proof_bytes),
            prover_b3=int(st.prover_b3),
            verifier_b3=int(st.verifier_b3),
            commit_us=float(st.commit_us),
            prove_us=float(st.prove_us),
            verify_us=float(st.verify_us),
        )

    def crossover_bench(
        self,
        m_out: int,
        k_in: int,
        stages: int,
        batch_size: int,
        *,
        zk_blinded: bool = False,
        threads: int = 1,
        seed: int = 20261215,
    ) -> NativeCrossoverResult:
        st = _CCrossoverStats()
        self._lib.zklut_crossover_bench(
            m_out, k_in, stages, batch_size, 1 if zk_blinded else 0, threads, seed, ctypes.byref(st)
        )
        return NativeCrossoverResult(
            zklut_prove_us=float(st.zklut_prove_us),
            sable_fp8_prove_us=float(st.sable_fp8_prove_us),
            sable_fp4_prove_us=float(st.sable_fp4_prove_us),
            zklut_b3=int(st.zklut_b3),
            sable_fp8_b3=int(st.sable_fp8_b3),
            sable_fp4_b3=int(st.sable_fp4_b3),
            zklut_committed_elems=int(st.zklut_committed_elems),
            dense_committed_elems=int(st.dense_committed_elems),
            zklut_proof_bytes=int(st.zklut_proof_bytes),
            zklut_verified=bool(st.zklut_verified),
            checksum=int(st.checksum),
        )

    def gf128_carry_tax_bench(self, int_width_bits: int = 24, num_adds: int = 200_000) -> NativeGf128Report:
        rep = _CGf128Report()
        self._lib.zklut_gf128_carry_tax_bench(int_width_bits, num_adds, ctypes.byref(rep))
        return NativeGf128Report(
            int_width_bits=int(rep.int_width_bits),
            clmul_vs_scalar_mismatches=int(rep.clmul_vs_scalar_mismatches),
            num_int_adds=int(rep.num_int_adds),
            char2_field_muls_per_add=int(rep.char2_field_muls_per_add),
            koalabear_field_muls_per_add=int(rep.koalabear_field_muls_per_add),
            gf128_raw_mul_ns=float(rep.gf128_raw_mul_ns),
            koalabear_fp4_mul_ns=float(rep.koalabear_fp4_mul_ns),
            gf128_int_add_circuit_ns=float(rep.gf128_int_add_circuit_ns),
            koalabear_int_add_ns=float(rep.koalabear_int_add_ns),
            carry_tax_wall_ratio=float(rep.carry_tax_wall_ratio),
            checksum=int(rep.checksum),
        )
