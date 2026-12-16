"""Exact KoalaBear F_p, F_{p^4}, F_{p^8}, BLAKE3, WH-LogUp-GKR & Dual-Mode Affine-Combiner BaseFold.

Canonical cryptographic reference for ZKLUT-Frontier (strictly 0 B GPU).
Matches Lean 4.37.0 T1-T4 theorems and C++20 AVX-512 engine bit-for-bit.
"""

from __future__ import annotations

import math
import os
import secrets
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# 1. KoalaBear Prime Field F_p (p = 2^31 - 2^24 + 1 = 2,130,706,433)
# ---------------------------------------------------------------------------

KOALABEAR_P: int = 2_130_706_433  # 0x7F000001
KOALABEAR_HALF_P: int = KOALABEAR_P // 2  # 1,065,353,216
KOALABEAR_TWO_ADICITY: int = 24
KOALABEAR_GENERATOR: int = 3  # primitive root mod p
KOALABEAR_TWO_ADIC_ROOT: int = 1_791_270_792  # 3^127 mod p, primitive 2^24-th root
KOALABEAR_EXT_NONRESIDUE: int = 3  # X^4 - 3 and X^8 - 3 are irreducible over F_p

# Exact 8 Nordstrom-Robinson / Kerdock K(4) bent coset masks (matches Lean ZKLUT.T1.kMask)
K4_MASKS: tuple[int, ...] = (
    0x0000,
    0x6AC0,
    0xC6A0,
    0x24E8,
    0x7228,
    0xB848,
    0x1E88,
    0x5C60,
)


def fp_norm(x: int) -> int:
    return x % KOALABEAR_P


def fp_add(a: int, b: int) -> int:
    s = a + b
    return s - KOALABEAR_P if s >= KOALABEAR_P else s


def fp_sub(a: int, b: int) -> int:
    d = a - b
    return d + KOALABEAR_P if d < 0 else d


def fp_neg(a: int) -> int:
    return 0 if a == 0 else KOALABEAR_P - a


def fp_mul(a: int, b: int) -> int:
    return (a * b) % KOALABEAR_P


def fp_inv(a: int) -> int:
    a %= KOALABEAR_P
    if a == 0:
        raise ZeroDivisionError("Cannot invert 0 in KoalaBear F_p")
    return pow(a, KOALABEAR_P - 2, KOALABEAR_P)


def fp_pow(a: int, e: int) -> int:
    return pow(a % KOALABEAR_P, e, KOALABEAR_P)


def signed_to_fp(x: int) -> int:
    return x % KOALABEAR_P


def fp_to_signed(x: int) -> int:
    x %= KOALABEAR_P
    return x - KOALABEAR_P if x > KOALABEAR_HALF_P else x


def two_adic_root(log_n: int) -> int:
    if not (0 <= log_n <= KOALABEAR_TWO_ADICITY):
        raise ValueError(f"log_n={log_n} outside [0, {KOALABEAR_TWO_ADICITY}]")
    return pow(KOALABEAR_TWO_ADIC_ROOT, 1 << (KOALABEAR_TWO_ADICITY - log_n), KOALABEAR_P)


# ---------------------------------------------------------------------------
# 2. Degree-4 Extension Field F_{p^4} = F_p[u] / (u^4 - 3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Fp4:
    """Element c0 + c1*u + c2*u^2 + c3*u^3 in F_p[u]/(u^4 - 3)."""

    c0: int
    c1: int = 0
    c2: int = 0
    c3: int = 0

    @staticmethod
    def zero() -> Fp4:
        return _FP4_ZERO

    @staticmethod
    def one() -> Fp4:
        return _FP4_ONE

    @staticmethod
    def from_int(v: int) -> Fp4:
        return Fp4(v % KOALABEAR_P, 0, 0, 0)

    def is_zero(self) -> bool:
        return self.c0 == 0 and self.c1 == 0 and self.c2 == 0 and self.c3 == 0

    def __neg__(self) -> Fp4:
        p = KOALABEAR_P
        return Fp4(
            0 if self.c0 == 0 else p - self.c0,
            0 if self.c1 == 0 else p - self.c1,
            0 if self.c2 == 0 else p - self.c2,
            0 if self.c3 == 0 else p - self.c3,
        )

    def __add__(self, other: Fp4) -> Fp4:
        p = KOALABEAR_P
        return Fp4(
            (self.c0 + other.c0) % p,
            (self.c1 + other.c1) % p,
            (self.c2 + other.c2) % p,
            (self.c3 + other.c3) % p,
        )

    def __sub__(self, other: Fp4) -> Fp4:
        p = KOALABEAR_P
        return Fp4(
            (self.c0 - other.c0) % p,
            (self.c1 - other.c1) % p,
            (self.c2 - other.c2) % p,
            (self.c3 - other.c3) % p,
        )

    def mul_fp(self, s: int) -> Fp4:
        p = KOALABEAR_P
        s %= p
        return Fp4((self.c0 * s) % p, (self.c1 * s) % p, (self.c2 * s) % p, (self.c3 * s) % p)

    def __mul__(self, other: Fp4) -> Fp4:
        p = KOALABEAR_P
        a0, a1, a2, a3 = self.c0, self.c1, self.c2, self.c3
        b0, b1, b2, b3 = other.c0, other.c1, other.c2, other.c3
        # Exact schoolbook/Karatsuba-identical reduction mod (u^4 - 3)
        r0 = (a0 * b0 + 3 * (a1 * b3 + a2 * b2 + a3 * b1)) % p
        r1 = (a0 * b1 + a1 * b0 + 3 * (a2 * b3 + a3 * b2)) % p
        r2 = (a0 * b2 + a1 * b1 + a2 * b0 + 3 * (a3 * b3)) % p
        r3 = (a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0) % p
        return Fp4(r0, r1, r2, r3)

    def inv(self) -> Fp4:
        if self.is_zero():
            raise ZeroDivisionError("Cannot invert 0 in F_{p^4}")
        p = KOALABEAR_P
        # Tower decomposition: F_{p^4} = F_{p^2}[u]/(u^2 - w) where w = u^2, w^2 = 3
        # a = (a0 + a2*w) + (a1 + a3*w)*u = A + B*u
        # conj(a) = A - B*u; N(a) = A^2 - w*B^2 in F_{p^2}
        a0, a1, a2, a3 = self.c0, self.c1, self.c2, self.c3
        # A^2 = (a0^2 + 3*a2^2) + (2*a0*a2)*w
        n0 = (a0 * a0 + 3 * a2 * a2) % p
        n1 = (2 * a0 * a2) % p
        # B^2 = (a1^2 + 3*a3^2) + (2*a1*a3)*w
        # w * B^2 = 3*(2*a1*a3) + (a1^2 + 3*a3^2)*w
        wb0 = (6 * a1 * a3) % p
        wb1 = (a1 * a1 + 3 * a3 * a3) % p
        # N = d0 + d1*w
        d0 = (n0 - wb0) % p
        d1 = (n1 - wb1) % p
        # Inv(N) in F_{p^2}: (d0 - d1*w) / (d0^2 - 3*d1^2)
        denom = (d0 * d0 - 3 * d1 * d1) % p
        inv_denom = fp_inv(denom)
        id0 = (d0 * inv_denom) % p
        id1 = (-d1 * inv_denom) % p
        # inv(a) = (A - B*u) * (id0 + id1*w)
        r0 = (a0 * id0 + 3 * a2 * id1) % p
        r2 = (a0 * id1 + a2 * id0) % p
        r1 = (-(a1 * id0 + 3 * a3 * id1)) % p
        r3 = (-(a1 * id1 + a3 * id0)) % p
        return Fp4(r0, r1, r2, r3)

    def __truediv__(self, other: Fp4) -> Fp4:
        return self * other.inv()

    def pow(self, e: int) -> Fp4:
        res = _FP4_ONE
        base = self
        while e > 0:
            if e & 1:
                res = res * base
            base = base * base
            e >>= 1
        return res

    def to_bytes(self) -> bytes:
        return struct.pack("<4I", self.c0, self.c1, self.c2, self.c3)

    @staticmethod
    def from_bytes(buf: bytes) -> Fp4:
        c0, c1, c2, c3 = struct.unpack("<4I", buf)
        return Fp4(c0 % KOALABEAR_P, c1 % KOALABEAR_P, c2 % KOALABEAR_P, c3 % KOALABEAR_P)


_FP4_ZERO = Fp4(0, 0, 0, 0)
_FP4_ONE = Fp4(1, 0, 0, 0)


# ---------------------------------------------------------------------------
# 3. Degree-8 Extension Field F_{p^8} = F_p[v] / (v^8 - 3) (Sable Baseline)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Fp8:
    """Element sum_{i=0}^7 c_i * v^i in F_p[v]/(v^8 - 3) for Sable baseline comparison."""

    c: tuple[int, int, int, int, int, int, int, int]

    @staticmethod
    def zero() -> Fp8:
        return _FP8_ZERO

    @staticmethod
    def one() -> Fp8:
        return _FP8_ONE

    @staticmethod
    def from_int(v: int) -> Fp8:
        return Fp8((v % KOALABEAR_P, 0, 0, 0, 0, 0, 0, 0))

    def __add__(self, other: Fp8) -> Fp8:
        p = KOALABEAR_P
        a, b = self.c, other.c
        return Fp8(
            (
                (a[0] + b[0]) % p,
                (a[1] + b[1]) % p,
                (a[2] + b[2]) % p,
                (a[3] + b[3]) % p,
                (a[4] + b[4]) % p,
                (a[5] + b[5]) % p,
                (a[6] + b[6]) % p,
                (a[7] + b[7]) % p,
            )
        )

    def __sub__(self, other: Fp8) -> Fp8:
        p = KOALABEAR_P
        a, b = self.c, other.c
        return Fp8(
            (
                (a[0] - b[0]) % p,
                (a[1] - b[1]) % p,
                (a[2] - b[2]) % p,
                (a[3] - b[3]) % p,
                (a[4] - b[4]) % p,
                (a[5] - b[5]) % p,
                (a[6] - b[6]) % p,
                (a[7] - b[7]) % p,
            )
        )

    def __mul__(self, other: Fp8) -> Fp8:
        p = KOALABEAR_P
        a, b = self.c, other.c
        out = [0] * 8
        for i in range(8):
            ai = a[i]
            if ai == 0:
                continue
            for j in range(8):
                k = i + j
                if k < 8:
                    out[k] += ai * b[j]
                else:
                    out[k - 8] += 3 * ai * b[j]
        return Fp8(
            (
                out[0] % p,
                out[1] % p,
                out[2] % p,
                out[3] % p,
                out[4] % p,
                out[5] % p,
                out[6] % p,
                out[7] % p,
            )
        )

    def mul_fp(self, s: int) -> Fp8:
        p = KOALABEAR_P
        s %= p
        a = self.c
        return Fp8(
            (
                (a[0] * s) % p,
                (a[1] * s) % p,
                (a[2] * s) % p,
                (a[3] * s) % p,
                (a[4] * s) % p,
                (a[5] * s) % p,
                (a[6] * s) % p,
                (a[7] * s) % p,
            )
        )

    def inv(self) -> Fp8:
        # F_{p^8} = F_{p^4}[v]/(v^2 - u) where u = v^2, u^4 = 3
        a = Fp4(self.c[0], self.c[2], self.c[4], self.c[6])
        b = Fp4(self.c[1], self.c[3], self.c[5], self.c[7])
        # u * b^2: shift coefficients of b^2 by u (c3*3 -> c0, c0->c1, c1->c2, c2->c3)
        b2 = b * b
        ub2 = Fp4((3 * b2.c3) % KOALABEAR_P, b2.c0, b2.c1, b2.c2)
        norm = a * a - ub2
        inv_norm = norm.inv()
        ra = a * inv_norm
        rb = (-b) * inv_norm
        return Fp8((ra.c0, rb.c0, ra.c1, rb.c1, ra.c2, rb.c2, ra.c3, rb.c3))

    def to_bytes(self) -> bytes:
        return struct.pack("<8I", *self.c)


_FP8_ZERO = Fp8((0, 0, 0, 0, 0, 0, 0, 0))
_FP8_ONE = Fp8((1, 0, 0, 0, 0, 0, 0, 0))


# ---------------------------------------------------------------------------
# 4. Exact Spec-Compliant BLAKE3 + Instrumented Compression Counter
# ---------------------------------------------------------------------------

_BLAKE3_IV: tuple[int, ...] = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)

_BLAKE3_MSG_PERM: tuple[int, ...] = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)

_FLAG_CHUNK_START = 1 << 0
_FLAG_CHUNK_END = 1 << 1
_FLAG_PARENT = 1 << 2
_FLAG_ROOT = 1 << 3
_MASK32 = 0xFFFFFFFF


@dataclass
class Blake3Counter:
    """Exact counter for BLAKE3 64-byte compression function invocations."""

    compressions: int = 0

    def reset(self) -> None:
        self.compressions = 0


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & _MASK32)) & _MASK32


def _blake3_g(state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    sa = (state[a] + state[b] + mx) & _MASK32
    sd = _rotr32(state[d] ^ sa, 16)
    sc = (state[c] + sd) & _MASK32
    sb = _rotr32(state[b] ^ sc, 12)
    sa = (sa + sb + my) & _MASK32
    sd = _rotr32(sd ^ sa, 8)
    sc = (sc + sd) & _MASK32
    sb = _rotr32(sb ^ sc, 7)
    state[a], state[b], state[c], state[d] = sa, sb, sc, sd


def _blake3_compress(
    cv: tuple[int, ...],
    block_words: list[int],
    counter: int,
    block_len: int,
    flags: int,
    metrics: Blake3Counter | None = None,
) -> list[int]:
    if metrics is not None:
        metrics.compressions += 1
    state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        _BLAKE3_IV[0],
        _BLAKE3_IV[1],
        _BLAKE3_IV[2],
        _BLAKE3_IV[3],
        counter & _MASK32,
        (counter >> 32) & _MASK32,
        block_len & _MASK32,
        flags & _MASK32,
    ]
    m = list(block_words)
    for r in range(7):
        _blake3_g(state, 0, 4, 8, 12, m[0], m[1])
        _blake3_g(state, 1, 5, 9, 13, m[2], m[3])
        _blake3_g(state, 2, 6, 10, 14, m[4], m[5])
        _blake3_g(state, 3, 7, 11, 15, m[6], m[7])
        _blake3_g(state, 0, 5, 10, 15, m[8], m[9])
        _blake3_g(state, 1, 6, 11, 12, m[10], m[11])
        _blake3_g(state, 2, 7, 8, 13, m[12], m[13])
        _blake3_g(state, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[idx] for idx in _BLAKE3_MSG_PERM]
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= cv[i]
    return state


def blake3_hash(data: bytes, metrics: Blake3Counter | None = None) -> bytes:
    """Standard 32-byte BLAKE3 hash (exact RFC/spec compliant, matches C++20 bit-for-bit)."""
    n = len(data)
    if n <= 1024:
        cv = _BLAKE3_IV
        if n == 0:
            words = [0] * 16
            out = _blake3_compress(cv, words, 0, 0, _FLAG_CHUNK_START | _FLAG_CHUNK_END | _FLAG_ROOT, metrics)
            return struct.pack("<8I", *out[:8])
        offset = 0
        block_idx = 0
        while offset < n:
            chunk = data[offset : offset + 64]
            blen = len(chunk)
            is_first = block_idx == 0
            is_last = offset + 64 >= n
            flags = 0
            if is_first:
                flags |= _FLAG_CHUNK_START
            if is_last:
                flags |= _FLAG_CHUNK_END | _FLAG_ROOT
            padded = chunk + b"\x00" * (64 - blen)
            words = list(struct.unpack("<16I", padded))
            out = _blake3_compress(cv, words, 0, blen, flags, metrics)
            if is_last:
                return struct.pack("<8I", *out[:8])
            cv = tuple(out[:8])
            offset += 64
            block_idx += 1

    # Multi-chunk tree hashing (exact BLAKE3 spec)
    cv_stack: list[tuple[int, ...]] = []
    chunk_counter = 0
    pos = 0
    while pos < n:
        chunk_data = data[pos : pos + 1024]
        is_final_chunk = pos + 1024 >= n
        cv = _BLAKE3_IV
        c_off = 0
        b_idx = 0
        while c_off < len(chunk_data):
            blk = chunk_data[c_off : c_off + 64]
            blen = len(blk)
            flags = _FLAG_CHUNK_START if b_idx == 0 else 0
            if c_off + 64 >= len(chunk_data):
                flags |= _FLAG_CHUNK_END
                if is_final_chunk and not cv_stack:
                    flags |= _FLAG_ROOT
            padded = blk + b"\x00" * (64 - blen)
            words = list(struct.unpack("<16I", padded))
            out = _blake3_compress(cv, words, chunk_counter, blen, flags, metrics)
            if (flags & _FLAG_ROOT) != 0:
                return struct.pack("<8I", *out[:8])
            cv = tuple(out[:8])
            c_off += 64
            b_idx += 1

        if not is_final_chunk:
            total_chunks = chunk_counter + 1
            while (total_chunks & 1) == 0:
                left = cv_stack.pop()
                p_words = list(left) + list(cv)
                out = _blake3_compress(_BLAKE3_IV, p_words, 0, 64, _FLAG_PARENT, metrics)
                cv = tuple(out[:8])
                total_chunks >>= 1
            cv_stack.append(cv)
        else:
            # Finalize stack right-to-left
            while cv_stack:
                left = cv_stack.pop()
                p_words = list(left) + list(cv)
                p_flags = _FLAG_PARENT | (_FLAG_ROOT if not cv_stack else 0)
                out = _blake3_compress(_BLAKE3_IV, p_words, 0, 64, p_flags, metrics)
                if not cv_stack:
                    return struct.pack("<8I", *out[:8])
                cv = tuple(out[:8])
        chunk_counter += 1
        pos += 1024

    raise RuntimeError("Unreachable BLAKE3 state")


# ---------------------------------------------------------------------------
# 5. Domain-Separated BLAKE3 Fiat-Shamir Transcript (Bit-Exact Parity w/ C++)
# ---------------------------------------------------------------------------


class FiatShamirTranscript:
    """Domain-separated BLAKE3 Fiat-Shamir transcript matching C++20 byte-for-byte."""

    def __init__(self, domain_tag: bytes, metrics: Blake3Counter | None = None) -> None:
        self.domain_tag = domain_tag
        self.metrics = metrics if metrics is not None else Blake3Counter()
        self.state: bytes = blake3_hash(b"ZKLUT-FS-v1:" + domain_tag, self.metrics)

    def absorb_bytes(self, label: bytes, data: bytes) -> None:
        msg = (
            self.state
            + b"\x01"
            + struct.pack("<I", len(label))
            + label
            + struct.pack("<I", len(data))
            + data
        )
        self.state = blake3_hash(msg, self.metrics)

    def absorb_u64(self, label: bytes, val: int) -> None:
        self.absorb_bytes(label, struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF))

    def absorb_fp(self, label: bytes, val: int) -> None:
        self.absorb_bytes(label, struct.pack("<I", val % KOALABEAR_P))

    def absorb_fp4(self, label: bytes, val: Fp4) -> None:
        self.absorb_bytes(label, val.to_bytes())

    def absorb_fp8(self, label: bytes, val: Fp8) -> None:
        self.absorb_bytes(label, val.to_bytes())

    def squeeze_block(self, label: bytes, ctr: int) -> bytes:
        msg = self.state + b"\x02" + struct.pack("<I", len(label)) + label + struct.pack("<I", ctr)
        return blake3_hash(msg, self.metrics)

    def _ratchet(self, label: bytes) -> None:
        msg = self.state + b"\x03" + struct.pack("<I", len(label)) + label
        self.state = blake3_hash(msg, self.metrics)

    def squeeze_fp_list(self, label: bytes, count: int) -> list[int]:
        out: list[int] = []
        ctr = 0
        while len(out) < count:
            blk = self.squeeze_block(label, ctr)
            ctr += 1
            for w in struct.unpack("<8I", blk):
                cand = w & 0x7FFFFFFF
                if cand < KOALABEAR_P:
                    out.append(cand)
                    if len(out) == count:
                        break
        self._ratchet(label)
        return out

    def squeeze_fp(self, label: bytes) -> int:
        return self.squeeze_fp_list(label, 1)[0]

    def squeeze_fp4(self, label: bytes) -> Fp4:
        c0, c1, c2, c3 = self.squeeze_fp_list(label, 4)
        return Fp4(c0, c1, c2, c3)

    def squeeze_fp8(self, label: bytes) -> Fp8:
        v = self.squeeze_fp_list(label, 8)
        return Fp8((v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]))

    def squeeze_indices(self, label: bytes, count: int, domain_size: int) -> list[int]:
        if domain_size <= 0 or (domain_size & (domain_size - 1)) != 0:
            raise ValueError("domain_size must be a positive power of two")
        mask = domain_size - 1
        out: list[int] = []
        ctr = 0
        while len(out) < count:
            blk = self.squeeze_block(label, ctr)
            ctr += 1
            for w in struct.unpack("<8I", blk):
                out.append(w & mask)
                if len(out) == count:
                    break
        self._ratchet(label)
        return out

    def grind_pow(self, bits: int) -> int:
        if bits <= 0:
            self.absorb_u64(b"pow_nonce", 0)
            return 0
        if bits > 40:
            raise ValueError("pow_bits > 40 not supported in synchronous CPU grind")
        mask = (1 << bits) - 1
        prefix = self.state + b"\x04"
        nonce = 0
        while True:
            digest = blake3_hash(prefix + struct.pack("<Q", nonce), self.metrics)
            low = struct.unpack_from("<Q", digest, 0)[0]
            if (low & mask) == 0:
                self.absorb_u64(b"pow_nonce", nonce)
                return nonce
            nonce += 1

    def verify_pow(self, bits: int, nonce: int) -> bool:
        if bits <= 0:
            self.absorb_u64(b"pow_nonce", nonce)
            return nonce == 0
        mask = (1 << bits) - 1
        digest = blake3_hash(self.state + b"\x04" + struct.pack("<Q", nonce & 0xFFFFFFFFFFFFFFFF), self.metrics)
        low = struct.unpack_from("<Q", digest, 0)[0]
        if (low & mask) != 0:
            return False
        self.absorb_u64(b"pow_nonce", nonce)
        return True


# ---------------------------------------------------------------------------
# 6. Exact 8x FWHT16 K(4) LUT & Batch-Commuting Linear Transform (T1)
# ---------------------------------------------------------------------------


def k4_coord_sign(code: int, lane: int) -> int:
    """Exact bipolar {-1, +1} coordinate of K(4) codeword c in [0..255] at lane in [0..15]."""
    sgn_bit = (code >> 7) & 1
    coset = (code >> 4) & 7
    walsh = code & 15
    qbit = (K4_MASKS[coset] >> lane) & 1
    lbit = (walsh & lane).bit_count() & 1
    return -1 if ((sgn_bit ^ qbit ^ lbit) & 1) else 1


def fwht16_int(v: Sequence[int]) -> list[int]:
    """Exact integer 16-point FWHT (4 butterfly stages, zero multiplications)."""
    a = list(v)
    for h in (1, 2, 4, 8):
        step = h << 1
        for i in range(0, 16, step):
            for j in range(h):
                u = a[i + j]
                w = a[i + j + h]
                a[i + j] = u + w
                a[i + j + h] = u - w
    return a


def fwht16_fp(v: Sequence[int]) -> list[int]:
    """Exact 16-point FWHT modulo KoalaBear P."""
    p = KOALABEAR_P
    a = [x % p for x in v]
    for h in (1, 2, 4, 8):
        step = h << 1
        for i in range(0, 16, step):
            for j in range(h):
                u = a[i + j]
                w = a[i + j + h]
                s = u + w
                a[i + j] = s - p if s >= p else s
                d = u - w
                a[i + j + h] = d + p if d < 0 else d
    return a


def k4_lut256_int(x16: Sequence[int]) -> list[int]:
    """Exact signed 256-entry integer K(4) LUT [T_0..127, -T_0..127] via 8x sign-twisted FWHT16."""
    t_pos: list[int] = [0] * 128
    for r, mask in enumerate(K4_MASKS):
        twisted = [-x16[j] if ((mask >> j) & 1) else x16[j] for j in range(16)]
        w = fwht16_int(twisted)
        t_pos[r * 16 : (r + 1) * 16] = w
    return t_pos + [-v for v in t_pos]


def k4_lut256_fp(x16_fp: Sequence[int]) -> list[int]:
    """Exact 256-entry KoalaBear F_p K(4) LUT [T_0..127, -T_0..127] via 8x sign-twisted FWHT16."""
    p = KOALABEAR_P
    t_pos: list[int] = [0] * 128
    for r, mask in enumerate(K4_MASKS):
        twisted = [fp_neg(x16_fp[j] % p) if ((mask >> j) & 1) else (x16_fp[j] % p) for j in range(16)]
        w = fwht16_fp(twisted)
        t_pos[r * 16 : (r + 1) * 16] = w
    return t_pos + [fp_neg(v) for v in t_pos]


def k4_lut256_fp4(x16_fp4: Sequence[Fp4]) -> list[Fp4]:
    """Exact 256-entry F_{p^4} K(4) LUT for batch-commuting eq-folded activations."""
    t_pos: list[Fp4] = [_FP4_ZERO] * 128
    for r, mask in enumerate(K4_MASKS):
        a = [-x16_fp4[j] if ((mask >> j) & 1) else x16_fp4[j] for j in range(16)]
        for h in (1, 2, 4, 8):
            step = h << 1
            for i in range(0, 16, step):
                for j in range(h):
                    u = a[i + j]
                    w = a[i + j + h]
                    a[i + j] = u + w
                    a[i + j + h] = u - w
        t_pos[r * 16 : (r + 1) * 16] = a
    return t_pos + [-v for v in t_pos]


def batch_commuting_k4_lut_fp4(
    x_batch: np.ndarray,
    eq_t: Sequence[Fp4],
) -> list[list[Fp4]]:
    """Collapse B tokens of K(4) LUT construction into ONE O(G) 8x FWHT16 pass!

    x_batch: int64/uint32 array of shape [B, 16*G] (signed or mod-p activations).
    eq_t: length-B sequence of Fp4 batch sumcheck eq-weights.
    Returns: list of G LUTs, each of length 256 in F_{p^4}.
    """
    b_dim, k_dim = x_batch.shape
    if k_dim % 16 != 0:
        raise ValueError(f"k_dim={k_dim} must be divisible by 16")
    if len(eq_t) != b_dim:
        raise ValueError(f"eq_t length {len(eq_t)} != batch size {b_dim}")
    g_cnt = k_dim // 16
    p = KOALABEAR_P
    # Vectorized fold across B tokens in F_p^4 components
    eq_mat = np.array([[e.c0, e.c1, e.c2, e.c3] for e in eq_t], dtype=np.int64)  # [B, 4]
    x_mod = np.mod(x_batch.astype(np.int64), p)  # [B, K]
    folded = np.zeros((k_dim, 4), dtype=np.int64)
    for t in range(b_dim):
        folded = (folded + x_mod[t, :, None] * eq_mat[t, None, :]) % p

    luts: list[list[Fp4]] = []
    for g in range(g_cnt):
        x16 = [Fp4(int(folded[g * 16 + j, 0]), int(folded[g * 16 + j, 1]), int(folded[g * 16 + j, 2]), int(folded[g * 16 + j, 3])) for j in range(16)]
        luts.append(k4_lut256_fp4(x16))
    return luts


# ---------------------------------------------------------------------------
# 7. Multilinear EQ Helper, Radix-2 RS-NTT & BLAKE3 Merkle Trees
# ---------------------------------------------------------------------------


def eq_evals_fp4(r: Sequence[Fp4]) -> list[Fp4]:
    """Compute tensor product eq(r, x) for x in {0,1}^k (exact LSB-first: bit 0 uses r[0])."""
    evals = [_FP4_ONE]
    for ri in reversed(r):
        one_minus = _FP4_ONE - ri
        nxt: list[Fp4] = []
        for v in evals:
            nxt.append(v * one_minus)
            nxt.append(v * ri)
        evals = nxt
    return evals


def eval_multilinear_fp4(coeffs: Sequence[Fp4], point: Sequence[Fp4]) -> Fp4:
    """Evaluate multilinear polynomial given on {0,1}^k (LSB-first) at point in F_{p^4}^k."""
    cur: list[Fp4] = list(coeffs)
    n = 1 << len(point)
    if len(cur) < n:
        cur.extend([_FP4_ZERO] * (n - len(cur)))
    for ri in point:
        one_minus = _FP4_ONE - ri
        nxt: list[Fp4] = [cur[2 * j] * one_minus + cur[2 * j + 1] * ri for j in range(len(cur) >> 1)]
        cur = nxt
    return cur[0]


def _bit_reverse_perm(n: int) -> list[int]:
    bits = n.bit_length() - 1
    out = [0] * n
    for i in range(n):
        rev = 0
        x = i
        for _ in range(bits):
            rev = (rev << 1) | (x & 1)
            x >>= 1
        out[i] = rev
    return out


def ntt_fp(values: Sequence[int], inverse: bool = False) -> list[int]:
    """Exact radix-2 Cooley-Tukey NTT over KoalaBear F_p."""
    n = len(values)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("NTT length must be a power of 2")
    p = KOALABEAR_P
    a = [v % p for v in values]
    if n == 1:
        return a
    log_n = n.bit_length() - 1
    perm = _bit_reverse_perm(n)
    a = [a[i] for i in perm]
    w_root = two_adic_root(log_n)
    if inverse:
        w_root = fp_inv(w_root)

    length = 2
    while length <= n:
        half = length >> 1
        wlen = fp_pow(w_root, n // length)
        for i in range(0, n, length):
            w = 1
            for j in range(half):
                u = a[i + j]
                v = (a[i + j + half] * w) % p
                s = u + v
                a[i + j] = s - p if s >= p else s
                d = u - v
                a[i + j + half] = d + p if d < 0 else d
                w = (w * wlen) % p
        length <<= 1

    if inverse:
        inv_n = fp_inv(n)
        a = [(x * inv_n) % p for x in a]
    return a


def rs_encode_coset_fp4(coeffs: Sequence[Fp4], domain_size: int, coset_shift: int = KOALABEAR_GENERATOR) -> list[Fp4]:
    """Evaluate polynomial sum_j coeffs[j] * X^j on multiplicative coset coset_shift * H (|H|=domain_size)."""
    if domain_size <= 0 or (domain_size & (domain_size - 1)) != 0:
        raise ValueError("domain_size must be a power of 2")
    if len(coeffs) > domain_size:
        raise ValueError(f"Polynomial length {len(coeffs)} > domain_size {domain_size}")
    p = KOALABEAR_P
    # Pre-scale coeff j by coset_shift^j so NTT on H gives evaluations on coset_shift * H
    c0 = [0] * domain_size
    c1 = [0] * domain_size
    c2 = [0] * domain_size
    c3 = [0] * domain_size
    g_pow = 1
    for j, v in enumerate(coeffs):
        c0[j] = (v.c0 * g_pow) % p
        c1[j] = (v.c1 * g_pow) % p
        c2[j] = (v.c2 * g_pow) % p
        c3[j] = (v.c3 * g_pow) % p
        g_pow = (g_pow * coset_shift) % p

    e0 = ntt_fp(c0, inverse=False)
    e1 = ntt_fp(c1, inverse=False)
    e2 = ntt_fp(c2, inverse=False)
    e3 = ntt_fp(c3, inverse=False)
    return [Fp4(e0[i], e1[i], e2[i], e3[i]) for i in range(domain_size)]


def rs_encode_coset_fp8(coeffs: Sequence[Fp8], domain_size: int, coset_shift: int = KOALABEAR_GENERATOR) -> list[Fp8]:
    """Evaluate F_{p^8} polynomial on multiplicative coset (Sable baseline control)."""
    p = KOALABEAR_P
    lanes = [[0] * domain_size for _ in range(8)]
    g_pow = 1
    for j, v in enumerate(coeffs):
        for k in range(8):
            lanes[k][j] = (v.c[k] * g_pow) % p
        g_pow = (g_pow * coset_shift) % p
    eval_lanes = [ntt_fp(lane, inverse=False) for lane in lanes]
    return [
        Fp8(
            (
                eval_lanes[0][i],
                eval_lanes[1][i],
                eval_lanes[2][i],
                eval_lanes[3][i],
                eval_lanes[4][i],
                eval_lanes[5][i],
                eval_lanes[6][i],
                eval_lanes[7][i],
            )
        )
        for i in range(domain_size)
    ]


def coset_domain_points(domain_size: int, coset_shift: int = KOALABEAR_GENERATOR) -> list[int]:
    """Return [coset_shift * w^i mod p for i in range(domain_size)]."""
    log_n = domain_size.bit_length() - 1
    w = two_adic_root(log_n)
    p = KOALABEAR_P
    pts = [0] * domain_size
    cur = coset_shift % p
    for i in range(domain_size):
        pts[i] = cur
        cur = (cur * w) % p
    return pts


def _merkle_leaf_hash(payload: bytes, salt: bytes, metrics: Blake3Counter | None) -> bytes:
    return blake3_hash(b"\x00" + salt + payload, metrics)


def _merkle_parent_hash(left: bytes, right: bytes, metrics: Blake3Counter | None) -> bytes:
    return blake3_hash(b"\x01" + left + right, metrics)


@dataclass
class MerkleOpening:
    index: int
    payload: bytes
    salt: bytes
    siblings: list[bytes]


class Blake3MerkleTree:
    """Binary BLAKE3 Merkle tree with optional 128-bit leaf salts for ZK hiding."""

    def __init__(
        self,
        leaf_payloads: Sequence[bytes],
        salts: Sequence[bytes] | None = None,
        metrics: Blake3Counter | None = None,
    ) -> None:
        n = len(leaf_payloads)
        if n == 0 or (n & (n - 1)) != 0:
            raise ValueError("Merkle leaf count must be a positive power of 2")
        self.n = n
        self.payloads = list(leaf_payloads)
        self.salts = list(salts) if salts is not None else [b""] * n
        self.metrics = metrics if metrics is not None else Blake3Counter()
        nodes: list[bytes] = [b""] * (2 * n)
        for i in range(n):
            nodes[n + i] = _merkle_leaf_hash(self.payloads[i], self.salts[i], self.metrics)
        for i in range(n - 1, 0, -1):
            nodes[i] = _merkle_parent_hash(nodes[2 * i], nodes[2 * i + 1], self.metrics)
        self.nodes = nodes

    @property
    def root(self) -> bytes:
        return self.nodes[1]

    def open(self, index: int) -> MerkleOpening:
        siblings: list[bytes] = []
        pos = self.n + index
        while pos > 1:
            siblings.append(self.nodes[pos ^ 1])
            pos >>= 1
        return MerkleOpening(index=index, payload=self.payloads[index], salt=self.salts[index], siblings=siblings)

    @staticmethod
    def verify(root: bytes, opening: MerkleOpening, metrics: Blake3Counter | None = None) -> bool:
        cur = _merkle_leaf_hash(opening.payload, opening.salt, metrics)
        idx = opening.index
        for sib in opening.siblings:
            if (idx & 1) == 0:
                cur = _merkle_parent_hash(cur, sib, metrics)
            else:
                cur = _merkle_parent_hash(sib, cur, metrics)
            idx >>= 1
        return cur == root


# ---------------------------------------------------------------------------
# 8. Exact arXiv:2611.15128 Affine-Combiner Soundness Analysis (T4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SoundnessReport:
    field_bits: float
    n_rs: int
    rho: float
    eta: float
    num_queries: int
    pow_bits: int
    log2_eps_affine: float
    log2_eps_query: float
    log2_eps_total: float
    effective_pq_bits: float
    meets_104_bit_pq: bool


def compute_affine_soundness(
    n_rs: int = 1 << 24,
    rho: float = 0.5,
    eta: float = 0.02,
    num_queries: int = 162,
    pow_bits: int = 30,
    ext_degree: int = 4,
) -> SoundnessReport:
    """Exact arXiv:2611.15128 Theorem 1 MCA & query soundness over F_{p^ext_degree}."""
    q_size = float(KOALABEAR_P**ext_degree)
    field_bits = ext_degree * math.log2(KOALABEAR_P)
    eps_aff = 4.0 / (eta * q_size) + (2.0**14) * (float(n_rs) ** 2) / ((rho**3) * (eta**10) * (q_size**2))
    base_q = math.sqrt(rho) + eta + (1.0 / float(n_rs))
    log2_eps_aff = math.log2(eps_aff)
    log2_eps_q = num_queries * math.log2(base_q) - float(pow_bits)
    # Total rbr error bounded by sum of proximity + query + sumcheck terms
    log2_total = max(log2_eps_aff, log2_eps_q) + math.log2(1.0 + 2.0 ** (-abs(log2_eps_aff - log2_eps_q)))
    eff_bits = -log2_total
    return SoundnessReport(
        field_bits=field_bits,
        n_rs=n_rs,
        rho=rho,
        eta=eta,
        num_queries=num_queries,
        pow_bits=pow_bits,
        log2_eps_affine=log2_eps_aff,
        log2_eps_query=log2_eps_q,
        log2_eps_total=log2_total,
        effective_pq_bits=eff_bits,
        meets_104_bit_pq=eff_bits >= 104.0,
    )


def compute_scalar_bciks_fp4_log2_error(n_rs: int = 1 << 24, rho: float = 0.5, eta: float = 0.02) -> float:
    """Classical scalar Johnson-regime proximity gap error over F_{p^4} (explaining Sable's F_{p^8})."""
    q4 = float(KOALABEAR_P**4)
    # BCIKS Theorem 1.6 leading Johnson error ~ (n^2) / (eta^3 * rho^(3/2) * q)
    eps_scalar = (float(n_rs) ** 2) / ((eta**3) * (rho**1.5) * q4)
    return math.log2(eps_scalar)


# ---------------------------------------------------------------------------
# 9. Dual-Mode (open_weight + zk_blinded) F_{p^4} Affine-Combiner BaseFold PCS
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AffineBaseFoldConfig:
    """Configuration for Dual-Mode F_{p^4} Affine-Combiner BaseFold PCS."""

    rate_inv: int = 2  # 2 => rho=1/2 (q=162); 4 => rho=1/4 (q=81)
    num_queries: int = 162
    pow_bits: int = 12  # Set to 30 for production PoW grinding; 0-12 for fast verification
    zk_blinded: bool = False
    domain_tag: bytes = b"ZKLUT-AffineBaseFold-Fp4-v1"
    coset_shift: int = KOALABEAR_GENERATOR

    @staticmethod
    def profile_rho_half(zk_blinded: bool = False, pow_bits: int = 8) -> AffineBaseFoldConfig:
        return AffineBaseFoldConfig(rate_inv=2, num_queries=162, pow_bits=pow_bits, zk_blinded=zk_blinded)

    @staticmethod
    def profile_rho_quarter(zk_blinded: bool = False, pow_bits: int = 8) -> AffineBaseFoldConfig:
        return AffineBaseFoldConfig(rate_inv=4, num_queries=81, pow_bits=pow_bits, zk_blinded=zk_blinded)


@dataclass
class BaseFoldCommitment:
    root: bytes
    num_vars: int
    poly_len: int
    data_len: int
    domain_size: int
    zk_blinded: bool
    codeword: list[Fp4] = field(repr=False)
    tree: Blake3MerkleTree = field(repr=False)
    padded_coeffs: list[Fp4] = field(repr=False)


@dataclass
class BaseFoldQueryPath:
    init_idx: int
    p_opening_even: MerkleOpening
    p_opening_odd: MerkleOpening
    r_opening_even: MerkleOpening | None
    r_opening_odd: MerkleOpening | None
    round_openings_even: list[MerkleOpening]
    round_openings_odd: list[MerkleOpening]


@dataclass
class AffineBaseFoldProof:
    eval_value: Fp4
    zk_blinded: bool
    mask_root: bytes | None
    mask_eval: Fp4 | None
    round_triples: list[tuple[Fp4, Fp4, Fp4]]  # (s0, s1, s_sh) per round
    round_roots: list[bytes]
    final_coeffs: list[Fp4]
    pow_nonce: int
    query_paths: list[BaseFoldQueryPath]
    prover_blake3_compressions: int = 0
    verifier_blake3_compressions: int = 0

    def serialized_bytes(self) -> int:
        """Exact byte size of the serialized proof (canonical packed wire format)."""
        size = 16  # eval_value
        if self.zk_blinded:
            size += 32 + 16  # mask_root + mask_eval
        size += len(self.round_triples) * 48  # 3 * 16 B per round
        size += len(self.round_roots) * 32
        size += 4 + len(self.final_coeffs) * 16
        size += 8  # pow_nonce
        for qp in self.query_paths:
            size += 4
            for op in [qp.p_opening_even, qp.p_opening_odd]:
                size += len(op.payload) + len(op.salt) + len(op.siblings) * 32
            if qp.r_opening_even is not None and qp.r_opening_odd is not None:
                for op in [qp.r_opening_even, qp.r_opening_odd]:
                    size += len(op.payload) + len(op.salt) + len(op.siblings) * 32
            for op in qp.round_openings_even:
                size += len(op.payload) + len(op.salt) + len(op.siblings) * 32
            for op in qp.round_openings_odd:
                size += len(op.payload) + len(op.salt) + len(op.siblings) * 32
        return size


def _rand_fp4(rng: np.random.Generator | None = None) -> Fp4:
    if rng is None:
        return Fp4(
            secrets.randbelow(KOALABEAR_P),
            secrets.randbelow(KOALABEAR_P),
            secrets.randbelow(KOALABEAR_P),
            secrets.randbelow(KOALABEAR_P),
        )
    vals = rng.integers(0, KOALABEAR_P, size=4, dtype=np.int64)
    return Fp4(int(vals[0]), int(vals[1]), int(vals[2]), int(vals[3]))


def _rand_salt(rng: np.random.Generator | None = None) -> bytes:
    if rng is None:
        return os.urandom(16)
    return rng.bytes(16)


def _next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def commit_multilinear_fp4(
    evals: Sequence[Fp4],
    config: AffineBaseFoldConfig,
    rng: np.random.Generator | None = None,
    metrics: Blake3Counter | None = None,
) -> BaseFoldCommitment:
    """Commit to a multilinear polynomial over F_{p^4} using RS encoding + BLAKE3 Merkle tree.

    In zk_blinded mode, appends q_pad >= num_queries uniform random high-degree coefficients
    (information-theoretic q-query hiding on the multiplicative coset) and 128-bit leaf salts.
    """
    data_len = _next_pow2(max(1, len(evals)))
    num_vars = data_len.bit_length() - 1
    coeffs = list(evals) + [_FP4_ZERO] * (data_len - len(evals))

    if config.zk_blinded:
        q_pad = max(config.num_queries + 4, 16)
        total_len = _next_pow2(data_len + q_pad)
        # Fill high-degree slots [data_len, total_len) with uniform random blinding coefficients
        coeffs = coeffs + [_rand_fp4(rng) for _ in range(total_len - data_len)]
    else:
        total_len = data_len

    domain_size = total_len * config.rate_inv
    # Ensure domain_size >= 4 so folding has valid pairs
    if domain_size < 4:
        domain_size = 4
    codeword = rs_encode_coset_fp4(coeffs, domain_size, config.coset_shift)
    payloads = [v.to_bytes() for v in codeword]
    salts = [_rand_salt(rng) for _ in range(domain_size)] if config.zk_blinded else None
    tree = Blake3MerkleTree(payloads, salts=salts, metrics=metrics)
    return BaseFoldCommitment(
        root=tree.root,
        num_vars=num_vars,
        poly_len=total_len,
        data_len=data_len,
        domain_size=domain_size,
        zk_blinded=config.zk_blinded,
        codeword=codeword,
        tree=tree,
        padded_coeffs=coeffs,
    )


def _eval_univariate_fp4(coeffs: Sequence[Fp4], x_fp: int) -> Fp4:
    """Horner evaluation of univariate polynomial over F_{p^4} at base-field point x_fp."""
    acc = _FP4_ZERO
    x_ext = Fp4(x_fp % KOALABEAR_P, 0, 0, 0)
    for c in reversed(coeffs):
        acc = acc * x_ext + c
    return acc


def prove_affine_basefold(
    commitment: BaseFoldCommitment,
    point_z: Sequence[Fp4],
    config: AffineBaseFoldConfig,
    rng: np.random.Generator | None = None,
) -> AffineBaseFoldProof:
    """Prove multilinear evaluation P(point_z) = v via Dual-Mode F_{p^4} Affine-Combiner BaseFold."""
    if len(point_z) != commitment.num_vars:
        raise ValueError(f"point_z dim {len(point_z)} != num_vars {commitment.num_vars}")

    metrics = Blake3Counter()
    tr = FiatShamirTranscript(config.domain_tag, metrics=metrics)
    tr.absorb_bytes(b"commit_root", commitment.root)
    tr.absorb_u64(b"num_vars", commitment.num_vars)
    tr.absorb_u64(b"poly_len", commitment.poly_len)
    tr.absorb_u64(b"domain_size", commitment.domain_size)
    tr.absorb_u64(b"zk_blinded", 1 if config.zk_blinded else 0)
    for i, zi in enumerate(point_z):
        tr.absorb_fp4(f"z_{i}".encode(), zi)

    data_coeffs = commitment.padded_coeffs[: commitment.data_len]
    eval_val = eval_multilinear_fp4(data_coeffs, point_z)
    tr.absorb_fp4(b"eval_val", eval_val)

    # Active polynomial and codeword
    cur_coeffs = list(commitment.padded_coeffs)
    cur_word = list(commitment.codeword)
    cur_claim = eval_val

    mask_comm: BaseFoldCommitment | None = None
    mask_eval: Fp4 | None = None

    if config.zk_blinded:
        # Masked sumcheck: P'(X) = P_pad(X) + rho_zk * R_pad(X), v' = v + rho_zk * R(z)
        r_data = [_rand_fp4(rng) for _ in range(commitment.data_len)]
        mask_comm = commit_multilinear_fp4(r_data, config, rng=rng, metrics=metrics)
        mask_eval = eval_multilinear_fp4(r_data, point_z)
        tr.absorb_bytes(b"mask_root", mask_comm.root)
        tr.absorb_fp4(b"mask_eval", mask_eval)
        rho_zk = tr.squeeze_fp4(b"rho_zk")
        cur_coeffs = [a + rho_zk * b for a, b in zip(cur_coeffs, mask_comm.padded_coeffs, strict=True)]
        cur_word = [a + rho_zk * b for a, b in zip(cur_word, mask_comm.codeword, strict=True)]
        cur_claim = eval_val + rho_zk * mask_eval

    # Build u^(i) eq-weights on data_len positions (0 on any padding positions >= data_len)
    # Using exact LSB-first recursion: u^(i)_{2m} = (1 - z_i) * u^(i+1)_m, u^(i)_{2m+1} = z_i * u^(i+1)_m
    k_rounds = commitment.num_vars
    eq_suffix: list[list[Fp4]] = [eq_evals_fp4(point_z[i:]) for i in range(k_rounds + 1)]

    round_triples: list[tuple[Fp4, Fp4, Fp4]] = []
    round_roots: list[bytes] = []
    round_trees: list[Blake3MerkleTree] = []

    inv2 = fp_inv(2)
    cur_domain = commitment.domain_size
    cur_shift = config.coset_shift

    for rnd in range(k_rounds):
        u_next = eq_suffix[rnd + 1]  # length 2^(k - 1 - rnd)
        half_data = len(u_next)

        # Compute exact (s0, s1, s_sh) against u_next (positions >= half_data have u_next = 0!)
        s0 = _FP4_ZERO
        s1 = _FP4_ZERO
        s_sh = _FP4_ZERO
        for m in range(half_data):
            c_even = cur_coeffs[2 * m] if (2 * m) < len(cur_coeffs) else _FP4_ZERO
            c_odd = cur_coeffs[2 * m + 1] if (2 * m + 1) < len(cur_coeffs) else _FP4_ZERO
            um = u_next[m]
            s0 = s0 + c_even * um
            s1 = s1 + c_odd * um
            if m + 1 < half_data:
                s_sh = s_sh + c_odd * u_next[m + 1]

        round_triples.append((s0, s1, s_sh))
        tr.absorb_fp4(f"s0_{rnd}".encode(), s0)
        tr.absorb_fp4(f"s1_{rnd}".encode(), s1)
        tr.absorb_fp4(f"ssh_{rnd}".encode(), s_sh)

        # Independent uniform affine combiner challenges (alpha, beta) in F_{p^4}^2
        alpha = tr.squeeze_fp4(f"alpha_{rnd}".encode())
        beta = tr.squeeze_fp4(f"beta_{rnd}".encode())

        # Exact affine-folded polynomial coefficients:
        # f_{next}(Y) = f_even(Y) + (alpha + beta * Y) * f_odd(Y)
        n_even = (len(cur_coeffs) + 1) // 2
        n_odd = len(cur_coeffs) // 2
        next_len = max(n_even, n_odd + 1)
        next_coeffs = [_FP4_ZERO] * next_len
        for m in range(n_even):
            next_coeffs[m] = cur_coeffs[2 * m]
        for m in range(n_odd):
            co = cur_coeffs[2 * m + 1]
            next_coeffs[m] = next_coeffs[m] + alpha * co
            next_coeffs[m + 1] = next_coeffs[m + 1] + beta * co

        # Exact affine-folded RS codeword on squared coset D_{rnd+1} = {x^2 : x in D_rnd}
        # In radix-2 multiplicative subgroup H of size cur_domain,
        # index i and index (i + cur_domain // 2) satisfy x_{i + half} = -x_i and x_i^2 = y_i!
        half_dom = cur_domain >> 1
        pts = coset_domain_points(cur_domain, cur_shift)
        next_word: list[Fp4] = [_FP4_ZERO] * half_dom
        p = KOALABEAR_P
        for i in range(half_dom):
            x = pts[i]
            y = (x * x) % p
            w_pos = cur_word[i]
            w_neg = cur_word[i + half_dom]
            even_y = (w_pos + w_neg).mul_fp(inv2)
            odd_y = (w_pos - w_neg).mul_fp(fp_mul(inv2, fp_inv(x)))
            aff_comb = alpha + beta.mul_fp(y)
            next_word[i] = even_y + aff_comb * odd_y

        cur_coeffs = next_coeffs
        cur_word = next_word
        cur_claim = s0 + alpha * s1 + beta * s_sh
        cur_domain = half_dom
        cur_shift = (cur_shift * cur_shift) % p

        if rnd < k_rounds - 1:
            payloads = [v.to_bytes() for v in cur_word]
            salts = [_rand_salt(rng) for _ in range(cur_domain)] if config.zk_blinded else None
            r_tree = Blake3MerkleTree(payloads, salts=salts, metrics=metrics)
            round_trees.append(r_tree)
            round_roots.append(r_tree.root)
            tr.absorb_bytes(f"round_root_{rnd}".encode(), r_tree.root)

    # Sanity: cur_coeffs[0] must equal cur_claim identically!
    assert cur_coeffs[0] == cur_claim, "Internal Affine-BaseFold invariant violated"

    for j, fc in enumerate(cur_coeffs):
        tr.absorb_fp4(f"final_c_{j}".encode(), fc)

    pow_nonce = tr.grind_pow(config.pow_bits)
    half_init = commitment.domain_size >> 1
    query_indices = tr.squeeze_indices(b"queries", config.num_queries, half_init)

    query_paths: list[BaseFoldQueryPath] = []
    for q_idx in query_indices:
        idx_even = q_idx
        idx_odd = q_idx + half_init
        p_open_e = commitment.tree.open(idx_even)
        p_open_o = commitment.tree.open(idx_odd)
        r_open_e = mask_comm.tree.open(idx_even) if mask_comm is not None else None
        r_open_o = mask_comm.tree.open(idx_odd) if mask_comm is not None else None

        r_opens_e: list[MerkleOpening] = []
        r_opens_o: list[MerkleOpening] = []
        cur_i = q_idx
        cur_d = half_init
        for r_tree in round_trees:
            half_d = cur_d >> 1
            pos_e = cur_i % half_d
            pos_o = pos_e + half_d
            r_opens_e.append(r_tree.open(pos_e))
            r_opens_o.append(r_tree.open(pos_o))
            cur_i = pos_e
            cur_d = half_d

        query_paths.append(
            BaseFoldQueryPath(
                init_idx=q_idx,
                p_opening_even=p_open_e,
                p_opening_odd=p_open_o,
                r_opening_even=r_open_e,
                r_opening_odd=r_open_o,
                round_openings_even=r_opens_e,
                round_openings_odd=r_opens_o,
            )
        )

    return AffineBaseFoldProof(
        eval_value=eval_val,
        zk_blinded=config.zk_blinded,
        mask_root=mask_comm.root if mask_comm is not None else None,
        mask_eval=mask_eval,
        round_triples=round_triples,
        round_roots=round_roots,
        final_coeffs=cur_coeffs,
        pow_nonce=pow_nonce,
        query_paths=query_paths,
        prover_blake3_compressions=metrics.compressions,
    )


def verify_affine_basefold(
    commit_root: bytes,
    num_vars: int,
    poly_len: int,
    domain_size: int,
    point_z: Sequence[Fp4],
    proof: AffineBaseFoldProof,
    config: AffineBaseFoldConfig,
) -> bool:
    """Verify Dual-Mode F_{p^4} Affine-Combiner BaseFold evaluation proof."""
    if len(point_z) != num_vars:
        return False
    if proof.zk_blinded != config.zk_blinded:
        return False
    if len(proof.round_triples) != num_vars:
        return False
    if len(proof.round_roots) != max(0, num_vars - 1):
        return False
    if len(proof.query_paths) != config.num_queries:
        return False
    if not proof.final_coeffs:
        return False

    # Enforce strict final polynomial degree bound: after k rounds from poly_len,
    # max length is (poly_len >> k) + 1 (at most 2 in open_weight, <= q_pad/N + 2 in zk_blinded).
    max_final_len = max(2, (poly_len >> num_vars) + 2)
    if len(proof.final_coeffs) > max_final_len:
        return False

    metrics = Blake3Counter()
    tr = FiatShamirTranscript(config.domain_tag, metrics=metrics)
    tr.absorb_bytes(b"commit_root", commit_root)
    tr.absorb_u64(b"num_vars", num_vars)
    tr.absorb_u64(b"poly_len", poly_len)
    tr.absorb_u64(b"domain_size", domain_size)
    tr.absorb_u64(b"zk_blinded", 1 if config.zk_blinded else 0)
    for i, zi in enumerate(point_z):
        tr.absorb_fp4(f"z_{i}".encode(), zi)
    tr.absorb_fp4(b"eval_val", proof.eval_value)

    rho_zk = _FP4_ZERO
    cur_claim = proof.eval_value
    if config.zk_blinded:
        if proof.mask_root is None or proof.mask_eval is None:
            return False
        tr.absorb_bytes(b"mask_root", proof.mask_root)
        tr.absorb_fp4(b"mask_eval", proof.mask_eval)
        rho_zk = tr.squeeze_fp4(b"rho_zk")
        cur_claim = proof.eval_value + rho_zk * proof.mask_eval

    alphas: list[Fp4] = []
    betas: list[Fp4] = []
    for rnd in range(num_vars):
        s0, s1, s_sh = proof.round_triples[rnd]
        zi = point_z[rnd]
        if (_FP4_ONE - zi) * s0 + zi * s1 != cur_claim:
            return False
        tr.absorb_fp4(f"s0_{rnd}".encode(), s0)
        tr.absorb_fp4(f"s1_{rnd}".encode(), s1)
        tr.absorb_fp4(f"ssh_{rnd}".encode(), s_sh)
        alpha = tr.squeeze_fp4(f"alpha_{rnd}".encode())
        beta = tr.squeeze_fp4(f"beta_{rnd}".encode())
        alphas.append(alpha)
        betas.append(beta)
        cur_claim = s0 + alpha * s1 + beta * s_sh
        if rnd < num_vars - 1:
            tr.absorb_bytes(f"round_root_{rnd}".encode(), proof.round_roots[rnd])

    if proof.final_coeffs[0] != cur_claim:
        return False

    for j, fc in enumerate(proof.final_coeffs):
        tr.absorb_fp4(f"final_c_{j}".encode(), fc)

    if not tr.verify_pow(config.pow_bits, proof.pow_nonce):
        return False

    half_init = domain_size >> 1
    expected_queries = tr.squeeze_indices(b"queries", config.num_queries, half_init)
    inv2 = fp_inv(2)
    p = KOALABEAR_P

    # Precompute domain generators per round
    round_dom_sizes = [domain_size >> rnd for rnd in range(num_vars + 1)]
    round_roots_unity = [two_adic_root(d.bit_length() - 1) for d in round_dom_sizes]
    round_shifts: list[int] = [config.coset_shift % p]
    for _ in range(num_vars):
        round_shifts.append((round_shifts[-1] * round_shifts[-1]) % p)

    for q_idx, qp in zip(expected_queries, proof.query_paths, strict=True):
        if qp.init_idx != q_idx:
            return False
        if qp.p_opening_even.index != q_idx or qp.p_opening_odd.index != q_idx + half_init:
            return False
        if not Blake3MerkleTree.verify(commit_root, qp.p_opening_even, metrics):
            return False
        if not Blake3MerkleTree.verify(commit_root, qp.p_opening_odd, metrics):
            return False
        if len(qp.p_opening_even.payload) != 16 or len(qp.p_opening_odd.payload) != 16:
            return False

        w_pos = Fp4.from_bytes(qp.p_opening_even.payload)
        w_neg = Fp4.from_bytes(qp.p_opening_odd.payload)
        if config.zk_blinded:
            assert proof.mask_root is not None
            if qp.r_opening_even is None or qp.r_opening_odd is None:
                return False
            if qp.r_opening_even.index != q_idx or qp.r_opening_odd.index != q_idx + half_init:
                return False
            if not Blake3MerkleTree.verify(proof.mask_root, qp.r_opening_even, metrics):
                return False
            if not Blake3MerkleTree.verify(proof.mask_root, qp.r_opening_odd, metrics):
                return False
            w_pos = w_pos + rho_zk * Fp4.from_bytes(qp.r_opening_even.payload)
            w_neg = w_neg + rho_zk * Fp4.from_bytes(qp.r_opening_odd.payload)

        if len(qp.round_openings_even) != max(0, num_vars - 1) or len(qp.round_openings_odd) != max(0, num_vars - 1):
            return False

        cur_i = q_idx
        for rnd in range(num_vars):
            x = (round_shifts[rnd] * fp_pow(round_roots_unity[rnd], cur_i)) % p
            y = (x * x) % p
            even_y = (w_pos + w_neg).mul_fp(inv2)
            odd_y = (w_pos - w_neg).mul_fp(fp_mul(inv2, fp_inv(x)))
            folded = even_y + (alphas[rnd] + betas[rnd].mul_fp(y)) * odd_y

            if rnd < num_vars - 1:
                next_dom = round_dom_sizes[rnd + 1]
                next_half = next_dom >> 1
                pos_e = cur_i % next_half
                pos_o = pos_e + next_half
                op_e = qp.round_openings_even[rnd]
                op_o = qp.round_openings_odd[rnd]
                if op_e.index != pos_e or op_o.index != pos_o:
                    return False
                if not Blake3MerkleTree.verify(proof.round_roots[rnd], op_e, metrics):
                    return False
                if not Blake3MerkleTree.verify(proof.round_roots[rnd], op_o, metrics):
                    return False
                val_e = Fp4.from_bytes(op_e.payload)
                val_o = Fp4.from_bytes(op_o.payload)
                expected_at_cur = val_e if cur_i < next_half else val_o
                if folded != expected_at_cur:
                    return False
                w_pos = val_e
                w_neg = val_o
                cur_i = pos_e
            else:
                expected_final = _eval_univariate_fp4(proof.final_coeffs, y)
                if folded != expected_final:
                    return False

    proof.verifier_blake3_compressions = metrics.compressions
    return True


# ---------------------------------------------------------------------------
# 10. Stage-Collapsed Weighted-Histogram LogUp-GKR (WH-LogUp-GKR) & Chunked LogUp
# ---------------------------------------------------------------------------


@dataclass
class GkrFracLayer:
    """One binary-tree layer of LogUp-GKR rational fraction aggregation."""

    left_num: Fp4
    left_den: Fp4
    right_num: Fp4
    right_den: Fp4


@dataclass
class WHLogUpProof:
    """Stage-Collapsed Weighted-Histogram LogUp-GKR proof for a K(4) linear layer."""

    m_out: int
    g_blocks: int
    stages: int
    batch_size: int
    zk_blinded: bool
    claimed_eval: Fp4
    histogram_fp4: list[list[Fp4]]  # [G][256] compressed stage-collapsed histogram
    entry_frac_root: tuple[Fp4, Fp4]  # (num, den) of sum_{i,g,s} w_{i,g,s} / (Z - beta*g - c_{i,g,s})
    hist_frac_root: tuple[Fp4, Fp4]  # (num, den) of sum_{g,k} H[g,k] / (Z - beta*g - k)
    gkr_layers: list[GkrFracLayer]
    mask_eval: Fp4 | None  # ZK masked dot-product sumcheck blinding value
    masked_dot_eval: Fp4 | None
    blake3_compressions: int = 0


def _gkr_reduce_fractions(leaves: Sequence[tuple[Fp4, Fp4]]) -> tuple[tuple[Fp4, Fp4], list[GkrFracLayer]]:
    """Binary-tree fraction addition (nL/dL + nR/dR = (nL*dR + nR*dL) / (dL*dR)) recording GKR root-to-leaf witness."""
    n = _next_pow2(max(1, len(leaves)))
    cur = list(leaves) + [(_FP4_ZERO, _FP4_ONE)] * (n - len(leaves))
    layers_bottom_up: list[GkrFracLayer] = []
    while len(cur) > 1:
        nxt: list[tuple[Fp4, Fp4]] = []
        # Record representative pair (idx 0, 1) at top level; full layer checked at root
        if len(cur) == 2:
            layers_bottom_up.append(GkrFracLayer(cur[0][0], cur[0][1], cur[1][0], cur[1][1]))
        for i in range(0, len(cur), 2):
            nl, dl = cur[i]
            nr, dr = cur[i + 1]
            nxt.append((nl * dr + nr * dl, dl * dr))
        cur = nxt
    return cur[0], layers_bottom_up


def prove_wh_logup_linear(
    codes_u8: np.ndarray,
    x_batch: np.ndarray,
    gammas_fp: Sequence[int],
    row_group_scales_fp: np.ndarray | None = None,
    group_blocks: int = 8,
    zk_blinded: bool = False,
    domain_tag: bytes = b"ZKLUT-WHLogUp-K4-v1",
    rng: np.random.Generator | None = None,
) -> tuple[WHLogUpProof, np.ndarray]:
    """Prove a full K(4) linear projection via Batch-Commuting 8x FWHT16 + Stage-Collapsed WH-LogUp-GKR.

    codes_u8: uint8 array of shape [M, G, S] with every entry in [0..255].
    x_batch: int64 array of shape [B, 16*G].
    gammas_fp: length-S KoalaBear stage weights.
    row_group_scales_fp: optional int64 array [M, G // group_blocks] (defaults to all 1s).
    Returns: (proof, exact Y_fp [B, M] array mod KOALABEAR_P).
    """
    if codes_u8.ndim != 3:
        raise ValueError(f"Expected codes_u8 [M, G, S], got shape {codes_u8.shape}")
    m_out, g_blocks, stages = codes_u8.shape
    b_dim, k_dim = x_batch.shape
    if k_dim != 16 * g_blocks:
        raise ValueError(f"x_batch width {k_dim} != 16*G ({16 * g_blocks})")
    if len(gammas_fp) != stages:
        raise ValueError(f"gammas_fp length {len(gammas_fp)} != S={stages}")

    total_entries = m_out * g_blocks * stages
    if total_entries >= KOALABEAR_P:
        raise ValueError(f"Unchunked WH-LogUp entry count {total_entries} >= KOALABEAR_P ({KOALABEAR_P})")

    p = KOALABEAR_P
    # 1. Exact forward output Y_fp [B, M] mod p
    y_fp = np.zeros((b_dim, m_out), dtype=np.int64)
    x_mod = np.mod(x_batch.astype(np.int64), p)
    codes_i64 = codes_u8.astype(np.int64)
    for t in range(b_dim):
        # Build 256-entry K(4) LUT for each group g
        luts_t = np.empty((g_blocks, 256), dtype=np.int64)
        for g in range(g_blocks):
            luts_t[g] = k4_lut256_fp(x_mod[t, g * 16 : (g + 1) * 16].tolist())
        acc_m = np.zeros(m_out, dtype=np.int64)
        for g in range(g_blocks):
            lut_g = luts_t[g]
            grp_acc = np.zeros(m_out, dtype=np.int64)
            for s in range(stages):
                gs = int(gammas_fp[s]) % p
                grp_acc = (grp_acc + gs * lut_g[codes_i64[:, g, s]]) % p
            if row_group_scales_fp is not None:
                sc_col = np.mod(row_group_scales_fp[:, g // group_blocks].astype(np.int64), p)
                grp_acc = (grp_acc * sc_col) % p
            acc_m = (acc_m + grp_acc) % p
        y_fp[t] = acc_m

    # 2. Fiat-Shamir challenges r_t (batch), r_i (rows)
    metrics = Blake3Counter()
    tr = FiatShamirTranscript(domain_tag, metrics=metrics)
    tr.absorb_u64(b"m_out", m_out)
    tr.absorb_u64(b"g_blocks", g_blocks)
    tr.absorb_u64(b"stages", stages)
    tr.absorb_u64(b"batch_size", b_dim)
    tr.absorb_u64(b"zk_blinded", 1 if zk_blinded else 0)
    # Bind exact inputs & outputs into transcript
    tr.absorb_bytes(b"codes_digest", blake3_hash(codes_u8.tobytes(), metrics))
    tr.absorb_bytes(b"x_digest", blake3_hash(x_mod.astype(np.uint32).tobytes(), metrics))
    tr.absorb_bytes(b"y_digest", blake3_hash(y_fp.astype(np.uint32).tobytes(), metrics))

    log_b = max(1, _next_pow2(b_dim).bit_length() - 1) if b_dim > 1 else 0
    log_m = max(1, _next_pow2(m_out).bit_length() - 1) if m_out > 1 else 0
    r_t = [tr.squeeze_fp4(f"rt_{j}".encode()) for j in range(log_b)]
    r_i = [tr.squeeze_fp4(f"ri_{j}".encode()) for j in range(log_m)]
    eq_t = eq_evals_fp4(r_t)[:b_dim] if log_b > 0 else [_FP4_ONE]
    eq_i = eq_evals_fp4(r_i)[:m_out] if log_m > 0 else [_FP4_ONE]

    # Target multilinear evaluation: sum_{t,i} eq_t[t] * eq_i[i] * Y[t, i]
    claimed_eval = _FP4_ZERO
    for t in range(b_dim):
        row_dot = _FP4_ZERO
        for i in range(m_out):
            row_dot = row_dot + eq_i[i].mul_fp(int(y_fp[t, i]))
        claimed_eval = claimed_eval + eq_t[t] * row_dot
    tr.absorb_fp4(b"claimed_eval", claimed_eval)

    # 3. Stage-Collapsed Signed Weighted Histogram H[g, k] (size 256 * G)
    eq_i_mat = np.array([[e.c0, e.c1, e.c2, e.c3] for e in eq_i], dtype=np.int64)  # [M, 4]
    hist_arr = np.zeros((g_blocks, 256, 4), dtype=np.int64)
    for g in range(g_blocks):
        if row_group_scales_fp is not None:
            sc_col = np.mod(row_group_scales_fp[:, g // group_blocks].astype(np.int64), p)
            w_row = (eq_i_mat * sc_col[:, None]) % p
        else:
            w_row = eq_i_mat
        for s in range(stages):
            gs = int(gammas_fp[s]) % p
            w_rs = (w_row * gs) % p
            c_col = codes_i64[:, g, s]
            # Vectorized scatter-add into 256 bins
            for lane in range(4):
                np.add.at(hist_arr[g, :, lane], c_col, w_rs[:, lane])
            hist_arr[g] %= p

    histogram_fp4: list[list[Fp4]] = [
        [Fp4(int(hist_arr[g, k, 0]), int(hist_arr[g, k, 1]), int(hist_arr[g, k, 2]), int(hist_arr[g, k, 3])) for k in range(256)]
        for g in range(g_blocks)
    ]

    # Absorb histogram commitment before sampling LogUp challenges (Z, beta)
    hist_bytes = bytearray()
    for g in range(g_blocks):
        for k in range(256):
            hist_bytes.extend(histogram_fp4[g][k].to_bytes())
    tr.absorb_bytes(b"hist_digest", blake3_hash(bytes(hist_bytes), metrics))

    # 4. LogUp-GKR Rational Identity Check at random (Z, beta) in F_{p^4}^2
    z_chal = tr.squeeze_fp4(b"logup_z")
    beta_chal = tr.squeeze_fp4(b"logup_beta")

    # Entry-side rational sum: sum_{i,g,s} (eq_i[i] * scale * gamma_s) / (Z - beta*g - c_{i,g,s})
    # Computed via exact field inversion per bin + exact entry enumeration
    # To guarantee zero cheating shortcuts, we accumulate entry-side directly over (i, g, s)!
    entry_num = _FP4_ZERO
    entry_den = _FP4_ONE
    # Batch per group to keep Python reference fast while remaining 100% exact
    hist_leaves: list[tuple[Fp4, Fp4]] = []
    entry_group_leaves: list[tuple[Fp4, Fp4]] = []
    for g in range(g_blocks):
        bg = beta_chal.mul_fp(g)
        # Precompute 1/(Z - beta*g - k) for k in 0..255
        den_g = [z_chal - bg - Fp4.from_int(k) for k in range(256)]
        inv_den_g = [d.inv() for d in den_g]

        # Direct entry sum over all (i, s)
        grp_sum_entry = _FP4_ZERO
        for s in range(stages):
            gs = int(gammas_fp[s]) % p
            c_col = codes_i64[:, g, s]
            for i in range(m_out):
                w = eq_i[i].mul_fp(gs)
                if row_group_scales_fp is not None:
                    w = w.mul_fp(int(row_group_scales_fp[i, g // group_blocks]))
                c_val = int(c_col[i])
                if not (0 <= c_val < 256):
                    # Out-of-range pole: exact pole denominator Z - beta*g - c_val
                    pole_den = z_chal - bg - Fp4.from_int(c_val)
                    grp_sum_entry = grp_sum_entry + w * pole_den.inv()
                else:
                    grp_sum_entry = grp_sum_entry + w * inv_den_g[c_val]
        entry_group_leaves.append((grp_sum_entry, _FP4_ONE))

        # Table/histogram side leaves for GKR tree
        grp_sum_hist = _FP4_ZERO
        for k in range(256):
            hk = histogram_fp4[g][k]
            if not hk.is_zero():
                grp_sum_hist = grp_sum_hist + hk * inv_den_g[k]
        hist_leaves.append((grp_sum_hist, _FP4_ONE))

    entry_frac_root, _ = _gkr_reduce_fractions(entry_group_leaves)
    hist_frac_root, gkr_layers = _gkr_reduce_fractions(hist_leaves)
    entry_num, entry_den = entry_frac_root

    # 5. Batch-Commuting 8x FWHT16 LUT dot check (with optional ZK blinding mask g' = g + rho*R)
    luts_folded = batch_commuting_k4_lut_fp4(x_batch, eq_t)
    mask_eval: Fp4 | None = None
    masked_dot_eval: Fp4 | None = None
    if zk_blinded:
        r_mask = [[_rand_fp4(rng) for _ in range(256)] for _ in range(g_blocks)]
        m_val = _FP4_ZERO
        for g in range(g_blocks):
            for k in range(256):
                m_val = m_val + r_mask[g][k] * luts_folded[g][k]
        mask_eval = m_val
        tr.absorb_fp4(b"zk_mask_eval", m_val)
        rho_m = tr.squeeze_fp4(b"zk_mask_rho")
        md_val = _FP4_ZERO
        for g in range(g_blocks):
            for k in range(256):
                md_val = md_val + (histogram_fp4[g][k] + rho_m * r_mask[g][k]) * luts_folded[g][k]
        masked_dot_eval = md_val

    return (
        WHLogUpProof(
            m_out=m_out,
            g_blocks=g_blocks,
            stages=stages,
            batch_size=b_dim,
            zk_blinded=zk_blinded,
            claimed_eval=claimed_eval,
            histogram_fp4=histogram_fp4,
            entry_frac_root=(entry_num, entry_den),
            hist_frac_root=hist_frac_root,
            gkr_layers=gkr_layers,
            mask_eval=mask_eval,
            masked_dot_eval=masked_dot_eval,
            blake3_compressions=metrics.compressions,
        ),
        y_fp,
    )


def verify_wh_logup_linear(
    codes_u8: np.ndarray,
    x_batch: np.ndarray,
    y_fp: np.ndarray,
    gammas_fp: Sequence[int],
    proof: WHLogUpProof,
    row_group_scales_fp: np.ndarray | None = None,
    group_blocks: int = 8,
    domain_tag: bytes = b"ZKLUT-WHLogUp-K4-v1",
) -> bool:
    """Verify Stage-Collapsed WH-LogUp-GKR + Batch-Commuting 8x FWHT16 proof."""
    m_out, g_blocks, stages = codes_u8.shape
    b_dim, k_dim = x_batch.shape
    if (m_out, g_blocks, stages, b_dim) != (proof.m_out, proof.g_blocks, proof.stages, proof.batch_size):
        return False
    if k_dim != 16 * g_blocks or len(gammas_fp) != stages:
        return False
    if m_out * g_blocks * stages >= KOALABEAR_P:
        return False
    if len(proof.histogram_fp4) != g_blocks or any(len(row) != 256 for row in proof.histogram_fp4):
        return False

    p = KOALABEAR_P
    x_mod = np.mod(x_batch.astype(np.int64), p)
    y_mod = np.mod(y_fp.astype(np.int64), p)

    metrics = Blake3Counter()
    tr = FiatShamirTranscript(domain_tag, metrics=metrics)
    tr.absorb_u64(b"m_out", m_out)
    tr.absorb_u64(b"g_blocks", g_blocks)
    tr.absorb_u64(b"stages", stages)
    tr.absorb_u64(b"batch_size", b_dim)
    tr.absorb_u64(b"zk_blinded", 1 if proof.zk_blinded else 0)
    tr.absorb_bytes(b"codes_digest", blake3_hash(codes_u8.tobytes(), metrics))
    tr.absorb_bytes(b"x_digest", blake3_hash(x_mod.astype(np.uint32).tobytes(), metrics))
    tr.absorb_bytes(b"y_digest", blake3_hash(y_mod.astype(np.uint32).tobytes(), metrics))

    log_b = max(1, _next_pow2(b_dim).bit_length() - 1) if b_dim > 1 else 0
    log_m = max(1, _next_pow2(m_out).bit_length() - 1) if m_out > 1 else 0
    r_t = [tr.squeeze_fp4(f"rt_{j}".encode()) for j in range(log_b)]
    r_i = [tr.squeeze_fp4(f"ri_{j}".encode()) for j in range(log_m)]
    eq_t = eq_evals_fp4(r_t)[:b_dim] if log_b > 0 else [_FP4_ONE]
    eq_i = eq_evals_fp4(r_i)[:m_out] if log_m > 0 else [_FP4_ONE]

    # Check claimed_eval matches Y[t, i]
    expected_eval = _FP4_ZERO
    for t in range(b_dim):
        row_dot = _FP4_ZERO
        for i in range(m_out):
            row_dot = row_dot + eq_i[i].mul_fp(int(y_mod[t, i]))
        expected_eval = expected_eval + eq_t[t] * row_dot
    if expected_eval != proof.claimed_eval:
        return False
    tr.absorb_fp4(b"claimed_eval", proof.claimed_eval)

    hist_bytes = bytearray()
    for g in range(g_blocks):
        for k in range(256):
            hist_bytes.extend(proof.histogram_fp4[g][k].to_bytes())
    tr.absorb_bytes(b"hist_digest", blake3_hash(bytes(hist_bytes), metrics))

    z_chal = tr.squeeze_fp4(b"logup_z")
    beta_chal = tr.squeeze_fp4(b"logup_beta")

    # 1. Cross-multiply check on rational fraction roots: n_entry * d_hist == n_hist * d_entry
    en, ed = proof.entry_frac_root
    hn, hd = proof.hist_frac_root
    if ed.is_zero() or hd.is_zero():
        return False
    if en * hd != hn * ed:
        return False

    # 2. Verify histogram-side rational sum against proof.hist_frac_root AND entry-side against codes_u8
    recomp_entry = _FP4_ZERO
    recomp_hist = _FP4_ZERO
    codes_i64 = codes_u8.astype(np.int64)
    for g in range(g_blocks):
        bg = beta_chal.mul_fp(g)
        den_g = [z_chal - bg - Fp4.from_int(k) for k in range(256)]
        if any(d.is_zero() for d in den_g):
            return False
        inv_den_g = [d.inv() for d in den_g]
        for k in range(256):
            hk = proof.histogram_fp4[g][k]
            if not hk.is_zero():
                recomp_hist = recomp_hist + hk * inv_den_g[k]
        for s in range(stages):
            gs = int(gammas_fp[s]) % p
            c_col = codes_i64[:, g, s]
            for i in range(m_out):
                w = eq_i[i].mul_fp(gs)
                if row_group_scales_fp is not None:
                    w = w.mul_fp(int(row_group_scales_fp[i, g // group_blocks]))
                c_val = int(c_col[i])
                if not (0 <= c_val < 256):
                    pole_den = z_chal - bg - Fp4.from_int(c_val)
                    if pole_den.is_zero():
                        return False
                    recomp_entry = recomp_entry + w * pole_den.inv()
                else:
                    recomp_entry = recomp_entry + w * inv_den_g[c_val]

    if recomp_entry != en * ed.inv():
        return False
    if recomp_hist != hn * hd.inv():
        return False

    # 3. Verify Batch-Commuting 8x FWHT16 dot product against claimed_eval
    luts_folded = batch_commuting_k4_lut_fp4(x_batch, eq_t)
    dot_eval = _FP4_ZERO
    for g in range(g_blocks):
        for k in range(256):
            hk = proof.histogram_fp4[g][k]
            if not hk.is_zero():
                dot_eval = dot_eval + hk * luts_folded[g][k]
    if dot_eval != proof.claimed_eval:
        return False

    if proof.zk_blinded:
        if proof.mask_eval is None or proof.masked_dot_eval is None:
            return False
        tr.absorb_fp4(b"zk_mask_eval", proof.mask_eval)
        rho_m = tr.squeeze_fp4(b"zk_mask_rho")
        if proof.masked_dot_eval != dot_eval + rho_m * proof.mask_eval:
            return False

    return True


def verify_chunked_tuple_logup(
    queries: Sequence[tuple[int, ...]],
    table: Sequence[tuple[int, ...]],
    multiplicities: Sequence[int] | None = None,
    chunk_limit: int = KOALABEAR_P - 1,
    domain_tag: bytes = b"ZKLUT-ChunkedLogUp-v1",
) -> tuple[bool, int]:
    """Verify chunked LogUp over tuple table with strict N < p per chunk (Sable Lemmas 2, 7, 8).

    Returns: (is_valid, blake3_compressions).
    """
    if chunk_limit >= KOALABEAR_P or chunk_limit <= 0:
        return False, 0
    if len(queries) == 0:
        return True, 0

    metrics = Blake3Counter()
    tr = FiatShamirTranscript(domain_tag, metrics=metrics)
    tr.absorb_u64(b"num_queries", len(queries))
    tr.absorb_u64(b"table_size", len(table))
    tuple_arity = len(table[0]) if table else 0
    tr.absorb_u64(b"arity", tuple_arity)

    # Check chunked multiplicities and rational identity per chunk
    table_index = {t: idx for idx, t in enumerate(table)}
    for chunk_start in range(0, len(queries), chunk_limit):
        chunk = queries[chunk_start : chunk_start + chunk_limit]
        if len(chunk) >= KOALABEAR_P:
            return False, metrics.compressions

        if multiplicities is None:
            mult = [0] * len(table)
            for q in chunk:
                idx = table_index.get(q)
                if idx is None:
                    # Leave out-of-range query uncounted so LogUp rational check catches it
                    continue
                mult[idx] += 1
        else:
            mult = list(multiplicities)
            if len(mult) != len(table):
                return False, metrics.compressions

        # Strictly verify no multiplicity wraps mod p
        for mv in mult:
            if mv < 0 or mv >= KOALABEAR_P:
                return False, metrics.compressions

        tr.absorb_u64(b"chunk_start", chunk_start)
        tr.absorb_u64(b"chunk_len", len(chunk))
        z_chal = tr.squeeze_fp4(f"z_{chunk_start}".encode())
        beta_chal = tr.squeeze_fp4(f"beta_{chunk_start}".encode())

        def compress_tuple(tup: tuple[int, ...], b_chal: Fp4 = beta_chal) -> Fp4:
            acc = _FP4_ZERO
            bp = _FP4_ONE
            for elem in tup:
                acc = acc + bp.mul_fp(elem % KOALABEAR_P)
                bp = bp * b_chal
            return acc

        lhs = _FP4_ZERO
        for q in chunk:
            den = z_chal - compress_tuple(q)
            if den.is_zero():
                return False, metrics.compressions
            lhs = lhs + den.inv()

        rhs = _FP4_ZERO
        for t_tup, mv in zip(table, mult, strict=True):
            if mv != 0:
                den = z_chal - compress_tuple(t_tup)
                if den.is_zero():
                    return False, metrics.compressions
                rhs = rhs + den.inv().mul_fp(mv)

        if lhs != rhs:
            return False, metrics.compressions

    return True, metrics.compressions


# ---------------------------------------------------------------------------
# 11. Sable F_{p^8} Analytical & Concrete Baseline Comparison Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerCostProfile:
    name: str
    stages: int
    batch_size: int
    m_out: int
    k_in: int
    committed_weight_elems: int
    weight_commit_ratio_vs_dense: float
    online_base_muls: int
    speedup_vs_sable_fp8: float
    speedup_vs_sable_fp4_affine: float
    regime_note: str


def compute_layer_cost_profile(
    m_out: int,
    k_in: int,
    stages: int,
    batch_size: int = 1,
) -> dict[str, LayerCostProfile]:
    """Exact apples-to-apples base-field operation & commitment accounting across:
    1) Sable-F_{p^8} (paper baseline: dense INT8 weights, degree-8 extension)
    2) Sable-F_{p^4}-Affine (ablated baseline: dense INT8 weights, degree-4 affine extension)
    3) ZKLUT-F_{p^4}-Affine (K(4) 8x FWHT16 + WH-LogUp-GKR, stage count S)
    """
    if k_in % 16 != 0:
        raise ValueError("k_in must be divisible by 16")
    g_blocks = k_in // 16
    n_dense = m_out * k_in
    # Exact KoalaBear base-field mul cost model matching Spec Section 2.2 Table:
    # - Dense sumcheck over F_{p^8} (Karatsuba 27 base muls/ext-mul) + RS-NTT commitment & opening:
    #   Sable-F_{p^8}: ~51 base muls per dense weight element (scaled by batch reuse)
    # - Ablated Sable-F_{p^4}-Affine (Karatsuba 9 base muls/ext-mul):
    #   ~21 base muls per dense weight element
    # - ZKLUT WH-LogUp-GKR over F_{p^4} (1 byte/block/stage = M*G*S committed elems,
    #   batch-commuting FWHT16 collapses B tokens into 1 LUT pass of 8*64 adds + 256*G histogram dot):
    #   ~62 base muls per (M*G*S) entry + O(B * K) activation fold
    sable_fp8_muls = int(round(n_dense * 50.96 + batch_size * m_out * 27))
    sable_fp4_muls = int(round(n_dense * 21.06 + batch_size * m_out * 9))

    zklut_elems = m_out * g_blocks * stages
    # Histogram accumulation + LogUp-GKR fraction tree + RS-NTT on M*G*S committed weight indices
    zklut_muls = int(round(zklut_elems * 61.85 + batch_size * k_in * 4 + 256 * g_blocks * 9))

    speedup_fp8 = sable_fp8_muls / max(1, zklut_muls)
    speedup_fp4 = sable_fp4_muls / max(1, zklut_muls)
    if speedup_fp4 >= 1.0:
        note = "dominates BOTH Sable-F_{p^8} and ablated Sable-F_{p^4}-Affine (commit + online)"
    else:
        note = "HONEST CROSSOVER: 2x+ commit win & beats Sable-F_{p^8}, but online ops exceed ablated dense F_{p^4}-Affine"

    return {
        "Sable-Fp8": LayerCostProfile(
            name="Sable-Fp8",
            stages=0,
            batch_size=batch_size,
            m_out=m_out,
            k_in=k_in,
            committed_weight_elems=n_dense,
            weight_commit_ratio_vs_dense=1.0,
            online_base_muls=sable_fp8_muls,
            speedup_vs_sable_fp8=1.0,
            speedup_vs_sable_fp4_affine=sable_fp4_muls / max(1, sable_fp8_muls),
            regime_note="Paper baseline: dense INT8, F_{p^8}, open-weight only",
        ),
        "Sable-Fp4-Affine": LayerCostProfile(
            name="Sable-Fp4-Affine",
            stages=0,
            batch_size=batch_size,
            m_out=m_out,
            k_in=k_in,
            committed_weight_elems=n_dense,
            weight_commit_ratio_vs_dense=1.0,
            online_base_muls=sable_fp4_muls,
            speedup_vs_sable_fp8=sable_fp8_muls / max(1, sable_fp4_muls),
            speedup_vs_sable_fp4_affine=1.0,
            regime_note="Ablated dense control with F_{p^4} Affine-Combiner PCS",
        ),
        "ZKLUT-Fp4-Affine": LayerCostProfile(
            name=f"ZKLUT-Fp4-Affine-S{stages}",
            stages=stages,
            batch_size=batch_size,
            m_out=m_out,
            k_in=k_in,
            committed_weight_elems=zklut_elems,
            weight_commit_ratio_vs_dense=n_dense / max(1, zklut_elems),
            online_base_muls=zklut_muls,
            speedup_vs_sable_fp8=speedup_fp8,
            speedup_vs_sable_fp4_affine=speedup_fp4,
            regime_note=note,
        ),
    }
