"""SHA-256 hash implementation (FIPS 180-4).

SHA-256 hashes a message (up to 2**64 - 1 bits) into a fixed 256 bit
(32 byte) digest:

1. Constants: ``H0`` holds the first 32 fractional bits of the square roots
   of the first 8 primes (2..19), and ``K`` holds the first 32 fractional bits
   of the cube roots of the first 64 primes (2..311).
2. Padding: Messages are padded with a ``0x80`` byte, enough ``0x00`` bytes
   to reach 56 mod 64 bytes, and the 64 bit big endian bit length so the total
   length is a nonempty multiple of 64 bytes (512 bit blocks).
3. Schedule & compression: Each 64 byte block unpacks into 16 big endian
   32 bit words ``W[0..15]``, expands to 64 words via ``sigma_0`` / ``sigma_1``,
   and runs 64 rounds over working variables ``a..h`` before adding the result
   back into the running state modulo 2**32.

Everything masks with ``0xFFFFFFFF`` to keep arithmetic 32 bit unsigned.

Examples:
    >>> sha256("abc")
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    >>> sha256_hex("616263")
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    >>> h = SHA256(b"ab"); h.update(b"c"); h.hexdigest()
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from math import isqrt

_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
MASK_32 = 0xFFFFFFFF
_BLOCK_UNPACK = struct.Struct(">16I").unpack_from
_UNSET = object()

__all__ = ["H0", "SHA256", "K", "sha256", "sha256_bytes", "sha256_hex"]

_FIRST_64_PRIMES: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19,
    23, 29, 31, 37, 41, 43, 47, 53,
    59, 61, 67, 71, 73, 79, 83, 89,
    97, 101, 103, 107, 109, 113, 127, 131,
    137, 139, 149, 151, 157, 163, 167, 173,
    179, 181, 191, 193, 197, 199, 211, 223,
    227, 229, 233, 239, 241, 251, 257, 263,
    269, 271, 277, 281, 283, 293, 307, 311,
)


def _icbrt(n: int) -> int:
    """Integer cube root floor(n**(1/3)) using binary search."""
    lo, hi = 0, 1 << ((n.bit_length() + 2) // 3)
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if mid * mid * mid <= n:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _frac_sqrt_32(p: int) -> int:
    """First 32 bits of the fractional part of sqrt(p)."""
    return (isqrt(p << 64) - (isqrt(p) << 32)) & MASK_32


def _frac_cbrt_32(p: int) -> int:
    """First 32 bits of the fractional part of cbrt(p)."""
    return (_icbrt(p << 96) - (_icbrt(p) << 32)) & MASK_32


# Initial 256 bit state: fractional parts of square roots of the first 8 primes.
H0: tuple[int, ...] = tuple(_frac_sqrt_32(p) for p in _FIRST_64_PRIMES[:8])

# 64 round constants: fractional parts of cube roots of the first 64 primes.
K: tuple[int, ...] = tuple(_frac_cbrt_32(p) for p in _FIRST_64_PRIMES)


def _rotr(x: int, n: int) -> int:
    """Rotate 32 bit unsigned word ``x`` right by ``n`` bits."""
    x &= MASK_32
    n &= 31
    if n == 0:
        return x
    return ((x >> n) | (x << (32 - n))) & MASK_32


def _shr(x: int, n: int) -> int:
    """Right shift 32 bit unsigned ``x`` by ``n`` bits."""
    return (x & MASK_32) >> n


def _ch(x: int, y: int, z: int) -> int:
    """Choice function: for each bit position, pick ``y`` if ``x`` is 1 else ``z``."""
    x &= MASK_32
    # Mask ~x to 32 bits because Python's bitwise NOT produces negative ints.
    return ((x & y) ^ ((~x & MASK_32) & z)) & MASK_32


def _maj(x: int, y: int, z: int) -> int:
    """Majority function: for each bit position, output the majority bit of (x, y, z)."""
    return ((x & y) ^ (x & z) ^ (y & z)) & MASK_32


def _big_sigma0(x: int) -> int:
    """Uppercase Sigma_0 mix used in the compression loop."""
    return _rotr(x, 2) ^ _rotr(x, 13) ^ _rotr(x, 22)


def _big_sigma1(x: int) -> int:
    """Uppercase Sigma_1 mix used in the compression loop."""
    return _rotr(x, 6) ^ _rotr(x, 11) ^ _rotr(x, 25)


def _small_sigma0(x: int) -> int:
    """Lowercase sigma_0 mix used to expand the message schedule."""
    return _rotr(x, 7) ^ _rotr(x, 18) ^ _shr(x, 3)


def _small_sigma1(x: int) -> int:
    """Lowercase sigma_1 mix used to expand the message schedule."""
    return _rotr(x, 17) ^ _rotr(x, 19) ^ _shr(x, 10)


def _padding_suffix(msg_len: int) -> bytes:
    """Build the SHA-256 padding bytes for a message of ``msg_len`` bytes.

    Appends ``0x80``, enough ``0x00`` bytes to land on 56 mod 64, and the
    64 bit big endian bit length. Messages with ``msg_len % 64 >= 56`` don't
    have room for those 9 extra bytes, so they spill into a second 64 byte
    block.
    """
    zero_pad_len = (56 - (msg_len + 1) % 64) % 64
    bit_len = msg_len * 8
    return b"\x80" + (b"\x00" * zero_pad_len) + bit_len.to_bytes(8, "big")


def _pad_message(data: bytes) -> bytes:
    """Pad ``data`` up to a multiple of 64 bytes."""
    return data + _padding_suffix(len(data))


def _expand_schedule(block: bytes | bytearray | memoryview, offset: int = 0) -> list[int]:
    """Expand a 64 byte block into 64 32 bit big endian message schedule words."""
    if offset < 0 or len(block) - offset < 64:
        raise ValueError(f"Need at least 64 bytes from offset {offset}, got {len(block)}")
    w = [0] * 64
    _fill_schedule(w, block, offset)
    return w


def _fill_schedule(w: list[int], block: bytes | bytearray | memoryview, offset: int) -> None:
    """Populate 64 word schedule ``w`` in place from a 64 byte block at ``offset``."""
    mask = MASK_32
    # First 16 words come straight from the big endian 64 byte block.
    w[:16] = _BLOCK_UNPACK(block, offset)
    # Expand the remaining 48 words using the small sigma mixing shifts.
    for t in range(16, 64):
        x = w[t - 15]
        s0 = ((x >> 7) | (x << 25)) ^ ((x >> 18) | (x << 14)) ^ (x >> 3)
        y = w[t - 2]
        s1 = ((y >> 17) | (y << 15)) ^ ((y >> 19) | (y << 13)) ^ (y >> 10)
        w[t] = (w[t - 16] + s0 + w[t - 7] + s1) & mask


def _compress_blocks(
    state: Sequence[int],
    buf: bytes | bytearray | memoryview,
    start: int,
    stop: int,
) -> tuple[int, ...]:
    """Compress 64 byte blocks in ``buf[start:stop]`` into ``state``."""
    mask = MASK_32
    k = K
    w = [0] * 64
    h0, h1, h2, h3, h4, h5, h6, h7 = state

    for offset in range(start, stop, 64):
        _fill_schedule(w, buf, offset)
        a, b, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7

        # 64 compression rounds mixing working vars with round constant kt and schedule word wt.
        for kt, wt in zip(k, w):
            s1 = ((e >> 6) | (e << 26)) ^ ((e >> 11) | (e << 21)) ^ ((e >> 25) | (e << 7))
            # (g ^ (e & (f ^ g))) is an optimized Ch(e, f, g); ((a & (b | c)) | (b & c)) is Maj(a, b, c).
            t1 = (h + s1 + (g ^ (e & (f ^ g))) + kt + wt) & mask
            s0 = ((a >> 2) | (a << 30)) ^ ((a >> 13) | (a << 19)) ^ ((a >> 22) | (a << 10))
            t2 = (s0 + ((a & (b | c)) | (b & c))) & mask
            h = g
            g = f
            f = e
            e = (d + t1) & mask
            d = c
            c = b
            b = a
            a = (t1 + t2) & mask

        # Add the compressed chunk back into the running 256 bit state mod 2^32.
        h0 = (h0 + a) & mask
        h1 = (h1 + b) & mask
        h2 = (h2 + c) & mask
        h3 = (h3 + d) & mask
        h4 = (h4 + e) & mask
        h5 = (h5 + f) & mask
        h6 = (h6 + g) & mask
        h7 = (h7 + h) & mask

    return (h0, h1, h2, h3, h4, h5, h6, h7)


def _compress_block(
    state: Sequence[int],
    block: bytes | bytearray | memoryview,
    offset: int = 0,
) -> tuple[int, ...]:
    """Compress one 64 byte block into ``state`` and return a new 8 word tuple."""
    if offset < 0 or len(block) - offset < 64:
        raise ValueError(f"Need at least 64 bytes from offset {offset}, got {len(block)}")
    return _compress_blocks(state, block, offset, offset + 64)


def _coerce_bytes(data: bytes | bytearray | memoryview | str) -> bytes:
    """Turn str, bytes, bytearray, or memoryview into plain ``bytes``."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return data.encode("utf-8")
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    raise TypeError(
        f"Expected str, bytes, bytearray, or memoryview, got {type(data).__name__}"
    )


def _format_digest(state: Sequence[int]) -> bytes:
    """Pack an 8 word SHA-256 state tuple into 32 big endian bytes."""
    return struct.pack(">8I", *state)


class SHA256:
    """Streaming SHA-256 hasher (works like ``hashlib.sha256``)."""

    name = "sha256"
    digest_size = 32
    block_size = 64

    def __init__(self, data: bytes | bytearray | memoryview | str | object = _UNSET) -> None:
        self._state: tuple[int, ...] = H0
        self._buffer = bytearray()
        self._total_bytes = 0
        if data is not _UNSET:
            self.update(data)  # type: ignore[arg-type]

    def update(self, data: bytes | bytearray | memoryview | str) -> None:
        """Add more bytes or UTF-8 text into the hash."""
        chunk = _coerce_bytes(data)
        if not chunk:
            return
        self._total_bytes += len(chunk)

        offset = 0
        if self._buffer:
            needed = 64 - len(self._buffer)
            if len(chunk) < needed:
                self._buffer.extend(chunk)
                return
            self._buffer.extend(chunk[:needed])
            self._state = _compress_blocks(self._state, self._buffer, 0, 64)
            self._buffer.clear()
            offset = needed

        full_end = offset + ((len(chunk) - offset) // 64) * 64
        if full_end > offset:
            self._state = _compress_blocks(self._state, chunk, offset, full_end)
            offset = full_end

        if offset < len(chunk):
            self._buffer.extend(chunk[offset:])

    def digest(self) -> bytes:
        """Return the 32 byte digest without changing the hasher state."""
        tail = bytes(self._buffer) + _padding_suffix(self._total_bytes)
        final_state = _compress_blocks(self._state, tail, 0, len(tail))
        return _format_digest(final_state)

    def hexdigest(self) -> str:
        """Return the 64 character lowercase hex digest."""
        return self.digest().hex()

    def copy(self) -> SHA256:
        """Return a copy of the hasher so you can keep hashing separately."""
        clone = SHA256()
        clone._state = self._state
        clone._buffer = bytearray(self._buffer)
        clone._total_bytes = self._total_bytes
        return clone


def sha256_bytes(data: bytes | bytearray | memoryview | str) -> bytes:
    """Return the 32 byte SHA-256 digest of ``data``."""
    return SHA256(data).digest()


def sha256(data: bytes | bytearray | memoryview | str) -> str:
    """Return the 64 character lowercase hex SHA-256 digest of ``data``."""
    return sha256_bytes(data).hex()


def sha256_hex(hex_str: str) -> str:
    """Decode ``hex_str`` to raw bytes and return its lowercase SHA-256 hex digest.

    Surrounding whitespace is ignored. Internal whitespace, odd lengths, and
    nonhex characters raise ``ValueError``.
    """
    if not isinstance(hex_str, str):
        raise TypeError(f"Expected hex str, got {type(hex_str).__name__}")
    cleaned = hex_str.strip()
    if len(cleaned) % 2 != 0 or any(ch not in _HEX_CHARS for ch in cleaned):
        raise ValueError("Invalid hexadecimal byte string")
    return sha256(bytes.fromhex(cleaned))

