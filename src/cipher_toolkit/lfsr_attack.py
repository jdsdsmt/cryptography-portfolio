"""
Known plaintext attack on a Linear Feedback Shift Register (LFSR) stream cipher.

An ``m`` bit LFSR produces keystream bits ``z_0, z_1, ...`` satisfying a linear
recurrence over GF(2):

    z_{i+m} = c_0*z_i XOR c_1*z_{i+1} XOR ... XOR c_{m-1}*z_{i+m-1}  (mod 2)

where each ``c_j`` in ``{0, 1}`` indicates whether the 1 based tap position
``j + 1`` participates in the feedback XOR.

Because the recurrence is linear over GF(2), an attacker who knows ``N >= 2m``
consecutive plaintext bits and their matching ciphertext bits can:

1. Recover the known keystream prefix ``z = P_known XOR C_known``.
2. Set up the ``(N - m) x m`` linear system over GF(2) relating consecutive
   ``m``-bit register windows to the next output bit.
3. Solve for the tap coefficients ``(c_0, ..., c_{m-1})`` via Gaussian
   elimination over GF(2).
4. Reconstruct the initial seed ``z[:m]`` and tap positions, regenerate the
   entire keystream for the full ciphertext, and decrypt the rest of the
   message.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .otp import lfsr_bits, xor_bits

__all__ = [
    "LFSRAttackResult",
    "attack_lfsr",
    "recover_keystream",
    "recover_lfsr_parameters",
    "solve_gf2",
]


@dataclass(frozen=True)
class LFSRAttackResult:
    """Recovered LFSR parameters, keystream, and decrypted plaintext."""

    degree: int
    seed: str
    taps: tuple[int, ...]
    keystream: str
    plaintext: str


def _validate_bits(bits: object, label: str) -> str:
    """Validate that ``bits`` is a nonempty binary string of ``0`` and ``1``."""
    if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
        raise ValueError(f"{label} must be a non-empty string of 0 and 1")
    return bits


def recover_keystream(known_plaintext: str, known_ciphertext: str) -> str:
    """Return the keystream prefix ``known_plaintext XOR known_ciphertext``."""
    # Validate both bit strings before XORing so length mismatches fail clearly.
    plain = _validate_bits(known_plaintext, "known_plaintext")
    cipher = _validate_bits(known_ciphertext, "known_ciphertext")
    if len(plain) != len(cipher):
        raise ValueError(
            f"known_plaintext length ({len(plain)}) must match known_ciphertext length ({len(cipher)})"
        )
    # Plaintext XOR ciphertext isolates the raw LFSR output bits.
    return xor_bits(plain, cipher)


def _to_gf2_bit(value: object, label: str) -> int:
    """Validate that ``value`` is an integer (not a bool) and reduce it mod 2."""
    # Reject booleans explicitly because bool subclasses int in Python.
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{label} entries must be integers, got {value!r}")
    return int(value) & 1


def solve_gf2(
    matrix: Sequence[Sequence[int]] | np.ndarray,
    rhs: Sequence[int] | np.ndarray,
) -> list[int]:
    """Solve ``matrix * x = rhs (mod 2)`` for a unique binary vector ``x``.

    Performs full Gauss Jordan elimination over GF(2) on a ``uint8`` NumPy
    augmented matrix. Supports square and overdetermined systems, raising
    ``ValueError`` if the system has invalid dimensions, is inconsistent, or has
    free variables.
    """
    # Check matrix shape and right hand side length before allocating NumPy storage.
    rows = len(matrix)
    if rows == 0 or len(rhs) != rows:
        raise ValueError("matrix must be non-empty and match rhs length")
    cols = len(matrix[0])
    if cols == 0 or any(len(row) != cols for row in matrix):
        raise ValueError("every matrix row must have the same non-zero length")

    # Pack [matrix | rhs] into a uint8 table so XOR operations work bit by bit mod 2.
    augmented = np.empty((rows, cols + 1), dtype=np.uint8)
    for r_idx, (row, target) in enumerate(zip(matrix, rhs)):
        augmented[r_idx, :cols] = [_to_gf2_bit(entry, "matrix") for entry in row]
        augmented[r_idx, cols] = _to_gf2_bit(target, "rhs")

    # Run Gauss Jordan elimination across every column to reach reduced row echelon form.
    pivot_row = 0
    pivot_cols: list[int] = []

    for col in range(cols):
        if pivot_row >= rows:
            break
        # Find the first remaining row with a 1 in this column to serve as pivot.
        candidates = np.flatnonzero(augmented[pivot_row:, col])
        if candidates.size == 0:
            continue
        swap_row = pivot_row + int(candidates[0])
        if swap_row != pivot_row:
            augmented[[pivot_row, swap_row]] = augmented[[swap_row, pivot_row]]

        # Vectorized XOR elimination across every other row with a 1 in this column.
        elim_mask = augmented[:, col].astype(bool)
        elim_mask[pivot_row] = False
        if np.any(elim_mask):
            augmented[elim_mask, col:] ^= augmented[pivot_row, col:]

        pivot_cols.append(col)
        pivot_row += 1

    # Any nonzero rhs entry in an all zero row means 0 = 1 (mod 2): no solution.
    if np.any(augmented[pivot_row:, cols]):
        raise ValueError("GF(2) linear system is inconsistent")

    # Every variable column needs its own pivot for the tap vector to be unique.
    if len(pivot_cols) < cols:
        raise ValueError("GF(2) linear system is underdetermined (not enough independent equations)")

    # Since the matrix is in reduced row echelon form, the last column holds the solution.
    return [int(value) for value in augmented[:cols, cols]]


def _solve_for_degree(keystream: str, degree: int) -> tuple[str, tuple[int, ...]]:
    """Attempt to recover ``(seed, taps)`` for an LFSR of fixed ``degree``."""
    # The first degree bits are the initial register state before any shifts occur.
    seed = keystream[:degree]
    if "1" not in seed:
        raise ValueError("LFSR seed cannot be all zeros")

    # Build the linear recurrence system where each window predicts the next bit.
    bits = [int(ch) for ch in keystream]
    eq_count = len(bits) - degree
    matrix = [bits[i : i + degree] for i in range(eq_count)]
    rhs = [bits[i + degree] for i in range(eq_count)]

    # Solve for feedback coefficients and convert active indices to 1 based tap positions.
    coeffs = solve_gf2(matrix, rhs)
    taps = tuple(idx + 1 for idx, coeff in enumerate(coeffs) if coeff == 1)
    if not taps:
        raise ValueError("Recovered LFSR has no active feedback taps")

    # Verify the recovered LFSR reproduces the full known keystream without discrepancies.
    if lfsr_bits(seed, taps, len(keystream)) != keystream:
        raise ValueError("Recovered LFSR parameters do not reproduce the full keystream")
    return seed, taps


def recover_lfsr_parameters(
    keystream: str,
    degree: int | None = None,
) -> tuple[str, tuple[int, ...]]:
    """Recover ``(seed, taps)`` from a known binary ``keystream``.

    If ``degree`` is supplied, requires ``len(keystream) >= 2 * degree`` and
    solves directly for that register width. Otherwise searches register
    widths ``m = 1 .. len(keystream) // 2`` and returns the smallest LFSR that
    uniquely solves the GF(2) recurrence and reproduces the entire keystream.
    """
    stream = _validate_bits(keystream, "keystream")

    # Fixed degree mode: validate the register width and solve directly.
    if degree is not None:
        if isinstance(degree, bool) or not isinstance(degree, int) or degree <= 0:
            raise ValueError(f"degree must be a positive integer, got {degree!r}")
        if len(stream) < 2 * degree:
            raise ValueError(
                f"Need at least {2 * degree} keystream bits for degree {degree}, got {len(stream)}"
            )
        return _solve_for_degree(stream, degree)

    # Auto detect mode: scan upward from degree 1 to find the minimal consistent LFSR.
    max_degree = len(stream) // 2
    for candidate_degree in range(1, max_degree + 1):
        try:
            return _solve_for_degree(stream, candidate_degree)
        except ValueError:
            continue

    raise ValueError(
        "Could not uniquely recover LFSR parameters from the supplied keystream "
        "(need at least 2*m linearly independent keystream bits)"
    )


def attack_lfsr(
    known_plaintext: str,
    ciphertext: str,
    degree: int | None = None,
) -> LFSRAttackResult:
    """Recover an LFSR's state and taps from a known plaintext prefix and decrypt ``ciphertext``."""
    # Validate the known plaintext prefix and full ciphertext bit strings.
    plain = _validate_bits(known_plaintext, "known_plaintext")
    cipher = _validate_bits(ciphertext, "ciphertext")
    if len(plain) > len(cipher):
        raise ValueError(
            f"known_plaintext length ({len(plain)}) cannot exceed ciphertext length ({len(cipher)})"
        )

    # Recover the keystream prefix, solve for the LFSR, and regenerate the full stream.
    known_keystream = recover_keystream(plain, cipher[: len(plain)])
    seed, taps = recover_lfsr_parameters(known_keystream, degree=degree)
    full_keystream = lfsr_bits(seed, taps, len(cipher))

    # Decrypt the complete ciphertext with the regenerated keystream.
    recovered_plaintext = xor_bits(cipher, full_keystream)
    return LFSRAttackResult(
        degree=len(seed),
        seed=seed,
        taps=taps,
        keystream=full_keystream,
        plaintext=recovered_plaintext,
    )
