"""
Differential cryptanalysis of Simplified DES.

This module implements the three round differential attack on Simplified DES
(``simple_des.py``), showing how a small Feistel cipher with 4 bit to 3 bit
S-boxes can be broken using chosen plaintext pairs.

How it maps onto the 4 round cipher
    The textbook attack targets a three round cipher with plaintext ``L1R1``,
    ciphertext ``L4R4``, and round keys ``K2, K3, K4``. Here we run that
    attack against the last three rounds of our four round cipher, whose round
    keys are ``round_key(master, 0)`` through ``round_key(master, 3)`` -- so
    ``K2`` is ``round_key(master, 1)`` and ``K4`` is ``round_key(master, 3)``.
    Recovering ``K4`` gives us ``round_key(master, 3)``.

    Two plaintexts that share the same right half (``R1 = R*1``) satisfy
    ``f(R1, K2) XOR f(R*1, K2) = 0``, which forces the round 4 output
    difference to obey:

        R'4 XOR L'1 = f(L4, K4) XOR f(L*4, K4)

    The right side is the XOR of the two round 4 S-box outputs. For each
    S-box, we find every 4 bit input ``v`` whose output XOR matches the observed
    ``R'4 XOR L'1`` half, so the candidate key nibble is ``E(L4)_half XOR v``.
    Intersecting candidate sets across pairs narrows down all 8 bits of
    ``K4``. Since the 9 bit master key only has one bit missing from ``K4``, we
    test both candidate master keys against a few known plaintext/ciphertext
    pairs to get the full key.

    ``ddt`` builds the Difference Distribution Table for an S-box, showing
    how often each input XOR produces each output XOR.
"""

from __future__ import annotations

from collections.abc import Sequence

from .simple_des import HALF_LEN, EXPAND, SBOX1, SBOX2, DES, KEY_LEN

__all__ = [
    "ddt",
    "round_key",
    "encrypt_block",
    "generate_pairs",
    "build_key_candidates",
    "recover_last_round_key",
    "recover_master_key",
]

# Round keys are eight bits wide, taken from the nine bit master key.
WINDOW_LEN = 8


def ddt(table: Sequence[Sequence[int]]) -> list[list[int]]:
    """Build the Difference Distribution Table for a two row S-box ``table``.

    ``ddt[delta_in][delta_out]`` counts how many four bit inputs ``x`` satisfy
    ``S(x) XOR S(x XOR delta_in) = delta_out``. Each row enumerates all 16
    inputs once, so every row sums to 16.
    """
    input_bits = 4  # the S-box has four input bits
    output_bits = 3  # the S-box has three output bits
    table_out = [[0] * (1 << output_bits) for _ in range(1 << input_bits)]
    for delta_in in range(1 << input_bits):
        for x in range(1 << input_bits):
            delta_out = _sbox_delta(table, x, delta_in)
            table_out[delta_in][delta_out] += 1
    return table_out


def _sbox_delta(table: Sequence[Sequence[int]], x: int, delta: int) -> int:
    """Output XOR ``S(x) XOR S(x XOR delta)`` for a four bit ``x``.

    The S-box reads a four bit value as row ``x >> 3`` (leading bit) and column
    ``x & 7`` (low three bits), matching ``DES._sbox``.
    """
    return table[x >> 3][x & 7] ^ table[(x ^ delta) >> 3][(x ^ delta) & 7]


def round_key(master: int, index: int) -> str:
    """Return the 8 bit round key ``K`` at window ``index`` of ``master``.

    The round key begins at bit ``index`` of the nine bit master key and reads
    eight bits, wrapping around, matching ``DES._round_keys``.
    """
    return DES._round_keys(format(master, f"0{KEY_LEN}b"))[index]


def encrypt_block(plaintext: int, round_keys: Sequence[str]) -> int:
    """Encrypt a single integer block through the four rounds.

    The cipher operates on block strings of the form ``L`` (6 bits) followed by
    ``R`` (6 bits). This adapts an integer to that representation and reuses the
    verified cipher forward pass so the attack cannot diverge from the cipher.
    """
    left = (plaintext >> HALF_LEN) & ((1 << HALF_LEN) - 1)
    right = plaintext & ((1 << HALF_LEN) - 1)
    block = f"{left:0{HALF_LEN}b}{right:0{HALF_LEN}b}"
    return int(DES._forward(block, round_keys), 2)


def generate_pairs(right_half: int, count: int) -> list[int]:
    """Return ``count`` plaintexts that all share the 6 bit ``right_half``.

    Only the left half ``L0`` varies (0 .. ``count - 1``), so every plaintext
    shares ``R0``.
    This is Bauer's setup that forces ``f(R1, K2) XOR
    f(R*1, K2) = 0`` and makes the round 2 output difference predictable.
    """
    return [((l << HALF_LEN) | (right_half & ((1 << HALF_LEN) - 1)))
            for l in range(count)]


def build_key_candidates(
    table: Sequence[Sequence[int]],
    eval_half: int,
    delta: int,
    doh: int,
) -> set[int]:
    """Four bit key candidates that match the observed S-box difference.

    Bauer's bit deduction step: for one S-box half, the input XOR is ``delta``
    and the output XOR is ``doh``. The S-box input on the first text is
    ``E(L4)_half XOR key_nibble``, and the book lists every input ``v`` whose
    output XOR equals ``doh``; the key nibble is therefore ``E(L4)_half XOR v``
    for each such ``v``.
    """
    return {eval_half ^ v for v in range(16) if _sbox_delta(table, v, delta) == doh}


def _expand(bit_string: str) -> str:
    """Six bit ``bit_string`` expanded to eight bits via the cipher's EXPAND."""
    return "".join(bit_string[i] for i in EXPAND)


def recover_last_round_key(
    plaintexts: Sequence[int],
    round_keys: Sequence[str],
) -> int | None:
    """Recover the last round key (``K4 = round_key(master, 3)``) from pairs.

    ``round_keys`` are the four cipher round keys; the attack runs on the last
    three of them (``K2``, ``K3``, ``K4``). Each plaintext in ``plaintexts``
    shares the same right half. Encrypt each one, then for every pair extract
    the input XOR ``E(L'4)`` and output XOR ``R'4 XOR L'1`` for both S-boxes,
    get candidate nibbles with ``build_key_candidates``, and intersect them
    across pairs until each half of ``K4`` narrows down to one value.
    """
    # Encrypt through the last 3 rounds (K2, K3, K4) so the textbook 3 round setup applies.
    ciphertexts = [encrypt_block(p, round_keys[-3:]) for p in plaintexts]
    right_mask = (1 << HALF_LEN) - 1  # masks the 6 bit right half

    key_left: set[int] | None = None
    key_right: set[int] | None = None
    for a in range(len(ciphertexts)):
        for b in range(a + 1, len(ciphertexts)):
            # Left and right ciphertext halves (L4, R4); l3a/l3b hold the 6 bit L4 half
            # because the last round does not undo the swap in the Feistel step.
            l3a = ciphertexts[a] >> HALF_LEN
            l3b = ciphertexts[b] >> HALF_LEN
            d_l0 = (plaintexts[a] >> HALF_LEN) ^ (plaintexts[b] >> HALF_LEN)  # L'1

            # Expand L'4 from 6 to 8 bits to get the input XOR going into round 4's S-boxes.
            l3_diff = "".join(
                "0" if x == y else "1"
                for x, y in zip(f"{l3a:06b}", f"{l3b:06b}")
            )
            e_diff = int(_expand(l3_diff), 2)

            # Because R1 = R*1, the round 2 f() outputs cancel out, leaving
            # f(L4, K4) XOR f(L*4, K4) = R'4 XOR L'1.
            r_diff = (ciphertexts[a] & right_mask) ^ (
                ciphertexts[b] & right_mask
            )
            out = r_diff ^ d_l0  # R'4 XOR L'1

            # Split the 8 bit input XOR and 6 bit output XOR across S-box 1 (left) and S-box 2 (right).
            delta_left = (e_diff >> 4) & 0xF
            delta_right = e_diff & 0xF
            doh_left = (out >> 3) & 7
            doh_right = out & 7

            # Expand ciphertext a's L4 so we can XOR candidate S-box inputs v with E(L4) to get K4 nibbles.
            expanded_l4a = int(_expand(f"{l3a:06b}"), 2)
            eval_left = (expanded_l4a >> 4) & 0xF
            eval_right = expanded_l4a & 0xF
            candidates_left = build_key_candidates(
                SBOX1, eval_left, delta_left, doh_left
            )
            candidates_right = build_key_candidates(
                SBOX2, eval_right, delta_right, doh_right
            )

            # Keep only the nibbles that stay valid across every pair we have seen so far.
            key_left = (
                candidates_left
                if key_left is None
                else key_left & candidates_left
            )
            key_right = (
                candidates_right
                if key_right is None
                else key_right & candidates_right
            )

            # Stop early as soon as both 4 bit halves of K4 are narrowed down to one value.
            if key_left and key_right and len(key_left) == 1 and len(key_right) == 1:
                left = next(iter(key_left))
                right = next(iter(key_right))
                return (left << 4) | right

    # If pairs ran out before shrinking both sets to size 1, return one surviving guess if any exist.
    if key_left and key_right:
        left = next(iter(key_left))
        right = next(iter(key_right))
        return (left << 4) | right
    return None


def recover_master_key(
    last_round_key: int,
    known_pairs: Sequence[tuple[int, int]],
) -> list[int]:
    """Recover the nine bit master key from the eight bit round key.

    The round key only holds eight of the nine master key bits, so enumerate
    every master key whose ``round_key(master, 3)`` equals ``last_round_key``
    and keep only those reproducing every known plaintext / ciphertext pair
    under the four round forward pass.
    """
    recovered = []
    for master in range(1 << KEY_LEN):
        # Skip master keys whose 8 bit K4 window doesn't match (leaves only 2 candidates).
        if int(round_key(master, 3), 2) != last_round_key:
            continue
        round_keys = DES._round_keys(format(master, f"0{KEY_LEN}b"))
        # Check the surviving candidates against full 4 round pairs to pin down the 9th bit.
        if all(
            encrypt_block(plain, round_keys) == cipher
            for plain, cipher in known_pairs
        ):
            recovered.append(master)
    return recovered
