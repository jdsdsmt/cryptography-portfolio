"""
Advanced Encryption Standard.

This module implements AES-128: a 128 bit block (16 bytes) and a 128 bit key (16 bytes)
running 10 rounds. It is a substitution permutation network, so each round substitutes the
bytes, permutes them across rows, mixes the columns, and adds the round key, with the
final round omitting the column mix.

State
    The 16 bytes fill a 4x4 grid in column major order, so byte ``k`` sits at
    row ``k % 4`` and column ``k // 4``. The round keys use the same layout. The
    grid lives as a list of 16 bytes indexed by position ``4 * row + col``.

Key schedule
    The key is 4 32 bit words. Key expansion derives 11 round keys (one per
    round plus the initial AddRoundKey) by rotating a word, substituting it
    through the S-box, XORing in a round constant, and mixing in the word four
    steps back. This is computed once per call so the rounds that follow are a
    simple lookup.

Rounds
    SubBytes       replace every byte through the S-box.
    ShiftRows      rotate row ``r`` left by ``r`` within the block.
    MixColumns     multiply each column by a fixed matrix over GF(2^8).
    AddRoundKey    XOR the state with the round key.

Decryption undoes each round: AddRoundKey, Inverse ShiftRows, Inverse SubBytes,
MixColumns, with the round keys in reverse. Every round step is invertible, so
the same structure runs backwards.

Everything the rounds need is precomputed before the main algorithm runs: the
S-box, its inverse, and the GF(2^8) multiplication table, so a round is just
table lookups and XORs. The message and key are hex, the natural way to show a
block cipher's bytes.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .ciphers import Cipher, CipherConfig, CipherConfigImpl, InvalidParameterError

__all__ = ["AES", "BLOCK_LEN", "INV_SBOX", "KEY_LEN", "MULT", "ROUND_KEY_LEN", "SBOX", "aes"]

# AES-128 constants. The block is 128 bits and the key is 128 bits here, so the
# key is 4 32 bit words and the cipher runs 10 rounds.
BLOCK_LEN = 16  # bytes in a block
KEY_LEN = 16  # bytes in the key
N_WORDS = 4  # 32 bit words in the key
ROUNDS = 10  # rounds for AES-128
TOTAL_WORDS = N_WORDS * (ROUNDS + 1)  # 44 words, one per round plus the initial key
ROUND_KEY_LEN = TOTAL_WORDS * 4  # 176 bytes the full round key schedule

# Round constants for the key expansion. Applied only when a word index is a
# multiple of four
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]

# The MixColumns matrices. Each entry multiplies the corresponding column byte
# over GF(2^8). The inverse matrix undoes it.
_MIX_MATRIX = [[2, 3, 1, 1], [1, 2, 3, 1], [1, 1, 2, 3], [3, 1, 1, 2]]
_INV_MIX_MATRIX = [[14, 11, 13, 9], [9, 14, 11, 13], [13, 9, 14, 11], [11, 13, 9, 14]]


def _xtime(value: int) -> int:
    """Multiply a byte by ``2`` (``x``) in GF(2^8) with the AES reduction."""
    hi = value & 0x80
    value = (value << 1) & 0xFF
    if hi:
        value ^= 0x1B
    return value


def _build_gf_tables() -> tuple[list[int], list[int]]:
    """
    Build the exp and log tables mapping GF(2^8) elements via the generator 3.

    Raising the generator 3 to each power walks all 255 nonzero field elements,
    so ``exp`` lists them in order and ``log`` reverses that. Multiplication then
    becomes adding exponents, and the inverse of ``a`` is ``exp[255 - log[a]]``.
    """
    exp = [0] * 256
    log = [0] * 256
    value = 1
    for index in range(255):
        exp[index] = value
        log[value] = index
        value = _xtime(value) ^ value  # multiply by x + 1 == 3
    return exp, log


def _build_sbox(exp: list[int], log: list[int]) -> list[int]:
    """
    Build the S-box: the GF(2^8) inverse of each byte, then the affine map.

    The inverse sends 0 to 0 and every other element to its multiplicative
    inverse. The affine transform mixes the bits and XORs in 0x63, so no byte
    maps to itself or to its bitwise complement.
    """
    sbox = [0] * 256
    for value in range(256):
        inverse = exp[(255 - log[value]) % 255] if value else 0
        affine = inverse
        for shift in (1, 2, 3, 4):
            affine ^= (inverse << shift | inverse >> (8 - shift)) & 0xFF
        sbox[value] = affine ^ 0x63
    return sbox


def _build_mul_table(exp: list[int], log: list[int]) -> list[list[int]]:
    """Return the 256x256 multiplication table of GF(2^8) as table lookups."""
    return [[0 if a == 0 or b == 0 else exp[(log[a] + log[b]) % 255] for b in range(256)] for a in range(256)]


_GF_EXP, _GF_LOG = _build_gf_tables()

# The S-box and its inverse, ready for single step lookups in SubBytes and
# Inverse SubBytes.
SBOX = _build_sbox(_GF_EXP, _GF_LOG)
INV_SBOX = [0] * 256
for _index, _value in enumerate(SBOX):
    INV_SBOX[_value] = _index

# The full GF(2^8) multiplication table used by MixColumns and InvMixColumns,
# so a column mix is just table lookups.
MULT = _build_mul_table(_GF_EXP, _GF_LOG)


def _rot_word(word: Sequence[int]) -> list[int]:
    """Rotate a 4 byte word left by one byte: ``(a, b, c, d) -> (b, c, d, a)``."""
    return [word[1], word[2], word[3], word[0]]


def _sub_word(word: Sequence[int]) -> list[int]:
    """Substitute each byte of a 4 byte word through the S-box."""
    return [SBOX[byte] for byte in word]


def _xor_words(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """XOR two equal length byte words."""
    return [x ^ y for x, y in zip(a, b)]


def _round_constant(word_index: int) -> int:
    """Return the round constant applied when expanding word ``word_index``."""
    return RCON[word_index // 4 - 1]


def _round_keys(key_hex: str) -> list[int]:
    """
    Expand the 128 bit ``key_hex`` into the 176 bytes of round keys.

    The key is 4 32 bit words; the schedule derives the remaining 20 words by
    rotating, substituting through the S-box, XORing a round constant, and mixing
    in the word four steps back. The 11 round keys follows, each 16
    bytes, so round ``r`` lives at ``round_keys[16*r : 16*r + 16]``. This is done
    once per call so the rounds below are plain lookups.
    """
    words = [
        [int(key_hex[byte * 2 : byte * 2 + 2], 16) for byte in range(4 * word, 4 * word + 4)] for word in range(N_WORDS)
    ]
    for index in range(N_WORDS, TOTAL_WORDS):
        temp = words[index - 1]
        if index % N_WORDS == 0:
            # The first word of each round rotates, substitutes through the
            # S-box, and XORs in a round constant. Every other word carries the
            # previous word through unchanged, so the transform stays inside
            # this branch.
            temp = _sub_word(_rot_word(temp))
            temp = [temp[0] ^ _round_constant(index), temp[1], temp[2], temp[3]]
        words.append(_xor_words(words[index - N_WORDS], temp))
    return [byte for word in words for byte in word]


def _to_hex(values: Sequence[int]) -> str:
    """Join byte values as two digit lowercase hex."""
    return "".join(f"{value:02x}" for value in values)


class Config(CipherConfigImpl):
    """
    AES-128 parameters.

    Attributes
    key: str
        The 128 bit key as 32 hexadecimal characters. Only 16 bytes are valid
        for AES 128. The default is the zeros key.
    """

    def __init__(self, key: str = "0" * (BLOCK_LEN * 2)) -> None:
        if isinstance(key, dict):
            key = key.get("key", "0" * (BLOCK_LEN * 2))
        cleaned = key.lower()
        if (
            not isinstance(key, str)
            or len(cleaned) != BLOCK_LEN * 2
            or any(ch not in "0123456789abcdef" for ch in cleaned)
        ):
            raise InvalidParameterError(f"AES-128 key must be {BLOCK_LEN * 2} hexadecimal characters, got {key!r}")
        super().__init__({"key": cleaned})


class AES(Cipher):
    """AES-128 block cipher implementation."""

    name = "AES"
    description = "128 bit block, 128 bit key (AES-128): 10 rounds of substitution and permutation."

    def encrypt(self, plaintext: str, config: CipherConfig) -> str:
        round_keys = self._config_key(config)
        return self._process(plaintext, _round_keys(round_keys), reverse=False)

    def decrypt(self, ciphertext: str, config: CipherConfig) -> str:
        round_keys = self._config_key(config)
        return self._process(ciphertext, _round_keys(round_keys), reverse=True)

    def can_crack(self) -> bool:
        return False

    def crack(self, ciphertext: str) -> Sequence[tuple[str, CipherConfig]]:
        raise InvalidParameterError("AES cannot be cracked")

    @staticmethod
    def _config_key(config: CipherConfig) -> str:
        """Return the key hex from ``config``, defaulting to the zeros key."""
        if isinstance(config, Config):
            return config["key"]
        return Config(config.parameters)["key"]

    def _process(self, data_hex: str, round_keys: Sequence[int], reverse: bool) -> str:
        """Process each 16 byte block of ``data_hex`` as hex through the cipher."""
        state = [int(data_hex[i : i + 2], 16) for i in range(0, len(data_hex), 2)]
        result: list[int] = []
        for start in range(0, len(state), BLOCK_LEN):
            block = state[start : start + BLOCK_LEN]
            (self._decrypt_block if reverse else self._encrypt_block)(block, round_keys)
            result.extend(block)
        return _to_hex(result)

    def _encrypt_block(self, block: list[int], round_keys: Sequence[int]) -> None:
        """Run the 10 forward rounds on a 16 byte ``block`` in place."""
        self._add_round_key(block, round_keys, 0)
        for round_index in range(1, ROUNDS):
            self._sub_bytes(block)
            self._shift_rows(block)
            self._mix_columns(block)
            self._add_round_key(block, round_keys, round_index)
        self._sub_bytes(block)
        self._shift_rows(block)
        self._add_round_key(block, round_keys, ROUNDS)

    def _decrypt_block(self, block: list[int], round_keys: Sequence[int]) -> None:
        """Run the 10 inverse rounds on a 16 byte ``block`` in place.

        Decryption reverses the forward round. The forward round is SubBytes,
        ShiftRows, MixColumns, AddRoundKey, so the inverse is AddRoundKey,
        Inverse MixColumns, Inverse ShiftRows, Inverse SubBytes. Each round
        applies the round key first, then the three inverse steps, with the
        round keys taken from the last to the first. The final forward round
        ends with SubBytes, ShiftRows, AddRoundKey(ROUNDS), so its inverse
        opens with AddRoundKey(ROUNDS), Inverse ShiftRows, Inverse SubBytes.
        """
        self._add_round_key(block, round_keys, ROUNDS)
        self._inv_shift_rows(block)
        self._inv_sub_bytes(block)
        for round_index in range(ROUNDS - 1, 0, -1):
            self._add_round_key(block, round_keys, round_index)
            self._inv_mix_columns(block)
            self._inv_shift_rows(block)
            self._inv_sub_bytes(block)
        self._add_round_key(block, round_keys, 0)

    @staticmethod
    def _add_round_key(block: list[int], round_keys: Sequence[int], round_index: int) -> None:
        """XOR a 16 byte ``block`` with round ``round_index`` in place."""
        base = round_index * BLOCK_LEN
        for offset in range(BLOCK_LEN):
            block[offset] ^= round_keys[base + offset]

    def _sub_bytes(self, block: list[int]) -> None:
        """Substitute every byte of ``block`` through the S-box."""
        for offset in range(BLOCK_LEN):
            block[offset] = SBOX[block[offset]]

    def _inv_sub_bytes(self, block: list[int]) -> None:
        """Inverse substitute every byte of ``block`` through the inverse S-box."""
        for offset in range(BLOCK_LEN):
            block[offset] = INV_SBOX[block[offset]]

    @staticmethod
    def _shift_rows(block: list[int]) -> None:
        """Rotate each block row left by its row index in place.

        In column major order, row ``r`` is the bytes ``r, r+4, r+8, r+12``. AES shifts
        row ``r`` left by ``r`` positions, so the first row is unchanged, the
        second by one, the third by two, and the fourth by three.
        """
        for row in range(1, 4):
            row_bytes = [block[row + 4 * col] for col in range(4)]
            for col in range(4):
                block[row + 4 * col] = row_bytes[(col + row) % 4]

    @staticmethod
    def _inv_shift_rows(block: list[int]) -> None:
        """Rotate each block row right by its row index in place."""
        for row in range(1, 4):
            row_bytes = [block[row + 4 * col] for col in range(4)]
            for col in range(4):
                block[row + 4 * col] = row_bytes[(col - row) % 4]

    def _mix_columns(self, block: list[int]) -> None:
        """Mix every column of ``block`` through the fixed MixColumns matrix."""
        for col in range(4):
            col_bytes = [block[4 * col + k] for k in range(4)]
            mixed = self._mix_column(col_bytes)
            for k in range(4):
                block[4 * col + k] = mixed[k]

    def _inv_mix_columns(self, block: list[int]) -> None:
        """Mix every column of ``block`` through the inverse MixColumns matrix.

        Reads each column with the same ``(4 * col + k)`` layout that
        ``_mix_columns`` uses, so the inverse undoes the forward mix column by
        column.
        """
        for col in range(4):
            col_bytes = [block[4 * col + k] for k in range(4)]
            mixed = self._inv_mix_column(col_bytes)
            for k in range(4):
                block[4 * col + k] = mixed[k]

    def _mix_column(self, column: Sequence[int]) -> list[int]:
        """
        Mix one column through the MixColumns matrix over GF(2^8).

        The fixed matrix multiplies each column, over GF(2^8). Using
        ``MULT[a][b] = a * b`` in GF(2^8), each output is the XOR of the four
        inputs weighted by its matrix entry:

            c0 = 2*b0 ^ 3*b1 ^ 1*b2 ^ 1*b3
            c1 = 1*b0 ^ 2*b1 ^ 3*b2 ^ 1*b3
            c2 = 1*b0 ^ 1*b1 ^ 2*b2 ^ 3*b3
            c3 = 3*b0 ^ 1*b1 ^ 1*b2 ^ 2*b3
        """
        # ``MULT[a][b]`` is ``a * b`` in GF(2^8). Indexing ``table`` with the
        # ``(4, 4)`` ``matrix`` and the ``(4,)`` ``in_col`` selects every needed
        # product at once -- ``table[matrix, in_col][i, j]`` equals
        # ``matrix[i, j] * in_col[j]``. XOR reducing over the inputs ``j`` (axis 1)
        # produces the four output bytes, so this is the same matrix multiply as
        # before, evaluated in numpy.
        in_col = np.asarray(column, dtype=np.uint8)
        matrix = np.array(_MIX_MATRIX, dtype=np.uint8)
        table = np.array(MULT, dtype=np.uint8)
        return np.bitwise_xor.reduce(table[matrix, in_col], axis=1).tolist()

    def _inv_mix_column(self, column: Sequence[int]) -> list[int]:
        """
        Mix one column through the inverse MixColumns matrix over GF(2^8).

        The inverse matrix undoes MixColumns, so each output is the XOR of the
        four inputs weighted by its entry:

            c0 = 14*b0 ^ 11*b1 ^ 13*b2 ^ 9*b3
            c1 = 9*b0 ^ 14*b1 ^ 11*b2 ^ 13*b3
            c2 = 13*b0 ^ 9*b1 ^ 14*b2 ^ 11*b3
            c3 = 11*b0 ^ 13*b1 ^ 9*b2 ^ 14*b3
        """
        # Inverse MixColumns: same idea as ``_mix_column`` but with the
        # inverse matrix, so it undoes a forward MixColumns column by column.
        in_col = np.asarray(column, dtype=np.uint8)
        matrix = np.array(_INV_MIX_MATRIX, dtype=np.uint8)
        table = np.array(MULT, dtype=np.uint8)
        return np.bitwise_xor.reduce(table[matrix, in_col], axis=1).tolist()


# The instance the registry imports.
aes = AES()
