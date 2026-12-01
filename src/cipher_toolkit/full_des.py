"""
Full DES block cipher.

A standard 64 bit block, 16 round Feistel cipher built on the DES
specification. 

Block and halves
    A 64 bit block splits into two 32 bit halves ``L`` and ``R`` and is
    written ``L0R0``. After the initial permutation the 16 rounds run and
    the halves are joined in the order ``R16L16`` before the final
    permutation.

Key
    The key ``K`` is 64 bits long, with the last bit of each byte a parity
    bit. The key schedule drops these eight parity bits (``PC1``) to leave
    56 bits, split into two 28 bit halves ``C`` and ``D``. Each round
    left shifts both halves by the amount given in ``KEY_SHIFT`` and
    selects 48 bits (``PC2``) to form the round key ``Ki``.

Round function
    The round transforms an input ``Li-1 Ri-1`` into an output ``Li Ri``
    with
        Li = Ri-1
        Ri = Li-1 XOR f(Ri-1, Ki)

    The function ``f(Ri-1, Ki)`` takes the 32 bit right half and the 48
    bit round key and produces 32 bits in four steps. Expand the right
    half from 32 to 48 bits with the permutation ``E``. XOR the result
    with the key and split the 48 bits into 8 6 bit groups; each group is
    fed to an S-box that maps 6 bits to 4. Concatenate the 8 4 bit
    outputs back to 32 bits and permute with ``P``.

Decryption
    A Feistel network decrypts with the same rounds but the keys applied
    in reverse.

Hex
    All I/O is in hex: a block is 16 hex characters (64 bits) and the key
    is 16 hex characters. Each hex character maps to four bits; the cipher
    works on those bits internally and converts back to hex on the way out.
"""

from __future__ import annotations

from collections.abc import Sequence

from .ciphers import Cipher, CipherConfig, CipherConfigImpl, InvalidParameterError

__all__ = ["DES", "des"]

# The block splits into 2 32 bit halves, so every block is 64 bits.
BLOCK_LEN = 64
HALF_LEN = 32

# The key is 64 bits long (56 bits after dropping the parity bits).
KEY_LEN = 64
# The key as hex characters: sixteen hex digits for sixty four bits.
KEY_HEX_LEN = KEY_LEN // 4

# Number of rounds.
ROUNDS = 16

# Hex digits accepted for keys and messages.
HEX_DIGITS = frozenset("0123456789ABCDEF")

# Initial permutation: 64 indices (1 to 64) selecting the
# reordered input bits.
IP = [
    58, 50, 42, 34, 26, 18, 10, 2, 60, 52, 44, 36, 28, 20, 12, 4,
    62, 54, 46, 38, 30, 22, 14, 6, 64, 56, 48, 40, 32, 24, 16, 8,
    57, 49, 41, 33, 25, 17, 9, 1, 59, 51, 43, 35, 27, 19 ,11, 3,
    61, 53, 45, 37, 29, 21, 13, 5, 63, 55, 47, 39, 31, 23, 15, 7
]

# Final permutation: 64 indices (1 to 64) selecting the
# reordered output bits.
FP = [
    40, 8, 48, 16, 56, 24, 64, 32,
    39, 7, 47, 15, 55, 23, 63, 31,
    38, 6, 46, 14, 54, 22, 62, 30,
    37, 5, 45, 13, 53, 21, 61, 29,
    36, 4, 44, 12, 52, 20, 60, 28,
    35, 3, 43, 11, 51, 19, 59, 27,
    34, 2, 42, 10, 50, 18, 58, 26,
    33, 1, 41, 9,  49, 17, 57, 25
]

# Key compression PC1: 56 indices (1 to 64) selecting the
# 56 nonparity bits of the key.
PC1 = [
    57, 49, 41, 33, 25, 17, 9, 1, 58, 50, 42, 34, 26, 18,
    10, 2, 59, 51, 43, 35, 27, 19, 11, 3, 60, 52, 44, 36,
    63, 55, 47, 39, 31, 23, 15, 7, 62, 54, 46, 38, 30, 22,
    14, 6, 61, 53, 45, 37, 29, 21, 13, 5, 28, 20, 12, 4
]

# How many bits to left shift ``C`` and ``D`` each round.
KEY_SHIFT = (1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1)

# Key compression PC-2: 48 indices (1 to 56) selecting the
# 48 bits of the round key from the combined 56 bit ``C`` ``D`` halves.
PC2 = [
    14, 17, 11, 24, 1, 5, 3, 28, 15, 6, 21, 10,
    23, 19, 12, 4, 26, 8, 16, 7, 27, 20, 13, 2,
    41, 52, 31, 37, 47, 55, 30, 40, 51, 45, 33, 48,
    44, 49, 39, 56, 34, 53, 46, 42, 50, 36, 29, 32
]

# Expansion: 48 indices (1 to 32) selecting and duplicating
# the input bits to grow the right half from 32 to 48 bits.
E = [
    32, 1, 2, 3, 4, 5, 4, 5, 6, 7, 8, 9,
    8, 9, 10, 11, 12, 13, 12, 13, 14, 15, 16, 17,
    16, 17, 18, 19, 20, 21, 20, 21, 22, 23, 24, 25,
    24, 25, 26, 27, 28, 29, 28, 29, 30, 31, 32, 1,
]

# Permutation P: 32 indices (1 to 32) reordering the 32 bit
# output of the S-boxes.
P = [
    16, 7, 20, 21, 29, 12, 28, 17, 1,  15, 23, 26, 5,  18, 31, 10,
    2,  8, 24, 14, 32, 27, 3,  9,  19, 13, 30, 6,  22, 11, 4,  25
]

# The eight S-boxes. Each maps a 6 bit input to 4 bits: the
# leading bit selects the row and the trailing 4 bits select the column,
# giving a value from 0 to 15 stored as an integer.
SBOX1 = [
    14, 4, 13, 1, 2, 15, 11, 8, 3, 10, 6, 12, 5, 9, 0, 7,
    0, 15, 7, 4, 14, 2, 13, 1, 10, 6, 12, 11, 9, 5, 3, 8,
    4, 1, 14, 8, 13, 6, 2, 11, 15, 12, 9, 7, 3, 10, 5, 0,
    15, 12, 8, 2, 4, 9, 1, 7, 5, 11, 3, 14, 10, 0, 6, 13
]
SBOX2 = [
    15, 1, 8, 14, 6, 11, 3, 4, 9, 7, 2, 13, 12, 0, 5, 10,
    3, 13, 4, 7, 15, 2, 8, 14, 12, 0, 1, 10, 6, 9, 11, 5,
    0, 14, 7, 11, 10, 4, 13, 1, 5, 8, 12, 6, 9, 3, 2, 15,
    13, 8, 10, 1, 3, 15, 4, 2, 11, 6, 7, 12, 0, 5, 14, 9
]
SBOX3 = [
    10, 0, 9, 14, 6, 3, 15, 5, 1, 13, 12, 7, 11, 4, 2, 8,
    13, 7, 0, 9, 3, 4, 6, 10, 2, 8, 5, 14, 12, 11, 15, 1,
    13, 6, 4, 9, 8, 15, 3, 0, 11, 1, 2, 12, 5, 10, 14, 7,
    1, 10, 13, 0, 6, 9, 8, 7, 4, 15, 14, 3, 11, 5, 2, 12
]
SBOX4 = [
    7, 13, 14, 3, 0, 6, 9, 10, 1, 2, 8, 5, 11, 12, 4, 15,
    13, 8, 11, 5, 6, 15, 0, 3, 4, 7, 2, 12, 1, 10, 14, 9,
    10, 6, 9, 0, 12, 11, 7, 13, 15, 1, 3, 14, 5, 2, 8, 4,
    3, 15, 0, 6, 10, 1, 13, 8, 9, 4, 5, 11, 12, 7, 2, 14
]
SBOX5 = [
    2, 12, 4, 1, 7, 10, 11, 6, 8, 5, 3, 15, 13, 0, 14, 9,
    14, 11, 2, 12, 4, 7, 13, 1, 5, 0, 15, 10, 3, 9, 8, 6,
    4, 2, 1, 11, 10, 13, 7, 8, 15, 9, 12, 5, 6, 3, 0, 14,
    11, 8, 12, 7, 1, 14, 2, 13, 6, 15, 0, 9, 10, 4, 5, 3
]
SBOX6 = [
    12, 1, 10, 15, 9, 2, 6, 8, 0, 13, 3, 4, 14, 7, 5, 11,
    10, 15, 4, 2, 7, 12, 9, 5, 6, 1, 13, 14, 0, 11, 3, 8,
    9, 14, 15, 5, 2, 8, 12, 3, 7, 0, 4, 10, 1, 13, 11, 6,
    4, 3, 2, 12, 9, 5, 15, 10, 11, 14, 1, 7, 6, 0, 8, 13
]
SBOX7 = [
    4, 11, 2, 14, 15, 0, 8, 13, 3, 12, 9, 7, 5, 10, 6, 1,
    13, 0, 11, 7, 4, 9, 1, 10, 14, 3, 5, 12, 2, 15, 8, 6,
    1, 4, 11, 13, 12, 3, 7, 14, 10, 15, 6, 8, 0, 5, 9, 2,
    6, 11, 13, 8, 1, 4, 10, 7, 9, 5, 0, 15, 14, 2, 3, 12
]
SBOX8 = [
    13, 2, 8, 4, 6, 15, 11, 1, 10, 9, 3, 14, 5, 0, 12, 7,
    1, 15, 13, 8, 10, 3, 7, 4, 12, 5, 6, 11, 0, 14, 9, 2,
    7, 11, 4, 1, 9, 12, 14, 2, 0, 6, 10, 13, 15, 3, 5, 8,
    2, 1, 14, 7, 4, 10, 8, 13, 15, 12, 9, 0, 3, 5, 6, 11
]
SBOXES = (SBOX1, SBOX2, SBOX3, SBOX4, SBOX5, SBOX6, SBOX7, SBOX8)


class Config(CipherConfigImpl):
    """
    DES parameters.

    Attributes
    key: str
        The sixty four bit key as sixteen hexadecimal characters. Only
        ``0``-``9`` and ``A``-``F`` (case insensitive) are allowed; the
        default is ``FFFFFFFFFFFFFFFF``.
    """

    def __init__(self, key: str = "F" * (KEY_LEN // 4)) -> None:
        if isinstance(key, dict):
            key = key.get("key", "F" * (KEY_LEN // 4))
        if not isinstance(key, str) or len(key) != KEY_HEX_LEN or set(key.upper()) - HEX_DIGITS:
            raise InvalidParameterError(
                f"DES key must be {KEY_HEX_LEN} hex characters, got {key!r}"
            )
        super().__init__({"key": key.upper()})


class DES(Cipher):
    """Full DES block cipher implementation."""

    name = "DES"
    description = (
        "Feistel block cipher: 64-bit blocks, sixteen rounds, "
        "eight S-boxes."
    )

    def encrypt(self, plaintext: str, config: CipherConfig) -> str:
        key_bits = _hex_to_bits(self._config_key(config))
        plaintext_bits = _hex_to_bits(_validate_hex_blocks(plaintext, "plaintext"))
        round_keys = self._round_keys(key_bits)

        return _bits_to_hex(self._process(plaintext_bits, round_keys))


    def decrypt(self, ciphertext: str, config: CipherConfig) -> str:
        key_bits = _hex_to_bits(self._config_key(config))
        ciphertext_bits = _hex_to_bits(_validate_hex_blocks(ciphertext, "ciphertext"))
        round_keys = self._round_keys(key_bits)

        return _bits_to_hex(
            self._process(ciphertext_bits, round_keys, reverse=True)
        )

    def can_crack(self) -> bool:
        return False

    def crack(self, ciphertext: str) -> Sequence[tuple[str, CipherConfig]]:
        raise NotImplementedError("DES cannot be cracked here")

    @staticmethod
    def _config_key(config: CipherConfig) -> str:
        """Return the key string from ``config``, defaulting to the all ones key."""
        if isinstance(config, Config):
            return config["key"]
        return Config(config.parameters)["key"]

    @staticmethod
    def _round_keys(key: str) -> list[str]:
        """
        Return the sixteen round keys, each forty eight bits.

        Drop the parity bits with ``PC1`` and split the remaining 56 bits
        into ``C`` and ``D``. Each round left shifts both halves by
        ``KEY_SHIFT`` then selects 48 bits with ``PC2``.
        """
        cd = [key[i - 1] for i in PC1]
        c, d = cd[:28], cd[28:]
        round_keys: list[str] = []
        for shift in KEY_SHIFT:
            c = c[shift:] + c[:shift]
            d = d[shift:] + d[:shift]
            round_keys.append("".join((c + d)[i - 1] for i in PC2))
        return round_keys


    def _process(
        self, text: str, round_keys: Sequence[str], reverse: bool = False
    ) -> str:
        """Process each 64 bit block using DES."""
        if reverse:
            round_keys = round_keys[::-1]

        return "".join(
            self._forward(block, round_keys)
            for block in _blocks(text)
        )


    @staticmethod
    def _forward(block: str, round_keys: Sequence[str]) -> str:
        """Run DES on one 64 bit block."""
        block = DES._permute(block, IP)

        left, right = block[:HALF_LEN], block[HALF_LEN:]

        for round_key in round_keys:
            left, right = right, DES._xor(
                left, DES._f(right, round_key)
            )

        # DES swaps the halves before applying the final permutation.
        return DES._permute(right + left, FP)

    @staticmethod
    def _inverse(block: str, round_keys: Sequence[str]) -> str:
        """Run the sixteen inverse Feistel rounds on one sixty four bit block."""
        left, right = block[:HALF_LEN], block[HALF_LEN:]
        for round_key in round_keys:
            left, right = DES._xor(right, DES._f(left, round_key)), left
        return right + left

    @staticmethod
    def _f(right: str, round_key: str) -> str:
        """
        The round function ``f(right, round_key)``.

        Expand the right half to forty eight bits, XOR in the round key,
        substitute through the eight S-boxes, permute, and return 32 bits.
        """
        expanded = DES._expand(right)
        mixed = DES._xor(expanded, round_key)
        bits = "".join(
            DES._sbox(table, mixed[i * 6 : (i + 1) * 6])
            for i, table in enumerate(SBOXES)
        )
        return DES._permute(bits, P)

    @staticmethod
    def _expand(right: str) -> str:
        """Expand the 32 bit ``right`` to 48 bits using ``E``."""
        return "".join(right[i - 1] for i in E)

    @staticmethod
    def _permute(bits: str, table: Sequence[int]) -> str:
        """Reorder ``bits`` according to ``table`` (1 indexed)."""
        return "".join(bits[i - 1] for i in table)

    @staticmethod
    def _sbox(table: Sequence[Sequence[int]], bits: str) -> str:
        """
        Substitute the six bit ``bits`` through ``table`` to four bits.

        The leading bit ``bits[0]`` selects the row and the trailing four
        bits ``bits[1:5]`` select the column. The table entry is a value
        from 0 to 15.
        """
        row = int(bits[0] + bits[5], 2)
        column = int(bits[1:5], 2)
        entry = table[row * 16 + column]
        return f"{entry:04b}"

    @staticmethod
    def _xor(a: str, b: str) -> str:
        """Bitwise XOR of two equal length binary strings."""
        return "".join("0" if x == y else "1" for x, y in zip(a, b))


def _blocks(text: str) -> Sequence[str]:
    """Split ``text`` into sixty four bit blocks. Requires an even multiple."""
    return [text[i : i + BLOCK_LEN] for i in range(0, len(text), BLOCK_LEN)]


def _validate_hex_blocks(hex_string: str, label: str) -> str:
    """
    Make sure ``hex_string`` is made up of whole 64 bit DES blocks (16 hex chars each).

    Parameters
    hex_string:
        Plaintext or ciphertext in hex.
    label:
        Either ``"plaintext"`` or ``"ciphertext"`` for error messages.

    Returns
    str
        Stripped, uppercased hex string.

    Raises
    InvalidParameterError
        If ``hex_string`` is empty, has nonhex characters, or isn't a multiple
        of 16 hex digits.
    """
    if not isinstance(hex_string, str):
        raise InvalidParameterError(f"DES {label} must be a hex string, got {hex_string!r}")
    cleaned = hex_string.strip().upper()
    if not cleaned or set(cleaned) - HEX_DIGITS:
        raise InvalidParameterError(f"DES {label} must contain only hex characters (0-9, A-F)")
    if len(cleaned) % KEY_HEX_LEN != 0:
        raise InvalidParameterError(
            f"DES {label} must be a multiple of {KEY_HEX_LEN} hex characters (64-bit blocks), "
            f"got {len(cleaned)}"
        )
    return cleaned


def _hex_to_bits(hex_string: str) -> str:
    """Convert a hex string into a bit string, padding to a multiple of 64 bits."""
    bits = "".join(f"{int(ch, 16):04b}" for ch in hex_string.upper())
    pad = (-len(bits)) % BLOCK_LEN
    return "0" * pad + bits


def _bits_to_hex(bits: str) -> str:
    """Collapse a bit string back into uppercase hex characters."""
    return "".join(f"{int(bits[i : i + 4], 2):X}" for i in range(0, len(bits), 4))


# The instance the registry imports.
des = DES()
