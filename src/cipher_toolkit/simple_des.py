"""
Simplified DES cipher.

A DES Feistel block cipher on 12 bit blocks. This cipher has four rounds,
two S-boxes, and the 6 to 8 bit expander.

Block and halves
    A 12 bit block splits into two 6 bit halves ``L`` and ``R`` and is written
    ``L0R0``. Encryption runs the 4 rounds below, with the same rounds reversed
    for decryption.

Key
    The key ``K`` has 9 bits. Each round needs an 8 bit round key ``Ki``
    taken from a contiguous window of ``K`` that wraps around, so ``K0`` begins
    at bit zero, ``K1`` at bit one, and so on.

Round function
    The round transforms an input ``Li-1 Ri-1`` into an output ``Li Ri`` with
        Li = Ri-1
        Ri = Li-1 XOR f(Ri-1, Ki)

    The function ``f(Ri-1, Ki)`` takes the 6 bit right half and the 8 bit
    round key and produces 6 bits in 4 steps. Expand the right half from
    6 to 8 bits with the permutation ``1 2 4 3 4 3 5 6``. XOR the result
    with the key. split the 8 bits into 2 4 bit halves, each fed
    into an S-box that maps 4 bits to 3. Then concatenate the 2 3 bit
    S-box outputs back to 6 bits.

Decryption
    A Feistel network decrypts with the same rounds but the keys
    applied in reverse.
"""

from __future__ import annotations

from collections.abc import Sequence

from .ciphers import Cipher, CipherConfig, CipherConfigImpl, InvalidParameterError

__all__ = ["DES", "des"]

# The block splits into 2 6 bit halves, so every block is 12 bits.
BLOCK_LEN = 12
HALF_LEN = 6

# The key is 9 bits long.
KEY_LEN = 9

# Number of rounds.
ROUNDS = 4

# The 6 to 8 bit expander. It reads the six input bits, in order, as the
# eight output bits at indices 1 2 4 3 4 3 5 6. Here written
# 0 indexed, which is the documented permutation.
EXPAND = (0, 1, 3, 2, 3, 2, 4, 5)

# The 2 S-boxes. Each maps a 4 bit input to a 3 bit output: the leading
# bit selects the row and the trailing 3 bits select the column, giving a
# value from 0 to 7 stored as an integer. The tables below are the reference
# S-boxes.
SBOX1 = [
    [5, 2, 1, 6, 3, 4, 7, 0],
    [1, 4, 6, 2, 0, 7, 5, 3],
]
SBOX2 = [
    [4, 0, 6, 5, 7, 1, 3, 2],
    [5, 3, 0, 7, 6, 2, 1, 4],
]


class Config(CipherConfigImpl):
    """
    Simplified DES parameters.

    Attributes
    key: str
        The nine bit key. Only ``0`` and ``1`` are allowed and it must be
        exactly nine bits; the default is ``111111111``.
    """

    def __init__(self, key: str = "111111111") -> None:
        if isinstance(key, dict):
            key = key.get("key", "111111111")
        if not isinstance(key, str) or len(key) != KEY_LEN or set(key) - {"0", "1"}:
            raise InvalidParameterError(
                f"DES key must be {KEY_LEN} bits of 0 and 1, got {key!r}"
            )
        super().__init__({"key": key})


class DES(Cipher):
    """Simplified DES block cipher implementation."""

    name = "Simplified DES"
    description = "Feistel block cipher: 12-bit blocks, four rounds, two S-boxes."

    def encrypt(self, plaintext: str, config: CipherConfig) -> str:
        key = self._config_key(config)
        return self._process(plaintext, self._round_keys(key))

    def decrypt(self, ciphertext: str, config: CipherConfig) -> str:
        key = self._config_key(config)
        return self._process(ciphertext, self._round_keys(key), reverse=True)

    def can_crack(self) -> bool:
        return True

    def crack(self, ciphertext: str) -> Sequence[tuple[str, CipherConfig]]:
        # A nine bit key has only 512 values, so brute force every key in
        # order and return each that decrypts the ciphertext.
        candidates: list[tuple[str, CipherConfig]] = []
        for raw_key in _iter_keys(KEY_LEN):
            config = Config(key=raw_key)
            candidates.append((self.decrypt(ciphertext, config), config))
        return candidates

    @staticmethod
    def _config_key(config: CipherConfig) -> str:
        """Return the key string from ``config``, defaulting to the all ones key."""
        if isinstance(config, Config):
            return config["key"]
        return Config(config.parameters)["key"]

    @staticmethod
    def _round_keys(key: str) -> list[str]:
        """
        Return the four round keys, each eight bits.

        Round key ``Ki`` begins at bit ``i`` of ``K`` and reads eight bits,
        wrapping around the nine bit key. Each round's key is therefore shifted
        one bit further than the last, which keeps the four round keys distinct.
        """
        return [
            "".join(key[(i + h) % KEY_LEN] for h in range(8)) for i in range(ROUNDS)
        ]

    def _process(
        self, text: str, round_keys: Sequence[str], reverse: bool = False
    ) -> str:
        """Process every twelve bit block of ``text`` through the cipher."""
        op = self._inverse if reverse else self._forward
        if reverse:
            round_keys = round_keys[::-1]
        return "".join(op(block, round_keys) for block in _blocks(text))

    @staticmethod
    def _forward(block: str, round_keys: Sequence[str]) -> str:
        """Run the four forward Feistel rounds on one twelve bit ``block``.

        The round is ``(L,R) -> (R, L xor f(R,K))``: the halves swap, and the
        new right half is the old left half XORed with ``f`` of the old right
        half.
        """
        left, right = block[:HALF_LEN], block[HALF_LEN:]
        for round_key in round_keys:
            left, right = right, DES._xor(left, DES._f(right, round_key))
        return left + right

    @staticmethod
    def _inverse(block: str, round_keys: Sequence[str]) -> str:
        """Run the four inverse Feistel rounds on one twelve bit ``block``.

        The round is ``(L,R) -> (R xor f(L,K), L)``: the halves swap, and the new
        right half is the old left half XORed with ``f`` of the old left half.
        Applying the round keys in reverse order inverts the forward cipher.
        """
        left, right = block[:HALF_LEN], block[HALF_LEN:]
        for round_key in round_keys:
            left, right = DES._xor(right, DES._f(left, round_key)), left
        return left + right

    @staticmethod
    def _f(right: str, round_key: str) -> str:
        """
        The round function ``f(right, round_key)``.

        Expand the right half to eight bits, XOR in the round key, substitute
        through the two S-boxes, and concatenate the two three bit results into
        six bits.
        """
        expanded = DES._expand(right)
        mixed = DES._xor(expanded, round_key)
        return DES._sbox(SBOX1, mixed[:4]) + DES._sbox(SBOX2, mixed[4:])

    @staticmethod
    def _expand(right: str) -> str:
        """Expand the six bit ``right`` to eight bits using ``EXPAND``."""
        return "".join(right[i] for i in EXPAND)

    @staticmethod
    def _sbox(table: Sequence[Sequence[int]], bits: str) -> str:
        """
        Substitute the four bit ``bits`` through ``table`` to three bits.

        The leading bit ``bits[0]`` selects the row and the remaining three bits
        ``bits[1:4]`` select the column. The table entry is a value from 0 to 7.
        """
        row = int(bits[0], 2)
        column = int(bits[1:4], 2)
        entry = table[row][column]
        return f"{entry:03b}"

    @staticmethod
    def _xor(a: str, b: str) -> str:
        """Bitwise XOR of two equal length binary strings."""
        return "".join("0" if x == y else "1" for x, y in zip(a, b))


def _blocks(text: str) -> Sequence[str]:
    """Split ``text`` into twelve bit blocks. Requires an even multiple."""
    return [text[i : i + BLOCK_LEN] for i in range(0, len(text), BLOCK_LEN)]


def _iter_keys(length: int) -> Sequence[str]:
    """Yield every ``length``-bit binary string in order (``000`` .. ``111``)."""
    for i in range(2**length):
        yield f"{i:0{length}b}"


# The instance the registry imports.
des = DES()
