"""
One-time pad.

A one-time pad encrypts a message by combining it with a keystream that is at
least as long as the message and never reused. There are two modes here:

Text mode (mod 26)
    Each plaintext letter ``p`` shifts by the matching keystream letter ``k``
    to become ``c = (p + k) mod 26``, and decryption reverses it as
    ``p = (c - k) mod 26``. The keystream is stored as a lowercase ASCII
    string where each letter stands for its alphabet position ``0..25``.
    ``pad_key`` builds a random one and ``Config`` holds a supplied one.

Bit mode (XOR)
    Strings of ``0`` and ``1`` are XORed bit by bit with a bit keystream via
    ``xor_bits``. Since ``(m XOR k) XOR k == m``, encrypting and decrypting use
    the same function. You can generate the bit keystream with ``prbg_bits``
    (using ``secrets``) or ``lfsr_bits`` (using a Linear Feedback Shift Register).

A real one-time pad cannot be cracked because every same length plaintext is
just as possible as any other, so ``can_crack`` is false and ``crack`` raises
``InvalidParameterError``.
"""

from __future__ import annotations

import random
import secrets
from collections.abc import Sequence

from .ciphers import Cipher, CipherConfig, CipherConfigImpl, InvalidParameterError

__all__ = [
    "ALPHABET",
    "ALPHA_LEN",
    "Config",
    "DEFAULT_KEY",
    "OneTimePad",
    "lfsr_bits",
    "otp",
    "pad_key",
    "prbg_bits",
    "xor_bits",
]

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALPHA_LEN = len(ALPHABET)
# The default keystream, the single letter 'a' (alphabet position 0), which
# shifts nothing. A pad of zeros still has to exist.
DEFAULT_KEY = "a"


class Config(CipherConfigImpl):
    """
    One-time pad parameters.

    Attributes
    key: str
        The keystream as an all lowercase ASCII string. Each letter shifts the
        matching plaintext letter by its alphabet position.
    """

    def __init__(self, key: str = DEFAULT_KEY) -> None:
        if isinstance(key, dict):
            key = key.get("key", DEFAULT_KEY)
        if not isinstance(key, str) or any(not ch.isalpha() for ch in key):
            raise InvalidParameterError(f"one-time pad key must be a string of letters, got {key!r}")
        super().__init__({"key": key.lower()})


def pad_key(pad_len: int) -> str:
    """
    Return a random lowercase alphabetical keystream of length ``pad_len``.

    A keystream is the random pad the message is folded over. ``pad_len`` must be
    a positive integer; a keystream cannot be empty, zero, or negative.
    """
    if not isinstance(pad_len, int) or isinstance(pad_len, bool) or pad_len <= 0:
        raise ValueError("pad_len must be a positive integer")
    return "".join(random.choice(ALPHABET.lower()) for _ in range(pad_len))


def prbg_bits(length: int) -> str:
    """
    Return a random bit string of ``length`` bits using ``secrets``.

    Uses ``secrets.choice`` instead of ``random`` so the generated pad bits are
    unpredictable.

    Parameters
    length:
        How many bits to generate. Must be a positive integer.

    Returns
    str
        A string of ``0`` and ``1`` characters of length ``length``.

    Raises
    ValueError
        If ``length`` is not a positive integer.
    """
    if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
        raise ValueError("length must be a positive integer")
    return "".join(secrets.choice("01") for _ in range(length))


def lfsr_bits(seed: str, taps: Sequence[int], length: int) -> str:
    """
    Generate ``length`` bits from a Linear Feedback Shift Register.

    On each step, the leftmost bit ``state[0]`` is added to the output, the
    bits at the 1 based ``taps`` positions are XORed to make the feedback bit,
    and the register shifts left with that feedback bit entering at the end.

    Parameters
    seed:
        Nonempty starting bits (``0`` and ``1``). Cannot be all zeros because
        an all zero register only ever feeds back ``0``.
    taps:
        Nonempty list of 1 based indices ``1 .. len(seed)`` telling which bits
        to XOR for feedback.
    length:
        How many output bits to generate. Must be a positive integer.

    Returns
    str
        ``length`` bits as a string of ``0`` and ``1``.

    Raises
    ValueError
        If ``seed`` is invalid or all zeros, ``taps`` is empty or out of range,
        or ``length`` is not positive.
    """
    if not isinstance(seed, str) or not seed or set(seed) - {"0", "1"}:
        raise ValueError(f"seed must be a non-empty string of 0 and 1, got {seed!r}")
    if "1" not in seed:
        # All zero state gets stuck at 0 forever.
        raise ValueError("LFSR seed cannot be all zeros")
    width = len(seed)
    tap_list = list(taps)
    if not tap_list or any(
        not isinstance(t, int) or isinstance(t, bool) or not (1 <= t <= width)
        for t in tap_list
    ):
        raise ValueError(f"taps must be non-empty 1-based indices in 1..{width}, got {taps!r}")
    if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
        raise ValueError("length must be a positive integer")

    state = [int(bit) for bit in seed]
    out: list[str] = []
    for _ in range(length):
        # Output state[0] before shifting so the seed starts the sequence.
        out.append(str(state[0]))
        feedback = 0
        for tap in tap_list:
            feedback ^= state[tap - 1]
        state = state[1:] + [feedback]
    return "".join(out)


def xor_bits(bits: str, keystream: str) -> str:
    """
    XOR a binary message ``bits`` with a bit ``keystream``.

    Because XOR undoes itself, this handles both encrypting and decrypting.
    Extra keystream bits past ``len(bits)`` are ignored.

    Parameters
    bits:
        Nonempty message bit string of ``0`` and ``1``.
    keystream:
        Nonempty pad bit string of ``0`` and ``1``, at least as long as
        ``bits`` so pad bits aren't reused.

    Returns
    str
        Bitwise ``bits XOR keystream[:len(bits)]``.

    Raises
    ValueError
        If either string is empty or not binary, or if ``keystream`` is shorter
        than ``bits``.
    """
    if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
        raise ValueError("bits must be a non-empty string of 0 and 1")
    if not isinstance(keystream, str) or not keystream or set(keystream) - {"0", "1"}:
        raise ValueError("keystream must be a non-empty string of 0 and 1")
    if len(keystream) < len(bits):
        # Don't wrap short pads in binary OTP mode.
        raise ValueError(
            f"keystream length ({len(keystream)}) must be >= message bit length ({len(bits)})"
        )
    return "".join("0" if b == k else "1" for b, k in zip(bits, keystream))


class OneTimePad(Cipher):
    """One-time pad implementation."""

    name = "One Time Pad"
    description = "Fold each letter by a random keystream; information-theoretically secure."

    def encrypt(self, plaintext: str, config: CipherConfig) -> str:
        return self._process(plaintext, self._config_key(config), direction=1)

    def decrypt(self, ciphertext: str, config: CipherConfig) -> str:
        return self._process(ciphertext, self._config_key(config), direction=-1)

    def can_crack(self) -> bool:
        # A one-time pad is information theoretically uncrackable, so it cannot
        # be cracked by design.
        return False

    def crack(self, ciphertext: str) -> Sequence[tuple[str, CipherConfig]]:
        raise InvalidParameterError("A one-time pad cannot be cracked")

    @staticmethod
    def _config_key(config: CipherConfig) -> str:
        """Return the keystream from ``config``, defaulting to the zero pad."""
        if isinstance(config, Config):
            return config["key"]
        return Config(config.parameters)["key"]

    def _process(self, text: str, key: str, direction: int) -> str:
        """Fold the keystream over ``text``, ``+`` for encrypt and ``-`` for decrypt."""
        result = []
        for position, char in enumerate(text):
            if not char.isalpha():
                # Nonalphabetic characters pass through untouched, matching the
                # toolkit's alphabetic ciphers, so the keystream only advances on
                # the letters it shifts.
                result.append(char)
                continue
            key_char = ALPHABET.index(key[position % len(key)].upper())
            shifted = (ALPHABET.index(char.upper()) + direction * key_char) % ALPHA_LEN
            new_letter = ALPHABET[shifted]
            result.append(new_letter.lower() if char.islower() else new_letter)
        return "".join(result)


# The instance the registry imports.
otp = OneTimePad()
