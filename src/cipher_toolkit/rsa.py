"""
Textbook RSA encryption.

RSA encrypts with a public key ``(n, e)`` and decrypts with a private key
``(n, d)``, working mod ``n = p * q`` where ``p`` and ``q`` are two distinct
primes.

Key generation
    Pick two different primes ``p`` and ``q``, compute ``n = p * q`` and
    ``phi(n) = (p - 1) * (q - 1)``. Pick a public exponent ``e`` coprime to
    ``phi(n)``, then compute ``d = e^(-1) mod phi(n)``.

Encryption and decryption
    For an integer message ``m`` with ``0 <= m < n``, encryption computes
    ``c = m^e mod n`` and decryption computes ``m = c^d mod n``.

Messages as decimal strings
    Both plaintext messages and ciphertexts are nonnegative decimal integer
    strings in ``0 <= value < n``. RSA depends on factoring ``n`` being hard, so
    cracking isn't supported and ``can_crack()`` returns ``False``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .ciphers import (
    Cipher,
    CipherConfig,
    CipherConfigImpl,
    CrackError,
    InvalidParameterError,
)
from .cryptomath import find_mod_inverse, gcd, random_prime

__all__ = ["RSA", "RSAConfig", "generate_keypair", "rsa"]

_MAX_KEYGEN_ATTEMPTS = 1000


def _validate_int(
    value: Any,
    name: str,
    *,
    min_value: int,
    max_value: int | None = None,
) -> int:
    """Check that ``value`` is an int (not a bool) in ``[min_value, max_value]``."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise InvalidParameterError(f"RSA parameter {name} must be an integer, got {value!r}")
    if value < min_value:
        raise InvalidParameterError(
            f"RSA parameter {name} must be >= {min_value}, got {value}"
        )
    if max_value is not None and value > max_value:
        raise InvalidParameterError(
            f"RSA parameter {name} must be <= {max_value}, got {value}"
        )
    return value


class RSAConfig(CipherConfigImpl):
    """RSA parameters: modulus ``n``, public exponent ``e``, private exponent ``d``."""

    def __init__(
        self,
        n: int | dict[str, Any] | None = None,
        e: int | None = None,
        d: int | None = None,
    ) -> None:
        if isinstance(n, dict):
            parameters = n
        else:
            parameters = {"n": n, "e": e, "d": d}

        modulus = _validate_int(parameters.get("n"), "n", min_value=2)
        raw_e = parameters.get("e")
        raw_d = parameters.get("d")

        pub_exp = (
            _validate_int(raw_e, "e", min_value=2, max_value=modulus - 1)
            if raw_e is not None
            else None
        )
        priv_exp = (
            _validate_int(raw_d, "d", min_value=1, max_value=modulus - 1)
            if raw_d is not None
            else None
        )

        if pub_exp is None and priv_exp is None:
            raise InvalidParameterError(
                "RSA config requires at least one exponent: public 'e' or private 'd'."
            )

        super().__init__({"n": modulus, "e": pub_exp, "d": priv_exp})

    @staticmethod
    def from_keypair(n: int, e: int, d: int) -> RSAConfig:
        """Build a config carrying both the public and private key."""
        return RSAConfig(n=n, e=e, d=d)


def generate_keypair(bit_size: int, e: int = 65537) -> tuple[int, int, int]:
    """Generate an RSA keypair ``(n, e, d)`` using ``bit_size``-bit primes.

    Draws distinct ``bit_size``-bit primes ``p`` and ``q`` until
    ``e < phi(n)`` and ``gcd(e, phi(n)) == 1``, where
    ``phi(n) = (p - 1) * (q - 1)``, then computes ``d = e^(-1) mod phi(n)``.

    Parameters
    bit_size:
        Bit length of each prime factor ``p`` and ``q``. Must be at least 4.
    e:
        Odd public exponent greater than 1. Defaults to ``65537``.

    Returns
    tuple of int
        ``(n, e, d)`` where ``n = p * q``.

    Raises
    ValueError
        If ``bit_size < 4``, ``e`` is not an odd integer ``> 1``, or no valid
        ``(p, q)`` pair exists for the requested ``bit_size`` and ``e``.
    """
    if not isinstance(bit_size, int) or isinstance(bit_size, bool) or bit_size < 4:
        raise ValueError(f"bit_size must be an integer >= 4, got {bit_size!r}")
    if not isinstance(e, int) or isinstance(e, bool) or e <= 1 or e % 2 == 0:
        raise ValueError(f"Public exponent e must be an odd integer > 1, got {e!r}")

    # Bail out early if e is already larger than the largest phi(n) two b bit primes can make.
    max_phi = ((1 << bit_size) - 2) * ((1 << bit_size) - 4)
    if e >= max_phi:
        raise ValueError(
            f"bit_size={bit_size} is too small for public exponent e={e} "
            f"(maximum phi(n) <= {max_phi})"
        )

    for _ in range(_MAX_KEYGEN_ATTEMPTS):
        p = random_prime(bit_size)
        q = random_prime(bit_size)
        if p == q:
            continue
        phi_n = (p - 1) * (q - 1)
        # e must be smaller than and coprime to phi(n) so d = e^-1 mod phi(n) exists.
        if e >= phi_n or gcd(e, phi_n) != 1:
            continue
        d = find_mod_inverse(e, phi_n)
        return p * q, e, d

    raise ValueError(
        f"Could not find distinct {bit_size}-bit primes coprime to e={e} "
        f"after {_MAX_KEYGEN_ATTEMPTS} attempts"
    )


class RSA(Cipher):
    """Textbook RSA public key cipher implementation."""

    name = "RSA"
    description = "Public-key encryption using modular exponentiation over Z_n."

    def encrypt(self, plaintext: str, config: CipherConfig) -> str:
        n, e = self._extract_key(config, "e", "public")
        m = self._parse_message_int(plaintext, n, "plaintext")
        return str(pow(m, e, n))

    def decrypt(self, ciphertext: str, config: CipherConfig) -> str:
        n, d = self._extract_key(config, "d", "private")
        c = self._parse_message_int(ciphertext, n, "ciphertext")
        return str(pow(c, d, n))

    @staticmethod
    def _parse_message_int(text: str, modulus: int, label: str) -> int:
        """Parse a decimal string ``text`` into an integer in ``0 <= value < modulus``."""
        if not isinstance(text, str):
            raise InvalidParameterError(
                f"RSA {label} must be a non-negative decimal integer string, got {text!r}"
            )
        cleaned = text.strip()
        if not cleaned or not (cleaned.isascii() and cleaned.isdigit()):
            raise InvalidParameterError(
                f"RSA {label} must be a non-negative integer in 0 <= value < {modulus}, got {text!r}"
            )
        value = int(cleaned)
        if not (0 <= value < modulus):
            raise InvalidParameterError(
                f"RSA {label} must satisfy 0 <= value < {modulus}, got {value}"
            )
        return value

    @staticmethod
    def _extract_key(
        config: CipherConfig,
        exponent_key: str,
        role: str,
    ) -> tuple[int, int]:
        """Pull and check ``(n, exponent)`` from ``config``."""
        modulus = _validate_int(config.get("n"), "n", min_value=2)
        exponent = config.get(exponent_key)
        if exponent is None:
            raise InvalidParameterError(
                f"RSA needs {role} exponent '{exponent_key}' to operate."
            )
        min_exp = 2 if exponent_key == "e" else 1
        validated_exp = _validate_int(
            exponent, exponent_key, min_value=min_exp, max_value=modulus - 1
        )
        return modulus, validated_exp

    def can_crack(self) -> bool:
        return False

    def crack(self, ciphertext: str) -> Sequence[tuple[str, CipherConfig]]:
        raise CrackError("RSA cannot be cracked here. It relies on the integer factorization assumption.")


rsa = RSA()
