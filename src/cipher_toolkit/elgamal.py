"""
ElGamal public key encryption.

ElGamal encrypts with the recipient's public key and decrypts with the matching
private key, using the multiplicative group Z_p* of integers mod a prime p. A
message ``M`` is first mapped into that group as ``m = M mod p``; that is the
cipher's contract for its input, a decimal integer written as a string.

Key generation
    Choose a large prime ``p`` and a generator ``g`` (a primitive root of Z_p*).
    Pick a private exponent ``x`` and publish the public key ``(p, g, h)`` where
    ``h = g^x mod p``. The private key is ``x``; everyone else encrypts.

Encryption
    Pick a random ephemeral exponent ``y``. The ciphertext is the
    pair
        c1 = g^y mod p
        c2 = m * h^y mod p
    The second component hides the message behind the shared secret
    ``s = h^y mod p``. The same message encrypts differently every time because
    ``y`` is fresh, which is what makes ElGamal semantically secure.

Decryption
    Recompute the shared secret from the sender's first component with the
    private key, ``s = c1^x mod p``, which equals ``h^y mod p`` since
    ``c1^x = g^(yx) = (g^x)^y = h^y``. Its multiplicative inverse in Z_p* undoes
    the masking, recovering the message as
        m = c2 * s^(-1) mod p
    ``s^(-1)`` is found with the extended Euclidean algorithm. The result is the
    reduced message ``M mod p``.

Messages as decimal strings
    The message is a nonnegative decimal integer. ``encrypt`` reduces it mod p
    before encrypting and ``decrypt`` returns that residue as a decimal string,
    matching the toolkit's "structured value" style (like AES's hex). ElGamal is
    a public key scheme, so it cannot be cracked by brute force: the private key
    is hidden inside a hard discrete log problem, so ``can_crack`` is false.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from .ciphers import Cipher, CipherConfig, CipherConfigImpl, InvalidParameterError
from .cryptomath import find_mod_inverse, is_prime, primitive_root, random_prime

__all__ = ["ElGamal", "ElGamalConfig", "elgamal", "generate_keypair"]


class ElGamalConfig(CipherConfigImpl):
    """
    ElGamal parameters.

    Attributes
    p:
        The group prime. ``Z_p*`` is the group ElGamal works in, so ``p`` must
        be prime.
    g:
        The generator, a primitive root of ``p`` that spans the whole group.
    h:
        The public key, ``h = g^x mod p``.
    x:
        The optional private key. Present only when the holder decrypts.
    """

    def __init__(
        self,
        p: int | None = None,
        g: int | None = None,
        h: int | None = None,
        x: int | None = None,
    ) -> None:
        # A config may be built either positionally (``ElGamalConfig(p, g, h)``)
        # or from a dict of parameters, so accept both shapes here.
        if isinstance(p, dict):
            parameters = p
        else:
            parameters = {"p": p, "g": g, "h": h, "x": x}

        prime = parameters.get("p")
        base = parameters.get("g")
        public_key = parameters.get("h")
        private_key = parameters.get("x")

        if not isinstance(prime, int) or isinstance(prime, bool) or not is_prime(prime):
            raise InvalidParameterError(f"ElGamal prime p must be prime, got {prime!r}")
        if (
            not isinstance(base, int)
            or isinstance(base, bool)
            or not primitive_root(base, prime)
        ):
            raise InvalidParameterError(
                f"ElGamal generator g must be a primitive root mod p={prime}, got {base!r}"
            )
        if public_key is not None and (
            not isinstance(public_key, int) or isinstance(public_key, bool)
        ):
            raise InvalidParameterError(
                f"ElGamal public key h must be an integer, got {public_key!r}"
            )
        if private_key is not None and (
            not isinstance(private_key, int) or isinstance(private_key, bool)
        ):
            raise InvalidParameterError(
                f"ElGamal private key x must be an integer, got {private_key!r}"
            )
        if private_key is not None and not (1 <= private_key < prime):
            raise InvalidParameterError(
                f"ElGamal private key x must satisfy 1 <= x < p={prime}, got {private_key}"
            )

        super().__init__(
            {
                "p": prime,
                "g": base,
                "h": public_key,
                "x": private_key,
            }
        )

    @staticmethod
    def from_keypair(p: int, g: int, h: int, x: int) -> "ElGamalConfig":
        """Build a config carrying both the public and private key."""
        return ElGamalConfig(p=p, g=g, h=h, x=x)


def generate_keypair(bit_size: int) -> tuple[int, int, int, int]:
    """
    Generate an ElGamal keypair, returning ``(p, g, h, x)``.

    ``p`` is a random ``bit_size``-bit prime, ``g`` its smallest primitive root,
    ``x`` a private exponent in ``1 .. p - 2``, and ``h = g^x mod p`` the public
    key.

    Parameters
    bit_size:
        The bit length of the prime ``p``. Must be at least 2.

    Returns
    tuple of int
        ``(p, g, h, x)`` the prime, generator, public key, and private key.

    Raises
    ValueError
        If ``bit_size < 2``, since a prime smaller than 4 bits is not usable.
    """
    if not isinstance(bit_size, int) or isinstance(bit_size, bool) or bit_size < 2:
        raise ValueError(f"bit_size must be at least 2 for a prime! Got {bit_size}")
    prime = random_prime(bit_size)
    generator = 2
    while not primitive_root(generator, prime):
        generator += 1
    private_key = random.randrange(1, prime - 1)
    public_key = pow(generator, private_key, prime)
    return prime, generator, public_key, private_key


class ElGamal(Cipher):
    """ElGamal public key cipher implementation."""

    name = "ElGamal"
    description = "Public-key encryption over ℤ_p* using the discrete log assumption."

    def encrypt(self, plaintext: str, config: CipherConfig) -> str:
        p, _g, h = self._group(config)
        if h is None:
            raise InvalidParameterError(
                "ElGamal needs a public key (h) to encrypt. Provide p, g, h."
            )
        message = self._to_message(plaintext)
        m = message % p
        # A random ephemeral exponent makes each ciphertext fresh.
        ephemeral = random.randrange(1, p - 1)
        c1 = pow(_g, ephemeral, p)
        secret = pow(h, ephemeral, p)
        c2 = (m * secret) % p
        return f"({c1}, {c2})"

    def decrypt(self, ciphertext: str, config: CipherConfig) -> str:
        p, _g, _h = self._group(config)
        x = config.get("x")
        if x is None:
            raise InvalidParameterError("ElGamal needs a private key (x) to decrypt.")
        # "(c1, c2)" -> the two ciphertext components.
        cleaned = ciphertext.strip()
        if not (cleaned.startswith("(") and cleaned.endswith(")")):
            raise InvalidParameterError(
                f"Malformed ElGamal ciphertext: {ciphertext!r}. "
                "Expected '(c1, c2)'."
            )
        parts = [part.strip() for part in cleaned[1:-1].split(",")]
        if len(parts) != 2:
            raise InvalidParameterError(
                f"Malformed ElGamal ciphertext: {ciphertext!r}. "
                "Expected '(c1, c2)'."
            )
        try:
            c1 = int(parts[0])
            c2 = int(parts[1])
        except ValueError:
            raise InvalidParameterError(
                f"Malformed ElGamal ciphertext: {ciphertext!r}. "
                "Expected '(c1, c2)'."
            )
        if not (0 <= c1 < p and 0 <= c2 < p):
            raise InvalidParameterError(
                f"ElGamal components must be in 0 <= value < p={p}, got c1={c1}, c2={c2}"
            )
        # s = c1^x = h^y mod p; its inverse unmasks the message.
        secret = pow(c1, x, p)
        secret_inverse = find_mod_inverse(secret, p)
        m = (c2 * secret_inverse) % p
        return str(m)

    def can_crack(self) -> bool:
        return False

    def crack(self, ciphertext: str) -> Sequence[tuple[str, CipherConfig]]:
        raise InvalidParameterError("ElGamal cannot be cracked; it relies on the discrete log assumption.")

    @staticmethod
    def _group(config: CipherConfig) -> tuple[int, int, int | None]:
        """Return ``(p, g, h)`` from ``config``, filling defaults from the class."""
        parameters = config.parameters
        prime = parameters.get("p")
        base = parameters.get("g")
        public_key = parameters.get("h")
        if not (
            isinstance(prime, int) and not isinstance(prime, bool)
            and isinstance(base, int) and not isinstance(base, bool)
        ):
            raise InvalidParameterError("ElGamal needs a prime p and generator g.")
        if public_key is not None and not (isinstance(public_key, int) and not isinstance(public_key, bool)):
            raise InvalidParameterError("ElGamal public key h must be an integer.")
        return prime, base, public_key

    @staticmethod
    def _to_message(plaintext: str) -> int:
        """Parse the nonnegative decimal string message ``plaintext`` into an integer."""
        cleaned = plaintext.strip()
        if not cleaned or not cleaned.isdigit():
            raise InvalidParameterError(
                f"ElGamal message must be a non-negative integer, got {plaintext!r}"
            )
        return int(cleaned)


# The instance the registry imports.
elgamal = ElGamal()
