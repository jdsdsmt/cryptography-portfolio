"""
Diffie-Hellman key exchange over Z_p*.

Lets two people (Alice and Bob) agree on a shared secret over a public
channel without ever sending their private keys:

1. Pick a prime ``p >= 5`` and a primitive root ``g`` mod ``p``.
2. Alice picks a secret number ``a`` and sends ``A = g^a mod p``.
   Bob picks a secret number ``b`` and sends ``B = g^b mod p``.
3. Alice computes ``S = B^a mod p`` and Bob computes ``S = A^b mod p``.
   Both get the same number ``S = g^(ab) mod p``.
4. Pass ``S`` through SHA-256 (``derive_key``) to turn it into key bytes.

Anyone watching only sees ``p``, ``g``, ``A``, and ``B``. Finding ``a`` from
``g^a mod p`` is the discrete log problem, which ``discrete_log_bsgs`` can
solve in O(sqrt(p)) steps for small primes (capped at 40 bits) but gets too
slow for large primes.

Example:
    >>> params = DHParameters(23, 5)
    >>> alice = generate_keypair(params, private_key=6)
    >>> bob = generate_keypair(params, private_key=15)
    >>> (alice.public_key, bob.public_key)
    (8, 19)
    >>> s_alice = compute_shared_secret(params, alice.private_key, bob.public_key)
    >>> s_bob = compute_shared_secret(params, bob.private_key, alice.public_key)
    >>> s_alice == s_bob == 2
    True
    >>> derive_key_hex(s_alice, key_bytes=16)
    'dbc1b4c900ffe48d575b5da5c6380401'
    >>> discrete_log_bsgs(5, 8, 23)
    6
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from math import isqrt

from .cryptomath import find_mod_inverse, is_prime, primitive_root, random_prime, smallest_primitive_root
from .sha256 import sha256_bytes

__all__ = [
    "DHKeyPair",
    "DHParameters",
    "compute_shared_secret",
    "derive_key",
    "derive_key_hex",
    "discrete_log_bsgs",
    "generate_keypair",
    "generate_parameters",
]


def _require_int(value: object, name: str) -> int:
    """Check that ``value`` is an int (not a bool)."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")  # noqa: TRY004
    return value


@dataclass(frozen=True)
class DHParameters:
    """Public parameters ``(p, g)`` for Diffie-Hellman mod ``p``."""

    p: int
    g: int

    def __post_init__(self) -> None:
        p = _require_int(self.p, "Modulus p")
        g = _require_int(self.g, "Generator g")
        if p < 5 or not is_prime(p):
            raise ValueError(f"Modulus p must be a prime >= 5, got {p!r}")
        if not (2 <= g < p) or not primitive_root(g, p):
            raise ValueError(f"Generator g must be a primitive root mod p={p}, got {g!r}")


def generate_parameters(bit_size: int, *, safe: bool = False) -> DHParameters:
    """Pick a random prime ``p`` of ``bit_size`` bits and a primitive root ``g``."""
    bits = _require_int(bit_size, "bit_size")
    min_bits = 4 if safe else 3
    if bits < min_bits:
        raise ValueError(f"bit_size must be at least {min_bits}, got {bits}")

    if safe:
        # Safe prime p = 2q + 1 makes the subgroup structure clean.
        while True:
            q = random_prime(bits - 1)
            p = 2 * q + 1
            if p.bit_length() == bits and is_prime(p):
                break
    else:
        p = random_prime(bits)

    g = smallest_primitive_root(p)
    return DHParameters(p=p, g=g)


def _require_parameters(params: object) -> DHParameters:
    """Check that ``params`` is a ``DHParameters`` object."""
    if not isinstance(params, DHParameters):
        raise ValueError(f"parameters must be a DHParameters instance, got {params!r}")  # noqa: TRY004
    return params


def _validate_private_key(private_key: object, p: int) -> int:
    """Check that private key ``x`` is in ``[2, p - 2]`` and not ``(p - 1) // 2``."""
    x = _require_int(private_key, "private_key")
    if not (2 <= x <= p - 2) or x == (p - 1) // 2:
        raise ValueError(f"private_key must satisfy 2 <= x <= {p - 2} and x != {(p - 1) // 2}, got {x}")
    return x


@dataclass(frozen=True)
class DHKeyPair:
    """Holds a Diffie-Hellman private/public keypair along with ``(p, g)``."""

    parameters: DHParameters
    private_key: int
    public_key: int


def generate_keypair(params: DHParameters, private_key: int | None = None) -> DHKeyPair:
    """Generate a Diffie-Hellman keypair for ``params``."""
    validated_params = _require_parameters(params)
    p = validated_params.p
    if private_key is None:
        while True:
            x = 2 + secrets.randbelow(p - 3)
            if x != (p - 1) // 2:
                break
    else:
        x = _validate_private_key(private_key, p)

    y = pow(validated_params.g, x, p)
    return DHKeyPair(parameters=validated_params, private_key=x, public_key=y)


def _validate_peer_public_key(peer_public_key: object, p: int) -> int:
    """Check that the other party's public key ``y`` is in ``[2, p - 2]`` (skipping 1 and p - 1)."""
    y = _require_int(peer_public_key, "peer_public_key")
    if not (2 <= y <= p - 2):
        raise ValueError(f"peer_public_key must satisfy 2 <= y <= {p - 2}, got {y}")
    return y


def compute_shared_secret(params: DHParameters, private_key: int, peer_public_key: int) -> int:
    """Compute the shared secret ``peer_public_key**private_key mod p``."""
    validated_params = _require_parameters(params)
    p = validated_params.p
    x = _validate_private_key(private_key, p)
    y = _validate_peer_public_key(peer_public_key, p)
    return pow(y, x, p)


def derive_key(shared_secret: int, key_bytes: int = 32) -> bytes:
    """Turn ``shared_secret`` into ``key_bytes`` (1..32) of key bytes using SHA-256."""
    secret = _require_int(shared_secret, "shared_secret")
    if secret < 0:
        raise ValueError(f"shared_secret must be non-negative, got {secret}")
    length = _require_int(key_bytes, "key_bytes")
    if not (1 <= length <= 32):
        raise ValueError(f"key_bytes must be in 1..32, got {length}")

    byte_length = max(1, (secret.bit_length() + 7) // 8)
    digest = sha256_bytes(secret.to_bytes(byte_length, "big"))
    return digest[:length]


def derive_key_hex(shared_secret: int, key_bytes: int = 32) -> str:
    """Same as ``derive_key``, just returned as a lowercase hex string."""
    return derive_key(shared_secret, key_bytes=key_bytes).hex()


_MAX_BSGS_BITS = 40


def discrete_log_bsgs(g: int, target: int, p: int) -> int:
    """
    Solve ``g^x = target (mod p)`` in O(sqrt(p)) steps using Baby-Step Giant-Step.

    Meant for ``p`` to be 40 bits or less.
    """
    p_val = _require_int(p, "Modulus p")
    if p_val.bit_length() > _MAX_BSGS_BITS:
        raise ValueError(f"discrete_log_bsgs is capped at {_MAX_BSGS_BITS}-bit primes, got {p_val.bit_length()} bits")
    params = DHParameters(p_val, g)
    h_val = _require_int(target, "target")
    if not (1 <= h_val < params.p):
        raise ValueError(f"target must satisfy 1 <= target < {params.p}, got {h_val}")

    # Write x = i*m + j with m = ceil(sqrt(p - 1)), so g^x == target becomes
    # g^j == target * (g^-m)^i (mod p).
    order = params.p - 1
    m = isqrt(order) + 1

    # Baby steps: store g^j mod p -> j for 0 <= j < m.
    baby_steps: dict[int, int] = {}
    current = 1
    for j in range(m):
        baby_steps.setdefault(current, j)
        current = (current * params.g) % params.p

    # Giant steps: multiply target by g^(-m) each step until we hit a baby step value.
    factor = pow(find_mod_inverse(params.g, params.p), m, params.p)
    gamma = h_val
    for i in range(m + 1):
        if gamma in baby_steps:
            return i * m + baby_steps[gamma]
        gamma = (gamma * factor) % params.p

    raise ValueError(f"No discrete logarithm found for target={h_val} base {params.g} mod {params.p}")
