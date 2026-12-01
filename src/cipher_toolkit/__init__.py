"""A toolkit for encrypting, decrypting, and cracking classic ciphers.

It's a bunch of cipher modules that each follow the same basic interface,
plus a CLI to interact with them.
"""

from __future__ import annotations

from .cli import main
from .cryptomath import (
    is_prime,
    is_prime_fermat,
    is_prime_miller_rabin,
    is_prime_trial,
)

__all__ = [
    "main",
    "is_prime",
    "is_prime_fermat",
    "is_prime_miller_rabin",
    "is_prime_trial",
]
