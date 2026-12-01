"""
Registers every cipher module into the shared ``registry``.

Import this module (or import anything from ``cipher_toolkit``) to ensure all
ciphers are available. To add a new cipher:

1. Create ``src/cipher_toolkit/<name>.py`` implementing the ``Cipher`` protocol.
2. Import it here and call ``registry.register(<instance>)``.
"""

from __future__ import annotations

from . import affine, aes, caesar, diophantine, elgamal, full_des, otp, rsa, simple_des, vigenere
from .ciphers import registry


def register_all() -> None:
    """Register every builtin cipher. Idempotent: safe to call repeatedly."""
    for cipher in (
        caesar.caesar,
        affine.affine,
        diophantine.diophantine,
        simple_des.des,
        full_des.des,
        aes.aes,
        vigenere.vigenere,
        otp.otp,
        elgamal.elgamal,
        rsa.rsa,
    ):
        if not registry.has(cipher.name):
            registry.register(cipher)


register_all()
