"""Tests for the full DES block cipher.

Covers the standard test vector from the specification, where the plaintext
``M = 0123456789ABCDEF`` and key ``K = 133457799BBCDFF1`` should produce
ciphertext ``C = 85E813540F0AB405``.
"""

import unittest

from src.cipher_toolkit import full_des
from src.cipher_toolkit.ciphers import InvalidParameterError, registry
from src.cipher_toolkit.full_des import Config, DES
from src.cipher_toolkit.register import register_all

# Reference values from the specification test.
PLAINTEXT_HEX = "0123456789ABCDEF"
KEY_HEX = "133457799BBCDFF1"
CIPHERTEXT_HEX = "85E813540F0AB405"


class TestFullDES(unittest.TestCase):
    def test_encrypt_matches_reference_vector(self):
        key = Config(KEY_HEX)
        ciphertext = full_des.des.encrypt(PLAINTEXT_HEX, key)
        self.assertEqual(ciphertext, CIPHERTEXT_HEX)

    def test_round_trip_matches_reference_vector(self):
        config = Config(KEY_HEX)
        ciphertext = full_des.des.encrypt(PLAINTEXT_HEX, config)
        self.assertEqual(full_des.des.decrypt(ciphertext, config), PLAINTEXT_HEX)

    def test_crack_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            full_des.des.crack(CIPHERTEXT_HEX)

    def test_registered_in_registry(self):
        # Full DES must appear alongside Simplified DES in the shared registry.
        register_all()
        self.assertTrue(registry.has("DES"))
        self.assertIs(registry.get("DES"), full_des.des)

    def test_invalid_plaintext_raises(self):
        # Nonhex or partial block inputs must raise InvalidParameterError cleanly.
        config = Config(KEY_HEX)
        for bad in ("", "ZZZZ", "01234567"):
            with self.assertRaises(InvalidParameterError):
                full_des.des.encrypt(bad, config)


if __name__ == "__main__":
    unittest.main()
