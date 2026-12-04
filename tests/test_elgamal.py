"""
Unit tests for the ElGamal cipher.

ElGamal encrypts with the recipient's public key and decrypts with the matching
private key over the multiplicative group Z_p*. These tests cover the round trip
(encrypt -> decrypt recovers the message), keypair generation correctness (the
public key equals g^x mod p), the message mapping m = M mod p, the ephemeral key
property (the same message encrypts differently), public key only encryption,
Config validation, and the can_crack / crack contract.
"""

import unittest

from src.cipher_toolkit import elgamal
from src.cipher_toolkit.ciphers import InvalidParameterError
from src.cipher_toolkit.elgamal import ElGamal, ElGamalConfig, generate_keypair
from src.cipher_toolkit.register import register_all
from src.cipher_toolkit.cryptomath import is_prime, primitive_root


def _fresh_keypair(bit_size: int = 16) -> tuple[ElGamalConfig, dict[str, int]]:
    """Generate a keypair and return ``(config, key_components)``."""
    register_all()
    p, g, h, x = generate_keypair(bit_size)
    config = ElGamalConfig(p=p, g=g, h=h, x=x)
    components = {"p": p, "g": g, "h": h, "x": x}
    return config, components


class ElGamalKeyPairTests(unittest.TestCase):
    def test_generate_keypair_h_equals_g_x_mod_p(self):
        for bit_size in (16, 32):
            with self.subTest(bit_size=bit_size):
                p, g, h, x = generate_keypair(bit_size)
                # The public key is h = g^x mod p.
                self.assertEqual(pow(g, x, p), h)
                # p is prime and g is a primitive root of p.
                self.assertTrue(is_prime(p))
                self.assertTrue(primitive_root(g, p))
                # x is a genuine private exponent in the group.
                self.assertTrue(1 <= x < p - 1)

    def test_generate_keypair_rejects_small_bit_size(self):
        with self.assertRaises(ValueError):
            generate_keypair(1)

    def test_generate_keypair_rejects_non_integer(self):
        for bad in ("16", 16.0, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    generate_keypair(bad)


class ElGamalRoundTripTests(unittest.TestCase):
    def test_encrypt_decrypt_recovers_message(self):
        config, components = _fresh_keypair()
        p = components["p"]
        # Messages smaller than p decrypt back to themselves.
        for message in ("0", "1", "12345", str(p - 1)):
            with self.subTest(message=message):
                ciphertext = elgamal.elgamal.encrypt(message, config)
                self.assertEqual(elgamal.elgamal.decrypt(ciphertext, config), message)

    def test_round_trip_across_key_sizes(self):
        for bit_size in (16, 32):
            with self.subTest(bit_size=bit_size):
                config, _ = _fresh_keypair(bit_size)
                ciphertext = elgamal.elgamal.encrypt("42", config)
                self.assertEqual(elgamal.elgamal.decrypt(ciphertext, config), "42")

    def test_encrypt_outputs_tuple_format(self):
        config, _ = _fresh_keypair()
        ciphertext = elgamal.elgamal.encrypt("42", config)
        self.assertRegex(ciphertext, r"^\(\d+, \d+\)$")

    def test_decrypt_accepts_tuple_with_optional_whitespace(self):
        config, _ = _fresh_keypair()
        ciphertext = elgamal.elgamal.encrypt("42", config)
        c1, c2 = ciphertext[1:-1].split(", ")
        for variant in (f"({c1}, {c2})", f"({c1},{c2})", f"  ( {c1} , {c2} )  "):
            with self.subTest(variant=variant):
                self.assertEqual(elgamal.elgamal.decrypt(variant, config), "42")

    def test_decrypt_rejects_malformed_ciphertext(self):
        config, _ = _fresh_keypair()
        for bad in ("c1=2,c2=3", "2, 3", "(2)", "(2, 3, 4)", "(a, b)", "(2, 3", "2, 3)"):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidParameterError):
                    elgamal.elgamal.decrypt(bad, config)

    def test_round_trip_requires_private_key_for_decrypt(self):
        p, g, h, _x = generate_keypair(16)
        # A public key only config cannot decrypt.
        public_only = ElGamalConfig(p=p, g=g, h=h)
        ciphertext = elgamal.elgamal.encrypt("7", public_only)
        with self.assertRaises(Exception):
            elgamal.elgamal.decrypt(ciphertext, public_only)


class ElGamalMessageMappingTests(unittest.TestCase):
    def test_message_reduced_mod_p(self):
        p, g, h, x = generate_keypair(16)
        config = ElGamalConfig(p=p, g=g, h=h, x=x)
        # A message larger than p maps to m = M mod p and decrypts to that residue.
        message = p + 5
        ciphertext = elgamal.elgamal.encrypt(str(message), config)
        self.assertEqual(elgamal.elgamal.decrypt(ciphertext, config), str(message % p))

    def test_message_zero_maps_to_zero(self):
        config, _ = _fresh_keypair()
        ciphertext = elgamal.elgamal.encrypt("0", config)
        self.assertEqual(elgamal.elgamal.decrypt(ciphertext, config), "0")


class ElGamalEphemeralKeyTests(unittest.TestCase):
    def test_same_message_encrypts_differently(self):
        p, g, h, x = generate_keypair(16)
        public_only = ElGamalConfig(p=p, g=g, h=h)
        # With the same public key, two encryptions of the same message must
        # differ because each uses a fresh ephemeral exponent.
        first = elgamal.elgamal.encrypt("12345", public_only)
        second = elgamal.elgamal.encrypt("12345", public_only)
        self.assertNotEqual(first, second)
        # Both still decrypt back to the same message.
        public = ElGamalConfig(p=p, g=g, h=h, x=x)
        self.assertEqual(elgamal.elgamal.decrypt(first, public), "12345")
        self.assertEqual(elgamal.elgamal.decrypt(second, public), "12345")

    def test_encrypt_requires_public_key(self):
        p, g, _h, _x = generate_keypair(16)
        # A private key only config cannot encrypt.
        private_only = ElGamalConfig(p=p, g=g, x=5)
        with self.assertRaises(Exception):
            elgamal.elgamal.encrypt("5", private_only)


class ElGamalConfigTests(unittest.TestCase):
    def test_public_only_config(self):
        # A config can carry just the public key (p, g, h); x is optional.
        p, g, h, _x = generate_keypair(16)
        config = ElGamalConfig(p=p, g=g, h=h)
        self.assertEqual(config["p"], p)
        self.assertEqual(config["g"], g)
        self.assertEqual(config["h"], h)
        self.assertIsNone(config["x"])

    def test_config_accepts_dict(self):
        config = ElGamalConfig({"p": 11, "g": 2, "h": 4})
        self.assertEqual(config["p"], 11)
        self.assertEqual(config["g"], 2)
        self.assertEqual(config["h"], 4)

    def test_config_rejects_non_prime_p(self):
        with self.assertRaises(Exception):
            ElGamalConfig(p=10, g=2, h=1)

    def test_config_rejects_generator_not_primitive_root(self):
        # 4 is not a primitive root mod 11 (it generates only {1, 4, 5, 9, 3, 1, ...}).
        with self.assertRaises(Exception):
            ElGamalConfig(p=11, g=4, h=1)

    def test_config_rejects_private_key_out_of_range(self):
        with self.assertRaises(Exception):
            ElGamalConfig(p=11, g=2, h=4, x=11)

    def test_config_rejects_non_integer_values(self):
        for bad_p in ("11", 11.0, None):
            with self.subTest(bad_p=bad_p):
                with self.assertRaises(Exception):
                    ElGamalConfig(p=bad_p, g=2, h=1)


class ElGamalContractTests(unittest.TestCase):
    def test_can_crack_is_false(self):
        self.assertFalse(elgamal.elgamal.can_crack())

    def test_crack_raises(self):
        with self.assertRaises(Exception):
            elgamal.elgamal.crack("(2, 3)")

    def test_message_must_be_non_negative_integer(self):
        config, _ = _fresh_keypair()
        for bad in ("-5", "abc", "12 34", "", "1.5"):
            with self.subTest(bad=bad):
                with self.assertRaises(Exception):
                    elgamal.elgamal.encrypt(bad, config)


if __name__ == "__main__":
    unittest.main()
