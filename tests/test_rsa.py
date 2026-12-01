"""
Unit tests for the RSA cipher.
"""

import unittest
from unittest.mock import patch

from src.cipher_toolkit import cli
from src.cipher_toolkit.ciphers import Cipher, CrackError, InvalidParameterError, registry
from src.cipher_toolkit.cryptomath import gcd
from src.cipher_toolkit.register import register_all
from src.cipher_toolkit.rsa import RSA, RSAConfig, generate_keypair, rsa


class RSAContractTests(unittest.TestCase):
    def test_rsa_satisfies_cipher_protocol(self):
        self.assertIsInstance(rsa, Cipher)
        self.assertIsInstance(rsa, RSA)

    def test_name_and_description(self):
        self.assertEqual(rsa.name, "RSA")
        self.assertIsInstance(rsa.description, str)
        self.assertTrue(rsa.description.strip())

    def test_can_crack_is_false(self):
        self.assertFalse(rsa.can_crack())

    def test_crack_raises_crack_error(self):
        with self.assertRaises(CrackError):
            rsa.crack("123")


class RSAConfigTests(unittest.TestCase):
    def test_public_only_config(self):
        config = RSAConfig(n=3233, e=17)
        self.assertEqual(config["n"], 3233)
        self.assertEqual(config["e"], 17)
        self.assertIsNone(config["d"])

    def test_private_only_config(self):
        config = RSAConfig(n=3233, d=2753)
        self.assertEqual(config["n"], 3233)
        self.assertIsNone(config["e"])
        self.assertEqual(config["d"], 2753)

    def test_full_config_and_from_keypair(self):
        config = RSAConfig(n=3233, e=17, d=2753)
        self.assertEqual(config["n"], 3233)
        self.assertEqual(config["e"], 17)
        self.assertEqual(config["d"], 2753)

        from_kp = RSAConfig.from_keypair(3233, 17, 2753)
        self.assertEqual(from_kp["n"], 3233)
        self.assertEqual(from_kp["e"], 17)
        self.assertEqual(from_kp["d"], 2753)

    def test_dict_initialization(self):
        config = RSAConfig({"n": 3233, "e": 17, "d": 2753})
        self.assertEqual(config["n"], 3233)
        self.assertEqual(config["e"], 17)
        self.assertEqual(config["d"], 2753)

    def test_rejects_non_integer_or_bool_parameters(self):
        for bad in ("3233", 3233.0, True, False, None):
            with self.subTest(field="n", bad=bad), self.assertRaises(InvalidParameterError):
                RSAConfig(n=bad, e=17)

        for bad in ("17", 17.0, True, False):
            with self.subTest(field="e", bad=bad), self.assertRaises(InvalidParameterError):
                RSAConfig(n=3233, e=bad)
            with self.subTest(field="d", bad=bad), self.assertRaises(InvalidParameterError):
                RSAConfig(n=3233, d=bad)

    def test_rejects_missing_both_exponents(self):
        with self.assertRaises(InvalidParameterError):
            RSAConfig(n=3233)

    def test_rejects_out_of_range_values(self):
        for bad_n in (-5, 0, 1):
            with self.subTest(n=bad_n), self.assertRaises(InvalidParameterError):
                RSAConfig(n=bad_n, e=17)

        for bad_e in (-1, 0, 1, 3233, 4000):
            with self.subTest(e=bad_e), self.assertRaises(InvalidParameterError):
                RSAConfig(n=3233, e=bad_e)

        for bad_d in (-1, 0, 3233, 4000):
            with self.subTest(d=bad_d), self.assertRaises(InvalidParameterError):
                RSAConfig(n=3233, d=bad_d)


class RSACoreCryptoTests(unittest.TestCase):
    # Textbook RSA vector: p=61, q=53 -> n=3233, phi(n)=3120, e=17, d=2753.
    N = 3233
    E = 17
    D = 2753

    def test_known_reference_vector_encrypt_and_decrypt(self):
        pub_config = RSAConfig(n=self.N, e=self.E)
        priv_config = RSAConfig(n=self.N, d=self.D)
        self.assertEqual(rsa.encrypt("65", pub_config), "2790")
        self.assertEqual(rsa.decrypt("2790", priv_config), "65")

    def test_boundary_messages_zero_and_one(self):
        config = RSAConfig(n=self.N, e=self.E, d=self.D)
        self.assertEqual(rsa.encrypt("0", config), "0")
        self.assertEqual(rsa.decrypt("0", config), "0")
        self.assertEqual(rsa.encrypt("1", config), "1")
        self.assertEqual(rsa.decrypt("1", config), "1")

    def test_public_only_config_cannot_decrypt(self):
        pub_config = RSAConfig(n=self.N, e=self.E)
        with self.assertRaises(InvalidParameterError):
            rsa.decrypt("2790", pub_config)

    def test_private_only_config_cannot_encrypt(self):
        priv_config = RSAConfig(n=self.N, d=self.D)
        with self.assertRaises(InvalidParameterError):
            rsa.encrypt("65", priv_config)


class RSAInputValidationTests(unittest.TestCase):
    N = 3233
    E = 17
    D = 2753

    def setUp(self):
        self.config = RSAConfig(n=self.N, e=self.E, d=self.D)

    def test_encrypt_rejects_malformed_and_negative_inputs(self):
        for bad in ("", "   ", "-1", "abc", "12.5"):
            with self.subTest(bad=bad), self.assertRaises(InvalidParameterError):
                rsa.encrypt(bad, self.config)

    def test_encrypt_rejects_out_of_range_inputs(self):
        for bad in (str(self.N), str(self.N + 10)):
            with self.subTest(bad=bad), self.assertRaises(InvalidParameterError):
                rsa.encrypt(bad, self.config)

    def test_decrypt_rejects_malformed_and_out_of_range_inputs(self):
        for bad in ("", "   ", "abc", "-1", str(self.N), str(self.N + 1)):
            with self.subTest(bad=bad), self.assertRaises(InvalidParameterError):
                rsa.decrypt(bad, self.config)

    def test_whitespace_around_decimal_strings_is_accepted(self):
        self.assertEqual(rsa.encrypt(" 65 ", self.config), "2790")
        self.assertEqual(rsa.decrypt(" 2790 ", self.config), "65")


class RSAKeyGenerationTests(unittest.TestCase):
    def test_rejects_invalid_bit_size(self):
        for bad in (-1, 0, 2, 3, "16", 16.0, True, False, None):
            with self.subTest(bit_size=bad), self.assertRaises(ValueError):
                generate_keypair(bad)

    def test_rejects_invalid_public_exponent_e(self):
        for bad_e in (-3, 0, 1, 2, 4, 65536, "17", 17.0, True, False, None):
            with self.subTest(e=bad_e), self.assertRaises(ValueError):
                generate_keypair(16, e=bad_e)

    def test_rejects_bit_size_too_small_for_requested_e(self):
        # For 8 bit primes, phi(n) < 256 * 256 = 65536 < 65537.
        with self.assertRaises(ValueError):
            generate_keypair(8, e=65537)

    def test_generated_keypair_properties_and_round_trip(self):
        cases = [(8, 17), (16, 65537), (32, 65537)]
        for bit_size, e in cases:
            with self.subTest(bit_size=bit_size, e=e):
                n, pub_e, d = generate_keypair(bit_size, e=e)
                self.assertEqual(pub_e, e)
                self.assertGreater(n, 2)
                self.assertTrue(1 < pub_e < n)
                self.assertTrue(1 <= d < n)
                for m in (0, 1, 2, 42, n - 1):
                    c = pow(m, pub_e, n)
                    self.assertEqual(pow(c, d, n), m)

    def test_retries_until_distinct_primes_and_coprime_totient(self):
        # First pair: p == q == 11 (rejected, duplicate).
        # Second pair: p = 11, q = 19 -> phi = 10 * 18 = 180, gcd(3, 180) = 3 (rejected).
        # Third pair: p = 11, q = 23 -> phi = 10 * 22 = 220, gcd(3, 220) = 1 (accepted).
        with patch(
            "src.cipher_toolkit.rsa.random_prime",
            side_effect=[11, 11, 11, 19, 11, 23],
        ) as mock_rp:
            n, e, d = generate_keypair(5, e=3)
        self.assertEqual(mock_rp.call_count, 6)
        self.assertEqual(n, 11 * 23)
        self.assertEqual(e, 3)
        self.assertEqual(gcd(e, 10 * 22), 1)
        self.assertEqual((e * d) % (10 * 22), 1)


def _fresh_keypair(bit_size: int = 16, e: int = 65537) -> tuple[RSAConfig, RSAConfig, int]:
    """Generate a keypair and return ``(public_config, full_config, modulus)``."""
    n, pub_e, d = generate_keypair(bit_size, e=e)
    return RSAConfig(n=n, e=pub_e), RSAConfig.from_keypair(n, pub_e, d), n


class RSARoundTripTests(unittest.TestCase):
    def test_encrypt_decrypt_round_trip_across_key_sizes(self):
        for bit_size in (16, 24, 32):
            pub, full, n = _fresh_keypair(bit_size)
            for message in ("0", "1", "42", "12345", str(n - 1)):
                with self.subTest(bit_size=bit_size, message=message):
                    ciphertext = rsa.encrypt(message, pub)
                    self.assertEqual(rsa.decrypt(ciphertext, full), message)

    def test_different_keypairs_produce_different_ciphertexts(self):
        pub1, full1, n1 = _fresh_keypair(16)
        pub2, full2, n2 = _fresh_keypair(16)
        while n2 == n1:
            pub2, full2, n2 = _fresh_keypair(16)

        c1 = rsa.encrypt("12345", pub1)
        c2 = rsa.encrypt("12345", pub2)
        self.assertNotEqual(c1, c2)
        self.assertEqual(rsa.decrypt(c1, full1), "12345")
        self.assertEqual(rsa.decrypt(c2, full2), "12345")


class RSARegistryAndCLITests(unittest.TestCase):
    def test_register_all_registers_rsa(self):
        register_all()
        self.assertTrue(registry.has("RSA"))
        self.assertIs(registry.get("RSA"), rsa)

    def test_cli_run_rsa_encrypt_with_generated_key(self):
        with (
            patch.object(cli, "_prompt", side_effect=["", "65"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_rsa(rsa, "encrypt")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("Generated 16-bit", printed)
        self.assertIn("Encrypted result:", printed)

    def test_cli_run_rsa_encrypt_with_supplied_public_key(self):
        with (
            patch.object(cli, "_prompt", side_effect=["3233 17", "65"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_rsa(rsa, "encrypt")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("Encrypted result: 2790", printed)

    def test_cli_run_rsa_decrypt_with_supplied_full_and_private_keys(self):
        for key_input in ("3233 17 2753", "3233 2753"):
            with self.subTest(key_input=key_input):
                with (
                    patch.object(cli, "_prompt", side_effect=[key_input, "2790"]),
                    patch("builtins.print") as mock_print,
                ):
                    cli._run_rsa(rsa, "decrypt")

                printed = "\n".join(
                    " ".join(map(str, call.args)) for call in mock_print.call_args_list
                )
                self.assertIn("Decrypted result: 65", printed)

    def test_cli_run_rsa_handles_invalid_key_input(self):
        with (
            patch.object(cli, "_prompt", side_effect=["not_an_int"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_rsa(rsa, "encrypt")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("Please enter the key", printed)


if __name__ == "__main__":
    unittest.main()
