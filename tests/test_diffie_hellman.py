"""Unit tests for discrete log Diffie-Hellman key exchange over Z_p*."""

import unittest
from unittest.mock import patch

from cipher_toolkit import cli
from cipher_toolkit.cryptomath import is_prime, primitive_root
from cipher_toolkit.diffie_hellman import (
    DHKeyPair,
    DHParameters,
    compute_shared_secret,
    derive_key,
    derive_key_hex,
    discrete_log_bsgs,
    generate_keypair,
    generate_parameters,
)
from cipher_toolkit.sha256 import sha256_bytes


class DHParameterTests(unittest.TestCase):
    def test_valid_textbook_parameters(self):
        params = DHParameters(23, 5)
        self.assertEqual(params.p, 23)
        self.assertEqual(params.g, 5)

    def test_rejects_non_prime_or_too_small_p(self):
        for bad_p in (-23, 0, 1, 2, 3, 4, 15, 21, True, False, "23", 23.0, None):
            with self.subTest(bad_p=bad_p), self.assertRaises(ValueError):
                DHParameters(bad_p, 2)

    def test_rejects_non_primitive_root_generator(self):
        # Mod 23: 1 has order 1, 2 has order 11, 22 has order 2; none are primitive roots.
        for bad_g in (-5, 0, 1, 2, 22, 23, 28, True, False, "5", 5.0, None):
            with self.subTest(bad_g=bad_g), self.assertRaises(ValueError):
                DHParameters(23, bad_g)

    def test_generate_parameters_produces_valid_prime_and_generator(self):
        for bit_size in (4, 8, 16, 24):
            with self.subTest(bit_size=bit_size):
                params = generate_parameters(bit_size)
                self.assertEqual(params.p.bit_length(), bit_size)
                self.assertGreaterEqual(params.p, 5)
                self.assertTrue(is_prime(params.p))
                self.assertTrue(primitive_root(params.g, params.p))

    def test_generate_parameters_safe_prime_mode(self):
        for bit_size in (8, 16):
            with self.subTest(bit_size=bit_size):
                params = generate_parameters(bit_size, safe=True)
                self.assertEqual(params.p.bit_length(), bit_size)
                self.assertTrue(is_prime(params.p))
                self.assertTrue(is_prime((params.p - 1) // 2))
                self.assertTrue(primitive_root(params.g, params.p))

    def test_generate_parameters_rejects_invalid_bit_size(self):
        for bad_bits in (-1, 0, 1, 2, True, False, "16", 16.0, None):
            with self.subTest(bad_bits=bad_bits), self.assertRaises(ValueError):
                generate_parameters(bad_bits)
        with self.assertRaises(ValueError):
            generate_parameters(3, safe=True)


class DHKeyPairTests(unittest.TestCase):
    def test_generate_keypair_invariants(self):
        for params in (DHParameters(5, 2), DHParameters(23, 5), generate_parameters(16)):
            with self.subTest(p=params.p, g=params.g):
                kp = generate_keypair(params)
                self.assertIsInstance(kp, DHKeyPair)
                self.assertEqual(kp.parameters, params)
                self.assertGreaterEqual(kp.private_key, 2)
                self.assertLessEqual(kp.private_key, params.p - 2)
                self.assertNotEqual(kp.private_key, (params.p - 1) // 2)
                self.assertEqual(kp.public_key, pow(params.g, kp.private_key, params.p))
                self.assertGreaterEqual(kp.public_key, 2)
                self.assertLessEqual(kp.public_key, params.p - 2)

    def test_generate_keypair_is_non_constant(self):
        params = generate_parameters(24)
        private_keys = {generate_keypair(params).private_key for _ in range(10)}
        self.assertGreater(len(private_keys), 1)

    def test_generate_keypair_accepts_explicit_private_key(self):
        params = DHParameters(23, 5)
        kp = generate_keypair(params, private_key=6)
        self.assertEqual(kp.private_key, 6)
        self.assertEqual(kp.public_key, 8)

    def test_generate_keypair_rejects_invalid_private_key(self):
        params = DHParameters(23, 5)
        for bad_x in (-1, 0, 1, 11, 22, 23, True, False, "6", 6.0):
            with self.subTest(bad_x=bad_x), self.assertRaises(ValueError):
                generate_keypair(params, private_key=bad_x)

    def test_generate_keypair_rejects_invalid_parameters(self):
        for bad_params in (None, (23, 5), {"p": 23, "g": 5}):
            with self.subTest(bad_params=bad_params), self.assertRaises(ValueError):
                generate_keypair(bad_params)


class DHSharedSecretTests(unittest.TestCase):
    def test_textbook_worked_example(self):
        # Classic Diffie-Hellman example: p=23, g=5, a=6 -> A=8, b=15 -> B=19, S=2.
        params = DHParameters(23, 5)
        alice = generate_keypair(params, private_key=6)
        bob = generate_keypair(params, private_key=15)
        self.assertEqual(alice.public_key, 8)
        self.assertEqual(bob.public_key, 19)

        alice_secret = compute_shared_secret(params, alice.private_key, bob.public_key)
        bob_secret = compute_shared_secret(params, bob.private_key, alice.public_key)
        self.assertEqual(alice_secret, 2)
        self.assertEqual(bob_secret, 2)

    def test_shared_secret_symmetry_across_bit_sizes(self):
        for bit_size, safe in ((16, False), (24, False), (32, True)):
            with self.subTest(bit_size=bit_size, safe=safe):
                params = generate_parameters(bit_size, safe=safe)
                alice = generate_keypair(params)
                bob = generate_keypair(params)
                secret_a = compute_shared_secret(params, alice.private_key, bob.public_key)
                secret_b = compute_shared_secret(params, bob.private_key, alice.public_key)
                self.assertEqual(secret_a, secret_b)
                self.assertEqual(secret_a, pow(params.g, alice.private_key * bob.private_key, params.p))

    def test_third_party_does_not_get_alice_bob_secret(self):
        params = generate_parameters(32, safe=True)
        alice = generate_keypair(params)
        bob = generate_keypair(params)
        eve = generate_keypair(params)
        while eve.private_key in (alice.private_key, bob.private_key):
            eve = generate_keypair(params)

        shared = compute_shared_secret(params, alice.private_key, bob.public_key)
        eve_with_alice = compute_shared_secret(params, eve.private_key, alice.public_key)
        eve_with_bob = compute_shared_secret(params, eve.private_key, bob.public_key)
        self.assertNotEqual(shared, eve_with_alice)
        self.assertNotEqual(shared, eve_with_bob)


class DHValidationTests(unittest.TestCase):
    def test_rejects_degenerate_and_out_of_range_peer_public_keys(self):
        params = DHParameters(23, 5)
        for bad_y in (-1, 0, 1, 22, 23, 24, True, False, "8", 8.0, None):
            with self.subTest(bad_y=bad_y), self.assertRaises(ValueError):
                compute_shared_secret(params, 6, bad_y)

    def test_rejects_invalid_private_key_in_shared_secret(self):
        params = DHParameters(23, 5)
        for bad_x in (-1, 0, 1, 11, 22, 23, True, False, "6", 6.0, None):
            with self.subTest(bad_x=bad_x), self.assertRaises(ValueError):
                compute_shared_secret(params, bad_x, 19)

    def test_rejects_invalid_parameters_in_shared_secret(self):
        for bad_params in (None, (23, 5), {"p": 23, "g": 5}):
            with self.subTest(bad_params=bad_params), self.assertRaises(ValueError):
                compute_shared_secret(bad_params, 6, 19)


class DHKeyDerivationTests(unittest.TestCase):
    def test_alice_and_bob_derive_identical_keys(self):
        params = generate_parameters(24)
        alice = generate_keypair(params)
        bob = generate_keypair(params)
        s_alice = compute_shared_secret(params, alice.private_key, bob.public_key)
        s_bob = compute_shared_secret(params, bob.private_key, alice.public_key)

        key_alice = derive_key(s_alice)
        key_bob = derive_key(s_bob)
        self.assertEqual(key_alice, key_bob)
        self.assertEqual(len(key_alice), 32)
        self.assertEqual(derive_key_hex(s_alice), key_alice.hex())

    def test_canonical_big_endian_encoding_matches_sha256(self):
        cases = ((0, b"\x00"), (2, b"\x02"), (255, b"\xff"), (256, b"\x01\x00"))
        for secret, raw in cases:
            with self.subTest(secret=secret):
                expected = sha256_bytes(raw)
                self.assertEqual(derive_key(secret), expected)
                self.assertEqual(derive_key_hex(secret), expected.hex())

    def test_key_bytes_truncation(self):
        full = derive_key(2, key_bytes=32)
        for length in (1, 16, 24, 32):
            with self.subTest(length=length):
                derived = derive_key(2, key_bytes=length)
                self.assertEqual(derived, full[:length])
                self.assertEqual(derive_key_hex(2, key_bytes=length), full[:length].hex())

    def test_distinct_secrets_produce_distinct_keys(self):
        self.assertNotEqual(derive_key(2), derive_key(3))

    def test_rejects_invalid_secret_or_key_bytes(self):
        for bad_secret in (-1, True, False, "2", 2.0, None):
            with self.subTest(bad_secret=bad_secret):
                with self.assertRaises(ValueError):
                    derive_key(bad_secret)
                with self.assertRaises(ValueError):
                    derive_key_hex(bad_secret)
        for bad_len in (0, -1, 33, True, False, "16", None):
            with self.subTest(bad_len=bad_len), self.assertRaises(ValueError):
                derive_key(2, key_bytes=bad_len)


class DHCLITests(unittest.TestCase):
    def test_diffie_hellman_listed_in_math_tools(self):
        names = [name for name, _desc, _arity in cli._MATH_TOOLS]
        self.assertIn("diffie_hellman", names)

    def test_cli_generate_mode_outputs_shared_secret_and_key(self):
        with patch.object(cli, "_prompt", side_effect=["g", "16"]), patch("builtins.print") as mock_print:
            cli._run_math_tool("diffie_hellman")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("p =", printed)
        self.assertIn("g =", printed)
        self.assertIn("Shared secret S =", printed)
        self.assertIn("Derived key (SHA-256):", printed)

    def test_cli_manual_mode_textbook_vector(self):
        with patch.object(cli, "_prompt", side_effect=["m", "23 5 6 15"]), patch("builtins.print") as mock_print:
            cli._run_math_tool("diffie_hellman")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("A = 8", printed)
        self.assertIn("B = 19", printed)
        self.assertIn("Shared secret S = 2", printed)
        self.assertIn(derive_key_hex(2), printed)

    def test_cli_invalid_inputs_handled_gracefully(self):
        for prompts in (
            ["x"],
            ["g", "not-an-int"],
            ["g", "2"],
            ["m", "23 5 6"],
            ["m", "21 5 6 15"],
            ["m", "23 2 6 15"],
        ):
            with self.subTest(prompts=prompts):
                with patch.object(cli, "_prompt", side_effect=prompts), patch("builtins.print") as mock_print:
                    cli._run_math_tool("diffie_hellman")
                printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
                self.assertTrue(printed.strip())


class DHDiscreteLogAttackTests(unittest.TestCase):
    def test_bsgs_recovers_textbook_exponents_and_shared_secret(self):
        params = DHParameters(23, 5)
        self.assertEqual(discrete_log_bsgs(5, 1, 23), 0)
        a = discrete_log_bsgs(5, 8, 23)
        b = discrete_log_bsgs(5, 19, 23)
        self.assertEqual(a, 6)
        self.assertEqual(b, 15)
        self.assertEqual(compute_shared_secret(params, a, 19), 2)

    def test_bsgs_recovers_16_bit_private_key(self):
        params = generate_parameters(16)
        alice = generate_keypair(params)
        recovered = discrete_log_bsgs(params.g, alice.public_key, params.p)
        self.assertEqual(recovered, alice.private_key)
        self.assertEqual(pow(params.g, recovered, params.p), alice.public_key)

    def test_bsgs_rejects_invalid_inputs_and_oversized_modulus(self):
        for bad_target in (-1, 0, 23, 24, True, False, "8", None):
            with self.subTest(bad_target=bad_target), self.assertRaises(ValueError):
                discrete_log_bsgs(5, bad_target, 23)

        with self.assertRaises(ValueError):
            discrete_log_bsgs(2, 8, 23)  # 2 is not a primitive root mod 23

        large_prime = (1 << 40) + 15  # 41 bit integer (> 40 bit safety cap)
        with self.assertRaises(ValueError):
            discrete_log_bsgs(2, 3, large_prime)


if __name__ == "__main__":
    unittest.main()
