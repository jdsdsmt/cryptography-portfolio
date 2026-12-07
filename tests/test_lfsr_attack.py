"""
Unit tests for the LFSR known plaintext attack.

An LFSR stream cipher generates a keystream bit by bit from a linear recurrence
over GF(2). If an attacker obtains at least ``2m`` consecutive keystream bits
(by XORing known plaintext with the corresponding ciphertext) for an LFSR of
register length ``m``, Gaussian elimination over GF(2) recovers the tap
coefficients and initial state, allowing the entire rest of the ciphertext to
be decrypted.
"""

import unittest

from src.cipher_toolkit.lfsr_attack import (
    LFSRAttackResult,
    attack_lfsr,
    recover_keystream,
    recover_lfsr_parameters,
    solve_gf2,
)
from src.cipher_toolkit.otp import lfsr_bits, xor_bits


class SolveGF2Tests(unittest.TestCase):
    def test_unique_square_system(self):
        # 4x4 system matching LFSR seed "1001" with taps (1, 2) -> c = [1, 1, 0, 0].
        matrix = [
            [1, 0, 0, 1],
            [0, 0, 1, 1],
            [0, 1, 1, 0],
            [1, 1, 0, 1],
        ]
        rhs = [1, 0, 1, 0]
        self.assertEqual(solve_gf2(matrix, rhs), [1, 1, 0, 0])

    def test_overdetermined_consistent_system(self):
        # Extra consistent rows must not break Gaussian elimination.
        matrix = [
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 0],
            [1, 0, 0],
        ]
        rhs = [1, 0, 1, 1]
        self.assertEqual(solve_gf2(matrix, rhs), [1, 0, 0])

    def test_inconsistent_system_raises(self):
        matrix = [
            [1, 0],
            [1, 0],
        ]
        rhs = [0, 1]
        with self.assertRaises(ValueError):
            solve_gf2(matrix, rhs)

    def test_underdetermined_system_raises(self):
        matrix = [
            [1, 1],
            [0, 0],
        ]
        rhs = [1, 0]
        with self.assertRaises(ValueError):
            solve_gf2(matrix, rhs)

    def test_invalid_dimensions_raise(self):
        with self.assertRaises(ValueError):
            solve_gf2([], [])
        with self.assertRaises(ValueError):
            solve_gf2([[1, 0], [0]], [1, 0])
        with self.assertRaises(ValueError):
            solve_gf2([[1, 0], [0, 1]], [1])


class RecoverKeystreamTests(unittest.TestCase):
    def test_recovers_xor_of_plaintext_and_ciphertext(self):
        known_plain = "10110010"
        keystream = "11001010"
        known_cipher = xor_bits(known_plain, keystream)
        self.assertEqual(recover_keystream(known_plain, known_cipher), keystream)

    def test_rejects_mismatched_lengths_or_non_binary(self):
        with self.assertRaises(ValueError):
            recover_keystream("1010", "101")
        with self.assertRaises(ValueError):
            recover_keystream("", "")
        with self.assertRaises(ValueError):
            recover_keystream("1020", "1010")


class RecoverLFSRParametersTests(unittest.TestCase):
    def test_recover_with_known_degree_exact_2m_bits(self):
        cases = [
            ("101", (1, 3)),
            ("1001", (1, 2)),
            ("10110", (1, 3)),
            ("110010", (1, 6)),
            ("10110101", (1, 2, 3, 7)),
        ]
        for seed, taps in cases:
            m = len(seed)
            with self.subTest(seed=seed, taps=taps):
                ks = lfsr_bits(seed, taps, 2 * m)
                rec_seed, rec_taps = recover_lfsr_parameters(ks, degree=m)
                self.assertEqual(rec_seed, seed)
                self.assertEqual(rec_taps, taps)
                self.assertEqual(lfsr_bits(rec_seed, rec_taps, 32), lfsr_bits(seed, taps, 32))

    def test_recover_with_auto_degree(self):
        cases = [
            ("1001", (1, 2), 16),
            ("10110", (1, 3), 20),
            ("110101", (1, 2), 24),
            ("10110101", (1, 3, 4, 5), 24),
        ]
        for seed, taps, length in cases:
            with self.subTest(seed=seed, taps=taps):
                ks = lfsr_bits(seed, taps, length)
                rec_seed, rec_taps = recover_lfsr_parameters(ks)
                self.assertEqual(len(rec_seed), len(seed))
                self.assertEqual(rec_seed, seed)
                self.assertEqual(rec_taps, taps)
                self.assertEqual(lfsr_bits(rec_seed, rec_taps, 40), lfsr_bits(seed, taps, 40))

    def test_recover_auto_degree_finds_minimal_equivalent_lfsr(self):
        # seed="10110", taps=(2, 5) produces the same bit stream as the minimal
        # 4 bit LFSR seed="1011", taps=(1, 4).
        ks = lfsr_bits("10110", (2, 5), 20)
        rec_seed, rec_taps = recover_lfsr_parameters(ks)
        self.assertEqual(rec_seed, "1011")
        self.assertEqual(rec_taps, (1, 4))
        self.assertEqual(lfsr_bits(rec_seed, rec_taps, 40), lfsr_bits("10110", (2, 5), 40))

    def test_recover_rejects_invalid_inputs_or_too_short_keystream(self):
        ks = lfsr_bits("1001", (1, 2), 7)
        with self.assertRaises(ValueError):
            recover_lfsr_parameters(ks, degree=4)
        with self.assertRaises(ValueError):
            recover_lfsr_parameters("00000000", degree=4)
        with self.assertRaises(ValueError):
            recover_lfsr_parameters("10101", degree=0)
        with self.assertRaises(ValueError):
            recover_lfsr_parameters("10101", degree=True)
        with self.assertRaises(ValueError):
            recover_lfsr_parameters("")
        with self.assertRaises(ValueError):
            recover_lfsr_parameters("10a01")


class AttackLFSRTests(unittest.TestCase):
    def test_known_plaintext_attack_decrypts_entire_ciphertext(self):
        seed = "10110"
        taps = (1, 3)
        full_plaintext = "1101001011100101001101011001110101011010"
        full_keystream = lfsr_bits(seed, taps, len(full_plaintext))
        ciphertext = xor_bits(full_plaintext, full_keystream)

        # Attacker only knows the first 2*m = 10 bits of plaintext.
        known_plaintext = full_plaintext[:10]
        result = attack_lfsr(known_plaintext, ciphertext)

        self.assertIsInstance(result, LFSRAttackResult)
        self.assertEqual(result.degree, 5)
        self.assertEqual(result.seed, seed)
        self.assertEqual(result.taps, taps)
        self.assertEqual(result.keystream, full_keystream)
        self.assertEqual(result.plaintext, full_plaintext)

    def test_known_plaintext_attack_with_explicit_degree(self):
        seed = "1001"
        taps = (1, 2)
        full_plaintext = "011010011110001010101100"
        full_keystream = lfsr_bits(seed, taps, len(full_plaintext))
        ciphertext = xor_bits(full_plaintext, full_keystream)

        result = attack_lfsr(full_plaintext[:8], ciphertext, degree=4)
        self.assertEqual(result.degree, 4)
        self.assertEqual(result.seed, seed)
        self.assertEqual(result.taps, taps)
        self.assertEqual(result.plaintext, full_plaintext)

    def test_attack_rejects_known_plaintext_longer_than_ciphertext(self):
        with self.assertRaises(ValueError):
            attack_lfsr("1010101010", "10101010")


if __name__ == "__main__":
    unittest.main()
