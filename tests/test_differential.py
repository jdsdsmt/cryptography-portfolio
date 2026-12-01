"""Tests for the differential cryptanalysis of Simplified DES.

These tests cover the three round differential attack in ``differential.py``.
The attack recovers the last round key (``round_key(master, 3)``) by taking
pairs of plaintexts with the same right half, finding the S-box input and output
XOR for both S-box halves, listing matching key nibbles from the DDT, and
intersecting across pairs until each half of the key is narrowed down. The 9th
master key bit is then found by checking known plaintext/ciphertext pairs.
"""

import unittest

from src.cipher_toolkit.differential import (
    build_key_candidates,
    encrypt_block,
    generate_pairs,
    recover_last_round_key,
    recover_master_key,
    round_key,
    ddt,
)
from src.cipher_toolkit.simple_des import DES, SBOX1, SBOX2


class TestRoundKeyWindowing(unittest.TestCase):
    def test_round_key_starts_at_bit_index(self):
        # Round key Ki begins at bit i of the nine bit master key and wraps.
        self.assertEqual(round_key(int("101010101", 2), 0), "10101010")
        self.assertEqual(round_key(int("101010101", 2), 1), "01010101")
        self.assertEqual(round_key(int("101010101", 2), 3), "01010110")

    def test_windowing_matches_cipher(self):
        # The module's windowing must agree with the cipher's round keys.
        for key in ("101010101", "111111111", "000000000", "110101100"):
            master = int(key, 2)
            for index in range(4):
                self.assertEqual(round_key(master, index), DES._round_keys(key)[index])


class TestBuildKeyCandidates(unittest.TestCase):
    def test_candidates_match_ddt_definition(self):
        # The candidate set is exactly the set of inputs v whose S-box output
        # XOR equals doh; key_nibble is E(L4)_half XOR v, so every candidate
        # must satisfy the S-box difference, and the true nibble is one of them.
        from src.cipher_toolkit.differential import _sbox_delta
        for table, half in ((SBOX1, "left"), (SBOX2, "right")):
            for eval_half in range(16):
                for delta in range(16):
                    for doh in range(8):
                        matches = [v for v in range(16)
                                   if _sbox_delta(table, v, delta) == doh]
                        candidates = build_key_candidates(table, eval_half,
                                                          delta, doh)
                        self.assertEqual(candidates,
                                         {eval_half ^ v for v in matches})


class TestRecoverLastRoundKey(unittest.TestCase):
    def test_recovers_last_round_key(self):
        # For every sample key the DDT convergence recovers round_key(master, 3),
        # the eight bit key the book's method pins down.
        for key in ("111111111", "000000000", "101101011", "110101100",
                    "100001001", "011000111"):
            round_keys = DES._round_keys(key)
            plaintexts = generate_pairs(0, 64)
            recovered = recover_last_round_key(plaintexts, round_keys)
            self.assertIsNotNone(recovered)
            self.assertEqual(recovered, int(round_key(int(key, 2), 3), 2))


class TestRecoverMasterKey(unittest.TestCase):
    def test_master_key_recovered(self):
        # Recovered round keys, combined with a few known plaintexts, pin down
        # the full nine bit master key.
        for key in ("111111111", "000000000", "101101011", "110101100",
                    "100001001", "011000111"):
            round_keys = DES._round_keys(key)
            plaintexts = generate_pairs(0, 64)
            recovered_key = recover_last_round_key(plaintexts, round_keys)
            known_pairs = [(p, encrypt_block(p, round_keys))
                           for p in (1, 123, 4095, 2024)]
            recovered = recover_master_key(recovered_key, known_pairs)
            self.assertIn(int(key, 2), recovered)


class TestDDT(unittest.TestCase):
    def test_ddt_rows_sum_to_sixteen(self):
        # Each row enumerates all 16 inputs once, so every row sums to 16.
        from src.cipher_toolkit.simple_des import SBOX1, SBOX2
        for table in (SBOX1, SBOX2):
            for row in ddt(table):
                self.assertEqual(sum(row), 16)


if __name__ == "__main__":
    unittest.main()
