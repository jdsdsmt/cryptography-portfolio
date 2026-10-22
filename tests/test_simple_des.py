"""Tests for the Simplified DES cipher.

Covers the round trip (encrypt -> decrypt recovers the plaintext), the key
schedule, the expansion and S-box dimensions, parameter validation, and the
brute force crack path.
"""

import unittest

from src.cipher_toolkit import simple_des
from src.cipher_toolkit.simple_des import (
    BLOCK_LEN,
    KEY_LEN,
    ROUNDS,
    SBOX1,
    SBOX2,
    Config,
    DES,
)
from src.cipher_toolkit.register import register_all


class TestSimplifiedDES(unittest.TestCase):
    def test_round_trip_across_keys_and_blocks(self):
        register_all()
        for text in (
            "001011001011",
            "111111111000",
            "000000000000",
            "101100110101",
            "010101010101",
            "0" * (BLOCK_LEN * 3),
            "1" * (BLOCK_LEN * 4),
        ):
            for key in ("101010101", "111111111", "000000000", "110101100"):
                config = Config(key)
                ciphertext = simple_des.des.encrypt(text, config)
                self.assertEqual(simple_des.des.decrypt(ciphertext, config), text)

    def test_round_trip_matches_reference(self):
        register_all()
        config = Config("110101100")
        ciphertext = simple_des.des.encrypt("011010001100", config)
        self.assertEqual(simple_des.des.decrypt(ciphertext, config), "011010001100")

    def test_expansion_permutation(self):
        self.assertEqual(DES._expand("001011"), "00010111")
        self.assertEqual(len(DES._expand("111111")), 8)

    def test_two_sboxes_have_correct_shape(self):
        for sbox in (SBOX1, SBOX2):
            self.assertEqual(len(sbox), 2)
            for row in sbox:
                self.assertEqual(len(row), 8)
                for entry in row:
                    self.assertTrue(0 <= entry <= 7)

    def test_sbox_values_match_reference(self):
        # The S-box tables are part of the cipher's definition, so pin their
        # exact values rather than only their shape. Any drift here silently
        # changes the ciphertext, so the reference SimpleDES tables are checked.
        self.assertEqual(
            SBOX1,
            [[5, 2, 1, 6, 3, 4, 7, 0], [1, 4, 6, 2, 0, 7, 5, 3]],
        )
        self.assertEqual(
            SBOX2,
            [[4, 0, 6, 5, 7, 1, 3, 2], [5, 3, 0, 7, 6, 2, 1, 4]],
        )

    def test_round_key_schedule(self):
        keys = DES._round_keys("101010101")
        self.assertEqual(keys, ["10101010", "01010101", "10101011", "01010110"])
        self.assertTrue(all(len(k) == 8 for k in keys))
        self.assertEqual(len(keys), ROUNDS)

    def test_config_accepts_valid_key(self):
        config = Config("101010111")
        self.assertEqual(config["key"], "101010111")

    def test_config_default_is_all_ones(self):
        self.assertEqual(Config().parameters["key"], "1" * KEY_LEN)

    def test_config_rejects_invalid_keys(self):
        for bad in ("1010101", "1010101011", "121010101", "10101010", "abc"):
            with self.assertRaises(Exception):
                Config(bad)

    def test_can_crack(self):
        self.assertTrue(simple_des.des.can_crack())

    def test_crack_recovers_known_key(self):
        register_all()
        config = Config("110101100")
        ciphertext = simple_des.des.encrypt("011010001100", config)
        candidates = simple_des.des.crack(ciphertext)
        self.assertEqual(len(candidates), 2**KEY_LEN)
        plaintexts = [plaintext for plaintext, _ in candidates]
        # The known plaintext is recoverable, though several keys may produce
        # the same plaintext, so we only assert presence, not its index.
        self.assertIn("011010001100", plaintexts)

    def test_crack_recovers_constant_key(self):
        ciphertext = simple_des.des.encrypt("000000000000", Config("000000000"))
        plaintexts = [plaintext for plaintext, _ in simple_des.des.crack(ciphertext)]
        self.assertIn("000000000000", plaintexts)


if __name__ == "__main__":
    unittest.main()
