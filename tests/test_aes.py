"""Tests for the AES cipher.

Covers the round trip (encrypt -> decrypt recovers the plaintext), the AES-128
round key schedule, the S-box and inverse S-box round trip, the FIPS 197
reference vectors, the GF(2**8) multiplication table, parameter validation, and
the fact that AES is never brute forced.
"""

import unittest

from src.cipher_toolkit import aes
from src.cipher_toolkit.aes import (
    INV_SBOX,
    MULT,
    SBOX,
    BLOCK_LEN,
    ROUND_KEY_LEN,
    TOTAL_WORDS,
    N_WORDS,
    ROUNDS,
    Config,
    AES,
    _round_keys,
)
from src.cipher_toolkit.register import register_all


class TestAES(unittest.TestCase):
    def test_round_trip_across_keys_and_blocks(self):
        register_all()
        for data in (
            "000102030405060708090a0b0c0d0e0f",
            "303132333435363738393a3b3c3d3e3f",
            "404142434445464748494a4b4c4d4e4f",
            "00" * BLOCK_LEN,
            "ff" * BLOCK_LEN,
            "0102030405060708" * 2,
        ):
            for key in ("000102030405060708090a0b0c0d0e0f", "11111111111111111111111111111111"):
                config = Config(key)
                ciphertext = aes.aes.encrypt(data, config)
                self.assertEqual(aes.aes.decrypt(ciphertext, config), data)

    def test_fips_197_vectors(self):
        register_all()
        vectors = [
            (
                "000102030405060708090a0b0c0d0e0f",
                "000102030405060708090a0b0c0d0e0f",
                "0a940bb5416ef045f1c39458c653ea5a",
            ),
            (
                "00112233445566778899aabbccddeeff",
                "000102030405060708090a0b0c0d0e0f",
                "69c4e0d86a7b0430d8cdb78070b4c55a",
            ),
            (
                "0123456789abcdef0123456789abcdef",
                "0123456789abcdef0123456789abcdef",
                "a1ee5608b33af05470858608d1de080f",
            ),
            (
                "00112233445566778899aabbccddeeff",
                "0123456789abcdef0123456789abcdef",
                "c0ea267917f34bf3616e3a50d8c3c507",
            ),
        ]
        for data, key, expected in vectors:
            config = Config(key)
            self.assertEqual(aes.aes.encrypt(data, config), expected)

    def test_fips_197_decryption_vector(self):
        register_all()
        config = Config("000102030405060708090a0b0c0d0e0f")
        self.assertEqual(
            aes.aes.decrypt("69c4e0d86a7b0430d8cdb78070b4c55a", config), "00112233445566778899aabbccddeeff"
        )


class TestAESRoundKeys(unittest.TestCase):
    def test_round_key_schedule(self):
        keys = _round_keys("000102030405060708090a0b0c0d0e0f")
        # AES-128 derives 44 words = 176 bytes of round keys.
        self.assertEqual(len(keys), ROUND_KEY_LEN)
        self.assertEqual(len(keys), (ROUNDS + 1) * N_WORDS * 4)
        # The 11 round keys begin with the expected AES-128 round keys.
        self.assertEqual(
            [f"{byte:02x}" for byte in keys[:16]],
            ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "0a", "0b", "0c", "0d", "0e", "0f"],
        )
        self.assertEqual(
            [f"{byte:02x}" for byte in keys[16:32]],
            ["d6", "aa", "74", "fd", "d2", "af", "72", "fa", "da", "a6", "78", "f1", "d6", "ab", "76", "fe"],
        )
        self.assertEqual(
            [f"{byte:02x}" for byte in keys[32:48]],
            ["b6", "92", "cf", "0b", "64", "3d", "bd", "f1", "be", "9b", "c5", "00", "68", "30", "b3", "fe"],
        )

    def test_round_key_count_matches_rounds(self):
        # One round key per round plus the initial AddRoundKey.
        self.assertEqual(TOTAL_WORDS, (ROUNDS + 1) * 4)
        self.assertEqual(N_WORDS, 4)


class TestSboxRoundTrip(unittest.TestCase):
    def test_sbox_is_a_permutation(self):
        self.assertEqual(sorted(SBOX), list(range(256)))
        self.assertEqual(sorted(INV_SBOX), list(range(256)))

    def test_sbox_inv_is_the_inverse(self):
        for value in range(256):
            self.assertEqual(SBOX[INV_SBOX[value]], value)
            self.assertEqual(INV_SBOX[SBOX[value]], value)

    def test_no_byte_maps_to_itself_or_its_complement(self):
        for value in range(256):
            self.assertNotEqual(SBOX[value], value)
            self.assertNotEqual(SBOX[value], value ^ 0xFF)

    def test_reference_sbox_values(self):
        # Pin the first entries, which are part of the cipher definition.
        self.assertEqual(SBOX[:8], [0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5])


class TestGfTable(unittest.TestCase):
    def test_mul_by_one_is_identity(self):
        for value in range(256):
            self.assertEqual(MULT[value][1], value)

    def test_mul_by_two_matches_xtime(self):
        from src.cipher_toolkit.aes import _xtime

        for value in range(256):
            self.assertEqual(MULT[value][2], _xtime(value))

    def test_mul_is_commutative(self):
        for a in (0x53, 0x01, 0xFF):
            for b in (0x01, 0x53, 0xA5):
                self.assertEqual(MULT[a][b], MULT[b][a])


class TestConfig(unittest.TestCase):
    def test_config_accepts_valid_key(self):
        config = Config("00112233445566778899aabbccddeeff")
        self.assertEqual(config["key"], "00112233445566778899aabbccddeeff")

    def test_config_default_is_all_zero(self):
        self.assertEqual(Config().parameters["key"], "0" * 32)

    def test_config_rejects_invalid_keys(self):
        for bad in (
            "000102",
            "000102030405060708090a0b0c0d0e0",
            "zz0102030405060708090a0b0c0d0e0f",
            "000102030405060708090a0b0c0d0e0g",
            "g0",
        ):
            with self.assertRaises(Exception):
                Config(bad)


class TestAESProperties(unittest.TestCase):
    def test_can_crack_is_false(self):
        self.assertFalse(aes.aes.can_crack())

    def test_crack_raises(self):
        with self.assertRaises(Exception):
            aes.aes.crack("000102030405060708090a0b0c0d0e0f")

    def test_config_accepts_dict(self):
        config = Config({"key": "00112233445566778899aabbccddeeff"})
        self.assertEqual(config["key"], "00112233445566778899aabbccddeeff")


if __name__ == "__main__":
    unittest.main()
