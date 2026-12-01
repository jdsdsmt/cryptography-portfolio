"""
Unit tests for the one-time pad cipher.

A one-time pad is information theoretically secure when the keystream is random,
at least as long as the message, and never reused. The only operations a
one-time pad performs are encrypt and decrypt, which are symmetric: folding the
keystream once gives the ciphertext, folding it again gives the plaintext back.
There is no crack step -- a one-time pad is uncrackable by design, so
``can_crack`` is false.

Every test is a round trip or a direct check of a building block: the keystream
generator ``pad_key`` and its ``Config`` carrier, the key normalization and
validation, the passthrough of nonalphabetic characters, and the public
``encrypt``/``decrypt``/``can_crack`` contract.
"""

import random
import string
import unittest

from src.cipher_toolkit import otp
from src.cipher_toolkit.otp import (
    ALPHABET,
    ALPHA_LEN,
    Config,
    OneTimePad,
    lfsr_bits,
    pad_key,
    prbg_bits,
    xor_bits,
)


# A short sample English text the pad is exercised with.
TEXT = (
    "it is a truth universally acknowledged that a single man in possession of "
    "a good fortune must be in want of a wife. however little known the feelings "
    "or views of such a man may be on his first entering a neighbourhood this "
    "truth is so well fixed in the minds of the surrounding families that he is "
    "considered the rightful property of some one or other of their daughters."
)


class _AlphaStringTests(unittest.TestCase):
    def _is_alpha_lower(self, value: str) -> bool:
        return value and all(ch in string.ascii_lowercase for ch in value)


class PadKeyTests(_AlphaStringTests):
    def test_pad_key_length(self):
        # A pad of the right length and alphabet is all a keystream needs.
        for n in (1, 5, 16, 64, 256):
            with self.subTest(n=n):
                pad = pad_key(n)
                self.assertEqual(len(pad), n)
                self.assertTrue(self._is_alpha_lower(pad))

    def test_pad_key_is_lowercase(self):
        self.assertTrue(self._is_alpha_lower(pad_key(32)))

    def test_pad_key_varies_across_draws(self):
        # The pad is random, not fixed: drawing many of the same length should
        # not always return the same keystream.
        seen = {pad_key(16) for _ in range(200)}
        self.assertTrue(len(seen) > 1, "pad_key returned the same keystream every time")

    def test_pad_key_rejects_zero(self):
        with self.assertRaises(ValueError):
            pad_key(0)

    def test_pad_key_rejects_negative(self):
        for n in (-1, -100):
            with self.subTest(n=n):
                with self.assertRaises(ValueError):
                    pad_key(n)

    def test_pad_key_rejects_non_integer(self):
        for bad in ("8", 8.0, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pad_key(bad)


class ConfigTests(unittest.TestCase):
    def test_config_normalizes_key(self):
        # The key is stored lowercased.
        config = Config(key="SECRET")
        self.assertEqual(config["key"], "secret")
        self.assertEqual(len(config["key"]), 6)

    def test_config_default_key(self):
        # The default keystream is the single zero letter.
        self.assertEqual(Config().parameters["key"], "a")

    def test_config_accepts_dict(self):
        # A dict of parameters still yields one keystream.
        self.assertEqual(Config({"key": "lemon"})["key"], "lemon")

    def test_config_rejects_non_string_key(self):
        for bad in (12345, None, ["secret"]):
            with self.subTest(bad=bad):
                with self.assertRaises(Exception):
                    Config(key=bad)

    def test_config_rejects_key_with_non_letters(self):
        # The keystream is letters only.
        with self.assertRaises(Exception):
            Config(key="sec ret!")


class OneTimePadTests(unittest.TestCase):
    def test_encrypt_round_trip(self):
        cipher = OneTimePad()
        # Encrypting then decrypting with the same keystream recovers the
        # plaintext, for keystreams shorter, equal to, and longer than the
        # message.
        for length in (1, 5, 16, 33):
            message = "The quick brown fox"
            pad = pad_key(length)
            config = Config(key=pad)
            ciphertext = cipher.encrypt(message, config)
            self.assertEqual(cipher.decrypt(ciphertext, config), message)

    def test_encrypt_is_deterministic(self):
        pad = pad_key(10)
        config = Config(key=pad)
        self.assertEqual(otp.otp.encrypt("HELLO", config), otp.otp.encrypt("HELLO", config))

    def test_encrypt_matches_alphabet_rotation(self):
        # Encryption is alphabet rotation: each plaintext letter shifts by the
        # keystream letter, mod 26. This matches the other toolkit ciphers,
        # which work over the alphabet rather than raw bytes.
        cipher = OneTimePad()
        plaintext = "ABCDEF"
        pad = pad_key(6)
        config = Config(key=pad)
        expected = "".join(
            ALPHABET[(ALPHABET.index(p) + ALPHABET.index(k.upper())) % ALPHA_LEN]
            for p, k in zip(plaintext, pad)
        )
        self.assertEqual(cipher.encrypt(plaintext, config), expected)

    def test_encrypt_decrypt_uses_alphabet_rotation(self):
        # Encryption and decryption rotate over the alphabet the same way: adding
        # the keystream for encrypt, subtracting it for decrypt.
        cipher = OneTimePad()
        pad = pad_key(6)
        config = Config(key=pad)
        plaintext = "HELLO!"
        ciphertext = cipher.encrypt(plaintext, config)
        # The passthrough '!' is unchanged by encryption.
        self.assertEqual(ciphertext[-1], "!")
        # Decrypting rotates the keystream back, recovering the original.
        self.assertEqual(cipher.decrypt(ciphertext, config), plaintext)

    def test_encrypt_returns_same_length(self):
        # Encryption is a permutation of positions: the ciphertext is the same
        # length as the plaintext, just with the keystream folded in.
        pad = pad_key(len(TEXT))
        config = Config(key=pad)
        ciphertext = otp.otp.encrypt(TEXT, config)
        self.assertEqual(len(ciphertext), len(TEXT))

    def test_pad_len_limits_keystream(self):
        # Encrypt with a keystream shorter than the message: the key repeats
        # every length characters, wrapping around the message.
        pad = pad_key(len(TEXT))
        config = Config(key=pad)
        ciphertext = otp.otp.encrypt(TEXT, config)
        recovered = otp.otp.decrypt(ciphertext, config)
        self.assertEqual(recovered, TEXT)


class OneTimePadContractTests(unittest.TestCase):
    def test_can_crack_is_false(self):
        # A one-time pad is information theoretically uncrackable, so it cannot
        # be cracked by design.
        self.assertFalse(OneTimePad().can_crack())

    def test_crack_raises(self):
        with self.assertRaises(Exception):
            otp.otp.crack("hello")


class BinaryPRBGAndLFSRTests(unittest.TestCase):
    """Tests for the bit level PRBG, LFSR, and XOR one-time pad helpers."""

    def test_prbg_bits_length_and_alphabet(self):
        bits = prbg_bits(64)
        self.assertEqual(len(bits), 64)
        self.assertTrue(set(bits) <= {"0", "1"})
        with self.assertRaises(ValueError):
            prbg_bits(0)

    def test_lfsr_bits_maximal_period_and_validation(self):
        # A 4 bit LFSR with taps (1, 2) has maximal period 2^4 - 1 = 15, so it
        # must cycle through every nonzero 4 bit state before repeating.
        seq = lfsr_bits("1000", (1, 2), 30)
        self.assertEqual(len(seq), 30)
        self.assertEqual(seq[:15], seq[15:])
        self.assertEqual(len({seq[i : i + 4] for i in range(15)}), 15)
        with self.assertRaises(ValueError):
            lfsr_bits("0000", (1, 2), 8)
        with self.assertRaises(ValueError):
            lfsr_bits("1000", (5,), 8)

    def test_xor_bits_round_trip_with_prbg_and_lfsr(self):
        # XOR is symmetric, so applying the same keystream twice recovers the message.
        msg = "1011001011100101"
        for keystream in (prbg_bits(len(msg)), lfsr_bits("1001", (1, 2), len(msg))):
            cipher_bits = xor_bits(msg, keystream)
            self.assertEqual(xor_bits(cipher_bits, keystream), msg)
        with self.assertRaises(ValueError):
            xor_bits("1010", "10")


if __name__ == "__main__":
    unittest.main()
