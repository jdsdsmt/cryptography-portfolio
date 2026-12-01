import hashlib
import random
import time
import unittest
from unittest.mock import patch

from cipher_toolkit import cli
from cipher_toolkit import sha256 as sha256_mod


class SHA256ConstantsAndPrimitivesTests(unittest.TestCase):
    def test_initial_hash_values_h0(self):
        self.assertEqual(len(sha256_mod.H0), 8)
        for word in sha256_mod.H0:
            self.assertGreaterEqual(word, 0)
            self.assertLessEqual(word, 0xFFFFFFFF)
        self.assertEqual(sha256_mod.H0[0], 0x6A09E667)
        self.assertEqual(sha256_mod.H0[7], 0x5BE0CD19)

    def test_round_constants_k(self):
        self.assertEqual(len(sha256_mod.K), 64)
        for k in sha256_mod.K:
            self.assertGreaterEqual(k, 0)
            self.assertLessEqual(k, 0xFFFFFFFF)
        self.assertEqual(sha256_mod.K[0], 0x428A2F98)
        self.assertEqual(sha256_mod.K[1], 0x71374491)
        self.assertEqual(sha256_mod.K[63], 0xC67178F2)

    def test_rotr_and_shr_mask_to_32_bits(self):
        self.assertEqual(sha256_mod._rotr(0x00000001, 1), 0x80000000)
        self.assertEqual(sha256_mod._rotr(0x12345678, 0), 0x12345678)
        self.assertEqual(sha256_mod._rotr(0x1_00000001, 1), 0x80000000)
        self.assertEqual(sha256_mod._shr(0x80000001, 1), 0x40000000)
        self.assertEqual(sha256_mod._shr(0x1_80000001, 1), 0x40000000)

    def test_ch_stays_unsigned_32_bit(self):
        self.assertEqual(sha256_mod._ch(0x00000000, 0xAAAAAAAA, 0x55555555), 0x55555555)
        self.assertEqual(sha256_mod._ch(0xFFFFFFFF, 0xAAAAAAAA, 0x55555555), 0xAAAAAAAA)
        self.assertEqual(sha256_mod._ch(0xF0F0F0F0, 0x12345678, 0x9ABCDEF0), 0x1A3C5E70)

    def test_maj_bitwise_majority(self):
        self.assertEqual(sha256_mod._maj(0x00000000, 0x00000000, 0xFFFFFFFF), 0x00000000)
        self.assertEqual(sha256_mod._maj(0xFFFFFFFF, 0xFFFFFFFF, 0x00000000), 0xFFFFFFFF)
        self.assertEqual(sha256_mod._maj(0xF0F0F0F0, 0xCCCCCCCC, 0xAAAAAAAA), 0xE8E8E8E8)

    def test_sigma_functions_reference_values(self):
        self.assertEqual(sha256_mod._big_sigma0(0), 0)
        self.assertEqual(sha256_mod._big_sigma0(0x80000000), 0x20040200)
        self.assertEqual(sha256_mod._big_sigma0(0x00000001), 0x40080400)

        self.assertEqual(sha256_mod._big_sigma1(0), 0)
        self.assertEqual(sha256_mod._big_sigma1(0x80000000), 0x02100040)
        self.assertEqual(sha256_mod._big_sigma1(0x00000001), 0x04200080)

        self.assertEqual(sha256_mod._small_sigma0(0), 0)
        self.assertEqual(sha256_mod._small_sigma0(0x80000000), 0x11002000)
        self.assertEqual(sha256_mod._small_sigma0(0x00000001), 0x02004000)

        self.assertEqual(sha256_mod._small_sigma1(0), 0)
        self.assertEqual(sha256_mod._small_sigma1(0x80000000), 0x00205000)
        self.assertEqual(sha256_mod._small_sigma1(0x00000001), 0x0000A000)


class SHA256PaddingTests(unittest.TestCase):
    def test_empty_message_pads_to_one_block(self):
        padded = sha256_mod._pad_message(b"")
        self.assertEqual(len(padded), 64)
        self.assertEqual(padded, b"\x80" + b"\x00" * 55 + (0).to_bytes(8, "big"))

    def test_abc_pads_to_one_block(self):
        padded = sha256_mod._pad_message(b"abc")
        self.assertEqual(len(padded), 64)
        self.assertEqual(padded, b"abc\x80" + b"\x00" * 52 + (24).to_bytes(8, "big"))

    def test_55_bytes_fits_in_single_block_with_zero_fill(self):
        msg = b"a" * 55
        padded = sha256_mod._pad_message(msg)
        self.assertEqual(len(padded), 64)
        self.assertEqual(padded, msg + b"\x80" + (440).to_bytes(8, "big"))

    def test_56_bytes_spills_to_two_blocks(self):
        msg = b"a" * 56
        padded = sha256_mod._pad_message(msg)
        self.assertEqual(len(padded), 128)
        self.assertEqual(
            padded,
            msg + b"\x80" + b"\x00" * 63 + (448).to_bytes(8, "big"),
        )

    def test_64_bytes_spills_to_two_blocks(self):
        msg = b"a" * 64
        padded = sha256_mod._pad_message(msg)
        self.assertEqual(len(padded), 128)
        self.assertEqual(
            padded[64:],
            b"\x80" + b"\x00" * 55 + (512).to_bytes(8, "big"),
        )


class SHA256CompressionTests(unittest.TestCase):
    def test_expand_schedule_abc_block(self):
        block = sha256_mod._pad_message(b"abc")
        w = sha256_mod._expand_schedule(block)
        self.assertEqual(len(w), 64)
        self.assertEqual(w[0], 0x61626380)
        self.assertEqual(w[1:15], [0] * 14)
        self.assertEqual(w[15], 0x00000018)
        for word in w:
            self.assertGreaterEqual(word, 0)
            self.assertLessEqual(word, 0xFFFFFFFF)

    def test_compress_block_abc_matches_fips_words(self):
        block = sha256_mod._pad_message(b"abc")
        state = sha256_mod._compress_block(sha256_mod.H0, block)
        self.assertEqual(
            state,
            (
                0xBA7816BF,
                0x8F01CFEA,
                0x414140DE,
                0x5DAE2223,
                0xB00361A3,
                0x96177A9C,
                0xB410FF61,
                0xF20015AD,
            ),
        )

    def test_compress_block_does_not_mutate_input_state(self):
        block = sha256_mod._pad_message(b"abc")
        original = list(sha256_mod.H0)
        snapshot = list(original)
        _ = sha256_mod._compress_block(original, block)
        self.assertEqual(original, snapshot)


class SHA256OneShotAPITests(unittest.TestCase):
    def test_nist_fips_180_4_vectors(self):
        vectors = [
            (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                (
                    b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
                    b"ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"
                ),
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ]
        for message, expected in vectors:
            with self.subTest(length=len(message)):
                self.assertEqual(sha256_mod.sha256(message), expected)

    def test_nist_one_million_a_vector_and_performance(self):
        start = time.perf_counter()
        digest = sha256_mod.sha256(b"a" * 1_000_000)
        elapsed = time.perf_counter() - start
        self.assertEqual(
            digest,
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        )
        self.assertLess(elapsed, 3.0)

    def test_string_and_buffer_inputs(self):
        self.assertEqual(sha256_mod.sha256("abc"), sha256_mod.sha256(b"abc"))
        self.assertEqual(sha256_mod.sha256("café"), sha256_mod.sha256("café".encode()))
        self.assertEqual(sha256_mod.sha256(bytearray(b"abc")), sha256_mod.sha256(b"abc"))
        self.assertEqual(sha256_mod.sha256(memoryview(b"abc")), sha256_mod.sha256(b"abc"))

    def test_sha256_bytes_and_sha256_hex(self):
        raw_digest = sha256_mod.sha256_bytes(b"abc")
        self.assertIsInstance(raw_digest, bytes)
        self.assertEqual(len(raw_digest), 32)
        self.assertEqual(raw_digest.hex(), sha256_mod.sha256(b"abc"))

        self.assertEqual(sha256_mod.sha256_hex("616263"), sha256_mod.sha256(b"abc"))
        self.assertEqual(sha256_mod.sha256_hex("  616263 \n"), sha256_mod.sha256(b"abc"))
        self.assertEqual(sha256_mod.sha256_hex("616263".upper()), sha256_mod.sha256(b"abc"))

    def test_error_handling(self):
        for bad_input in (123, None, ["a"]):
            with self.subTest(bad_input=bad_input):
                with self.assertRaises(TypeError):
                    sha256_mod.sha256(bad_input)
                with self.assertRaises(TypeError):
                    sha256_mod.sha256_bytes(bad_input)

        for bad_hex in ("abc", "zz", "61 62"):
            with self.subTest(bad_hex=bad_hex), self.assertRaises(ValueError):
                sha256_mod.sha256_hex(bad_hex)

        with self.assertRaises(TypeError):
            sha256_mod.sha256_hex(b"616263")  # type: ignore[arg-type]


class SHA256StreamingTests(unittest.TestCase):
    def test_empty_hasher_matches_empty_sha256(self):
        h = sha256_mod.SHA256()
        self.assertEqual(h.hexdigest(), sha256_mod.sha256(b""))
        self.assertEqual(h.digest(), sha256_mod.sha256_bytes(b""))

    def test_incremental_chunks_match_one_shot(self):
        payload = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        expected_hex = sha256_mod.sha256(payload)
        expected_bytes = sha256_mod.sha256_bytes(payload)

        byte_by_byte = sha256_mod.SHA256()
        for i in range(len(payload)):
            byte_by_byte.update(payload[i : i + 1])
        self.assertEqual(byte_by_byte.hexdigest(), expected_hex)
        self.assertEqual(byte_by_byte.digest(), expected_bytes)

        uneven = sha256_mod.SHA256()
        offset = 0
        for size in (3, 17, 1, 35):
            uneven.update(payload[offset : offset + size])
            offset += size
        self.assertEqual(offset, len(payload))
        self.assertEqual(uneven.hexdigest(), expected_hex)
        self.assertEqual(uneven.digest(), expected_bytes)

    def test_digest_calls_mid_stream_do_not_corrupt_state(self):
        h = sha256_mod.SHA256()
        h.update(b"hello ")
        self.assertEqual(h.hexdigest(), sha256_mod.sha256(b"hello "))
        self.assertEqual(h.digest(), sha256_mod.sha256_bytes(b"hello "))

        h.update(b"world")
        self.assertEqual(h.hexdigest(), sha256_mod.sha256(b"hello world"))
        self.assertEqual(h.digest(), sha256_mod.sha256_bytes(b"hello world"))

    def test_copy_creates_independent_hasher(self):
        h1 = sha256_mod.SHA256(b"prefix-")
        h2 = h1.copy()

        h2.update(b"branch-b")
        h1.update(b"branch-a")

        self.assertEqual(h1.hexdigest(), sha256_mod.sha256(b"prefix-branch-a"))
        self.assertEqual(h2.hexdigest(), sha256_mod.sha256(b"prefix-branch-b"))

    def test_initial_data_and_type_validation(self):
        h = sha256_mod.SHA256("café")
        self.assertEqual(h.hexdigest(), sha256_mod.sha256("café"))

        with self.assertRaises(TypeError):
            sha256_mod.SHA256(123)  # type: ignore[arg-type]

        h_ok = sha256_mod.SHA256()
        with self.assertRaises(TypeError):
            h_ok.update(None)  # type: ignore[arg-type]


class SHA256PropertiesAndParityTests(unittest.TestCase):
    def test_fixed_digest_length_and_lowercase_hex_format(self):
        hex_digits = set("0123456789abcdef")
        for length in (0, 1, 63, 64, 65, 1000):
            with self.subTest(length=length):
                digest = sha256_mod.sha256(b"x" * length)
                self.assertEqual(len(digest), 64)
                self.assertTrue(set(digest) <= hex_digits)
                self.assertEqual(len(sha256_mod.sha256_bytes(b"x" * length)), 32)

    def test_single_bit_flip_avalanche_effect(self):
        msg_a = b"\x00" * 32
        msg_b = b"\x01" + b"\x00" * 31
        digest_a = sha256_mod.sha256_bytes(msg_a)
        digest_b = sha256_mod.sha256_bytes(msg_b)

        self.assertNotEqual(digest_a, digest_b)
        hamming_bits = sum(
            (byte_a ^ byte_b).bit_count() for byte_a, byte_b in zip(digest_a, digest_b)
        )
        self.assertGreater(hamming_bits, 64)

    def test_parity_with_hashlib_across_all_boundary_lengths(self):
        rng = random.Random(20261125)
        for length in range(131):
            payload = rng.randbytes(length)
            with self.subTest(length=length):
                expected = hashlib.sha256(payload).hexdigest()
                self.assertEqual(sha256_mod.sha256(payload), expected)

    def test_parity_with_hashlib_random_payloads_and_random_chunks(self):
        rng = random.Random(412512)
        for trial in range(25):
            length = rng.randint(0, 512)
            payload = rng.randbytes(length)
            expected = hashlib.sha256(payload).hexdigest()

            hasher = sha256_mod.SHA256()
            pos = 0
            while pos < length:
                step = rng.randint(1, 80)
                hasher.update(payload[pos : pos + step])
                pos += step

            with self.subTest(trial=trial, length=length):
                self.assertEqual(sha256_mod.sha256(payload), expected)
                self.assertEqual(hasher.hexdigest(), expected)


class SHA256CLIIntegrationTests(unittest.TestCase):
    def test_sha256_registered_in_math_tools(self):
        names = [name for name, _desc, _arity in cli._MATH_TOOLS]
        self.assertIn("sha256", names)

    def test_cli_sha256_plain_text(self):
        with (
            patch.object(cli, "_prompt", side_effect=[""]),
            patch("builtins.input", return_value="abc"),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("sha256")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn(
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            printed,
        )

    def test_cli_sha256_empty_text(self):
        with (
            patch.object(cli, "_prompt", side_effect=["t"]),
            patch("builtins.input", return_value=""),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("sha256")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn(
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            printed,
        )

    def test_cli_sha256_preserves_whitespace_in_text(self):
        with (
            patch.object(cli, "_prompt", side_effect=["t"]),
            patch("builtins.input", return_value="abc "),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("sha256")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn(sha256_mod.sha256("abc "), printed)
        self.assertNotIn(sha256_mod.sha256("abc"), printed)

    def test_cli_sha256_hex_mode_and_invalid_hex(self):
        with (
            patch.object(cli, "_prompt", side_effect=["h", "616263"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("sha256")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn(
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            printed,
        )

        with (
            patch.object(cli, "_prompt", side_effect=["hex", "zz"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("sha256")

        err_printed = "\n".join(
            " ".join(map(str, call.args)) for call in mock_print.call_args_list
        )
        self.assertIn("Invalid", err_printed)


if __name__ == "__main__":
    unittest.main()
