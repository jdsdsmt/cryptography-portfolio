"""
CLI tests for the newly added tools and bug fixes.

Stubs out ``cli._prompt`` (and ``_read_message`` / ``print``) so we can test the
interactive handlers without manual input.
"""

import unittest
from unittest.mock import patch

from src.cipher_toolkit import cli, full_des, otp


class CLIToolsTests(unittest.TestCase):
    def test_cli_otp_text_random_key_reads_message_once_and_prints_key(self):
        # Regression test: previously _make_config called _read_message() a second time
        # and never printed the generated random keystream.
        with (
            patch.object(cli, "_prompt", side_effect=["t", ""]) as mock_prompt,
            patch.object(cli, "_read_message", return_value="HELLO") as mock_read,
            patch("builtins.print") as mock_print,
        ):
            cli._run_otp(otp.otp, "encrypt")

        self.assertEqual(mock_read.call_count, 1)
        self.assertEqual(mock_prompt.call_count, 2)
        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("Generated random keystream:", printed)
        self.assertIn("Encrypted result:", printed)

    def test_cli_otp_lfsr_bits_round_trip(self):
        # LFSR mode prints the generated bit stream so the receiver can verify
        # or reproduce it from the shared (seed, taps) state.
        with (
            patch.object(cli, "_prompt", side_effect=["l", "10110011", "1001", "1 2"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_otp(otp.otp, "encrypt")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("Generated LFSR keystream:", printed)
        self.assertIn("Encrypted bits:", printed)

    def test_cli_full_des_matches_spec_vector(self):
        # Reference FIPS/spec test vector must pass through the CLI unaltered.
        with (
            patch.object(cli, "_prompt", side_effect=["0123456789ABCDEF", "133457799BBCDFF1"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_full_des(full_des.des, "encrypt")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("Encrypted result: 85E813540F0AB405", printed)

    def test_cli_math_tool_factor(self):
        with (
            patch.object(cli, "_prompt", side_effect=["299", "fermat"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("factor")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("[13, 23]", printed)

    def test_cli_math_tool_is_prime(self):
        # 561 is the smallest Carmichael number: Fermat may be fooled, whereas
        # Miller-Rabin and the dispatched is_prime() must report False.
        with (
            patch.object(cli, "_prompt", side_effect=["561"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("is_prime")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("is_prime(561) = False", printed)
        self.assertIn("Miller-Rabin:   False", printed)

    def test_cli_math_tool_differential(self):
        with (
            patch.object(cli, "_prompt", side_effect=["110101100", "0", "64"]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("differential")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn("Matches true master key 110101100: True", printed)

    def test_cli_math_tool_lfsr_attack(self):
        seed = "1001"
        taps = (1, 2)
        full_plaintext = "1101001011100101"
        full_keystream = otp.lfsr_bits(seed, taps, len(full_plaintext))
        ciphertext = otp.xor_bits(full_plaintext, full_keystream)

        with (
            patch.object(cli, "_prompt", side_effect=[full_plaintext[:8], ciphertext, ""]),
            patch("builtins.print") as mock_print,
        ):
            cli._run_math_tool("lfsr_attack")

        printed = "\n".join(" ".join(map(str, call.args)) for call in mock_print.call_args_list)
        self.assertIn(f"Recovered seed: {seed}", printed)
        self.assertIn("Recovered taps: (1, 2)", printed)
        self.assertIn(f"Decrypted plaintext: {full_plaintext}", printed)


if __name__ == "__main__":
    unittest.main()
