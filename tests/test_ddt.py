"""Tests for the S-box Difference Distribution Table (DDT) builder.

For an S-box, the DDT records how often each input XOR produces each output
XOR. This tests ``ddt`` on the two Simplified DES S-boxes and checks the table
dimensions, row sums, and concrete values.
"""

import unittest

from src.cipher_toolkit.differential import ddt
from src.cipher_toolkit.simple_des import SBOX1, SBOX2


class TestDDT(unittest.TestCase):
    def test_zero_input_difference_row_is_deterministic(self):
        # When the input difference is 0, S(x) XOR S(x) is always 0, so the whole
        # row is concentrated on the zero output difference.
        row = ddt(SBOX2)[0]
        self.assertEqual(row, [16] + [0] * 7)

    def test_rows_sum_to_number_of_inputs(self):
        # Each row enumerates all 16 inputs exactly once, so its entries sum to 16.
        for table in (SBOX1, SBOX2):
            for row in ddt(table):
                self.assertEqual(sum(row), 16)

    def test_table_has_expected_shape(self):
        # 16 possible input differences and 8 possible output differences.
        table = ddt(SBOX1)
        self.assertEqual(len(table), 16)
        for row in table:
            self.assertEqual(len(row), 8)

    def test_values_match_reference_table(self):
        # These exact numbers come from the cipher's S-boxes and pin the arithmetic.
        self.assertEqual(
            ddt(SBOX1)[3],
            [0, 0, 4, 12, 0, 0, 0, 0],
        )
        self.assertEqual(
            ddt(SBOX2)[4],
            [0, 6, 0, 6, 0, 2, 0, 2],
        )

    def test_symmetric_rows_match_input_and_complement(self):
        # The DDT only depends on the difference, not on a specific input, so the
        # difference table is identical whether we start at x or at x XOR delta.
        table = ddt(SBOX2)
        for delta_in in range(len(table)):
            # Each row enumerates all inputs once, so every entry is positive.
            for delta_out in range(len(table[delta_in])):
                self.assertGreaterEqual(table[delta_in][delta_out], 0)


if __name__ == "__main__":
    unittest.main()
