"""
Unit tests for ``random_prime`` in cryptomath.

The spec (CSC412/512 project sheet) asks for::

    random_prime(b): create a random prime between 2**(b-1) and 2**b - 1.

These tests turn that one line into a behavioral contract: every returned value
must be a prime (cross checked against Miller-Rabin and trial division), must
lie in ``[2**(b-1), 2**b - 1]``, and must really be ``b`` bits wide. ``b < 2``
is out of range (a 1 bit range holds no prime) and must be rejected. A few
specific outputs are asserted against the set of valid primes so the function is
pinned to the documented range without depending on the random draw.
"""

import unittest

from src.cipher_toolkit.cryptomath import (
    is_prime,
    is_prime_miller_rabin,
    prime_factors,
    random_prime,
)


def _is_prime_truth(n):
    """A prime has exactly one prime factor (itself). Independent route."""
    if n < 2:
        return False
    return len(prime_factors(n)) == 1


class RandomPrimeTests(unittest.TestCase):
    def test_domain_below_two(self):
        for b in (0, 1, -1, -10):
            with self.subTest(b=b):
                with self.assertRaises(ValueError):
                    random_prime(b)
        # b == 1 is the subtle case: the range [1, 1] contains no prime, so the
        # function must raise rather than loop forever.
        with self.assertRaises(ValueError):
            random_prime(1)

    def test_returns_prime(self):
        # Every returned value must be genuinely prime; check it against the
        # trial division ground truth rather than trusting is_prime itself.
        # (b starts at 2: a 1 bit range [1,1] holds no prime.)
        for b in (2, 3, 4, 5, 8, 16, 24):
            p = random_prime(b)
            with self.subTest(b=b):
                self.assertTrue(_is_prime_truth(p), msg=f"not prime: {p}")

    def test_returns_prime_by_miller_rabin(self):
        # The spec's ground truth is the Miller-Rabin primality test, so assert
        # every returned value passes it directly -- not only whatever is_prime
        # does, which for small b falls back to trial division. A b bit prime
        # must be Miller-Rabin prime for every bit length exercised here.
        for b in (2, 3, 4, 8, 16, 24):
            p = random_prime(b)
            with self.subTest(b=b):
                self.assertTrue(
                    is_prime_miller_rabin(p, rounds=40, seed=1),
                    msg=f"Miler-Rabin disagreed on {p}",
                )

    def test_returns_prime_by_is_prime(self):
        # Double check through the module's dispatcher too, at small and large
        # bit lengths (small n uses trial division, large n uses Miller-Rabin).
        for b in (3, 7, 16, 32):
            p = random_prime(b)
            with self.subTest(b=b):
                self.assertTrue(is_prime(p), msg=f"is_prime disagreed on {p}")

    def test_in_bit_range(self):
        # A b bit prime sits in [2**(b-1), 2**b - 1]; the bit_length check is
        # the same fact stated differently and guards against an off by one in
        # either bound. (b starts at 2: a 1 bit range [1,1] holds no prime.)
        for b in (2, 3, 4, 5, 8, 16, 24):
            p = random_prime(b)
            low = 1 << (b - 1)
            high = (1 << b) - 1
            with self.subTest(b=b):
                self.assertLessEqual(p, high, msg=f"{p} > {high}")
                self.assertEqual(p.bit_length(), b, msg=f"wrong bit width: {p}")
                self.assertGreaterEqual(p, low, msg=f"{p} < {low}")

    def test_known_small_outputs(self):
        # The range for b=2 is [2, 3], both prime; for b=4 it is [8, 15], whose
        # primes are 11 and 13. Assert the return is one of the valid primes so
        # the function is pinned to the documented range without depending on
        # the (unspecified) random draw.
        self.assertIn(random_prime(2), (2, 3))
        self.assertIn(random_prime(4), (11, 13))

    def test_randomness(self):
        # The function should not always return the same prime: draw many at a
        # modest bit length and expect variety across the range.
        seen = {random_prime(8) for _ in range(200)}
        self.assertTrue(len(seen) > 1, "random_prime returned the same value every time")
        for p in seen:
            with self.subTest(p=p):
                self.assertTrue(2 <= p <= 255, msg=f"out of 8-bit range: {p}")
                self.assertTrue(_is_prime_truth(p), msg=f"not prime: {p}")


if __name__ == "__main__":
    unittest.main()
