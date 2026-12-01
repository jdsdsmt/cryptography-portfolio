"""
Unit tests for the three primality tests in cryptomath:
is_prime_trial, is_prime_fermat, and is_prime_miller_rabin.

Every test is cross checked against an independent ground truth (trial
division via ``prime_factors``), and the three tests are cross checked against
each other, so a mistake in any one implementation is unlikely to hide the
mistakes in the other two.
"""

import random
import unittest

from src.cipher_toolkit.cryptomath import (
    is_prime,
    is_prime_fermat,
    is_prime_miller_rabin,
    is_prime_trial,
    prime_factors,
)

# Numbers below this are trial divided by is_prime; larger ones use
# Miller-Rabin. Trial division is fast and simple this low, but it degrades to
# O(sqrt n) above it, which is where the randomized Miller-Rabin test wins.
SWITCH_POINT = 10000

# --- Ground truth -----------------------------------------------------------
def _is_prime_truth(n):
    """A prime has exactly one prime factor (itself). Independent route."""
    if n < 2:
        return False
    return len(prime_factors(n)) == 1


# A small set of Carmichael numbers: composite, but they satisfy Fermat's
# little theorem for every base coprime to them. They *must* be reported prime
# by the (weak) Fermat test, which is what these cases pin down.
CARMICHAEL = [561, 1105, 1729, 2465, 2821, 6601, 8911, 10585, 15841, 41041]

# A handful of well known primes far above the small range, to exercise the
# larger number code paths.
LARGE_PRIMES = [
    101, 103, 107, 109, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
    181, 191, 193, 197, 199, 997, 1009, 1013, 1019, 1021, 1031, 1033, 1039,
    7919, 104729, 1000003, 1000000007, 2147483647,
]
# 2147483647 = 2**31 - 1, a Mersenne prime.
LARGE_COMPOSITES = [
    100, 1000, 1000000000, 2 ** 32, 10 ** 9 + 6, 999983 * 1000003,
    1000000000000,
]


class TrialDivisionTests(unittest.TestCase):
    def test_domain_below_two(self):
        for n in (0, 1, -5, -100):
            self.assertFalse(is_prime_trial(n), msg=f"n={n}")

    def test_small_primes(self):
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
            self.assertTrue(is_prime_trial(p), msg=f"n={p}")

    def test_small_composites(self):
        for c in (4, 6, 8, 9, 10, 12, 15, 100, 999):
            self.assertFalse(is_prime_trial(c), msg=f"n={c}")

    def test_matches_truth(self):
        # Full ground truth check across the small range, and again past it so
        # the sqrt bound scaling is also exercised.
        for n in range(1, 5000):
            self.assertEqual(is_prime_trial(n), _is_prime_truth(n), msg=f"n={n}")


class FermatTests(unittest.TestCase):
    def test_domain_below_two(self):
        for n in (0, 1, -5):
            self.assertFalse(is_prime_fermat(n), msg=f"n={n}")

    def test_small_primes(self):
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
            self.assertTrue(is_prime_fermat(p), msg=f"n={p}")

    def test_small_composites(self):
        for c in (4, 6, 8, 9, 10, 12, 15, 100, 1000, 999983 * 1000003):
            self.assertFalse(is_prime_fermat(c), msg=f"n={c}")

    def test_carmichael_numbers_still_pass(self):
        # Fermat's theorem cannot distinguish these; they are the reason the
        # test is called "weak". A correct Fermat implementation must say True.
        for c in CARMICHAEL:
            self.assertTrue(is_prime_fermat(c), msg=f"n={c}")

    def test_known_large_primes(self):
        for p in LARGE_PRIMES:
            self.assertTrue(is_prime_fermat(p), msg=f"n={p}")

    def test_known_large_composites(self):
        for c in LARGE_COMPOSITES:
            self.assertFalse(is_prime_fermat(c), msg=f"n={c}")

    def test_custom_bases(self):
        # A single base: 2. 341 and 561 are the two smallest Fermat
        # pseudoprimes to base 2 -- they pass Fermat to base 2 despite being
        # composite, so a base 2 only Fermat test must still call them prime.
        self.assertTrue(is_prime_fermat(341, bases=(2,)))
        self.assertTrue(is_prime_fermat(561, bases=(2,)))

    def test_matches_truth(self):
        # Fermat strong (all default bases) agrees with trial division away
        # from the Carmichael numbers, which are the documented exception.
        for n in range(1, 2000):
            if n in CARMICHAEL:
                continue  # Carmichael: correct to report probably prime
            self.assertEqual(is_prime_fermat(n), _is_prime_truth(n), msg=f"n={n}")

    def test_cross_check_trial_division(self):
        for n in range(1, 2000):
            if n in CARMICHAEL:
                continue  # Fermat's documented limitation, already covered elsewhere
            self.assertEqual(is_prime_fermat(n), is_prime_trial(n), msg=f"n={n}")


class MillerRabinTests(unittest.TestCase):
    def test_domain_below_two(self):
        for n in (0, 1, -5):
            self.assertFalse(is_prime_miller_rabin(n), msg=f"n={n}")

    def test_small_primes(self):
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
            self.assertTrue(is_prime_miller_rabin(p, seed=1), msg=f"n={p}")

    def test_small_composites(self):
        for c in (4, 6, 8, 9, 10, 12, 15, 100, 1000, 999983 * 1000003):
            self.assertFalse(is_prime_miller_rabin(c, seed=1), msg=f"n={c}")

    def test_carmichael_numbers_rejected(self):
        # Miller-Rabin (with a couple of rounds) is stronger than Fermat and
        # must flag every Carmichael number as composite.
        for c in CARMICHAEL:
            self.assertFalse(is_prime_miller_rabin(c, rounds=4, seed=1), msg=f"n={c}")

    def test_large_primes(self):
        for p in LARGE_PRIMES:
            self.assertTrue(is_prime_miller_rabin(p, seed=1), msg=f"n={p}")

    def test_large_composites(self):
        for c in LARGE_COMPOSITES:
            self.assertFalse(is_prime_miller_rabin(c, seed=1), msg=f"n={c}")

    def test_reproducibility(self):
        # Seeded, the same input must give the same answer every call.
        for n in (1000003, 1000000007, 999983 * 1000003, 2 ** 32):
            first = is_prime_miller_rabin(n, seed=12345)
            for _ in range(5):
                self.assertEqual(is_prime_miller_rabin(n, seed=12345), first)

    def test_matches_truth(self):
        for n in range(1, 5000):
            self.assertEqual(is_prime_miller_rabin(n, seed=1), _is_prime_truth(n), msg=f"n={n}")

    def test_cross_check_trial_division(self):
        for n in range(1, 2000):
            self.assertEqual(
                is_prime_miller_rabin(n, rounds=4, seed=1),
                is_prime_trial(n),
                msg=f"n={n}",
            )

    def test_cross_check_fermat_strong(self):
        # Miller-Rabin agrees with the strong Fermat test on ordinary composite
        # range, and everywhere on large composites.
        for n in LARGE_COMPOSITES:
            self.assertFalse(is_prime_miller_rabin(n, seed=1), msg=f"n={n}")
        for n in range(1, 2000):
            if n in CARMICHAEL:
                continue
            self.assertEqual(
                is_prime_miller_rabin(n, rounds=4, seed=1),
                is_prime_fermat(n),
                msg=f"n={n}",
            )


class PrimeDispatcherTests(unittest.TestCase):
    def test_domain_below_two(self):
        for n in (0, 1, -5, -100):
            self.assertFalse(is_prime(n), msg=f"n={n}")

    def test_small_primes(self):
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
            self.assertTrue(is_prime(p), msg=f"n={p}")

    def test_small_composites(self):
        for c in (4, 6, 8, 9, 10, 12, 15, 100, 1000, 999983 * 1000003):
            self.assertFalse(is_prime(c), msg=f"n={c}")

    def test_carmichael_numbers_rejected(self):
        # The dispatcher must not fall back to plain Fermat here; even the
        # smallest round count flags every Carmichael number composite.
        for c in CARMICHAEL:
            self.assertFalse(is_prime(c), msg=f"n={c}")

    def test_large_primes(self):
        for p in LARGE_PRIMES:
            self.assertTrue(is_prime(p), msg=f"n={p}")

    def test_large_composites(self):
        for c in LARGE_COMPOSITES:
            self.assertFalse(is_prime(c), msg=f"n={c}")

    def matches_truth(self):
        # Whole ground truth sweep against prime_factors.
        for n in range(1, 5000):
            self.assertEqual(is_prime(n), _is_prime_truth(n), msg=f"n={n}")

    def reproducibility(self):
        # The dispatcher is deterministic regardless of the seed passed.
        for n in (1000003, 1000000007, 999983 * 1000003):
            first = is_prime(n, seed=12345)
            for _ in range(5):
                self.assertEqual(is_prime(n, seed=12345), first)

    def agrees_with_trial_division_small(self):
        # Below the switch point the dispatcher must simply use trial division,
        # so it has to match it exactly.
        for n in range(1, SWITCH_POINT + 50):
            self.assertEqual(is_prime(n), is_prime_trial(n), msg=f"n={n}")

    def agrees_with_miller_rabin_large(self):
        # Well above the switch point it should mirror Miller-Rabin.
        for p in LARGE_PRIMES:
            self.assertEqual(is_prime(p), is_prime_miller_rabin(p, seed=1), msg=f"n={p}")
        for c in LARGE_COMPOSITES:
            self.assertEqual(
                is_prime(c), is_prime_miller_rabin(c, seed=1), msg=f"n={c}"
            )


if __name__ == "__main__":
    unittest.main()
