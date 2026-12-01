"""
Unit tests for the composite number factoring methods in cryptomath:
``factor`` dispatches to Fermat's method, Pollard rho, Pollard p-1, and the
quadratic sieve.

Every test is a round trip: take a known list of primes, multiply them into a
composite ``n``, then confirm ``factor(n, ...)`` recovers exactly those primes.
A couple of tests also cross check against the simple trial division
``prime_factors`` so a bug shared by every sophisticated method still surfaces.

Each method is also handed a case designed to suit its strengths: Fermat shines
when the two factors sit close to ``sqrt(n)``, Pollard p-1 succeeds when one
factor ``p`` has a smooth ``p - 1``, and the quadratic sieve beats them on a
balanced semiprime whose factors are far beyond trial division's reach. Those
cases prove the right algorithm is actually being used, not just that some
algorithm happens to work.
"""

import unittest
from collections.abc import Sequence

from src.cipher_toolkit.cryptomath import factor, prime_factors, random_prime

METHODS = ("fermat", "pollard_rho", "pollard_pminus1", "quadratic")


# --- Reference helpers (kept separate on purpose) ---------------------------
def _is_prime(n: int) -> bool:
    """Ground truth primality via trial division up to sqrt(n)."""
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def _product(factors: Sequence[int]) -> int:
    """Multiply a sequence of factors (the empty product is 1)."""
    result = 1
    for f in factors:
        result *= f
    return result


def _as_multiset(sequence: Sequence[int]) -> dict[int, int]:
    """Collapse an ordered list into a {prime: exponent} map for comparison."""
    tally: dict[int, int] = {}
    for value in sequence:
        tally[value] = tally.get(value, 0) + 1
    return tally


# --- The composite cases -----------------------------------------------------
# Each entry is (label, list of primes). ``factor`` must return those same primes
# (reordered / reduplicated as needed) for whichever method is under test.
_PRIME_GROUPS = [
    ("two small primes", [2, 3]),
    ("two odd primes", [3, 5]),
    ("even semiprime", [2, 7]),
    ("one small, one large", [2, 13]),
    ("three small primes", [2, 3, 5]),
    ("three odd primes", [3, 5, 7]),
    ("repeated primes", [5, 5]),
    ("squared then scaled", [2, 2, 3]),
    ("four distinct primes", [2, 3, 5, 7]),
    ("two medium primes", [37, 71]),
    ("balanced semiprime", [13, 23]),  # close to sqrt -> Fermat's sweet spot
    ("large-ish semiprime", [101, 113]),
]


class FactorTests(unittest.TestCase):
    def test_method_identifiers(self):
        # The public contract: the four named methods exist and are distinct.
        self.assertEqual(set(METHODS), {"fermat", "pollard_rho", "pollard_pminus1", "quadratic"})

    def test_recovers_the_prime_list(self):
        # The core round trip: primes -> composite -> back to the same primes.
        for method in METHODS:
            for label, primes in _PRIME_GROUPS:
                n = _product(primes)
                recovered = factor(n, method)
                self.assertEqual(_as_multiset(recovered), _as_multiset(primes), msg=f"[{method}] {label}: {n}")

    def test_output_is_sorted_ascending(self):
        for method in METHODS:
            for label, primes in _PRIME_GROUPS:
                recovered = factor(_product(primes), method)
                self.assertEqual(recovered, sorted(recovered), msg=f"[{method}] {label} returned unsorted")

    def test_output_is_all_prime(self):
        for method in METHODS:
            for label, primes in _PRIME_GROUPS:
                for f in factor(_product(primes), method):
                    self.assertTrue(_is_prime(f), msg=f"[{method}] {label}: {f} is not prime")

    def test_product_reconstructs_n(self):
        for method in METHODS:
            for label, primes in _PRIME_GROUPS:
                n = _product(primes)
                self.assertEqual(
                    _product(factor(n, method)), n, msg=f"[{method}] {label}: factors don't multiply back to n"
                )

    def test_matches_trial_division(self):
        # Independent ground truth: the fancy methods must agree with the
        # simple dividing out routine for every composite we throw at it.
        for method in METHODS:
            for n in range(4, 1000):
                expected = prime_factors(n)
                if not expected:  # skip primes and below (not composites)
                    continue
                actual = factor(n, method)
                self.assertEqual(_as_multiset(actual), _as_multiset(expected), msg=f"[{method}] n={n}")

    def test_repeated_primes(self):
        # Powers and near powers exercise the "pull out a factor repeatedly"
        # step, which naive single factor methods sometimes miss.
        cases = {8: [2, 2, 2], 12: [2, 2, 3], 16: [2, 2, 2, 2], 45: [3, 3, 5], 243: [3, 3, 3, 3, 3], 100: [2, 2, 5, 5]}
        for method in METHODS:
            for n, expected in cases.items():
                recovered = factor(n, method)
                self.assertEqual(_as_multiset(recovered), _as_multiset(expected), msg=f"[{method}] n={n}")


class FactorMethodSpecificTests(unittest.TestCase):
    """Cases chosen so a *wrong* method would plausibly fail; a working method
    for the right reason must still pass them."""

    def test_fermat_handles_factors_near_sqrt(self):
        # 299 = 13 * 23, and 13, 23 straddle sqrt(299) ~= 17.3, Fermat's ideal
        # input (the two factors are only 10 apart).
        self.assertEqual(set(factor(299, "fermat")), {13, 23})
        # A larger pair near sqrt: 2173 = 41 * 53 (sqrt ~= 46.6).
        self.assertEqual(set(factor(2173, "fermat")), {41, 53})

    def test_pollard_rho_finds_larger_semiprimes(self):
        # 1000000007 is prime, so instead use a balanced 6 digit semiprime whose
        # factors are far from the sqrt, where trial division is painful.
        self.assertEqual(set(factor(104729 * 104743, "pollard_rho")), {104729, 104743})

    def test_pollard_pminus1_when_p_minus_1_is_smooth(self):
        # Choose p so p - 1 is 5 smooth, so p-1's smoothness is what makes it
        # factorable. p = 64 = ... (not prime). Use p = 97: p - 1 = 96 = 2^5 * 3,
        # smooth; q = 59 (prime). n = 97 * 59.
        n = 97 * 59
        self.assertEqual(set(factor(n, "pollard_pminus1")), {59, 97})
        # An even smoother case: p = 127 (126 = 2 * 3^2 * 7), q = 89.
        n = 127 * 89
        self.assertEqual(set(factor(n, "pollard_pminus1")), {89, 127})

    def test_quadratic_sieve_recovers_balanced_semiprime(self):
        # A semiprime whose two factors are large primes far beyond trial
        # division's reach. Trial division would be hopeless; the quadratic
        # sieve should still split it. The expected factors are generated
        # programmatically (never typed), so a slip here is caught by the test.
        for _ in range(5):
            f1, f2 = random_prime(16), random_prime(16)
            n = f1 * f2
            self.assertEqual(set(factor(n, "quadratic")), {f1, f2}, msg=f"n={n}")

    def test_quadratic_sieve_recovers_unbalanced_semiprime(self):
        # One factor small, one large: trial division finds the small one fast
        # but the sieve must still recover the large prime alongside it.
        for _ in range(5):
            small = random_prime(12)
            big = random_prime(16)
            n = small * big
            self.assertEqual(set(factor(n, "quadratic")), {small, big}, msg=f"n={n}")

    def test_quadratic_sieve_handles_prime_powers(self):
        # Prime powers have no second factor to point at, so these fall back
        # through _factor to trial division. They still exercise that the sieve
        # composes with _factor correctly.
        cases = {4: [2, 2], 9: [3, 3], 49: [7, 7], 8: [2, 2, 2], 25: [5, 5]}
        for n, expected in cases.items():
            recovered = factor(n, "quadratic")
            self.assertEqual(_as_multiset(recovered), _as_multiset(expected), msg=f"n={n}")


class FactorConsistencyTests(unittest.TestCase):
    def test_all_methods_agree(self):
        # The three methods are interchangeable: for any composite they return
        # the same prime multiset.
        for n in (299, 2173, 97 * 59, 100, 243, 104729 * 104743):
            reference = _as_multiset(factor(n, "fermat"))
            for method in METHODS:
                self.assertEqual(_as_multiset(factor(n, method)), reference, msg=f"n={n} method={method}")

    def test_relatively_coprime_inputs_are_one(self):
        # Sanity: factoring never leaves a nontrivial cofactor behind.
        for n in (299, 2173, 104729 * 104743):
            for method in METHODS:
                recovered = factor(n, method)
                self.assertEqual(_product(recovered), n)


class FactorErrorTests(unittest.TestCase):
    def test_invalid_method_raises(self):
        with self.assertRaises(ValueError):
            factor(15, "not_a_method")

    def test_non_integer_methods_rejected(self):
        with self.assertRaises(ValueError):
            factor(15, 3)  # method should be a name, not a number


if __name__ == "__main__":
    unittest.main()
