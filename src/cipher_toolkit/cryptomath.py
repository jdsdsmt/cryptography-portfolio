"""
Number theory helpers.

This module is not a cipher. It holds the number theory functions used across
the toolkit:

- ``gcd``, ``extended_gcd``, ``find_mod_inverse``, and ``solve_crt`` for
  Euclidean division, Diophantine equations, modular inverses, and the Chinese
  Remainder Theorem.
- ``is_prime_trial``, ``is_prime_fermat``, ``is_prime_miller_rabin``,
  ``is_prime``, and ``random_prime`` for primality testing and prime generation.
- ``prime_factors``, ``factor`` (Fermat, Pollard rho, Pollard p-1, and
  quadratic sieve via ``factoring.py``), and ``phi`` for factoring and Euler's
  totient.
- ``has_primitive_root``, ``primitive_root``, ``smallest_primitive_root``, and
  ``all_primitive_roots`` for checking and finding primitive roots mod n.
"""

from collections.abc import Callable, Sequence
import math
import random

__all__ = [
    "all_primitive_roots",
    "extended_gcd",
    "factor",
    "find_mod_inverse",
    "gcd",
    "is_prime_fermat",
    "is_prime_miller_rabin",
    "is_prime",
    "is_prime_trial",
    "has_primitive_root",
    "phi",
    "prime_factors",
    "primitive_root",
    "random_prime",
    "smallest_primitive_root",
    "solve_crt",
    "SWITCH_POINT",
]


def gcd(a: int, b: int) -> int:
    """
    Return the greatest common divisor of ``a`` and ``b``.

    Uses the Euclidean algorithm: swap ``(a, b)`` for ``(b, a mod b)`` while
    ``b`` is not zero. The last nonzero divisor is the gcd.

    Parameters
    a, b:
        The numbers to combine. Negative inputs use their absolute values.

    Returns
    int
        The largest integer that divides both ``a`` and ``b``.
    """
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """
    Return ``(g, x, y)`` such that ``ax + by = g = gcd(a, b)``.

    This is the extended Euclidean algorithm. It does the same remainder steps
    as gcd, but keeps track of the coefficients too.

    Parameters
    a, b:
        The numbers to combine.

    Returns
    tuple of int
        ``(g, x, y)``: the gcd plus one Bezout pair. When ``gcd(a, b) == 1``,
        ``x`` is the modular inverse of ``a`` mod ``b``.
    """
    # (old_remainder, new_remainder)
    old_r, r = a, b
    # (old_x, old_y) and (new_x, new_y): coefficients for a and b respectively.
    old_s, s = 1, 0
    old_t, t = 0, 1
    # While we still have a remainder, we need to keep going
    while r != 0:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_s, s = s, old_s - quotient * s
        old_t, t = t, old_t - quotient * t
    # At this point, we have the solution
    return old_r, old_s, old_t


def find_mod_inverse(a: int, n: int) -> int:
    """
    Return the modular inverse of ``a`` mod ``n``, i.e. the ``x`` where
    ``(a * x) mod n == 1``.

    This just uses extended_gcd to solve ``ax = 1 (mod n)``. The inverse exists
    only when ``a`` is coprime with ``n`` (``gcd(a, n) == 1``), which is also the
    only case the inverse is even defined.

    Parameters
    a:
        The number you want the inverse of. It is reduced mod ``n`` first, so
        you can pass negatives or numbers bigger than ``n``.
    n:
        The modulus, which must be at least 2.

    Returns
    int
        The inverse ``x`` in ``0 <= x < n``.
    Raises
        ValueError
            If ``a`` has no modular inverse (``gcd(a, n) != 1``).
        ValueError
            If ``n < 2``, since no modular system exists below a modulus of 2.
    """
    if n < 2:
        raise ValueError(f"Modulus must be at least 2! Got {n}")
    # Solve the extended gcd to find the pairs
    # We only care about the inverse and gcd
    g, x, _ = extended_gcd(a % n, n)
    if g != 1:
        raise ValueError(f"{a % n} has no modular inverse mod {n} (gcd is {g}, not 1)")
    return x % n


def solve_crt(residues: Sequence[int], moduli: Sequence[int]) -> tuple[int, int]:
    """
    Return ``(x, m)`` solving the system of congruences in ``residues`` and
    ``moduli`` (the Chinese Remainder Theorem).

    ``x`` satisfies every ``x congruent residues[i] (mod moduli[i])``, and the
    pair is unique mod ``m``, the product of the moduli. The moduli have to be
    pairwise coprime (no two share a factor) for this to work.

    Parameters
    residues:
        The remainders, one per congruence, in order.
    moduli:
        The moduli, one per congruence, in order. Must be pairwise coprime and
        at least two in number. A single modulus is accepted and returned
        unchanged.

    Returns
    tuple of int
        ``(x, m)`` where ``x`` is the unique solution in
        ``0 <= x < m`` and ``m`` is the product of the moduli.

    Raises
        ValueError
            If ``moduli`` is empty, or any modulus is below 2, or any pair of
            moduli shares a factor.
    """
    if not moduli:
        raise ValueError("at least one modulus is required")
    if any(n < 2 for n in moduli):
        raise ValueError("every modulus must be at least 2")
    if len(moduli) != len(residues):
        raise ValueError("residues and moduli must have the same length")
    if len(moduli) == 1:
        # A single congruence is its own answer, reduced form.
        return residues[0] % moduli[0], moduli[0]

    # Pairwise coprime the theorem's precondition.
    for i in range(len(moduli)):
        for j in range(i + 1, len(moduli)):
            if gcd(moduli[i], moduli[j]) != 1:
                raise ValueError(
                    f"moduli must be pairwise coprime (moduli[{i}]={moduli[i]} "
                    f"and moduli[{j}]={moduli[j]} share a factor)"
                )

    m = 1
    for n in moduli:
        m *= n

    # Accumulate one CRT term per congruence, then reduce mod the product.
    x = 0
    for r, n in zip(residues, moduli):
        m_i = m // n  # product of all moduli except this one
        inverse = find_mod_inverse(m_i, n)  # m_i inverser mod n, needed to cancel m_i
        x += r * m_i * inverse  # term that carries residue r mod n
    return x % m, m


def prime_factors(n: int) -> list[int]:
    """
    Return the list of prime factors of ``n`` that multiply to give ``n``.

    Just divides ``n`` by the smallest possible factor each time and moves up
    until no more divide evenly. Works from small primes up, so anything it
    finds next is guaranteed prime. Comes back in ascending order.

    Parameters
    n:
        The number to factor. Must be at least 2.

    Returns
    list of int
        The prime factors in ascending order. A prime input just comes back as
        a single element list of itself.

    Raises
    ValueError
        If ``n < 2``, since factoring starts at 2.
    """
    # Ensure domain
    if n < 2:
        raise ValueError(f"Cannot factor {n}! Need at least 2")
    factors: list[int] = []
    divisor = 2

    # The main division loop
    while divisor * divisor <= n:
        # pull out all the factors of this prime
        while n % divisor == 0:
            factors.append(divisor)
            n //= divisor
        divisor += 1
    # If we didn't start with a prime, add n to the list
    if n > 1:
        factors.append(n)
    return factors


def is_prime_trial(n: int) -> bool:
    """Whether ``n`` is prime, via trial division by every candidate up to ``sqrt(n)``.

    This is the naive, deterministic test: divide ``n`` by 2, 3, 4, ... until
    the divisor passes ``sqrt(n)``. It never has a false positive or a false
    negative, but it is slow for large ``n``. ``is_prime_fermat`` and
    ``is_prime_miller_rabin`` trade this slowness for speed at the cost of a
    small chance of a false positive on large composites.
    """
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


# Private alias so the many internal callers (``_next_prime``) keep importing
# the trial division primality check under the ``_is_prime`` name.
_is_prime = is_prime_trial


def factor_of_two(n: int) -> int:
    """Return the largest power of two that divides ``n`` (``n`` odd gives 1)."""
    return n & -n


def _next_prime(n: int) -> int:
    """Return the smallest prime strictly greater than ``n``."""
    candidate = n + 1
    while not _is_prime(candidate):
        candidate += 1
    return candidate


def is_prime_fermat(n: int, bases: tuple[int, ...] = (2, 3, 5, 7, 11, 13)) -> bool:
    """Whether ``n`` is *probably* prime by Fermat's little theorem.

    Fermat's little theorem says that for a prime ``p`` and any base ``a``
    coprime with ``p``, ``a**(p - 1) == 1 (mod p)``. So a base whose power
    fails the congruence proves ``n`` composite; bases that pass merely
    suggest primality. Checking several distinct bases makes false positives
    rare, but a few composite *Carmichael* numbers pass every base and are
    still reported as probably prime -- the reason this test is called
    "weak". ``is_prime_miller_rabin`` closes that hole.

    Parameters
    n:
        The number to test. Must be at least 2; anything below is not prime.
    bases:
        The witness bases to check. Each must be a positive integer less than
        ``n`` (bases ``>= n`` are skipped, since they are not valid witnesses
        mod ``n``). Bases that share a factor with ``n`` are skipped too: that
        gcd is a factor finding shortcut, not part of Fermat's little theorem,
        which is only stated for bases coprime with ``n``. More bases is
        stronger but slower.

    Returns
    bool
        ``True`` if every base passes (probably prime, with the Carmichael
        exception above), ``False`` if any base exposes a factor (definitely
        composite).

    """
    if n < 2:
        return False
    if n in (2, 3):
        # Too small for the standard bases to be valid witnesses; both are prime.
        return True
    for a in bases:
        if a < 2 or a >= n:
            continue  # a witness must be a genuine unit in the range 2..n-1
        if gcd(a, n) != 1:
            continue  # not coprime: a gcd factor, not a Fermat witness
        if pow(a, n - 1, n) != 1:
            return False  # base a caught a factor
    return True


def is_prime_miller_rabin(n: int, rounds: int = 40, seed: int | None = None) -> bool:
    """Whether ``n`` is probably prime by the Miller-Rabin primality test.

    A refinement of the Fermat test. Write ``n - 1 == 2**r * d`` with ``d``
    odd; a base ``a`` "witnesses" compositeness only when neither ``a**d`` nor
    any repeated square of it lands on 1 or ``n - 1`` mod ``n``. This catches
    the Carmichael numbers that Fermat lets slip, at the cost of being
    probabilistic rather than deterministic. With ``rounds`` independent bases
    the chance of a false positive on a real composite is at most ``4**-rounds``;
    40 rounds leaves roughly one chance in 10**24.

    Parameters
    n:
        The number to test. Must be at least 2; anything below is not prime.
    rounds:
        How many independent random bases to test. More is stronger, until the
        point of diminishing returns well before a dozen.
    seed:
        Optional seed for ``random`` so a run is reproducible. Omit it for
        unseeded randomness, or pass one when you want the same answer every
        time.

    Returns
    bool
        ``True`` only when every round fails to find a factor (probably prime),
        ``False`` as soon as one base exposes a factor (definitely composite).

    """
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False

    # Peel off the factors of two from n - 1 so n - 1 == 2**r * d with d odd.
    r = factor_of_two(n - 1).bit_length() - 1
    d = (n - 1) >> r

    if seed is not None:
        random.seed(seed)

    for _ in range(rounds):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue  # this round finds nothing; try the next base
        for _ in range(r - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break  # a nontrivial square root of 1: pass this round
        else:
            return False  # no root of -1 appeared: a is a witness of compositeness
    return True


# Numbers at or below this are trial divided by ``is_prime``; larger ones use
# the randomized Miller-Rabin test. Trial division is fast and simple this low,
# but degrades to ``O(sqrt(n))`` above it, which is where the randomized test
# becomes the faster choice for large inputs.
SWITCH_POINT = 10000


def is_prime(n: int, rounds: int = 40, seed: int | None = None) -> bool:
    """Whether ``n`` is prime, choosing the cheapest fast enough method.

    This is the function to reach for in practice: it wraps the three tests and
    picks by size. Below ``SWITCH_POINT`` it just uses the fully deterministic
    trial division test; there is no randomness and no false positive. Above
    that it switches to the randomized Miller-Rabin test, which is far faster
    for large numbers at the cost of a tiny, well bounded false positive rate.
    Fermat is intentionally not used here: it can be fooled by Carmichael
    numbers and offers no advantage over Miller-Rabin, so routing everything
    through Miller-Rabin avoids that pitfall entirely.

    Parameters
    n:
        The number to test. Must be at least 2; anything below is not prime.
    rounds:
        Passed straight through to Miller-Rabin only for large ``n`` (ignored
        for small ``n``, which use trial division). See ``is_prime_miller_rabin``.
    seed:
        Optional seed passed to Miller-Rabin for reproducibility of large ``n``;
        ignored for small ``n``.

    Returns
    bool
        ``True`` when ``n`` is prime, ``False`` otherwise.

    """
    if n < 2:
        return False
    if n <= SWITCH_POINT:
        return is_prime_trial(n)
    return is_prime_miller_rabin(n, rounds=rounds, seed=seed)


def random_prime(b: int, rounds: int = 40, seed: int | None = None) -> int:
    """
    Return a random ``b``-bit prime: a prime in the range ``2**(b - 1) ..
    2**b - 1``.

    RSA needs two large primes of the same size for its modulus, so ``b`` is
    the shared bit length. A ``b`` bit prime is at least ``2**(b - 1)`` (the
    top bit is set, so it really is ``b`` bits wide) and at most
    ``2**b - 1`` (the largest value ``b`` bits can hold). This is exactly the
    interval the course spec asks for when it says "a random prime between
    ``2**(b-1)`` and ``2**b - 1``".

    A candidate is drawn from the range, forced odd, and then stepped up by
    two (staying odd) until ``is_prime`` reports a prime. When the step
    overflows the top of the range the walk wraps back to the bottom, so the
    search always terminates: every interval ``[2**(b-1), 2**b - 1]`` for
    ``b >= 2`` contains a prime. Only odd candidates are ever tested, which is
    the whole point -- it cuts the number of tests roughly in half while
    leaving the only even prime (2) well out of reach (it never sits in a
    ``b >= 2`` range).

    Parameters
    b:
        The bit length of the prime to return. Must be at least 2.
    rounds:
        Passed straight through to Miller-Rabin for large ``b`` (ignored for
        small ``b``, which use trial division). See ``is_prime_miller_rabin``.
    seed:
        Optional seed for Miller-Rabin reproducibility of the large-``b`` path.
        ``None`` leaves each draw unseeded.

    Returns
    int
        A prime in ``2**(b - 1) .. 2**b - 1``, inclusive.

    Raises
    ValueError
        If ``b < 2``, since a single bit can only hold the values 0 and 1,
        neither of which is prime -- the smallest prime range is the
        2 bit interval [2, 3].
    """
    if b < 2:
        raise ValueError(f"Need a bit length of at least 2 for a prime! Got {b}")
    low = 1 << (b - 1)  # 2**(b-1), inclusive lower bound
    high = (1 << b) - 1  # 2**b - 1, inclusive upper bound
    # Prime hunting: draw a random odd candidate, then step upward by two
    # (staying odd) until is_prime reports a hit. When the step would pass the
    # top of the range, wrap to the bottom of the range and keep going. The
    # range is guaranteed to contain a prime (Bertrand's postulate), so the
    # search always terminates. Testing only odd candidates is the point: it
    # roughly halves the work, and the only even prime (2) never sits in a
    # b >= 2 range, so nothing is lost.
    candidate = random.randint(low, high)
    if candidate % 2 == 0:
        candidate += 1  # make it odd
    while True:
        if is_prime(candidate, rounds=rounds, seed=seed):
            return candidate
        candidate += 2
        if candidate > high:  # stepped past the top: wrap back to the bottom
            candidate = low if low % 2 == 1 else low + 1


from .factoring import factor_with_method


def factor(n: int, method: str = "pollard_rho") -> list[int]:
    """
    Return the list of prime factors of a *known* composite ``n`` using ``method``.

    Like ``prime_factors`` this returns the primes in ascending order, with
    repeats (``factor(100)`` is ``[2, 2, 5, 5]``). The difference is that here
    ``n`` is declared composite, and the caller chooses *how* to crack it,
    because the smart methods trade off against ``prime_factors`` depending on
    how the factors are shaped.

    ``method`` is one of ``"fermat"``, ``"pollard_rho"``, ``"pollard_pminus1"``,
    or ``"quadratic"``. ``"pollard_rho"`` is the default: it beats the others
    whenever either of them would work, so it is the safe general choice.

    Parameters
    n:
        The composite number to crack. Must be greater than ``1``.
    method:
        One of ``"fermat"``, ``"pollard_rho"``, ``"pollard_pminus1"``, or
        ``"quadratic"``.

    Returns
    list of int
        The prime factors in ascending order. The prime powers (``2, 4, 8, ...``)
        are the one case these methods cannot handle on their own (none of them
        has a second factor to point at), so ``factor`` quietly falls back to the
        trial division ``prime_factors`` and returns ``[2, 2, ..., 2]``.

    Raises
    ValueError
        If ``n <= 1``, or if ``method`` is not one of the named methods.
    """
    if n <= 1:
        raise ValueError(f"Cannot factor {n}! Need a number greater than 1")

    # Thin wrapper: validate the domain here, then delegate to the solver in
    # ``factoring`` (which raises on an unknown method name).
    return factor_with_method(n, method)




def phi(n: int) -> int:
    """
    Return Euler's totient of ``n``: how many numbers from 1 to n are coprime
    with n (share no common factor except 1).

    Uses Euler's product formula: multiply n by (1 - 1/p) for each distinct
    prime factor p. Each prime is only counted once no matter how many times it
    divides n.

    Parameters
    n:
        The modulus. Must be at least 1.

    Returns
    int
        ``1`` when ``n`` is 1, otherwise the count of residues coprime with
        ``n``.

    Raises
        ValueError
            If ``n < 1``, since the totient is only defined for positive
            integers.
    """
    if n < 1:
        raise ValueError(f"totient undefined for {n}! Need at least 1")
    if n == 1:
        return 1
    # Apply (1 - 1/p) once per distinct prime factor of n.
    result = n
    for p in set(prime_factors(n)):
        result = result // p * (p - 1)
    return result


def has_primitive_root(n: int) -> bool:
    """
    Return whether ``n`` has a primitive root, which happens when the
    multiplicative group mod ``n`` is cyclic (can be made from one generator).

    Cyclic only for ``n = 1, 2, 4, p**k`` and ``2 * p**k`` where ``p`` is an
    odd prime. Higher powers of 2 (like 8, 16) are not cyclic, so no.

    Parameters
    n:
        The modulus. Must be at least 1.

    Returns
    bool
        ``True`` when a primitive root exists for ``n``, ``False`` otherwise.

    Raises
        ValueError
            If ``n < 1``, since no multiplicative structure exists below it.
    """
    if n < 1:
        raise ValueError(f"No primitive root structure for {n}! Need at least 1")
    if n in (1, 2):
        # Trivial groups: the single element generates.
        return True
    if n == 4:
        return True
    if n % 2 == 0:
        # Even modulus cyclic only when it is 2 * (odd prime power).
        if n % 4 == 0:
            return False
        return _is_prime_power(n // 2)
    return _is_prime_power(n)


def _is_prime_power(n: int) -> bool:
    """Whether ``n >= 2`` is a power of a single prime, ``p**k``.

    Returns False for powers of 2 because those are filtered out by
    ``has_primitive_root`` before this is reached (2 is the only even one that
    counts, and that's handled there).
    """
    factors = set(prime_factors(n))
    if len(factors) != 1:
        return False
    (p,) = factors
    return p != 2


def _has_order(a: int, order: int, n: int) -> bool:
    """Whether ``a`` has multiplicative order exactly ``order`` modulo ``n``.

    The order always divides the group's size, so ``a`` generates only when
    ``a**(size / q)`` is not 1 mod ``n`` for each prime factor ``q`` of the
    size. If any of those powers is 1, the true order is smaller.
    """
    reduced = a % n
    if gcd(reduced, n) != 1:
        return False
    # The order test scans the prime factors of the group's order. The trivial
    # group (order 1, i.e. n in 1 and 2) has none, so its single coprime
    # residue generates and the check is simply True.
    if order == 1:
        return True
    for q in prime_factors(order):
        if pow(reduced, order // q, n) == 1:
            return False
    return True


def primitive_root(a: int, n: int) -> bool:
    """
    Return whether ``a`` is a primitive root modulo ``n``, i.e. whether it
    generates the whole multiplicative group mod ``n``.

    A primitive root has order ``phi(n)`` (``n - 1`` when ``n`` is prime).
    First verify that the multiplicative group mod ``n`` is cyclic
    (``has_primitive_root(n)``), then check that ``a`` is coprime to ``n``
    and ``a**(phi(n)/q) != 1 (mod n)`` for every prime factor ``q`` of
    ``phi(n)``.

    Parameters
    a:
        The candidate generator. Any integer; it is reduced modulo ``n`` first.
    n:
        The modulus, which must be at least 2.

    Returns
    bool
        ``True`` when ``a`` has order ``phi(n)`` mod ``n`` and so generates the
        group, ``False`` otherwise.

    Raises
        ValueError
            If ``n < 2``, since there is no multiplicative group below a
            modulus of 2.
    """
    if n < 2:
        raise ValueError(f"Modulus must be at least 2! Got {n}")
    if is_prime(n):
        # Fast path for prime moduli: every prime has a primitive root and
        # phi(n) == n - 1, so we avoid factoring n itself.
        return _has_order(a % n, n - 1, n)
    # Composite moduli only have primitive roots when n is 4, p**k, or 2*p**k.
    if not has_primitive_root(n):
        return False
    return _has_order(a % n, phi(n), n)


def smallest_primitive_root(n: int) -> int:
    """
    Return the smallest primitive root modulo ``n``, or 0 when none exists.

    Primitive roots come in families: if ``g`` is one, every other is a power
    of it (with an exponent coprime with the group order ``phi(n)``). The
    family is empty when ``has_primitive_root`` is False, so we scan upward from
    1 and return the first thing that has full order.

    Parameters
    n:
        The modulus. Must be at least 1.

    Returns
    int
        The smallest generator of the multiplicative group mod ``n``, or ``0``
        when that group is not cyclic.

    Raises
        ValueError
            If ``n < 1``, since there is no structure below it.
    """
    if n < 1:
        raise ValueError(f"No primitive root structure for {n}! Need at least 1")
    if not has_primitive_root(n):
        return 0
    order = phi(n)
    if order == 1:
        # Trivial group (n in 1 and 2): the single residue is its generator.
        return 1 if n != 1 else 0
    for a in range(1, n):
        if _has_order(a, order, n):
            return a
    return 0


def all_primitive_roots(n: int) -> list[int]:
    """
    Return every primitive root modulo ``n``, sorted ascending.

    Lists all generators of the multiplicative group mod ``n``. There are
    exactly ``phi(phi(n))`` of them when a primitive root exists. The list is
    just every number from 1 to n-1 that has full order ``phi(n)``.

    Parameters
    n:
        The modulus. Must be at least 1.

    Returns
    list of int
        Every generator, in ascending order; empty when ``n`` has no primitive
        root.

    Raises
        ValueError
            If ``n < 1``, since there is no structure below it.
    """
    if n < 1:
        raise ValueError(f"No primitive root structure for {n}! Need at least 1")
    if not has_primitive_root(n):
        return []
    order = phi(n)
    if order == 1:
        # Trivial group (n in 1 and 2): the single residue is its generator.
        return [1] if n != 1 else [0]
    return [a for a in range(1, n) if _has_order(a, order, n)]


# Run the module if not imported
if __name__ == "__main__":
    print(gcd(12345678987654321, 100))
    print(gcd(4883, 4369))
    print(prime_factors(4883))
    print(prime_factors(4369))
    print(primitive_root(2, 5))
    print(primitive_root(1, 5))
    print(solve_crt([2, 3, 2], [3, 5, 7]))
