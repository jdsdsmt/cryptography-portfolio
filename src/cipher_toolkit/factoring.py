"""
Factoring internals: the smart methods that crack a *known* composite ``n``.

``cryptomath.factor`` is the public entry point; everything in here is its
implementation. Four named solvers are exposed, each good at a different shape
of composite:

``fermat``
    A difference of squares scan. Fastest when the two factors sit close to
    ``sqrt(n)`` (Fermat's sweet spot).
``pollard_rho``
    Floyd's cycle detecting walk over ``x -> x**2 + c mod n``. The general
    purpose default: beats the others whenever either would work.
``pollard_pminus1``
    Uses smoothness of one factor's ``p - 1``. Wins when a factor ``p`` has a
    ``p - 1`` with only small prime factors.
``quadratic``
    The classic quadratic sieve -- the only one that scales to balanced
    semiprimes far beyond trial division's reach.

The recursive ``_factor`` glue splits ``n`` once per solver result and falls
back to trial division on prime powers, so every public method shares the same
error handling and "return sorted prime list" contract.
"""

from collections.abc import Callable
import math
import random

# The smart solvers here need the trial division primality check ``is_prime_trial``
# (aliased ``_is_prime``, which the solver bodies reference by that name) and the
# general primality test ``is_prime`` (used by the quadratic sieve). ``factor_of_two``
# and ``prime_factors`` are shared helpers living in ``cryptomath``.
from .cryptomath import factor_of_two, is_prime, is_prime_trial, prime_factors

_is_prime = is_prime_trial


def factor_with_method(n: int, method: str) -> list[int]:
    """Public dispatch for ``cryptomath.factor``.

    Validates ``method``, looks up the matching solver, and returns ``n``'s
    prime factors sorted ascending. Kept here (not in ``cryptomath``) so the
    smart methods live in one module while ``factor`` stays a thin public wrapper.

    Raises
        ValueError
            If ``method`` is not one of the four names.
    """
    solver = _SOLVERS.get(method)
    if solver is None:
        valid = ", ".join(sorted(_SOLVERS))
        raise ValueError(f"unknown factoring method {method!r}. Valid methods: {valid}")

    factors = _factor(n, solver)
    return sorted(factors)


def _factor(n: int, solver: Callable[[int], tuple[int, int] | None]) -> list[int]:
    """Crack composite ``n`` into its prime factors using ``solver``.

    ``solver`` returns one nontrivial split, so this splits ``n`` once and then
    recurses into each piece. A plain prime comes back as a single element list,
    and a prime power silently falls back to trial division (the smart methods
    have nothing to point at, but ``prime_factors`` handles them fine).
    """
    # Base cases: 1 contributes no factors, and the solvers never split a prime,
    # so let the trivial single element answer flow straight to the caller.
    if n == 1:
        return []
    # Fermat, rho, and p-1 all rely on a nontrivial split, so they cannot crack
    # a pure power of two (there is no second factor to point at). Count the
    # twos and peel them off; whatever is left is odd and the solver handles.
    two_power = factor_of_two(n)
    if two_power != 1:
        count = two_power.bit_length() - 1
        return [2] * count + list(_factor(n // two_power, solver))
    result = solver(n)
    if result is None:  # solver could not split this piece (e.g. it is prime)
        return prime_factors(n)
    d, e = result
    if d <= 1 or e <= 1:  # a trivial split, e.g. Fermat on a prime
        return prime_factors(n)
    return list(_factor(d, solver)) + list(_factor(e, solver))


def _next_prime(n: int) -> int:
    """Return the smallest prime strictly greater than ``n``."""
    candidate = n + 1
    while not _is_prime(candidate):
        candidate += 1
    return candidate


def _factor_fermat(n: int) -> tuple[int, int] | None:
    """Factor ``n`` as a difference of squares, ``n == (x+y)(x-y)``.

    Scan ``x`` upward from ``ceil(sqrt(n))`` and check whether ``x**2 - n`` is a
    perfect square. Fermat shines when the two factors sit close to ``sqrt(n)``:
    that is where the scan finds a hit fastest. Handles the rare case where
    ``n`` is even but not a power of two by stripping a factor of two first.
    """
    if n < 4:  # n = 2, 3, 4 are prime powers here and can't be split
        return None
    if n % 2 == 0 and n != 4 and _is_prime(n // 2):
        return 2, n // 2  # even but not a power of two: pull out the factor of 2
    if n % 4 == 0:  # a higher power of two: nothing to point at
        return None
    x = math.isqrt(n - 1) + 1
    for _ in range(n):
        y_squared = x * x - n
        y = math.isqrt(y_squared)
        if y * y == y_squared:
            return x - y, x + y
        x += 1
    return None


def _factor_pollard_rho(n: int) -> tuple[int, int] | None:
    """Find a nontrivial factor of ``n`` with Floyd's cycle detecting walk.

    ``x_{i+1} == (x_i**2 + 1) mod n`` walks a sequence whose residues settle into
    a cycle; stepping through it and accumulating ``(x - y) mod n`` lets the gcd
    of that product with ``n`` surface a factor. ``step`` caps the walk so it can
    never hang, and ``c`` is retuned when it does so the sequence can find a
    different cycle. Handles even ``n`` and powers of two up front.
    """
    if n < 4:
        return None
    if n % 2 == 0:
        d = math.gcd(n, 2)
        if d != n:
            return d, n // d
        return None
    for c in range(10):  # retune the quadratic to chase a fresh cycle
        x = y = 2
        d = 1
        product = 1
        steps = 0
        while d == 1 and steps < 1000000:
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            d = math.gcd(abs(x - y), n)
            product = (product * abs(x - y)) % n
            steps += 1
            if steps % 128 == 0:  # gcd the running product to avoid huge numbers
                d = math.gcd(product, n)
                if d != 1:
                    break
        if d != 1 and d != n:
            return d, n // d
    return None


def _qs_smoothness_bound(n: int) -> int:
    """Smoothness bound ``B`` for the quadratic sieve.

    ``B == exp(sqrt(ln n * ln ln n) / 2)``, the heuristic that balances how large
    the factor base is against how often ``Q(x)`` turns out to be ``B``-smooth.
    A floor of ``512`` keeps the base large enough that smooth values stay dense
    for a short scan; it is a performance knob only -- a smaller ``B`` just makes
    the sieve work harder (or fall back) rather than ever produce a wrong answer.
    """
    logn = math.log(n)
    loglogn = math.log(logn)
    bound = math.exp(0.5 * math.sqrt(logn * loglogn))
    return max(512, int(bound))


def _qs_tonelli_shanks(n: int, p: int) -> int | None:
    """Return ``r`` with ``r**2 == n (mod p)``, or ``None`` when no root exists.

    Tonelli-Shanks, the standard way to take a square root modulo an odd prime;
    brute force would scan all of ``0..p-1`` and be hopeless for the larger
    primes a factor base holds. ``n`` is a quadratic residue mod ``p`` exactly
    when this returns something, which is what the sieve relies on.
    """
    n %= p
    if n == 0:
        return 0
    # Euler's criterion: n has a square root mod p only when n^((p-1)/2) == 1 (mod p).
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        # Easy case: when p == 3 (mod 4), (p + 1) / 4 is an integer and works directly.
        return pow(n, (p + 1) // 4, p)

    # Write p - 1 = q * 2^s with q odd.
    q = p - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1

    # Pick any quadratic nonresidue z mod p to supply 2 power correction factors.
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1

    m = s
    c = pow(z, q, p)
    t = pow(n, q, p)
    r = pow(n, (q + 1) // 2, p)
    # Loop invariant: r^2 == n * t (mod p) while t's 2 power order strictly drops.
    while t != 1:
        # Find the smallest i >= 1 such that t^(2^i) == 1 (mod p).
        i = 1
        temp = pow(t, 2, p)
        while temp != 1:
            temp = pow(temp, 2, p)
            i += 1
            if i >= m:
                return None
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = pow(b, 2, p)
        t = (t * c) % p
        r = (r * b) % p
    return r


def _qs_factor_base(n: int, bound: int) -> tuple[list[int], int | None]:
    """STEP 1: the factor base, primes ``p <= B`` for which ``n`` is a residue.

    Returns ``(base, small_factor)``. ``base`` is the small primes (and ``2``
    itself) that can ever divide some ``Q(x) = x**2 - n``: ``2`` always, and an
    odd ``p`` only when ``n`` is a quadratic residue mod ``p`` (Legendre symbol
    ``+1``). ``small_factor`` is a prime that already divides ``n`` directly --
    meaning ``n`` is not a clean semiprime and we should hand that factor back --
    or ``None`` once the base is complete.
    """
    base: list[int] = []
    for p in _primes_up_to(bound):
        if n % p == 0:
            return base, p
        if p == 2:
            base.append(p)
            continue
        if pow(n % p, (p - 1) // 2, p) == 1:
            base.append(p)
    return base, None


def _qs_collect_relations(
    n: int,
    base: list[int],
    start: int,
    target: int,
    max_scan: int,
    window_size: int = 40_000,
) -> list[tuple[int, list[int]]]:
    """STEP 2: collect ``B``-smooth relations for ``Q(x) = x**2 - n``.

    Walk ``x`` upward from ``start`` in windows, sieving each window so that
    ``exponents[i][j]`` records how many times base prime ``j`` divides
    ``Q(x_start + i)``. A value left standing as ``1`` after sieving is fully
    factored over the base -- a ``B``-smooth relation, kept as ``(x``, its
    exponent vector). Stops once ``target`` relations are found or ``max_scan``
    values have been scanned.
    """
    k = len(base)
    relations: list[tuple[int, list[int]]] = []
    scanned = 0
    while scanned < max_scan and len(relations) < target:
        window = min(window_size, max_scan - scanned)
        x_start = start + scanned
        values = [(x_start + i) ** 2 - n for i in range(window)]
        exponents = [[0] * k for _ in range(window)]
        for j, p in enumerate(base):
            if p == 2:
                # n is odd, so Q(x) is even (and could be a power of two) only
                # when x is odd: sieve the odd residue class.
                roots = (1,)
            else:
                # Solve x^2 == n (mod p): p divides Q(x) = x^2 - n at +r and -r mod p.
                r = _qs_tonelli_shanks(n, p)
                if r is None:
                    continue
                roots = (r, (-r) % p)
            for root in roots:
                # Step through the window in jumps of p instead of trial dividing every x.
                offset = (root - x_start) % p
                for i in range(offset, window, p):
                    while values[i] % p == 0:
                        values[i] //= p
                        exponents[i][j] += 1
        # Any entry reduced all the way to 1 factored completely over our base.
        for i in range(window):
            if values[i] == 1:
                relations.append((x_start + i, exponents[i]))
                if len(relations) >= target:
                    break
        scanned += window
    return relations


def _qs_gf2_dependencies(bit_rows: list[int]) -> list[int]:
    """STEP 4: a basis for the GF(2) null space of ``bit_rows``.

    Each row is the parity bitmask of one relation's exponent vector over the
    factor base. Any set of rows that XORs to the zero vector means the product
    of those ``Q(x)`` values is a perfect square (every base prime appears an
    even number of times). Gaussian elimination over GF(2) finds that null space;
    each dependency is returned as a mask over the relation indices it combines.
    """
    pivots: dict[int, tuple[int, int]] = {}  # pivot bit -> (reduced bits, mask)
    dependencies: list[int] = []
    for idx, bits in enumerate(bit_rows):
        b = bits
        mask = 1 << idx  # tracks which original relations are XORed into row b
        while b:
            pivot = b.bit_length() - 1
            if pivot not in pivots:
                # Found a linearly independent row for this pivot bit; save it.
                pivots[pivot] = (b, mask)
                break
            reduced_bits, reduced_mask = pivots[pivot]
            b ^= reduced_bits
            mask ^= reduced_mask
        # If b reduced to 0, all prime exponents in this subset sum to even counts.
        if b == 0:
            dependencies.append(mask)
    return dependencies


def _qs_dependency_candidates(dependencies: list[int], seed: int = 42, random_trials: int = 500) -> list[int]:
    """STEP 5: candidate null space elements to try as congruences of squares.

    A lone dependency usually yields a trivial gcd, but some nontrivial XOR of
    dependencies may succeed. Return the candidates: every pairwise XOR of the
    basis, and -- the null space is small enough to scan directly when it has at
    most 12 basis vectors -- the full exhaustive sweep; otherwise a fixed
    deterministic sample keeps the search bounded.
    """
    seen: set[int] = {d for d in dependencies if d}
    count = len(dependencies)
    for i in range(count):
        for j in range(i + 1, count):
            candidate = dependencies[i] ^ dependencies[j]
            if candidate:
                seen.add(candidate)
    if count <= 12:
        for subset in range(1, 1 << count):
            candidate = 0
            for i in range(count):
                if subset & (1 << i):
                    candidate ^= dependencies[i]
            if candidate:
                seen.add(candidate)
    else:
        rng = random.Random(seed)
        for _ in range(random_trials):
            candidate = 0
            for d in dependencies:
                if rng.getrandbits(1):
                    candidate ^= d
            if candidate:
                seen.add(candidate)
    return list(seen)


def _qs_extract_factor(
    n: int,
    base: list[int],
    relations: list[tuple[int, list[int]]],
    dependency: int,
) -> tuple[int, int] | None:
    """STEP 6: turn a dependency into factors via a congruence of squares.

    XOR the selected relations to accumulate ``X = prod(x_i)`` and, over each
    base prime, the total exponent. Every exponent is even (the dependency
    guarantees it), so ``Y = prod(base_j ** (total_j // 2))`` satisfies
    ``X**2 == Y**2 (mod n)``; ``gcd(X - Y, n)`` (and, failing that,
    ``gcd(X + Y, n)``) is a nontrivial factor of ``n``.
    """
    k = len(base)
    total_exponents: list[int] = [0] * k
    X = 1
    mask = dependency
    while mask:
        lowest_bit = mask & -mask
        idx = lowest_bit.bit_length() - 1
        mask ^= lowest_bit
        x, exponents = relations[idx]
        X = (X * x) % n
        for j in range(k):
            total_exponents[j] += exponents[j]
    if any(e % 2 for e in total_exponents):
        return None
    Y = 1
    for j, p in enumerate(base):
        Y = (Y * pow(p, total_exponents[j] // 2, n)) % n
    for value in ((X - Y) % n, (X + Y) % n):
        d = math.gcd(value, n)
        if 1 < d < n:
            return d, n // d
    return None


def _factor_quadratic(n: int) -> tuple[int, int] | None:
    """Factor ``n`` with the quadratic sieve, the classic algorithm.

    Scan ``Q(x) = x**2 - n`` for ``x`` near ``sqrt(n)`` and collect the values
    whose only prime factors are small (``B``-smooth). A subset of those whose
    base prime exponents are all even gives ``X**2 == Y**2 (mod n)``, and
    ``gcd(X - Y, n)`` (or the other sign) splits ``n``. The even, perfect square,
    and small factor cases are handled up front; ``None`` is returned when the
    sieve cannot split ``n``, letting ``_factor`` fall back to trial division.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if n % 2 == 0:
        if n == 2:
            return None
        return 2, n // 2
    root = math.isqrt(n)
    if root * root == n:
        return root, root
    if is_prime(n):
        return None
    # Pull out small prime factors first so the sieve only sees nontrivial odd composites.
    for p in _primes_up_to(1000):
        if n % p == 0:
            return p, n // p
    # Start right above sqrt(n) so Q(x) = x^2 - n is positive and as small as possible.
    start = root + 1
    bound = _qs_smoothness_bound(n)
    for attempt in range(3):
        base, small_factor = _qs_factor_base(n, bound)
        if small_factor is not None:
            return small_factor, n // small_factor
        k = len(base)
        if k == 0:
            bound *= 2
            continue
        # Collect more than k relations so the GF(2) matrix has linear dependencies.
        target = k + max(20, k // 5)
        relations = _qs_collect_relations(n=n, base=base, start=start, target=target, max_scan=20_000_000)
        if len(relations) <= k:
            # Too few smooth numbers; widen the factor base and retry.
            bound = int(bound * 1.5) + 1
            continue
        # Convert exponent vectors to parity bitmasks (1 where exponent is odd).
        bit_rows: list[int] = []
        for _, exponents in relations:
            bits = 0
            for j, exponent in enumerate(exponents):
                if exponent % 2:
                    bits |= 1 << j
            bit_rows.append(bits)
        dependencies = _qs_gf2_dependencies(bit_rows)
        if not dependencies:
            bound = int(bound * 1.5) + 1
            continue
        candidates = _qs_dependency_candidates(dependencies)
        for dependency in candidates:
            result = _qs_extract_factor(n, base, relations, dependency)
            if result is not None:
                a, b = result
                return tuple(sorted((a, b)))
        bound = int(bound * 1.5) + 1
    return None


def _primes_up_to(limit: int) -> list[int]:
    """Return every prime up to ``limit`` via a small sieve of Eratosthenes."""
    if limit < 2:
        return []
    sieve = bytearray([1]) * (limit + 1)
    sieve[0] = sieve[1] = 0
    for i in range(2, math.isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = bytearray(len(sieve[i * i :: i]))
    return [i for i, is_prime in enumerate(sieve) if is_prime]


def _factor_pollard_pminus1(n: int) -> tuple[int, int] | None:
    """Find a factor of ``n`` when one factor's (p - 1) is smooth.

    Start with the exponent ``m = 2`` and, each step, fold in the next prime:
    by Fermat's little theorem a factor ``p`` divides ``b**(p-1) - 1`` whenever
    ``p - 1``'s prime factors are all small, so ``gcd(b**m - 1, n)`` grows until
    it reveals one. It gives up quickly if no smooth factor exists rather than
    burning through every exponent.
    """
    if n < 4:
        return None
    # The largest prime factor we will fold into the exponent. Beyond this a
    # factor (if any) cannot be smooth, so further exponents only grow without
    # chance of success. This cap is what makes the "gives up quickly" promise
    # real: without it the loop runs a fixed 250 times and builds a primorial
    # exponent with hundreds of digits for every composite that isn't smooth.
    MAX_PRIME = 1000
    q = 2
    exponent = 1
    while q <= MAX_PRIME:
        b = 2 + exponent % 30  # retune base so we never chase the same power
        d = math.gcd(pow(b, exponent, n) - 1, n)
        if 1 < d < n:
            return d, n // d
        exponent *= q
        q = _next_prime(q)
    return None


# The public methods each ``factor`` knows by name, mapped to the solver that
# implements them.
_SOLVERS: dict[str, Callable[[int], tuple[int, int] | None]] = {
    "fermat": _factor_fermat,
    "pollard_rho": _factor_pollard_rho,
    "pollard_pminus1": _factor_pollard_pminus1,
    "quadratic": _factor_quadratic,
}
