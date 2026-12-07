"""Interactive command line interface for the cipher toolkit.

Run with ``uv run cipher-toolkit``. The flow is:

1. Select a cipher from the registered list.
2. Choose a mode: encrypt, decrypt, or crack.
3. Enter the message (or paste ciphertext).
4. Supply any cipher specific keys.
5. See the result.

The CLI parses input and calls into the cipher registry, so the
cryptography itself lives in the cipher modules and is fully testable.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Sequence

from . import aes, affine, caesar, differential, diophantine, elgamal, full_des, otp, rsa, simple_des, vigenere
from .ciphers import (
    Cipher,
    CipherConfig,
    CipherConfigImpl,
    InvalidParameterError,
    registry,
)
from .cryptomath import (
    extended_gcd,
    factor,
    find_mod_inverse,
    gcd,
    is_prime,
    is_prime_fermat,
    is_prime_miller_rabin,
    is_prime_trial,
    prime_factors,
    primitive_root,
    random_prime,
    solve_crt,
)
from .diffie_hellman import (
    DHParameters,
    compute_shared_secret,
    derive_key_hex,
)
from .diffie_hellman import (
    generate_keypair as generate_dh_keypair,
)
from .diffie_hellman import (
    generate_parameters as generate_dh_parameters,
)
from .frequency import analyze_frequency
from .lfsr_attack import attack_lfsr
from .register import register_all
from .sha256 import sha256, sha256_hex
from .simple_des import BLOCK_LEN

# Only these ciphers operate purely on the character alphabet so the CLI can
# strip everything else and group the alphabet ciphertext. Other ciphers
# handle their own filtering and formatting and must not rely on these helpers.
_ALPHA_CIPHERS = {"Caesar", "Affine"}
_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def _whitelist(text: str) -> str:
    """Drop anything outside the alphabet."""
    return "".join(ch for ch in text if ch in _LETTERS)


def _group(text: str, size: int = 5) -> str:
    """Split ``text`` into space separated chunks of ``size`` characters."""
    return " ".join(text[i : i + size] for i in range(0, len(text), size))


def _group_bits(text: str) -> str:
    """Split a bit string into space separated twelve bit blocks."""
    return _group(text, BLOCK_LEN)


def _prompt(message: str) -> str:
    return input(message).strip()


def _read_message(prompt: str = "Enter message: ") -> str:
    return input(prompt)


def _pick_cipher() -> Cipher | None:
    """Pick a cipher, or return ``None`` for the top level math tools."""
    print("\nAvailable ciphers:")
    for index, name in enumerate(registry.names(), start=1):
        print(f"  {index}. {name}")
    print("  0. Math tools")
    while True:
        choice = _prompt("Select a cipher (number): ")
        if not choice.isdigit():
            print("Please enter a number.")
            continue
        index = int(choice)
        if index == 0:
            return None
        if 1 <= index <= len(registry.names()):
            return registry.get(registry.names()[index - 1])
        print(f"Enter a number between 1 and {len(registry.names())}.")


def _pick_mode(cipher: Cipher) -> str:
    modes = ["encrypt", "decrypt"]
    if cipher.can_crack():
        modes.append("crack")
    print("\nChoose a mode:")
    for index, mode in enumerate(modes, start=1):
        print(f"  {index}. {mode}")
    while True:
        choice = _prompt("Select a mode (number): ")
        if not choice.isdigit():
            print("Please enter a number.")
            continue
        index = int(choice)
        if 1 <= index <= len(modes):
            return modes[index - 1]
        print(f"Enter a number between 1 and {len(modes)}.")


def _make_config(cipher: Cipher, mode: str) -> CipherConfig:
    """Build a cipher's config from key prompts, or use defaults."""
    params: dict[str, object] = {}

    if cipher is caesar.caesar:
        raw = _prompt("Caesar key (shift 0-25, blank = 3): ")
        params["key"] = int(raw) if raw else 3

    elif cipher is affine.affine:
        params["a"] = int(_prompt("Affine 'a' (coprime with 26, blank = 5): ") or 5)
        params["b"] = int(_prompt("Affine 'b' (blank = 8): ") or 8)

    elif cipher is diophantine.diophantine:
        # The coefficients a and b are part of the equation in every mode that
        # uses them. Crack supplies them from the equation string instead.
        if mode in ("decrypt", "encrypt"):
            params["a"] = int(_prompt("Diophantine 'a' (blank = 2): ") or 2)
            params["b"] = int(_prompt("Diophantine 'b' (blank = 3): ") or 3)

    elif cipher is vigenere.vigenere:
        params["key"] = _prompt("Vigenere key (blank = LEMON): ") or "LEMON"

    elif cipher is simple_des.des:
        params["key"] = _prompt("DES key (9 bits, blank = 111111111): ") or "111111111"

    elif cipher is full_des.des:
        params["key"] = (
            _prompt("Full DES key (16 hex chars, blank = FFFFFFFFFFFFFFFF): ")
            or "F" * 16
        )

    elif cipher is aes.aes:
        params["key"] = (
            _prompt("AES-128 key (32 hex chars, blank = 000...0): ")
            or "0" * 32
        )

    return CipherConfigImpl(params)


def _run(cipher: Cipher, mode: str) -> None:
    """Read a message, normalize it, and run one cipher.

    Caesar and Affine are alphabet ciphers, so the CLI whitelists them and
    groups their output. Caesar, Affine, and Vigenere also get case normalization
    (upper for encrypt, lower for decrypt) so the cipher sees uniform input.
    Every other cipher is left exactly as entered, keeping its own characters and
    formatting.
    """
    raw = _read_message()
    is_alpha = cipher.name in _ALPHA_CIPHERS
    is_vigenere = cipher is vigenere.vigenere
    is_encrypt = mode == "encrypt"
    normalize_case = is_alpha or is_vigenere

    # Crack. The alphabet ciphers score on the lowercased stream.
    # The rest keep their text so recovered plaintext still reads naturally.
    if mode == "crack":
        source = _whitelist(raw.lower()) if is_alpha else raw
        candidates = cipher.crack(source)
        if not candidates:
            print("\nNo plaintext could be cracked.")
            return
        print(f"\nCracked '{cipher.name}' candidates:")
        for plaintext, config in candidates:
            if is_alpha:
                print(f"  shift={config.parameters} -> {_group(plaintext.upper())}")
            elif is_vigenere:
                print(f"  key={config.parameters['key']} -> {plaintext}")
            else:
                print(f"  {config.parameters} -> {plaintext}")
        return

    plaintext = (raw.upper() if is_encrypt else raw.lower()) if normalize_case else raw
    config = _make_config(cipher, mode)
    try:
        result = (
            cipher.encrypt(plaintext, config)
            if is_encrypt
            else cipher.decrypt(plaintext, config)
        )
    except InvalidParameterError as exc:
        print(f"\nInvalid parameter: {exc}")
        return
    verb = "Encrypted" if is_encrypt else "Decrypted"
    shown = result.lower() if is_encrypt else result.upper()
    if is_alpha:
        shown = _group(shown)
    print(f"\n{verb} result: {shown}")


def _run_des(cipher: Cipher, mode: str) -> None:
    """Handle the Simplified DES cipher, whose input is a raw bit string.

    DES encrypts and decrypts bit by bit, so the message is filtered to ``0``
    and ``1`` and must be a whole number of twelve bit blocks. Crack brute forces
    the 512 nine bit keys in order.
    """
    bits = _prompt("Enter the DES message as 0s and 1s: ")
    bits = "".join(ch for ch in bits if ch in ("0", "1"))
    if not bits:
        print("\nPlease enter a non-empty string of 0s and 1s.")
        return
    if len(bits) % BLOCK_LEN != 0:
        print(
            f"\nThe message must be a whole number of {BLOCK_LEN}-bit blocks, "
            f"but {len(bits)} bits is not a multiple of {BLOCK_LEN}."
        )
        return

    config = _make_config(cipher, mode)
    try:
        if mode == "crack":
            candidates = cipher.crack(bits)
            print("\nSimplified DES cracked candidates:")
            for plaintext, cand in candidates:
                print(f"  {cand.parameters['key']} -> {_group_bits(plaintext)}")
            return
        result = (
            cipher.encrypt(bits, config)
            if mode == "encrypt"
            else cipher.decrypt(bits, config)
        )
    except InvalidParameterError as exc:
        print(f"\nInvalid parameter: {exc}")
        return
    verb = "Encrypted" if mode == "encrypt" else "Decrypted"
    print(f"\n{verb} result: {_group_bits(result)}")


def _run_full_des(cipher: Cipher, mode: str) -> None:
    """Handle full 64 bit DES, whose message and key are 16 char hex blocks.

    Both the message and the key are hex strings (16 hex digits per 64 bit
    block). Leaving the key blank uses the all ones key ``FFFFFFFFFFFFFFFF``.
    """
    data = _prompt("Enter the DES message as hex (64-bit blocks, 16 hex chars each): ")
    data = data.upper()
    if not data or any(ch not in "0123456789ABCDEF" for ch in data):
        print("\nPlease enter a non-empty string of hexadecimal characters.")
        return
    if len(data) % 16 != 0:
        print(
            f"\nThe message must be a whole number of 64-bit blocks, "
            f"but {len(data)} hex characters is not a multiple of 16."
        )
        return

    config = _make_config(cipher, mode)
    try:
        result = (
            cipher.encrypt(data, config)
            if mode == "encrypt"
            else cipher.decrypt(data, config)
        )
    except InvalidParameterError as exc:
        print(f"\nInvalid parameter: {exc}")
        return
    verb = "Encrypted" if mode == "encrypt" else "Decrypted"
    print(f"\n{verb} result: {result}")


def _run_otp(cipher: Cipher, mode: str) -> None:
    """Handle One-Time Pad in text (mod 26), PRBG bit XOR, or LFSR bit XOR mode.

    Reads the message before generating a random pad so the pad matches the
    message length, and prints the generated pad so the user can decrypt later.
    """
    variant = _prompt(
        "OTP variant - (t)ext [mod-26], (p)rbg bits [XOR], or (l)fsr bits [XOR] [t]: "
    ).lower()

    if variant in ("", "t", "text"):
        raw = _read_message()
        if not raw:
            print("\nPlease enter a non-empty message.")
            return
        key = _prompt("One Time Pad keystream (letters, blank = random): ")
        if not key:
            if mode == "encrypt":
                # Size the random pad to the already read message and print it so
                # the caller actually has the pad needed for decryption.
                key = otp.pad_key(len(raw))
                print(f"Generated random keystream: {key}")
            else:
                key = otp.DEFAULT_KEY
                print(f"No keystream entered; using default '{key}'.")
        try:
            config = otp.Config(key=key)
            result = (
                cipher.encrypt(raw, config)
                if mode == "encrypt"
                else cipher.decrypt(raw, config)
            )
        except InvalidParameterError as exc:
            print(f"\nInvalid parameter: {exc}")
            return
        verb = "Encrypted" if mode == "encrypt" else "Decrypted"
        print(f"\n{verb} result: {result}")
        return

    if variant in ("p", "prbg"):
        # Filter to raw bit characters so spaced bit groups paste cleanly.
        bits = "".join(ch for ch in _prompt("Enter binary message (0s and 1s): ") if ch in ("0", "1"))
        if not bits:
            print("\nPlease enter a non-empty string of 0s and 1s.")
            return
        keystream = "".join(
            ch for ch in _prompt("PRBG bit keystream (blank = random): ") if ch in ("0", "1")
        )
        if not keystream:
            if mode != "encrypt":
                # Decryption cannot invent a random pad; it needs the original one.
                print("\nDecrypting requires the bit keystream used during encryption.")
                return
            keystream = otp.prbg_bits(len(bits))
            print(f"Generated PRBG keystream: {keystream}")
        try:
            result = otp.xor_bits(bits, keystream)
        except ValueError as exc:
            print(f"\n{exc}")
            return
        verb = "Encrypted" if mode == "encrypt" else "Decrypted"
        print(f"\n{verb} bits: {result}")
        return

    if variant in ("l", "lfsr"):
        bits = "".join(ch for ch in _prompt("Enter binary message (0s and 1s): ") if ch in ("0", "1"))
        if not bits:
            print("\nPlease enter a non-empty string of 0s and 1s.")
            return
        seed = "".join(
            ch for ch in _prompt("LFSR seed bits [1001]: ") if ch in ("0", "1")
        ) or "1001"
        raw_taps = _prompt("LFSR 1-based tap positions [1 2]: ") or "1 2"
        try:
            taps = [int(tok) for tok in _SPLIT_RE.split(raw_taps) if tok]
            # The same (seed, taps) pair reproduces the exact keystream for decrypt.
            keystream = otp.lfsr_bits(seed, taps, len(bits))
            print(f"Generated LFSR keystream: {keystream}")
            result = otp.xor_bits(bits, keystream)
        except ValueError as exc:
            print(f"\n{exc}")
            return
        verb = "Encrypted" if mode == "encrypt" else "Decrypted"
        print(f"\n{verb} bits: {result}")
        return

    print(f"\nUnknown OTP variant {variant!r}; enter 't', 'p', or 'l'.")


def _run_aes(cipher: Cipher, mode: str) -> None:
    """Handle AES, whose message and key are hex strings.

    AES encrypts and decrypts 128 bit blocks as bytes, so the message is the
    hex of those bytes and the key is 32 hex chars. The default key is the
    all zero key.
    """
    data = _prompt("Enter the AES message as hex (128-bit blocks): ")
    data = data.lower()
    if not data or any(ch not in "0123456789abcdef" for ch in data):
        print("\nPlease enter a non-empty string of hexadecimal characters.")
        return
    if len(data) % 32 != 0:
        print(
            f"\nThe message must be a whole number of 16-byte blocks, "
            f"but {len(data)} hex characters is not a multiple of 32."
        )
        return

    config = _make_config(cipher, mode)
    try:
        result = (
            cipher.encrypt(data, config)
            if mode == "encrypt"
            else cipher.decrypt(data, config)
        )
    except InvalidParameterError as exc:
        print(f"\nInvalid parameter: {exc}")
        return
    verb = "Encrypted" if mode == "encrypt" else "Decrypted"
    print(f"\n{verb} result: {result}")


def _run_diophantine(cipher: Cipher, mode: str) -> None:
    """Handle the Diophantine solver, whose inputs are points and equations.

    This cipher does not play by the alphabet rules, so it gets its own branch.
    The message the user enters plays a different role depending on the mode:
    a solution point for encrypt, the constant for decrypt, and a full equation
    for crack.
    """
    if mode == "crack":
        try:
            candidates = cipher.crack(_read_message())
        except InvalidParameterError as exc:
            print(f"\nInvalid parameter: {exc}")
            return
        if not candidates:
            print("\nNo solution could be found.")
            return
        print("\nDiophantine solution points (smallest first):")
        for point, _config in candidates:
            print(f"  {point}")
        return

    if mode == "encrypt":
        # "x, y" -> "a*x + b*y = c". The constant is derived, so the
        # coefficients are enough and we prompt for them as the key.
        config = _make_config(cipher, mode)
        try:
            result = cipher.encrypt(_read_message(), config)
        except InvalidParameterError as exc:
            print(f"\nInvalid parameter: {exc}")
            return
        print(f"\nEquation result: {result}")
        return

    # "c" -> the particular and general solution.
    config = _make_config(cipher, mode)
    try:
        result = cipher.decrypt(_read_message(), config)
    except InvalidParameterError as exc:
        print(f"\nInvalid parameter: {exc}")
        return
    print(f"\n{result}")


def _run_elgamal(cipher: Cipher, mode: str) -> None:
    """Handle ElGamal, whose message and key components are decimal integers.

    ElGamal is a public key scheme over Z_p*, so the message is a decimal
    integer mapped as ``m = M mod p`` and the ciphertext is the pair
    ``c1, c2``. Encrypt needs the public key (p, g, h); decrypt needs the
    private key x. The user can supply a key directly or generate one.
    """
    # Supply the key: enter its parts, or generate a fresh keypair.
    choice = _prompt("ElGamal key: paste a key, or generate one (p g h x, blank = generate): ").strip()
    if not choice:
        try:
            p, g, h, x = elgamal.generate_keypair(16)
            print(f"\nGenerated 16-bit keypair: p={p}, g={g}, h={h}, x={x}")
        except ValueError as exc:
            print(f"\n{exc}")
            return
    else:
        try:
            p, g, h, x = map(int, choice.split())
        except ValueError:
            print("\nPlease enter the key as four integers: p g h x")
            return

    if mode == "encrypt":
        config = elgamal.ElGamalConfig(p=p, g=g, h=h)
        message = _prompt("Enter the ElGamal message (decimal integer): ")
        try:
            result = cipher.encrypt(message, config)
        except InvalidParameterError as exc:
            print(f"\nInvalid parameter: {exc}")
            return
        print(f"\nEncrypted result: {result}")
        return

    # decrypt needs the private key.
    config = elgamal.ElGamalConfig(p=p, g=g, h=h, x=x)
    ciphertext = _prompt("Enter the ElGamal ciphertext (e.g. '(51755, 25938)'): ")
    try:
        result = cipher.decrypt(ciphertext, config)
    except InvalidParameterError as exc:
        print(f"\nInvalid parameter: {exc}")
        return
    print(f"\nDecrypted result: {result}")


def _run_rsa(cipher: Cipher, mode: str) -> None:
    """Handle RSA, whose messages and keys are decimal integers.

    Encrypt uses ``(n, e)``; decrypt uses ``(n, d)``. Users may supply either
    ``n e`` / ``n d`` (two integers), ``n e d`` (three integers), or leave the
    prompt blank to generate a fresh 16 bit prime keypair.
    """
    choice = _prompt(
        "RSA key: paste 'n e d' (or 'n e' / 'n d'), blank = generate: "
    ).strip()
    if not choice:
        try:
            n, e, d = rsa.generate_keypair(16)
            print(f"\nGenerated 16-bit-prime keypair: n={n}, e={e}, d={d}")
        except ValueError as exc:
            print(f"\n{exc}")
            return
    else:
        try:
            parts = [int(tok) for tok in choice.split()]
        except ValueError:
            print("\nPlease enter the key as integers: n e d (or n e / n d)")
            return
        if len(parts) == 3:
            n, e, d = parts
        elif len(parts) == 2:
            n = parts[0]
            e = parts[1] if mode == "encrypt" else None
            d = parts[1] if mode == "decrypt" else None
        else:
            print("\nPlease enter the key as two or three integers: n e d (or n e / n d)")
            return

    try:
        config = rsa.RSAConfig(n=n, e=e, d=d)
        if mode == "encrypt":
            message = _prompt("Enter the RSA message (decimal integer): ")
            result = cipher.encrypt(message, config)
            print(f"\nEncrypted result: {result}")
        else:
            ciphertext = _prompt("Enter the RSA ciphertext (decimal integer): ")
            result = cipher.decrypt(ciphertext, config)
            print(f"\nDecrypted result: {result}")
    except InvalidParameterError as exc:
        print(f"\nInvalid parameter: {exc}")


# A regular expression splitting the raw entry of cryptomath tools on commas,
# semicolons, or runs of whitespace, so an entry like "12, 8" works
# and a tuple such as "(1, 2, 3)" pasted from a previous run parses cleanly.
_SPLIT_RE = re.compile(r"[\s,;()]+")

# Variable arity: the minimum number of integer arguments a tool accepts.
# solve_crt uses this, entered as an even count of congruences, so 2 is the
# minimum (one congruence, reduced to itself).
_VAR_ARITY = 2

# The cryptomath tools, in menu order: (name, description, arity). The arity is
# how many integer arguments the tool takes, which is also how many the menu
# prompts for. solve_crt takes a variable even count, entered interleaved as
# "n1 mod m1 n2 mod m2 ...", so its arity is the _VAR_ARITY sentinel below.
_MATH_TOOLS: list[tuple[str, str, int]] = [
    ("gcd", "greatest common divisor of two integers", 2),
    ("extended_gcd", "Bezout coefficients (g, x, y) for gcd", 2),
    ("find_mod_inverse", "modular inverse of a mod n (a must be coprime)", 2),
    ("prime_factors", "prime factorization of an integer (trial division)", 1),
    ("factor", "factor a composite integer (fermat, pollard_rho, pollard_pminus1, quadratic)", _VAR_ARITY),
    ("is_prime", "primality test (trial division, Fermat, Miller-Rabin)", 1),
    ("random_prime", "random prime of a given bit length (b >= 2)", 1),
    ("primitive_root", "check whether a is a primitive root mod n", 2),
    ("solve_crt", "Chinese Remainder Theorem solution (n1 mod m1 n2 mod m2 ...)", _VAR_ARITY),
    ("analyze_frequency", "frequency of each character in a text", _VAR_ARITY),
    ("differential", "differential cryptanalysis attack on Simplified DES (3 rounds)", _VAR_ARITY),
    ("sha256", "SHA-256 cryptographic hash digest", _VAR_ARITY),
    ("diffie_hellman", "Diffie-Hellman discrete-log key exchange", _VAR_ARITY),
    ("lfsr_attack", "Known plaintext attack on an LFSR stream cipher", _VAR_ARITY),
]

# Backends for each tool, given the parsed integer list. solve_crt's values are
# entered interleaved as n1 mod m1 n2 mod m2, so its lambda reads the even
# positions as residues and the odd positions as moduli.
_MATH_BACKENDS: dict[str, Callable[[list[int]], str]] = {
    "gcd": lambda vs: f"gcd({vs[0]}, {vs[1]}) = {gcd(vs[0], vs[1])}",
    "extended_gcd": lambda vs: (
        f"extended_gcd({vs[0]}, {vs[1]}) = {extended_gcd(vs[0], vs[1])}"
    ),
    "find_mod_inverse": lambda vs: (
        f"modular inverse of {vs[0]} mod {vs[1]} = {find_mod_inverse(vs[0], vs[1])}"
    ),
    "prime_factors": lambda vs: f"prime factors of {vs[0]} = {prime_factors(vs[0])}",
    "random_prime": lambda vs: f"random {vs[0]}-bit prime = {random_prime(vs[0])}",
    "primitive_root": lambda vs: (
        f"{vs[0]} is "
        f"{'a primitive' if primitive_root(vs[0], vs[1]) else 'not a primitive'} "
        f"root mod {vs[1]}"
    ),
    "solve_crt": lambda vs: (
        "solve_crt("
        + ", ".join(f"{vs[i]} mod {vs[i + 1]}" for i in range(0, len(vs), 2))
        + ")"
        " = " + str(solve_crt(vs[0::2], vs[1::2]))
    ),
}


def _parse_ints(text: str, n: int) -> list[int]:
    """Return exactly ``n`` integers from ``text``.

    Splits on commas, semicolons, or whitespace and strips parentheses, so an
    entry like "12, 8" works and a tuple such as "(1, 2, 3)" pasted
    from a previous run parses cleanly. Reprompts until the
    count and the values are both usable, so one bad line doesnt crashes the tool.
    """
    tokens = [tok for tok in _SPLIT_RE.split(text) if tok]
    while len(tokens) != n:
        tokens = [
            tok for tok in _SPLIT_RE.split(_prompt(f"Enter {n} integer(s): ")) if tok
        ]
    try:
        return [int(tok) for tok in tokens]
    except ValueError:
        print("Please enter integers.")
        return _parse_ints("", n)


def _parse_even_ints(text: str) -> list[int]:
    """Return an even number of integers from ``text`` (at least two).

    Like ``_parse_ints``, but for ``solve_crt`` which needs a nonzero even
    count, with one congruence per residue/modulus pair, entered interleaved as
    ``n1 mod m1 n2 mod m2 ...``. Reprompts until the count and values are both
    usable, so one bad line doesn't crash the tool.
    """
    tokens = [tok for tok in _SPLIT_RE.split(text) if tok]
    while len(tokens) == 0 or len(tokens) % 2 != 0:
        tokens = [
            tok for tok in _SPLIT_RE.split(_prompt("Enter an even number of integers (>0): ")) if tok
        ]
    try:
        return [int(tok) for tok in tokens]
    except ValueError:
        print("Please enter integers.")
        return _parse_even_ints("")


def _run_math_tool(name: str) -> None:
    """Prompt for the arguments of one cryptomath tool and print its result.

    ``name`` is a tool key from ``_MATH_TOOLS``. Errors are surfaced through the
    tool's own ``ValueError`` (raised inside gcd, the inverse, CRT, etc.), which
    the caller's ``except`` block renders as a message rather than a traceback.
    """
    if name == "analyze_frequency":
        try:
            text = _prompt("Enter text to analyze: ")
            result = analyze_frequency(text)
            if not result:
                print("\nEntered no characters to analyze.")
                return
            print("\nCharacter frequencies (most to least frequent):")
            for char, freq in result.items():
                print(f"  {char!r}: {freq:.4f}")
            print(f"  total characters: {len(text)}")
        except Exception as exc:  # noqa: BLE001 - surface as a message
            print(f"\n{exc}")
        return

    if name == "sha256":
        fmt = _prompt("Input format - (t)ext or (h)ex [t]: ").lower()
        try:
            if fmt in ("", "t", "text"):
                # Read without stripping so trailing/leading spaces affect the digest.
                digest = sha256(_read_message("Enter text to hash: "))
            elif fmt in ("h", "hex"):
                digest = sha256_hex(_prompt("Enter hex bytes to hash: "))
            else:
                print(f"\nUnknown input format {fmt!r}; enter 'text' or 'hex'.")
                return
            print(f"\nSHA-256: {digest}")
        except ValueError as exc:
            print(f"\n{exc}")
        return

    if name == "factor":
        _run_factor()
        return

    if name == "is_prime":
        _run_is_prime()
        return

    if name == "differential":
        _run_differential()
        return

    if name == "diffie_hellman":
        _run_diffie_hellman()
        return

    if name == "lfsr_attack":
        _run_lfsr_attack()
        return

    _, _, arity = next(t for t in _MATH_TOOLS if t[0] == name)
    try:
        # solve_crt takes a variable even count of congruences; every other tool
        # takes exactly its arity.
        if arity == _VAR_ARITY:
            values = _parse_even_ints("")
        else:
            values = _parse_ints("", arity)
        print(f"\n{_MATH_BACKENDS[name](values)}")
    except ValueError as exc:
        print(f"\n{exc}")


def _run_diffie_hellman() -> None:
    """Run an interactive Diffie-Hellman key exchange in generated or manual mode."""
    mode = _prompt("Mode - (g)enerate parameters or (m)anual (p g a b) [g]: ").strip().lower()
    try:
        if mode in ("", "g", "generate"):
            raw_bits = _prompt("Prime bit size [16]: ").strip()
            bit_size = 16 if not raw_bits else int(raw_bits)
            params = generate_dh_parameters(bit_size)
            alice = generate_dh_keypair(params)
            bob = generate_dh_keypair(params)
        elif mode in ("m", "manual"):
            tokens = [t for t in _SPLIT_RE.split(_prompt("Enter p g a b: ").strip()) if t]
            if len(tokens) != 4:
                print("\nPlease enter four integers: p g a b")
                return
            p, g, a, b = (int(token) for token in tokens)
            params = DHParameters(p, g)
            alice = generate_dh_keypair(params, private_key=a)
            bob = generate_dh_keypair(params, private_key=b)
        else:
            print(f"\nUnknown mode {mode!r}; enter 'g' or 'm'.")
            return

        shared_secret = compute_shared_secret(params, alice.private_key, bob.public_key)
        derived = derive_key_hex(shared_secret)
    except ValueError as exc:
        print(f"\n{exc}")
        return

    print(f"\nParameters: p = {params.p}, g = {params.g}")
    print(f"Alice: a = {alice.private_key}, A = {alice.public_key}")
    print(f"Bob:   b = {bob.private_key}, B = {bob.public_key}")
    print(f"Shared secret S = {shared_secret}")
    print(f"Derived key (SHA-256): {derived}")


def _run_lfsr_attack() -> None:
    """Run a known plaintext attack against an LFSR bit stream cipher."""
    # Filter to raw bit characters so spaced bit groups paste cleanly.
    known_plain = "".join(
        ch for ch in _prompt("Enter known plaintext prefix bits (0s and 1s): ") if ch in ("0", "1")
    )
    ciphertext = "".join(
        ch for ch in _prompt("Enter full ciphertext bits (0s and 1s): ") if ch in ("0", "1")
    )

    # Parse an optional LFSR degree, leaving blank to scan automatically.
    raw_degree = _prompt("LFSR degree m (blank = auto-detect): ").strip()
    degree: int | None = None
    if raw_degree:
        try:
            degree = int(raw_degree)
        except ValueError:
            print("\nDegree m must be a positive integer.")
            return

    # Recover the LFSR parameters and print the decrypted plaintext.
    try:
        result = attack_lfsr(known_plain, ciphertext, degree=degree)
    except ValueError as exc:
        print(f"\n{exc}")
        return

    print(f"\nRecovered LFSR degree: {result.degree}")
    print(f"Recovered seed: {result.seed}")
    print(f"Recovered taps: {result.taps}")
    print(f"Recovered keystream: {result.keystream}")
    print(f"Decrypted plaintext: {result.plaintext}")


def _run_factor() -> None:
    """Ask for a composite number and factoring method, then print its prime factors."""
    try:
        (n,) = _parse_ints(_prompt("Enter composite integer n (> 1): "), 1)
        method = (
            _prompt("Method (fermat, pollard_rho, pollard_pminus1, quadratic) [pollard_rho]: ")
            .lower()
            or "pollard_rho"
        )
        factors = factor(n, method)
        print(f"\nfactor({n}, {method!r}) = {factors}")
    except ValueError as exc:
        print(f"\n{exc}")


def _run_is_prime() -> None:
    """Test an integer for primality and show results for all three tests."""
    (n,) = _parse_ints(_prompt("Enter integer n to test for primality: "), 1)
    overall = is_prime(n)
    # Trial division gets slow on big inputs, so skip it past 10^12.
    trial_result = str(is_prime_trial(n)) if n <= 10**12 else "skipped (n > 10^12)"
    fermat_result = is_prime_fermat(n)
    mr_result = is_prime_miller_rabin(n)
    print(f"\nis_prime({n}) = {overall}")
    print(f"  Trial division: {trial_result}")
    print(f"  Fermat test:    {fermat_result}")
    print(f"  Miller-Rabin:   {mr_result}")


def _run_differential() -> None:
    """Run the 3 round differential attack on Simplified DES.

    Builds chosen plaintext pairs with the same right half ``R0``, recovers the
    8 bit last round key ``K4``, and tests known pairs to find the 9th bit of
    the master key.
    """
    key_str = _prompt("9-bit target master key [110101100]: ") or "110101100"
    if len(key_str) != simple_des.KEY_LEN or set(key_str) - {"0", "1"}:
        print(f"\nMaster key must be {simple_des.KEY_LEN} bits of 0 and 1.")
        return
    raw_right = _prompt("Fixed 6-bit right half R0 (0..63) [0]: ")
    raw_count = _prompt("Number of chosen plaintexts (2..64) [64]: ")
    try:
        right_half = int(raw_right) if raw_right else 0
        count = int(raw_count) if raw_count else 64
    except ValueError:
        print("\nPlease enter integers for R0 and plaintext count.")
        return
    if not (0 <= right_half < (1 << simple_des.HALF_LEN)):
        print(f"\nR0 must be in 0..{(1 << simple_des.HALF_LEN) - 1}.")
        return
    if not (2 <= count <= (1 << simple_des.HALF_LEN)):
        print(f"\nPlaintext count must be in 2..{1 << simple_des.HALF_LEN}.")
        return

    master_int = int(key_str, 2)
    round_keys = simple_des.DES._round_keys(key_str)
    plaintexts = differential.generate_pairs(right_half, count)
    recovered_k4 = differential.recover_last_round_key(plaintexts, round_keys)
    true_k4 = int(differential.round_key(master_int, 3), 2)

    print(f"\nTrue 8-bit last round key K4:      {true_k4:08b} ({true_k4})")
    if recovered_k4 is None:
        print("Could not recover K4 from the supplied pairs.")
        return
    print(f"Recovered 8-bit last round key K4: {recovered_k4:08b} ({recovered_k4})")

    # K4 only gives 8 of the 9 master key bits, so check a few full pairs for the last bit.
    known_pairs = [(p, differential.encrypt_block(p, round_keys)) for p in (1, 123, 2024, 4095)]
    candidates = differential.recover_master_key(recovered_k4, known_pairs)
    formatted = [f"{cand:09b} ({cand})" for cand in candidates]
    print(f"Recovered master key candidate(s): {formatted}")
    print(f"Matches true master key {key_str}: {master_int in candidates}")


def _run_math_menu() -> None:
    """Walk through the cryptomath tools, one per pass, until the user quits."""
    while True:
        print("\n=== Math tools ===")
        for index, (_name, description, _arity) in enumerate(_MATH_TOOLS, start=1):
            print(f"  {index}. {description}")
        print("  0. Back")
        choice = _prompt("Select a tool (number): ")
        if not choice.isdigit():
            print("Please enter a number.")
            continue
        index = int(choice)
        if index == 0:
            return
        if 1 <= index <= len(_MATH_TOOLS):
            name, _description, _arity = _MATH_TOOLS[index - 1]
            _run_math_tool(name)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    register_all()
    while True:
        print("=== Cipher Toolkit ===")
        try:
            cipher = _pick_cipher()
            if cipher is None:
                _run_math_menu()
                continue
            mode = _pick_mode(cipher)
            if cipher is diophantine.diophantine:
                _run_diophantine(cipher, mode)
            elif cipher is simple_des.des:
                _run_des(cipher, mode)
            elif cipher is full_des.des:
                _run_full_des(cipher, mode)
            elif cipher is aes.aes:
                _run_aes(cipher, mode)
            elif cipher is otp.otp:
                _run_otp(cipher, mode)
            elif cipher is elgamal.elgamal:
                _run_elgamal(cipher, mode)
            elif cipher is rsa.rsa:
                _run_rsa(cipher, mode)
            else:
                _run(cipher, mode)
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return 0
        except InvalidParameterError as exc:
            print(f"\nError: {exc}")
            return 1
        print("\nReturn to the main menu? (y/N): ")
        if _prompt("").lower() not in ("y", "yes"):
            return 0


if __name__ == "__main__":
    sys.exit(main())
