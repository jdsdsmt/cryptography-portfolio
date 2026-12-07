# cipher-toolkit

This is a small Python toolkit and interactive CLI for encrypting, decrypting, and cracking ciphers, along with the number theory and hashing tools used behind them. Each cipher lives in its own module and gets picked up by the CLI once registered.

For the full portfolio writeups, background explanations, and worked examples for each topic, start at the [Project Wiki](https://github.com/jdsdsmt/cryptography-portfolio/wiki).

## Setup

It uses Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync                  # create .venv and install dependencies (numpy)
uv run cipher-toolkit    # start the interactive CLI
uv run tests             # run the test suite (325 tests)
```

You can also run the tests directly with `unittest`:

```bash
python -m unittest discover -s tests -v
```

## Usage

Run `uv run cipher-toolkit` and either pick a cipher (`1`-`10`) or pick `0` for the Math tools menu. Leaving a key prompt blank uses the builtin default (or generates a key for RSA, ElGamal, and One Time Pad).

### Builtin ciphers

| Cipher | Input / Key Format | Notes |
| --- | --- | --- |
| Caesar | Text (letters only in CLI). `key` `0-25` (default `3`) | Shifts each letter by a fixed amount. Cracks by frequency scoring. |
| Affine | Text (letters only in CLI). `a` coprime with 26, `b` (default `a=5, b=8`) | Maps letters as `(a*x + b) mod 26`. Cracks via frequency pairs (falls back to brute force). |
| Diophantine | Encrypt: `"x, y"`. Decrypt: `c`. Crack: `"ax + by = c"` (default `a=2, b=3`) | Solves `a*x + b*y = c` over the integers using `extended_gcd`. |
| Simplified DES | 12 bit binary blocks (`0` and `1`). 9 bit binary `key` (default `111111111`) | 4 round Feistel cipher with 2 S-boxes. Cracks by brute forcing all 512 keys. |
| DES | 16 hex char (64 bit) blocks. 16 hex char `key` (default `FFFFFFFFFFFFFFFF`) | Full 16 round, 64 bit DES with all 8 S-boxes. |
| AES | 32 hex char (128 bit) blocks. 32 hex char `key` (default all zeros) | AES-128 over GF(2^8), 10 rounds. |
| Vigenere | Text. alphabetic keyword `key` (default `LEMON`) | Repeating keyword shifts. Cracks by finding key length (index of coincidence) and column frequencies. |
| One Time Pad | Text mode (letters) or bit XOR mode (`0`/`1` bits with PRBG or LFSR) | Text mode shifts mod 26. PRBG and LFSR modes XOR bits. Prints generated random pads so you can decrypt. |
| ElGamal | Nonnegative integer `m`. key `p g h x` or blank to generate 16 bit keys | Works in `Z_p*` (`m mod p`). Ciphertext format is `(c1, c2)`. |
| RSA | Nonnegative integer `m < n`. key `n e d` / `n e` / `n d` or blank to generate | Textbook RSA using arbitrary precision Python ints. |

### Math tools (`0. Math tools`)

1. `gcd` - Euclidean greatest common divisor of two integers.
2. `extended_gcd` - returns `(gcd, x, y)` such that `a*x + b*y = gcd(a, b)`.
3. `find_mod_inverse` - modular inverse `a^(-1) mod n` (requires `gcd(a, n) == 1` and `n >= 2`).
4. `prime_factors` - trial division prime factorization (`n >= 2`).
5. `factor` - factors a composite integer `n > 1` using `fermat`, `pollard_rho`, `pollard_pminus1`, or `quadratic` (quadratic sieve).
6. `is_prime` - checks primality and prints results from trial division (up to `10^12`), Fermat's test, and Miller-Rabin.
7. `random_prime` - picks a random `b` bit prime in `[2^(b-1), 2^b - 1]` (`b >= 2`).
8. `primitive_root` - checks if `a` is a primitive root modulo `n` (`n >= 2`).
9. `solve_crt` - Chinese Remainder Theorem solver for pairwise coprime moduli (`n1 mod m1 n2 mod m2 ...`).
10. `analyze_frequency` - prints character frequencies for a string, sorted highest to lowest.
11. `differential` - runs the 3 round differential cryptanalysis attack on Simplified DES to recover `K4` and the 9 bit master key.
12. `sha256` - SHA-256 hash of UTF-8 text or hex bytes.
13. `diffie_hellman` - Diffie-Hellman key exchange over `Z_p*` with SHA-256 key derivation (`diffie_hellman.py` also includes `discrete_log_bsgs`).
14. `lfsr_attack` - known-plaintext attack on an LFSR bit-stream cipher via GF(2) Gaussian elimination (`lfsr_attack.py`).

## Adding a new cipher

1. Create `src/cipher_toolkit/<name>.py` implementing the `Cipher` protocol from `cipher_toolkit.ciphers`.
2. Import it and add it in `src/cipher_toolkit/register.py`.
3. Add a CLI handler in `src/cipher_toolkit/cli.py` if it doesn't take plain text, and put tests in `tests/`.

## How it is built

- `src/cipher_toolkit/ciphers.py`: `Cipher` and `CipherConfig` protocols, `CipherConfigImpl`, error classes, and `registry`.
- `src/cipher_toolkit/register.py`: Imports and registers all builtin ciphers.
- `src/cipher_toolkit/cli.py`: Interactive front end for ciphers and math tools.
- `src/cipher_toolkit/cryptomath.py`: `gcd`, `extended_gcd`, `find_mod_inverse`, `solve_crt`, `phi`, primality tests, `random_prime`, `factor`, and primitive root helpers.
- `src/cipher_toolkit/factoring.py`: Fermat, Pollard rho, Pollard `p - 1`, and Quadratic Sieve implementations.
- `src/cipher_toolkit/differential.py`: DDT builder and 3 round differential attack on Simplified DES.
- `src/cipher_toolkit/lfsr_attack.py`: GF(2) linear solver and known-plaintext attack on LFSR bit streams.
- `src/cipher_toolkit/*.py`: Individual cipher, key exchange, and hash modules.
- `tests/`: Unit and CLI tests (`uv run tests`).

## Test Generation

- The tests in the `tests/` folder were generated with collaboration from a self-hosted Ornith-1.5:35b model served using Ollama and harnessed with Claude Code. The model was prompted to generate test cases for each cipher and math tool, ensuring coverage of edge cases and typical usage scenarios. 
