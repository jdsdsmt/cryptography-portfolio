"""Run the test suite. Installed as the ``tests`` console script via ``uv run tests``."""

from __future__ import annotations

import os
import sys
import unittest

# Tests import ``src.cipher_toolkit`` directly, so the project root must be on
# sys.path. The root is the parent of the ``src`` directory.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main() -> int:
    """Discover and run every test, returning a process exit code."""
    loader = unittest.TestLoader()
    suite = loader.discover("tests", pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
