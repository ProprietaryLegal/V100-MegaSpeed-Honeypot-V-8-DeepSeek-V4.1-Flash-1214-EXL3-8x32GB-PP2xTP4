# SPDX-License-Identifier: Apache-2.0
"""CPU-only conformance test for both Engram reader entry points."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TESTS = Path(__file__).resolve().parent
READER = TESTS.parent / "kernels/v41lk23/engram_reader.cpp"


class EngramReader(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux" and shutil.which("g++"), "requires Linux and g++")
    def test_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([
                "g++", "-std=c++17", "-O2", "-pthread", TESTS / "engram_reader.cpp", READER,
                "-Wl,--wrap=preadv2,--wrap=pread", "-o", "reader",
            ], cwd=folder, check=True, timeout=90)
            subprocess.run(["./reader"], cwd=folder, check=True, timeout=45)


if __name__ == "__main__":
    unittest.main()
