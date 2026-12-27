#!/usr/bin/env python3
"""template.py OUT: the front of this build's own dense GGUF, from config/template.gguf.xz, as a file of full size with a hole behind it.

It holds the metadata, the tensor names, shapes and types, and four integer tables of the Engram hash, 6 MB in all, and no weight. A reader of GGUF
files sees a whole file; the weights in it read as zeros, and the conversion never reads them. Nothing is downloaded.
"""
import lzma
import sys
from pathlib import Path

FRONT = Path(__file__).resolve().parents[1] / "config/template.gguf.xz"
SIZE = 7_474_911_680  # of dense.gguf


def main() -> None:
    with Path(sys.argv[1]).open("wb") as f:
        f.write(lzma.decompress(FRONT.read_bytes()))
        f.truncate(SIZE)
    print("template: 6 MB from this repository")


try:
    main()
except OSError as error:  # a full drive, a missing file
    sys.exit(f"template.py: {error}; start scripts/convert.sh again")
