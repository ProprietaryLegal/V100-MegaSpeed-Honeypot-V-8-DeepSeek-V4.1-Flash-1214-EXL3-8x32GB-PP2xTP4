# SPDX-License-Identifier: Apache-2.0
"""Make a separate serving copy of the published model. Never move or edit the download."""

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "config"
FORMAT = "atlas-1214-native-compact-v1"
RECORD = 4_700_160


def stage(name: str) -> int:
    if name in ("engram.bin", "engram.json"):
        return 2
    if layer := re.match(r"(?:parts|packed576)/L(\d\d)-", name):
        return int(int(layer[1]) >= 20)
    return int(name.startswith(("drafter/", "coarse-head/")) or name == "parts/index-p.json")


def encoded(obj: dict) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n").encode()


def plan():
    """All lengths and digests come from the checkout, never the copy being made."""
    files = {}
    for line in (CONFIG / "model.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            _, _, _, name, size, sha = line.split()
            if Path(name).is_absolute() or ".." in Path(name).parts or name in files:
                raise ValueError(f"bad model path: {name}")
            files[name] = (int(size), sha, None)
    layers = json.loads((CONFIG / "official-experts.json").read_bytes())["layers"]
    ranks = []
    for layer, row in sorted(layers.items(), key=lambda item: int(item[0])):
        ids = row["ids"]
        if not ids or sorted(set(ids)) != ids or not 0 <= ids[0] <= ids[-1] < 384 or len(row["sha256"]) != 4:
            raise ValueError(f"invalid native layer {layer}")
        for rank, sha in enumerate(row["sha256"]):
            name = f"L{int(layer):02d}-r{rank}-hot.bin"
            size = len(ids) * RECORD
            files[f"packed576/{name}"] = (size, sha, ids)
            ranks.append(dict(name=name, ids=ids, bytes=size, sha256=sha))
    manifest = encoded(dict(format=FORMAT, record_bytes=RECORD, files=ranks))
    index = encoded(dict(format=FORMAT, layers=layers, manifest_sha256=hashlib.sha256(manifest).hexdigest()))
    version = hashlib.sha256()
    for name in ("converted.sha256", "experts.sha256", "official-experts.json"):
        version.update((CONFIG / name).read_bytes())
    return files, {"packed576/manifest.json": manifest, "official-experts.json": index,
                   "complete": (version.hexdigest() + "\n").encode()}


def check(model: Path) -> None:
    """Startup check: metadata and lengths only. Workers still verify the expert digests."""
    files, metadata = plan()
    for name, expected in metadata.items():
        if (model / name).read_bytes() != expected:
            raise ValueError(f"{model / name}: wrong SSD layout or model version")
    for name, (size, _, _) in files.items():
        path = model / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"{path}: missing or wrong size")


def copy(src: Path, path: Path, size: int, expected: str, ids: list[int] | None) -> None:
    """One pass over the selected bytes. The sparse source keeps its original offsets."""
    if not src.is_file() or src.stat().st_size != (384 * RECORD if ids is not None else size):
        raise ValueError(f"{src}: missing or wrong size")
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with src.open("rb") as inp, path.open("xb") as out:
        if ids is None:
            while data := inp.read(4 << 20):
                out.write(data)
                digest.update(data)
        else:
            for expert in ids:
                inp.seek(expert * RECORD)
                data = inp.read(RECORD)
                out.write(data)
                digest.update(data)
        if out.tell() != size or digest.hexdigest() != expected:
            raise ValueError(f"{src}: size or SHA256 mismatch")
        os.fchmod(out.fileno(), 0o400)


def build(source: Path, model: Path, pp1: Path | None, engram: Path | None, apply: bool) -> None:
    files, metadata = plan()
    drives = (model, pp1 or model, engram or model)
    required = Counter()
    for name, (size, _, _) in files.items():
        required[drives[stage(name)]] += size
    space = Counter()
    for root, size in required.items():
        print(f"{root}: {size:,} payload bytes")
        if root.exists() or root.is_symlink() or any(p in root.parents for p in (source, *required)):
            raise ValueError(f"{root}: use new, non-nested directories outside the source")
        dev = root.parent.stat().st_dev
        space[dev] += size
        if apply and space[dev] > shutil.disk_usage(root.parent).free:
            raise ValueError(f"not enough free space on the drive of {root}")
    if not apply:
        print("Plan only. Add --apply to copy and verify these files.")
        return
    if (source / "complete").read_bytes() != metadata["complete"]:
        raise ValueError("start from the completed download of this model version")
    model.mkdir(mode=0o700)
    (model / ".ssd-layout").touch(exist_ok=False)  # even an interrupted copy is not a download target
    for root in required:
        if root != model:
            root.mkdir(mode=0o700)
    for name, (size, sha, ids) in files.items():
        path = drives[stage(name)] / name
        src = source / (f"official/{path.name}" if ids is not None else name)
        copy(src, path, size, sha, ids)
        if path != model / name:
            (model / name).parent.mkdir(parents=True, exist_ok=True)
            (model / name).symlink_to(path)
    for name, data in metadata.items():  # complete is last, only after every digest passed
        with (model / name).open("xb") as out:
            out.write(data)
    print(f"Verified {len(files)} files. Set MODEL_DIR={model} in config/settings.env")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="original model, or the serving copy with --check")
    parser.add_argument("model", type=Path, nargs="?", help="new MODEL_DIR on the first drive")
    parser.add_argument("--pp1", type=Path, help="new directory for layers 20–39 and the drafter")
    parser.add_argument("--engram", type=Path, help="new directory for the two Engram files")
    parser.add_argument("--apply", action="store_true", help="copy the files; otherwise only show space needed")
    parser.add_argument("--check", action="store_true", help="check an existing layout without copying")
    args = parser.parse_args()
    if args.check:
        if args.model or args.pp1 or args.engram or args.apply:
            parser.error("--check takes just the serving directory")
        check(args.source)
    else:
        if not args.model:
            parser.error("give the original and the new directory")
        def destination(path: Path) -> Path:
            return path.parent.resolve(strict=True) / path.name
        build(args.source.resolve(), destination(args.model), args.pp1 and destination(args.pp1),
              args.engram and destination(args.engram), args.apply)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"ssd_layout: {error}") from None
