# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_EXL3_NATIVE=<index.json>: experts taken from their native MXFP4 records instead of the EXL3 bank.

The index names a packed576 pack (expert_pack576), the experts to take from it in each layer, and for each of the
four cards the digest of that card's quarter of them. Such an expert is on all four cards and leaves the EXL3 bank
of the card that held it. Neither the pack nor the banks on the drive change.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from .pack import INTER, LOCAL, Assignment, Bank, H, is_sha256

# (layer, rank) -> expert -> (file, record in it)
Places: TypeAlias = dict[tuple[int, int], dict[int, tuple[str, int]]]
FORMAT = "exl3-native-v1"
COMPACT = "atlas-1214-native-compact-v1"
PACK_FORMAT = "nvfp4-8r-mxfp4-v3-packed576"
RECORD = 4_700_160  # expert_pack576.Layout.PACKED.record_bytes: one card's quarter of an expert
EXPERTS, LAYERS, RANKS = 384, 40, 4


@dataclass(frozen=True, slots=True)
class NativeLayer:
    """The native experts of one layer, ascending, and for each card the digest of their records in that order."""

    ids: tuple[int, ...]
    sha256: tuple[str, str, str, str]

    @property
    def whole(self) -> bool:
        return len(self.ids) == EXPERTS


@dataclass(frozen=True, slots=True)
class NativeBank:
    index: Path
    packs: Path
    places: Places
    layers: Mapping[int, NativeLayer]  # only layers that have native experts
    compact: bool = False


def read_places(packs: Path, manifest_sha256: str | None = None) -> Places:
    data = (packs / "manifest.json").read_bytes()
    if manifest_sha256 is not None and hashlib.sha256(data).hexdigest() != manifest_sha256:
        raise ValueError(f"{packs}/manifest.json is not the pack the index was made from")
    manifest = json.loads(data)
    if manifest["format"] != PACK_FORMAT or manifest["record_bytes_after"] != RECORD:
        raise ValueError(f"{packs}/manifest.json is not an {PACK_FORMAT} manifest")
    places: Places = {}
    for row in manifest["files"]:
        stem = row["name"].split("-")  # Lnn-r{rank}-{hot,cold}.bin
        own = places.setdefault((int(stem[0][1:]), int(stem[1][1:])), {})
        for i, e in enumerate(row["expert_ids"]):
            if e in own:
                raise ValueError(f"{packs}/{row['name']}: expert {e} twice")
            own[e] = (row["name"], i)
    if len(places) != LAYERS * RANKS or any(set(own) != set(range(EXPERTS)) for own in places.values()):
        raise ValueError(f"{packs}: needs all {EXPERTS} experts of {LAYERS} layers on {RANKS} cards")
    return places


def check_ids(layer: int, ids: tuple[int, ...], assignment: Assignment) -> None:
    """All 384, or so many that every card keeps an EXL3 expert: its kernels are not tested on an empty bank."""
    if not ids or any(type(e) is not int for e in ids) or list(ids) != sorted(set(ids)) or not 0 <= ids[0] <= ids[-1] < EXPERTS:
        raise ValueError(f"L{layer}: native experts must be distinct ids in 0..383, ascending")
    chosen = set(ids)
    if len(ids) < EXPERTS and any(chosen.issuperset(own) for own in assignment[layer]):
        raise ValueError(f"L{layer}: a card would keep no EXL3 expert; take all 384 or leave it one")


def _canonical(data: object) -> bytes:
    return (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _compact(index: Path, layers: Mapping[int, NativeLayer], manifest_sha256: str) -> NativeBank:
    """One file per layer and card, in index order. Derive every path and offset, never take them from the manifest."""
    packs = index.parent / "packed576"
    manifest = packs / "manifest.json"
    if packs.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"{manifest}: expected a local compact manifest")
    body = manifest.read_bytes()
    if hashlib.sha256(body).hexdigest() != manifest_sha256:
        raise ValueError(f"{manifest} differs from {index}")
    places: Places = {}
    files = []
    for layer, row in sorted(layers.items()):
        size = len(row.ids) * RECORD
        for rank, digest in enumerate(row.sha256):
            name = f"L{layer:02d}-r{rank}-hot.bin"
            path = packs / name
            # Only record files may be symlinks. Both checks follow them to the target.
            if not is_sha256(digest) or not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"{path}: invalid compact record file or digest")
            files.append({"name": name, "ids": row.ids, "bytes": size, "sha256": digest})
            places[layer, rank] = {e: (name, i) for i, e in enumerate(row.ids)}
    if body != _canonical({"format": COMPACT, "record_bytes": RECORD, "files": files}):
        raise ValueError(f"{manifest} does not match the selected experts and digests")
    return NativeBank(index, packs, places, layers, compact=True)


def parse(index: Path, assignment: Assignment) -> NativeBank:
    if not stat.S_ISREG(index.stat().st_mode):
        raise ValueError(f"{index}: expected a regular index file")
    raw = index.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("format") not in (FORMAT, COMPACT):
        raise ValueError(f"{index} is not a native bank index")
    compact = data["format"] == COMPACT
    if compact:
        if index.is_symlink() or raw != _canonical(data):
            raise ValueError(f"{index}: expected canonical JSON in a non-symlink index")
        if set(data) != {"format", "layers", "manifest_sha256"} or not isinstance(data["layers"], dict):
            raise ValueError(f"{index}: invalid compact index fields")
    layers = {}
    for name, row in data["layers"].items():
        if compact and (
            not isinstance(row, dict) or set(row) != {"ids", "sha256"}
            or not isinstance(row["ids"], list) or not isinstance(row["sha256"], list)
        ):
            raise ValueError(f"{index}: malformed compact layer {name!r}")
        layer, digests = int(name), tuple(row["sha256"])
        if name != str(layer) or not 0 <= layer < LAYERS:
            raise ValueError(f"{index}: no layer {name!r}")
        if len(digests) != RANKS or any(not isinstance(d, str) or len(d) != 64 for d in digests):
            raise ValueError(f"{index}: L{layer} needs {RANKS} digests")
        found = NativeLayer(tuple(row["ids"]), cast(tuple[str, str, str, str], digests))
        check_ids(layer, found.ids, assignment)
        layers[layer] = found
    if not layers:
        raise ValueError(f"{index} names no native expert")
    if compact:
        return _compact(index, layers, data["manifest_sha256"])
    packs = Path(data["packs"]).resolve(strict=True)
    return NativeBank(index, packs, read_places(packs, data["manifest_sha256"]), layers)


def gather(packs: Path, places: Places, layer: int, rank: int, ids: tuple[int, ...]) -> NDArray[np.uint8]:
    """[len(ids), RECORD]: the card's quarter of these experts, in this order."""
    own = places[layer, rank]
    out = np.empty((len(ids), RECORD), np.uint8)
    maps: dict[str, NDArray[np.uint8]] = {}
    for i, e in enumerate(ids):
        name, record = own[e]
        if name not in maps:
            maps[name] = np.memmap(packs / name, np.uint8, mode="r").reshape(-1, RECORD)
        out[i] = maps[name][record]
    return out


def read_records(bank: NativeBank, layer: int, rank: int) -> NDArray[np.uint8]:
    row = bank.layers[layer]
    if bank.compact:
        name, _ = bank.places[layer, rank][row.ids[0]]
        path = bank.packs / name
        size = len(row.ids) * RECORD
        # A link could even point to a FIFO now. Do not block before checking the opened target.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                raise ValueError(f"{path}: expected a regular file of {size} bytes")
            flat = np.fromfile(f, np.uint8, count=size)
            if flat.size != size or os.fstat(f.fileno()).st_size != size:
                raise ValueError(f"{path}: truncated or changed compact records")
        records = flat.reshape(len(row.ids), RECORD)
    else:
        records = gather(bank.packs, bank.places, layer, rank, row.ids)
    if hashlib.sha256(records).hexdigest() != row.sha256[rank]:
        raise ValueError(f"L{layer} card {rank}: the native records differ from {bank.index}")
    return records


def without(bank: Bank, ids: tuple[int, ...]) -> Bank:
    """This card's EXL3 bank without experts `ids`. The kernels' strides stay those of 96 experts: places
    after the last kept one are never read (no route's map leads there) and hold width 2, offset 0."""
    local = cast(NDArray[np.int32], bank["local"])
    gone = set(ids)
    kept = sorted((e for e in range(EXPERTS) if local[e] >= 0 and e not in gone), key=lambda e: int(local[e]))
    if not kept:
        raise ValueError("no EXL3 expert left on this card")
    out: Bank = {
        "local": np.full_like(local, -1),
        "bits": np.full_like(bank["bits"], 2),
        "off": np.zeros_like(bank["off"]),
        "scales": np.zeros_like(bank["scales"]),
    }
    pieces, start = [], 0
    for place, e in enumerate(kept):
        old = int(local[e])
        out["local"][e] = place
        out["bits"][:, place] = bank["bits"][:, old]
        out["scales"][:, place] = bank["scales"][:, old]
    for j in range(3):
        for place, e in enumerate(kept):
            old = int(local[e])
            length = int(bank["bits"][int(j == 2), old]) * (H * INTER // 16)
            first = int(bank["off"][j, old]) * 2
            out["off"][j, place] = start // 2
            pieces.append(bank["tr"][first : first + length])
            start += length
    out["tr"] = np.concatenate(pieces)
    if len(kept) > LOCAL or start != out["tr"].size:
        raise ValueError("wrong EXL3 bank")
    return out
