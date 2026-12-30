# SPDX-License-Identifier: Apache-2.0
"""Read a split bank once, hashing the same bytes that go to the card.

Only the trellis needs a ring. The tables and scales stay on the host for
Parts.upload. No part of the layer is returned until the whole file checks out.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch

from . import native_bank, pack, split, stretch

_WINDOW, _STEP = 176 << 20, 2 << 20  # read-ahead per rank and size of each hint
_TYPES = {"int64": "I64", "int32": "I32", "float16": "F16"}


def eligible(banks: split.SplitBanks | None, layer: int, gone: frozenset[int]) -> bool:
    """The file already omits the native experts: split.without is the identity."""
    return (
        np.little_endian
        and banks is not None
        and banks.left_out.get(layer) == gone
        and len(gone) < pack.EXPERTS
    )


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate key in split bank header")
    return fields


def _header(
    f: BinaryIO, path: Path, size: int, plan: str, bank: pack.Bank, words: int
) -> tuple[bytes, list[str]]:
    """Allow any tensor order, but take every shape and byte count from the plan."""
    fields = {
        k: (_TYPES[t.dtype.name], list(t.shape), t.nbytes) for k, t in bank.items()
    }
    fields["tr"] = ("I16", [words], 2 * words)
    prefix = f.read(8)
    length = int.from_bytes(prefix, "little")
    payload = sum(n for _, _, n in fields.values())
    if len(prefix) != 8 or not 0 < length <= 64 << 10 or 8 + length + payload != size:
        raise ValueError(f"{path}: wrong split bank size")
    raw = f.read(length)
    if len(raw) != length or not raw.startswith(b"{"):
        raise ValueError(f"{path}: invalid split bank header")
    header = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    said = header.pop("__metadata__", None)
    if (
        not isinstance(said, dict)
        or not all(isinstance(v, str) for v in said.values())
        or said.get("format") != split.SPLIT
        or said.get("plan") != plan
        or said.get("key") != path.name
        or header.keys() != fields.keys()
    ):
        raise ValueError(f"{path}: not a split bank of this plan")

    spans = []
    for name, (dtype, shape, count) in fields.items():
        entry = header[name]
        if not isinstance(entry, dict) or set(entry) != {
            "dtype",
            "shape",
            "data_offsets",
        }:
            raise ValueError(f"{path}: invalid entry for {name}")
        offsets = entry["data_offsets"]
        if (
            entry["dtype"] != dtype
            or entry["shape"] != shape
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(n) is not int for n in entry["shape"] + offsets)
            or offsets[1] - offsets[0] != count
        ):
            raise ValueError(f"{path}: invalid type, shape or extent for {name}")
        spans.append((*offsets, name))
    spans.sort()
    cursor = 0
    for start, stop, name in spans:
        if start != cursor:
            raise ValueError(f"{path}: gap or overlap at {name}")
        cursor = stop
    return prefix + raw, [name for _, _, name in spans]


def _fill(f: BinaryIO, buf: memoryview) -> None:
    while buf:
        n = f.readinto(buf)
        if not n:
            raise ValueError(f"{f.name}: truncated split bank")
        buf = buf[n:]


def _hint(fd: int, start: int, end: int) -> None:
    while start < end:
        n = min(_STEP, end - start)
        os.posix_fadvise(fd, start, n, os.POSIX_FADV_WILLNEED)
        start += n


class _Prefix:
    """The next file in this rank's upload order. Sparse packs have holes to skip."""

    def __init__(self, path: Path, records: list[int] | None = None) -> None:
        self.path, self.records = path, records
        self.sent = 0
        self.finished = False

    def request(self, limit: int) -> None:
        if self.finished or limit <= self.sent:
            return
        try:
            fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    self.finished = True
                    return
                if self.records is None:
                    end = min(limit, info.st_size)
                    _hint(fd, self.sent, end)
                    self.sent, self.finished = end, end == info.st_size
                else:
                    width = native_bank.RECORD
                    end = min(limit, len(self.records) * width)
                    while self.sent < end:
                        i, offset = divmod(self.sent, width)
                        start = self.records[i] * width + offset
                        n = min(end - self.sent, width - offset)
                        _hint(fd, start, min(info.st_size, start + n))
                        self.sent += n
                    self.finished = end == len(self.records) * width
            finally:
                os.close(fd)
        except (AttributeError, OSError):
            # Only the real read may reject a bank. A hint never replaces it.
            self.finished = True


def _chunks(
    f: BinaryIO, size: int, chunk: int, sent: int, following: _Prefix | None
) -> Iterator[int]:
    """Spend the unused tail of the same window on the next file, not a second window."""
    start = f.tell()
    ahead = max(start, sent)
    eof = os.fstat(f.fileno()).st_size
    for at in range(0, size, chunk):
        limit = start + at + _WINDOW
        end = min(start + size, limit)
        try:
            _hint(f.fileno(), ahead, end)
        except (AttributeError, OSError):
            ahead = start + size
        ahead = max(ahead, end)
        if following is not None and limit > eof:
            following.request(limit - eof)
        yield at


class Ring:
    """One rank's buffers for successive banks on the current stream."""

    def __init__(
        self, device: torch.device, slots: int = 4, chunk_bytes: int = 16 << 20
    ) -> None:
        if device.type not in ("cuda", "cpu") or any(
            type(n) is not int or n < 1 for n in (slots, chunk_bytes)
        ):
            raise ValueError("EXL3 ring needs a CUDA or CPU device and positive sizes")
        self.device, self.slots, self.chunk = device, slots, chunk_bytes
        self._splits: dict[int, _Prefix] = {}
        self._following: dict[int, _Prefix] = {}

    def plan(
        self, banks: split.SplitBanks, native: native_bank.NativeBank | None,
        rank: int, order: list[int | None],
    ) -> None:
        """None marks an ordinary layer. Never look through it or past this stage."""
        self._splits = {
            n: _Prefix(pack.bank_path(banks.root, n, rank)) for n in order if n is not None
        }
        self._following.clear()
        for layer, nxt in zip(order, order[1:]):
            if layer is None or nxt is None:
                continue
            if native is None or nxt not in native.layers:
                self._following[layer] = self._splits[nxt]
                continue
            places = native.places[nxt, rank]
            ids = native.layers[nxt].ids
            name, _ = places[ids[0]]
            # Only hint the first pack, in the same order as gather().
            records = []
            for expert in ids:
                file, record = places[expert]
                if file != name:
                    break
                records.append(record)
            self._following[layer] = _Prefix(native.packs / name, records)

    def native_read(self, layer: int) -> None:
        """Start the split file while the verified native records go to the card."""
        if layer in self._splits:
            self._splits[layer].request(_WINDOW)

    def __enter__(self) -> Ring:
        cuda = self.device.type == "cuda"
        self.events = [torch.cuda.Event() for _ in range(self.slots)] if cuda else []
        self.host = torch.empty(
            (self.slots, self.chunk), dtype=torch.uint8, device="cpu", pin_memory=cuda
        )
        # A single worker updates each file's digest in read order.
        self.worker = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, *exc: object) -> None:
        self.worker.shutdown()
        del self.host, self.events

    def _words(
        self, f: BinaryIO, tr: torch.Tensor, update: Callable[[memoryview], None], layer: int
    ) -> None:
        dst = tr.view(torch.uint8)
        sent = self._splits[layer].sent if layer in self._splits else 0
        chunks = _chunks(f, len(dst), self.chunk, sent, self._following.get(layer))
        pending: dict[int, Future[None]] = {}
        try:
            for index, at in enumerate(chunks):
                slot = index % self.slots
                # Neither SHA nor the card may still be reading this slot.
                if slot in pending:
                    pending[slot].result()
                    if self.events:
                        self.events[slot].synchronize()
                out = dst[at : at + self.chunk]
                src = self.host[slot, : len(out)]
                buf = memoryview(src.numpy())
                _fill(f, buf)
                pending[slot] = self.worker.submit(update, buf)
                out.copy_(src, non_blocking=True)
                if self.events:
                    self.events[slot].record(torch.cuda.current_stream(self.device))
        finally:
            wait(pending.values())
        for job in pending.values():
            job.result()

    def read(
        self,
        banks: split.SplitBanks,
        layer: int,
        rank: int,
        bits: pack.Layer,
        room: stretch.Stretch | None = None,
    ) -> tuple[pack.Bank, torch.Tensor]:
        """Return the host fields and the verified words in their final allocation."""
        if room is not None and room.memory.device != self.device:
            raise ValueError("EXL3 ring and stretch must be on the same device")
        path = pack.bank_path(banks.root, layer, rank)
        bank, words = split.layout(bits, rank, banks.left_out[layer])
        expected = banks.sha256[layer][rank]
        if not np.little_endian or not pack.is_sha256(expected):
            raise ValueError(f"{path}: need little-endian words and a SHA256 digest")
        bank["scales"] = np.empty((3, len(bank["blocks"]), split.PITCH), np.float16)
        stream = torch.cuda.current_stream(self.device) if self.events else None
        mark = room.taken if room is not None else 0
        tr = None
        try:
            with path.open("rb") as f:
                before = os.fstat(f.fileno())
                if not stat.S_ISREG(before.st_mode):
                    raise ValueError(f"{path}: expected a regular file")
                header, order = _header(
                    f, path, before.st_size, banks.plan, bank, words
                )
                digest = hashlib.sha256(header)
                for name in order:
                    if name == "tr":
                        tr = stretch.empty((words,), torch.int16, self.device, room)
                        self._words(f, tr, digest.update, layer)
                    elif name == "scales":
                        scales = bank[name]
                        _fill(f, memoryview(scales).cast("B"))
                        digest.update(scales)
                        if not np.isfinite(scales).all():
                            raise ValueError(f"{path}: non-finite scales")
                    else:
                        data = f.read(bank[name].nbytes)
                        if data != bank[name].tobytes():
                            raise ValueError(f"{path}: {name} differs from the plan")
                        digest.update(data)
                if (actual := digest.hexdigest()) != expected:
                    raise ValueError(f"{path}: SHA256 {actual}, expected {expected}")
                after = os.fstat(f.fileno())
                if (
                    not os.path.samestat(before, path.stat())
                    or before.st_size != after.st_size
                    or before.st_mtime_ns != after.st_mtime_ns
                    or before.st_ctime_ns != after.st_ctime_ns
                ):
                    raise ValueError(f"{path}: split bank changed during upload")
            if stream is not None:
                stream.synchronize()
            assert tr is not None
            return bank, tr
        except BaseException:
            if room is not None:
                room.taken = mark
            if tr is not None:
                # Even a failed copy or event record may already have queued work.
                try:
                    tr.zero_()
                finally:
                    if stream is not None:
                        stream.synchronize()
            raise
