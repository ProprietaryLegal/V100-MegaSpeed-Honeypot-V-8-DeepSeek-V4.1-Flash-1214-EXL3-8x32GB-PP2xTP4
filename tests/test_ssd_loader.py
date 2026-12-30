# SPDX-License-Identifier: Apache-2.0
"""CPU checks for VLLM_V41_EXL3_SSD against the ordinary split-bank reader."""
import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
import weakref
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

EXPERTS = Path(__file__).resolve().parents[1] / "engine/src/vllm/model_executor/layers/fused_moe/experts"
AVAILABLE = sys.platform == "linux" and all(find_spec(name) for name in ("numpy", "safetensors", "torch"))
if AVAILABLE:
    import numpy as np
    import torch

    # Like the converter, import the packer and its neighbours without starting vLLM.
    with patch.object(sys, "path", [str(EXPERTS), *sys.path]):
        from exl3_8r import native_bank, pack, parts, split, ssd, stretch


@unittest.skipUnless(AVAILABLE, "requires Linux, numpy, safetensors and torch")
class SSDLoader(unittest.TestCase):
    def setUp(self):
        # One layer, two experts of opposite parity, a short input width. Keep the real four-way split.
        self.enterContext(patch.multiple(split, BOARDS={"y": range(1)}, H=32, PITCH=32 + split.MOST * split.BLOCK))
        self.enterContext(patch.multiple(parts, H=split.H, PITCH=split.PITCH))
        self.bits = (pack.Bits(2, 5), pack.Bits(4, 3)) * (pack.EXPERTS // 2)
        self.gone = frozenset(range(pack.EXPERTS)) - {1, 6}
        self.cpu = torch.device("cpu")

    def files(self, **changes):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / pack.PLAN).write_text(json.dumps([(b.gate, b.down) for b in self.bits]))
        plan = pack.digest(root / pack.PLAN)
        for rank in range(pack.RANKS):
            bank = split.empty(self.bits, rank, self.gone)
            rng = np.random.default_rng(rank)
            bank["tr"][:] = rng.integers(-32768, 32768, size=bank["tr"].size, dtype=np.int16)
            bank["scales"][:] = rng.standard_normal(bank["scales"].shape)
            if rank == 2:
                bank.update(changes)
            split.write(root, 0, rank, bank, plan, hashlib.sha256(bank["tr"]).hexdigest())
        split.write_index(root, "y", {0: self.gone})
        return split.parse(root, root, "y")

    def reference(self, banks, rank=2):
        return split.read(banks.root, 0, rank, self.bits, banks.plan, self.gone)

    def ring(self, slots=2):
        # Cross word boundaries, wrap the ring several times and finish with a short chunk.
        return ssd.Ring(self.cpu, slots=slots, chunk_bytes=8191)

    def test_only_layers_that_need_no_further_cut(self):
        banks = self.files()
        self.assertTrue(ssd.eligible(banks, 0, self.gone))
        self.assertFalse(ssd.eligible(None, 0, self.gone))
        self.assertFalse(ssd.eligible(banks, 1, self.gone))
        self.assertFalse(ssd.eligible(banks, 0, self.gone | {1}))
        self.assertFalse(ssd.eligible(banks, 0, self.gone - {0}))

    def test_shared_hint_budget_skips_holes_and_stops_at_ordinary_layers(self):
        banks = self.files()
        path = pack.bank_path(banks.root, 0, 2)
        path.write_bytes(bytes(100))
        (banks.root / "next.bin").write_bytes(bytes(100))
        # A short window forces successive extensions into two disjoint records.
        native = SimpleNamespace(packs=banks.root, layers={1: SimpleNamespace(ids=(1, 4))},
                                 places={(1, 2): {1: ("next.bin", 1), 4: ("next.bin", 4)}})
        ring = self.ring()
        ring.plan(banks, native, 2, [0, 1, None, 3])
        self.assertEqual(set(ring._following), {0})
        issued = {path.stat().st_ino: [], (banks.root / "next.bin").stat().st_ino: []}

        def hint(fd, start, size, flag):
            self.assertEqual(flag, os.POSIX_FADV_WILLNEED)
            self.assertTrue(0 < size <= 7)
            issued[os.fstat(fd).st_ino].extend(range(start, start + size))

        with path.open("rb") as f, patch.object(native_bank, "RECORD", 20), \
                patch.multiple(ssd, _WINDOW=40, _STEP=7), patch.object(os, "posix_fadvise", hint):
            ring.native_read(0)
            current, nxt = issued.values()
            self.assertEqual(current, list(range(40)))  # before native upload
            f.seek(10)
            for at in ssd._chunks(f, 90, 10, ring._splits[0].sent, ring._following[0]):
                self.assertEqual(len(current) + len(nxt), 10 + at + 40)
            self.assertEqual(current, list(range(100)))
            self.assertEqual(nxt, [*range(20, 40), *range(80, 90)])

    def test_split_to_split_and_optional_hint_failures(self):
        banks = self.files()
        next_path = pack.bank_path(banks.root, 1, 2)
        next_path.write_bytes(b"next split")
        with self.ring() as ring:
            ring.plan(banks, None, 2, [0, 1])
            with patch.object(os, "posix_fadvise"):
                ring.read(banks, 0, 2, self.bits)
            self.assertEqual(ring._splits[1].sent, next_path.stat().st_size)
            ring.plan(banks, None, 2, [0, 1])
            with patch.object(os, "posix_fadvise", side_effect=OSError("no hints")):
                _, tr = ring.read(banks, 0, 2, self.bits)
            self.assertEqual(ring._splits[1].sent, 0)
            np.testing.assert_array_equal(tr.numpy(), self.reference(banks)["tr"], strict=True)

    def test_two_banks_survive_slot_reuse_and_close(self):
        banks = self.files()
        for slots in (1, 2):
            with self.subTest(slots=slots):
                with self.ring(slots) as ring:
                    host = weakref.ref(ring.host)
                    loaded = {r: ring.read(banks, 0, r, self.bits) for r in (2, 1)}
                    self.assertIs(ring.host, host())
                self.assertIsNone(host())
                for rank, (bank, tr) in loaded.items():
                    expected = self.reference(banks, rank)
                    self.assertNotIn("tr", bank)
                    self.assertEqual(tr.device, self.cpu)
                    self.assertTrue(tr.is_contiguous())
                    actual = {**bank, "tr": tr.numpy()}
                    self.assertEqual(actual.keys(), expected.keys())
                    for name, array in expected.items():
                        np.testing.assert_array_equal(actual[name], array, strict=True, err_msg=name)

    def test_copy_finishes_before_slot_reuse_and_before_return(self):
        """Keep views, not snapshots. An early refill changes the bytes the copy will see."""
        banks = self.files()
        queued, done = [], 0
        copy = torch.Tensor.copy_

        def enqueue(dst, src, *, non_blocking):
            self.assertTrue(non_blocking)
            queued.append((dst, src))
            return dst

        def finish(end):
            nonlocal done
            while done < end:
                copy(*queued[done])
                done += 1

        class Event:
            def record(self, stream):
                self.end = len(queued)

            def synchronize(self):
                finish(self.end)

        stream = SimpleNamespace(synchronize=lambda: finish(len(queued)))
        with self.ring() as ring, patch.object(torch.cuda, "current_stream", return_value=stream):
            ring.events = [Event() for _ in range(ring.slots)]
            with patch.object(torch.Tensor, "copy_", enqueue):
                _, tr = ring.read(banks, 0, 2, self.bits)
            self.assertGreater(len(queued), ring.slots)
            self.assertEqual({src.data_ptr() for _, src in queued}, {slot.data_ptr() for slot in ring.host})
            self.assertEqual(done, len(queued))
        np.testing.assert_array_equal(tr.numpy(), self.reference(banks)["tr"], strict=True)

    def test_failed_event_after_copy_drains_and_rewinds_the_stretch(self):
        banks = self.files()
        _, words = split.layout(self.bits, 2, self.gone)
        room = stretch.Stretch.of(stretch.ALIGN + stretch.rounded(2 * words), self.cpu, 0)
        room.memory.fill_(17)
        guard = room.take(stretch.ALIGN)
        with self.ring(slots=1) as ring, patch.object(torch.cuda, "current_stream") as current:
            ring.events = [Mock()]
            ring.events[0].record.side_effect = RuntimeError("event failed")
            with self.assertRaisesRegex(RuntimeError, "event failed"):
                ring.read(banks, 0, 2, self.bits, room)
            current.return_value.synchronize.assert_called_once_with()
            self.assertEqual(room.taken, stretch.ALIGN)
            self.assertTrue((guard == 17).all())
            self.assertFalse(room.memory[room.taken : room.taken + 2 * words].any())

    def test_error_in_last_hash_job_reaches_caller_and_worker_stops(self):
        banks = self.files()
        with self.assertRaisesRegex(RuntimeError, "last hash job"), self.ring() as ring:
            worker = ring.worker.submit(threading.current_thread).result(timeout=5)
            submit = ring.worker.submit

            def checked(update, buf):
                def run():
                    update(buf)
                    if len(buf) < ring.chunk:
                        raise RuntimeError("last hash job")
                return submit(run)

            with patch.object(ring.worker, "submit", checked):
                ring.read(banks, 0, 2, self.bits)
        self.assertFalse(worker.is_alive())

    def test_parts_use_the_words_already_in_the_stretch(self):
        banks = self.files()
        expected = self.reference(banks)
        size = sum(stretch.rounded(a.nbytes) for a in expected.values())
        room = stretch.Stretch.of(stretch.ALIGN + size, self.cpu, 0)
        guard = room.take(stretch.ALIGN).fill_(17)
        with self.ring() as ring:
            bank, tr = ring.read(banks, 0, 2, self.bits, room)
        with patch.object(parts, "_libraries"):
            made = parts.Parts.upload(SimpleNamespace(device=self.cpu, lib=None), bank, room, tr=tr)
        self.assertIs(made.tr, tr)
        self.assertEqual(tr.data_ptr(), room.memory.data_ptr() + stretch.ALIGN)
        self.assertEqual(room.taken, room.memory.numel())
        self.assertTrue((guard == 17).all())
        for name, array in expected.items():
            np.testing.assert_array_equal(getattr(made, name).numpy(), array, strict=True, err_msg=name)

    def test_short_reads_are_completed_but_eof_stops_the_load(self):
        banks = self.files()
        path = pack.bank_path(banks.root, 0, 2)
        expected = self.reference(banks)["tr"]
        for missing in (0, 1):
            with self.subTest(missing=missing), self.ring() as ring, path.open("rb") as f:
                # Simulate losing the last byte after the initial size check.
                end, readinto = path.stat().st_size - missing, f.readinto

                def short(buf):
                    return readinto(buf[: min(251, end - f.tell())])

                with patch.object(Path, "open", return_value=f) as opened, patch.object(f, "readinto", short):
                    if missing:
                        with self.assertRaisesRegex(ValueError, "truncated"):
                            ring.read(banks, 0, 2, self.bits)
                    else:
                        _, tr = ring.read(banks, 0, 2, self.bits)
                        np.testing.assert_array_equal(tr.numpy(), expected, strict=True)
                opened.assert_called_once()

    def test_changed_tail_and_receipt_do_not_override_the_index(self):
        banks = self.files()
        path = pack.bank_path(banks.root, 0, 2)
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 1
        path.write_bytes(raw)
        for new_receipt in (False, True):
            with self.subTest(new_receipt=new_receipt):
                if new_receipt:
                    path.with_suffix(".sha256").write_text(pack.digest(path) + "\n")
                with self.ring() as ring, self.assertRaisesRegex(ValueError, "SHA"):
                    ring.read(banks, 0, 2, self.bits)

    def test_rejects_bad_tables_scales_and_shape_even_with_valid_digest(self):
        bad = split.empty(self.bits, 2, self.gone)
        bad["off"][0, 0] += 1
        bad["local"][1] = -1
        bad["scales"].flat[-1] = np.nan
        bad["tr"] = np.zeros((2, bad["tr"].size // 2), np.int16)
        for name in ("off", "local", "scales", "tr"):
            with self.subTest(field=name):
                banks = self.files(**{name: bad[name]})
                with self.ring() as ring, self.assertRaises(ValueError):
                    ring.read(banks, 0, 2, self.bits)


if __name__ == "__main__":
    unittest.main()
