# SPDX-License-Identifier: Apache-2.0
"""CPU checks for compact native records against the full sparse pack."""
import hashlib
import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

EXPERTS = Path(__file__).resolve().parents[1] / "engine/src/vllm/model_executor/layers/fused_moe/experts"
AVAILABLE = sys.platform == "linux" and all(find_spec(name) for name in ("numpy", "safetensors"))
if AVAILABLE:
    import numpy as np

    with patch.object(sys, "path", [str(EXPERTS), *sys.path]):
        from exl3_8r import native_bank as native


def canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()


def record(layer, rank, expert):
    return hashlib.sha256(f"{layer}:{rank}:{expert}".encode()).digest()


@unittest.skipUnless(AVAILABLE, "requires Linux, numpy and safetensors")
class CompactNative(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(native, "RECORD", 32))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.index = self.root / "official-experts.json"
        self.packs = self.root / "packed576"
        self.packs.mkdir()
        own = tuple(tuple(range(r, native.EXPERTS, native.RANKS)) for r in range(native.RANKS))
        self.assignment = (own,) * native.LAYERS
        self.ids = {2: [1, 113, 382], 10: [17, 300]}  # Numeric layer order differs from JSON key order.
        layers, files = {}, []
        for layer, ids in self.ids.items():
            digests = []
            for rank in range(native.RANKS):
                name = f"L{layer:02d}-r{rank}-hot.bin"
                body = b"".join(record(layer, rank, e) for e in ids)
                (self.packs / name).write_bytes(body)
                digest = hashlib.sha256(body).hexdigest()
                digests.append(digest)
                files.append({"name": name, "ids": ids, "bytes": len(body), "sha256": digest})
            layers[str(layer)] = {"ids": ids, "sha256": digests}
        self.data = {"format": native.COMPACT, "layers": layers}
        self.manifest = {"format": native.COMPACT, "record_bytes": native.RECORD, "files": files}
        self.write_manifest(canonical(self.manifest))

    def write_manifest(self, body):
        (self.packs / "manifest.json").write_bytes(body)
        self.data["manifest_sha256"] = hashlib.sha256(body).hexdigest()
        self.index.write_bytes(canonical(self.data))

    def sparse(self):
        # The ordinary layout has all 384 positions on every card, with holes for unselected experts.
        packs = self.root / "official"
        packs.mkdir()
        files = []
        for layer in range(native.LAYERS):
            for rank in range(native.RANKS):
                name = f"L{layer:02d}-r{rank}-hot.bin"
                files.append({"name": name, "expert_ids": list(range(native.EXPERTS))})
                with (packs / name).open("wb") as f:
                    f.truncate(native.EXPERTS * native.RECORD)
                    for e in self.ids.get(layer, ()):
                        f.seek(e * native.RECORD)
                        f.write(record(layer, rank, e))
        body = json.dumps({"format": native.PACK_FORMAT, "record_bytes_after": native.RECORD, "files": files}).encode()
        (packs / "manifest.json").write_bytes(body)
        index = self.root / "sparse.json"
        data = {"format": native.FORMAT, "packs": str(packs), "layers": self.data["layers"]}
        index.write_text(json.dumps({**data, "manifest_sha256": hashlib.sha256(body).hexdigest()}))
        return native.parse(index, self.assignment)

    def linked_bin(self):
        path = self.packs / "L02-r0-hot.bin"
        target = path.rename(self.root / "target.bin")
        path.symlink_to(target)
        return target

    def test_regular_and_linked_files_match_sparse(self):
        self.linked_bin()
        compact = native.parse(self.index, self.assignment)
        sparse = self.sparse()
        self.assertTrue(compact.compact)
        self.assertFalse(sparse.compact)
        self.assertEqual(compact.layers, sparse.layers)
        self.assertEqual(len(compact.places), len(self.ids) * native.RANKS)
        for layer, ids in self.ids.items():
            for rank in range(native.RANKS):
                name = f"L{layer:02d}-r{rank}-hot.bin"
                self.assertEqual(compact.places[layer, rank], {e: (name, i) for i, e in enumerate(ids)})
                expected = native.read_records(sparse, layer, rank)
                with patch.object(native, "gather", side_effect=AssertionError("compact gather")):
                    actual = native.read_records(compact, layer, rank)
                self.assertTrue(actual.flags.c_contiguous)
                np.testing.assert_array_equal(actual, expected, strict=True)

    def test_index_fields_canonical_bytes_and_manifest_hash(self):
        layers = self.data["layers"]
        cases = {
            "missing LF": self.index.read_bytes().rstrip(),
            "packs": canonical({**self.data, "packs": str(self.packs)}),
            "digest": canonical({**self.data, "manifest_sha256": "0" * 64}),
            "layer": canonical({**self.data, "layers": {**layers, "2": {**layers["2"], "extra": 1}}}),
        }
        for case, bad in cases.items():
            self.index.write_bytes(bad)
            with self.subTest(case=case), self.assertRaises(ValueError):
                native.parse(self.index, self.assignment)

    def test_even_a_rehashed_manifest_must_match_exactly(self):
        first, *rest = self.manifest["files"]
        alias = "../packed576/" + first["name"]  # Even a path to the right bytes is not the expected name.
        for field, value in (("name", alias), ("ids", [1, 2, 3]), ("bytes", 1), ("sha256", "0" * 64)):
            with self.subTest(field=field):
                self.write_manifest(canonical({**self.manifest, "files": [{**first, field: value}, *rest]}))
                with self.assertRaises(ValueError):
                    native.parse(self.index, self.assignment)
        self.write_manifest(canonical(self.manifest).rstrip())
        with self.assertRaises(ValueError):
            native.parse(self.index, self.assignment)

    def test_non_hex_digest_even_if_both_files_agree(self):
        self.data["layers"]["2"]["sha256"][0] = self.manifest["files"][0]["sha256"] = "x" * 64
        self.write_manifest(canonical(self.manifest))
        with self.assertRaises(ValueError):
            native.parse(self.index, self.assignment)

    def test_only_bins_may_be_links_and_targets_must_be_regular(self):
        for path in (self.index, self.packs / "manifest.json", self.packs):
            target = path.rename(path.with_suffix(".real"))
            path.symlink_to(target)
            with self.subTest(path=path), self.assertRaises(ValueError):
                native.parse(self.index, self.assignment)
            path.unlink()
            target.rename(path)
        target = self.linked_bin()
        target.unlink()
        with self.assertRaises(ValueError):
            native.parse(self.index, self.assignment)
        target.mkdir()
        with self.assertRaises(ValueError):
            native.parse(self.index, self.assignment)

    def test_target_size_at_parse_and_read_and_changed_bytes(self):
        target = self.linked_bin()
        bank = native.parse(self.index, self.assignment)
        raw = target.read_bytes()
        for bad in (raw[:-1], raw + b"!", raw[:-1] + bytes([raw[-1] ^ 1])):
            with self.subTest(size=len(bad)):
                target.write_bytes(bad)
                if len(bad) != len(raw):
                    with self.assertRaises(ValueError):
                        native.parse(self.index, self.assignment)
                with self.assertRaises(ValueError):
                    native.read_records(bank, 2, 0)

    def test_short_read_or_growth_despite_correct_initial_size(self):
        bank = native.parse(self.index, self.assignment)
        path = self.packs / "L02-r0-hot.bin"
        data = np.fromfile(path, np.uint8)

        def grow(*args, **kwargs):
            with path.open("ab") as f:
                f.write(b"!")
            return data  # Correct prefix and digest, but no longer the whole file.

        for read in (lambda *a, **kw: data[:-1], grow):
            with patch.object(np, "fromfile", side_effect=read) as load, self.assertRaisesRegex(ValueError, "truncated|changed"):
                native.read_records(bank, 2, 0)
            load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
