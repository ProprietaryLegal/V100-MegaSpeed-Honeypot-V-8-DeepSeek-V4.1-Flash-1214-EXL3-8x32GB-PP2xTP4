# SPDX-License-Identifier: Apache-2.0
"""Prepare, verify and reject small serving copies, with no network or GPU."""
import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import ssd_layout as layout


@unittest.skipUnless(sys.platform == "linux", "Linux serving layout")
class Layout(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = root / "config"
        config.mkdir()
        self.enterContext(patch.multiple(layout, CONFIG=config, RECORD=8))
        self.source, self.model, self.pp1, self.engram = (root / d for d in ("src", "model", "second", "table"))
        rows = ["# list"]
        for name in ("dense.gguf", "parts/L19-tp0.safetensors", "parts/L20-tp0.sha256", "drafter/config.json",
                     "coarse-head/guess6.pt", "engram.bin", "engram.json"):
            data = name.encode()
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            rows.append(f"repo revision {name} {name} {len(data)} {hashlib.sha256(data).hexdigest()}")
        (config / "model.txt").write_text("\n".join(rows))
        (config / "converted.sha256").touch()
        (config / "experts.sha256").touch()
        layers = {}
        (self.source / "official").mkdir()
        for n in (19, 20):
            sums = []
            for r in range(4):
                data = bytes([n, r]) * 4 + b"selected"
                sums.append(hashlib.sha256(data).hexdigest())
                with (self.source / f"official/L{n}-r{r}-hot.bin").open("wb") as f:
                    f.truncate(384 * 8)
                    f.seek(8)
                    f.write(data[:8])
                    f.seek(380 * 8)
                    f.write(data[8:])
            layers[str(n)] = {"ids": [1, 380], "sha256": sums}
        (config / "official-experts.json").write_text(json.dumps({"layers": layers}))
        (self.source / "complete").write_bytes(layout.plan()[1]["complete"])

    def test_separate_roots_and_missing_target(self):
        layout.build(self.source, self.model, self.pp1, self.engram, False)
        self.assertFalse(any(p.exists() for p in (self.model, self.pp1, self.engram)))
        layout.build(self.source, self.model, self.pp1, self.engram, True)
        layout.check(self.model)
        for name in ("parts/L20-tp0.sha256", "drafter/config.json", "coarse-head/guess6.pt", "packed576/L20-r2-hot.bin"):
            self.assertTrue((self.model / name).samefile(self.pp1 / name))
        self.assertFalse((self.model / "parts/L19-tp0.safetensors").is_symlink())
        self.assertEqual((self.model / "packed576/L19-r1-hot.bin").read_bytes(), bytes([19, 1]) * 4 + b"selected")
        table = self.engram / "engram.bin"
        self.assertTrue(table.samefile(self.model / "engram.bin"))
        self.assertFalse(table.stat().st_mode & 0o222)
        self.assertEqual((self.source / "engram.bin").read_bytes(), b"engram.bin")
        table.unlink()
        with self.assertRaisesRegex(ValueError, "engram.bin"):
            layout.check(self.model)

    @unittest.skipUnless(find_spec("numpy") and find_spec("safetensors"), "requires numpy and safetensors")
    def test_single_drive_copy_loads_with_the_engine(self):
        experts = ROOT / "engine/src/vllm/model_executor/layers/fused_moe/experts"
        with patch.object(sys, "path", [str(experts), *sys.path]):
            from exl3_8r import native_bank
        layout.build(self.source, self.model, None, None, True)
        layout.check(self.model)
        assignment = (tuple(tuple(range(r, 384, 4)) for r in range(4)),) * 40
        with patch.object(native_bank, "RECORD", 8):
            bank = native_bank.parse(self.model / "official-experts.json", assignment)
            self.assertTrue(bank.compact)
            self.assertEqual(native_bank.read_records(bank, 20, 3).tobytes(), bytes([20, 3]) * 4 + b"selected")

    def test_never_overwrite_or_complete_a_bad_copy(self):
        with self.assertRaises(ValueError):
            layout.build(self.source, self.source, None, None, True)
        with self.assertRaises(ValueError):
            layout.build(self.source, self.model, self.model / "pp1", None, True)
        with (self.source / "official/L20-r3-hot.bin").open("r+b") as f:
            f.seek(380 * 8)
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            layout.build(self.source, self.model, None, None, True)
        self.assertTrue((self.model / ".ssd-layout").is_file())
        self.assertFalse((self.model / "complete").exists())
        with self.assertRaises(ValueError):
            layout.build(self.source, self.model, None, None, True)
