"""A file of the model is gone after scripts/model.sh had finished: start.sh names it, model.sh fetches it again and only it. The scripts run as
they are, in a folder of their own with short lists. Only curl is ours: it hands out the file that the address names."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {"dense.gguf": b"d" * 70, "experts/L14-tp1.safetensors": b"e" * 90}
OFFICIAL_BYTES = 384 * 4_700_160  # one card's file of the experts in the model's own format; here with nothing but holes


class LostFile(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.at = at = Path(folder.name).resolve()
        for name in ("scripts", "config", "convert"):
            shutil.copytree(ROOT / name, at / name)
        for name, data in FILES.items():
            (at / "page" / name).parent.mkdir(parents=True, exist_ok=True)
            (at / "page" / name).write_bytes(data)
        rows = [f"a/page revision {name} {name} {len(data)} {hashlib.sha256(data).hexdigest()}" for name, data in FILES.items()]
        (at / "config/model.txt").write_text("# a list\n" + "\n".join(rows) + "\n")
        (at / "config/settings.env").write_bytes((ROOT / "config/settings.env.example").read_bytes())
        self.model = at / "models/converted"
        sums = [hashlib.sha256(bytes(OFFICIAL_BYTES // 384)).hexdigest()] * 4
        (at / "config/official-experts.json").write_text(json.dumps({"revision": "r", "layers": {"14": {"ids": [3], "sha256": sums}}}))
        (self.model / "official").mkdir(parents=True)
        for card, digest in enumerate(sums):
            with (self.model / f"official/L14-r{card}-hot.bin").open("wb") as f:
                f.truncate(OFFICIAL_BYTES)
            (self.model / f"official/L14-r{card}-hot.bin.ok").write_text(digest + "\n")
        for built in ("build/venv/.engine", "build/kernels/source"):
            (at / built).parent.mkdir(parents=True)
            (at / built).touch()
        (at / "bin").mkdir()
        for name, text in {"curl": f'while [ $# -gt 1 ]; do [ "$1" != -o ] || out=$2; shift; done\ncp "{at}/page/${{1#*/resolve/revision/}}" "$out"\n',
                           "python3.12": f'exec "{sys.executable}" "$@"\n', "nvidia-smi": "exit 1\n"}.items():
            (at / "bin" / name).write_text("#!/bin/bash\n" + text)
            (at / "bin" / name).chmod(0o755)

    def script(self, name: str) -> tuple[int, str]:
        env = {**os.environ, "PATH": f"{self.at / 'bin'}:{os.environ['PATH']}"}
        done = subprocess.run(["bash", self.at / "scripts" / name], capture_output=True, text=True, env=env)
        return done.returncode, done.stdout + done.stderr

    def test_a_lost_file_is_named_and_fetched_again(self) -> None:
        code, said = self.script("model.sh")
        self.assertEqual((code, said.count("download ")), (0, 2), said)
        lost = self.model / "experts/L14-tp1.safetensors"
        lost.unlink()
        code, said = self.script("start.sh")
        self.assertEqual(code, 1)
        self.assertIn("experts/L14-tp1.safetensors is missing or cut short", said)
        code, said = self.script("model.sh")
        self.assertEqual((code, said.count("download ")), (0, 1), said)
        self.assertEqual(lost.read_bytes(), FILES["experts/L14-tp1.safetensors"])

    def test_what_a_link_leads_to_stays_as_it_is(self) -> None:
        """Another build's file behind a link in this model's folder: it may be serving from it."""
        theirs = self.at / "another build"
        theirs.mkdir()
        (theirs / "L14-tp1.safetensors").write_bytes(b"x" * 80)
        (self.model / "experts").symlink_to(theirs)
        for _ in range(2):
            code, said = self.script("model.sh")
            self.assertEqual(code, 1, said)
            self.assertIn(f"a link leads to {theirs}/L14-tp1.safetensors", said)
            self.assertEqual({file.name: file.read_bytes() for file in theirs.iterdir()}, {"L14-tp1.safetensors": b"x" * 80})

    def test_a_lost_file_of_the_other_format_is_named(self) -> None:
        self.script("model.sh")
        (self.model / "official/L14-r2-hot.bin").unlink()
        code, said = self.script("start.sh")
        self.assertEqual(code, 1)
        self.assertIn("a file in official/ is missing or cut short", said)

    def test_ssd_engram_checks_target_permissions_before_launch(self) -> None:
        self.assertEqual(self.script("model.sh")[0], 0)
        table = self.model / "engram.bin"
        target = self.at / "table"
        target.write_bytes(b"rows")
        table.symlink_to(target)
        target.chmod(0o644)
        why = "VLLM_V41_ENGRAM_SSD=1 needs a read-only regular file"
        self.assertNotIn(why, self.script("start.sh")[1])  # default settings
        with (self.at / "config/engine.env").open("a") as env:
            env.write("\nVLLM_V41_ENGRAM_SSD=1\n")
        for mode in (0o644, 0o464, 0o446):
            target.chmod(mode)
            code, said = self.script("start.sh")
            self.assertEqual(code, 1)
            self.assertIn(f"{why}: {table}", said)
            self.assertEqual(target.stat().st_mode & 0o777, mode)
        self.assertIn(why, self.script("check.sh")[1])
        target.chmod(0o444)
        self.assertNotIn(why, self.script("start.sh")[1])
        self.assertNotIn(why, self.script("check.sh")[1])

    def test_interrupted_ssd_copy_is_not_a_download_target(self) -> None:
        (self.model / ".ssd-layout").touch()
        (self.model / "dense.gguf").write_bytes(b"partial")
        for name in ("start.sh", "model.sh"):
            code, said = self.script(name)
            self.assertNotEqual(code, 0)
            self.assertIn("restore MODEL_DIR", said)
            self.assertNotIn("download dense.gguf", said)
            self.assertEqual((self.model / "dense.gguf").read_bytes(), b"partial")
            self.assertFalse((self.model / "complete").exists())

    def test_a_serving_copy_is_looked_at_before_every_start(self) -> None:
        self.assertEqual(self.script("model.sh")[0], 0)
        copy = self.at / "copy"
        done = subprocess.run([sys.executable, "-I", self.at / "scripts/ssd_layout.py", self.model, copy, "--apply"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        settings = self.at / "config/settings.env"
        settings.write_text(settings.read_text().replace("MODEL_DIR=./models/converted", f"MODEL_DIR={copy}"))
        why = "incomplete SSD serving copy"
        self.assertNotIn(why, self.script("start.sh")[1])  # it goes on and misses the cards
        code, said = self.script("model.sh")
        self.assertEqual((code, said.count("download ")), (0, 0), said)
        short = copy / "dense.gguf"
        short.chmod(0o600)
        short.write_bytes(FILES["dense.gguf"][:-1])
        code, said = self.script("start.sh")
        self.assertEqual(code, 1)
        self.assertIn(f"{short}: missing or wrong size", said)
        self.assertIn(why, said)

    def test_a_whole_model_is_not_touched(self) -> None:
        self.script("model.sh")
        code, said = self.script("model.sh")
        self.assertEqual(code, 0, said)
        self.assertNotIn("download ", said)
        self.assertNotIn("is missing or cut short", self.script("start.sh")[1])


if __name__ == "__main__":
    unittest.main()
