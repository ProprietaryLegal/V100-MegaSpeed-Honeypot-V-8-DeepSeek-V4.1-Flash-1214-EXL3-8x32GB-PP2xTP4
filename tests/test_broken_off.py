"""A download of the ready model that was broken off: convert.sh afterwards finds a small list without its large file, and no file that was never checked."""
import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o755)


class BrokenOff(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.at = Path(folder.name).resolve()
        for name in ("scripts/common.sh", "scripts/convert.sh", "scripts/model.sh", "config/weights.txt", "config/weight-ranges.txt",
                     "config/converted.sha256", "config/experts.sha256", "config/official-experts.json"):
            self.put(name, (ROOT / name).read_bytes())
        self.put("config/settings.env", (ROOT / "config/settings.env.example").read_bytes())
        # The programs of the machine that the scripts ask for. python3.12 is asked how many bytes the experts still want, and to fetch them.
        for name in ("gcc-14", "g++-14"):
            program(self.at / "bin" / name, "exit 0\n")
        program(self.at / "bin/python3.12", "echo 0\n")
        program(self.at / "bin/df", "echo Avail; echo 9999\n")
        self.model = self.at / "models/converted"

    def put(self, name: str, content: bytes) -> None:
        (self.at / name).parent.mkdir(parents=True, exist_ok=True)
        (self.at / name).write_bytes(content)

    def run_script(self, name: str, **more: bool) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PATH": f"{self.at / 'bin'}:{os.environ['PATH']}"}
        return subprocess.run(["bash", self.at / "scripts" / name], env=env, capture_output=True, text=True, **more)

    def test_a_list_alone_is_no_table(self) -> None:
        names = [line.split()[3] for line in (ROOT / "config/weights.txt").read_text().splitlines() if line[0] != "#"]
        names += [line.split()[0] for line in (ROOT / "config/weight-ranges.txt").read_text().splitlines() if line[0] != "#"]
        for name in names:
            self.put(f"models/checkpoint/{name}", b"")
            self.put(f"models/checkpoint/{name}.ok", b"")
        program(self.at / "build/venv/bin/python", f'case "$1" in *.py) basename "$1" >> "{self.at}/called" ;; esac\n')
        for name in ("dense.gguf", "engram.json", "engram.bin"):
            self.put(f"models/converted/{name}", b"")
        for there, made in ((True, {"drafter.py"}), (False, {"drafter.py", "engram.py"})):
            with self.subTest(engram_bin=there):
                if not there:
                    (self.model / "engram.bin").unlink()
                (self.at / "called").unlink(missing_ok=True)
                done = self.run_script("convert.sh")
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(set((self.at / "called").read_text().split()), made)

    def test_a_download_has_no_name_before_its_checksum(self) -> None:
        """Broken off while the checksum is computed. convert.sh takes a file that has its name, so this one must not have it yet."""
        text = b"what the page gives"
        self.put("config/model.txt", f"us/model main dense.gguf dense.gguf {len(text)} {hashlib.sha256(text).hexdigest()}\n".encode())
        program(self.at / "bin/curl", f'echo >> "{self.at}/downloads"\nwhile [ "$1" != -o ]; do shift; done\nprintf "{text.decode()}" > "$2"\n')
        # The first checksum after the download ends model.sh and all it started. Those before it are of the lists: which model is this?
        program(self.at / "bin/sha256sum", f'[ ! -e "{self.at}/downloads" ] || kill -KILL 0\nexec /usr/bin/sha256sum "$@"\n')
        self.assertEqual(self.run_script("model.sh", start_new_session=True).returncode, -9)
        self.assertEqual((self.model / "dense.gguf.part").read_bytes(), text)
        self.assertFalse((self.model / "dense.gguf").exists())
        (self.at / "bin/sha256sum").unlink()
        done = self.run_script("model.sh")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.model / "dense.gguf").read_bytes(), text)
        self.assertEqual((self.model / "dense.gguf.ok").read_text().strip(), hashlib.sha256(text).hexdigest())
        self.assertEqual((self.at / "downloads").read_text(), "\n")  # the second start went on with what lay there

    def test_a_drive_without_locks_is_no_other_download(self) -> None:
        """flock says 1 when another one holds the lock, and something else when the drive has none."""
        self.put("config/model.txt", (ROOT / "config/model.txt").read_bytes())
        for code, words in ((1, "another download or a conversion is at work"), (71, "files cannot be locked")):
            with self.subTest(code=code):
                program(self.at / "bin/flock", f"exit {code}\n")
                done = self.run_script("model.sh")
                self.assertEqual(done.returncode, 1)
                self.assertIn(words, done.stderr)


if __name__ == "__main__":
    unittest.main()
