"""scripts/check.sh on slow drives: its two minutes are for the copies between the cards, not for reading the libraries; and the model needs an SSD."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)


class SlowDrives(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.at = Path(folder.name).resolve()

    def check(self, rotates: int, **words: str) -> str:
        """What check.sh says on a machine with free cards. Its Python takes two seconds to read torch the first time and none later."""
        at = self.at
        for name in ("scripts/common.sh", "scripts/check.sh", "config/settings.env.example", "config/engine.env"):
            (at / name).parent.mkdir(exist_ok=True)
            (at / name).write_bytes((ROOT / name).read_bytes())
        program(at / "build/venv/bin/python", f"""case "$*" in
  "-I - "*) echo 0:1,1:0 ;;
  *torch* | *links.py*) [ -e "{at}/read" ] || sleep 2; touch "{at}/read" ;;
esac
""")
        (at / "build/venv/.packages").touch()
        program(at / "bin/timeout", 'shift; exec /usr/bin/timeout 1 "$@"\n')  # one second here instead of two minutes
        program(at / "bin/python3.12", "echo 0,1,2,3,4,5,6,7,8,9,10,11\n")  # scripts/cards.py: the cards in stage order
        program(at / "bin/nvidia-smi", 'case "$*" in *compute-apps*) ;; *uuid*) for i in {0..11}; do echo "$i, GPU-$i"; done ;; esac\n')  # no program on them
        program(at / "bin/lsblk", f"echo '   {rotates}'\n")
        env = {**os.environ, **words, "PATH": f"{at / 'bin'}:{os.environ['PATH']}"}
        done = subprocess.run(["bash", at / "scripts/check.sh"], env=env, capture_output=True, text=True)
        return done.stdout + done.stderr

    def test_a_slow_drive_is_no_dead_link(self) -> None:
        said = self.check(0)
        self.assertIn("ok       the cards hand each other data undamaged (2 pairs)", said)
        self.assertNotIn("an SSD", said)

    def test_the_model_does_not_go_on_a_hard_drive(self) -> None:
        self.assertIn(f"MISSING  an SSD, best an NVMe, for the model: Linux takes the drive of {self.at} for a hard drive.", self.check(1))

    def test_an_ssd_that_linux_does_not_know_goes_on(self) -> None:
        self.assertNotIn("an SSD", self.check(1, MODEL_ON_SSD="1"))


if __name__ == "__main__":
    unittest.main()
