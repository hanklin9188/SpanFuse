import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from spc import systems


class CoreMode(unittest.TestCase):
    def test_timing_matrix(self):
        cfg = json.loads(Path("configs/core.json").read_text())
        self.assertEqual(
            (cfg["seed"], cfg["warm"], cfg["reps"], cfg["reuse_count"]), ([17], 2, 5, 4)
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(systems, "factorial") as full,
            patch.object(
                systems, "once", return_value=[{"repeat": 1}, {"repeat": 4}]
            ) as once,
            redirect_stdout(StringIO()),
        ):
            d = Path(tmp)
            torch.save(systems.Head(cfg["width"] * 2).state_dict(), d / "head-loss.pt")
            reader = SimpleNamespace(c=cfg, device="cpu")
            rows = []
            systems.benchmark(reader, None, lambda _, v: rows.append(v), True, d)
            self.assertEqual(once.call_count, 16 * 7)
            self.assertEqual(len([v for v in rows if v["trial"] >= 0]), 16 * 5 * 2)
            systems.benchmark(reader, None, lambda *_: None, True, d)
            self.assertEqual(once.call_count, 16 * 7)
            full.assert_not_called()

    def test_no_native_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "probe"
            probe.write_text('#!/bin/bash\necho "$@" >> "$TRACE"\n')
            probe.chmod(0o700)
            trace = Path(tmp) / "trace"
            subprocess.run(
                ["bash", "scripts/papers.sh", "core", tmp],
                check=True,
                capture_output=True,
                env=dict(
                    os.environ,
                    PY=str(probe),
                    PLOT_PY=str(probe),
                    MANTA_PY="/nonexistent",
                    TRACE=str(trace),
                ),
            )
            self.assertEqual(
                trace.read_text().splitlines(),
                [f"-u -m baselines.papers {tmp}", f"-m spc.report {tmp}"],
            )
            self.assertFalse((Path(tmp) / "papers/train.sh").exists())

    def test_output_is_project_specific(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile("run.sh", root / "run.sh")
            foreign = root / "other-project"
            for where in (None, root / "custom"):
                env = dict(os.environ, OUT=str(foreign), PY="/bin/true")
                env.pop("SPC_OUT", None)
                if where:
                    env["SPC_OUT"] = str(where)
                subprocess.run(
                    ["bash", "run.sh", "verify"],
                    cwd=root,
                    env=env,
                    check=True,
                    capture_output=True,
                )
                self.assertTrue(
                    ((where or root / "results/verify") / "run.log").exists()
                )
                self.assertFalse(foreign.exists())
