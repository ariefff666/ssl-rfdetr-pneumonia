from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
runner = importlib.import_module("new_train.run_notebook")


class NotebookRunnerTest(unittest.TestCase):
    def test_terminal_parser_distinguishes_crlf_from_tqdm_updates(self) -> None:
        pending = bytearray(b"phase log\r\nprogress 1\r")
        records = runner._take_terminal_records(pending)
        self.assertEqual(records, [(b"phase log", False)])
        self.assertEqual(pending, bytearray(b"progress 1\r"))

        pending.extend(b"progress 2\r")
        records = runner._take_terminal_records(pending)
        self.assertEqual(records, [(b"progress 1", True)])
        self.assertEqual(pending, bytearray(b"progress 2\r"))

    def test_default_config_builds_two_gpu_baseline_command(self) -> None:
        config = runner.load_config(runner.PIPELINE_ROOT / "configs/rfdetr_research.yaml")
        args = Namespace(
            mode="baseline", fraction=0.25, dataset_dir=Path("/tmp/data"),
            output_root=Path("/tmp/runs"), ssl_checkpoint=None,
            supervised_checkpoint=None, no_wandb=True,
        )
        command = runner.build_command(args, config)
        self.assertIn("--nproc_per_node=2", command)
        self.assertIn("--module", command)
        self.assertIn("new_train.train", command)
        self.assertIn("--fraction", command)
        self.assertIn("--no-wandb", command)
        self.assertEqual(
            Path(command[command.index("--output-dir") + 1]).as_posix(),
            "/tmp/runs/frac025/baseline/seed42",
        )

    def test_ssl_requires_existing_checkpoint(self) -> None:
        config = runner.load_config(runner.PIPELINE_ROOT / "configs/rfdetr_research.yaml")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "backbone.pth"
            checkpoint.touch()
            args = Namespace(
                mode="ssl", fraction=0.5, dataset_dir=Path(directory),
                output_root=Path(directory) / "runs", ssl_checkpoint=checkpoint,
                supervised_checkpoint=None, no_wandb=True,
            )
            command = runner.build_command(args, config)
            self.assertEqual(command[command.index("--ssl-checkpoint") + 1], str(checkpoint.resolve()))


if __name__ == "__main__":
    unittest.main()
