"""Unit tests for new_train.train configuration and schema safety."""

from __future__ import annotations

import unittest
from pathlib import Path

from new_train.train import (
    build_train_kwargs,
    filter_train_kwargs,
    parse_args,
    resolve_resume_checkpoint,
    resolve_wandb_run_id,
    resolve_wandb_settings,
)


class TrainConfigTests(unittest.TestCase):
    def _sample_cfg(self) -> dict:
        return {
            "data": {"dataset_dir": "/tmp/ds"},
            "model": {"variant": "RFDETRSmall", "num_classes": 1, "resolution": 512},
            "training": {
                "seed": 42,
                "epochs": 50,
                "batch_size": 8,
                "grad_accum_steps": 1,
                "num_workers": 2,
                "learning_rate": 1e-4,
                "lr_encoder": 5e-5,
                "weight_decay": 1e-4,
                "lr_scheduler": "cosine",
                "warmup_epochs": 2,
                "eval_interval": 1,
                "checkpoint_interval": 10,
                "early_stopping": False,
                "progress_bar": "tqdm",
            },
            "logging": {
                "use_wandb": True,
                "wandb_project": "ssl-rfdetr-pneumonia",
                "wandb_entity": "",
                "wandb_run_name": "rfdetr-new-baseline",
                "use_tensorboard": False,
            },
        }

    def test_resolution_never_passed_to_train_kwargs(self) -> None:
        cfg = self._sample_cfg()
        args = parse_args(["--epochs", "2", "--batch-size", "4", "--resolution", "512"])
        wandb_cfg = resolve_wandb_settings(cfg["logging"], args, "smoke-run", env={})

        kwargs, _ = build_train_kwargs(
            cfg=cfg,
            args=args,
            dataset_dir=Path("/tmp/ds"),
            output_dir=Path("/tmp/out"),
            world_size=2,
            wandb_settings=wandb_cfg,
            allowed_fields=None,
        )

        self.assertNotIn("resolution", kwargs)
        self.assertEqual(kwargs["devices"], "auto")
        self.assertEqual(kwargs["strategy"], "ddp")
        self.assertTrue(kwargs["train_log_sync_dist"])
        # Warmup clamped to 0 for 2-epoch smoke test
        self.assertEqual(kwargs["warmup_epochs"], 0.0)

    def test_filter_keeps_devices_even_when_not_in_train_config_fields(self) -> None:
        # Simulates older rfdetr versions where TrainConfig didn't define `devices` or `strategy`
        older_fields = {"dataset_dir", "output_dir", "epochs", "batch_size", "grad_accum_steps"}
        raw = {
            "dataset_dir": "/tmp/ds",
            "output_dir": "/tmp/out",
            "epochs": 2,
            "batch_size": 4,
            "grad_accum_steps": 1,
            "devices": "auto",
            "strategy": "ddp",
            "train_log_sync_dist": True,
        }
        kept, dropped = filter_train_kwargs(raw, older_fields)
        self.assertEqual(kept["devices"], "auto")
        self.assertIn("strategy", dropped)
        self.assertIn("train_log_sync_dist", dropped)

    def test_wandb_graceful_fallback_when_api_key_missing(self) -> None:
        cfg = self._sample_cfg()
        args = parse_args([])
        without_key = resolve_wandb_settings(cfg["logging"], args, "run-1", env={})
        self.assertFalse(without_key["enabled"])
        self.assertIn("WANDB_API_KEY", without_key["reason"])

        with_key = resolve_wandb_settings(cfg["logging"], args, "run-1", env={"WANDB_API_KEY": "secret-test"})
        self.assertTrue(with_key["enabled"])
        self.assertEqual(with_key["project"], "ssl-rfdetr-pneumonia")
        self.assertEqual(with_key["run"], "run-1")

        args_disabled = parse_args(["--no-wandb"])
        disabled = resolve_wandb_settings(cfg["logging"], args_disabled, "run-1", env={"WANDB_API_KEY": "secret-test"})
        self.assertFalse(disabled["enabled"])

    def test_lr_scheduler_cli_override(self) -> None:
        cfg = self._sample_cfg()
        args = parse_args(["--epochs", "2", "--batch-size", "2", "--lr-scheduler", "step"])
        wandb_cfg = resolve_wandb_settings(cfg["logging"], args, "smoke-step", env={})
        kwargs, _ = build_train_kwargs(
            cfg=cfg,
            args=args,
            dataset_dir=Path("/tmp/ds"),
            output_dir=Path("/tmp/out"),
            world_size=2,
            wandb_settings=wandb_cfg,
            allowed_fields=None,
        )
        self.assertEqual(kwargs["lr_scheduler"], "step")
        self.assertEqual(kwargs["batch_size"], 2)

    def test_mode_rsna_toggle_and_resume_resolution(self) -> None:
        import tempfile

        args_ssl = parse_args(["--mode", "ssl", "--no-rsna-eval", "--max-session-minutes", "540"])
        self.assertEqual(args_ssl.mode, "ssl")
        self.assertFalse(args_ssl.rsna_eval)
        self.assertEqual(args_ssl.max_session_minutes, 540.0)

        args_sup = parse_args(["--mode", "supervised", "--rsna-eval", "--rsna-eval-interval", "2"])
        self.assertEqual(args_sup.mode, "supervised")
        self.assertTrue(args_sup.rsna_eval)
        self.assertEqual(args_sup.rsna_eval_interval, 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            self.assertIsNone(resolve_resume_checkpoint("auto", out_dir))
            ckpt = out_dir / "last.ckpt"
            ckpt.write_bytes(b"fake")
            self.assertEqual(resolve_resume_checkpoint("auto", out_dir), ckpt)
            self.assertEqual(resolve_resume_checkpoint(str(ckpt), out_dir), ckpt)
            with self.assertRaises(FileNotFoundError):
                resolve_resume_checkpoint(str(out_dir / "missing.ckpt"), out_dir)

    def test_early_stopping_defaults_and_overrides(self) -> None:
        from new_train.evaluate import find_checkpoint
        import tempfile

        cfg = self._sample_cfg()
        cfg["training"]["early_stopping"] = True
        cfg["training"]["early_stopping_patience"] = 12
        cfg["training"]["early_stopping_min_delta"] = 0.002

        args_default = parse_args([])
        wandb_cfg = resolve_wandb_settings(cfg["logging"], args_default, "es-test", env={})
        kw, _ = build_train_kwargs(cfg, args_default, Path("/tmp/ds"), Path("/tmp/out"), 2, wandb_cfg)
        self.assertTrue(kw["early_stopping"])
        self.assertEqual(kw["early_stopping_patience"], 12)
        self.assertAlmostEqual(kw["early_stopping_min_delta"], 0.002)

        args_off = parse_args(["--no-early-stopping", "--patience", "7"])
        kw_off, _ = build_train_kwargs(cfg, args_off, Path("/tmp/ds"), Path("/tmp/out"), 2, wandb_cfg)
        self.assertFalse(kw_off["early_stopping"])
        self.assertEqual(kw_off["early_stopping_patience"], 7)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "checkpoint_best_total.pth").write_bytes(b"coco")
            (d / "checkpoint_best_rsna.pth").write_bytes(b"rsna")
            self.assertEqual(find_checkpoint(d, preference="rsna").name, "checkpoint_best_rsna.pth")
            self.assertEqual(find_checkpoint(d, preference="coco").name, "checkpoint_best_total.pth")

    def test_wandb_run_id_fresh_vs_resume(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_out"
            first_id = resolve_wandb_run_id(out_dir, "rfdetr-new-frac25-baseline-s42", resume_ckpt=None)
            self.assertTrue(first_id.startswith("rsna-"))
            self.assertEqual((out_dir / "wandb_run_id.txt").read_text(encoding="utf-8").strip(), first_id)

            # Resuming reuses the exact same run ID
            ckpt = out_dir / "last.ckpt"
            ckpt.write_bytes(b"fake")
            resumed_id = resolve_wandb_run_id(out_dir, "rfdetr-new-frac25-baseline-s42", resume_ckpt=ckpt)
            self.assertEqual(resumed_id, first_id)

            # Starting a fresh run (resume_ckpt=None) creates a brand-new ID
            fresh_id = resolve_wandb_run_id(out_dir, "rfdetr-new-frac25-baseline-s42", resume_ckpt=None)
            self.assertNotEqual(fresh_id, first_id)
            self.assertEqual((out_dir / "wandb_run_id.txt").read_text(encoding="utf-8").strip(), fresh_id)


if __name__ == "__main__":
    unittest.main()
