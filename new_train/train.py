"""Multi-GPU (DDP) RF-DETR Small training entrypoint for RSNA Pneumonia research.

Built directly on RF-DETR's official PyTorch Lightning training stack
(``RFDETRSmall`` + ``RFDETRModelModule`` + ``RFDETRDataModule`` + ``build_trainer``)
to provide:
  1. Deadlock-free 2x T4 DDP training on Kaggle.
  2. All three thesis backbone modes: ``baseline``, ``ssl`` (continual CXR P16),
     and ``supervised`` (ImageNet ViT-S/16).
  3. Toggleable per-epoch official RSNA metric callback printed right beneath
     RF-DETR's ``Val (ema) — Overall Metrics`` table (zero extra forward pass).
  4. Kaggle 12-hour session guard + disk guard + seamless ``--resume`` with
     persistent CoreWeave Forge / Weights & Biases run IDs and CSV history.

Usage (single GPU):
    python -m new_train.train --config configs/rfdetr_research.yaml --mode baseline

Usage (multi-GPU DDP on Kaggle T4x2):
    torchrun --standalone --nproc_per_node=2 -m new_train.train \\
        --config configs/rfdetr_research.yaml --mode ssl --rsna-eval
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import random
import subprocess
import sys
import time
import uuid
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from new_train.backbones import (
    DEFAULT_SUPERVISED_MODEL_ID,
    VALID_MODES,
    apply_backbone_for_mode,
)
from new_train.rsna_metrics import (
    DEFAULT_CONF_THRESHOLDS,
    build_rsna_eval_callback,
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


def get_rank() -> int:
    return _env_int("RANK", 0)


def get_local_rank() -> int:
    return _env_int("LOCAL_RANK", 0)


def get_world_size() -> int:
    return _env_int("WORLD_SIZE", 1)


def is_main_process() -> bool:
    return get_rank() == 0


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to read YAML config. Install with: pip install pyyaml"
        ) from exc
    with config_path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config (expected mapping): {config_path}")
    return cfg


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_commit_hash(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def inspect_coco_split(dataset_dir: Path, split: str) -> dict[str, int]:
    """Validate COCO split structure and return basic image/box counts."""
    ann_path = dataset_dir / split / "_annotations.coco.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"Missing COCO annotation file: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as stream:
        coco = json.load(stream)

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    if not images:
        raise ValueError(f"COCO split '{split}' has 0 images: {ann_path}")

    image_ids = {img["id"] for img in images}
    pos_image_ids = {ann["image_id"] for ann in annotations}
    if not pos_image_ids.issubset(image_ids):
        raise ValueError(f"COCO split '{split}' has annotations pointing to unknown image IDs")

    check_indices = sorted({0, len(images) - 1})
    for idx in check_indices:
        img_path = dataset_dir / split / images[idx]["file_name"]
        if not img_path.exists():
            raise FileNotFoundError(f"Broken or missing image in '{split}': {img_path}")

    return {
        "images": len(images),
        "positive_images": len(pos_image_ids),
        "negative_images": len(images) - len(pos_image_ids),
        "boxes": len(annotations),
    }


def get_supported_train_fields(train_config_cls: Any) -> set[str] | None:
    """Return allowed TrainConfig field names (Pydantic v2 / dataclass / signature)."""
    model_fields = getattr(train_config_cls, "model_fields", None)
    if isinstance(model_fields, dict):
        return set(model_fields.keys())
    dataclass_fields = getattr(train_config_cls, "__dataclass_fields__", None)
    if isinstance(dataclass_fields, dict):
        return set(dataclass_fields.keys())
    try:
        sig = inspect.signature(train_config_cls)
        if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            return None
        return set(sig.parameters.keys())
    except (TypeError, ValueError):
        return None


ALWAYS_KEEP_MODEL_TRAIN_KWARGS = frozenset({"devices"})


def filter_train_kwargs(
    raw_kwargs: dict[str, Any],
    allowed_fields: set[str] | None,
) -> tuple[dict[str, Any], list[str]]:
    """Keep only kwargs accepted by the installed RF-DETR TrainConfig.

    Note: ``resolution`` belongs to ``ModelConfig`` (``RFDETRSmall(resolution=...)``)
    and must never be passed into ``TrainConfig``.
    """
    if allowed_fields is None:
        return dict(raw_kwargs), []

    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in raw_kwargs.items():
        if key in allowed_fields or key in ALWAYS_KEEP_MODEL_TRAIN_KWARGS:
            kept[key] = value
        else:
            dropped.append(key)
    return kept, sorted(dropped)


def resolve_resume_checkpoint(resume_arg: str | None, output_dir: Path) -> Path | None:
    """Resolve ``--resume`` argument (None, ``"auto"``, or explicit file path)."""
    if not resume_arg:
        return None
    val = str(resume_arg).strip()
    if not val or val.lower() == "none":
        return None
    if val.lower() == "auto":
        candidate = output_dir / "last.ckpt"
        return candidate if candidate.is_file() else None
    explicit = Path(val)
    if not explicit.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {explicit}")
    return explicit


def resolve_wandb_run_id(output_dir: Path, run_name: str, resume_ckpt: Path | None) -> str:
    """Return a Forge/W&B run ID: reuses saved ID on --resume, generates fresh ID on new runs."""
    id_file = output_dir / "wandb_run_id.txt"
    if resume_ckpt is not None:
        for candidate in (id_file, resume_ckpt.parent / "wandb_run_id.txt"):
            if candidate.is_file():
                existing = candidate.read_text(encoding="utf-8").strip()
                if existing:
                    if is_main_process() and candidate != id_file:
                        output_dir.mkdir(parents=True, exist_ok=True)
                        id_file.write_text(existing + "\n", encoding="utf-8")
                    return existing

    # Fresh run -> unique ID so re-running the same experiment name never appends onto an old Forge run.
    run_id = f"rsna-{uuid.uuid4().hex[:10]}"
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        id_file.write_text(run_id + "\n", encoding="utf-8")
    return run_id


def resolve_wandb_settings(
    cfg_logging: dict[str, Any],
    args: argparse.Namespace,
    run_name: str,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve Forge/W&B logging settings safely without crashing if secret is missing."""
    env_map = os.environ if env is None else env
    requested = bool(cfg_logging.get("use_wandb", False)) and not bool(args.no_wandb)
    project = args.wandb_project or cfg_logging.get("wandb_project") or "ssl-rfdetr-pneumonia"
    entity = args.wandb_entity or cfg_logging.get("wandb_entity") or env_map.get("WANDB_ENTITY") or ""

    if not requested:
        return {
            "enabled": False,
            "reason": "disabled by config or --no-wandb",
            "project": None,
            "entity": None,
            "run": None,
        }

    api_key = (env_map.get("WANDB_API_KEY") or "").strip()
    if not api_key:
        return {
            "enabled": False,
            "reason": "WANDB_API_KEY not found in environment (falling back to local CSV logs)",
            "project": project,
            "entity": entity or None,
            "run": run_name,
        }

    return {
        "enabled": True,
        "reason": "enabled (Forge / Weights & Biases)",
        "project": project,
        "entity": entity or None,
        "run": run_name,
    }


def build_train_kwargs(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    dataset_dir: Path,
    output_dir: Path,
    world_size: int,
    wandb_settings: dict[str, Any],
    allowed_fields: set[str] | None = None,
    resume_ckpt: Path | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build clean kwargs for ``TrainConfig`` from YAML + CLI overrides."""
    train_cfg = cfg.get("training", {})

    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 50))
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 8))
    grad_accum = int(
        args.grad_accum_steps
        if args.grad_accum_steps is not None
        else train_cfg.get("grad_accum_steps", 1)
    )
    num_workers = int(
        args.num_workers if args.num_workers is not None else train_cfg.get("num_workers", 2)
    )
    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    lr = float(args.lr if args.lr is not None else train_cfg.get("learning_rate", 1e-4))
    lr_encoder = float(
        args.lr_encoder if args.lr_encoder is not None else train_cfg.get("lr_encoder", 5e-5)
    )
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    lr_scheduler = str(
        args.lr_scheduler if args.lr_scheduler is not None else train_cfg.get("lr_scheduler", "cosine")
    )
    warmup_epochs = float(train_cfg.get("warmup_epochs", 2))
    if epochs <= warmup_epochs:
        warmup_epochs = 0.0

    eval_interval = int(
        args.eval_interval if args.eval_interval is not None else train_cfg.get("eval_interval", 1)
    )
    checkpoint_interval = int(
        args.checkpoint_interval
        if args.checkpoint_interval is not None
        else train_cfg.get("checkpoint_interval", 50)
    )

    early_stopping = (
        bool(args.early_stopping)
        if getattr(args, "early_stopping", None) is not None
        else bool(train_cfg.get("early_stopping", True))
    )
    early_stopping_patience = int(
        args.patience
        if getattr(args, "patience", None) is not None
        else train_cfg.get("early_stopping_patience", 15)
    )
    early_stopping_min_delta = float(
        args.early_stopping_min_delta
        if getattr(args, "early_stopping_min_delta", None) is not None
        else train_cfg.get("early_stopping_min_delta", 0.001)
    )

    distributed = world_size > 1
    raw_kwargs: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum,
        "lr": lr,
        "lr_encoder": lr_encoder,
        "weight_decay": weight_decay,
        "lr_scheduler": lr_scheduler,
        "warmup_epochs": warmup_epochs,
        "num_workers": num_workers,
        "seed": seed,
        "use_ema": bool(train_cfg.get("use_ema", True)),
        "eval_interval": eval_interval,
        "checkpoint_interval": checkpoint_interval,
        "early_stopping": early_stopping,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "early_stopping_use_ema": bool(train_cfg.get("early_stopping_use_ema", True)),
        "progress_bar": train_cfg.get("progress_bar", "tqdm"),
        "tensorboard": bool(cfg.get("logging", {}).get("use_tensorboard", False)),
        "wandb": bool(wandb_settings["enabled"]),
        "run_test": False,
        "compute_val_loss": bool(train_cfg.get("compute_val_loss", True)),
        "devices": "auto" if distributed else 1,
        "strategy": "ddp" if distributed else "auto",
        "train_log_sync_dist": distributed,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
    }

    if resume_ckpt is not None:
        raw_kwargs["resume"] = str(resume_ckpt)

    if wandb_settings["enabled"]:
        raw_kwargs["project"] = wandb_settings["project"]
        raw_kwargs["run"] = wandb_settings["run"]

    aug_cfg = cfg.get("augmentation")
    if aug_cfg is not None:
        raw_kwargs["aug_config"] = aug_cfg

    return filter_train_kwargs(raw_kwargs, allowed_fields)


def set_reproducibility(seed: int, deterministic: bool = True) -> None:
    """Seed RNGs consistently across processes."""
    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def build_session_guard_callback(
    output_dir: Path,
    target_epochs: int,
    max_session_minutes: float | None = None,
    max_session_epochs: int | None = None,
    keep_all_checkpoints: bool = False,
    wandb_run_id: str | None = None,
) -> Any:
    """Build a zero-collective callback enforcing Kaggle 12h session caps and disk cleanup.

    Intentionally avoids any ``torch.distributed`` / NCCL / Gloo collective calls in
    ``on_train_epoch_end`` so it can never cause a DDP epoch-boundary deadlock.
    """
    import pytorch_lightning as pl

    class SessionGuardCallback(pl.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.output_dir = Path(output_dir)
            self.target_epochs = int(target_epochs)
            self.max_session_minutes = float(max_session_minutes) if max_session_minutes else None
            self.max_session_epochs = int(max_session_epochs) if max_session_epochs else None
            self.keep_all_checkpoints = bool(keep_all_checkpoints)
            self.wandb_run_id = wandb_run_id
            self.start_time = time.monotonic()
            self.session_epochs_done = 0
            self.stopped_early_for_session = False
            self.stop_reason: str | None = None
            self._stop_sentinel = self.output_dir / ".session_stop_signal"

        def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            self.start_time = time.monotonic()
            if trainer.is_global_zero and self._stop_sentinel.exists():
                try:
                    self._stop_sentinel.unlink()
                except OSError:
                    pass

        def _prune_periodic_ckpts(self) -> None:
            if self.keep_all_checkpoints:
                return
            for path in self.output_dir.glob("checkpoint_*.ckpt"):
                if path.name == "last.ckpt":
                    continue
                try:
                    path.unlink()
                except OSError:
                    pass

        def _write_status(self, trainer: pl.Trainer, finished_flag: bool) -> None:
            if not trainer.is_global_zero:
                return
            completed_epochs = int(trainer.current_epoch) + 1
            elapsed_min = (time.monotonic() - self.start_time) / 60.0
            status = "completed" if (completed_epochs >= self.target_epochs or (finished_flag and not self.stopped_early_for_session)) else "paused_for_resume"
            payload = {
                "status": status,
                "completed_epochs": completed_epochs,
                "target_epochs": self.target_epochs,
                "session_epochs_done": self.session_epochs_done,
                "elapsed_minutes": round(elapsed_min, 2),
                "stop_reason": self.stop_reason,
                "last_ckpt": str((self.output_dir / "last.ckpt").resolve()) if (self.output_dir / "last.ckpt").is_file() else None,
                "best_ckpt": str((self.output_dir / "checkpoint_best_total.pth").resolve()) if (self.output_dir / "checkpoint_best_total.pth").is_file() else None,
                "best_rsna_ckpt": str((self.output_dir / "checkpoint_best_rsna.pth").resolve()) if (self.output_dir / "checkpoint_best_rsna.pth").is_file() else None,
                "wandb_run_id": self.wandb_run_id,
            }
            status_path = self.output_dir / "run_status.json"
            tmp = status_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(status_path)

        def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            self.session_epochs_done += 1
            completed_epochs = int(trainer.current_epoch) + 1
            elapsed_min = (time.monotonic() - self.start_time) / 60.0

            if trainer.is_global_zero:
                self._prune_periodic_ckpts()

            should_stop = False
            reason: str | None = None
            if completed_epochs < self.target_epochs:
                if self.max_session_epochs is not None and self.session_epochs_done >= self.max_session_epochs:
                    should_stop = True
                    reason = f"Reached session epoch cap ({self.session_epochs_done}/{self.max_session_epochs} epochs this session)"
                elif self.max_session_minutes is not None and elapsed_min >= self.max_session_minutes:
                    should_stop = True
                    reason = f"Reached session time cap ({elapsed_min:.1f} >= {self.max_session_minutes:.1f} min)"
                elif self._stop_sentinel.is_file():
                    should_stop = True
                    reason = "Session stop signal received from rank 0"

            if should_stop:
                if trainer.is_global_zero:
                    try:
                        self._stop_sentinel.write_text(str(reason or "stop") + "\n", encoding="utf-8")
                    except OSError:
                        pass
                self.stopped_early_for_session = True
                self.stop_reason = str(reason)
                trainer.should_stop = True
                if trainer.is_global_zero:
                    print(
                        f"\n[SessionGuard] Stopping cleanly after epoch {completed_epochs}/{self.target_epochs}: {reason}\n"
                        f"[SessionGuard] Resume next Kaggle session with --resume (last.ckpt saved in {self.output_dir})",
                        flush=True,
                    )

            self._write_status(trainer, finished_flag=False)

        def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            if trainer.is_global_zero:
                self._prune_periodic_ckpts()
                if self._stop_sentinel.exists():
                    try:
                        self._stop_sentinel.unlink()
                    except OSError:
                        pass
            self._write_status(trainer, finished_flag=True)

    return SessionGuardCallback()


def _export_final_fallback_checkpoint(
    output_dir: Path,
    module: Any,
    model_config: Any,
    train_config: Any,
) -> Path | None:
    """Write a lightweight ``checkpoint_final.pth`` so evaluation always has a .pth weight file."""
    import torch

    final_path = output_dir / "checkpoint_final.pth"
    model_obj = getattr(module, "model", None)
    if model_obj is None:
        return None
    mc_dump = model_config.model_dump() if hasattr(model_config, "model_dump") else {}
    tc_dump = train_config.model_dump() if hasattr(train_config, "model_dump") else {}
    args_dict = dict(mc_dump)
    args_dict.update({k: v for k, v in tc_dump.items() if k not in args_dict})
    args_dict["num_classes"] = int(getattr(model_config, "num_classes", 1))
    args_dict["class_names"] = ["Lung Opacity"]
    payload = {
        "model": {k: v.detach().cpu() for k, v in model_obj.state_dict().items()},
        "model_config": mc_dump,
        "model_name": str(getattr(model_config, "model_name", "RFDETRSmall") or "RFDETRSmall"),
        "args": args_dict,
    }
    torch.save(payload, str(final_path))
    return final_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-GPU DDP RF-DETR Small training for RSNA Pneumonia")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rfdetr_research.yaml"),
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=VALID_MODES,
        default="baseline",
        help="Backbone mode: baseline (default RF-DETR), ssl (CXR P16), or supervised (ImageNet ViT-S/16)",
    )
    parser.add_argument("--ssl-backbone", type=Path, default=None, help="Path to SSL P16 backbone checkpoint")
    parser.add_argument(
        "--supervised-model-id",
        type=str,
        default=None,
        help=f"timm model ID for supervised mode (default: {DEFAULT_SUPERVISED_MODEL_ID})",
    )
    parser.add_argument(
        "--supervised-backbone",
        type=Path,
        default=None,
        help="Optional local checkpoint for supervised ViT-S/16 weights (offline fallback)",
    )
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Override COCO dataset directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override run output directory")
    parser.add_argument("--run-name", type=str, default=None, help="Run name (checkpoint subdir & W&B/Forge run)")
    parser.add_argument("--epochs", type=int, default=None, help="Override total target epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-GPU batch size")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override gradient accumulation steps")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader workers per rank")
    parser.add_argument("--resolution", type=int, default=None, help="Override model input resolution (e.g. 512)")
    parser.add_argument("--lr", type=float, default=None, help="Override decoder learning rate")
    parser.add_argument("--lr-encoder", type=float, default=None, help="Override encoder learning rate")
    parser.add_argument("--lr-scheduler", type=str, choices=("step", "cosine"), default=None, help="Override LR scheduler")
    parser.add_argument("--eval-interval", type=int, default=None, help="Run validation every N epochs")
    parser.add_argument("--checkpoint-interval", type=int, default=None, help="Save periodic checkpoint every N epochs")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")

    # Early stopping toggles
    es_group = parser.add_mutually_exclusive_group()
    es_group.add_argument("--early-stopping", dest="early_stopping", action="store_true", help="Enable early stopping on EMA val metric")
    es_group.add_argument("--no-early-stopping", dest="early_stopping", action="store_false", help="Disable early stopping (run full epochs)")
    parser.set_defaults(early_stopping=None)
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience in epochs (default from YAML: 15)")
    parser.add_argument("--early-stopping-min-delta", type=float, default=None, help="Minimum val improvement to reset patience")

    # Per-epoch official RSNA evaluation toggle
    rsna_group = parser.add_mutually_exclusive_group()
    rsna_group.add_argument("--rsna-eval", dest="rsna_eval", action="store_true", help="Enable per-epoch RSNA metric callback")
    rsna_group.add_argument("--no-rsna-eval", dest="rsna_eval", action="store_false", help="Disable per-epoch RSNA metric callback")
    parser.set_defaults(rsna_eval=None)
    parser.add_argument("--rsna-eval-interval", type=int, default=None, help="Compute per-epoch RSNA metric every N epochs")
    parser.add_argument("--box-resize-factor", type=float, default=None, help="Box resize factor for RSNA eval (default: 1.0)")

    # Session limit & resume options (Kaggle 12h protection)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint: 'auto' (uses output_dir/last.ckpt if present) or explicit path to .ckpt",
    )
    parser.add_argument(
        "--max-session-minutes",
        type=float,
        default=None,
        help="Stop cleanly after N wall-clock minutes so Kaggle saves last.ckpt before 12h cutoff",
    )
    parser.add_argument(
        "--max-session-epochs",
        type=int,
        default=None,
        help="Stop cleanly after N epochs in this session (resume later with --resume)",
    )
    parser.add_argument(
        "--keep-all-checkpoints",
        action="store_true",
        help="Do not prune periodic checkpoint_{epoch}.ckpt files (may exceed Kaggle 19.5 GiB disk)",
    )

    # Forge / W&B logging
    parser.add_argument("--wandb-project", type=str, default=None, help="Override Forge/W&B project name")
    parser.add_argument("--wandb-entity", type=str, default=None, help="Override Forge/W&B entity")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Forge/W&B logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml_config(args.config)

    data_cfg = cfg.get("data", {})
    model_cfg_yaml = cfg.get("model", {})
    train_cfg_yaml = cfg.get("training", {})
    ssl_cfg_yaml = cfg.get("ssl", {})
    sup_cfg_yaml = cfg.get("supervised", {})
    eval_cfg_yaml = cfg.get("evaluation", {})
    session_cfg_yaml = cfg.get("session", {})
    ckpt_cfg = cfg.get("checkpoint", {})
    log_cfg = cfg.get("logging", {})

    rank = get_rank()
    local_rank = get_local_rank()
    world_size = get_world_size()

    warnings.filterwarnings(
        "ignore",
        message=r".*The AccumulateGrad node's stream does not match.*",
        category=UserWarning,
    )

    import torch

    if torch.cuda.is_available():
        visible_gpus = torch.cuda.device_count()
        if visible_gpus < world_size:
            raise RuntimeError(
                f"torchrun launched {world_size} processes, but only {visible_gpus} CUDA GPU(s) are visible."
            )
        if "LOCAL_RANK" in os.environ:
            torch.cuda.set_device(local_rank)
        gpu_name = torch.cuda.get_device_name(local_rank if "LOCAL_RANK" in os.environ else 0)
    else:
        visible_gpus = 0
        gpu_name = "CPU"

    seed = int(args.seed if args.seed is not None else train_cfg_yaml.get("seed", 42))
    deterministic = bool(train_cfg_yaml.get("deterministic", True))
    set_reproducibility(seed, deterministic=deterministic)

    dataset_dir = args.dataset_dir or Path(data_cfg.get("dataset_dir", "/kaggle/working/dataset_coco_new"))
    run_name = args.run_name or f"rfdetr-new-{args.mode}-s{seed}"
    output_dir = args.output_dir or (
        Path(ckpt_cfg.get("output_dir", "/kaggle/working/checkpoints/new_train")) / run_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    resolution = int(args.resolution if args.resolution is not None else model_cfg_yaml.get("resolution", 512))
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")

    resume_ckpt = resolve_resume_checkpoint(args.resume, output_dir)
    if args.resume and args.resume.lower() == "auto" and resume_ckpt is None and is_main_process():
        print(f"[Resume] --resume auto requested, but no last.ckpt found in {output_dir}; starting fresh.", flush=True)

    train_stats = inspect_coco_split(dataset_dir, "train")
    valid_stats = inspect_coco_split(dataset_dir, "valid")

    wandb_settings = resolve_wandb_settings(log_cfg, args, run_name=run_name)
    wandb_run_id: str | None = None
    if wandb_settings["enabled"]:
        if wandb_settings["entity"]:
            os.environ["WANDB_ENTITY"] = str(wandb_settings["entity"])
        wandb_run_id = resolve_wandb_run_id(output_dir, run_name, resume_ckpt)

    rsna_eval_enabled = (
        bool(args.rsna_eval)
        if args.rsna_eval is not None
        else bool(eval_cfg_yaml.get("rsna_eval_per_epoch", True))
    )
    rsna_eval_interval = int(
        args.rsna_eval_interval
        if args.rsna_eval_interval is not None
        else eval_cfg_yaml.get("rsna_eval_interval", 1)
    )
    box_resize_factor = float(
        args.box_resize_factor
        if args.box_resize_factor is not None
        else eval_cfg_yaml.get("box_resize_factor", 1.0)
    )

    max_session_minutes = (
        args.max_session_minutes
        if args.max_session_minutes is not None
        else session_cfg_yaml.get("max_session_minutes", None)
    )
    if max_session_minutes is not None and float(max_session_minutes) <= 0:
        max_session_minutes = None
    max_session_epochs = (
        args.max_session_epochs
        if args.max_session_epochs is not None
        else session_cfg_yaml.get("max_session_epochs", None)
    )
    if max_session_epochs is not None and int(max_session_epochs) <= 0:
        max_session_epochs = None

    from rfdetr import RFDETRSmall
    from rfdetr.config import TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    allowed_fields = get_supported_train_fields(TrainConfig)
    # Pass wandb=True natively into TrainConfig (exact same path as verified Stage 1 Uji 3)
    # and use WANDB_RUN_ID / WANDB_RESUME env vars for seamless cross-session resume —
    # never mutate trainer.loggers after Trainer.__init__ under DDP.
    if wandb_settings["enabled"] and wandb_run_id and is_main_process():
        os.environ["WANDB_RUN_ID"] = wandb_run_id
        os.environ["WANDB_RESUME"] = "allow"

    train_kwargs, dropped_fields = build_train_kwargs(
        cfg=cfg,
        args=args,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        world_size=world_size,
        wandb_settings=wandb_settings,
        allowed_fields=allowed_fields,
        resume_ckpt=resume_ckpt,
    )

    # Seed PyTorch Lightning + DataLoader workers consistently across runs/ranks.
    import pytorch_lightning as pl

    pl.seed_everything(seed, workers=True)

    # Keep RF-DETR's native strategy="ddp" (proven deadlock-free in Stage 1 Uji 3).
    trainer_extra_kwargs: dict[str, Any] = {}
    if allowed_fields is not None and "devices" not in allowed_fields and "devices" in train_kwargs:
        trainer_extra_kwargs["devices"] = train_kwargs.pop("devices")
    if deterministic:
        # build_trainer() defaults to deterministic=False; pass "warn" so cuDNN stays
        # deterministic without crashing on CUDA ops like MSDeformAttn atomicAdd.
        trainer_extra_kwargs["deterministic"] = "warn"

    print(
        f"[DDP preflight] rank={rank}/{world_size} local_rank={local_rank} gpu={gpu_name} mode={args.mode}",
        flush=True,
    )

    # 1. Build RFDETRSmall on CPU solely to resolve pretrained weights & model_config cleanly
    # without holding a duplicate copy on GPU 0 during DDP.
    detector = RFDETRSmall(resolution=resolution, device="cpu")
    model_config = detector.model_config
    model_config.num_classes = int(model_cfg_yaml.get("num_classes", 1))
    model_config.model_name = "RFDETRSmall"
    del detector

    train_config = TrainConfig(**train_kwargs)
    module = RFDETRModelModule(model_config, train_config)

    # 2. Backbone injection (skipped on resume because last.ckpt already holds trained weights)
    if resume_ckpt is not None:
        backbone_audit: dict[str, Any] = {
            "mode": args.mode,
            "injected": False,
            "resumed_from": str(resume_ckpt.resolve()),
        }
    else:
        ssl_path = args.ssl_backbone or ssl_cfg_yaml.get("pretrained_backbone")
        sup_model_id = (
            args.supervised_model_id
            or sup_cfg_yaml.get("timm_model")
            or DEFAULT_SUPERVISED_MODEL_ID
        )
        sup_ckpt = args.supervised_backbone or sup_cfg_yaml.get("checkpoint_path")
        backbone_audit = apply_backbone_for_mode(
            module=module,
            mode=args.mode,
            ssl_backbone_path=ssl_path,
            supervised_model_id=str(sup_model_id),
            supervised_backbone_path=sup_ckpt,
        )

    datamodule = RFDETRDataModule(model_config, train_config)

    # 3. Extra callbacks (appended AFTER RF-DETR's COCOEvalCallback so RSNA table prints right below Val table)
    extra_callbacks: list[Any] = []
    if rsna_eval_enabled:
        conf_grid = tuple(float(c) for c in eval_cfg_yaml.get("conf_thresholds", DEFAULT_CONF_THRESHOLDS))
        extra_callbacks.append(
            build_rsna_eval_callback(
                dataset_dir=dataset_dir,
                eval_interval=rsna_eval_interval,
                conf_thresholds=conf_grid,
                box_resize_factor=box_resize_factor,
                output_dir=output_dir,
                model_config=model_config,
            )
        )

    session_guard = build_session_guard_callback(
        output_dir=output_dir,
        target_epochs=int(train_config.epochs),
        max_session_minutes=max_session_minutes,
        max_session_epochs=max_session_epochs,
        keep_all_checkpoints=bool(args.keep_all_checkpoints),
        wandb_run_id=wandb_run_id,
    )
    extra_callbacks.append(session_guard)

    trainer = build_trainer(
        train_config,
        model_config,
        extra_callbacks=extra_callbacks,
        **trainer_extra_kwargs,
    )

    if is_main_process():
        eff_bs = int(train_config.batch_size) * int(train_config.grad_accum_steps) * world_size
        dataset_summary_path = dataset_dir / "dataset_summary.json"
        dataset_summary = (
            json.loads(dataset_summary_path.read_text(encoding="utf-8"))
            if dataset_summary_path.is_file()
            else {}
        )

        run_metadata = {
            "mode": args.mode,
            "backbone": backbone_audit,
            "model_variant": str(model_cfg_yaml.get("variant", "RFDETRSmall")),
            "resolution": resolution,
            "run_name": run_name,
            "dataset_dir": str(dataset_dir.resolve()),
            "output_dir": str(output_dir.resolve()),
            "world_size": world_size,
            "visible_gpus": [torch.cuda.get_device_name(i) for i in range(visible_gpus)],
            "effective_batch_size": eff_bs,
            "train_split": train_stats,
            "valid_split": valid_stats,
            "split_manifest_sha256": dataset_summary.get("manifest_sha256"),
            "train_fraction": dataset_summary.get("train_fraction"),
            "balanced": dataset_summary.get("balanced", False),
            "rsna_eval_per_epoch": rsna_eval_enabled,
            "rsna_eval_interval": rsna_eval_interval,
            "box_resize_factor": box_resize_factor,
            "resume_ckpt": str(resume_ckpt.resolve()) if resume_ckpt else None,
            "max_session_minutes": max_session_minutes,
            "max_session_epochs": max_session_epochs,
            "wandb": {**wandb_settings, "run_id": wandb_run_id},
            "train_kwargs": train_kwargs,
            "dropped_train_kwargs": dropped_fields,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "rfdetr": package_version("rfdetr"),
            "pytorch_lightning": package_version("pytorch-lightning") or package_version("lightning"),
            "wandb_pkg": package_version("wandb"),
            "git_commit": git_commit_hash(Path(__file__).resolve().parents[1]),
        }

        meta_path = output_dir / "run_config.json"
        meta_path.write_text(json.dumps(run_metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        print("=" * 74, flush=True)
        print(f"RF-DETR Research Training — {run_name}", flush=True)
        print("=" * 74, flush=True)
        print(f"  Mode               : {args.mode}", flush=True)
        if backbone_audit.get("injected"):
            cov = backbone_audit.get("parameter_coverage", 0.0) * 100.0
            src = backbone_audit.get("checkpoint") or backbone_audit.get("source")
            print(f"  Backbone injected  : {src} (coverage={cov:.1f}%)", flush=True)
        elif resume_ckpt is not None:
            print(f"  Resume checkpoint  : {resume_ckpt}", flush=True)
        print(f"  rfdetr / torch     : {run_metadata['rfdetr']} / {run_metadata['torch']} (CUDA {run_metadata['cuda']})", flush=True)
        print(f"  GPUs (world_size)  : {world_size} ({', '.join(run_metadata['visible_gpus']) or 'CPU'})", flush=True)
        print(f"  Model / Resolution : RFDETRSmall / {resolution}x{resolution}", flush=True)
        print(
            f"  Batch / Accum / Eff: {train_config.batch_size} x {train_config.grad_accum_steps} x {world_size} = {eff_bs}",
            flush=True,
        )
        print(f"  Target Epochs/Seed : {train_config.epochs} / {seed} (scheduler={train_config.lr_scheduler})", flush=True)
        print(
            f"  Early Stopping     : {'ON (patience=' + str(train_config.early_stopping_patience) + ', min_delta=' + str(train_config.early_stopping_min_delta) + ')' if train_config.early_stopping else 'OFF'}",
            flush=True,
        )
        print(
            f"  Session Limits     : max_min={max_session_minutes or 'none'}, max_epochs={max_session_epochs or 'none'}",
            flush=True,
        )
        print(
            f"  Per-Epoch RSNA Eval: {'ENABLED (every ' + str(rsna_eval_interval) + ' ep)' if rsna_eval_enabled else 'DISABLED'}",
            flush=True,
        )
        print(f"  Train split        : {train_stats} (balanced={run_metadata['balanced']})", flush=True)
        print(f"  Valid split        : {valid_stats}", flush=True)
        print(f"  Forge / W&B        : {wandb_settings['reason']}", flush=True)
        if wandb_settings["enabled"]:
            print(f"    project={wandb_settings['project']}, run={wandb_settings['run']}, id={wandb_run_id}", flush=True)
        if dropped_fields:
            print(f"  Skipped unsupported TrainConfig fields: {dropped_fields}", flush=True)
        print(f"  Output dir         : {output_dir}", flush=True)
        print("=" * 74, flush=True)

    # 4. Run training
    trainer.fit(module, datamodule, ckpt_path=str(resume_ckpt) if resume_ckpt else None)

    if is_main_process():
        _export_final_fallback_checkpoint(output_dir, module, model_config, train_config)
        print("=" * 74, flush=True)
        if session_guard.stopped_early_for_session:
            print(f"[PAUSED] Session limit reached cleanly. Resume next session with --resume.", flush=True)
        else:
            print(f"[DONE] Training finished cleanly without deadlock!", flush=True)
        print(f"       Artifacts saved in: {output_dir}", flush=True)
        print("=" * 74, flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[new_train.train] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
