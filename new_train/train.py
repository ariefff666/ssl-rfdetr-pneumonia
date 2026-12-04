"""Simple, clean RF-DETR Small multi-GPU (DDP) training entrypoint.

Built directly on the official RF-DETR Python API (`RFDETRSmall` + `model.train(...)`)
to verify deadlock-free multi-GPU training on Kaggle (2x T4) with a fixed,
natural-distribution RSNA COCO dataset and Weights & Biases (CoreWeave Forge) logging.

Usage (single GPU):
    python -m new_train.train --config configs/rfdetr_research.yaml

Usage (multi-GPU DDP on Kaggle T4x2):
    torchrun --standalone --nproc_per_node=2 -m new_train.train \
        --config configs/rfdetr_research.yaml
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
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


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

    # Spot-check first and last images so broken symlinks fail fast before DDP starts.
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


# Kwargs handled directly by RFDETR.train() even on older rfdetr versions where
# they are forwarded to build_trainer(**trainer_kwargs) rather than TrainConfig.
ALWAYS_KEEP_MODEL_TRAIN_KWARGS = frozenset({"devices"})


def filter_train_kwargs(
    raw_kwargs: dict[str, Any],
    allowed_fields: set[str] | None,
) -> tuple[dict[str, Any], list[str]]:
    """Keep only kwargs accepted by the installed RF-DETR TrainConfig (plus model.train kwargs).

    Note: `resolution` is ALWAYS passed to `RFDETRSmall(resolution=...)` and must
    never be passed to `TrainConfig`.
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
) -> tuple[dict[str, Any], list[str]]:
    """Build clean kwargs for `RFDETRSmall.train(...)` from YAML + CLI overrides."""
    train_cfg = cfg.get("training", {})

    epochs = int(args.epochs if args.epochs is not None else train_cfg.get("epochs", 50))
    batch_size = int(args.batch_size if args.batch_size is not None else train_cfg.get("batch_size", 4))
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
        # Avoid spending the entire short smoke run inside LR warmup.
        warmup_epochs = 0.0

    eval_interval = int(
        args.eval_interval if args.eval_interval is not None else train_cfg.get("eval_interval", 1)
    )
    checkpoint_interval = int(
        args.checkpoint_interval
        if args.checkpoint_interval is not None
        else train_cfg.get("checkpoint_interval", 10)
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
        "early_stopping": bool(train_cfg.get("early_stopping", False)),
        "early_stopping_patience": int(train_cfg.get("early_stopping_patience", 10)),
        "early_stopping_min_delta": float(train_cfg.get("early_stopping_min_delta", 0.001)),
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple RF-DETR Small multi-GPU DDP training")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/rfdetr_research.yaml"),
        help="Path to YAML config file",
    )
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Override COCO dataset directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override run output directory")
    parser.add_argument("--run-name", type=str, default=None, help="Run name (checkpoint subdir & W&B/Forge run)")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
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
    parser.add_argument("--wandb-project", type=str, default=None, help="Override Forge/W&B project name")
    parser.add_argument("--wandb-entity", type=str, default=None, help="Override Forge/W&B entity")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Forge/W&B logging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml_config(args.config)

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    ckpt_cfg = cfg.get("checkpoint", {})
    log_cfg = cfg.get("logging", {})

    rank = get_rank()
    local_rank = get_local_rank()
    world_size = get_world_size()

    # Suppress noisy harmless PyTorch DDP stream warning on T4.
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

    seed = int(args.seed if args.seed is not None else train_cfg.get("seed", 42))
    deterministic = bool(train_cfg.get("deterministic", True))
    set_reproducibility(seed, deterministic=deterministic)

    dataset_dir = args.dataset_dir or Path(data_cfg.get("dataset_dir", "/kaggle/working/dataset_coco_new"))
    run_name = args.run_name or log_cfg.get("wandb_run_name") or "rfdetr-baseline"
    output_dir = args.output_dir or (Path(ckpt_cfg.get("output_dir", "/kaggle/working/checkpoints/new_train")) / run_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolution = int(args.resolution if args.resolution is not None else model_cfg.get("resolution", 512))
    if resolution <= 0:
        raise ValueError(f"resolution must be positive, got {resolution}")

    train_stats = inspect_coco_split(dataset_dir, "train")
    valid_stats = inspect_coco_split(dataset_dir, "valid")

    wandb_settings = resolve_wandb_settings(log_cfg, args, run_name=run_name)
    if wandb_settings["enabled"] and wandb_settings["entity"]:
        os.environ["WANDB_ENTITY"] = str(wandb_settings["entity"])

    # Import RF-DETR and inspect TrainConfig schema so incompatible keys are never sent.
    from rfdetr import RFDETRSmall
    from rfdetr.config import TrainConfig

    allowed_fields = get_supported_train_fields(TrainConfig)
    train_kwargs, dropped_fields = build_train_kwargs(
        cfg=cfg,
        args=args,
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        world_size=world_size,
        wandb_settings=wandb_settings,
        allowed_fields=allowed_fields,
    )

    print(
        f"[DDP preflight] rank={rank}/{world_size} local_rank={local_rank} gpu={gpu_name}",
        flush=True,
    )

    if is_main_process():
        eff_bs = int(train_kwargs["batch_size"]) * int(train_kwargs["grad_accum_steps"]) * world_size
        dataset_summary_path = dataset_dir / "dataset_summary.json"
        dataset_summary = (
            json.loads(dataset_summary_path.read_text(encoding="utf-8"))
            if dataset_summary_path.is_file()
            else {}
        )

        run_metadata = {
            "mode": "baseline",
            "model_variant": str(model_cfg.get("variant", "RFDETRSmall")),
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
            "wandb": wandb_settings,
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

        print("=" * 70, flush=True)
        print(f"RF-DETR Simple Multi-GPU Training — {run_name}", flush=True)
        print("=" * 70, flush=True)
        print(f"  rfdetr version     : {run_metadata['rfdetr']}", flush=True)
        print(f"  torch / cuda       : {run_metadata['torch']} / {run_metadata['cuda']}", flush=True)
        print(f"  GPUs (world_size)  : {world_size} ({', '.join(run_metadata['visible_gpus']) or 'CPU'})", flush=True)
        print(f"  Model / Resolution : RFDETRSmall / {resolution}x{resolution}", flush=True)
        print(
            f"  Batch / Accum / Eff: {train_kwargs['batch_size']} x {train_kwargs['grad_accum_steps']} x {world_size} = {eff_bs}",
            flush=True,
        )
        print(f"  Epochs / Seed      : {train_kwargs['epochs']} / {seed}", flush=True)
        print(f"  Train split        : {train_stats}", flush=True)
        print(f"  Valid split        : {valid_stats}", flush=True)
        print(f"  Forge / W&B        : {wandb_settings['reason']}", flush=True)
        if wandb_settings["enabled"]:
            print(f"    project={wandb_settings['project']}, run={wandb_settings['run']}", flush=True)
        if dropped_fields:
            print(f"  Skipped unsupported TrainConfig fields: {dropped_fields}", flush=True)
        print(f"  Output dir         : {output_dir}", flush=True)
        print("=" * 70, flush=True)

    # IMPORTANT: `resolution` belongs to ModelConfig (`RFDETRSmall(resolution=...)`),
    # NOT `TrainConfig`. Passing it here avoids Pydantic ValidationError across versions.
    model = RFDETRSmall(resolution=resolution)
    model.train(**train_kwargs)

    if is_main_process():
        print("=" * 70, flush=True)
        print(f"[DONE] Training finished cleanly without deadlock!", flush=True)
        print(f"       Artifacts saved in: {output_dir}", flush=True)
        print("=" * 70, flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[new_train.train] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
