"""Reproducible, resumable RF-DETR training for the RSNA experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


FRACTIONS = (0.25, 0.50, 0.75, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "ssl", "supervised"), required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fraction", type=float, choices=FRACTIONS, required=True)
    parser.add_argument("--ssl-checkpoint", type=Path)
    parser.add_argument("--supervised-checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=100, help="Total epochs for the whole experiment")
    parser.add_argument("--session-epochs", type=int, default=40, help="Maximum epochs in this Kaggle session")
    parser.add_argument(
        "--session-minutes",
        type=int,
        default=600,
        help="Request a clean stop at the next epoch boundary after this many minutes",
    )
    parser.add_argument("--batch-size", type=int, default=2, help="Per-GPU batch size")
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers per rank")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", default="rfdetr-rsna-research")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--no-wandb", action="store_true", help="Train with local CSV logs only")
    return parser.parse_args()


def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def inspect_coco_split(dataset_dir: Path, split: str) -> dict[str, int]:
    annotation_path = dataset_dir / split / "_annotations.coco.json"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing COCO annotations: {annotation_path}")
    with annotation_path.open("r", encoding="utf-8") as stream:
        coco = json.load(stream)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    if not images:
        raise ValueError(f"The {split} split has no images")
    image_ids = {image["id"] for image in images}
    positive_ids = {annotation["image_id"] for annotation in annotations}
    if not positive_ids.issubset(image_ids):
        raise ValueError(f"The {split} annotations reference missing image IDs")
    for image in images:
        image_path = dataset_dir / split / image["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(f"COCO image is missing or broken: {image_path}")
    return {
        "images": len(images),
        "positive_images": len(positive_ids),
        "negative_images": len(images) - len(positive_ids),
        "boxes": len(annotations),
    }


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def research_code_sha256() -> str:
    digest = hashlib.sha256()
    pipeline_root = Path(__file__).resolve().parents[1]
    paths = (
        Path(__file__).resolve(),
        Path(__file__).with_name("backbones.py"),
        Path(__file__).with_name("prepare_dataset.py"),
        Path(__file__).with_name("evaluate.py"),
        Path(__file__).with_name("run_notebook.py"),
        pipeline_root / "scripts" / "run_new_train.sh",
        pipeline_root / "configs" / "rfdetr_research.yaml",
    )
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def stable_run_id(output_dir: Path, mode: str, fraction: float, seed: int) -> str:
    identity = f"{output_dir.resolve()}|{mode}|{fraction:.2f}|{seed}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8]


def read_completed_epochs(output_dir: Path) -> int:
    progress_path = output_dir / "progress.json"
    if not progress_path.is_file():
        return 0
    try:
        return int(json.loads(progress_path.read_text(encoding="utf-8"))["completed_epochs"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid progress file: {progress_path}") from exc


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def build_session_limit_callback(
    start_completed: int,
    max_epochs: int,
    session_epochs: int,
    minutes: int,
    output_dir: Path,
    checkpoint_interval: int,
) -> Any:
    """Create a Lightning callback that stops cleanly after a saved epoch."""
    from pytorch_lightning.callbacks import Callback

    class SessionLimitCallback(Callback):
        def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
            self.started_at = time.monotonic()

        def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
            completed = trainer.current_epoch + 1
            epoch_limit = min(max_epochs, start_completed + session_epochs)
            time_limit_reached = (time.monotonic() - self.started_at) >= minutes * 60
            at_checkpoint_boundary = completed % checkpoint_interval == 0
            if completed < max_epochs and not at_checkpoint_boundary:
                return
            stop_now = (
                completed >= max_epochs
                or completed >= epoch_limit
                or time_limit_reached
            )
            last_checkpoint = output_dir / "last.ckpt"
            if not last_checkpoint.is_file():
                raise RuntimeError(
                    f"Expected rolling checkpoint at {last_checkpoint}; "
                    "checkpoint_interval must save before the session callback."
                )
            if trainer.is_global_zero:
                for temporary_checkpoint in output_dir.glob("checkpoint_*.ckpt"):
                    if temporary_checkpoint.name != "last.ckpt":
                        temporary_checkpoint.unlink(missing_ok=True)
                reason = "complete" if completed >= max_epochs else (
                    "session_time_limit" if time_limit_reached else (
                        "session_epoch_limit" if completed >= epoch_limit else "checkpoint"
                    )
                )
                write_json(
                    output_dir / "progress.json",
                    {
                        "completed_epochs": completed,
                        "target_epochs": max_epochs,
                        "stop_reason": reason,
                    },
                )
                write_json(
                    output_dir / "run_status.json",
                    {
                        "completed_epochs": completed,
                        "target_epochs": max_epochs,
                        "complete": completed >= max_epochs,
                        "last_checkpoint": str(last_checkpoint),
                        "stop_reason": reason,
                    },
                )
                print(
                    f"[checkpoint] Epoch {completed}/{max_epochs}; "
                    f"rolling checkpoint: {last_checkpoint}; reason={reason}",
                    flush=True,
                )
            if stop_now:
                trainer.should_stop = True

    return SessionLimitCallback()


def main() -> int:
    args = parse_args()
    if min(args.epochs, args.session_epochs, args.session_minutes, args.batch_size,
           args.grad_accum_steps, args.resolution) <= 0:
        raise ValueError("Epochs, session limits, batch size, accumulation, and resolution must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    checkpoint_interval = 2
    if args.epochs % checkpoint_interval:
        raise ValueError(
            f"--epochs must be divisible by {checkpoint_interval} so the final epoch is resumable"
        )
    if args.session_epochs < checkpoint_interval:
        raise ValueError(f"--session-epochs must be at least {checkpoint_interval}")
    if args.session_epochs % checkpoint_interval:
        args.session_epochs += checkpoint_interval - args.session_epochs % checkpoint_interval
        print(
            f"[session] Rounded session epoch cap up to {args.session_epochs} to reach a checkpoint",
            flush=True,
        )

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.mode == "ssl" and (args.ssl_checkpoint is None or not args.ssl_checkpoint.is_file()):
        raise FileNotFoundError("SSL mode requires an existing --ssl-checkpoint P16 backbone file")
    if args.mode == "supervised" and args.supervised_checkpoint is not None and not args.supervised_checkpoint.is_file():
        raise FileNotFoundError(f"Supervised checkpoint does not exist: {args.supervised_checkpoint}")
    if args.mode != "ssl" and args.ssl_checkpoint is not None:
        raise ValueError("--ssl-checkpoint is only valid with --mode ssl")
    if args.mode != "supervised" and args.supervised_checkpoint is not None:
        raise ValueError("--supervised-checkpoint is only valid with --mode supervised")

    import torch
    from pytorch_lightning import seed_everything

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    visible_gpus = torch.cuda.device_count()
    if not torch.cuda.is_available() or visible_gpus < world_size:
        raise RuntimeError(
            f"torchrun started {world_size} processes but only {visible_gpus} CUDA GPUs are visible"
        )
    torch.cuda.set_device(local_rank)
    seed_everything(args.seed, workers=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    train_stats = inspect_coco_split(args.dataset_dir, "train")
    valid_stats = inspect_coco_split(args.dataset_dir, "valid")
    if not valid_stats["positive_images"] or not valid_stats["negative_images"]:
        raise ValueError("Validation must include both positive and negative images")
    dataset_summary: dict[str, Any] = {}
    summary_path = args.dataset_dir / "dataset_summary.json"
    if summary_path.is_file():
        dataset_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        actual_fraction = float(dataset_summary.get("train_fraction", 1.0))
        if abs(actual_fraction - args.fraction) > 1e-9:
            raise ValueError(
                f"Dataset was prepared at fraction {actual_fraction}, but --fraction={args.fraction}"
            )
        dataset_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "last.ckpt"
    if checkpoint.exists() and not (args.output_dir / "progress.json").exists():
        raise ValueError(
            f"Found {checkpoint} without progress.json. Restore the complete saved output "
            "or use a new output directory; do not guess the resume epoch."
        )
    completed_before = read_completed_epochs(args.output_dir)
    if completed_before >= args.epochs:
        raise RuntimeError(
            f"This experiment already completed {completed_before}/{args.epochs} epochs. "
            "Use a new output directory for a new repeat."
        )

    run_id = stable_run_id(args.output_dir, args.mode, args.fraction, args.seed)
    run_name = f"rsna-frac{int(args.fraction * 100):03d}-{args.mode}-seed{args.seed}"
    config = {
        "model": "RFDETRSmall",
        "backbone_mode": args.mode,
        "dataset_dir": str(args.dataset_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "train_fraction": args.fraction,
        "epochs_total": args.epochs,
        "batch_size_per_gpu": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps * world_size,
        "resolution": args.resolution,
        "seed": args.seed,
        "world_size": world_size,
        "visible_gpu_names": [torch.cuda.get_device_name(i) for i in range(visible_gpus)],
        "ssl_checkpoint": str(args.ssl_checkpoint.resolve()) if args.ssl_checkpoint else None,
        "supervised_checkpoint": str(args.supervised_checkpoint.resolve()) if args.supervised_checkpoint else None,
        "supervised_model_id": "vit_small_patch16_224.augreg_in21k_ft_in1k" if args.mode == "supervised" else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "rfdetr": package_version("rfdetr"),
        "wandb_run_id": run_id,
        "wandb_project": args.wandb_project if not args.no_wandb else None,
        "train_split": train_stats,
        "valid_split": valid_stats,
        "split_manifest_sha256": dataset_summary.get("manifest_sha256"),
        "train_fraction_manifest_sha256": dataset_summary.get("train_fraction_manifest_sha256"),
        "source_labels_csv_sha256": dataset_summary.get("labels_csv_sha256"),
        "code_sha256": research_code_sha256(),
        "checkpoint_interval": checkpoint_interval,
        "session_epochs": args.session_epochs,
        "deterministic_algorithms": True,
    }
    config_path = args.output_dir / "run_config.json"
    if config_path.exists():
        old_config = json.loads(config_path.read_text(encoding="utf-8"))
        immutable = (
            "backbone_mode", "dataset_dir", "train_fraction", "epochs_total",
            "batch_size_per_gpu", "grad_accum_steps", "resolution", "seed",
            "ssl_checkpoint", "supervised_checkpoint", "supervised_model_id", "world_size",
            "split_manifest_sha256", "train_fraction_manifest_sha256", "source_labels_csv_sha256",
            "code_sha256",
        )
        changed = [key for key in immutable if old_config.get(key) != config.get(key)]
        if changed:
            raise ValueError(
                "This output directory already belongs to a different run/config. "
                f"Changed fields: {', '.join(changed)}. "
                "For a new experiment or smoke test, use a new --output-dir. "
                "To resume, restore the matching checkpoint and use the exact same "
                "code, dataset, and training settings."
            )
    elif rank() == 0:
        write_json(config_path, config)

    print(
        f"[DDP preflight] rank={rank()}/{world_size} local_rank={local_rank} "
        f"gpu={torch.cuda.get_device_name(local_rank)} mode={args.mode} "
        f"fraction={args.fraction:.2f}",
        flush=True,
    )
    if rank() == 0:
        print(f"[DDP preflight] train={train_stats}", flush=True)
        print(f"[DDP preflight] valid={valid_stats}", flush=True)
        print(f"[DDP preflight] effective batch size={config['effective_batch_size']}", flush=True)

    from rfdetr.config import RFDETRSmallConfig, TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    model_config = RFDETRSmallConfig(num_classes=1)
    train_config = TrainConfig(
        dataset_dir=str(args.dataset_dir),
        output_dir=str(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        seed=args.seed,
        resolution=args.resolution,
        num_workers=args.num_workers,
        checkpoint_interval=checkpoint_interval,
        eval_interval=1,
        early_stopping=False,
        progress_bar="tqdm",
        tensorboard=False,
        wandb=False,
        run_test=False,
    )
    module = RFDETRModelModule(model_config, train_config)

    if not checkpoint.exists():
        from .backbones import inject_ssl_backbone, inject_supervised_backbone

        if args.mode == "ssl":
            init_info = inject_ssl_backbone(module, args.ssl_checkpoint)
        elif args.mode == "supervised":
            init_info = inject_supervised_backbone(module, args.supervised_checkpoint)
        else:
            init_info = {"backbone_location": "RF-DETR pretrained default", "parameter_coverage": 1.0}
        config["backbone_initialization"] = init_info
        if rank() == 0:
            write_json(config_path, config)
        print(f"[backbone] {json.dumps(init_info, sort_keys=True)}", flush=True)
    else:
        print(f"[resume] Restoring model, optimizer, scheduler, and epoch from {checkpoint}", flush=True)

    datamodule = RFDETRDataModule(model_config, train_config)
    trainer = build_trainer(
        train_config,
        model_config,
        strategy="ddp" if world_size > 1 else "auto",
        devices=world_size,
        accelerator="gpu",
        log_every_n_steps=10,
    )

    if not args.no_wandb:
        if not os.environ.get("WANDB_API_KEY"):
            raise RuntimeError(
                "Forge/W&B logging is enabled but WANDB_API_KEY is missing. "
                "Add it as a Kaggle Secret or pass --no-wandb."
            )
        from pytorch_lightning.loggers import WandbLogger

        trainer.loggers.append(
            WandbLogger(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=run_name,
                id=run_id,
                resume="allow",
                group=f"fraction-{int(args.fraction * 100)}",
                tags=[args.mode, f"fraction-{int(args.fraction * 100)}", f"seed-{args.seed}"],
                save_dir=str(args.output_dir),
                log_model=False,
                config=config,
            )
        )

    # Keep the RF-DETR callback stack intact; append our session-boundary callback.
    stop_callback = build_session_limit_callback(
        completed_before,
        args.epochs,
        args.session_epochs,
        args.session_minutes,
        args.output_dir,
        checkpoint_interval,
    )
    trainer.callbacks.append(stop_callback)

    trainer.fit(module, datamodule, ckpt_path=str(checkpoint) if checkpoint.exists() else None)
    completed_after = trainer.current_epoch + 1
    if rank() == 0:
        if completed_after >= args.epochs:
            checkpoint.unlink(missing_ok=True)
        write_json(
            args.output_dir / "run_status.json",
            {
                "completed_epochs": completed_after,
                "target_epochs": args.epochs,
                "complete": completed_after >= args.epochs,
                "last_checkpoint": str(checkpoint),
            },
        )
        print(
            f"[run] {'Complete' if completed_after >= args.epochs else 'Paused cleanly'}: "
            f"{completed_after}/{args.epochs} epochs; logs/checkpoints at {args.output_dir}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[train] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
