"""Minimal RF-DETR Small training entrypoint for a two-GPU DDP smoke test."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2, help="Per-GPU batch size")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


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
        if not image_path.exists():
            raise FileNotFoundError(f"COCO image is missing or broken: {image_path}")
    positive_count = len(positive_ids)
    return {
        "images": len(images),
        "positive_images": positive_count,
        "negative_images": len(images) - positive_count,
        "boxes": len(annotations),
    }


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def write_run_config(path: Path, args: argparse.Namespace, torch: Any, world_size: int) -> None:
    config = {
        "model": "RFDETRSmall",
        "dataset_dir": str(args.dataset_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "epochs": args.epochs,
        "batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps * world_size,
        "seed": args.seed,
        "world_size": world_size,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "rfdetr": package_version("rfdetr"),
        "visible_gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }
    try:
        import subprocess

        config["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        config["git_commit"] = None
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)


def main() -> int:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.grad_accum_steps <= 0:
        raise ValueError("epochs, batch size, and gradient accumulation steps must be positive")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 2:
        raise RuntimeError(
            "This prototype is intended to test multi-GPU DDP. Launch with "
            "torchrun --standalone --nproc_per_node=2 ..."
        )

    import torch

    visible_gpus = torch.cuda.device_count()
    if not torch.cuda.is_available() or visible_gpus < world_size:
        raise RuntimeError(
            f"torchrun started {world_size} processes but only {visible_gpus} CUDA GPUs are visible"
        )
    print(
        f"[DDP preflight] rank={os.environ.get('RANK', '?')}/{world_size} "
        f"local_rank={local_rank} gpu={torch.cuda.get_device_name(local_rank)}",
        flush=True,
    )

    train_stats = inspect_coco_split(args.dataset_dir, "train")
    valid_stats = inspect_coco_split(args.dataset_dir, "valid")
    if valid_stats["positive_images"] == 0 or valid_stats["negative_images"] == 0:
        raise ValueError(
            "Validation must contain both positive and negative images for this DDP regression test"
        )

    if int(os.environ.get("RANK", "0")) == 0:
        write_run_config(args.output_dir / "run_config.json", args, torch, world_size)
        print(f"[DDP preflight] train={train_stats}", flush=True)
        print(f"[DDP preflight] valid={valid_stats}", flush=True)
        print(
            f"[DDP preflight] effective batch size="
            f"{args.batch_size * args.grad_accum_steps * world_size}",
            flush=True,
        )

    from rfdetr import RFDETRSmall

    model = RFDETRSmall()
    model.train(
        dataset_dir=str(args.dataset_dir),
        output_dir=str(args.output_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        seed=args.seed,
        devices="auto",
        checkpoint_interval=10,
        eval_interval=1,
        early_stopping=False,
        progress_bar="tqdm",
        tensorboard=False,
        wandb=False,
    )

    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[DDP] Training finished. Artifacts: {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[train] ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
