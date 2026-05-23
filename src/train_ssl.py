"""
train_ssl.py — Entry point for DINOv2 Domain-Adaptive Continual Pre-training.

This script trains the DINOv2 backbone using self-distillation (student-teacher)
on ALL RSNA chest X-ray images WITHOUT using any labels. The resulting backbone
weights capture medical-domain visual features.

Output:
    checkpoints/ssl/backbone_epoch_{N}.pth — Adapted DINOv2 backbone weights
    (to be loaded into RF-DETR for downstream pneumonia detection)

Usage (single GPU):
    python -m src.train_ssl --config configs/ssl_pretrain.yaml

Usage (multi-GPU via torchrun on Kaggle T4x2):
    torchrun --nproc_per_node=2 -m src.train_ssl --config configs/ssl_pretrain.yaml

Resume from a full SSL checkpoint:
    python -m src.train_ssl --config configs/ssl_pretrain.yaml --resume /path/to/checkpoint.pth
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

# Ensure project root is in Python path
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
import yaml

from src.data.dataset_ssl import SSLChestXrayDataset
from src.models.ssl_dinov2 import SSLDINOv2
from src.utils.logger import init_wandb, log_metrics, finish_wandb
from src.utils.metrics import MetricTracker


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def cosine_scheduler(
    base_value: float,
    final_value: float,
    epochs: int,
    warmup_epochs: int = 0,
    warmup_start_value: float = 0.0,
) -> list[float]:
    """Create a cosine annealing schedule with linear warmup."""
    warmup_schedule = []
    if warmup_epochs > 0:
        warmup_schedule = [
            warmup_start_value + (base_value - warmup_start_value) * i / warmup_epochs
            for i in range(warmup_epochs)
        ]

    cos_epochs = epochs - warmup_epochs
    cosine_schedule = [
        final_value + 0.5 * (base_value - final_value) * (1 + math.cos(math.pi * i / cos_epochs))
        for i in range(cos_epochs)
    ]

    return warmup_schedule + cosine_schedule


def setup_distributed():
    """Initialize distributed training if available."""
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    else:
        return 0, 0, 1


def cleanup_distributed():
    """Cleanup distributed processes."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    """Check if this is the main process (rank 0)."""
    return rank == 0


def distributed_mean(value: torch.Tensor) -> torch.Tensor:
    """Average a scalar tensor across ranks for consistent DDP logging."""
    value = value.detach()
    if dist.is_available() and dist.is_initialized():
        value = value.clone()
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= dist.get_world_size()
    return value


def distributed_any_nonfinite(value: torch.Tensor) -> bool:
    """Return True if any rank has NaN/Inf in the given tensor."""
    local_bad = not torch.isfinite(value.detach()).all().item()
    if dist.is_available() and dist.is_initialized():
        flag = value.new_tensor([1 if local_bad else 0], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.SUM)
        return flag.item() > 0
    return local_bad


def sync_model_state(module: nn.Module, src: int = 0) -> None:
    """Broadcast parameters and buffers so manual distributed training starts identical."""
    if not dist.is_available() or not dist.is_initialized():
        return
    for param in module.parameters():
        dist.broadcast(param.data, src=src)
    for buffer in module.buffers():
        dist.broadcast(buffer.data, src=src)


def sync_gradients(params: list[torch.nn.Parameter]) -> None:
    """Average gradients across ranks, matching DDP's effective update."""
    if not dist.is_available() or not dist.is_initialized():
        return
    world_size = dist.get_world_size()
    max_bucket_numel = 10_000_000
    has_grad = torch.tensor(
        [1 if param.grad is not None else 0 for param in params],
        device=params[0].device,
        dtype=torch.int32,
    )
    dist.all_reduce(has_grad, op=dist.ReduceOp.SUM)

    def flush(bucket: list[torch.Tensor]) -> None:
        if not bucket:
            return
        flat = torch.cat([grad.reshape(-1) for grad in bucket])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world_size)
        offset = 0
        for grad in bucket:
            numel = grad.numel()
            grad.copy_(flat[offset:offset + numel].view_as(grad))
            offset += numel

    buckets: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    bucket_sizes: dict[tuple[torch.device, torch.dtype], int] = {}
    for idx, param in enumerate(params):
        if has_grad[idx].item() == 0:
            continue
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        grad = param.grad.detach()
        key = (grad.device, grad.dtype)
        bucket = buckets.setdefault(key, [])
        bucket_size = bucket_sizes.get(key, 0)
        if bucket and bucket_size + grad.numel() > max_bucket_numel:
            flush(bucket)
            bucket.clear()
            bucket_size = 0
        bucket.append(grad)
        bucket_sizes[key] = bucket_size + grad.numel()

    for bucket in buckets.values():
        flush(bucket)


def main(
    config_path: str,
    resume_from: str | None = None,
    ddp_find_unused_override: bool | None = None,
    ddp_backend_override: str | None = None,
    use_amp_override: bool | None = None,
    lr_scale: float | None = None,
) -> None:
    """Main SSL pre-training loop."""
    cfg = load_config(config_path)
    if resume_from:
        cfg.setdefault("checkpoint", {})["resume_from"] = resume_from
    if ddp_find_unused_override is not None:
        cfg.setdefault("training", {})["ddp_find_unused_parameters"] = ddp_find_unused_override
    if ddp_backend_override is not None:
        cfg.setdefault("training", {})["ddp_backend"] = ddp_backend_override
    if use_amp_override is not None:
        cfg.setdefault("training", {})["use_amp"] = use_amp_override
    if lr_scale is not None:
        if lr_scale <= 0:
            raise ValueError("--lr-scale must be greater than 0")
        train_cfg = cfg.setdefault("training", {})
        train_cfg["learning_rate"] *= lr_scale
        train_cfg["min_lr"] *= lr_scale

    rank, local_rank, world_size = setup_distributed()

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if is_main_process(rank):
        print("=" * 70)
        print("DINOv2 Domain-Adaptive Continual Pre-training")
        print(f"Device: {device} | World size: {world_size}")
        print("=" * 70)

    # -------------------------------------------------------------------------
    # Dataset & DataLoader
    # -------------------------------------------------------------------------
    dataset = SSLChestXrayDataset(
        image_dir=cfg["data"]["image_dir"],
        image_size=cfg["data"]["image_size"],
        num_local_crops=cfg["augmentation"]["num_local_crops"],
        config=cfg["augmentation"],
    )

    sampler = DistributedSampler(dataset, shuffle=True) if world_size > 1 else None

    dataloader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    if is_main_process(rank):
        print(f"Dataset: {len(dataset)} images")
        print(f"Batches per epoch: {len(dataloader)}")

    train_cfg = cfg["training"]

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    model = SSLDINOv2(
        backbone_name=cfg["model"]["backbone"],
        projection_dim=cfg["model"]["projection_dim"],
        hidden_dim=cfg["model"]["hidden_dim"],
        out_dim=cfg["model"].get("out_dim", 65536),
        backbone_source=cfg["model"].get("backbone_source", "torchhub"),
        teacher_temp=train_cfg.get("teacher_temp", 0.04),
        student_temp=train_cfg.get("student_temp", 0.1),
        center_momentum=train_cfg.get("center_momentum", 0.9),
    ).to(device)

    frozen_unused = model.freeze_unused_student_parameters()
    if is_main_process(rank) and frozen_unused:
        print(
            "[SSL] Frozen unused student backbone parameters for DDP: "
            + ", ".join(frozen_unused)
        )

    ddp_backend = train_cfg.get("ddp_backend", "manual")
    if world_size > 1 and ddp_backend == "ddp":
        find_unused = train_cfg.get("ddp_find_unused_parameters", False)
        # Only wrap student parts in DDP (teacher is updated via EMA, not gradients)
        model.student_backbone = DDP(
            model.student_backbone, 
            device_ids=[local_rank],
            find_unused_parameters=find_unused,
        )
        model.student_head = DDP(
            model.student_head, 
            device_ids=[local_rank],
            find_unused_parameters=find_unused,
        )
    elif world_size > 1 and is_main_process(rank):
        print("[SSL] Using manual distributed gradient sync (DDP wrapper disabled).")

    # -------------------------------------------------------------------------
    # Optimizer & Schedulers
    # -------------------------------------------------------------------------
    # Keep frozen params in the optimizer list for backward-compatible resume
    # from checkpoints written before mask_token/pooler were frozen. They have
    # grad=None, so AdamW will not update them.
    params = list(model.student_backbone.parameters()) + list(model.student_head.parameters())
    optimizer = torch.optim.AdamW(
        params,
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    lr_schedule = cosine_scheduler(
        base_value=train_cfg["learning_rate"],
        final_value=train_cfg["min_lr"],
        epochs=train_cfg["epochs"],
        warmup_epochs=train_cfg["warmup_epochs"],
    )

    momentum_schedule = cosine_scheduler(
        base_value=train_cfg["momentum_teacher"],
        final_value=1.0,
        epochs=train_cfg["epochs"],
    )

    # Mixed precision scaler
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # -------------------------------------------------------------------------
    # Checkpointing — resume if specified
    # -------------------------------------------------------------------------
    ckpt_cfg = cfg["checkpoint"]
    save_dir = Path(ckpt_cfg["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0

    if ckpt_cfg.get("resume_from"):
        ckpt = torch.load(ckpt_cfg["resume_from"], map_location=device, weights_only=False)
        saved_state = ckpt["model_state_dict"]
        flat_state = {}
        
        for k, v in saved_state.items():
            # Jika item berupa Dictionary (seperti student_backbone, teacher_head)
            if isinstance(v, dict):
                for sub_k, sub_v in v.items():
                    clean_sub_k = sub_k.replace("module.", "")
                    # Sediakan dua versi (dengan dan tanpa 'module.') 
                    # PyTorch (strict=False) otomatis akan memilih nama layer yang cocok
                    flat_state[f"{k}.{clean_sub_k}"] = sub_v
                    flat_state[f"{k}.module.{clean_sub_k}"] = sub_v
            
            # Jika item langsung berupa Tensor tunggal (seperti 'center')
            else:
                flat_state[k] = v
                # Penyesuaian khusus untuk DINOv2: sinkronisasi nama loss center
                if k == "center":
                    flat_state["criterion.center"] = v
                    
        print("=> Memuat state_dict yang sudah diratakan (flattened) ke dalam model...")
        model.load_state_dict(flat_state, strict=False)
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except ValueError as exc:
            if is_main_process(rank):
                print(
                    "[SSL] WARNING: optimizer state did not match current "
                    f"parameter groups; continuing with a fresh optimizer. {exc}"
                )
        start_epoch = ckpt["epoch"] + 1
        if is_main_process(rank):
            print(
                f"Resumed from checkpoint epoch {start_epoch}; "
                f"next epoch: {start_epoch + 1}"
            )

    if world_size > 1 and ddp_backend != "ddp":
        sync_model_state(model, src=0)

    # -------------------------------------------------------------------------
    # W&B Logging
    # -------------------------------------------------------------------------
    if is_main_process(rank) and cfg["logging"]["use_wandb"]:
        init_wandb(
            project=cfg["logging"]["wandb_project"],
            run_name=cfg["logging"]["wandb_run_name"],
            config=cfg,
            tags=["ssl", "dinov2", "continual-pretraining", "chest-xray"],
        )

    # -------------------------------------------------------------------------
    # Training Loop
    # -------------------------------------------------------------------------
    log_every = cfg["logging"]["log_every_steps"]
    grad_clip = train_cfg["gradient_clip_norm"]
    stop_on_nonfinite_loss = train_cfg.get("stop_on_nonfinite_loss", True)

    for epoch in range(start_epoch, train_cfg["epochs"]):
        if sampler is not None:
            sampler.set_epoch(epoch)

        tracker = MetricTracker()
        epoch_start = time.time()

        # Set learning rate for this epoch
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_schedule[epoch]

        progress = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{train_cfg['epochs']}",
            disable=not is_main_process(rank),
        )

        for step, batch in enumerate(progress):
            global_step = epoch * len(dataloader) + step

            # Move data to device
            batch = {
                "global_1": batch["global_1"].to(device, non_blocking=True),
                "global_2": batch["global_2"].to(device, non_blocking=True),
                "local_crops": batch["local_crops"].to(device, non_blocking=True),
            }

            optimizer.zero_grad(set_to_none=True)

            # Forward + backward with mixed precision
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = model.compute_loss(batch)

            if distributed_any_nonfinite(loss):
                if is_main_process(rank):
                    debug_path = save_dir / f"nonfinite_epoch_{epoch + 1}_step_{step + 1}.pt"
                    torch.save(
                        {
                            "epoch": epoch,
                            "step": step,
                            "global_step": global_step,
                            "loss": loss.detach().float().cpu(),
                            "lr": lr_schedule[epoch],
                            "amp_enabled": use_amp,
                            "grad_scaler_scale": scaler.get_scale() if use_amp else None,
                            "center_norm": model.criterion.center.detach().float().norm().cpu(),
                            "teacher_entropy": (
                                model.criterion.last_teacher_entropy.detach().float().cpu()
                                if model.criterion.last_teacher_entropy is not None
                                else None
                            ),
                            "student_entropy": (
                                model.criterion.last_student_entropy.detach().float().cpu()
                                if model.criterion.last_student_entropy is not None
                                else None
                            ),
                        },
                        debug_path,
                    )
                    print(
                        "[SSL] ERROR: non-finite loss detected at "
                        f"epoch {epoch + 1}, step {step + 1}. "
                        f"Debug state saved to: {debug_path}"
                    )
                    print(
                        "[SSL] Stop this run and resume from the last clean "
                        "checkpoint; do not use checkpoints saved after this event."
                    )
                if stop_on_nonfinite_loss:
                    cleanup_distributed()
                    raise RuntimeError(
                        "Non-finite SSL loss detected. Resume from the last clean checkpoint."
                    )
                continue

            scaler.scale(loss).backward()
            # Gradient clipping
            scaler.unscale_(optimizer)
            if world_size > 1 and ddp_backend != "ddp":
                sync_gradients(params)
            nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(optimizer)
            scaler.update()

            # Update teacher EMA
            model.update_teacher(momentum=momentum_schedule[epoch])

            # Track metrics. Every rank must enter distributed collectives in
            # the same order; do not put distributed_mean inside rank-0 blocks.
            reduced_loss = distributed_mean(loss)
            loss_value = reduced_loss.item()
            tracker.update("loss", loss_value)
            progress.set_postfix({"loss": f"{loss_value:.4f}", "lr": f"{lr_schedule[epoch]:.6f}"})

            should_log = (global_step + 1) % log_every == 0
            teacher_entropy = None
            student_entropy = None
            if should_log and model.criterion.last_teacher_entropy is not None:
                teacher_entropy = distributed_mean(model.criterion.last_teacher_entropy).item()
            if should_log and model.criterion.last_student_entropy is not None:
                student_entropy = distributed_mean(model.criterion.last_student_entropy).item()

            # Log to W&B periodically
            if is_main_process(rank) and should_log:
                metrics = {
                    "ssl/loss": loss_value,
                    "ssl/loss_global": loss_value,
                    "ssl/learning_rate": lr_schedule[epoch],
                    "ssl/teacher_momentum": momentum_schedule[epoch],
                    "ssl/epoch": epoch + 1,
                    "ssl/center_norm": model.criterion.center.norm().item(),
                }
                if teacher_entropy is not None:
                    metrics["ssl/teacher_entropy"] = teacher_entropy
                if student_entropy is not None:
                    metrics["ssl/student_entropy"] = student_entropy
                log_metrics(metrics, step=global_step)

        # End of epoch
        epoch_time = time.time() - epoch_start
        avg_loss = tracker.average("loss")

        if is_main_process(rank):
            print(
                f"Epoch {epoch + 1} | Loss: {avg_loss:.4f} | "
                f"LR: {lr_schedule[epoch]:.6f} | Time: {epoch_time:.1f}s"
            )

            log_metrics({
                "ssl/epoch_loss": avg_loss,
                "ssl/epoch_time_sec": epoch_time,
            }, step=(epoch + 1) * len(dataloader))

            # Save checkpoint
            save_every = ckpt_cfg["save_every_epochs"]
            is_last = (epoch + 1) == train_cfg["epochs"]

            if (epoch + 1) % save_every == 0 or is_last:
                # Save full checkpoint (for resume)
                full_ckpt_path = save_dir / f"checkpoint_epoch_{epoch + 1}.pth"
                # Handle DDP module unwrapping
                student_bb = model.student_backbone
                if hasattr(student_bb, "module"):
                    student_bb = student_bb.module
                student_hd = model.student_head
                if hasattr(student_hd, "module"):
                    student_hd = student_hd.module

                torch.save({
                    "epoch": epoch,
                    "model_state_dict": {
                        "student_backbone": student_bb.state_dict(),
                        "student_head": student_hd.state_dict(),
                        "teacher_backbone": model.teacher_backbone.state_dict(),
                        "teacher_head": model.teacher_head.state_dict(),
                        "center": model.criterion.center,
                    },
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": avg_loss,
                    "config": cfg,
                }, full_ckpt_path)

                # Save standalone backbone weights (for RF-DETR integration)
                backbone_path = save_dir / f"backbone_epoch_{epoch + 1}.pth"
                torch.save(student_bb.state_dict(), backbone_path)

                print(f"  Saved checkpoint: {full_ckpt_path}")
                print(f"  Saved backbone: {backbone_path}")

    # Finish
    if is_main_process(rank):
        finish_wandb()
        print("\nSSL Pre-training complete!")
        print(f"Final backbone saved to: {save_dir / f'backbone_epoch_{train_cfg['epochs']}.pth'}")

    cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv2 SSL Continual Pre-training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/ssl_pretrain.yaml",
        help="Path to SSL config YAML",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a full SSL checkpoint to resume from.",
    )
    parser.add_argument(
        "--ddp-find-unused",
        action="store_true",
        help="Enable DDP find_unused_parameters as a fallback for new backbones.",
    )
    parser.add_argument(
        "--ddp-backend",
        choices=["manual", "ddp"],
        default=None,
        help="Distributed backend for SSL. Default/config is manual for Kaggle stability.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable AMP for numerical stability after a non-finite SSL loss.",
    )
    parser.add_argument(
        "--lr-scale",
        type=float,
        default=None,
        help="Scale SSL learning-rate schedule, e.g. 0.5 for recovery runs.",
    )
    args = parser.parse_args()
    main(
        args.config,
        args.resume,
        ddp_find_unused_override=True if args.ddp_find_unused else None,
        ddp_backend_override=args.ddp_backend,
        use_amp_override=False if args.no_amp else None,
        lr_scale=args.lr_scale,
    )
