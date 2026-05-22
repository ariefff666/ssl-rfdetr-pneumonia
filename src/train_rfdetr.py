"""
train_rfdetr.py — Entry point for RF-DETR fine-tuning on RSNA Pneumonia Detection.

Uses the RF-DETR Custom Training API (PyTorch Lightning primitives) for full control
over the training loop, enabling custom callbacks like RSNA evaluation.

Supports three backbone modes:
  1. WITH SSL backbone: Load domain-adapted DINOv2 weights → fine-tune RF-DETR
  2. WITHOUT SSL (baseline): Use original DINOv2 weights → fine-tune RF-DETR
  3. WITH Supervised ViT: Load ImageNet-supervised ViT weights → fine-tune RF-DETR

Usage:
    # WITH SSL backbone
    torchrun --nproc_per_node=2 -m src.train_rfdetr \\
        --config configs/finetune_rfdetr.yaml \\
        --ssl-backbone /path/to/backbone_epoch_100.pth \\
        --run-name rfdetr-ssl

    # BASELINE (original DINOv2)
    torchrun --nproc_per_node=2 -m src.train_rfdetr \\
        --config configs/finetune_rfdetr.yaml \\
        --run-name rfdetr-baseline

    # ViT SUPERVISED
    torchrun --nproc_per_node=2 -m src.train_rfdetr \\
        --config configs/finetune_rfdetr.yaml \\
        --supervised-backbone \\
        --run-name rfdetr-supervised
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

# Ensure project root is in Python path
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_model_config_class(variant: str):
    """Get the RF-DETR config class for the given variant."""
    from rfdetr.config import (
        RFDETRSmallConfig,
    )
    # Map variant name to config class
    variant_map = {
        "RFDETRSmall": RFDETRSmallConfig,
    }
    # Try dynamic import for other variants
    if variant not in variant_map:
        try:
            from rfdetr import config as rfdetr_config
            config_cls_name = f"{variant}Config"
            if hasattr(rfdetr_config, config_cls_name):
                variant_map[variant] = getattr(rfdetr_config, config_cls_name)
        except (ImportError, AttributeError):
            pass

    if variant not in variant_map:
        raise ValueError(f"Unknown RF-DETR variant: {variant}. Available: {list(variant_map.keys())}")
    return variant_map[variant]


def get_model_class(variant: str):
    """Dynamically import the correct RF-DETR model class."""
    import rfdetr
    variant_map = {
        "RFDETRNano": rfdetr.RFDETRNano,
        "RFDETRSmall": rfdetr.RFDETRSmall,
        "RFDETRMedium": rfdetr.RFDETRMedium,
        "RFDETRLarge": rfdetr.RFDETRLarge,
    }
    if variant not in variant_map:
        raise ValueError(f"Unknown RF-DETR variant: {variant}.")
    return variant_map[variant]


# Medical CXR augmentation config (sesuai Proposal Tabel III-7)
MEDICAL_AUG_CONFIG = {
    "HorizontalFlip": {"p": 0.5},
    "RandomBrightnessContrast": {
        "brightness_limit": 0.2,
        "contrast_limit": 0.2,
        "p": 0.3,
    },
    "GaussianBlur": {"blur_limit": [3, 7], "p": 0.1},
    "GaussNoise": {"var_limit": [10, 50], "p": 0.1},
}


# ─────────────────────────────────────────────────────────────────────────────
# Backbone Injection
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_rfdetr_key(key: str) -> str:
    """
    Normalize an RF-DETR backbone key to DINOv2-equivalent naming.

    RF-DETR uses HuggingFace's Dinov2Model internally, which has different
    key naming than Facebook's DINOv2 from torch.hub.
    """
    # Remove leading index prefix (e.g., "0.")
    key = re.sub(r"^\d+\.", "", key)

    # Embeddings: strip the long prefix
    key = key.replace("encoder.encoder.embeddings.", "")
    key = key.replace("patch_embeddings.projection.", "patch_embed.proj.")
    key = key.replace("position_embeddings", "pos_embed")

    # Encoder layers → blocks
    key = re.sub(r"encoder\.encoder\.encoder\.layer\.(\d+)\.", r"blocks.\1.", key)
    key = re.sub(r"encoder\.encoder\.layer\.(\d+)\.", r"blocks.\1.", key)
    key = re.sub(r"encoder\.layer\.(\d+)\.", r"blocks.\1.", key)

    # Attention
    key = key.replace("attention.output.dense.", "attn.proj.")
    key = key.replace("attention.attention.query.", "attn.q.")
    key = key.replace("attention.attention.key.", "attn.k.")
    key = key.replace("attention.attention.value.", "attn.v.")

    # Layer scale
    key = key.replace("layer_scale1.lambda1", "ls1.gamma")
    key = key.replace("layer_scale2.lambda1", "ls2.gamma")

    # Final layer norm
    key = key.replace("encoder.encoder.layernorm.", "norm.")
    key = re.sub(r"^encoder\.layernorm\.", "norm.", key)

    return key


def _find_backbone(model):
    """Locate the backbone module inside an RF-DETR model."""
    for attr_path in ["model.backbone", "model.model.backbone", "backbone"]:
        obj = model
        try:
            for attr in attr_path.split("."):
                obj = getattr(obj, attr)
            return obj, attr_path
        except AttributeError:
            continue
    return None, None


def inject_ssl_backbone(model, ssl_backbone_path: str) -> None:
    """
    Inject SSL pre-trained DINOv2 weights into RF-DETR's backbone.

    Handles architecture mismatch between Facebook DINOv2 (patch_size=14,
    fused QKV) and RF-DETR's HuggingFace DINOv2 (patch_size=16, separate Q/K/V).
    """
    print(f"\n[SSL] Loading domain-adapted backbone from: {ssl_backbone_path}")
    ssl_state_dict = torch.load(ssl_backbone_path, map_location="cpu", weights_only=True)

    backbone, attr_path = _find_backbone(model)
    if backbone is None:
        print("[SSL] ERROR: Could not locate backbone in RF-DETR model.")
        return

    print(f"[SSL] Found backbone at: {attr_path}")
    rfdetr_state = backbone.state_dict()
    new_state = dict(rfdetr_state)

    # Detect format: Patch 16 (RF-DETR/HuggingFace) or Patch 14 (Facebook)
    is_patch16 = any(
        "encoder.encoder" in k or "patch_embeddings" in k or "embeddings" in k
        for k in ssl_state_dict.keys()
    )

    if is_patch16:
        print("[SSL] Format: RF-DETR/HuggingFace Style (Patch 16) — direct 1:1 injection")
        loaded = 0
        for rf_key in rfdetr_state.keys():
            for ssl_key in ssl_state_dict.keys():
                if rf_key == ssl_key or rf_key.endswith("." + ssl_key):
                    if rfdetr_state[rf_key].shape == ssl_state_dict[ssl_key].shape:
                        new_state[rf_key] = ssl_state_dict[ssl_key]
                        loaded += 1
                        break
        backbone.load_state_dict(new_state)
        total = len(rfdetr_state)
        print(f"[SSL] Loaded: {loaded}/{total} ({loaded/total*100:.1f}%)")
        return

    # Facebook torch.hub format — needs QKV splitting
    print("[SSL] Format: Facebook torch.hub Style (Patch 14) — splitting QKV/SwiGLU")
    rfdetr_norm_map = {_normalize_rfdetr_key(k): k for k in rfdetr_state}
    loaded, skipped = 0, 0

    for ssl_key, ssl_val in ssl_state_dict.items():
        if ssl_key in ("pos_embed", "register_tokens") or "patch_embed" in ssl_key:
            skipped += 1
            continue

        # Fused QKV → separate Q, K, V
        if ".attn.qkv." in ssl_key:
            suffix = ssl_key.rsplit(".", 1)[-1]
            prefix = ssl_key.split(".attn.qkv.")[0]
            dim = ssl_val.shape[0] // 3
            for i, part in enumerate(["q", "k", "v"]):
                nk = f"{prefix}.attn.{part}.{suffix}"
                if nk in rfdetr_norm_map:
                    val = ssl_val[i*dim:(i+1)*dim]
                    tgt = rfdetr_norm_map[nk]
                    if rfdetr_state[tgt].shape == val.shape:
                        new_state[tgt] = val
                        loaded += 1
            continue

        # Fused SwiGLU w12 → separate w1, w2
        if ".mlp.w12." in ssl_key:
            suffix = ssl_key.rsplit(".", 1)[-1]
            prefix = ssl_key.split(".mlp.w12.")[0]
            dim = ssl_val.shape[0] // 2
            for i, part in enumerate(["w1", "w2"]):
                nk = f"{prefix}.mlp.{part}.{suffix}"
                if nk in rfdetr_norm_map:
                    val = ssl_val[i*dim:(i+1)*dim]
                    tgt = rfdetr_norm_map[nk]
                    if rfdetr_state[tgt].shape == val.shape:
                        new_state[tgt] = val
                        loaded += 1
            continue

        # Direct 1:1
        if ssl_key in rfdetr_norm_map:
            tgt = rfdetr_norm_map[ssl_key]
            if rfdetr_state[tgt].shape == ssl_val.shape:
                new_state[tgt] = ssl_val
                loaded += 1

    backbone.load_state_dict(new_state)
    print(f"[SSL] Loaded: {loaded}/{len(ssl_state_dict)} ({loaded/len(ssl_state_dict)*100:.1f}%)")


def inject_supervised_backbone(model) -> None:
    """
    Inject ViT Supervised (ImageNet-1k) weights into RF-DETR backbone.

    Uses timm's vit_small_patch16_224 as source, maps keys to RF-DETR/HuggingFace
    naming, and interpolates position embeddings from 14×14 → RF-DETR's grid.
    """
    try:
        import timm
    except ImportError:
        print("[Supervised] ERROR: timm not installed. Run: pip install timm")
        return

    print("\n[Supervised] Loading ViT-Small/16 ImageNet-supervised weights from timm...")
    timm_model = timm.create_model("vit_small_patch16_224", pretrained=True)
    timm_sd = timm_model.state_dict()

    backbone, attr_path = _find_backbone(model)
    if backbone is None:
        print("[Supervised] ERROR: Could not locate backbone.")
        return

    print(f"[Supervised] Found backbone at: {attr_path}")
    rfdetr_state = backbone.state_dict()
    new_state = dict(rfdetr_state)

    # Build key mapping: timm vit_small → RF-DETR HuggingFace DINOv2
    # timm uses: blocks.N.attn.qkv, blocks.N.mlp.fc1/fc2, norm1/norm2
    # RF-DETR uses: encoder.encoder.encoder.layer.N.attention.attention.query/key/value
    rfdetr_norm_map = {_normalize_rfdetr_key(k): k for k in rfdetr_state}

    loaded, skipped_shape, skipped_nomap = 0, 0, 0

    for timm_key, timm_val in timm_sd.items():
        # Skip cls_token, pos_embed, patch_embed (different grid sizes)
        if timm_key in ("cls_token", "pos_embed") or "patch_embed" in timm_key:
            continue
        # Skip head layers
        if "head" in timm_key or "pre_logits" in timm_key:
            continue

        # Fused QKV → separate Q, K, V
        if ".attn.qkv." in timm_key:
            suffix = timm_key.rsplit(".", 1)[-1]
            prefix = timm_key.split(".attn.qkv.")[0]
            dim = timm_val.shape[0] // 3
            for i, part in enumerate(["q", "k", "v"]):
                nk = f"{prefix}.attn.{part}.{suffix}"
                if nk in rfdetr_norm_map:
                    val = timm_val[i*dim:(i+1)*dim]
                    tgt = rfdetr_norm_map[nk]
                    if rfdetr_state[tgt].shape == val.shape:
                        new_state[tgt] = val
                        loaded += 1
                    else:
                        skipped_shape += 1
            continue

        # timm mlp.fc1 → DINOv2 mlp.w1 (or similar)
        mapped_key = timm_key
        mapped_key = mapped_key.replace(".mlp.fc1.", ".mlp.w1.")
        mapped_key = mapped_key.replace(".mlp.fc2.", ".mlp.w2.")
        mapped_key = mapped_key.replace(".norm.", ".norm.")

        if mapped_key in rfdetr_norm_map:
            tgt = rfdetr_norm_map[mapped_key]
            if rfdetr_state[tgt].shape == timm_val.shape:
                new_state[tgt] = timm_val
                loaded += 1
            else:
                skipped_shape += 1
        elif timm_key in rfdetr_norm_map:
            tgt = rfdetr_norm_map[timm_key]
            if rfdetr_state[tgt].shape == timm_val.shape:
                new_state[tgt] = timm_val
                loaded += 1
            else:
                skipped_shape += 1
        else:
            skipped_nomap += 1

    backbone.load_state_dict(new_state)
    total = len(timm_sd)
    print(f"\n[Supervised] === Injection Summary ===")
    print(f"[Supervised]   Loaded: {loaded}/{total}")
    print(f"[Supervised]   Shape mismatch: {skipped_shape}")
    print(f"[Supervised]   No mapping: {skipped_nomap}")
    print(f"[Supervised]   Transfer rate: {loaded/total*100:.1f}%")


def save_pretrain_weights(model, output_path: str) -> str | None:
    """Save modified model weights for use as pretrain_weights."""
    for attr_path_str in ["model.model.model", "model.model", "model"]:
        obj = model
        try:
            for attr in attr_path_str.split("."):
                obj = getattr(obj, attr)
            if callable(getattr(obj, 'state_dict', None)):
                torch.save(obj.state_dict(), output_path)
                print(f"[Backbone] Saved injected weights to: {output_path}")
                return output_path
        except AttributeError:
            continue
    print("[Backbone] WARNING: Could not save injected weights.")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main(config_path: str, ssl_backbone_path: str | None,
         supervised_backbone: bool, run_name: str | None,
         resume_from: str | None = None) -> None:
    """Main RF-DETR fine-tuning pipeline using Custom Training API (PTL)."""
    cfg = load_config(config_path)

    # Determine backbone mode
    if ssl_backbone_path:
        mode_str = "SSL backbone (domain-adapted DINOv2)"
        mode_suffix = "-ssl"
    elif supervised_backbone:
        mode_str = "ViT Supervised (ImageNet)"
        mode_suffix = "-supervised"
    else:
        mode_str = "BASELINE (original DINOv2)"
        mode_suffix = "-baseline"

    print("=" * 70)
    print(f"RF-DETR Fine-Tuning — {mode_str}")
    print("=" * 70)

    # ── Dataset Preparation ──────────────────────────────────────────────
    # NOTE: dataset_dir from config already includes fraction suffix
    # (set by run_kaggle.sh temp config). Do NOT append _frac again.
    # NOTE: This script runs as a SINGLE process. Lightning's build_trainer()
    # handles DDP internally — do NOT use torchrun with this script.
    dataset_dir = cfg["data"]["dataset_dir"]
    data_fraction = cfg["data"].get("data_fraction", 1.0)

    coco_train_ann = Path(dataset_dir) / "train" / "_annotations.coco.json"
    if not coco_train_ann.exists():
        print(f"\nCOCO dataset not found. Running data preparation (fraction={data_fraction})...")
        from src.data.prepare_coco import main as prepare_main
        prepare_main(config_path, data_fraction_override=data_fraction,
                     output_dir_override=dataset_dir)
    else:
        print(f"\nCOCO dataset found at: {dataset_dir}")

    # ── Model + Backbone Injection ───────────────────────────────────────
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    ckpt_cfg = cfg["checkpoint"]
    log_cfg = cfg["logging"]

    # Resolve run name
    final_run_name = (run_name or log_cfg["wandb_run_name"]) + mode_suffix
    output_dir = Path(ckpt_cfg["output_dir"]) / final_run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize model for backbone injection
    pretrain_weights_path = None
    ModelClass = get_model_class(model_cfg["variant"])
    resume_path = resume_from or train_cfg.get("resume_from")

    if ssl_backbone_path or supervised_backbone:
        print(f"\nInitializing {model_cfg['variant']} for backbone injection...")
        model = ModelClass()

        if ssl_backbone_path:
            inject_ssl_backbone(model, ssl_backbone_path)
        else:
            inject_supervised_backbone(model)

        pretrain_weights_path = str(output_dir / "rfdetr_injected_backbone.pth")
        pretrain_weights_path = save_pretrain_weights(model, pretrain_weights_path)
        del model
        torch.cuda.empty_cache()

    # ── Build PTL Components (RF-DETR Custom Training API) ───────────────
    from rfdetr.config import TrainConfig

    # Get model config class
    ModelConfigClass = get_model_config_class(model_cfg["variant"])
    model_config = ModelConfigClass(num_classes=model_cfg.get("num_classes", 1))

    # Build aug_config from YAML or use default medical config
    aug_cfg = cfg.get("augmentation", MEDICAL_AUG_CONFIG)

    # Build TrainConfig with all parameters
    train_config_kwargs = {
        "dataset_dir": dataset_dir,
        "epochs": train_cfg["epochs"],
        "batch_size": train_cfg["batch_size"],
        "grad_accum_steps": train_cfg["grad_accum_steps"],
        "output_dir": str(output_dir),
        "lr": train_cfg.get("learning_rate", 1e-4),
        "lr_encoder": train_cfg.get("lr_encoder", 5e-5),
        "weight_decay": train_cfg.get("weight_decay", 1e-4),
        "use_ema": True,
        "checkpoint_interval": 10,
        "num_workers": 4,
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 4,
    }

    # Scheduler settings
    if "lr_scheduler" in train_cfg:
        train_config_kwargs["lr_scheduler"] = train_cfg["lr_scheduler"]
    if "warmup_epochs" in train_cfg:
        train_config_kwargs["warmup_epochs"] = train_cfg["warmup_epochs"]

    # Early stopping
    if train_cfg.get("early_stopping"):
        train_config_kwargs["early_stopping"] = True
        if "early_stopping_patience" in train_cfg:
            train_config_kwargs["early_stopping_patience"] = train_cfg["early_stopping_patience"]
        if "early_stopping_min_delta" in train_cfg:
            train_config_kwargs["early_stopping_min_delta"] = train_cfg["early_stopping_min_delta"]

    # Resume vs pretrain_weights
    if resume_path:
        train_config_kwargs["resume"] = resume_path
    elif pretrain_weights_path:
        train_config_kwargs["pretrain_weights"] = pretrain_weights_path

    # Logging
    if log_cfg.get("use_wandb"):
        train_config_kwargs["wandb"] = True
        train_config_kwargs["project"] = log_cfg["wandb_project"]
        train_config_kwargs["run"] = final_run_name

    # Augmentation
    if aug_cfg:
        train_config_kwargs["aug_config"] = aug_cfg

    train_config = TrainConfig(**train_config_kwargs)

    print(f"\nTraining Configuration:")
    print(f"  Epochs: {train_config.epochs}")
    print(f"  Batch size (per GPU): {train_config.batch_size}")
    print(f"  Grad accum steps: {train_config.grad_accum_steps}")
    print(f"  LR (decoder): {train_config.lr}")
    print(f"  LR (encoder): {train_config.lr_encoder}")
    print(f"  Scheduler: {train_cfg.get('lr_scheduler', 'step')}")
    print(f"  Warmup epochs: {train_cfg.get('warmup_epochs', 0)}")
    print(f"  Output: {output_dir}")
    print(f"  W&B run: {final_run_name}")
    if pretrain_weights_path:
        print(f"  Pretrain weights: {pretrain_weights_path}")

    # ── Build PTL Trainer with Custom Callbacks ──────────────────────────
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer
    from src.callbacks.rsna_eval_callback import RSNAEvalCallback

    module = RFDETRModelModule(model_config, train_config)
    datamodule = RFDETRDataModule(model_config, train_config)

    # Multi-GPU strategy selection:
    # - DDP (torchrun): deadlocks on Kaggle T4 ❌
    # - DP: removed from Lightning ❌
    # - ddp_spawn: uses mp.spawn() from single process ✅
    # - Fallback: single GPU + grad_accum=2
    num_gpus = torch.cuda.device_count()

    if num_gpus > 1:
        strategy = "ddp_spawn"
        devices = num_gpus
        eff_bs = train_config.batch_size * train_config.grad_accum_steps * num_gpus
        strategy_label = f"ddp_spawn ({num_gpus} GPUs)"
    else:
        strategy = "auto"
        devices = 1
        eff_bs = train_config.batch_size * train_config.grad_accum_steps
        strategy_label = "single GPU"

    trainer = build_trainer(
        train_config,
        model_config,
        devices=devices,
        strategy=strategy,
    )

    # Add RSNA evaluation callback (extends, not replaces)
    rsna_callback = RSNAEvalCallback(
        dataset_dir=dataset_dir,
        eval_interval=1,
        box_resize_factor=0.875,  # RSNA box resizing strategy
    )
    trainer.callbacks.append(rsna_callback)

    print(f"\n  Devices: {devices} GPU(s) — {strategy_label}")
    print(f"  Effective batch size: {eff_bs} (batch={train_config.batch_size} × accum={train_config.grad_accum_steps} × gpus={devices})")
    print(f"  RSNA Eval: enabled (mAP@[0.4-0.75] every epoch)")

    # ── Train ────────────────────────────────────────────────────────────
    start_time = time.time()

    ckpt_path = train_config.resume if hasattr(train_config, 'resume') and train_config.resume else None
    trainer.fit(module, datamodule, ckpt_path=ckpt_path)

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time / 60:.1f} minutes")
    print(f"Checkpoints saved to: {output_dir}")

    # ── Save Metadata ────────────────────────────────────────────────────
    if trainer.is_global_zero:
        metadata = {
            "mode": "ssl" if ssl_backbone_path else ("supervised" if supervised_backbone else "baseline"),
            "ssl_backbone_path": ssl_backbone_path,
            "model_variant": model_cfg["variant"],
            "epochs": train_cfg["epochs"],
            "batch_size": train_cfg["batch_size"],
            "grad_accum_steps": train_cfg["grad_accum_steps"],
            "effective_batch_size": eff_bs,
            "lr": train_cfg.get("learning_rate"),
            "lr_encoder": train_cfg.get("lr_encoder"),
            "lr_scheduler": train_cfg.get("lr_scheduler", "step"),
            "warmup_epochs": train_cfg.get("warmup_epochs", 0),
            "data_fraction": data_fraction,
            "training_time_minutes": round(total_time / 60, 2),
            "output_dir": str(output_dir),
        }
        meta_path = output_dir / "training_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
        print(f"Metadata saved to: {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RF-DETR Fine-tuning for Pneumonia Detection")
    parser.add_argument("--config", type=str, default="configs/finetune_rfdetr.yaml",
                        help="Path to RF-DETR config YAML")
    parser.add_argument("--ssl-backbone", type=str, default=None,
                        help="Path to SSL pre-trained backbone .pth file.")
    parser.add_argument("--supervised-backbone", action="store_true",
                        help="Use ImageNet-supervised ViT-S/16 backbone (from timm).")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Custom W&B run name (default: from config + mode suffix)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from.")
    args = parser.parse_args()

    main(args.config, args.ssl_backbone, args.supervised_backbone,
         args.run_name, args.resume)
