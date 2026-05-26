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
    python -m src.train_rfdetr \\
        --config configs/finetune_rfdetr.yaml \\
        --ssl-backbone /path/to/backbone_epoch_100.pth \\
        --run-name rfdetr-ssl

    # BASELINE (original DINOv2)
    python -m src.train_rfdetr \\
        --config configs/finetune_rfdetr.yaml \\
        --run-name rfdetr-baseline

    # ViT SUPERVISED
    python -m src.train_rfdetr \\
        --config configs/finetune_rfdetr.yaml \\
        --supervised-backbone \\
        --run-name rfdetr-supervised

    # DDP timing run (launch through torchrun)
    torchrun --nproc_per_node=2 -m src.train_rfdetr \\
        --config configs/finetune_rfdetr.yaml \\
        --run-name rfdetr-baseline-ddp \\
        --ddp --strategy ddp_find_unused_parameters_true \\
        --grad-accum-steps 1 --num-workers 2
"""

import argparse
import contextlib
import gc
import json
import logging
import os
import random
import re
import shutil
import sys
import time
import types
import warnings
from pathlib import Path

# Ensure project root is in Python path
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
import numpy as np
import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _env_rank() -> int:
    """Return torchrun rank if present; otherwise single-process rank 0."""
    return int(os.environ.get("RANK", "0"))


def _env_world_size() -> int:
    """Return torchrun world size if present; otherwise 1."""
    return int(os.environ.get("WORLD_SIZE", "1"))


def _env_local_rank() -> int:
    """Return torchrun local rank if present; otherwise local GPU 0."""
    return int(os.environ.get("LOCAL_RANK", "0"))


def _is_rank_zero() -> bool:
    return _env_rank() == 0


def _set_reproducibility(seed: int | None, deterministic: bool = True) -> None:
    """Set common RNG controls for repeatable RF-DETR experiments."""
    if seed is None:
        return

    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        import pytorch_lightning as pl
        pl.seed_everything(seed, workers=True, verbose=False)
    except Exception:
        pass

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def _bind_cuda_device_for_rank() -> None:
    """Bind each torchrun worker to its own GPU before any CUDA work starts."""
    if not torch.cuda.is_available() or "LOCAL_RANK" not in os.environ:
        return

    local_rank = _env_local_rank()
    if local_rank < torch.cuda.device_count():
        torch.cuda.set_device(local_rank)


def _configure_console_noise_filters(distributed: bool) -> None:
    """Suppress known noisy warnings that do not affect the training result."""
    warnings.filterwarnings(
        "ignore",
        message=r".*`use_return_dict` is deprecated.*",
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*The AccumulateGrad node's stream does not match.*",
        category=UserWarning,
    )
    if distributed:
        warnings.filterwarnings(
            "ignore",
            message=r".*It is recommended to use `self\.log\(.*sync_dist=True.*",
            category=UserWarning,
        )
    try:
        torch.autograd.graph.set_warn_on_accumulate_grad_stream_mismatch(False)
    except AttributeError:
        pass
    logging.getLogger("transformers").setLevel(logging.ERROR)


def _wait_for_path(path: Path, timeout_sec: int = 1800) -> None:
    """Wait for rank 0 to create a file needed by all DDP ranks."""
    start = time.time()
    while not path.exists():
        if time.time() - start > timeout_sec:
            raise TimeoutError(f"Timed out waiting for file: {path}")
        time.sleep(2)


def _parse_devices_arg(devices: str | int | None) -> str | int:
    if devices is None:
        return 1
    if isinstance(devices, int):
        return devices
    devices = str(devices)
    if devices.isdigit():
        return int(devices)
    return devices


def _train_config_accepts(config_cls, name: str) -> bool:
    """Return whether the installed RF-DETR TrainConfig accepts a field."""
    fields = getattr(config_cls, "__dataclass_fields__", None)
    if fields is not None:
        return name in fields

    try:
        import inspect
        params = inspect.signature(config_cls).parameters
    except (TypeError, ValueError):
        return False

    if name in params:
        return True
    return any(param.kind == param.VAR_KEYWORD for param in params.values())


def _link_or_copy_file(src: Path, dst: Path) -> None:
    """Create a symlink for dataset files, falling back to a copy when needed."""
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src.resolve(), dst)
    except (OSError, NotImplementedError, FileExistsError):
        try:
            shutil.copy2(src, dst)
        except (shutil.SameFileError, FileExistsError):
            pass


def _link_or_copy_split(src_split: Path, dst_split: Path) -> None:
    """Mirror a COCO split directory without duplicating image data when possible."""
    if dst_split.exists() or dst_split.is_symlink():
        return
    try:
        os.symlink(src_split.resolve(), dst_split, target_is_directory=True)
        return
    except (OSError, NotImplementedError, FileExistsError):
        pass

    dst_split.mkdir(parents=True, exist_ok=True)
    for src_file in src_split.iterdir():
        dst_file = dst_split / src_file.name
        if src_file.is_file():
            _link_or_copy_file(src_file, dst_file)


def _filter_coco_to_positive_images(src_ann: Path, dst_split: Path) -> dict:
    """Write COCO annotations that exclude images without any boxes."""
    with open(src_ann, "r") as f:
        coco = json.load(f)

    image_ids_with_boxes = {ann["image_id"] for ann in coco.get("annotations", [])}
    kept_images = [img for img in coco.get("images", []) if img["id"] in image_ids_with_boxes]
    id_map = {img["id"]: idx + 1 for idx, img in enumerate(kept_images)}

    filtered_images = []
    for img in kept_images:
        new_img = dict(img)
        new_img["id"] = id_map[img["id"]]
        filtered_images.append(new_img)

    filtered_annotations = []
    for idx, ann in enumerate(coco.get("annotations", []), start=1):
        if ann["image_id"] not in id_map:
            continue
        new_ann = dict(ann)
        new_ann["id"] = idx
        new_ann["image_id"] = id_map[ann["image_id"]]
        filtered_annotations.append(new_ann)

    filtered = {
        "images": filtered_images,
        "annotations": filtered_annotations,
        "categories": coco.get("categories", []),
    }
    dst_split.mkdir(parents=True, exist_ok=True)
    with open(dst_split / "_annotations.coco.json", "w") as f:
        json.dump(filtered, f, indent=2)

    return {
        "src_images": len(coco.get("images", [])),
        "kept_images": len(filtered_images),
        "filtered_images": len(coco.get("images", [])) - len(filtered_images),
        "annotations": len(filtered_annotations),
    }


def _prepare_ddp_safe_val_dataset(source_dataset_dir: Path) -> tuple[Path, dict]:
    """
    Build a lightweight dataset view for RF-DETR DDP validation.

    Upstream RF-DETR reports DDP validation hangs when validation/test COCO JSON
    contains images without annotations. Keep the training split unchanged, but
    filter empty validation/test images for Lightning's distributed evaluator.
    """
    safe_dataset_dir = source_dataset_dir.with_name(
        f"{source_dataset_dir.name}_ddp_posval"
    )
    ready_marker = safe_dataset_dir / ".ready"
    if ready_marker.exists():
        with open(ready_marker, "r") as f:
            return safe_dataset_dir, json.load(f)

    if safe_dataset_dir.exists() or safe_dataset_dir.is_symlink():
        if safe_dataset_dir.is_symlink():
            safe_dataset_dir.unlink()
        else:
            shutil.rmtree(safe_dataset_dir)

    safe_dataset_dir.mkdir(parents=True, exist_ok=True)

    stats = {"source_dataset_dir": str(source_dataset_dir)}
    for split in ("train", "valid", "test"):
        src_split = source_dataset_dir / split
        dst_split = safe_dataset_dir / split
        if split == "train":
            _link_or_copy_split(src_split, dst_split)
            stats[split] = {"mode": "unchanged"}
            continue

        ann_stats = _filter_coco_to_positive_images(
            src_split / "_annotations.coco.json",
            dst_split,
        )
        for img in json.loads((dst_split / "_annotations.coco.json").read_text()).get("images", []):
            src_file = src_split / img["file_name"]
            dst_file = dst_split / img["file_name"]
            _link_or_copy_file(src_file, dst_file)
        stats[split] = ann_stats

    with open(ready_marker, "w") as f:
        json.dump(stats, f, indent=2)
    return safe_dataset_dir, stats


def _remove_ddp_unsafe_rfdetr_callbacks(trainer) -> list[str]:
    """Remove RF-DETR validation callbacks that are unsafe with empty GT images in DDP."""
    removed = []
    kept_callbacks = []
    unsafe_names = {
        "COCOEvalCallback",
        "RFDETREarlyStopping",
        "BestModelCallback",
    }
    unsafe_name_parts = ("COCOEval", "EarlyStopping", "BestModel")

    for callback in trainer.callbacks:
        callback_name = callback.__class__.__name__
        if callback_name in unsafe_names or any(part in callback_name for part in unsafe_name_parts):
            removed.append(callback_name)
        else:
            kept_callbacks.append(callback)

    if removed:
        trainer.callbacks = kept_callbacks

    return removed


def _disable_lightning_periodic_checkpoints(trainer) -> list[str]:
    """Remove PTL full-state checkpoint callbacks; RF-DETR best .pth files stay active."""
    try:
        from pytorch_lightning.callbacks import ModelCheckpoint
    except Exception:
        return []

    removed = []
    kept_callbacks = []
    for callback in trainer.callbacks:
        if isinstance(callback, ModelCheckpoint):
            name = callback.__class__.__name__
            dirpath = getattr(callback, "dirpath", None)
            filename = getattr(callback, "filename", None)
            extension = getattr(callback, "FILE_EXTENSION", None)
            if name == "BestModelCallback" or extension == ".pth" or filename == "checkpoint_best_regular":
                kept_callbacks.append(callback)
                continue
            removed.append(f"{name}(dirpath={dirpath}, filename={filename})")
            continue
        kept_callbacks.append(callback)

    if removed:
        trainer.callbacks = kept_callbacks

    return removed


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
    "GaussNoise": {"std_range": [0.01, 0.05], "p": 0.1},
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
        print("[SSL] Format: RF-DETR/HuggingFace Style (Patch 16) - direct 1:1 injection")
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
    print("[SSL] Format: Facebook torch.hub Style (Patch 14) - splitting QKV/SwiGLU")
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
         resume_from: str | None = None,
         ddp: bool = False,
         devices: str | int | None = None,
         strategy: str = "auto",
         epochs: int | None = None,
         batch_size: int | None = None,
         grad_accum_steps: int | None = None,
         num_workers: int | None = None,
         checkpoint_interval: int | None = None,
         rsna_eval_interval: int | None = None,
         eval_interval: int | None = None,
         num_sanity_val_steps: int | None = None,
         limit_val_batches: float | None = None,
         ddp_full_val: bool = False,
         ddp_val_with_negatives: bool = False,
         ddp_map_zero_update: bool = False,
         standalone_eval_interval: int = 0,
         standalone_eval_splits: str = "valid",
         seed: int | None = None) -> None:
    """Main RF-DETR fine-tuning pipeline using Custom Training API (PTL)."""
    cfg = load_config(config_path)
    rank = _env_rank()
    local_rank = _env_local_rank()
    world_size = _env_world_size()
    distributed = ddp or world_size > 1 or strategy.startswith("ddp")
    _configure_console_noise_filters(distributed)
    if distributed:
        _bind_cuda_device_for_rank()

    train_cfg = cfg["training"]
    if epochs is not None:
        train_cfg["epochs"] = epochs
    if batch_size is not None:
        train_cfg["batch_size"] = batch_size
    if grad_accum_steps is not None:
        train_cfg["grad_accum_steps"] = grad_accum_steps
    if num_workers is not None:
        train_cfg["num_workers"] = num_workers
    if checkpoint_interval is not None:
        train_cfg["checkpoint_interval"] = checkpoint_interval
    if eval_interval is not None:
        train_cfg["eval_interval"] = eval_interval
    if rsna_eval_interval is not None:
        train_cfg["rsna_eval_interval"] = rsna_eval_interval

    if seed is not None:
        train_cfg["seed"] = int(seed)
    seed_value = train_cfg.get("seed", os.environ.get("EXPERIMENT_SEED"))
    seed_value = int(seed_value) if seed_value is not None else None
    deterministic = bool(train_cfg.get("deterministic", True))
    _set_reproducibility(seed_value, deterministic=deterministic)
    if _is_rank_zero() and seed_value is not None:
        print(f"[Seed] seed={seed_value}, deterministic={deterministic}")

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

    if _is_rank_zero():
        print("=" * 70)
        print(f"RF-DETR Fine-Tuning - {mode_str}")
        print("=" * 70)

    # ── Dataset Preparation ──────────────────────────────────────────────
    # NOTE: dataset_dir from config already includes fraction suffix
    # (set by run_kaggle.sh temp config). Do NOT append _frac again.
    # DDP is optional. Rank 0 prepares shared artifacts; other ranks wait for them.
    dataset_dir = cfg["data"]["dataset_dir"]
    data_fraction = cfg["data"].get("data_fraction", 1.0)

    coco_train_ann = Path(dataset_dir) / "train" / "_annotations.coco.json"
    if not coco_train_ann.exists():
        if _is_rank_zero():
            print(f"\nCOCO dataset not found. Running data preparation (fraction={data_fraction})...")
            from src.data.prepare_coco import main as prepare_main
            prepare_main(config_path, data_fraction_override=data_fraction,
                         output_dir_override=dataset_dir)
        else:
            print(f"[Rank {rank}] Waiting for rank 0 to prepare COCO dataset...")
        if distributed:
            _wait_for_path(coco_train_ann)
    else:
        if _is_rank_zero():
            print(f"\nCOCO dataset found at: {dataset_dir}")

    # ── Model + Backbone Injection ───────────────────────────────────────
    model_cfg = cfg["model"]
    ckpt_cfg = cfg["checkpoint"]
    log_cfg = cfg["logging"]

    # Resolve run name
    final_run_name = (run_name or log_cfg["wandb_run_name"]) + mode_suffix
    output_dir = Path(ckpt_cfg["output_dir"]) / final_run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    training_dataset_dir = Path(dataset_dir)
    ddp_safe_val_stats = None
    lightning_val_enabled = (
        limit_val_batches != 0
        and int(train_cfg.get("eval_interval", 0) or 0) > 0
    )
    ddp_full_val_enabled = distributed and lightning_val_enabled and ddp_full_val
    ddp_val_with_negatives_enabled = (
        distributed and lightning_val_enabled and ddp_val_with_negatives
    )
    ddp_map_zero_update_enabled = (
        distributed and lightning_val_enabled and ddp_map_zero_update
    )
    standalone_eval_interval = max(0, int(standalone_eval_interval or 0))
    standalone_eval_split_list = [
        split.strip()
        for split in str(standalone_eval_splits or "valid").split(",")
        if split.strip()
    ]
    invalid_standalone_splits = [
        split for split in standalone_eval_split_list if split not in {"valid", "test"}
    ]
    if invalid_standalone_splits:
        raise ValueError(
            "Invalid standalone eval split(s): "
            f"{invalid_standalone_splits}. Use valid, test, or valid,test."
        )
    if not standalone_eval_split_list:
        standalone_eval_split_list = ["valid"]
    if distributed and lightning_val_enabled and not ddp_val_with_negatives_enabled:
        safe_dataset_dir = training_dataset_dir.with_name(
            f"{training_dataset_dir.name}_ddp_posval"
        )
        ready_marker = safe_dataset_dir / ".ready"
        if _is_rank_zero():
            training_dataset_dir, ddp_safe_val_stats = _prepare_ddp_safe_val_dataset(
                training_dataset_dir
            )
            print(
                "[DDP] RF-DETR validation dataset uses positive-only valid/test "
                f"annotations: {training_dataset_dir}"
            )
            print(f"[DDP] DDP-safe validation stats: {ddp_safe_val_stats}")
        else:
            print(f"[Rank {rank}] Waiting for DDP-safe validation dataset...")
            _wait_for_path(ready_marker)
            training_dataset_dir = safe_dataset_dir
            with open(ready_marker, "r") as f:
                ddp_safe_val_stats = json.load(f)
        if ddp_full_val_enabled and _is_rank_zero():
            print(
                "[DDP] Full validation cannot be run inside Lightning DDP safely on "
                "RF-DETR when no-annotation images are present. Keeping Lightning "
                "validation on the DDP-safe positive-only split; use standalone "
                "Phase 3 for full RSNA and COCO-style evaluation with negatives."
            )
    elif ddp_val_with_negatives_enabled and _is_rank_zero():
        if ddp_map_zero_update_enabled:
            print(
                "[DDP] EXPERIMENT: Lightning validation uses the original valid/test "
                "splits including negative/no-annotation images. RF-DETR COCO "
                "metrics will be patched to emit zero-length target/prediction "
                "entries for empty images while leaving torchmetrics sync enabled."
            )
        else:
            print(
                "[DDP] EXPERIMENT: Lightning validation uses the original valid/test "
                "splits including negative/no-annotation images. MAP metrics are "
                "patched with sync_on_compute=False to test whether this avoids "
                "the previous validation deadlock."
            )
    elif ddp_full_val_enabled and _is_rank_zero():
        print(
            "[DDP] Full validation requested, but Lightning validation is disabled."
        )
    if ddp_map_zero_update_enabled and not ddp_val_with_negatives_enabled and _is_rank_zero():
        print(
            "[DDP] WARNING: --ddp-map-zero-update is enabled without "
            "--ddp-val-with-negatives. The validation split may still be the "
            "positive-only safety split, so the empty-image patch may not be exercised."
        )

    # Initialize model for backbone injection
    pretrain_weights_path = None
    ModelClass = get_model_class(model_cfg["variant"])
    resume_path = resume_from or train_cfg.get("resume_from")

    if ssl_backbone_path or supervised_backbone:
        pretrain_path = output_dir / "rfdetr_injected_backbone.pth"
        if _is_rank_zero():
            print(f"\nInitializing {model_cfg['variant']} for backbone injection...")
            model = ModelClass()

            if ssl_backbone_path:
                inject_ssl_backbone(model, ssl_backbone_path)
            else:
                inject_supervised_backbone(model)

            pretrain_weights_path = save_pretrain_weights(model, str(pretrain_path))
            del model
            torch.cuda.empty_cache()
        else:
            print(f"[Rank {rank}] Waiting for injected backbone weights from rank 0...")
            _wait_for_path(pretrain_path)
            pretrain_weights_path = str(pretrain_path)

    # ── Build PTL Components (RF-DETR Custom Training API) ───────────────
    from rfdetr.config import TrainConfig

    # Get model config class
    ModelConfigClass = get_model_config_class(model_cfg["variant"])
    model_config = ModelConfigClass(num_classes=model_cfg.get("num_classes", 1))

    # Build aug_config from YAML or use default medical config
    aug_cfg = cfg.get("augmentation", MEDICAL_AUG_CONFIG)

    # Build TrainConfig with all parameters
    train_config_kwargs = {
        "dataset_dir": str(training_dataset_dir),
        "epochs": train_cfg["epochs"],
        "batch_size": train_cfg["batch_size"],
        "grad_accum_steps": train_cfg["grad_accum_steps"],
        "output_dir": str(output_dir),
        "lr": train_cfg.get("learning_rate", 1e-4),
        "lr_encoder": train_cfg.get("lr_encoder", 5e-5),
        "weight_decay": train_cfg.get("weight_decay", 1e-4),
        "use_ema": True,
        "checkpoint_interval": train_cfg.get("checkpoint_interval", 10),
        "num_workers": train_cfg.get("num_workers", 4),
        "pin_memory": True,
        "persistent_workers": True,
        "prefetch_factor": 4,
    }

    ddp_optional_kwargs = {}
    if distributed:
        ddp_optional_kwargs = {
            # RF-DETR logs many train/* metrics on epoch level. In DDP these
            # must be reduced across ranks to avoid Lightning warnings and
            # rank-local W&B values.
            "train_log_sync_dist": True,
            # RF-DETR can run trainer.test() at fit end. Keep DDP runs focused
            # on per-epoch validation; standalone RSNA eval handles final tests.
            "run_test": False,
            # Matches the RF-DETR Custom Training API DDP example.
            "sync_bn": True,
        }
        for key, value in ddp_optional_kwargs.items():
            if _train_config_accepts(TrainConfig, key):
                train_config_kwargs[key] = value

    if seed_value is not None and _train_config_accepts(TrainConfig, "seed"):
        train_config_kwargs["seed"] = seed_value

    if "eval_interval" in train_cfg:
        train_config_kwargs["eval_interval"] = train_cfg["eval_interval"]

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
        train_config_kwargs["skip_best_epochs"] = train_cfg.get("skip_best_epochs", 3)

    # Logging
    if log_cfg.get("use_wandb"):
        train_config_kwargs["wandb"] = True
        train_config_kwargs["project"] = log_cfg["wandb_project"]
        train_config_kwargs["run"] = final_run_name

    # Augmentation
    if aug_cfg:
        train_config_kwargs["aug_config"] = aug_cfg

    train_config = TrainConfig(**train_config_kwargs)

    if _is_rank_zero():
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
        if Path(dataset_dir) != training_dataset_dir:
            print(f"  Source dataset: {dataset_dir}")
            print(f"  Training dataset: {training_dataset_dir}")
        if distributed:
            ddp_fields = {
                k: train_config_kwargs[k]
                for k in ddp_optional_kwargs
                if k in train_config_kwargs
            }
            print(f"  DDP TrainConfig fields: {ddp_fields}")
        if pretrain_weights_path:
            print(f"  Pretrain weights: {pretrain_weights_path}")
            print(f"  Skip best epochs: {train_config.skip_best_epochs}")

    # ── Build PTL Trainer with Custom Callbacks ──────────────────────────
    from rfdetr.training import RFDETRModelModule, RFDETRDataModule, build_trainer
    from src.callbacks.rsna_eval_callback import RSNAEvalCallback
    from pytorch_lightning import Callback

    module = RFDETRModelModule(model_config, train_config)
    datamodule = RFDETRDataModule(model_config, train_config)

    num_gpus = torch.cuda.device_count()
    if distributed:
        current_device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
        print(
            f"[DDP] rank={rank}/{world_size} local_rank={local_rank} "
            f"visible_gpus={num_gpus} current_device={current_device}",
            flush=True,
        )
    trainer_devices = _parse_devices_arg(devices if devices is not None else ("auto" if distributed else 1))
    trainer_strategy = strategy
    if distributed and trainer_strategy == "auto":
        trainer_strategy = "ddp_find_unused_parameters_true"

    trainer_kwargs = {
        "devices": trainer_devices,
        "strategy": trainer_strategy,
    }
    if num_sanity_val_steps is not None:
        trainer_kwargs["num_sanity_val_steps"] = num_sanity_val_steps
    if limit_val_batches is not None:
        trainer_kwargs["limit_val_batches"] = limit_val_batches

    trainer = build_trainer(train_config, model_config, **trainer_kwargs)
    removed_ddp_callbacks = []
    removed_lightning_checkpoint_callbacks = []
    if distributed:
        removed_lightning_checkpoint_callbacks = _disable_lightning_periodic_checkpoints(trainer)
        if _is_rank_zero():
            if removed_lightning_checkpoint_callbacks:
                print(
                    "[DDP] Removed periodic Lightning .ckpt callbacks to protect "
                    "/kaggle/working space. RF-DETR best .pth checkpoints remain enabled."
                )
            else:
                print("[DDP] No periodic Lightning .ckpt callbacks found.")

    class EpochTimingCallback(Callback):
        """Log train/validation wall time so single-GPU vs DDP runs are comparable."""

        def __init__(self):
            self._train_start = None
            self._val_start = None

        def on_train_epoch_start(self, trainer, pl_module):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._train_start = time.perf_counter()

        def on_train_epoch_end(self, trainer, pl_module):
            if self._train_start is None:
                return
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - self._train_start
            pl_module.log(
                "time/train_epoch_sec",
                elapsed,
                logger=True,
                prog_bar=False,
                rank_zero_only=False,
                sync_dist=trainer.world_size > 1,
            )
            if trainer.is_global_zero:
                print(f"[Timing] train epoch {trainer.current_epoch}: {elapsed:.1f}s")

        def on_validation_epoch_start(self, trainer, pl_module):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._val_start = time.perf_counter()

        def on_validation_epoch_end(self, trainer, pl_module):
            if self._val_start is None:
                return
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - self._val_start
            pl_module.log(
                "time/val_epoch_sec",
                elapsed,
                logger=True,
                prog_bar=False,
                rank_zero_only=False,
                sync_dist=trainer.world_size > 1,
            )
            if trainer.is_global_zero:
                print(f"[Timing] validation epoch {trainer.current_epoch}: {elapsed:.1f}s")

    class KaggleDiskGuardCallback(Callback):
        """Keep transient Lightning checkpoints from filling /kaggle/working."""

        def __init__(self, checkpoint_dir: Path, min_free_gb: int = 4):
            self.checkpoint_dir = Path(checkpoint_dir)
            self.min_free_gb = min_free_gb

        def _cleanup_transient_checkpoints(self):
            if not self.checkpoint_dir.exists():
                return 0
            removed = 0
            patterns = ("checkpoint_*.ckpt", "last.ckpt", "*.tmp")
            for pattern in patterns:
                for path in self.checkpoint_dir.glob(pattern):
                    try:
                        path.unlink()
                        removed += 1
                    except FileNotFoundError:
                        pass
            return removed

        def _check_space(self, trainer, stage: str):
            if not trainer.is_global_zero:
                return
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            removed = self._cleanup_transient_checkpoints()
            if removed:
                print(
                    f"[DiskGuard] Removed {removed} transient Lightning checkpoint(s) "
                    f"from {self.checkpoint_dir}"
                )
            free_gb = shutil.disk_usage(self.checkpoint_dir).free / (1024 ** 3)
            if free_gb < self.min_free_gb:
                raise RuntimeError(
                    f"[DiskGuard] Free space is {free_gb:.1f}GB during {stage}; "
                    f"need at least {self.min_free_gb}GB. Clean /kaggle/working or "
                    "raise KAGGLE_MIN_FREE_GB only if you intentionally accept the risk."
                )

        def on_fit_start(self, trainer, pl_module):
            self._check_space(trainer, "fit_start")

        def on_train_epoch_start(self, trainer, pl_module):
            self._check_space(trainer, f"train_epoch_{trainer.current_epoch}_start")

        def on_validation_epoch_start(self, trainer, pl_module):
            self._check_space(trainer, f"validation_epoch_{trainer.current_epoch}_start")

        def on_train_epoch_end(self, trainer, pl_module):
            self._check_space(trainer, f"train_epoch_{trainer.current_epoch}_end")

    def _current_inference_state_dict(trainer, pl_module) -> dict:
        for callback in getattr(trainer, "callbacks", []):
            getter = getattr(callback, "get_ema_model_state_dict", None)
            if callable(getter):
                state_dict = getter()
                if state_dict is not None:
                    return {
                        k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
                        for k, v in state_dict.items()
                    }

        model = getattr(pl_module, "model", None)
        if model is None or not hasattr(model, "state_dict"):
            raise RuntimeError("Could not extract RF-DETR model state for inference checkpoint.")
        original = getattr(model, "_orig_mod", None)
        raw_model = original if isinstance(original, torch.nn.Module) else model
        return {
            k: v.detach().cpu() if isinstance(v, torch.Tensor) else v
            for k, v in raw_model.state_dict().items()
        }

    def _training_args_for_checkpoint(trainer, pl_module):
        train_config_for_args = getattr(pl_module, "train_config", None)
        dataset_class_names = getattr(getattr(trainer, "datamodule", None), "class_names", None)
        if (
            train_config_for_args is not None
            and dataset_class_names is not None
            and hasattr(train_config_for_args, "model_copy")
            and getattr(train_config_for_args, "class_names", None) is None
        ):
            train_config_for_args = train_config_for_args.model_copy(
                update={"class_names": dataset_class_names}
            )
        if hasattr(train_config_for_args, "model_dump"):
            return train_config_for_args.model_dump()
        return train_config_for_args

    def _build_inference_checkpoint_payload(trainer, pl_module) -> dict:
        model_state = _current_inference_state_dict(trainer, pl_module)
        args_dict = _training_args_for_checkpoint(trainer, pl_module)
        try:
            from rfdetr.training.callbacks.best_model import BestModelCallback

            model_name = BestModelCallback._resolve_model_name(pl_module)
            return BestModelCallback._build_checkpoint_payload(
                model_state,
                args_dict,
                trainer,
                model_name=model_name,
            )
        except Exception:
            payload = {
                "model": model_state,
                "args": args_dict,
                "epoch": trainer.current_epoch,
                "state_dict": {f"model.{k}": v for k, v in model_state.items()},
                "global_step": trainer.global_step,
            }
            model_config_for_name = getattr(pl_module, "model_config", None)
            config_type_name = type(model_config_for_name).__name__ if model_config_for_name is not None else ""
            if config_type_name.startswith("RFDETR") and config_type_name.endswith("Config"):
                payload["model_name"] = config_type_name.removesuffix("Config")
            return payload

    def _save_inference_checkpoint(path: Path, trainer, pl_module) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(_build_inference_checkpoint_payload(trainer, pl_module), path)
        return path

    class FinalInferenceCheckpointCallback(Callback):
        """Always leave one RF-DETR-compatible .pth checkpoint for Phase 3 and visualization."""

        def __init__(self, output_dir: Path):
            self.output_dir = Path(output_dir)

        def on_fit_end(self, trainer, pl_module):
            if not trainer.is_global_zero:
                return
            final_path = self.output_dir / "checkpoint_final.pth"
            _save_inference_checkpoint(final_path, trainer, pl_module)
            print(f"[Checkpoint] Final inference checkpoint saved to: {final_path}")

    class StandaloneFullEvalCallback(Callback):
        """Run the standalone RSNA/COCO-style evaluator from rank 0 every N epochs."""

        def __init__(
            self,
            dataset_dir: str,
            output_dir: Path,
            run_name: str,
            interval: int,
            splits: list[str],
            box_resize_factor: float = 0.875,
        ):
            self.dataset_dir = str(dataset_dir)
            self.output_dir = Path(output_dir) / "standalone_eval"
            self.temp_dir = self.output_dir / "tmp"
            self.run_name = run_name
            self.interval = max(1, int(interval))
            self.splits = list(splits)
            self.box_resize_factor = box_resize_factor

        def _should_run(self, trainer) -> bool:
            epoch = int(getattr(trainer, "current_epoch", 0)) + 1
            max_epochs = getattr(trainer, "max_epochs", None)
            is_last_epoch = isinstance(max_epochs, int) and max_epochs > 0 and epoch >= max_epochs
            return epoch % self.interval == 0 or is_last_epoch

        def _barrier(self, trainer, name: str) -> None:
            if int(getattr(trainer, "world_size", 1) or 1) <= 1:
                return
            strategy = getattr(trainer, "strategy", None)
            if strategy is not None and hasattr(strategy, "barrier"):
                strategy.barrier(name)
                return
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()

        def _save_temp_checkpoint(self, trainer, pl_module, epoch: int) -> Path:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            path = self.temp_dir / f"epoch_{epoch:04d}_rank0.pth"
            return _save_inference_checkpoint(path, trainer, pl_module)

        def _log_metrics(self, trainer, split: str, results: dict, epoch: int) -> None:
            summary = results.get("summary", {})
            coco = results.get("coco", summary.get("coco", {}))
            metric_map = {
                f"standalone/{split}/rsna_mAP": summary.get("rsna_score"),
                f"standalone/{split}/rsna_mAP_pos": summary.get("rsna_score_pos"),
                f"standalone/{split}/rsna_mAP_neg": summary.get("rsna_score_neg"),
                f"standalone/{split}/rsna_conf": summary.get("best_conf_threshold"),
                f"standalone/{split}/coco_mAP_50_95": coco.get("map_50_95"),
                f"standalone/{split}/coco_mAP_50": coco.get("map_50"),
                f"standalone/{split}/coco_mAP_75": coco.get("map_75"),
                f"standalone/{split}/coco_mAR_500": coco.get("mar_500"),
                f"standalone/{split}/coco_F1": coco.get("f1"),
                f"standalone/{split}/coco_precision": coco.get("precision"),
                f"standalone/{split}/coco_recall": coco.get("recall"),
            }
            clean_metrics = {
                key: float(value)
                for key, value in metric_map.items()
                if value is not None
            }
            if getattr(trainer, "logger", None) is not None and clean_metrics:
                trainer.logger.log_metrics(clean_metrics, step=trainer.global_step)
            for key, value in clean_metrics.items():
                trainer.callback_metrics[key] = torch.tensor(value)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.output_dir / f"epoch_{epoch:04d}_{split}.json"
            model_name = f"{self.run_name}_epoch{epoch:04d}"
            results["model_name"] = model_name
            results["checkpoint"] = f"temporary_rank0_epoch_{epoch:04d}"
            if "summary" in results:
                results["summary"]["model_name"] = model_name
                results["summary"]["checkpoint"] = results["checkpoint"]
            if "positive_best" in results and "summary" in results["positive_best"]:
                results["positive_best"]["summary"]["model_name"] = model_name
                results["positive_best"]["summary"]["checkpoint"] = results["checkpoint"]
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(
                f"[StandaloneEval] Epoch {epoch} {split}: "
                f"RSNA all-image={summary.get('rsna_score', 0.0):.4f}, "
                f"RSNA positive-only={summary.get('rsna_score_pos', 0.0):.4f}, "
                f"COCO mAP50:95={coco.get('map_50_95', 0.0):.4f} -> {out_path}"
            )
            if coco.get("warning"):
                print(f"[StandaloneEval] COCO warning: {coco['warning']}")

        def on_train_epoch_end(self, trainer, pl_module):
            if not self._should_run(trainer):
                return

            epoch = int(getattr(trainer, "current_epoch", 0)) + 1
            error = None
            temp_ckpt = None
            if trainer.is_global_zero:
                try:
                    from src.evaluate_rsna import evaluate_rsna, load_model

                    print(
                        f"[StandaloneEval] Epoch {epoch}: running full-split "
                        f"standalone evaluation for splits={','.join(self.splits)}"
                    )
                    temp_ckpt = self._save_temp_checkpoint(trainer, pl_module, epoch)
                    eval_model = load_model(temp_ckpt)
                    for split in self.splits:
                        results = evaluate_rsna(
                            eval_model,
                            self.dataset_dir,
                            split=split,
                            conf_threshold=0.01,
                            box_resize_factor=self.box_resize_factor,
                        )
                        if results is None:
                            raise RuntimeError(f"Standalone evaluator returned no results for split={split}.")
                        self._log_metrics(trainer, split, results, epoch)
                    del eval_model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as exc:
                    error = exc
                    print(f"[StandaloneEval] ERROR at epoch {epoch}: {exc}")
                finally:
                    if temp_ckpt is not None:
                        with contextlib.suppress(FileNotFoundError):
                            temp_ckpt.unlink()
            self._barrier(trainer, f"standalone_eval_epoch_{epoch}")
            if error is not None:
                raise error

    class DDPMAPSyncPatchCallback(Callback):
        """Disable sync_on_compute on RF-DETR MAP metrics to avoid DDP validation stalls."""

        def __init__(self):
            self._saved_flags = []
            self._reported_ids = set()

        def _patch_map_metrics(self, trainer):
            already_patched = {id(metric) for metric, _ in self._saved_flags}
            patched = []
            for callback in trainer.callbacks:
                for attr in ("map_metric", "map_metric_ema"):
                    metric = getattr(callback, attr, None)
                    if (
                        metric is not None
                        and id(metric) not in already_patched
                        and hasattr(metric, "sync_on_compute")
                        and metric.sync_on_compute
                    ):
                        self._saved_flags.append((metric, True))
                        metric.sync_on_compute = False
                        patched.append(f"{callback.__class__.__name__}.{attr}")

            if patched and _is_rank_zero():
                new_items = [item for item in patched if item not in self._reported_ids]
                if new_items:
                    self._reported_ids.update(new_items)
                    print("[DDP] Patched MAP sync_on_compute=False: " + ", ".join(new_items))

        def setup(self, trainer, pl_module, stage=None):
            self._patch_map_metrics(trainer)

        def on_fit_start(self, trainer, pl_module):
            self._patch_map_metrics(trainer)

        def on_validation_start(self, trainer, pl_module):
            self._patch_map_metrics(trainer)

        def on_validation_epoch_start(self, trainer, pl_module):
            self._patch_map_metrics(trainer)

        def on_fit_end(self, trainer, pl_module):
            for metric, sync_on_compute in self._saved_flags:
                if hasattr(metric, "sync_on_compute"):
                    metric.sync_on_compute = sync_on_compute

    class DDPZeroEmptyMAPUpdateCallback(Callback):
        """Patch RF-DETR COCO validation so empty images still emit metric entries."""

        def __init__(self):
            self._patched_callbacks = []
            self._patched_metric_updates = []
            self._reported = False

        def _device_from(self, preds=None, targets=None, pl_module=None):
            for seq in (preds or [], targets or []):
                if isinstance(seq, dict):
                    seq = [seq]
                for item in seq:
                    if not isinstance(item, dict):
                        continue
                    for value in item.values():
                        if isinstance(value, torch.Tensor):
                            return value.device
            if pl_module is not None and hasattr(pl_module, "device"):
                return pl_module.device
            return torch.device("cpu")

        def _empty_pred(self, device):
            return {
                "boxes": torch.empty((0, 4), dtype=torch.float32, device=device),
                "scores": torch.empty((0,), dtype=torch.float32, device=device),
                "labels": torch.empty((0,), dtype=torch.long, device=device),
            }

        def _empty_target(self, device, orig_size=None, include_orig_size=True):
            entry = {
                "boxes": torch.empty((0, 4), dtype=torch.float32, device=device),
                "labels": torch.empty((0,), dtype=torch.long, device=device),
            }
            if include_orig_size:
                if orig_size is None:
                    orig_size = torch.tensor([0, 0], dtype=torch.long, device=device)
                elif not isinstance(orig_size, torch.Tensor):
                    orig_size = torch.as_tensor(orig_size, dtype=torch.long, device=device)
                else:
                    orig_size = orig_size.to(device)
                entry["orig_size"] = orig_size
            return entry

        def _extract_batch_targets(self, batch):
            if isinstance(batch, (tuple, list)) and len(batch) >= 2 and isinstance(batch[1], list):
                return batch[1]
            return []

        def _sanitize_prediction(self, pred, device):
            if not isinstance(pred, dict):
                return self._empty_pred(device)
            entry = dict(pred)
            boxes = entry.get("boxes")
            if boxes is None or not isinstance(boxes, torch.Tensor) or boxes.numel() == 0:
                entry["boxes"] = torch.empty((0, 4), dtype=torch.float32, device=device)
            elif boxes.ndim == 1:
                entry["boxes"] = boxes.reshape(-1, 4)
            scores = entry.get("scores")
            if scores is None or not isinstance(scores, torch.Tensor) or scores.numel() == 0:
                entry["scores"] = torch.zeros(
                    (entry["boxes"].shape[0],),
                    dtype=torch.float32,
                    device=entry["boxes"].device,
                )
            labels = entry.get("labels")
            if labels is None or not isinstance(labels, torch.Tensor) or labels.numel() == 0:
                entry["labels"] = torch.zeros(
                    (entry["boxes"].shape[0],),
                    dtype=torch.long,
                    device=entry["boxes"].device,
                )
            else:
                entry["labels"] = labels.to(dtype=torch.long)
            return entry

        def _sanitize_training_target(self, target, pred, batch_target, pl_module):
            device = self._device_from([pred], [target, batch_target], pl_module)
            source = target if isinstance(target, dict) else {}
            if (not source or "orig_size" not in source) and isinstance(batch_target, dict):
                source = {**batch_target, **source}
            entry = dict(source)
            orig_size = entry.get("orig_size", entry.get("size"))
            boxes = entry.get("boxes")
            if boxes is None or not isinstance(boxes, torch.Tensor) or boxes.numel() == 0:
                entry["boxes"] = torch.empty((0, 4), dtype=torch.float32, device=device)
            elif boxes.ndim == 1:
                entry["boxes"] = boxes.reshape(-1, 4).to(device)
            else:
                entry["boxes"] = boxes.to(device)
            labels = entry.get("labels")
            if labels is None or not isinstance(labels, torch.Tensor) or labels.numel() == 0:
                entry["labels"] = torch.zeros(
                    (entry["boxes"].shape[0],),
                    dtype=torch.long,
                    device=device,
                )
            else:
                entry["labels"] = labels.to(device=device, dtype=torch.long)
            if orig_size is None:
                orig_size = torch.tensor([0, 0], dtype=torch.long, device=device)
            elif not isinstance(orig_size, torch.Tensor):
                orig_size = torch.as_tensor(orig_size, dtype=torch.long, device=device)
            else:
                orig_size = orig_size.to(device)
            entry["orig_size"] = orig_size
            return entry

        def _sanitize_metric_target(self, target, device):
            if not isinstance(target, dict):
                return self._empty_target(device, include_orig_size=False)
            entry = dict(target)
            boxes = entry.get("boxes")
            if boxes is None or not isinstance(boxes, torch.Tensor) or boxes.numel() == 0:
                entry["boxes"] = torch.empty((0, 4), dtype=torch.float32, device=device)
            elif boxes.ndim == 1:
                entry["boxes"] = boxes.reshape(-1, 4)
            labels = entry.get("labels")
            if labels is None or not isinstance(labels, torch.Tensor) or labels.numel() == 0:
                entry["labels"] = torch.zeros(
                    (entry["boxes"].shape[0],),
                    dtype=torch.long,
                    device=entry["boxes"].device,
                )
            else:
                entry["labels"] = labels.to(dtype=torch.long)
            return entry

        def _sanitize_outputs(self, outputs, batch, pl_module):
            if not isinstance(outputs, dict):
                return outputs
            results = list(outputs.get("results") or [])
            targets = list(outputs.get("targets") or [])
            batch_targets = self._extract_batch_targets(batch)
            count = max(len(results), len(targets), len(batch_targets))
            if count == 0:
                return outputs

            device = self._device_from(results, targets or batch_targets, pl_module)
            results = [
                self._sanitize_prediction(results[i] if i < len(results) else None, device)
                for i in range(count)
            ]
            sanitized_targets = []
            for i in range(count):
                target = targets[i] if i < len(targets) else None
                batch_target = batch_targets[i] if i < len(batch_targets) else None
                sanitized_targets.append(
                    self._sanitize_training_target(target, results[i], batch_target, pl_module)
                )
            patched = dict(outputs)
            patched["results"] = results
            patched["targets"] = sanitized_targets
            return patched

        def _sanitize_map_inputs(self, preds, targets):
            preds = list(preds or [])
            targets = list(targets or [])
            count = max(len(preds), len(targets))
            if count == 0:
                device = torch.device("cpu")
                return [self._empty_pred(device)], [self._empty_target(device, include_orig_size=False)]
            device = self._device_from(preds, targets)
            preds = [
                self._sanitize_prediction(preds[i] if i < len(preds) else None, device)
                for i in range(count)
            ]
            targets = [
                self._sanitize_metric_target(targets[i] if i < len(targets) else None, device)
                for i in range(count)
            ]
            return preds, targets

        def _patch_metric_updates(self, trainer):
            patched_now = []
            patched_ids = {id(metric) for metric, _ in self._patched_metric_updates}
            for callback in trainer.callbacks:
                if "COCOEval" not in callback.__class__.__name__:
                    continue
                for attr in ("map_metric", "map_metric_ema"):
                    metric = getattr(callback, attr, None)
                    if metric is None or id(metric) in patched_ids or not hasattr(metric, "update"):
                        continue
                    original_update = metric.update

                    def patched_update(metric_self, preds, targets, *args, _original=original_update, **kwargs):
                        patched_preds, patched_targets = self._sanitize_map_inputs(preds, targets)
                        return _original(patched_preds, patched_targets, *args, **kwargs)

                    metric.update = types.MethodType(patched_update, metric)
                    self._patched_metric_updates.append((metric, original_update))
                    patched_ids.add(id(metric))
                    patched_now.append(f"{callback.__class__.__name__}.{attr}.update")
            return patched_now

        def _patch_coco_callbacks(self, trainer):
            patched_now = []
            patched_ids = {id(callback) for callback, _, _ in self._patched_callbacks}
            for callback in trainer.callbacks:
                if "COCOEval" not in callback.__class__.__name__:
                    continue
                if id(callback) in patched_ids:
                    continue

                if hasattr(callback, "on_validation_batch_end"):
                    original_val = callback.on_validation_batch_end

                    def patched_val(cb_self, trainer, pl_module, outputs, batch, batch_idx, *args, _original=original_val, **kwargs):
                        sanitized = self._sanitize_outputs(outputs, batch, pl_module)
                        result = _original(trainer, pl_module, sanitized, batch, batch_idx, *args, **kwargs)
                        self._patch_metric_updates(trainer)
                        return result

                    callback.on_validation_batch_end = types.MethodType(patched_val, callback)
                    self._patched_callbacks.append((callback, "on_validation_batch_end", original_val))
                    patched_now.append(f"{callback.__class__.__name__}.on_validation_batch_end")

                if hasattr(callback, "on_test_batch_end"):
                    original_test = callback.on_test_batch_end

                    def patched_test(cb_self, trainer, pl_module, outputs, batch, batch_idx, *args, _original=original_test, **kwargs):
                        sanitized = self._sanitize_outputs(outputs, batch, pl_module)
                        result = _original(trainer, pl_module, sanitized, batch, batch_idx, *args, **kwargs)
                        self._patch_metric_updates(trainer)
                        return result

                    callback.on_test_batch_end = types.MethodType(patched_test, callback)
                    self._patched_callbacks.append((callback, "on_test_batch_end", original_test))
                    patched_now.append(f"{callback.__class__.__name__}.on_test_batch_end")
            return patched_now

        def _patch(self, trainer):
            patched = self._patch_coco_callbacks(trainer)
            patched.extend(self._patch_metric_updates(trainer))
            if patched and _is_rank_zero() and not self._reported:
                self._reported = True
                print(
                    "[DDP] EXPERIMENT: patched RF-DETR COCO validation for "
                    "zero-length empty-image MAP updates: " + ", ".join(patched)
                )

        def setup(self, trainer, pl_module, stage=None):
            self._patch(trainer)

        def on_fit_start(self, trainer, pl_module):
            self._patch(trainer)

        def on_validation_start(self, trainer, pl_module):
            self._patch(trainer)

        def on_validation_epoch_start(self, trainer, pl_module):
            self._patch(trainer)

        def on_test_start(self, trainer, pl_module):
            self._patch(trainer)

        def on_fit_end(self, trainer, pl_module):
            for callback, attr, original in self._patched_callbacks:
                setattr(callback, attr, original)
            for metric, original in self._patched_metric_updates:
                metric.update = original

    rsna_interval = int(train_cfg.get("rsna_eval_interval", 1))
    if ddp_val_with_negatives_enabled:
        if _is_rank_zero() and rsna_interval > 0:
            print(
                "[DDP] Per-epoch RSNA callback disabled in --ddp-val-with-negatives "
                "to isolate RF-DETR Lightning validation with negative images."
            )
        rsna_interval = 0
    elif ddp_full_val_enabled:
        if _is_rank_zero() and rsna_interval > 0:
            print(
                "[DDP] Per-epoch RSNA callback disabled in --ddp-full-val because "
                "Lightning validation uses a positive-only safety split. Full RSNA "
                "and COCO-style metrics run in standalone Phase 3."
            )
        rsna_interval = 0
    if rsna_interval > 0:
        rsna_callback = RSNAEvalCallback(
            dataset_dir=dataset_dir,
            eval_interval=rsna_interval,
            box_resize_factor=0.875,
            coco_metrics=ddp_full_val_enabled,
        )
        trainer.callbacks.append(rsna_callback)
    if distributed and lightning_val_enabled:
        if ddp_map_zero_update_enabled:
            trainer.callbacks.append(DDPZeroEmptyMAPUpdateCallback())
        else:
            trainer.callbacks.append(DDPMAPSyncPatchCallback())
    if distributed:
        min_free_gb = int(os.environ.get("KAGGLE_MIN_FREE_GB", "4"))
        trainer.callbacks.append(KaggleDiskGuardCallback(output_dir, min_free_gb=min_free_gb))
    trainer.callbacks.append(EpochTimingCallback())
    trainer.callbacks.append(FinalInferenceCheckpointCallback(output_dir))
    if standalone_eval_interval > 0:
        trainer.callbacks.append(
            StandaloneFullEvalCallback(
                dataset_dir=dataset_dir,
                output_dir=output_dir,
                run_name=final_run_name,
                interval=standalone_eval_interval,
                splits=standalone_eval_split_list,
            )
        )

    if distributed and world_size > 1:
        effective_devices = world_size
    elif trainer_devices == "auto" and distributed:
        effective_devices = max(1, num_gpus)
    elif isinstance(trainer_devices, int):
        effective_devices = max(1, trainer_devices)
    else:
        effective_devices = 1

    eff_bs = train_config.batch_size * train_config.grad_accum_steps * effective_devices
    if _is_rank_zero():
        print(f"\n  GPUs visible: {num_gpus}")
        print(f"  Trainer devices: {trainer_devices}, strategy: {trainer_strategy}")
        print(f"  Torchrun world size: {world_size}")
        if num_sanity_val_steps is not None:
            print(f"  Sanity validation steps: {num_sanity_val_steps}")
        if limit_val_batches is not None:
            print(f"  Validation batches limit: {limit_val_batches}")
        print(
            "  Effective batch size: "
            f"{eff_bs} (batch={train_config.batch_size} x "
            f"accum={train_config.grad_accum_steps} x devices={effective_devices})"
        )
        workers = getattr(train_config, "num_workers", train_cfg.get("num_workers", 4))
        print(f"  DataLoader workers per rank: {workers}")
        if rsna_interval > 0:
            print(f"  RSNA Eval: enabled every {rsna_interval} epoch(s)")
        else:
            print("  RSNA Eval: disabled")
        if ddp_full_val_enabled:
            print("  DDP full validation: full metrics deferred to standalone Phase 3; Lightning val uses positive-only safety split")
        if ddp_val_with_negatives_enabled:
            print("  DDP validation experiment: Lightning val includes negative/no-annotation images")
        if ddp_map_zero_update_enabled:
            print("  DDP MAP zero-update experiment: enabled; torchmetrics sync_on_compute remains enabled")
        if standalone_eval_interval > 0:
            print(
                "  Standalone full eval during training: "
                f"every {standalone_eval_interval} epoch(s), splits={','.join(standalone_eval_split_list)}"
            )

    # ── Train ────────────────────────────────────────────────────────────
    start_time = time.time()

    ckpt_path = train_config.resume if hasattr(train_config, 'resume') and train_config.resume else None
    trainer.fit(module, datamodule, ckpt_path=ckpt_path)

    total_time = time.time() - start_time
    if trainer.is_global_zero:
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
            "distributed": distributed,
            "trainer_devices": str(trainer_devices),
            "trainer_strategy": str(trainer_strategy),
            "world_size": world_size,
            "ddp_train_config_fields": {
                k: train_config_kwargs[k]
                for k in ddp_optional_kwargs
                if k in train_config_kwargs
            },
            "num_workers": train_cfg.get("num_workers", 4),
            "rsna_eval_interval": rsna_interval,
            "eval_interval": train_cfg.get("eval_interval"),
            "num_sanity_val_steps": num_sanity_val_steps,
            "limit_val_batches": limit_val_batches,
            "ddp_full_val": ddp_full_val_enabled,
            "ddp_val_with_negatives": ddp_val_with_negatives_enabled,
            "ddp_map_zero_update": ddp_map_zero_update_enabled,
            "standalone_eval_interval": standalone_eval_interval,
            "standalone_eval_splits": standalone_eval_split_list,
            "removed_ddp_callbacks": removed_ddp_callbacks,
            "removed_lightning_checkpoint_callbacks": removed_lightning_checkpoint_callbacks,
            "lr": train_cfg.get("learning_rate"),
            "lr_encoder": train_cfg.get("lr_encoder"),
            "lr_scheduler": train_cfg.get("lr_scheduler", "step"),
            "warmup_epochs": train_cfg.get("warmup_epochs", 0),
            "data_fraction": data_fraction,
            "source_dataset_dir": dataset_dir,
            "training_dataset_dir": str(training_dataset_dir),
            "ddp_safe_val_stats": ddp_safe_val_stats,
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
    parser.add_argument("--ddp", action="store_true",
                        help="Enable torchrun/Lightning DDP mode.")
    parser.add_argument("--devices", type=str, default=None,
                        help='Trainer devices override, e.g. "1", "2", or "auto".')
    parser.add_argument("--strategy", type=str, default="auto",
                        help='Trainer strategy override, e.g. "auto", "ddp", or "ddp_find_unused_parameters_true".')
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override TrainConfig epochs for smoke/timing runs.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override TrainConfig batch_size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None,
                        help="Override TrainConfig grad_accum_steps.")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Override DataLoader workers per rank.")
    parser.add_argument("--checkpoint-interval", type=int, default=None,
                        help="Override RF-DETR checkpoint interval in epochs.")
    parser.add_argument("--rsna-eval-interval", type=int, default=None,
                        help="RSNA callback interval; set 0 to disable for speed tests.")
    parser.add_argument("--eval-interval", type=int, default=None,
                        help="RF-DETR COCO evaluation interval override.")
    parser.add_argument("--num-sanity-val-steps", type=int, default=None,
                        help="Lightning sanity validation steps override; use 0 for DDP timing tests.")
    parser.add_argument("--limit-val-batches", type=float, default=None,
                        help="Lightning validation batch limit; use 0 to skip validation for timing tests.")
    parser.add_argument("--ddp-full-val", action="store_true",
                        help=(
                            "Keep Lightning DDP validation on the positive-only safety split, "
                            "then run full valid/test metrics in standalone Phase 3."
                        ))
    parser.add_argument("--ddp-val-with-negatives", action="store_true",
                        help=(
                            "Experimental: run Lightning DDP validation on the original "
                            "valid/test splits including negative/no-annotation images. "
                            "Use only to test the MAP sync_on_compute=False patch."
                        ))
    parser.add_argument("--ddp-map-zero-update", action="store_true",
                        help=(
                            "Experimental: with full Lightning DDP validation, patch "
                            "RF-DETR COCO metrics so empty/no-annotation images still "
                            "produce zero-length MAP entries. This leaves torchmetrics "
                            "sync_on_compute enabled to test the zero-update workaround."
                        ))
    parser.add_argument("--standalone-eval-interval", type=int, default=0,
                        help=(
                            "Run standalone full-split RSNA/COCO-style evaluation from "
                            "rank 0 every N training epochs. 0 disables it."
                        ))
    parser.add_argument("--standalone-eval-splits", type=str, default="valid",
                        help="Comma-separated splits for standalone eval: valid, test, or valid,test.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Experiment seed for Python, NumPy, PyTorch, and Lightning workers.")
    args = parser.parse_args()

    main(
        args.config,
        args.ssl_backbone,
        args.supervised_backbone,
        args.run_name,
        resume_from=args.resume,
        ddp=args.ddp,
        devices=args.devices,
        strategy=args.strategy,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        checkpoint_interval=args.checkpoint_interval,
        rsna_eval_interval=args.rsna_eval_interval,
        eval_interval=args.eval_interval,
        num_sanity_val_steps=args.num_sanity_val_steps,
        limit_val_batches=args.limit_val_batches,
        ddp_full_val=args.ddp_full_val,
        ddp_val_with_negatives=args.ddp_val_with_negatives,
        ddp_map_zero_update=args.ddp_map_zero_update,
        standalone_eval_interval=args.standalone_eval_interval,
        standalone_eval_splits=args.standalone_eval_splits,
        seed=args.seed,
    )
