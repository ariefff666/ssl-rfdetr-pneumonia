"""Backbone initialization helpers for RF-DETR Small research experiments.

Supports the three backbone conditions defined in the thesis proposal:
  - ``baseline``   : Default RF-DETR Small pretrained weights (DINOv2 natural-image backbone).
  - ``ssl``        : Continual SSL domain-adapted CXR backbone (Patch-16 student checkpoint).
  - ``supervised`` : ImageNet-supervised ViT-S/16 (``timm``) mapped into RF-DETR's backbone
                     with QKV splitting and bicubic positional embedding interpolation.

All injection routines verify parameter coverage (>= 75%) and return a structured
audit dictionary recorded in ``run_config.json``.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any


VALID_MODES = ("baseline", "ssl", "supervised")
DEFAULT_SUPERVISED_MODEL_ID = "vit_small_patch16_224.augreg_in21k_ft_in1k"

DEFAULT_SSL_BACKBONE_CANDIDATES = (
    Path("/kaggle/input/datasets/arief666/rfdetr-final-backbonep16/backbone_epoch_100.pth"),
    Path("/kaggle/input/rfdetr-final-backbonep16/backbone_epoch_100.pth"),
    Path("/kaggle/input/datasets/arief666/rfdetr-final-backbonep16/backbone_epoch_50 (p16).pth"),
    Path("/kaggle/input/rfdetr-final-backbonep16/backbone_epoch_50 (p16).pth"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_ssl_backbone_path(explicit: Path | str | None) -> Path:
    """Resolve an explicit SSL backbone path or auto-detect from Kaggle input mounts."""
    if explicit is not None and str(explicit).strip():
        candidate = Path(explicit)
        if candidate.is_file():
            return candidate
        # If explicit path came from YAML default and isn't mounted at that exact path,
        # check the standard Kaggle mount candidates before failing.
        for fallback in DEFAULT_SSL_BACKBONE_CANDIDATES:
            if fallback.is_file() and fallback.name == candidate.name:
                return fallback
    for candidate in DEFAULT_SSL_BACKBONE_CANDIDATES:
        if candidate.is_file():
            return candidate
    tried = [str(explicit)] if explicit else []
    tried.extend(str(c) for c in DEFAULT_SSL_BACKBONE_CANDIDATES)
    raise FileNotFoundError(
        "Could not locate SSL continual-pretrained backbone checkpoint. Checked:\n  "
        + "\n  ".join(tried)
    )


def find_backbone(module: Any) -> tuple[Any, str]:
    """Locate the RF-DETR backbone nn.Module on a LightningModule, LWDETR, or RFDETR wrapper."""
    import torch.nn as nn

    for attr_path in (
        "model.backbone",
        "model.model.backbone",
        "model.model.model.backbone",
        "backbone",
    ):
        obj = module
        try:
            for name in attr_path.split("."):
                obj = getattr(obj, name)
            if isinstance(obj, nn.Module):
                return obj, attr_path
        except AttributeError:
            continue
    raise RuntimeError("Could not locate the RF-DETR backbone module for weight injection.")


def _unwrap_state_dict(payload: Any) -> dict[str, Any]:
    import torch

    if isinstance(payload, dict):
        for key in ("state_dict", "model", "student_backbone", "backbone"):
            value = payload.get(key)
            if isinstance(value, dict) and any(isinstance(v, torch.Tensor) for v in value.values()):
                payload = value
                break
    if not isinstance(payload, dict):
        raise ValueError("Backbone checkpoint must contain a tensor state dictionary.")
    state = {str(k): v for k, v in payload.items() if isinstance(v, torch.Tensor)}
    if not state:
        raise ValueError("No tensor weights were found in the backbone checkpoint.")
    return state


def _strip_prefixes(key: str) -> str:
    prefixes = ("module.", "_orig_mod.", "student_backbone.", "backbone.", "student.", "model.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def normalize_rfdetr_backbone_key(key: str) -> str:
    """Normalize an RF-DETR / HuggingFace DINOv2 backbone key to timm-like ViT naming."""
    key = _strip_prefixes(key)
    key = re.sub(r"^\d+\.", "", key)
    key = key.replace("encoder.encoder.embeddings.", "")
    key = key.replace("encoder.embeddings.", "")
    key = key.replace("patch_embeddings.projection.", "patch_embed.proj.")
    key = key.replace("position_embeddings", "pos_embed")
    key = key.replace("layernorm_before.", "norm1.")
    key = key.replace("layernorm_after.", "norm2.")
    key = re.sub(r"encoder\.encoder\.encoder\.layer\.(\d+)\.", r"blocks.\1.", key)
    key = re.sub(r"encoder\.encoder\.layer\.(\d+)\.", r"blocks.\1.", key)
    key = re.sub(r"encoder\.layer\.(\d+)\.", r"blocks.\1.", key)
    key = key.replace("attention.output.dense.", "attn.proj.")
    key = key.replace("attention.attention.query.", "attn.q.")
    key = key.replace("attention.attention.key.", "attn.k.")
    key = key.replace("attention.attention.value.", "attn.v.")
    key = key.replace("layer_scale1.lambda1", "ls1.gamma")
    key = key.replace("layer_scale2.lambda1", "ls2.gamma")
    key = key.replace("encoder.encoder.layernorm.", "norm.")
    key = re.sub(r"^encoder\.layernorm\.", "norm.", key)
    return key


def _interpolate_positional_embedding(source: Any, target: Any) -> Any:
    """Bicubic-interpolate 2D patch positional embeddings while preserving CLS token."""
    import torch
    import torch.nn.functional as F

    if source.ndim != 3 or target.ndim != 3 or source.shape[-1] != target.shape[-1]:
        raise ValueError(
            f"Incompatible pos_embed shapes for interpolation: source={tuple(source.shape)}, "
            f"target={tuple(target.shape)}"
        )

    # Detect extra (non-patch) prefix tokens (typically 1 CLS token).
    src_tokens = source.shape[1]
    tgt_tokens = target.shape[1]
    extra_tokens = 1
    src_grid_tokens = src_tokens - extra_tokens
    tgt_grid_tokens = tgt_tokens - extra_tokens
    src_side = int(round(math.sqrt(src_grid_tokens)))
    tgt_side = int(round(math.sqrt(tgt_grid_tokens)))
    if src_side * src_side != src_grid_tokens or tgt_side * tgt_side != tgt_grid_tokens:
        raise ValueError(
            f"Non-square pos_embed grid: source={src_tokens}, target={tgt_tokens}"
        )

    cls_pos = source[:, :extra_tokens]
    patch_pos = source[:, extra_tokens:].reshape(
        source.shape[0], src_side, src_side, source.shape[-1]
    )
    patch_pos = patch_pos.permute(0, 3, 1, 2)
    patch_pos = F.interpolate(
        patch_pos.float(),
        size=(tgt_side, tgt_side),
        mode="bicubic",
        align_corners=False,
    ).to(dtype=source.dtype)
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(
        source.shape[0], tgt_grid_tokens, source.shape[-1]
    )
    return torch.cat((cls_pos, patch_pos), dim=1)


def _safe_torch_load(path: Path) -> Any:
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(str(path), map_location="cpu", weights_only=False)


def inject_ssl_backbone(
    module: Any,
    checkpoint_path: Path | str,
    min_coverage: float = 0.75,
) -> dict[str, Any]:
    """Inject continual-SSL P16 student backbone weights into RF-DETR's backbone."""
    ckpt_path = resolve_ssl_backbone_path(checkpoint_path)
    payload = _safe_torch_load(ckpt_path)
    source = _unwrap_state_dict(payload)

    backbone, location = find_backbone(module)
    target = backbone.state_dict()
    target_parameters = dict(backbone.named_parameters())

    # Pre-normalize source keys for clean matching across prefix variations.
    source_stripped = {_strip_prefixes(k): (k, v) for k, v in source.items()}
    source_normalized = {normalize_rfdetr_backbone_key(k): (k, v) for k, v in source.items()}

    updates: dict[str, Any] = {}
    used_source_keys: set[str] = set()
    interpolated_keys: list[str] = []

    for target_key, target_tensor in target.items():
        matched_src_key: str | None = None
        matched_tensor: Any = None

        # 1. Exact or suffix match (handles both "0.encoder..." vs "encoder...")
        direct_candidates = [
            key
            for key in source
            if (
                key == target_key
                or target_key.endswith("." + key)
                or key.endswith("." + target_key)
            )
            and source[key].shape == target_tensor.shape
        ]
        if len(direct_candidates) == 1:
            matched_src_key = direct_candidates[0]
            matched_tensor = source[matched_src_key]

        # 2. Stripped-prefix exact match
        if matched_tensor is None:
            t_stripped = _strip_prefixes(target_key)
            if t_stripped in source_stripped:
                src_k, src_v = source_stripped[t_stripped]
                if src_v.shape == target_tensor.shape:
                    matched_src_key = src_k
                    matched_tensor = src_v

        # 3. Normalized key match (also handles pos_embed interpolation if resolution differs)
        if matched_tensor is None:
            t_norm = normalize_rfdetr_backbone_key(target_key)
            if t_norm in source_normalized:
                src_k, src_v = source_normalized[t_norm]
                if src_v.shape == target_tensor.shape:
                    matched_src_key = src_k
                    matched_tensor = src_v
                elif t_norm == "pos_embed" and src_v.ndim == 3 and target_tensor.ndim == 3:
                    matched_src_key = src_k
                    matched_tensor = _interpolate_positional_embedding(src_v, target_tensor)
                    interpolated_keys.append(target_key)

        if matched_tensor is not None and matched_src_key is not None:
            updates[target_key] = matched_tensor.to(dtype=target_tensor.dtype)
            used_source_keys.add(matched_src_key)

    total_params = sum(p.numel() for p in target_parameters.values())
    copied_params = sum(
        target_parameters[k].numel() for k in updates if k in target_parameters
    )
    coverage = copied_params / max(total_params, 1)

    if coverage < min_coverage:
        sample_target = list(target.keys())[:5]
        sample_source = list(source.keys())[:5]
        raise RuntimeError(
            f"SSL backbone injection only matched {coverage:.1%} of parameters "
            f"(minimum {min_coverage:.0%}). Check that '{ckpt_path}' matches this RF-DETR backbone.\n"
            f"  Sample target keys: {sample_target}\n"
            f"  Sample source keys: {sample_source}"
        )

    merged = dict(target)
    merged.update(updates)
    backbone.load_state_dict(merged, strict=True)

    return {
        "mode": "ssl",
        "backbone_location": location,
        "checkpoint": str(ckpt_path.resolve()),
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "matched_tensors": len(updates),
        "total_target_tensors": len(target),
        "source_tensors": len(source),
        "unused_source_tensors": len(source) - len(used_source_keys),
        "interpolated_keys": interpolated_keys,
        "parameter_coverage": round(float(coverage), 6),
    }


def _load_supervised_source(
    model_id: str,
    checkpoint_path: Path | str | None = None,
) -> tuple[dict[str, Any], str]:
    if checkpoint_path is not None and str(checkpoint_path).strip():
        ckpt = Path(checkpoint_path)
        if not ckpt.is_file():
            raise FileNotFoundError(f"Supervised backbone checkpoint not found: {ckpt}")
        payload = _safe_torch_load(ckpt)
        return _unwrap_state_dict(payload), str(ckpt.resolve())

    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "Supervised mode requires `timm`. Install with: pip install timm"
        ) from exc

    try:
        timm_model = timm.create_model(model_id, pretrained=True, num_classes=0)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load timm model '{model_id}'. Ensure Kaggle Internet is enabled "
            "or pass --supervised-backbone <local_weights.pth>."
        ) from exc

    sd = {k: v.detach().cpu() for k, v in timm_model.state_dict().items()}
    return sd, f"timm://{model_id}"


def inject_supervised_backbone(
    module: Any,
    model_id: str = DEFAULT_SUPERVISED_MODEL_ID,
    checkpoint_path: Path | str | None = None,
    min_coverage: float = 0.75,
) -> dict[str, Any]:
    """Inject ImageNet-supervised ViT-S/16 weights into RF-DETR's backbone."""
    import torch

    source, source_desc = _load_supervised_source(model_id=model_id, checkpoint_path=checkpoint_path)
    backbone, location = find_backbone(module)
    target = backbone.state_dict()
    target_parameters = dict(backbone.named_parameters())

    updates: dict[str, Any] = {}
    special_inits: list[str] = []
    interpolated_keys: list[str] = []
    unmapped: list[str] = []

    for target_key, target_tensor in target.items():
        norm = normalize_rfdetr_backbone_key(target_key)
        src_tensor: Any = source.get(norm)

        # Fallback for SwiGLU-style key names if ever encountered
        if src_tensor is None and ".mlp.w1." in norm:
            src_tensor = source.get(norm.replace(".mlp.w1.", ".mlp.fc1."))
        if src_tensor is None and ".mlp.w2." in norm:
            src_tensor = source.get(norm.replace(".mlp.w2.", ".mlp.fc2."))

        # Split fused timm QKV into separate query / key / value projections
        if src_tensor is None and any(tok in norm for tok in (".attn.q.", ".attn.k.", ".attn.v.")):
            qkv_key = (
                norm.replace(".attn.q.", ".attn.qkv.")
                .replace(".attn.k.", ".attn.qkv.")
                .replace(".attn.v.", ".attn.qkv.")
            )
            qkv = source.get(qkv_key)
            if qkv is not None and qkv.shape[0] % 3 == 0:
                part = norm.rsplit(".attn.", 1)[-1].split(".", 1)[0]
                part_idx = {"q": 0, "k": 1, "v": 2}[part]
                width = qkv.shape[0] // 3
                src_tensor = qkv[part_idx * width : (part_idx + 1) * width]

        # Interpolate positional embeddings (14x14 -> 32x32 or target grid)
        if norm == "pos_embed" and "pos_embed" in source:
            pe = source["pos_embed"]
            if pe.shape == target_tensor.shape:
                src_tensor = pe
            else:
                src_tensor = _interpolate_positional_embedding(pe, target_tensor)
                interpolated_keys.append(target_key)

        if src_tensor is not None and src_tensor.shape == target_tensor.shape:
            updates[target_key] = src_tensor.to(dtype=target_tensor.dtype)
            continue

        # Standard supervised ViT does not use LayerScale or DINOv2 register/mask tokens.
        # Reset them cleanly instead of silently leaking DINOv2 SSL values into supervised mode.
        if norm.endswith(("ls1.gamma", "ls2.gamma")):
            updates[target_key] = torch.ones_like(target_tensor)
            special_inits.append(target_key)
            continue
        if norm in ("register_tokens", "mask_token"):
            updates[target_key] = torch.zeros_like(target_tensor)
            special_inits.append(target_key)
            continue

        unmapped.append(target_key)

    total_params = sum(p.numel() for p in target_parameters.values())
    loaded_params = sum(
        target_parameters[k].numel()
        for k in updates
        if k in target_parameters and k not in special_inits
    )
    coverage = loaded_params / max(total_params, 1)

    if coverage < min_coverage:
        raise RuntimeError(
            f"Supervised ViT injection only covered {coverage:.1%} of RF-DETR backbone parameters "
            f"(minimum {min_coverage:.0%}). Unmapped examples: {unmapped[:8]}"
        )

    merged = dict(target)
    merged.update(updates)
    backbone.load_state_dict(merged, strict=True)

    return {
        "mode": "supervised",
        "backbone_location": location,
        "model_id": model_id,
        "source": source_desc,
        "matched_tensors": len(updates) - len(special_inits),
        "total_target_tensors": len(target),
        "interpolated_keys": interpolated_keys,
        "special_initializations": special_inits,
        "unmapped_target_keys": unmapped,
        "parameter_coverage": round(float(coverage), 6),
    }


def apply_backbone_for_mode(
    module: Any,
    mode: str,
    ssl_backbone_path: Path | str | None = None,
    supervised_model_id: str = DEFAULT_SUPERVISED_MODEL_ID,
    supervised_backbone_path: Path | str | None = None,
) -> dict[str, Any]:
    """Dispatch backbone initialization according to experiment mode."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}. Expected one of: {VALID_MODES}")

    if mode == "baseline":
        return {
            "mode": "baseline",
            "source": "RF-DETR Small default pretrained weights (DINOv2 natural images)",
            "injected": False,
        }
    if mode == "ssl":
        audit = inject_ssl_backbone(module, checkpoint_path=ssl_backbone_path or "")
        audit["injected"] = True
        return audit
    audit = inject_supervised_backbone(
        module,
        model_id=supervised_model_id,
        checkpoint_path=supervised_backbone_path,
    )
    audit["injected"] = True
    return audit
