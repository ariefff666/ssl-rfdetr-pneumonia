"""Checked backbone initialization helpers for the RF-DETR experiments."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


SUPERVISED_MODEL_ID = "vit_small_patch16_224.augreg_in21k_ft_in1k"


def find_backbone(module: Any) -> tuple[nn.Module, str]:
    for attr_path in ("model.backbone", "model.model.backbone", "backbone"):
        obj = module
        try:
            for name in attr_path.split("."):
                obj = getattr(obj, name)
            if isinstance(obj, nn.Module):
                return obj, attr_path
        except AttributeError:
            continue
    raise RuntimeError("Could not locate the RF-DETR backbone on the training module")


def _unwrap_state_dict(payload: Any) -> dict[str, Tensor]:
    if isinstance(payload, dict):
        for key in ("state_dict", "model", "student_backbone", "backbone"):
            value = payload.get(key)
            if isinstance(value, dict) and any(isinstance(v, Tensor) for v in value.values()):
                payload = value
                break
    if not isinstance(payload, dict):
        raise ValueError("Backbone checkpoint must contain a tensor state dictionary")
    state = {str(key): value for key, value in payload.items() if isinstance(value, Tensor)}
    if not state:
        raise ValueError("No tensor weights were found in the backbone checkpoint")
    return state


def _strip_prefixes(key: str) -> str:
    prefixes = ("module.", "student_backbone.", "backbone.", "student.")
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def _normalize_rfdetr_key(key: str) -> str:
    key = _strip_prefixes(key)
    key = re.sub(r"^\d+\.", "", key)
    key = key.replace("encoder.encoder.embeddings.", "")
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


def _load_tensors(backbone: nn.Module, updates: dict[str, Tensor]) -> None:
    merged = backbone.state_dict()
    merged.update(updates)
    backbone.load_state_dict(merged, strict=True)


def inject_ssl_backbone(module: Any, checkpoint_path: Path) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    source = _unwrap_state_dict(payload)
    backbone, location = find_backbone(module)
    target = backbone.state_dict()
    target_parameters = dict(backbone.named_parameters())
    updates: dict[str, Tensor] = {}
    used_source: set[str] = set()

    for target_key, target_tensor in target.items():
        candidates = [
            key
            for key in source
            if (key == target_key or key.endswith("." + target_key))
            and source[key].shape == target_tensor.shape
        ]
        if len(candidates) == 1:
            source_key = candidates[0]
            updates[target_key] = source[source_key]
            used_source.add(source_key)

    total_params = sum(t.numel() for t in target_parameters.values())
    copied_params = sum(
        target_parameters[key].numel()
        for key in updates
        if key in target_parameters
    )
    coverage = copied_params / max(total_params, 1)
    if coverage < 0.75:
        raise RuntimeError(
            f"SSL checkpoint only matched {coverage:.1%} of RF-DETR backbone parameters; "
            "check that the checkpoint is the P16 student backbone for this RF-DETR variant"
        )
    _load_tensors(backbone, updates)
    return {
        "backbone_location": location,
        "checkpoint": str(checkpoint_path.resolve()),
        "matched_tensors": len(updates),
        "source_tensors": len(source),
        "parameter_coverage": coverage,
        "unused_source_keys": len(source) - len(used_source),
    }


def _interpolate_positional_embedding(source: Tensor, target: Tensor) -> Tensor:
    if source.ndim != 3 or target.ndim != 3 or source.shape[0] != target.shape[0]:
        raise ValueError("Unexpected positional embedding shape")
    extra_tokens = 1
    source_grid_tokens = source.shape[1] - extra_tokens
    target_grid_tokens = target.shape[1] - extra_tokens
    source_side = int(source_grid_tokens**0.5)
    target_side = int(target_grid_tokens**0.5)
    if source_side**2 != source_grid_tokens or target_side**2 != target_grid_tokens:
        raise ValueError("Cannot interpolate non-square ViT positional embeddings")
    if source.shape[-1] != target.shape[-1]:
        raise ValueError("Source and target ViT embedding dimensions differ")

    cls_position = source[:, :extra_tokens]
    patch_positions = source[:, extra_tokens:].reshape(
        source.shape[0], source_side, source_side, source.shape[-1]
    )
    patch_positions = patch_positions.permute(0, 3, 1, 2)
    patch_positions = torch.nn.functional.interpolate(
        patch_positions.float(),
        size=(target_side, target_side),
        mode="bicubic",
        align_corners=False,
    ).to(dtype=source.dtype)
    patch_positions = patch_positions.permute(0, 2, 3, 1).reshape(
        source.shape[0], target_grid_tokens, source.shape[-1]
    )
    return torch.cat((cls_position, patch_positions), dim=1)


def _create_supervised_source(checkpoint_path: Path | None) -> dict[str, Tensor]:
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError('Supervised mode requires timm; install the RF-DETR training extras') from exc

    if checkpoint_path is None:
        try:
            model = timm.create_model(SUPERVISED_MODEL_ID, pretrained=True, num_classes=0)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {SUPERVISED_MODEL_ID}; enable Kaggle Internet for the first run "
                "or provide --supervised-checkpoint with the cached timm weights"
            ) from exc
        return {key: value.detach().cpu() for key, value in model.state_dict().items()}

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    return _unwrap_state_dict(payload)


def inject_supervised_backbone(
    module: Any, checkpoint_path: Path | None = None
) -> dict[str, Any]:
    source = _create_supervised_source(checkpoint_path)
    backbone, location = find_backbone(module)
    target = backbone.state_dict()
    target_parameters = dict(backbone.named_parameters())
    updates: dict[str, Tensor] = {}
    loaded_source_parameters = 0
    special_initializations: list[str] = []
    missing: list[str] = []

    for target_key, target_tensor in target.items():
        normalized = _normalize_rfdetr_key(target_key)
        source_key: str | None = normalized
        source_tensor: Tensor | None = source.get(normalized)

        if ".attn.q." in normalized or ".attn.k." in normalized or ".attn.v." in normalized:
            source_key = normalized.replace(".attn.q.", ".attn.qkv.")
            source_key = source_key.replace(".attn.k.", ".attn.qkv.")
            source_key = source_key.replace(".attn.v.", ".attn.qkv.")
            qkv = source.get(source_key)
            if qkv is not None:
                suffix = normalized.rsplit(".attn.", 1)[-1].split(".", 1)[0]
                part_index = {"q": 0, "k": 1, "v": 2}[suffix]
                if qkv.shape[0] % 3 == 0:
                    width = qkv.shape[0] // 3
                    source_tensor = qkv[part_index * width : (part_index + 1) * width]
                    loaded_source_parameters += 1

        if normalized == "pos_embed" and "pos_embed" in source:
            source_tensor = source["pos_embed"]
            if source_tensor.shape != target_tensor.shape:
                source_tensor = _interpolate_positional_embedding(source_tensor, target_tensor)

        if source_tensor is not None and source_tensor.shape == target_tensor.shape:
            updates[target_key] = source_tensor.to(dtype=target_tensor.dtype)
            if target_key in target_parameters and not normalized.endswith("attn.qkv.weight"):
                loaded_source_parameters += 1
            continue

        if normalized.endswith(("ls1.gamma", "ls2.gamma")):
            updates[target_key] = torch.ones_like(target_tensor)
            special_initializations.append(target_key)
            continue
        if normalized in ("register_tokens", "mask_token"):
            updates[target_key] = torch.zeros_like(target_tensor)
            special_initializations.append(target_key)
            continue
        missing.append(target_key)

    loaded_params = sum(
        target_parameters[key].numel()
        for key in updates
        if key in target_parameters and key not in special_initializations
    )
    total_params = sum(value.numel() for value in target_parameters.values())
    coverage = loaded_params / max(total_params, 1)
    if coverage < 0.75:
        examples = ", ".join(missing[:8])
        raise RuntimeError(
            f"Supervised ViT weights cover only {coverage:.1%} of RF-DETR backbone parameters "
            f"(minimum 75%). Unmapped examples: {examples}"
        )

    _load_tensors(backbone, updates)
    return {
        "backbone_location": location,
        "model_id": SUPERVISED_MODEL_ID,
        "checkpoint": str(checkpoint_path.resolve()) if checkpoint_path else "timm pretrained weights",
        "matched_tensors": len(updates) - len(special_initializations),
        "parameter_coverage": coverage,
        "special_initializations": special_initializations,
        "unmapped_target_keys": missing,
    }
