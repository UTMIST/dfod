from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Sequence

import numpy as np

from dfod_config import config_fingerprint, normalize_config
from Baseline_Perception.io import load_crop_from_reference


_EMBEDDER_CACHE: Dict[str, "Embedder"] = {}


def _normalize_device(device: str) -> str:
    d = (device or "cpu").lower().strip()
    if d == "cuda":
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return d


def _require_torch_stack():
    import torch
    import torch.nn.functional as F
    import torchvision.models as models
    from torch import nn

    return torch, F, models, nn


def _build_default_backbone(models, nn):
    try:
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    except Exception:
        try:
            backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        except Exception:
            backbone = models.resnet50(pretrained=True)
    backbone.fc = nn.Identity()
    return backbone


def _build_adapter(nn, feature_dim: int, bottleneck_dim: int):
    class BottleneckAdapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.Linear(feature_dim, bottleneck_dim, bias=False)
            self.act = nn.ReLU()
            self.up = nn.Linear(bottleneck_dim, feature_dim, bias=False)
            nn.init.normal_(self.down.weight, std=0.01)
            nn.init.zeros_(self.up.weight)

        def forward(self, x):
            residual = x
            out = self.down(x)
            out = self.act(out)
            out = self.up(out)
            return residual + out

    return BottleneckAdapter()


def adapter_fingerprint(config: Dict[str, object] | None = None) -> str:
    cfg = normalize_config(config)
    weights_path = cfg["adapter"].get("weights_path")
    extra = {
        "adapter": cfg["adapter"],
        "weights_exists": bool(weights_path and os.path.exists(str(weights_path))),
    }
    return config_fingerprint(extra)


class Embedder:
    def __init__(self, device: str = "cpu", config: Dict[str, object] | None = None):
        cfg = normalize_config(config)
        adapter_cfg = cfg["adapter"]
        torch, F, models, nn = _require_torch_stack()

        self.cfg = cfg
        self.torch = torch
        self.F = F
        self.nn = nn
        self.device = _normalize_device(device)
        self.image_size = int(adapter_cfg.get("image_size", 224))
        self.feature_dim = 2048
        self.backbone = _build_default_backbone(models, nn).to(self.device).eval()
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)

        self.use_adapter = bool(adapter_cfg.get("enabled", True))
        self.adapter = _build_adapter(nn, self.feature_dim, int(adapter_cfg.get("bottleneck_dim", 256))).to(self.device) if self.use_adapter else None
        if self.adapter is not None:
            self.adapter.eval()
            self._try_load_adapter_weights()

        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def _try_load_adapter_weights(self) -> None:
        if self.adapter is None:
            return
        path = str(self.cfg["adapter"].get("weights_path", "adapter.pt"))
        if not path or not os.path.exists(path):
            return
        state = self.torch.load(path, map_location=self.device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        self.adapter.load_state_dict(state, strict=False)
        self.adapter.eval()

    def save_adapter_weights(self, path: str | None = None) -> str:
        if self.adapter is None:
            raise ValueError("Adapter is not enabled")
        out_path = str(path or self.cfg["adapter"].get("weights_path", "adapter.pt"))
        self.torch.save(self.adapter.state_dict(), out_path)
        return out_path

    def _preprocess(self, crops: Sequence[np.ndarray]):
        processed = []
        for crop in crops:
            tensor = self.torch.from_numpy(crop.copy()).to(self.device)
            tensor = tensor.permute(2, 0, 1).float() / 255.0
            tensor = self.F.interpolate(
                tensor.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            )[0]
            tensor = (tensor - self.mean[0]) / self.std[0]
            processed.append(tensor.contiguous())
        return self.torch.stack(processed, dim=0)

    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if len(crops) == 0:
            return np.zeros((0, self.feature_dim), dtype=np.float32)
        batch = self._preprocess(crops)
        with self.torch.no_grad():
            embeddings = self.backbone(batch)
            if embeddings.ndim == 4:
                embeddings = embeddings.mean(dim=(2, 3))
            if self.adapter is not None:
                self.adapter.eval()
                embeddings = self.adapter(embeddings)
            embeddings = embeddings / (embeddings.norm(dim=1, keepdim=True) + 1e-8)
        return embeddings.detach().cpu().numpy().astype(np.float32)

    def finetune_adapter(
        self,
        crops: Sequence[np.ndarray],
        target_embeddings: np.ndarray,
        epochs: int,
        lr: float,
    ) -> None:
        if self.adapter is None:
            raise ValueError("Adapter is not enabled")
        if len(crops) == 0:
            return

        self.adapter.train()
        optimizer = self.torch.optim.Adam(self.adapter.parameters(), lr=float(lr))
        criterion = self.nn.CosineEmbeddingLoss()

        batch = self._preprocess(crops)
        targets = self.torch.from_numpy(np.asarray(target_embeddings, dtype=np.float32)).to(self.device)
        targets = targets / (targets.norm(dim=1, keepdim=True) + 1e-8)
        labels = self.torch.ones(targets.shape[0], device=self.device)

        with self.torch.no_grad():
            base_embeddings = self.backbone(batch)
            if base_embeddings.ndim == 4:
                base_embeddings = base_embeddings.mean(dim=(2, 3))

        for _ in range(int(epochs)):
            optimizer.zero_grad()
            adapted = self.adapter(base_embeddings)
            adapted = adapted / (adapted.norm(dim=1, keepdim=True) + 1e-8)
            loss = criterion(adapted, targets, labels)
            loss.backward()
            optimizer.step()

        self.adapter.eval()


def _embedder_cache_key(device: str, config: Dict[str, object] | None) -> str:
    cfg = normalize_config(config)
    adapter_cfg = cfg["adapter"]
    payload = {
        "device": _normalize_device(device),
        "image_size": int(adapter_cfg.get("image_size", 224)),
        "adapter_enabled": bool(adapter_cfg.get("enabled", True)),
        "bottleneck_dim": int(adapter_cfg.get("bottleneck_dim", 256)),
        "weights_path": str(adapter_cfg.get("weights_path", "adapter.pt")),
    }
    return json.dumps(payload, sort_keys=True)


def get_embedder(device: str = "cpu", config: Dict[str, object] | None = None) -> Embedder:
    key = _embedder_cache_key(device=device, config=config)
    if key not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[key] = Embedder(device=device, config=config)
    return _EMBEDDER_CACHE[key]


def clear_embedder_cache() -> None:
    _EMBEDDER_CACHE.clear()


def extract_embeddings(
    crops: List[np.ndarray],
    device: str,
    config: Dict[str, object] | None = None,
) -> np.ndarray:
    if len(crops) == 0:
        return np.zeros((0, 2048), dtype=np.float32)

    clean_crops: List[np.ndarray] = []
    for idx, crop in enumerate(crops):
        if not isinstance(crop, np.ndarray):
            raise TypeError(f"crop[{idx}] must be a numpy array")
        if crop.ndim != 3 or crop.shape[2] != 3:
            raise ValueError(f"crop[{idx}] must have shape (H, W, 3), got {crop.shape}")
        if crop.dtype != np.uint8:
            crop = crop.astype(np.uint8, copy=False)
        clean_crops.append(crop)

    embedder = get_embedder(device=device, config=config)
    embeddings = embedder.embed(clean_crops)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    return (embeddings / norms).astype(np.float32, copy=False)


def finetune_adapter_with_targets(
    crops: Sequence[np.ndarray],
    target_embeddings: np.ndarray,
    device: str = "cpu",
    config: Dict[str, object] | None = None,
) -> str | None:
    cfg = normalize_config(config)
    if not cfg["adapter"].get("enabled", True) or not cfg["adapter"].get("allow_training", True):
        return None
    embedder = get_embedder(device=device, config=cfg)
    embedder.finetune_adapter(
        crops=crops,
        target_embeddings=np.asarray(target_embeddings, dtype=np.float32),
        epochs=int(cfg["adapter"].get("finetune_epochs", 5)),
        lr=float(cfg["adapter"].get("finetune_lr", 1e-3)),
    )
    return embedder.save_adapter_weights(str(cfg["adapter"].get("weights_path", "adapter.pt")))


def reembed_memory_bundle(
    memory_bundle: Dict[str, object],
    device: str = "cpu",
    config: Dict[str, object] | None = None,
) -> Dict[str, object]:
    cfg = normalize_config(config)
    classes = memory_bundle.get("classes", {})
    if not isinstance(classes, dict):
        raise ValueError("Invalid memory bundle")

    for class_name, entry in classes.items():
        crop_refs = list(entry.get("crop_refs", []))
        if not crop_refs:
            continue
        crops = [load_crop_from_reference(ref) for ref in crop_refs if str(ref)]
        if len(crops) != len(crop_refs):
            continue
        entry["raw_embeddings"] = extract_embeddings(crops=crops, device=device, config=cfg)

    memory_bundle["embedder_fingerprint"] = adapter_fingerprint(cfg)
    return memory_bundle


def finetune_adapter_from_bundle(
    memory_bundle: Dict[str, object],
    accepted_updates: List[Dict[str, object]],
    device: str = "cpu",
    config: Dict[str, object] | None = None,
) -> Dict[str, object]:
    cfg = normalize_config(config)
    adapter_cfg = cfg["adapter"]
    if not adapter_cfg.get("enabled", True) or not adapter_cfg.get("online_enabled", True):
        return memory_bundle
    if len(accepted_updates) < int(adapter_cfg.get("online_min_examples", 3)):
        return memory_bundle

    crops: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    replay_per_class = int(adapter_cfg.get("replay_support_per_class", 2))
    classes = memory_bundle.get("classes", {})
    if not isinstance(classes, dict):
        return memory_bundle

    for class_name, entry in sorted(classes.items()):
        raw_embeddings = np.asarray(entry.get("raw_embeddings", []), dtype=np.float32)
        if raw_embeddings.ndim != 2 or raw_embeddings.shape[0] == 0:
            continue
        prototype = np.mean(raw_embeddings, axis=0)
        prototype = prototype / max(float(np.linalg.norm(prototype)), 1e-8)
        crop_refs = list(entry.get("crop_refs", []))[:replay_per_class]
        for ref in crop_refs:
            if not str(ref):
                continue
            crops.append(load_crop_from_reference(ref))
            targets.append(prototype.astype(np.float32, copy=False))

    for update in accepted_updates:
        crop_ref = str(update.get("crop_ref", ""))
        if not crop_ref:
            continue
        crops.append(load_crop_from_reference(crop_ref))
        targets.append(np.asarray(update["embedding"], dtype=np.float32))

    if not crops or not targets:
        return memory_bundle

    finetune_adapter_with_targets(
        crops=crops,
        target_embeddings=np.stack(targets, axis=0).astype(np.float32),
        device=device,
        config=cfg,
    )
    if adapter_cfg.get("reembed_after_update", True):
        clear_embedder_cache()
        memory_bundle = reembed_memory_bundle(memory_bundle, device=device, config=cfg)
    return memory_bundle

