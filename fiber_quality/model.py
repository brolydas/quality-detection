"""Frozen deep embeddings and optional normal-reference fitting for future fibres.

This is a PatchCore-inspired baseline, not a reproduction of published PatchCore.
The ResNet weights stay frozen. Fitting learns feature normalization, a reference
memory, and independent normal-calibration thresholds. No defect images are used.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = 1
SIZE = 224
WEIGHT_NAME = "resnet18-f37072fd.pth"


def conformal_threshold(scores, alpha=0.05):
    """Finite-sample upper quantile; equality is accepted as normal.

    A marginal false-alarm interpretation requires exchangeable normal images.
    This offers no domain-shift or banana-fiber guarantee.
    """
    values = np.sort(np.asarray(scores, dtype=float))
    if not 0 < alpha < 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Finite calibration scores and 0 < alpha < 1 required")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    if rank > len(values):
        raise ValueError(f"Need at least {math.ceil(1/alpha)-1} calibration images for alpha={alpha}")
    return float(values[rank - 1])


class Embedder(nn.Module):
    def __init__(self, allow_download=True):
        super().__init__()
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        compiled = ROOT / "models" / "encoder.ts"
        if compiled.exists():
            metadata = json.loads((ROOT / "models" / "encoder.json").read_text())
            if hashlib.sha256(compiled.read_bytes()).hexdigest() != metadata["sha256"]:
                raise ValueError("Encoder checksum mismatch")
            self.compiled = torch.jit.load(str(compiled), map_location="cpu").eval()
            self.eval()
            self.requires_grad_(False)
            return
        self.compiled = None
        local = ROOT / "models" / "backbone" / WEIGHT_NAME
        if local.exists():
            digest = hashlib.sha256(local.read_bytes()).hexdigest()
            if not digest.startswith("f37072fd"):
                raise ValueError("Backbone checksum mismatch")
            net = resnet18(weights=None)
            net.load_state_dict(torch.load(local, map_location="cpu", weights_only=True))
        elif allow_download:
            net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            raise FileNotFoundError("Backbone absent. Run python scripts/bootstrap.py first.")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.eval()
        self.requires_grad_(False)

    def forward(self, x):
        if self.compiled is not None:
            return self.compiled(x)
        y2 = self.layer2(self.stem(x))
        y3 = self.layer3(y2)
        y2 = F.avg_pool2d(y2, 3, stride=1, padding=1)
        y3 = F.avg_pool2d(y3, 3, stride=1, padding=1)
        y3 = F.interpolate(y3, size=y2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((y2, y3), dim=1).permute(0, 2, 3, 1)

    @torch.inference_mode()
    def images(self, images):
        arrays = [np.asarray(ImageOps.exif_transpose(i).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.float32) / 255 for i in images]
        x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        mean = torch.tensor([.485, .456, .406])[None, :, None, None]
        std = torch.tensor([.229, .224, .225])[None, :, None, None]
        return self((x - mean) / std).numpy()


def image_gate(image):
    """Basic capture checks, not a reliable detector of out-of-domain material."""
    rgb = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255
    gray = rgb.mean(axis=2)
    warnings = []
    if min(image.size) < 128:
        warnings.append("Image is too small; use at least 128 pixels per side.")
    if gray.std() < .015:
        warnings.append("Near-uniform image; texture detail is insufficient.")
    if np.mean((gray < .015) | (gray > .985)) > .8:
        warnings.append("Most pixels are clipped; adjust exposure.")
    return warnings


class AnomalyModel:
    def __init__(self, embedder=None):
        self.embedder = embedder or Embedder()
        self.meta = {}

    def fit_embeddings(self, train_features, calibration_features, *, domain, seed=42, memory_size=4096, projection_dim=96, alpha=.05, calibration_groups=None):
        if len(train_features) < 2:
            raise ValueError("At least two training images required")
        rng = np.random.default_rng(seed)
        channels = train_features.shape[-1]
        flat = train_features.reshape(-1, channels).astype(np.float32)
        self.center = flat.mean(axis=0)
        self.scale = np.maximum(flat.std(axis=0), .05).astype(np.float32)
        self.projection = (rng.normal(size=(channels, projection_dim)) / np.sqrt(projection_dim)).astype(np.float32)
        # Uniform random reference sampling is intentional: small, CPU-friendly;
        # unlike published PatchCore, no greedy coreset or reweighted score.
        selected = rng.choice(len(flat), min(memory_size, len(flat)), replace=False)
        self.bank = ((flat[selected] - self.center) / self.scale) @ self.projection
        self.meta = dict(model_version=MODEL_VERSION, method="frozen_resnet18_random_patch_memory", domain=domain,
                         size=SIZE, seed=seed, channels=channels, projection_dim=projection_dim,
                         memory_size=len(selected), alpha=alpha, backbone="ResNet18_IMAGENET1K_V1",
                         training_images=len(train_features), calibration_images=len(calibration_features),
                         score_definition="maximum smoothed nearest-reference patch distance",
                         grade_validated=False, banana_validated=False)
        maps = self.maps_from_embeddings(calibration_features)
        scores = np.array([m.max() for m in maps])
        if calibration_groups is not None:
            if len(calibration_groups) != len(scores):
                raise ValueError("Calibration groups must match image count")
            grouped = {}
            for group, score in zip(calibration_groups, scores):
                grouped[group] = max(grouped.get(group, float("-inf")), float(score))
            threshold_scores = np.array(list(grouped.values()))
            self.meta["calibration_groups"] = len(grouped)
        else:
            threshold_scores = scores
        self.meta["image_threshold"] = conformal_threshold(threshold_scores, alpha)
        self.meta["pixel_threshold"] = float(np.quantile(maps, .995))
        self.meta["calibration_scores"] = scores.tolist()
        return self

    def maps_from_embeddings(self, features):
        query = ((features - self.center) / self.scale) @ self.projection
        shape = query.shape
        bank = torch.from_numpy(np.ascontiguousarray(self.bank, dtype=np.float32))
        flat = torch.from_numpy(np.ascontiguousarray(query.reshape(-1, query.shape[-1]), dtype=np.float32))
        parts = []
        with torch.inference_mode():
            for start in range(0, len(flat), 2048):
                parts.append(torch.cdist(flat[start:start + 2048], bank).min(dim=1).values)
            maps = torch.cat(parts).reshape(shape[0], 1, shape[1], shape[2])
            maps = F.interpolate(maps, (SIZE, SIZE), mode="bilinear", align_corners=False).squeeze(1).numpy()
        return np.stack([gaussian_filter(m, sigma=4) for m in maps])

    def predict(self, image, declared_material, exploratory=False):
        start = time.perf_counter()
        domain_match = declared_material == self.meta["domain"]
        if not domain_match and not exploratory:
            raise ValueError(f"Model domain is {self.meta['domain']}; use exploratory=True for unvalidated material.")
        warnings = image_gate(image)
        heatmap = self.maps_from_embeddings(self.embedder.images([image]))[0]
        score = float(heatmap.max())
        threshold = self.meta["image_threshold"]
        valid = domain_match and not warnings
        decision = ("anomaly" if score > threshold else "normal") if valid else "unvalidated"
        mask = heatmap > self.meta["pixel_threshold"]
        result = dict(decision=decision, anomaly_score=score, image_threshold=threshold,
                      score_ratio=score / max(threshold, 1e-12),
                      review_recommended=(not valid or .9 <= score / max(threshold, 1e-12) <= 1.1),
                      model_domain=self.meta["domain"], declared_material=declared_material,
                      domain_match=domain_match, banana_validated=False, grade=None,
                      flagged_area_percent=float(mask.mean() * 100),
                      warnings=warnings + ([] if domain_match else ["Domain mismatch: scores are exploratory. No banana quality decision."]),
                      latency_ms=round((time.perf_counter() - start) * 1000, 2),
                      interpretation="Anomaly distance is not probability, tensile strength, or a quality grade.")
        return result, heatmap

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "model.npz", center=self.center, scale=self.scale, projection=self.projection, bank=self.bank)
        self.meta["artifact_sha256"] = hashlib.sha256((directory / "model.npz").read_bytes()).hexdigest()
        (directory / "metadata.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, directory, embedder=None):
        directory = Path(directory)
        meta = json.loads((directory / "metadata.json").read_text())
        if meta["model_version"] != MODEL_VERSION:
            raise ValueError("Unsupported model version")
        artifact = directory / "model.npz"
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != meta["artifact_sha256"]:
            raise ValueError("Model artifact checksum mismatch")
        model = cls(embedder)
        with np.load(artifact, allow_pickle=False) as a:
            for name in ["center", "scale", "projection", "bank"]:
                setattr(model, name, a[name].copy())
        model.meta = meta
        return model
