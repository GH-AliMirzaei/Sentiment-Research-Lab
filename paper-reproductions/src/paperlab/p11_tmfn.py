"""P11 TMFN-inspired controlled multimodal sentiment regression."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


EXPECTED_MOSI_SHA1 = "5c62b896619a334a7104c8bef05d82b05272c71c"


def sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _as_three_dim(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 3 or min(array.shape) < 1:
        raise ValueError(f"{name}: expected numeric [N, length, features], got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name}: non-finite features")
    return array


def _features_and_mask(split: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    data = _as_three_dim(split[key], key)
    mask = (np.max(np.abs(data), axis=-1) > 1e-8)
    # A sequence may be all zero if a feature extractor has no output for a clip.
    # Avoid empty attention masks while preserving the actual zero vector.
    mask[:, 0] |= ~mask.any(axis=1)
    return data, mask.astype(np.bool_)


def read_split(split: dict, name: str) -> dict:
    required = {"text", "audio", "vision", "regression_labels"}
    missing = required.difference(split)
    if missing:
        raise ValueError(f"{name}: missing {sorted(missing)}")
    arrays = {}
    count = None
    for modality in ("text", "audio", "vision"):
        feats, mask = _features_and_mask(split, modality)
        if count is None:
            count = len(feats)
        if len(feats) != count:
            raise ValueError(f"{name}: {modality} row count mismatch")
        arrays[modality] = feats
        arrays[modality + "_mask"] = mask
    labels = np.asarray(split["regression_labels"], dtype=np.float32).reshape(-1)
    if len(labels) != count or not np.isfinite(labels).all():
        raise ValueError(f"{name}: invalid label vector")
    if (np.abs(labels) > 3.01).any():
        raise ValueError(f"{name}: regression labels outside expected [-3, 3]")
    arrays["labels"] = labels
    ids = split.get("id")
    if ids is not None:
        if len(ids) != count:
            raise ValueError(f"{name}: ID count mismatch")
        arrays["ids"] = [str(x) for x in ids]
    return arrays


def read_mosi_pickle(path: Path) -> tuple[dict, dict]:
    """Load the explicitly supplied trusted academic MOSI pickle. Never unpickle unknown files."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing MOSI aligned features: {path}")
    with path.open("rb") as src:
        raw = pickle.load(src, encoding="latin1")  # trusted Self-MM release ONLY
    if not isinstance(raw, dict) or any(k not in raw for k in ("train", "valid", "test")):
        raise ValueError("MOSI pickle must contain train, valid, test")
    parsed = {s: read_split(raw[s], s) for s in ("train", "valid", "test")}
    dims = {m: int(parsed["train"][m].shape[-1]) for m in ("text", "audio", "vision")}
    for s, records in parsed.items():
        for m in dims:
            if records[m].shape[-1] != dims[m]:
                raise ValueError(f"{s} {m}: incompatible feature width")
    if all("ids" in parsed[s] for s in parsed):
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
            intersection = set(parsed[a]["ids"]) & set(parsed[b]["ids"])
            if intersection:
                raise ValueError(f"Cross-split ID leakage: {a}/{b}, count={len(intersection)}")
    audit = {
        "source": "https://github.com/thuiar/Self-MM",
        "source_feature_file": "MOSI/aligned_50.pkl",
        "sha1": sha1_file(path),
        "reference_sha1": EXPECTED_MOSI_SHA1,
        "matches_reference_sha1": sha1_file(path) == EXPECTED_MOSI_SHA1,
        "feature_dimensions": dims,
        "splits": {s: {"rows": len(d["labels"]), "label_min": float(d["labels"].min()), "label_max": float(d["labels"].max()), "feature_lengths": {m: int(d[m].shape[1]) for m in dims}} for s, d in parsed.items()},
    }
    return parsed, audit


class MultiScaleEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.convs = nn.ModuleList([nn.Conv1d(hidden, hidden, k, padding=k // 2, groups=hidden) for k in (1, 3, 5, 7)])
        self.channel_gate = nn.Sequential(nn.Linear(hidden, max(hidden // 4, 8)), nn.ReLU(), nn.Linear(max(hidden // 4, 8), hidden), nn.Sigmoid())
        self.mix = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.LayerNorm(hidden))

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        features = self.proj(sequence).transpose(1, 2)
        convs = torch.stack([F.gelu(layer(features)) for layer in self.convs], dim=0).mean(dim=0).transpose(1, 2)
        weight = mask.unsqueeze(-1).to(convs.dtype)
        pooled = (convs * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1)
        return self.mix(pooled * self.channel_gate(pooled))


class TMFNTransfer(nn.Module):
    def __init__(self, dims: dict, hidden: int = 64, text_only: bool = False):
        super().__init__()
        self.text_only = text_only
        self.text_encoder = MultiScaleEncoder(dims["text"], hidden)
        if not text_only:
            self.audio_encoder = MultiScaleEncoder(dims["audio"], hidden)
            self.vision_encoder = MultiScaleEncoder(dims["vision"], hidden)
            self.audio_gate = nn.Linear(hidden * 2, hidden)
            self.vision_gate = nn.Linear(hidden * 2, hidden)
            self.attn = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
            self.fuse = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.GELU(), nn.LayerNorm(hidden))
            self.text_projector = nn.Linear(hidden, hidden)
        self.regressor = nn.Sequential(nn.Linear(hidden if text_only else hidden * 2, hidden), nn.GELU(), nn.Dropout(0.15), nn.Linear(hidden, 1))

    def forward(self, batch: dict, *, no_audio=False, no_vision=False, shuffle_audio=False, shuffle_vision=False):
        text = self.text_encoder(batch["text"], batch["text_mask"])
        if self.text_only:
            return {"prediction": 3 * torch.tanh(self.regressor(text).squeeze(-1)), "fusion": text, "text": text}
        audio = self.audio_encoder(batch["audio"], batch["audio_mask"])
        vision = self.vision_encoder(batch["vision"], batch["vision_mask"])
        if shuffle_audio:
            audio = torch.roll(audio, 1, 0)
        if shuffle_vision:
            vision = torch.roll(vision, 1, 0)
        gated_audio = audio * torch.sigmoid(self.audio_gate(torch.cat((text, audio), dim=-1)))
        gated_vision = vision * torch.sigmoid(self.vision_gate(torch.cat((text, vision), dim=-1)))
        if no_audio:
            gated_audio = torch.zeros_like(gated_audio)
        if no_vision:
            gated_vision = torch.zeros_like(gated_vision)
        modal_tokens = torch.stack((text, gated_audio, gated_vision), dim=1)
        attended, _ = self.attn(text.unsqueeze(1), modal_tokens, modal_tokens, need_weights=False)
        fused = self.fuse(torch.cat((text, gated_audio, gated_vision), dim=-1))
        out = torch.cat((fused, attended.squeeze(1)), dim=-1)
        return {"prediction": 3 * torch.tanh(self.regressor(out).squeeze(-1)), "fusion": fused, "text": self.text_projector(text)}


def paired_contrastive_loss(fused: torch.Tensor, text: torch.Tensor, temperature: float = 0.2):
    if fused.size(0) < 2:
        return fused.sum() * 0
    f = F.normalize(fused, dim=-1)
    t = F.normalize(text, dim=-1)
    scores = f @ t.T / temperature
    indices = torch.arange(len(scores), device=scores.device)
    return (F.cross_entropy(scores, indices) + F.cross_entropy(scores.T, indices)) / 2


def regression_metrics(gold: np.ndarray, pred: np.ndarray) -> dict:
    actual = np.asarray(gold, dtype=np.float64).reshape(-1)
    estimate = np.asarray(pred, dtype=np.float64).reshape(-1)
    if actual.size == 0 or actual.size != estimate.size or not np.isfinite(estimate).all():
        raise ValueError("Invalid prediction vectors")
    mae = float(np.mean(np.abs(actual - estimate)))
    corr = float(np.corrcoef(actual, estimate)[0, 1]) if np.std(actual) > 0 and np.std(estimate) > 0 else 0.0

    def cls_metrics(y, p):
        # Three metrics are explicitly distinguished to avoid conflating F1 definitions.
        tp = np.sum(y & p)
        fp = np.sum(~y & p)
        fn = np.sum(y & ~p)
        tn = np.sum(~y & ~p)
        f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1_neg = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
        return {"accuracy": float(np.mean(y == p)), "f1_weighted": float((f1_pos * np.sum(y) + f1_neg * np.sum(~y)) / len(y)), "f1_macro": float((f1_pos + f1_neg) / 2)}

    nonnegative = cls_metrics(actual >= 0, estimate >= 0)
    nonzero_mask = actual != 0
    nonzero = cls_metrics(actual[nonzero_mask] > 0, estimate[nonzero_mask] > 0) if nonzero_mask.any() else None
    return {"mae": mae, "pearson_corr": corr, "acc2_negative_nonnegative": nonnegative, "acc2_negative_positive_exclude_zeros": nonzero, "sample_count": int(len(actual))}
