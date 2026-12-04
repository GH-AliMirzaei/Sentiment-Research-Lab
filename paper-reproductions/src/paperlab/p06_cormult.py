"""P06 CorMulT-*inspired* two-stage TEXT+IMAGE transfer baseline.

NOT CorMulT authors' audio/video/text CMU-MOSEI reproduction.
The frozen BERT/ResNet18 embeddings come directly from P05's audited cache.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class CorrelationEvaluator(nn.Module):
    """Learn matched vs unmatched text/aspect-image associations without sentiment labels."""
    def __init__(self, text_dim=768, image_dim=512, hidden=128, embedding_dim=64):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(text_dim * 2, hidden), nn.GELU(),
                                  nn.LayerNorm(hidden), nn.Linear(hidden, embedding_dim))
        self.image = nn.Sequential(nn.Linear(image_dim, hidden), nn.GELU(),
                                   nn.LayerNorm(hidden), nn.Linear(hidden, embedding_dim))

    def forward(self, text, aspect, image):
        a = F.normalize(self.text(torch.cat([text, aspect], -1)), dim=-1)
        b = F.normalize(self.image(image), dim=-1)
        return a, b

    def similarity(self, text, aspect, image):
        a, b = self(text, aspect, image)
        return (a * b).sum(-1)


def contrastive_loss(text_embedding, image_embedding, temperature=0.07):
    if text_embedding.ndim != 2 or image_embedding.shape != text_embedding.shape:
        raise ValueError('Contrastive pairs must have matching [batch, dim] embeddings')
    if text_embedding.shape[0] < 2:
        raise ValueError('Contrastive training requires at least two distinct image pairs per batch')
    logits = (text_embedding @ image_embedding.T) / temperature
    target = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def unique_image_indices(images: list[str], seed: int) -> list[int]:
    """One row per image per contrastive epoch to avoid known false negatives.

    Each original aspect row is still used in supervised stage two.
    """
    rng = random.Random(seed)
    order = list(range(len(images)))
    rng.shuffle(order)
    seen, selected = set(), []
    for i in order:
        key = images[i].strip().lower()
        if key not in seen:
            selected.append(i)
            seen.add(key)
    return selected


class CorrelationAwareTransformer(nn.Module):
    """Correlation-weighted four-token two-modal sentiment classifier."""
    def __init__(self, evaluator: CorrelationEvaluator, text_dim=768,
                 image_dim=512, hidden=128, dropout=0.2):
        super().__init__()
        self.correlation = evaluator
        for p in self.correlation.parameters():
            p.requires_grad_(False)
        self.correlation.eval()
        self.text = nn.Sequential(nn.Linear(text_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.aspect = nn.Sequential(nn.Linear(text_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.image = nn.Sequential(nn.Linear(image_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=hidden * 2,
                                       dropout=dropout, batch_first=True, norm_first=False),
            num_layers=2)
        self.head = nn.Sequential(nn.Linear(hidden * 4 + 1, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 3))

    def train(self, mode=True):
        super().train(mode)
        self.correlation.eval()  # always frozen, even while classifier trains
        return self

    def forward(self, text, aspect, image, *, no_image=False, no_correlation=False):
        t, a, v = self.text(text), self.aspect(aspect), self.image(image)
        with torch.no_grad():
            cosine = self.correlation.similarity(text, aspect, image)
            coefficient = torch.sigmoid(3.0 * cosine).unsqueeze(-1)
        if no_correlation:
            coefficient = torch.ones_like(coefficient)
        if no_image:
            v = torch.zeros_like(v)
            coefficient = torch.zeros_like(coefficient)
        fused_v = v * coefficient
        tokens = self.encoder(torch.stack((t, a, fused_v, t * fused_v), dim=1))
        pooled = torch.cat((tokens[:, 0], tokens[:, 1], tokens[:, 2], tokens[:, 3], coefficient), dim=-1)
        return self.head(pooled)


def sha256(path: Path):
    d = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            d.update(chunk)
    return d.hexdigest()


def validate_feature_object(feats: dict, samples, split: str):
    """Reject silent cache/source mismatch, including row ordering or sentiment labels."""
    required = {'text', 'aspect', 'vision', 'label', 'count', 'images', 'texts', 'aspects'}
    if not required <= set(feats):
        raise ValueError(f'{split}: cached P05 tensor keys missing: {sorted(required - set(feats))}')
    n = len(samples)
    if (feats['count'] != n or feats['text'].shape != (n, 768)
            or feats['aspect'].shape != (n, 768) or feats['vision'].shape != (n, 512)
            or feats['label'].shape != (n,)):
        raise ValueError(f'{split}: source size/feature tensor shape mismatch')
    if (feats['images'] != [s.image_id for s in samples]
            or feats['texts'] != [s.text for s in samples]
            or feats['aspects'] != [s.aspect for s in samples]
            or feats['label'].tolist() != [s.label for s in samples]):
        raise ValueError(f'{split}: frozen features do NOT correspond to audited P05 TSV rows')
    if any(not torch.isfinite(feats[k]).all().item() for k in ('text', 'aspect', 'vision')):
        raise ValueError(f'{split}: non-finite frozen features')
    return {'rows': n, 'unique_images': len(set(feats['images'])),
            'label_counts': {k: feats['label'].tolist().count(v)
                             for v, k in enumerate(('negative', 'neutral', 'positive'))}}


def accuracy_macro_f1(gold: list[int], pred: list[int]):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
    labels = [0, 1, 2]
    return {'accuracy': float(accuracy_score(gold, pred)),
            'macro_f1': float(f1_score(gold, pred, labels=labels, average='macro', zero_division=0)),
            'samples': len(gold),
            'confusion_matrix': confusion_matrix(gold, pred, labels=labels).tolist(),
            'classification_report': classification_report(gold, pred, labels=labels,
                target_names=['negative', 'neutral', 'positive'], output_dict=True, zero_division=0)}
