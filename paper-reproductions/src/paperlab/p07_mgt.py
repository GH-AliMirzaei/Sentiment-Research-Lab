"""P07 MGT-*inspired* transfer baseline for gold-aspect Twitter-2015 text+image.

NOT the MGT authors' pretrained T5 + audio/vision on CMU-MOSI/MOSEI.
Uses actual precomputed, frozen P05 BERT/ResNet18 embeddings.
Inspired concepts: parallel additive attention; text-dominant nonverbal gate;
auxiliary cross-modal matching and margin discrimination.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class ParallelGatedMGT(nn.Module):
    """Parallel visual injection onto text and aspect tokens plus matching head."""
    def __init__(self, text_dim: int = 768, vision_dim: int = 512,
                 hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.t_proj = nn.Sequential(nn.Linear(text_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.a_proj = nn.Sequential(nn.Linear(text_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.v_proj = nn.Sequential(nn.Linear(vision_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.language = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden, nhead=4,
                dim_feedforward=hidden * 2, dropout=dropout, batch_first=True), num_layers=1)
        # Additive attention: two language query tokens, one pooled image feature.
        self.add_q = nn.Linear(hidden, hidden, bias=False)
        self.add_v = nn.Linear(hidden, hidden, bias=False)
        self.add_score = nn.Linear(hidden, 1, bias=False)
        self.gate = nn.Linear(hidden * 3, hidden)
        self.classifier = nn.Sequential(nn.Linear(hidden * 4, hidden), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(hidden, 3))
        self.match_head = nn.Sequential(nn.Linear(hidden * 2, hidden // 2), nn.GELU(),
                                        nn.Linear(hidden // 2, 1))

    def projected(self, text: torch.Tensor, aspect: torch.Tensor, vision: torch.Tensor):
        return self.t_proj(text), self.a_proj(aspect), self.v_proj(vision)

    def forward(self, text, aspect, vision, *, no_image=False, no_gate=False,
                return_aux=False):
        if text.ndim != 2 or aspect.shape != text.shape or vision.ndim != 2 or text.shape[0] != vision.shape[0]:
            raise ValueError('Expected text/aspect [B,D] and image [B,V] matched batch sizes')
        t, a, v = self.projected(text, aspect, vision)
        base = self.language(torch.stack((t, a), dim=1))
        # Softmax allocates *where* the image is injected, rather than over image patches
        # (global ResNet18 embedding has no spatial patch structure).
        scores = self.add_score(torch.tanh(self.add_q(base) + self.add_v(v).unsqueeze(1)))
        allocation = scores.softmax(dim=1)  # [batch,2,1]
        gate = torch.sigmoid(self.gate(torch.cat((base, v.unsqueeze(1).expand(-1,2,-1),
                     base * v.unsqueeze(1)), dim=-1)))
        if no_gate:
            gate = torch.ones_like(gate)
        injected = base + allocation * gate * v.unsqueeze(1)
        if no_image:
            injected = base  # exact text-only ablation, independent of image input
        pooled = torch.cat((injected[:,0], injected[:,1],
                             injected[:,0]*injected[:,1], injected.mean(dim=1)), dim=-1)
        logits = self.classifier(pooled)
        if return_aux:
            # Train matching on projected text/aspect and pooled image.
            lang = 0.5 * (t + a)
            return logits, lang, v, gate, allocation
        return logits

    def pair_score(self, language: torch.Tensor, image: torch.Tensor):
        return self.match_head(torch.cat((language, image), dim=-1)).squeeze(-1)


def negative_pair_indices(image_ids: list[str]) -> tuple[list[int], list[bool]]:
    """Deterministically select a DIFFERENT image for each row, or mask if impossible."""
    n = len(image_ids)
    indices = list(range(n))
    valid = [False] * n
    for i in range(n):
        for offset in range(1, n):
            j = (i + offset) % n
            if image_ids[j].casefold() != image_ids[i].casefold():
                indices[i], valid[i] = j, True
                break
    return indices, valid


def alignment_loss(model: ParallelGatedMGT, language: torch.Tensor,
                   vision: torch.Tensor, image_ids: list[str], margin: float = 0.2):
    """Auxiliary matching + margin loss, skipping false negatives from duplicate images."""
    indices, mask = negative_pair_indices(image_ids)
    if not any(mask):
        return language.sum() * 0.0  # differentiable zero; no valid image negatives
    idx = torch.as_tensor(indices, dtype=torch.long, device=vision.device)
    accepted = torch.as_tensor(mask, dtype=torch.bool, device=vision.device)
    pos, neg = model.pair_score(language, vision), model.pair_score(language, vision[idx])
    positive_loss = F.binary_cross_entropy_with_logits(pos[accepted], torch.ones_like(pos[accepted]))
    negative_loss = F.binary_cross_entropy_with_logits(neg[accepted], torch.zeros_like(neg[accepted]))
    contrast_margin = F.relu(margin - pos[accepted] + neg[accepted]).mean()
    return 0.5 * (positive_loss + negative_loss) + contrast_margin


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_cache(features: dict, samples, split: str) -> dict:
    required = {'text', 'aspect', 'vision', 'label', 'count', 'images', 'texts', 'aspects'}
    if missing := required.difference(features):
        raise ValueError(f'{split}: cache keys missing {sorted(missing)}')
    n = len(samples)
    if (features['count'] != n or features['text'].shape != (n, 768)
        or features['aspect'].shape != (n, 768)
        or features['vision'].shape != (n, 512)
        or features['label'].shape != (n,)):
        raise ValueError(f'{split}: incompatible feature cache dimensions')
    if (features['texts'] != [s.text for s in samples]
        or features['aspects'] != [s.aspect for s in samples]
        or features['images'] != [s.image_id for s in samples]
        or features['label'].tolist() != [s.label for s in samples]):
        raise ValueError(f'{split}: cache order or labels differ from source TSV')
    if not all(torch.isfinite(features[key]).all().item() for key in ('text','aspect','vision')):
        raise ValueError(f'{split}: cached features contain non-finite data')
    return {'rows': n, 'images_unique': len({s.image_id.lower() for s in samples}),
            'class_count': {name: int((features['label'] == i).sum())
                            for i,name in enumerate(('negative','neutral','positive'))}}


def calc_metrics(gold: list[int], predicted: list[int]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
    names = ['negative', 'neutral', 'positive']
    return {'accuracy': float(accuracy_score(gold,predicted)),
       'macro_f1': float(f1_score(gold,predicted,labels=[0,1,2],average='macro',zero_division=0)),
       'count': len(gold),
       'confusion_matrix': confusion_matrix(gold,predicted,labels=[0,1,2]).tolist(),
       'classification_report': classification_report(gold,predicted,labels=[0,1,2],
          target_names=names,output_dict=True,zero_division=0)}
