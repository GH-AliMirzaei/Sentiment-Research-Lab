"""P10: aspect-conditioned image/text fusion with ImageNet tag evidence.

MASC transfer experiment; not the published EKMG architecture, which also
uses AMR, BART, ResNet-101, Faster R-CNN and joint extraction objectives.
"""
from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LABEL_NAMES = ('negative', 'neutral', 'positive')
LABEL_IDS = {name: i for i, name in enumerate(LABEL_NAMES)}


@dataclass(frozen=True)
class Record:
    text: str
    aspect: str
    label: int
    image_path: Path
    image_id: str


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def index_images(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise FileNotFoundError(f'Missing image directory: {root}')
    lookup = {}
    for p in root.rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
            lookup.setdefault(p.name.casefold(), p)
            lookup.setdefault(p.stem.casefold(), p)
    if not lookup:
        raise ValueError(f'Image directory is empty: {root}')
    return lookup


def load_split(path: Path, image_lookup: dict[str, Path]) -> tuple[list[Record], dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing split: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.reader(stream, delimiter='\t'))
    if not rows:
        raise ValueError(f'Empty split: {path}')
    # The TwitterDataMABSA test TSV has a four-column header above five-column data.
    first = [x.lower() for x in rows[0]]
    header = any(any(t in x for t in ('label', 'imageid', 'string')) for x in first)
    rows = rows[1:] if header else rows
    data_rows = [row for row in rows if row and any(cell.strip() for cell in row)]
    if not data_rows:
        raise ValueError(f'No data records: {path}')
    width = len(data_rows[0])
    if width not in (4, 5):
        raise ValueError(f'Expected 4/5 TSV data columns: {path} ({width})')
    li, ii, ti, ai = ((1, 2, 3, 4) if width == 5 else (0, 1, 2, 3))
    records = []
    missing = []
    for n, row in enumerate(data_rows, start=2 if header else 1):
        if len(row) != width:
            raise ValueError(f'Unexpected TSV row width at {path}:{n}: {row!r}')
        name = row[ii].strip().replace('\\', '/').split('/')[-1]
        if Path(name).suffix.casefold() not in ('.jpg', '.jpeg', '.png', '.webp'):
            raise ValueError(f'Invalid image name at {path}:{n}: {name!r}')
        value = row[li].strip().lower()
        if value in LABEL_IDS:
            label = LABEL_IDS[value]
        elif value in ('0', '1', '2'):
            label = int(value)
        else:
            raise ValueError(f'Unexpected sentiment label: {path}:{n}: {value!r}')
        aspect = row[ai].strip()
        text = re.sub(r'\$T\$', lambda _: aspect, row[ti].strip(), flags=re.I)
        if not aspect or not text:
            raise ValueError(f'Missing aspect/text at {path}:{n}')
        img = image_lookup.get(name.casefold()) or image_lookup.get(Path(name).stem.casefold())
        if not img:
            missing.append((n, name))
        else:
            records.append(Record(text, aspect, label, img, name))
    if missing:
        raise FileNotFoundError(f'{len(missing)} real images missing for {path}: first five {missing[:5]}. '
                                'Do not drop test data or fabricate images.')
    return records, {'sha256': digest(path), 'rows': len(records),
                     'label_counts': {name: sum(r.label == i for r in records)
                                      for i, name in enumerate(LABEL_NAMES)}}


def overlap_check(parts: dict[str, list[Record]]) -> dict[str, int]:
    signatures = {split: {(r.text.casefold(), r.aspect.casefold(), r.image_id.casefold()) for r in rows}
                  for split, rows in parts.items()}
    out = {}
    for a, b in (('train', 'dev'), ('train', 'test'), ('dev', 'test')):
        out[f'{a}_{b}'] = len(signatures[a] & signatures[b])
    return out


def mask_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(x.dtype).unsqueeze(-1)
    return (x * mask).sum(1) / mask.sum(1).clamp_min(1)


class MultigranularFusion(nn.Module):
    """Fully trainable text projection/attention and conditional image fusion.

    Inputs are encoder token states and ResNet spatial features. The image-tag
    semantic branch uses pretrained ImageNet classifier labels projected into
    the pretrained BERT word embedding space (not AMR knowledge graphs).
    """
    def __init__(self, text_dim: int = 768, visual_dim: int = 512,
                 hidden: int = 192, num_classes: int = 3, dropout: float = 0.15):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, hidden)
        self.text_conv3 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.text_conv5 = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.image_proj = nn.Linear(visual_dim, hidden)
        self.tag_proj = nn.Linear(text_dim, hidden)
        self.spatial_attention = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Sigmoid())
        self.norm = nn.LayerNorm(hidden * 6)
        self.classifier = nn.Sequential(nn.Linear(hidden * 6, hidden), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, token_states: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor, spatial_visual: torch.Tensor | None = None,
                tag_semantics: torch.Tensor | None = None, *, no_image: bool = False,
                no_tags: bool = False) -> torch.Tensor:
        states = self.text_proj(token_states)
        valid = attention_mask.bool()
        segment = (token_type_ids == 1) & valid
        text_valid = (token_type_ids == 0) & valid
        text_global = mask_mean(states, text_valid)
        asp = mask_mean(states, segment)
        if not segment.any(dim=1).all():
            raise ValueError('Aspect pair encoding has no segment-1 tokens')
        conv = states.transpose(1, 2)
        multiscale = 0.5 * (F.gelu(self.text_conv3(conv)) + F.gelu(self.text_conv5(conv)))
        text_local = mask_mean(multiscale.transpose(1, 2), text_valid)
        zeros = torch.zeros_like(asp)
        if no_image or spatial_visual is None:
            visual_global, visual_region, knowledge = zeros, zeros, zeros
        else:
            pixels = self.image_proj(spatial_visual)
            visual_global = pixels.mean(dim=1)
            attended, _ = self.spatial_attention(asp.unsqueeze(1), pixels, pixels, need_weights=False)
            visual_region = attended.squeeze(1)
            visual_gate = self.gate(torch.cat((asp, visual_global), dim=-1))
            visual_global = visual_global * visual_gate
            visual_region = visual_region * visual_gate
            if no_tags or tag_semantics is None:
                knowledge = zeros
            else:
                knowledge = self.tag_proj(tag_semantics)
        features = self.norm(torch.cat((text_global, asp, text_local,
                                        visual_global, visual_region, knowledge), dim=-1))
        return self.classifier(features)


def scores(gold: list[int], pred: list[int]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
    if not gold or len(gold) != len(pred):
        raise ValueError('Gold and prediction arrays must be nonempty and equal in length.')
    return {'accuracy': float(accuracy_score(gold, pred)),
            'macro_f1': float(f1_score(gold, pred, labels=[0, 1, 2], average='macro', zero_division=0)),
            'micro_f1': float(f1_score(gold, pred, labels=[0, 1, 2], average='micro', zero_division=0)),
            'per_class': classification_report(gold, pred, labels=[0, 1, 2],
                                               target_names=LABEL_NAMES, output_dict=True, zero_division=0),
            'confusion_matrix': confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist(),
            'samples': len(gold)}
