"""P05: transparent ANDF-inspired frozen-encoder multimodal MASC baseline.

NOT the Yang et al. (2026) author's full ANDF implementation.
"""
from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image

LABELS = {0: 'negative', 1: 'neutral', 2: 'positive'}


@dataclass(frozen=True)
class Example:
    text: str
    aspect: str
    label: int
    image: Path
    image_id: str
    row_id: str


def _norm_header(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', s.lower().lstrip('\ufeff'))


def _find_header(headers: list[str], candidates: tuple[str, ...], *, forbidden: tuple[str, ...] = ()) -> int | None:
    forms = [_norm_header(x) for x in headers]
    for c in candidates:
        if _norm_header(c) in forms:
            return forms.index(_norm_header(c))
    for i, col in enumerate(forms):
        if any(x in col for x in candidates) and not any(x in col for x in forbidden):
            return i
    return None


def index_images(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f'Image directory missing: {folder}')
    images = {}
    for p in folder.rglob('*'):
        if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
            images.setdefault(p.name.lower(), p)
            images.setdefault(p.stem.lower(), p)
    if not images:
        raise ValueError(f'No image files found in {folder}. Real images are required for multimodal training.')
    return images


def _get_image(name: str, image_index: dict[str, Path]) -> Path | None:
    name = str(name).strip().strip('"').strip("'").replace('\\', '/')
    return image_index.get(Path(name).name.lower()) or image_index.get(Path(name).stem.lower())


def load_tsv(path: Path, image_index: dict[str, Path], *, max_missing: int = 0) -> tuple[list[Example], dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Dataset split missing: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    if not rows:
        raise ValueError(f'Empty dataset file: {path}')
    first = rows[0]
    # TwitterDataMABSA's TEST header is malformed: it has four cells
    # (index, "#1 ImageID", "#2 String", "#2 String") while its DATA
    # rows have five (index, label, image filename, text, aspect).
    # Train/dev headers also repeat "#3 String". Infer positions from
    # the actual data-row shape rather than those misleading headers.
    has_header = any(_norm_header(x).startswith(('index', '1label', '2imageid', '1imageid'))
                     for x in first)
    if has_header:
        rows = rows[1:]
    first_data = next((r for r in rows if r and any(x.strip() for x in r)), None)
    if first_data is None:
        raise ValueError(f'No data rows in {path}')
    if len(first_data) == 5:
        label_col, image_col, text_col, aspect_col = 1, 2, 3, 4
    elif len(first_data) == 4:
        label_col, image_col, text_col, aspect_col = 0, 1, 2, 3
    else:
        raise ValueError(f'Unexpected TSV data-column count in {path}: {first_data!r}')
    if Path(first_data[image_col].strip()).suffix.lower() not in ('.jpg', '.jpeg', '.png', '.webp'):
        raise ValueError(f'Image ID column does not contain a filename in {path}: {first_data!r}')
    result = []
    missing = []
    raw_count = 0
    for line_no, row in enumerate(rows, 2 if has_header else 1):
        if not row or not any(x.strip() for x in row):
            continue
        raw_count += 1
        if len(row) != len(first_data):
            raise ValueError(f'TSV column mismatch at {path}:{line_no}: {row!r}')
        value = row[label_col].strip().lower()
        mapping = {'negative': 0, 'neutral': 1, 'positive': 2, 'neg': 0, 'neu': 1, 'pos': 2}
        if value in mapping:
            label = mapping[value]
        elif value in ('0', '1', '2'):
            label = int(value)
        else:
            raise ValueError(f'Unsupported sentiment label at {path}:{line_no}: {value!r}')
        aspect = row[aspect_col].strip()
        text = row[text_col].strip()
        img_id = row[image_col].strip()
        if not aspect or not text:
            raise ValueError(f'Missing text or aspect at {path}:{line_no}')
        text = re.sub(r'\$T\$', lambda _: aspect, text, flags=re.IGNORECASE)
        image_path = _get_image(img_id, image_index)
        if image_path is None:
            missing.append((line_no, img_id))
            continue
        result.append(Example(text, aspect, label, image_path, img_id, f'{path.stem}:{line_no}'))
    if missing and len(missing) > max_missing:
        sample = missing[:5]
        raise FileNotFoundError(f'{len(missing)}/{raw_count} missing real images in {path}; examples: {sample}. '
                                'Do not treat missing images as multimodal evidence. Check image folder or use --max-missing N and report exclusions.')
    if not result:
        raise ValueError(f'No usable multimodal examples in {path}')
    return result, {'source_rows': raw_count, 'retained': len(result), 'missing_images': len(missing),
                    'missing_examples_first_5': missing[:5], 'label_counts': {LABELS[i]: sum(x.label == i for x in result) for i in range(3)}}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def overlap_audit(parts: dict[str, list[Example]]) -> dict[str, int]:
    # Compare text, aspect AND image ID (the benchmark is aspect-level and reuses tweets/images internally).
    signatures = {k: {(re.sub(r'\s+', ' ', x.text).strip().casefold(), x.aspect.casefold(), x.image_id.casefold()) for x in vs}
                  for k, vs in parts.items()}
    return {f'{a}_{b}': len(signatures[a] & signatures[b])
            for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}


class GatedFusion(nn.Module):
    def __init__(self, text_dim: int = 768, image_dim: int = 512, hidden: int = 192, dropout: float = 0.2):
        super().__init__()
        self.text = nn.Sequential(nn.Linear(text_dim, hidden), nn.LayerNorm(hidden))
        self.aspect = nn.Sequential(nn.Linear(text_dim, hidden), nn.LayerNorm(hidden))
        self.vision = nn.Sequential(nn.Linear(image_dim, hidden), nn.LayerNorm(hidden))
        self.gate = nn.Linear(hidden * 3, hidden)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=hidden * 2,
                                       dropout=dropout, batch_first=True, norm_first=False), num_layers=1)
        self.predict = nn.Sequential(nn.Linear(hidden * 4, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, text: torch.Tensor, aspect: torch.Tensor, vision: torch.Tensor,
                *, no_image: bool = False) -> torch.Tensor:
        t = self.text(text)
        a = self.aspect(aspect)
        v = self.vision(vision)
        gate = torch.sigmoid(self.gate(torch.cat((t, a, v), dim=-1)))
        v = gate * v
        if no_image:
            v = torch.zeros_like(v)
        tokens = self.encoder(torch.stack((a, t, v), dim=1))
        fused = torch.cat((tokens[:, 0], tokens[:, 1], tokens[:, 2], tokens[:, 0] * tokens[:, 2]), dim=-1)
        return self.predict(fused)


def compute_scores(gold: list[int], predicted: list[int]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
    return {
        'accuracy': float(accuracy_score(gold, predicted)),
        'macro_f1': float(f1_score(gold, predicted, labels=[0, 1, 2], average='macro', zero_division=0)),
        'per_class': classification_report(gold, predicted, labels=[0, 1, 2],
                                           target_names=[LABELS[i] for i in range(3)], output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(gold, predicted, labels=[0, 1, 2]).tolist(),
        'samples': len(gold)
    }


def open_image(path: Path, transform) -> torch.Tensor:
    with Image.open(path) as im:
        return transform(im.convert('RGB'))
