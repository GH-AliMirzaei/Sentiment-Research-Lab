"""P08 LISA-inspired reproducible GCN/GAT implementation.

Uses authors' processed EN/DE/FR binary sentiment records, but trains a fresh
Word2Vec model on this run's train subset; not the authors' original weights.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LABELS = {"negative": 0, "positive": 1}


@dataclass(frozen=True)
class Record:
    tokens: tuple[str, ...]
    label: int


def parse_record(line: str, max_tokens: int = 64) -> Record:
    if max_tokens < 1:
        raise ValueError('max_tokens must be positive')
    if '#label#:' not in line:
        raise ValueError('Missing #label#: marker in processed record')
    phrase, label = line.rsplit('#label#:', 1)
    label = label.strip().lower()
    if label not in LABELS:
        raise ValueError(f'Unsupported polarity {label!r}; expected positive/negative')
    tokens = []
    for item in phrase.split():
        if ':' not in item:
            raise ValueError(f'Expected token:frequency, got {item!r}')
        word, value = item.rsplit(':', 1)
        try:
            count = int(value)
        except ValueError as exc:
            raise ValueError(f'Invalid frequency in {item!r}') from exc
        if not word or count < 1:
            raise ValueError(f'Invalid word/frequency in {item!r}')
        if len(tokens) < max_tokens:
            tokens.extend([word] * min(count, max_tokens - len(tokens)))
    if not tokens:
        raise ValueError('Empty text graph')
    return Record(tuple(tokens), LABELS[label])


def load_processed(path: Path, max_tokens: int = 64) -> list[Record]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing ORIGINAL LISA data file: {path}')
    output: list[Record] = []
    with path.open('r', encoding='utf-8-sig') as handle:
        for lineno, raw in enumerate(handle, 1):
            if not raw.strip():
                raise ValueError(f'{path}:{lineno}: blank row; do not silently drop source data')
            try:
                output.append(parse_record(raw, max_tokens=max_tokens))
            except ValueError as exc:
                raise ValueError(f'{path}:{lineno}: {exc}') from exc
    if not output:
        raise ValueError(f'Empty source file: {path}')
    return output


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sentence_adjacency(n: int, max_tokens: int) -> torch.Tensor:
    if n < 1 or n > max_tokens:
        raise ValueError('invalid graph length')
    matrix = torch.zeros(max_tokens, max_tokens, dtype=torch.bool)
    ids = torch.arange(n)
    matrix[ids, ids] = True
    if n > 1:
        left = torch.arange(n-1)
        matrix[left, left+1] = True
        matrix[left+1, left] = True
    return matrix


def make_arrays(records: list[Record], word_vectors, max_tokens: int, dim: int):
    """Build real word-embedding node features + sentence adjacency; no BERT cache."""
    size = len(records)
    features = torch.zeros((size, max_tokens, dim), dtype=torch.float32)
    masks = torch.zeros((size, max_tokens), dtype=torch.bool)
    adj = torch.zeros((size, max_tokens, max_tokens), dtype=torch.bool)
    labels = torch.tensor([r.label for r in records], dtype=torch.long)
    for row, record in enumerate(records):
        n = min(len(record.tokens), max_tokens)
        masks[row, :n] = True
        adj[row] = sentence_adjacency(n, max_tokens)
        for j, token in enumerate(record.tokens[:n]):
            if token in word_vectors:
                features[row, j] = torch.as_tensor(np.asarray(word_vectors[token]).copy(), dtype=torch.float32)
    return features, adj, masks, labels


def normalized_adjacency(adjacency: torch.Tensor) -> torch.Tensor:
    a = adjacency.to(torch.float32)
    degree = a.sum(-1).clamp(min=1.0)
    inv = degree.rsqrt()
    return inv.unsqueeze(-1) * a * inv.unsqueeze(-2)


class GCNModel(nn.Module):
    def __init__(self, in_dim: int = 100, hidden: int = 128, dropout: float = 0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor, a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        norm = normalized_adjacency(a)
        h = F.relu(self.lin1(norm @ x))
        h = self.drop(h)
        h = F.relu(self.lin2(norm @ h))
        h = h * mask.unsqueeze(-1)
        h = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.classifier(h)


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.5):
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError('out_dim must be divisible by heads')
        self.heads = heads
        self.d_head = out_dim // heads
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.src = nn.Parameter(torch.empty(heads, self.d_head))
        self.dst = nn.Parameter(torch.empty(heads, self.d_head))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.src)
        nn.init.xavier_uniform_(self.dst)

    def forward(self, x: torch.Tensor, a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        h = self.proj(x).reshape(b, n, self.heads, self.d_head)
        e_src = (h * self.src).sum(-1).permute(0, 2, 1)
        e_dst = (h * self.dst).sum(-1).permute(0, 2, 1)
        scores = F.leaky_relu(e_src.unsqueeze(-1) + e_dst.unsqueeze(-2), 0.2)
        # Self loops for padded nodes prevent all-negative-infinity softmax rows.
        all_nodes = a | torch.eye(n, device=a.device, dtype=torch.bool).unsqueeze(0)
        scores = scores.masked_fill(~all_nodes.unsqueeze(1), -1e9)
        alpha = self.dropout(torch.softmax(scores, dim=-1))
        value = h.permute(0, 2, 1, 3)
        out = (alpha @ value).permute(0, 2, 1, 3).reshape(b, n, -1)
        return (out + self.bias) * mask.unsqueeze(-1)


class GATModel(nn.Module):
    def __init__(self, in_dim: int = 100, hidden: int = 128, heads: int = 4, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GraphAttentionLayer(in_dim, hidden, heads, dropout)
        self.conv2 = GraphAttentionLayer(hidden, hidden, 1, dropout)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor, a: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.elu(self.conv1(x, a, mask)))
        h = F.elu(self.conv2(h, a, mask))
        h = h * mask.unsqueeze(-1)
        h = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.classifier(h)
