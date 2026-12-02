"""Architecture-inspired SD-GCN baseline, NOT the authors' exact implementation.

Illustrates BERT contextualization, biaffine relation probabilities, multi-channel
GCN message propagation and aspect-aware pooling. Run official authors' repo for
strict numerical reproduction of the SD-GCN paper.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TinyContextEncoder(nn.Module):
    """Offline transformer encoder for the no-download smoke test only."""

    def __init__(self, vocab_size: int, hidden: int = 48, max_length: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.position = nn.Embedding(max_length, hidden)
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=hidden * 2,
                                           dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        self.output_dim = hidden

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        bsz, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0).expand(bsz, length)
        x = self.embedding(input_ids) + self.position(positions)
        return self.transformer(x, src_key_padding_mask=attention_mask == 0)


class HuggingFaceBertEncoder(nn.Module):
    """Real pretrained BERT encoder (downloads weights on first use)."""

    def __init__(self, model_name: str):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError("Install requirements-bert.txt for --encoder bert") from exc
        self.model = AutoModel.from_pretrained(model_name)
        self.output_dim = self.model.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


class BiaffineRelationGraph(nn.Module):
    """Produces relation-conditioned adjacency matrices among valid tokens."""

    def __init__(self, hidden: int, arc_dim: int, channels: int):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(hidden, arc_dim), nn.ReLU())
        self.dep = nn.Sequential(nn.Linear(hidden, arc_dim), nn.ReLU())
        self.U = nn.Parameter(torch.empty(channels, arc_dim, arc_dim))
        self.head_score = nn.Linear(arc_dim, channels, bias=False)
        self.dep_score = nn.Linear(arc_dim, channels, bias=True)
        nn.init.xavier_uniform_(self.U)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        head, dep = self.head(x), self.dep(x)
        bilinear = torch.einsum("bid,rdk,bjk->bijr", head, self.U, dep)
        scores = bilinear + self.head_score(head).unsqueeze(2) + self.dep_score(dep).unsqueeze(1)
        # Relation probabilities follow a softmax over graph relation channels.
        relation_prob = F.softmax(scores, dim=-1).permute(0, 3, 1, 2)
        token_pairs = mask[:, None, :, None].bool() & mask[:, None, None, :].bool()
        graph = relation_prob * token_pairs
        # Ensure nonzero degree for valid tokens and row-normalize neighbor aggregation.
        seq_len = mask.shape[1]
        eye = torch.eye(seq_len, device=x.device).reshape(1, 1, seq_len, seq_len)
        graph = graph + eye * mask[:, None, :, None]
        return graph / graph.sum(dim=-1, keepdim=True).clamp(min=1e-8)


class RelationalGCN(nn.Module):
    def __init__(self, hidden: int, channels: int, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.transforms = nn.ModuleList([nn.ModuleList(
            [nn.Linear(hidden, hidden) for _ in range(channels)]) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, graphs: torch.Tensor, mask: torch.Tensor):
        x = features
        for transforms, norm in zip(self.transforms, self.norms):
            msgs = []
            for channel, projection in enumerate(transforms):
                transformed = projection(x)
                msgs.append(torch.bmm(graphs[:, channel], transformed))
            aggregated = torch.stack(msgs, dim=0).mean(dim=0)
            x = norm(x + self.dropout(F.relu(aggregated)))
            x = x * mask.unsqueeze(-1)
        return x


class SDGCNInspired(nn.Module):
    """BERT (or tiny smoke encoder) -> biaffine graph -> GCN -> aspect pooling."""

    def __init__(self, encoder: nn.Module, channels: int = 3, arc_dim: int = 64,
                 gcn_layers: int = 2, num_labels: int = 3):
        super().__init__()
        self.encoder = encoder
        dim = encoder.output_dim
        self.relations = BiaffineRelationGraph(dim, arc_dim, channels)
        self.gcn = RelationalGCN(dim, channels, gcn_layers)
        self.classifier = nn.Linear(dim, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                aspect_mask: torch.Tensor):
        if (aspect_mask.sum(dim=1) == 0).any():
            raise ValueError("Every example needs at least one aspect token")
        features = self.encoder(input_ids, attention_mask)
        graph = self.relations(features, attention_mask)
        features = self.gcn(features, graph, attention_mask)
        aspect = aspect_mask.unsqueeze(-1).float()
        pooled = (features * aspect).sum(dim=1) / aspect.sum(dim=1).clamp(min=1)
        return self.classifier(pooled)
