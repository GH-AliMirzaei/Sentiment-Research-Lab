import torch
import pytest

from src.paperlab.sdgcn import BiaffineRelationGraph, SDGCNInspired, TinyContextEncoder
from src.paperlab.datasets import AspectsDataset, Example, make_vocab


def test_graph_mask_and_normalization():
    graph = BiaffineRelationGraph(16, 8, 3)
    features = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.float32)
    adjacency = graph(features, mask)
    assert adjacency.shape == (2, 3, 5, 5)
    assert torch.all(adjacency[:, :, :, 4] == 0)
    assert torch.allclose(adjacency[0, :, :3].sum(dim=-1), torch.ones(3, 3), atol=1e-5)


def test_training_backward():
    model = SDGCNInspired(TinyContextEncoder(vocab_size=32, hidden=48, max_length=12))
    ids = torch.randint(2, 32, (3, 12))
    mask = torch.ones(3, 12)
    aspect = torch.zeros(3, 12)
    aspect[:, 2:4] = 1
    logits = model(ids, mask, aspect)
    assert logits.shape == (3, 3)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2]))
    loss.backward()
    assert model.relations.U.grad is not None
    assert torch.isfinite(model.relations.U.grad).all()


def test_simple_aspect_spans():
    samples = [Example("Food was good but service was bad.", "service", 0)]
    vocab = make_vocab(samples)
    ds = AspectsDataset(samples, mode="simple", max_length=18, vocab=vocab)
    item = ds[0]
    assert item["aspect_mask"].sum().item() == 1
    assert item["labels"].item() == 0


def test_missing_aspect_rejected():
    samples = [Example("Food was good.", "service", 2)]
    vocab = make_vocab(samples)
    with pytest.raises(ValueError, match="Aspect truncated or not tokenized"):
        AspectsDataset(samples, mode="simple", max_length=8, vocab=vocab)[0]
