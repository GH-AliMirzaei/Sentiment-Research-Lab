"""Offline unit tests for P06. No network, no pretrained weights, no dataset required."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from paperlab.p06_cormult import (CorrelationEvaluator, CorrelationAwareTransformer,
    contrastive_loss, unique_image_indices, validate_feature_object, accuracy_macro_f1)


def tiny_models():
    torch.manual_seed(9)
    evaluator = CorrelationEvaluator(text_dim=8, image_dim=6, hidden=16, embedding_dim=8)
    classifier = CorrelationAwareTransformer(evaluator, text_dim=8, image_dim=6, hidden=16, dropout=0)
    return evaluator, classifier


def test_contrastive_matched_pairs_smaller_loss():
    emb = F.normalize(torch.eye(4), dim=-1)
    same = contrastive_loss(emb, emb)
    shifted = contrastive_loss(emb, emb[torch.tensor([1, 2, 3, 0])])
    assert same < shifted


def test_contrastive_pair_shape_guard():
    with pytest.raises(ValueError):
        contrastive_loss(torch.randn(2, 6), torch.randn(3, 6))
    with pytest.raises(ValueError):
        contrastive_loss(torch.randn(1, 6), torch.randn(1, 6))


def test_one_sample_per_image_for_contrastive():
    images = ['same.jpg', 'same.jpg', 'a.jpg', 'a.jpg', 'b.jpg']
    indices = unique_image_indices(images, 42)
    assert len(indices) == 3
    assert len({images[i] for i in indices}) == 3
    assert indices == unique_image_indices(images, 42)


def test_evaluator_pairing_uses_both_modalities_and_aspect():
    e, _ = tiny_models()
    text, aspect, image = torch.randn(3, 8), torch.randn(3, 8), torch.randn(3, 6)
    a, b = e(text, aspect, image)
    assert a.shape == b.shape == (3, 8)
    assert torch.allclose(a.norm(dim=1), torch.ones(3), atol=1e-5)
    assert not torch.allclose(e.similarity(text, aspect, image),
                              e.similarity(text, aspect + 2., image))


def test_pretraining_gradient_reaches_both_encoders():
    torch.manual_seed(9)
    e = CorrelationEvaluator(text_dim=8, image_dim=6, hidden=16, embedding_dim=8)
    x, y, im = torch.randn(5, 8), torch.randn(5, 8), torch.randn(5, 6)
    a, b = e(x, y, im)
    loss = contrastive_loss(a, b)
    loss.backward()
    assert e.text[0].weight.grad is not None
    assert e.image[0].weight.grad is not None


def test_classifier_logits_and_trainable_fusion():
    e, m = tiny_models()
    m.train()
    x, a, v = torch.randn(5, 8), torch.randn(5, 8), torch.randn(5, 6)
    logits = m(x, a, v)
    assert logits.shape == (5, 3)
    F.cross_entropy(logits, torch.tensor([0, 1, 2, 1, 0])).backward()
    assert m.text[0].weight.grad is not None
    assert m.head[0].weight.grad is not None
    assert e.text[0].weight.grad is None
    assert e.image[0].weight.grad is None
    assert not m.correlation.training


def test_ablation_changes_logits():
    _, m = tiny_models()
    m.eval()
    t, a, im = torch.randn(4, 8), torch.randn(4, 8), torch.randn(4, 6)
    with torch.no_grad():
        clean = m(t, a, im)
        no_image = m(t, a, im, no_image=True)
        no_corr = m(t, a, im, no_correlation=True)
        shuffled = m(t, a, im.flip(0))
    assert not torch.allclose(clean, no_image)
    assert not torch.allclose(clean, shuffled)
    assert not torch.allclose(clean, no_corr)


def test_source_cache_alignment_refuses_wrong_label():
    from collections import namedtuple
    Sample = namedtuple('Sample', 'image_id text aspect label')
    samples = [Sample('1.jpg', 'good food', 'food', 2), Sample('2.jpg', 'bad service', 'service', 0)]
    data = {'text': torch.randn(2, 768), 'aspect': torch.randn(2, 768),
            'vision': torch.randn(2, 512), 'label': torch.tensor([2, 0]),
            'count': 2, 'images': ['1.jpg', '2.jpg'],
            'texts': ['good food', 'bad service'], 'aspects': ['food', 'service']}
    res = validate_feature_object(data, samples, 'train')
    assert res['rows'] == 2 and res['unique_images'] == 2
    data['label'] = torch.tensor([0, 2])
    with pytest.raises(ValueError):
        validate_feature_object(data, samples, 'train')


def test_cache_missing_image_id_refused():
    from collections import namedtuple
    Sample = namedtuple('Sample', 'image_id text aspect label')
    samples = [Sample('1.jpg', 'hi', 'cat', 1)]
    data = {'text': torch.randn(1, 768), 'aspect': torch.randn(1, 768),
            'vision': torch.randn(1, 512), 'label': torch.tensor([1]),
            'count': 1, 'images': ['wrong.jpg'], 'texts': ['hi'], 'aspects': ['cat']}
    with pytest.raises(ValueError):
        validate_feature_object(data, samples, 'train')


def test_metrics_macro_and_class_coverage():
    metrics = accuracy_macro_f1([0, 1, 2, 1], [0, 2, 2, 1])
    assert metrics['accuracy'] == pytest.approx(0.75)
    assert len(metrics['confusion_matrix']) == 3
    assert all(k in metrics['classification_report'] for k in ('negative', 'neutral', 'positive'))
