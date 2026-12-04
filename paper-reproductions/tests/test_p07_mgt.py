"""Offline P07 tests: no network, no TwitterData, no pretrained weight download."""
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from paperlab.p07_mgt import (ParallelGatedMGT, alignment_loss,
             negative_pair_indices, verify_cache, calc_metrics)


def inputs(n=5):
    g=torch.Generator().manual_seed(123)
    return (torch.randn(n,768,generator=g),torch.randn(n,768,generator=g),
            torch.randn(n,512,generator=g))


def tiny_model():
    return ParallelGatedMGT(hidden=32,dropout=0.0)


def test_output_shape_and_finite():
    m=tiny_model().eval()
    out=m(*inputs(3))
    assert out.shape==(3,3) and torch.isfinite(out).all()


def test_model_rejects_input_batch_mismatch():
    m=tiny_model()
    a,b,c=inputs(3)
    with pytest.raises(ValueError,match='matched batch'):
        m(a,b,c[:2])


def test_additive_attention_allocation_sums_to_one():
    m=tiny_model().eval()
    *_, gate, allocation=m(*inputs(4),return_aux=True)
    assert gate.shape==(4,2,32)
    assert allocation.shape==(4,2,1)
    torch.testing.assert_close(allocation.sum(1),torch.ones(4,1))
    assert torch.all((gate>=0)&(gate<=1))


def test_exact_text_only_ignores_vision():
    m=tiny_model().eval()
    t,a,v=inputs(4)
    with torch.no_grad():
        first=m(t,a,v,no_image=True)
        second=m(t,a,torch.randn_like(v)*900,no_image=True)
    torch.testing.assert_close(first,second)


def test_visual_injection_changes_logits_when_image_changes():
    m=tiny_model().eval()
    t,a,v=inputs(4)
    with torch.no_grad():
        x=m(t,a,v); y=m(t,a,torch.flip(v,(0,)))
    assert not torch.allclose(x,y)


def test_no_gate_ablation_supported():
    m=tiny_model().eval()
    t,a,v=inputs(3)
    with torch.no_grad():
        x=m(t,a,v);y=m(t,a,v,no_gate=True)
    assert x.shape==y.shape
    assert not torch.allclose(x,y)


def test_negative_pairs_exclude_same_image_ids():
    ids=['one.jpg','one.jpg','two.jpg','three.jpg','two.jpg']
    indices, valid=negative_pair_indices(ids)
    assert all(valid)
    assert all(ids[i].lower()!=ids[j].lower() for i,j in enumerate(indices))


def test_duplicate_image_batch_disables_invalid_negatives():
    inds,valid=negative_pair_indices(['a','A','a'])
    assert not any(valid)
    m=tiny_model()
    t,a,v=inputs(3)
    _,text,img,_,_=m(t,a,v,return_aux=True)
    loss=alignment_loss(m,text,img,['a','A','a'])
    assert loss.item()==0 and loss.requires_grad


def test_matching_and_margin_loss_has_gradient():
    m=tiny_model()
    t,a,v=inputs(5)
    logits,text,img,_,_=m(t,a,v,return_aux=True)
    loss=torch.nn.functional.cross_entropy(logits,torch.tensor([0,1,2,0,1]))
    loss+=0.1*alignment_loss(m,text,img,['a','b','a','c','d'])
    assert torch.isfinite(loss)
    loss.backward()
    assert m.gate.weight.grad is not None and m.gate.weight.grad.abs().sum()>0
    assert m.match_head[0].weight.grad is not None


@dataclass
class FakeSample:
    text: str
    aspect: str
    image_id: str
    label: int


def fake_cache():
    samples=[FakeSample('a','a','f1.jpg',0),FakeSample('b','b','f2.jpg',2)]
    obj={'count':2,'text':torch.zeros(2,768),'aspect':torch.zeros(2,768),
         'vision':torch.zeros(2,512),'label':torch.tensor([0,2]),
         'images':[s.image_id for s in samples],
         'texts':[s.text for s in samples],
         'aspects':[s.aspect for s in samples]}
    return samples,obj


def test_verified_cache_matching():
    samples,obj=fake_cache()
    assert verify_cache(obj,samples,'val')['rows']==2
    assert verify_cache(obj,samples,'val')['class_count']['positive']==1


def test_cache_rejects_modified_row_order_or_label():
    samples,obj=fake_cache()
    obj['texts']=list(reversed(obj['texts']))
    with pytest.raises(ValueError,match='cache order'):
        verify_cache(obj,samples,'train')


def test_cache_rejects_nan_and_incorrect_shape():
    samples,obj=fake_cache()
    obj['vision'][0,0]=float('nan')
    with pytest.raises(ValueError,match='non-finite'):
        verify_cache(obj,samples,'test')
    obj['vision']=torch.zeros(2,511)
    with pytest.raises(ValueError,match='dimensions'):
        verify_cache(obj,samples,'test')


def test_metrics_three_classes():
    d=calc_metrics([0,1,2,1],[0,0,2,1])
    assert d['count']==4 and d['accuracy']==0.75
    assert d['macro_f1']<=1 and len(d['confusion_matrix'])==3
