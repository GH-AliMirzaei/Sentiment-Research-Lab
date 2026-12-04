import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from paperlab.p08_lisa import (parse_record, load_processed, sentence_adjacency,
    normalized_adjacency, make_arrays, GCNModel, GATModel, GraphAttentionLayer)

class FakeVectors(dict):
    pass


def test_original_record_format():
    r = parse_record('excellent:2 service:1 #label#:positive')
    assert r.tokens == ('excellent','excellent','service') and r.label == 1


def test_negative_and_word_colon():
    r = parse_record('http://abc:1 bad:2 #label#:negative')
    assert r.tokens == ('http://abc','bad','bad') and r.label == 0


def test_truncation_keeps_labels():
    r = parse_record('great:999 poor:1 #label#:positive', max_tokens=5)
    assert len(r.tokens) == 5 and r.label == 1

@pytest.mark.parametrize('line',[ 'wonderful:1 #label#:neutral', 'foo:0 #label#:negative', 'foo:bad #label#:positive', 'foo:1', 'foo:1 #label#:'])
def test_invalid_records_fail_loudly(line):
    with pytest.raises(ValueError): parse_record(line)


def test_load_file_preserves_all_rows_and_rejects_blanks(tmp_path):
    p=tmp_path/'train.processed'
    p.write_text('nice:1 #label#:positive\nbad:2 #label#:negative\n',encoding='utf-8')
    assert [r.label for r in load_processed(p)] == [1,0]
    p.write_text('nice:1 #label#:positive\n\nbad:2 #label#:negative',encoding='utf-8')
    with pytest.raises(ValueError,match='blank'): load_processed(p)


def test_graph_edges_and_padding():
    a=sentence_adjacency(3,5)
    assert a[0,1] and a[1,0] and a[1,2] and a[2,1]
    assert a[0,0] and not a[3,3] and not a[0,2]


def test_normalized_adjacency_finite_with_padding():
    a=sentence_adjacency(2,4).unsqueeze(0)
    out=normalized_adjacency(a)
    assert torch.isfinite(out).all() and out.shape==(1,4,4)


def sample_arrays():
    records=[parse_record('hello:1 world:2 #label#:positive'),parse_record('bad:1 world:1 #label#:negative')]
    vec=FakeVectors({'hello':np.full(12,0.5,dtype=np.float32),'world':np.full(12,-0.2,dtype=np.float32),'bad':np.full(12,0.1,dtype=np.float32)})
    return make_arrays(records,vec,6,12)


def test_features_are_real_vectors_not_dummy_values():
    x,a,m,y=sample_arrays()
    assert x.shape==(2,6,12) and torch.isclose(x[0,0,0],torch.tensor(0.5))
    assert y.tolist()==[1,0]
    assert a[0,0,1] and not m[0,5] and not torch.any(x[:,5,:])

@pytest.mark.parametrize('cls',[GCNModel,GATModel])
def test_model_forward_backward_on_graph(cls):
    x,a,m,y=sample_arrays()
    net=cls(in_dim=12,hidden=16,dropout=0.0)
    logits=net(x,a,m)
    assert logits.shape==(2,2) and torch.isfinite(logits).all()
    loss=torch.nn.functional.cross_entropy(logits,y)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.parameters())


def test_gat_requires_valid_heads():
    with pytest.raises(ValueError): GraphAttentionLayer(12,17,4)


def test_one_optimizer_step_changes_parameters():
    x,a,m,y=sample_arrays()
    model=GCNModel(in_dim=12,hidden=16,dropout=0)
    opt=torch.optim.Adam(model.parameters(),lr=0.01)
    before=model.lin1.weight.detach().clone()
    loss=torch.nn.functional.cross_entropy(model(x,a,m),y)
    loss.backward(); opt.step()
    assert not torch.equal(before,model.lin1.weight)


def test_explicit_source_file_names():
    from p08_run import paths
    assert paths(Path('source'),'en')[0]==Path('source/train.processed')
    assert paths(Path('source'),'de')[1]==Path('source/de_test.processed')
    assert paths(Path('source'),'fr')[0]==Path('source/fr_train.processed')
