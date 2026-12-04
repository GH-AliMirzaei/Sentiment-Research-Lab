from pathlib import Path
import sys

import pytest
import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
sys.path.insert(0,str(PROJECT/'scripts'))
from paperlab.p09_ssa import Sentence,read_conllu,action_oracle,build_vocab,tensorize,collate,TransitionPointer,arc_micro
from p09_run import identify_split,normalized,discover_sources


def write_sample(path:Path,mode='enhanced'):
    path.parent.mkdir(parents=True,exist_ok=True)
    if mode=='enhanced':
        deps=('0:exp:pos','1:target|0:holder','2:target')
    else: deps=('_','_','_')
    lines=['# sent_id = gold-1']
    words=['Great','food','today']
    for i,(w,d) in enumerate(zip(words,deps),1):
        head=[0,1,2][i-1];lab=['exp:pos','target','target'][i-1]
        lines.append('\t'.join(map(str,[i,w,'_','X','_','_',head,lab,d,'_'])))
    path.write_text('\n'.join(lines)+'\n\n',encoding='utf-8')


def sample():
    return Sentence(('Great','food','today'),((0,1,'exp:pos'),(1,2,'target'),(0,2,'holder'),(2,3,'target')),'gold-1')


def test_parses_multihead_enhanced(tmp_path):
    p=tmp_path/'train.conllu';write_sample(p)
    s=read_conllu(p)[0]
    assert (0,2,'holder') in s.arcs and (1,2,'target') in s.arcs
    assert s.sent_id=='gold-1'


def test_parses_basic_head_if_deps_missing(tmp_path):
    p=tmp_path/'train.conllu';write_sample(p,'basic')
    assert read_conllu(p)[0].arcs==((0,1,'exp:pos'),(1,2,'target'),(2,3,'target'))


def test_rejects_bad_graph_indices(tmp_path):
    p=tmp_path/'train.conllu';write_sample(p)
    p.write_text(p.read_text().replace('0:exp:pos','99:exp:pos'),encoding='utf-8')
    with pytest.raises(ValueError,match='invalid edge'):read_conllu(p)


def test_rejects_empty(tmp_path):
    p=tmp_path/'train.conllu';p.write_text('')
    with pytest.raises(ValueError,match='empty'):read_conllu(p)


def test_rejects_duplicate_arcs(tmp_path):
    p=tmp_path/'train.conllu';write_sample(p)
    p.write_text(p.read_text().replace('0:exp:pos','0:exp:pos|0:exp:pos'),encoding='utf-8')
    with pytest.raises(ValueError,match='duplicate'):read_conllu(p)


def test_oracle_monotonic():
    steps=action_oracle(sample())
    assert [(f,p,h) for f,p,h,l in steps if f==2]==[(2,-1,0),(2,0,1),(2,1,2)]
    assert len(steps)==len(sample().forms)+len(sample().arcs)


def test_oracle_rejects_two_labels_same_edge():
    s=Sentence(('a',),((0,1,'x'),(0,1,'y')))
    with pytest.raises(ValueError,match='Multiple labels'):action_oracle(s)


def test_action_handles_no_edges():
    s=Sentence(('a','b'),())
    assert [h for f,p,h,l in action_oracle(s)]==[1,2]


def test_vocab_is_train_only():
    vocab,labels=build_vocab([sample()])
    assert 'great' in vocab and 'unseen' not in vocab
    assert len(labels)==3


def test_collate_and_forward_backward():
    torch.manual_seed(42)
    sentences=[sample(),Sentence(('food',),((0,1,'exp:neg'),))]
    vocab,labels=build_vocab(sentences)
    x=collate(tensorize(sentences,vocab,labels))
    net=TransitionPointer(len(vocab),len(labels),emb_dim=16,hidden=12,dropout=0.)
    loss,ptr,lab=net.batch_loss(x)
    assert torch.isfinite(loss)
    before=net.embed.weight.detach().clone()
    opt=torch.optim.AdamW(net.parameters(),lr=.01)
    loss.backward();opt.step()
    assert not torch.equal(before,net.embed.weight.detach())


def test_pointer_constraints():
    torch.manual_seed(42)
    net=TransitionPointer(6,3,emb_dim=8,hidden=8)
    enc=net.encode(torch.tensor([[2,3,4,5,0]]),torch.tensor([4]))
    logits=net.pointer_logits(enc,torch.tensor([[2]]),torch.tensor([[1]]),torch.tensor([4]))
    assert logits[0,0,0] < -1e10
    assert logits[0,0,1] < -1e10
    assert logits[0,0,2] > -1e10  # MOVE always possible
    assert logits[0,0,4] < -1e10


def test_decode_never_self_attaches():
    vocab,labels=build_vocab([sample()])
    net=TransitionPointer(len(vocab),len(labels),emb_dim=16,hidden=12)
    out=net.decode_one(tensorize([sample()],vocab,labels)[0]['ids'],sorted(labels,key=labels.get),torch.device('cpu'))
    assert all(h!=d for h,d,l in out)


def test_arc_metrics_micro():
    s=sample()
    same=[s.arcs]
    m=arc_micro([s],same)
    assert m['labeled_arc']['f1']==1.
    assert m['unlabeled_arc']['f1']==1.
    assert 'NOT Sentiment Graph' in m['metric_warning']


def test_arc_metrics_wrong_label():
    s=sample()
    p=[tuple((h,d,'nope') for h,d,l in s.arcs)]
    m=arc_micro([s],p)
    assert m['labeled_arc']['f1']==0.
    assert m['unlabeled_arc']['f1']==1.


def test_identify_split_names():
    assert identify_split(Path('multib_eu_train.conllu'))=='train'
    assert identify_split(Path('multib_eu_dev.conllu'))=='dev'
    assert identify_split(Path('multib_eu_test.conllu'))=='test'
    assert identify_split(Path('notes.conllu')) is None


def test_find_split_files(tmp_path):
    root=tmp_path/'repo'
    for split in ('train','dev','test'):
        write_sample(root/'data'/'sent_graphs'/'head_first'/'eu'/f'{split}.conllu')
        write_sample(root/'data'/'sent_graphs'/'head_final'/'eu'/f'{split}.conllu')
    found=discover_sources(root,'multib_eu','head-first')
    assert 'head_first' in str(found['train'])


def test_reject_ambiguous_duplicate_split(tmp_path):
    root=tmp_path/'repo'
    for split in ('train','test'):
        write_sample(root/'data'/'sent_graphs'/'eu'/f'{split}.conllu')
    write_sample(root/'data'/'sent_graphs'/'eu'/'other_train.conllu')
    with pytest.raises(ValueError,match='Ambiguous'):discover_sources(root,'multib_eu','head-first')


def test_missing_data_reports_real_path(tmp_path):
    with pytest.raises(FileNotFoundError,match='CoNLL-U'):discover_sources(tmp_path,'multib_eu','head-first')


def test_exact_encoding_directory_over_variants(tmp_path):
    root=tmp_path/'repo'
    base=root/'data'/'sent_graphs'/'eu'
    for mode in ('head_first','head_first-inside_label','head_first-inside_label-dep_edges',
                 'head_final','point_to_root','point-to-root'):
        for split in ('train','dev','test'):
            write_sample(base/mode/f'{split}.conllu')
    found=discover_sources(root,'multib_eu','head-first')
    assert {p.parent.name for p in found.values()} == {'head_first'}
    assert {p.name for p in found.values()} == {'train.conllu','dev.conllu','test.conllu'}
    found_final=discover_sources(root,'multib_eu','head-final')
    assert {p.parent.name for p in found_final.values()} == {'head_final'}


def test_missing_exact_encoding_not_silently_substituted(tmp_path):
    root=tmp_path/'repo'
    base=root/'data'/'sent_graphs'/'eu'/'head_first-inside_label'
    for split in ('train','dev','test'):
        write_sample(base/f'{split}.conllu')
    with pytest.raises(FileNotFoundError,match='Exact graph encoding'):
        discover_sources(root,'multib_eu','head-first')


def test_duplicates_inside_exact_directory_still_rejected(tmp_path):
    root=tmp_path/'repo'
    base=root/'data'/'sent_graphs'/'eu'/'head_first'
    for split in ('train','dev','test'):
        write_sample(base/f'{split}.conllu')
    write_sample(base/'other_train.conllu')
    with pytest.raises(ValueError,match='Ambiguous'):
        discover_sources(root,'multib_eu','head-first')
