"""P09 five-epoch transition-pointer dependency-graph baseline on real CoNLL-U SSA arcs."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
sys.path.insert(0,str(PROJECT/'src'))
from paperlab.p09_ssa import read_conllu,build_vocab,tensorize,collate,TransitionPointer,arc_micro

SOURCE = PROJECT/'data'/'raw'/'p09_ssa_barnes_source'
RESULTS = PROJECT/'results'/'p09_ssapointer'
RUNS = PROJECT/'runs'/'p09_ssapointer'
SEED = 42


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
    return h.hexdigest()


def git_commit(path):
    proc=subprocess.run(['git','-C',str(path),'rev-parse','HEAD'],capture_output=True,text=True)
    if proc.returncode: raise RuntimeError('Dataset source is not a valid Git repository')
    return proc.stdout.strip()


def normalized(s):return re.sub('[^a-z0-9]+','_',str(s).lower()).strip('_')


def identify_split(path):
    s=normalized(path.name)
    if re.search(r'(^|_)(train|training)(_|$)',s):return 'train'
    if re.search(r'(^|_)(dev|development|valid|validation)(_|$)',s):return 'dev'
    if re.search(r'(^|_)(test|testing)(_|$)',s):return 'test'
    return None


def discover_sources(root:Path,dataset:str,encoding:str):
    graph_root=root/'data'/'sent_graphs'
    if not graph_root.exists():
        raise FileNotFoundError(f'Expected preprocessed CoNLL-U directory missing: {graph_root}. Use the Barnes source repo, not P05/P08 data.')
    files=sorted(p for p in graph_root.rglob('*') if p.is_file() and p.suffix.lower() in {'.conllu','.conll','.conllx'})
    if not files:raise FileNotFoundError(f'No graph CoNLL-U files found under: {graph_root}')
    print('Available graph files (first 60):')
    for p in files[:60]:print(' ',p.relative_to(root).as_posix())
    matches=[]
    for p in files:
        rel=normalized(p.relative_to(graph_root).as_posix())
        # Require dataset as an independent token for eu/ca etc; synonyms supported below
        pats={'multib_eu':('eu','multibooked_eu','multib_eu','multibook_eu'),
              'multib_ca':('ca','multibooked_ca','multib_ca','multibook_ca'),
              'norec_fine':('norec','norec_fine'),
              'ds_unis':('ds_unis','darmstadt','dsunis'), 'mpqa':('mpqa',)}
        choices=pats.get(dataset,(dataset,))
        if not any(re.search(r'(^|_)'+re.escape(x)+r'(_|$)',rel) for x in choices):continue
        if identify_split(p) is not None:matches.append(p)
    # Each Barnes dataset contains several related but DISTINCT graph encodings.
    # Match the entire directory component, not an encoding substring; e.g.
    # "head_first" must not select "head_first-inside_label" or "point_to_root".
    requested_dir=normalized(encoding)
    exact=[p for p in matches if requested_dir in
           {normalized(part) for part in p.relative_to(graph_root).parts[:-1]}]
    if not exact:
        by_split={s:[p for p in matches if identify_split(p)==s]
                  for s in ('train','dev','test')}
        ambiguous={s:[str(p.relative_to(root)) for p in ps]
                   for s,ps in by_split.items() if len(ps)>1}
        if ambiguous:
            raise ValueError(f'Ambiguous split files. Requested exact encoding folder {requested_dir!r} not found. Alternatives: {ambiguous}')
        raise FileNotFoundError(f'Exact graph encoding folder {requested_dir!r} not found for dataset={dataset!r} under {graph_root}.')
    matches=exact
    by_split={s:[p for p in matches if identify_split(p)==s] for s in ('train','dev','test')}
    # Strict selection: don't silently choose between alternative graph encodings/file variants
    ambiguous={s:[str(p.relative_to(root)) for p in ps] for s,ps in by_split.items() if len(ps)>1}
    if ambiguous:
        raise ValueError(f'Ambiguous split files. Select a more specific dataset/encoding; no silent choice: {ambiguous}')
    if not by_split['train'] or not by_split['test']:
        raise FileNotFoundError(f'Could not find unique train/test for dataset={dataset} encoding={encoding}. Split matches: {by_split}.')
    return {s:ps[0] if ps else None for s,ps in by_split.items()}


def load_dataset(args):
    paths=discover_sources(SOURCE,args.dataset,args.encoding)
    data={name:read_conllu(p) if p else None for name,p in paths.items()}
    if data['dev'] is None:
        # Deterministic, train-only holdout. Do not use test for epoch selection.
        rng=random.Random(SEED)
        perm=list(range(len(data['train'])));rng.shuffle(perm)
        k=max(1,int(round(.15*len(perm))))
        val_idx=set(perm[:k]);data['dev']=[s for i,s in enumerate(data['train']) if i in val_idx]
        data['train']=[s for i,s in enumerate(data['train']) if i not in val_idx]
        if not data['train']:raise ValueError('Not enough training examples')
        print(f'No official dev found; deterministic train-only holdout created: val={len(data["dev"])}')
    if min(len(data[s]) for s in ('train','dev','test'))<1:raise ValueError('One or more splits empty')
    info={
        'paper':'Fernández-González (2026) Structured sentiment analysis as transition-based dependency graph parsing',
        'doi':'10.1007/s10462-025-11463-9',
        'author_official_code':'https://github.com/danifg/SSAPointer',
        'intermediate_data_source':'https://github.com/jerbarnes/sentiment_graphs',
        'intermediate_source_commit':git_commit(SOURCE),
        'experiment':'P09 independent transition-pointer dependency-arc BASELINE; NOT official SSAPointer',
        'metric_scope':'CoNLL-U dependency labeled/unlabeled arc F1; NOT sentiment graph SF1',
        'dataset':args.dataset,'encoding':args.encoding,
        'splits':{}
    }
    for name,items in data.items():
        p=paths[name]
        info['splits'][name]={
            'sentences':len(items), 'edges':sum(len(s.arcs) for s in items),
            'path':str(p) if p else 'created from training only',
            'sha256':sha256(p) if p else None,
            'max_tokens':max(len(s.forms) for s in items),
        }
    print('=== P09 REAL GRAPH DATA AUDIT ===')
    print(json.dumps(info,indent=2,ensure_ascii=False))
    return data,info


def run_check():
    import pytest
    import sklearn
    print('Python',sys.version.split()[0],'torch',torch.__version__,'CUDA:',torch.cuda.is_available(),
          'GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    cmd=[sys.executable,'-m','pytest','-q',str(PROJECT/'tests'/'test_p09_ssa.py')]
    rc=subprocess.run(cmd).returncode
    if rc: raise SystemExit(rc)
    print('P09 offline tests passed; no source data downloaded and no training executed.')


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def eval_graph(model,examples,labels,device):
    preds=[]
    for item in examples:
        preds.append(model.decode_one(item['ids'],labels,device))
    return arc_micro([i['sentence'] for i in examples],preds)


def train(args):
    data,audit=load_dataset(args)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('CUDA not found; do not silently train on CPU. Use --allow-cpu explicitly.')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    stem=f"{args.dataset.replace('-','_')}_{args.encoding.replace('-','_')}_transitionptr_{args.epochs}epochs_seed{args.seed}"
    out_json=RESULTS/(stem+'_metrics.json');out_md=RESULTS/(stem+'_report.md');run_dir=RUNS/stem
    if any(p.exists() for p in [out_json,out_md]):
        raise FileExistsError('P09 result already exists. Refusing to overwrite previous research results.')
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f'P09 checkpoint folder already exists; refusing overwrite: {run_dir}')
    out_json.parent.mkdir(parents=True,exist_ok=True);run_dir.mkdir(parents=True,exist_ok=True)
    seed_everything(args.seed)
    vocab,label2id=build_vocab(data['train'])
    labels=sorted(label2id,key=label2id.get)
    sets={s:tensorize(data[s],vocab,label2id) for s in data}
    train_loader=DataLoader(sets['train'],batch_size=args.batch_size,shuffle=True,collate_fn=collate,num_workers=0)
    model=TransitionPointer(len(vocab),len(label2id),emb_dim=args.embedding_dim,hidden=args.hidden,dropout=args.dropout).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    best=-1.;best_epoch=0;history=[];start=perf_counter()
    print(f'P09 train: device={device} dataset={args.dataset} epochs={args.epochs} train={len(sets["train"])} dev={len(sets["dev"])} test={len(sets["test"])} vocab={len(vocab)} labels={len(labels)}')
    print('This is a baseline on labeled/unlabeled dependency arcs, not end-to-end graph SF1.')
    for epoch in range(1,args.epochs+1):
        model.train();loss_total=0.;batches=0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            loss,_,_=model.batch_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            loss_total+=float(loss.item());batches+=1
        model.eval();val=eval_graph(model,sets['dev'],labels,device)
        score=val['labeled_arc']['f1']
        item={'epoch':epoch,'train_loss':loss_total/max(1,batches),'validation_labeled_arc_f1':score,
              'validation_unlabeled_arc_f1':val['unlabeled_arc']['f1']}
        print(json.dumps(item));history.append(item)
        if score>best:
            best=score;best_epoch=epoch
            torch.save({'state_dict':model.state_dict(),'vocab':vocab,'labels':labels,'model_args':{
                'embedding_dim':args.embedding_dim,'hidden':args.hidden,'dropout':args.dropout},
                'best_epoch':epoch,'audit':audit},run_dir/'best_model.pt')
            print('Best validation labeled-arc F1 checkpoint saved')
    c=torch.load(run_dir/'best_model.pt',map_location=device,weights_only=False)
    model.load_state_dict(c['state_dict']);model.eval()
    print(f'FINAL TEST ONCE: validation-selected epoch {best_epoch}')
    test_metrics=eval_graph(model,sets['test'],labels,device)
    info={'experiment':'P09 independent transition-pointer dependency arc baseline',
          'not_official_reproduction':True,'not_sentiment_graph_sf1':True,
          'data_audit':audit,'hparams':vars(args),'selected_epoch':best_epoch,
          'validation_history':history,'test':test_metrics,
          'elapsed_seconds':perf_counter()-start,'checkpoints_local_only':str(run_dir)}
    out_json.write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    s=test_metrics
    out_md.write_text('\n'.join([
        '# P09 Transition-Pointer Dependency Graph Baseline',
        '',f'- Paper: Fernández-González (2026), DOI: {audit["doi"]}',
        '- **Not the original SSAPointer model, and not a sentiment graph SF1 reproduction.**',
        f'- Dataset: {args.dataset}; encoding: {args.encoding}; original intermediate CoNLL-U source commit: {audit["intermediate_source_commit"]}',
        f'- Train/dev/test sentences: {len(sets["train"])}/{len(sets["dev"])}/{len(sets["test"])}',
        f'- Epochs: {args.epochs}; validation-selected epoch: {best_epoch}; seed: {args.seed}',
        f'- **Test labeled dependency arc micro-F1**: {s["labeled_arc"]["f1"]:.6f}',
        f'- **Test unlabeled dependency arc micro-F1**: {s["unlabeled_arc"]["f1"]:.6f}',
        '', '## Scientific limitations',
        '- Does not implement the published BiLSTM/co-parent/PoS/lemma/mBERT/beam-search configuration.',
        '- Does not convert decoded dependencies back into full sentiment opinion tuples; **SF1 cannot be reported**.',
        '- Gold dependency structures were already encoded by the 2021 Barnes preprocessing; not original opinion quadruples.',
        '- Exact reproduction must use the original SSAPointer code and its sentiment-graph evaluation.',
        '- The train-derived vocabulary is not fine-tuned with a pretrained LLM.',
        '']),encoding='utf-8')
    print('=== P09 FINAL DEPENDENCY ARC TEST ===')
    print(json.dumps(test_metrics,indent=2))
    print('Metrics:',out_json,'\nReport:',out_md,'\nCheckpoint (LOCAL):',run_dir/'best_model.pt')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['check','prepare','train'],required=True)
    ap.add_argument('--dataset',default='multib_eu',help='Dataset from Barnes CoNLL-U tree: multib_eu/multib_ca/norec_fine/mpqa/ds_unis')
    ap.add_argument('--encoding',choices=['head-first','head-final'],default='head-first')
    ap.add_argument('--epochs',type=int,default=5)
    ap.add_argument('--batch-size',type=int,default=16)
    ap.add_argument('--embedding-dim',type=int,default=96)
    ap.add_argument('--hidden',type=int,default=96)
    ap.add_argument('--dropout',type=float,default=.20)
    ap.add_argument('--lr',type=float,default=.001)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--allow-cpu',action='store_true')
    args=ap.parse_args()
    if args.epochs<1 or args.batch_size<1:ap.error('epochs and batch-size must be positive')
    if args.mode=='check':run_check()
    elif args.mode=='prepare':load_dataset(args);print('P09 prepare successful; no training.')
    else:train(args)

if __name__=='__main__':main()
