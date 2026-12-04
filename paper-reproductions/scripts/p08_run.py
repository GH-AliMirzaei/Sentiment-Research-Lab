"""P08 LISA: official processed data, paper-aligned GCN/GAT study (not exact weights)."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def cli():
    p = argparse.ArgumentParser(description='P08 LISA processed-data GCN vs GAT')
    p.add_argument('--mode', choices=('check','prepare','train'), default='check')
    p.add_argument('--source-dir', type=Path, default=ROOT / 'data' / 'raw' / 'p08_lisa_source')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--word2vec-epochs', type=int, default=10)
    p.add_argument('--max-tokens', type=int, default=64)
    p.add_argument('--word-dim', type=int, default=100)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--languages', nargs='+', choices=('en','de','fr'), default=['en','de','fr'])
    p.add_argument('--models', nargs='+', choices=('gcn','gat'), default=['gcn','gat'])
    return p.parse_args()


def imported():
    import numpy as np
    import torch
    import sklearn
    import gensim
    from gensim.models import Word2Vec
    from paperlab import p08_lisa as model
    return np, torch, sklearn, gensim, Word2Vec, model


def python_check():
    import pytest
    import torch
    import gensim
    import sklearn
    print('Python:', sys.version.split()[0], '| torch:', torch.__version__, '| gensim:', gensim.__version__, '| sklearn:', sklearn.__version__)
    print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
    rc = pytest.main(['-q', str(ROOT / 'tests' / 'test_p08_lisa.py')])
    if rc:
        raise SystemExit(rc)
    print('P08 checks passed. No datasets downloaded, no training performed.')


def paths(root: Path, lang: str):
    prefix = '' if lang == 'en' else lang + '_'
    return root / (prefix + 'train.processed'), root / (prefix + 'test.processed')


def source_commit(root: Path):
    try:
        r = subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],capture_output=True,text=True,check=True)
        return r.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown (source directory not a Git checkout)'


def audit_data(args):
    _, _, _, _, _, mod = imported()
    source = args.source_dir.resolve()
    findings = {
        'experiment': 'P08_LISA_PAPER_ALIGNED_5EPOCH_STUDY',
        'paper': 'Zaki et al. (2026), LISA, Complex & Intelligent Systems 12:45',
        'doi': '10.1007/s40747-025-02145-8',
        'official_source': 'https://github.com/mabdelrahem202/LISA',
        'source_commit': source_commit(source),
        'original_data': 'Authors processed train/test records for English, German and French',
        'not_exact_reproduction': True,
        'changes_from_authors': [
            'Fresh train-only per-language Word2Vec rather than authors external pretrained embeddings',
            'Local pure-PyTorch sentence-graph GCN/GAT rather than authors PyTorch Geometric scripts',
            'Stratified validation created only from original training split',
            '5 supervised epochs by default; authors also report 50-200 epochs',
            'Language-specific models only; no cross-lingual alignment or transfer claim',
            'Sentence adjacency between successive token occurrences; no SRL/SENNA or FRED RDF',
        ],
        'languages': {},
    }
    loaded = {}
    for lang in args.languages:
        train_path, test_path = paths(source, lang)
        train = mod.load_processed(train_path, args.max_tokens)
        test = mod.load_processed(test_path, args.max_tokens)
        for label in (0, 1):
            if sum(r.label == label for r in train) < 3:
                raise ValueError(f'Not enough training rows in class {label} for {lang}')
        train_count = Counter(r.label for r in train)
        test_count = Counter(r.label for r in test)
        findings['languages'][lang] = {
            'train_rows': len(train), 'test_rows': len(test),
            'train_label_counts': {'negative': train_count[0], 'positive': train_count[1]},
            'test_label_counts': {'negative': test_count[0], 'positive': test_count[1]},
            'sha256_train': mod.file_sha256(train_path),
            'sha256_test': mod.file_sha256(test_path),
            'train_path': str(train_path), 'test_path': str(test_path),
        }
        loaded[lang] = train, test
    print('=== P08 OFFICIAL DATA AUDIT ===')
    print(json.dumps(findings, indent=2, ensure_ascii=False))
    return findings, loaded


def metrics(true, pred):
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support
    acc = float(accuracy_score(true, pred))
    f1 = float(f1_score(true, pred, average='macro', labels=[0,1], zero_division=0))
    precision, recall, f1_per, support = precision_recall_fscore_support(true, pred, labels=[0,1], zero_division=0)
    return {
        'accuracy': acc,
        'macro_f1': f1,
        'per_class': {key: {'precision': float(precision[i]), 'recall': float(recall[i]), 'f1': float(f1_per[i]), 'support': int(support[i])} for i,key in enumerate(('negative','positive'))},
        'confusion_matrix_true_rows_pred_cols': confusion_matrix(true, pred, labels=[0,1]).tolist(),
    }


def evaluate(model, arrays, device, batch):
    import torch
    model.eval()
    all_true = []
    all_pred = []
    with torch.inference_mode():
        for start in range(0, arrays[0].shape[0], batch):
            x,a,m,y = (t[start:start+batch].to(device) for t in arrays)
            logits = model(x,a,m)
            all_true.extend(y.cpu().tolist())
            all_pred.extend(logits.argmax(-1).cpu().tolist())
    return metrics(all_true, all_pred)


def fit_model(args, lang, model_name, train, val, test, vectors, device, output):
    import torch
    import torch.nn.functional as F
    from sklearn.utils.class_weight import compute_class_weight
    from paperlab import p08_lisa as core
    core.set_seed(args.seed)
    cls = core.GCNModel if model_name == 'gcn' else core.GATModel
    model = cls(in_dim=args.word_dim, hidden=args.hidden, dropout=0.5).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Author source is imbalanced; report standard unweighted cross-entropy for comparability.
    train_t = core.make_arrays(train, vectors, args.max_tokens, args.word_dim)
    val_t = core.make_arrays(val, vectors, args.max_tokens, args.word_dim)
    test_t = core.make_arrays(test, vectors, args.max_tokens, args.word_dim)
    runs = ROOT / 'runs' / 'p08_lisa' / output
    runs.mkdir(parents=True, exist_ok=True)
    checkpoint = runs / f'{lang}_{model_name}_best.pt'
    if checkpoint.exists():
        raise FileExistsError(f'Refusing to overwrite existing P08 checkpoint: {checkpoint}. New experiment requires a fresh output name or archive old run.')
    best_score = -1.0
    best_epoch = None
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        order = torch.randperm(len(train_t[3]), generator=torch.Generator().manual_seed(args.seed + epoch))
        sum_loss = 0.0
        for ids in order.split(args.batch_size):
            x,a,m,y = (t[ids].to(device) for t in train_t)
            opt.zero_grad(set_to_none=True)
            logits = model(x,a,m)
            loss = F.cross_entropy(logits,y)
            loss.backward()
            opt.step()
            sum_loss += float(loss.item()) * len(ids)
        val_score = evaluate(model,val_t,device,args.batch_size)
        entry = {'epoch': epoch, 'train_loss': sum_loss / len(train_t[3]), 'validation_accuracy': val_score['accuracy'], 'validation_macro_f1': val_score['macro_f1']}
        history.append(entry)
        print(json.dumps({'language':lang, 'model':model_name, **entry}))
        if val_score['macro_f1'] > best_score:
            best_score, best_epoch = val_score['macro_f1'], epoch
            torch.save({'model':model.state_dict(), 'epoch':epoch, 'val_macro_f1':best_score,'config':{'lang':lang,'arch':model_name}},checkpoint)
            print('Best validation Macro-F1 checkpoint saved:',checkpoint)
    selected = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(selected['model'])
    final = evaluate(model,test_t,device,args.batch_size)
    print('FINAL ORIGINAL TEST ONCE:',lang,model_name,'epoch',best_epoch, json.dumps({'accuracy':final['accuracy'],'macro_f1':final['macro_f1']}))
    return {'language': lang, 'model':model_name, 'best_epoch':best_epoch, 'history':history, 'test':final,'checkpoint_local_only':str(checkpoint)}


def experiment(args):
    import torch
    from gensim.models import Word2Vec
    from sklearn.model_selection import train_test_split
    from paperlab import p08_lisa as core
    if args.epochs < 1 or args.word2vec_epochs < 1 or args.batch_size < 1:
        raise ValueError('epochs, word2vec_epochs, batch_size must be >= 1')
    if args.max_tokens < 2 or args.word_dim < 8 or args.hidden < 4:
        raise ValueError('max_tokens >=2, word_dim>=8, hidden>=4 required')
    if args.hidden % 4 and 'gat' in args.models:
        raise ValueError('hidden must be divisible by four heads for GAT')
    core.set_seed(args.seed)
    audit, sources = audit_data(args)
    output = f'lisa_{"_".join(args.languages)}_{"_".join(args.models)}_{args.epochs}epochs_seed{args.seed}'
    result_dir = ROOT / 'results' / 'p08_lisa'
    result_dir.mkdir(parents=True, exist_ok=True)
    result_file = result_dir / f'{output}_metrics.json'
    report_file = result_dir / f'{output}_report.md'
    if result_file.exists() or report_file.exists():
        raise FileExistsError('Results already exist; do not silently overwrite: ' + str(result_file))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'P08 LISA PAPER-ALIGNED (not exact) | device={device} | languages={args.languages} | models={args.models} | epochs={args.epochs}')
    runs = {}
    for lang in args.languages:
        source_train, original_test = sources[lang]
        train_idx, val_idx = train_test_split(list(range(len(source_train))),test_size=0.15,random_state=args.seed,stratify=[r.label for r in source_train])
        train = [source_train[i] for i in train_idx]
        val = [source_train[i] for i in val_idx]
        print(f'[{lang}] source train {len(source_train)} -> actual train {len(train)} + held-out val {len(val)} | original test {len(original_test)}')
        # Train Word2Vec only on training records. Validation/test text never fit.
        print(f'[{lang}] training Word2Vec on train split only ({args.word2vec_epochs} epochs)')
        sentences = [list(r.tokens) for r in train]
        w2v = Word2Vec(sentences=sentences,vector_size=args.word_dim,window=5,min_count=1,sg=1,workers=1,seed=args.seed,epochs=args.word2vec_epochs)
        for model_name in args.models:
            runs[f'{lang}_{model_name}'] = fit_model(args,lang,model_name,train,val,original_test,w2v.wv,device,output)
        del w2v
    output_metrics = {
        'experiment': 'P08_LISA_PAPER_ALIGNED_STUDY',
        'official_reproduction': False,
        'paper': audit['paper'],
        'doi': audit['doi'],
        'source_commit': audit['source_commit'],
        'configuration': {'epochs': args.epochs, 'word2vec_epochs':args.word2vec_epochs,'batch_size':args.batch_size,'max_tokens':args.max_tokens, 'word_dim':args.word_dim,'hidden':args.hidden,'lr':args.lr,'seed':args.seed,'languages':args.languages,'models':args.models},
        'audit': audit,
        'runs': runs,
    }
    result_file.write_text(json.dumps(output_metrics,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# P08 LISA — GCN vs GAT, English/German/French','',
           '**Important:** Paper-aligned experimental reimplementation on the authors\' processed data; **NOT** an exact reproduction.',
           'Code and dataset: https://github.com/mabdelrahem202/LISA',
           'Paper DOI: https://doi.org/10.1007/s40747-025-02145-8','',
           f'Source commit: `{audit["source_commit"]}`',
           f'Epochs: {args.epochs}; word2vec epochs: {args.word2vec_epochs}; seed: {args.seed}',
           '', '| Language | Model | Best epoch (Val) | Original Test Accuracy | Original Test Macro-F1 |',
           '|---|---|---:|---:|---:|']
    for key,run in runs.items():
        lines.append(f'| {run["language"]} | {run["model"]} | {run["best_epoch"]} | {run["test"]["accuracy"]:.4f} | {run["test"]["macro_f1"]:.4f} |')
    lines.extend(['','## Differences from official paper',''] + ['- '+s for s in audit['changes_from_authors']])
    lines += ['','## Scope','',
              'Text-only binary sentiment. This is not comparable directly with prior P05-P07 multimodal 3-class gold-aspect Twitter-2015 scores.',
              'Each language has its own Word2Vec and separately trained GNN; results do NOT demonstrate zero-shot cross-lingual transfer.',
              'Source test records were never used for model selection. Local checkpoints and raw data excluded from Git.', '']
    report_file.write_text('\n'.join(lines),encoding='utf-8')
    print('=== P08 FINAL SUMMARY ===')
    for key,v in runs.items():
        print(f'{key}: accuracy={v["test"]["accuracy"]:.4f} | macro_f1={v["test"]["macro_f1"]:.4f} | selected epoch {v["best_epoch"]}')
    print('Saved metrics:', result_file)
    print('Saved report:', report_file)
    print('Checkpoints local only:', ROOT / 'runs' / 'p08_lisa' / output)


def main():
    args=cli()
    if args.mode=='check':
        python_check()
    elif args.mode=='prepare':
        audit_data(args)
        print('P08 prepare passed. Original LISA processed files verified; no training or downloads.')
    else:
        experiment(args)

if __name__=='__main__':
    main()
