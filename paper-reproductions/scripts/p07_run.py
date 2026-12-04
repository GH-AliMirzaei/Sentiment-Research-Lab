"""P07 MGT-inspired 5-epoch text/image transfer on VERIFIED P05 Twitter-2015 feature cache.

Run from paper-reproductions, using repository ROOT .venv Python (CUDA).
No images, models, or other datasets are downloaded; no older experiment is modified.
Original MGT (Mai et al. 2025) is T5 with text/audio/video on CMU-MOSI/MOSEI;
this is an independently built *different* gold-aspect text/image classification baseline.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / 'src'))
from paperlab.p07_mgt import (ParallelGatedMGT, alignment_loss, sha256,
                                verify_cache, calc_metrics)

RUN_ID = 'twitter2015_mgt_parallel_gate_5epochs_seed42'
RAW = HERE / 'data' / 'raw' / 'p05_twitter_mabsa'
CACHE = HERE / 'data' / 'processed' / 'p05_andf'
RUN = HERE / 'runs' / 'p07_mgt' / RUN_ID
RESULT = HERE / 'results' / 'p07_mgt'
SHA = {'train': 'ae0877588f155de80fc8858513e881562795fe644b59c808d31af3ded06f31fd',
       'val': 'cb0321455406ff7d41e191724d8f8b5507695fc6b9e35e117ab006f962a2aebe',
       'test': '60ffbf389c6adf12425af5199821890b17a15e4544a8557a6f5f34051ec62f2a'}


def say(x):
    print(x, flush=True)


def seed_everything(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check():
    import torch
    import transformers
    import torchvision
    say(f'Python {sys.version.split()[0]} | torch {torch.__version__} | '
        f'torchvision {torchvision.__version__} | transformers {transformers.__version__}')
    say(f'CUDA: {torch.cuda.is_available()} | GPU: '
        f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT AVAILABLE"}')
    testing = HERE / '.venv' / 'Scripts' / 'python.exe'
    exe = str(testing) if testing.exists() else sys.executable
    cmd = [exe, '-m', 'pytest', '-q', str(HERE/'tests'/'test_p07_mgt.py')]
    say('Offline tests: ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)
    say('P07 checks passed. No training or downloads started.')


def verified_data(max_length: int, max_missing: int):
    import torch
    from paperlab.p05_andf import index_images, load_tsv, overlap_audit
    if max_missing != 0:
        raise ValueError('P07 requires all images and no exclusions; use --max-missing 0')
    if max_length != 96:
        raise ValueError('P07 expects the existing P05 cached max-length=96')
    image_index = index_images(RAW / 'twitter2015_images')
    features, samples, audits = {}, {}, {}
    for split, filename in [('train','train.tsv'),('val','dev.tsv'),('test','test.tsv')]:
        source = RAW / 'twitter2015' / filename
        if not source.is_file():
            raise FileNotFoundError(f'P05 source not found: {source}')
        digest = sha256(source)
        if digest != SHA[split]:
            raise ValueError(f'{split}: expected SHA256 {SHA[split]}; actual {digest}. '
                 'Do not mix benchmark versions or restore from another dataset.')
        rows, check_info = load_tsv(source, image_index, max_missing=0)
        if check_info['missing_images']:
            raise ValueError(f'{split}: missing original images (no samples may be excluded)')
        path = CACHE / f'twitter2015_{split}_bert_resnet18_mlen96.pt'
        if not path.is_file():
            raise FileNotFoundError(f'Cached real P05 features missing: {path}. '
                                    'Do not re-download models or images automatically.')
        feats = torch.load(path, map_location='cpu', weights_only=True)
        info = verify_cache(feats, rows, split)
        samples[split], features[split] = rows, feats
        audits[split] = {**info, 'tsv_sha256': digest, 'feature_file': str(path),
                          'missing_images': 0}
    duplicates = overlap_audit(samples)
    if any(duplicates.values()):
        raise ValueError(f'Cross-split duplicate sample keys: {duplicates}')
    image_sets = {part:{sample.image_id.casefold() for sample in rows} for part,rows in samples.items()}
    shared_images = {f'{a}_{b}':len(image_sets[a]&image_sets[b]) for a,b in
                     [('train','val'),('train','test'),('val','test')]}
    if any(shared_images.values()):
        raise ValueError(f'Images reused across splits: {shared_images}')
    audit = {'paper': 'Mai, Zeng, Xiong, Hu (2025), Multimodal Gating Transformer',
      'doi': '10.1109/TAFFC.2025.3553149',
      'official_paper_task': 'CMU-MOSI/MOSEI text/audio/video sentiment regression',
      'this_task': 'TRANSFER BASELINE: Twitter-2015 gold-aspect text+image 3-way classification',
      'no_official_reproduction': True,
      'cached_encoders': 'Frozen P05 BERT-base text/aspect CLS and ResNet18 real images',
      'source': 'https://github.com/CopotronicRifat/TwitterDataMABSA',
      'splits': audits, 'cross_split_duplicate_text_aspect_image': duplicates,
      'cross_split_shared_image_ids': shared_images,
      'data_exclusions': 0, 'test_used_for_model_selection': False,
      'downloads': False}
    say('=== P07 DATA & CACHE AUDIT ===')
    say(json.dumps(audit, indent=2, ensure_ascii=False))
    return features, audit


def batches(n, size, shuffle=False, seed=42):
    ids = list(range(n))
    if shuffle:
        random.Random(seed).shuffle(ids)
    for offset in range(0,n,size):
        yield ids[offset:offset+size]


def train_epoch(model, features, optimizer, device, batch_size, alpha, epoch_seed):
    import torch
    from torch.nn import functional as F
    model.train()
    total, aux_total = 0.0, 0.0
    for ix in batches(features['count'], batch_size, shuffle=True, seed=epoch_seed):
        text = features['text'][ix].to(device)
        aspect = features['aspect'][ix].to(device)
        vision = features['vision'][ix].to(device)
        targets = features['label'][ix].to(device)
        logits, lang, image, _, _ = model(text, aspect, vision, return_aux=True)
        classification = F.cross_entropy(logits, targets)
        auxiliary = alignment_loss(model, lang, image, [features['images'][i] for i in ix])
        loss = classification + alpha * auxiliary
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(ix)
        aux_total += auxiliary.item() * len(ix)
    return {'train_total_loss': total/features['count'],
            'train_aux_matching_margin_loss': aux_total/features['count']}


def evaluate(model, features, device, *, mode='clean', seed=42, batch_size=256):
    import torch
    model.eval()
    v = features['vision']
    if mode == 'image_shuffled':
        perm = torch.randperm(features['count'], generator=torch.Generator().manual_seed(seed))
        v = v[perm]
    elif mode == 'vision_feature_mask30':
        generator = torch.Generator().manual_seed(seed)
        v = v * (torch.rand(v.shape, generator=generator) >= 0.30)
    elif mode not in ('clean','no_image','no_gate'):
        raise ValueError(f'Unknown ablation mode: {mode}')
    pred = []
    with torch.inference_mode():
        for ix in batches(features['count'], batch_size):
            outputs = model(features['text'][ix].to(device),features['aspect'][ix].to(device),
                            v[ix].to(device), no_image=(mode == 'no_image'),
                            no_gate=(mode == 'no_gate'))
            pred.extend(outputs.argmax(dim=1).cpu().tolist())
    return calc_metrics(features['label'].tolist(), pred)


def train(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('P07 full run requires CUDA in the repository root .venv')
    if (args.epochs != 5 or args.seed != 42 or args.max_length != 96
        or args.max_missing != 0):
        raise ValueError('Canonical P07 run requires epochs=5, seed=42, max-length=96, max-missing=0')
    if args.batch_size < 2 or not (0 <= args.aux_weight <= 1):
        raise ValueError('Use batch-size >=2 and 0 <= auxiliary weight <=1')
    output_metrics = RESULT / f'{RUN_ID}_metrics.json'
    output_report = RESULT / f'{RUN_ID}_report.md'
    if output_metrics.exists() or output_report.exists():
        raise FileExistsError('P07 final metrics/report already exists; refusing to overwrite Test results')
    feats, audit = verified_data(args.max_length,args.max_missing)
    device = torch.device('cuda')
    seed_everything(args.seed)
    RUN.mkdir(parents=True,exist_ok=True)
    say(f'GPU: {torch.cuda.get_device_name(0)} | epochs=5 | batch={args.batch_size} '
        '| P05 pretrained embeddings cached, no downloads')
    model = ParallelGatedMGT().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    last_path, best_path = RUN/'last.pt',RUN/'best.pt'
    hist, best_macro, start = [], -1.0, 1
    if last_path.exists():
        ck = torch.load(last_path,map_location=device,weights_only=True)
        model.load_state_dict(ck['state'])
        optimizer.load_state_dict(ck['optimizer'])
        hist, best_macro = ck['history'],float(ck['best_macro_f1'])
        start = int(ck['epoch'])+1
        say(f'Resuming training from local checkpoint: epoch {start}')
    for epoch in range(start,6):
        seed_everything(args.seed+epoch)
        training = train_epoch(model,feats['train'],optimizer,device,args.batch_size,
                               args.aux_weight,args.seed+epoch)
        valid = evaluate(model,feats['val'],device)
        item = {'epoch': epoch, **training,
                'validation_accuracy': valid['accuracy'],
                'validation_macro_f1': valid['macro_f1']}
        hist.append(item)
        say(json.dumps(item))
        if valid['macro_f1'] > best_macro:
            best_macro = valid['macro_f1']
            torch.save({'epoch': epoch,'state':model.state_dict(),
                        'validation_macro_f1':best_macro}, best_path)
            say('Best validation Macro-F1 checkpoint saved.')
        torch.save({'epoch':epoch,'state':model.state_dict(),
                    'optimizer':optimizer.state_dict(),
                    'best_macro_f1':best_macro, 'history':hist},last_path)
    if not best_path.is_file():
        raise RuntimeError('Best checkpoint not found; no Test evaluation performed')
    chosen = torch.load(best_path,map_location=device,weights_only=True)
    model.load_state_dict(chosen['state'])
    say(f'FINAL TEST (ONCE): validation-selected epoch {chosen["epoch"]}')
    modes = ('clean','no_image','image_shuffled','no_gate','vision_feature_mask30')
    test = {mode: evaluate(model,feats['test'],device,mode=mode) for mode in modes}
    result = {'experiment':'P07_MGT_INSPIRED_TWITTER2015_TRANSFER',
      'official_reproduction':False,
      'paper':'Mai et al. 2025, Injecting Multimodal Information Into Pre-Trained Language Model for Multimodal Sentiment Analysis',
      'doi':'10.1109/TAFFC.2025.3553149',
      'author_repository':'https://github.com/TmacMai/Multimodal-Gating-Transformer',
      'scientific_caveat':'Original is T5 text/audio/video regression on CMU-MOSI/MOSEI; this is frozen BERT+ResNet18 text/image gold-aspect classification on Twitter-2015.',
      'audit':audit,'architecture':{
        'features':'frozen BERT-base CLS text/aspect + ResNet18 global image vectors from P05',
        'fusion':'text-aspect self-attention + parallel additive visual injection with learned gate',
        'loss':'3-class cross-entropy plus weighted within-batch different-image matching BCE and ranking margin',
        'trained':'projection layers, language transformer, visual gate, additive attention, matching head, classifier',
        'not_included':'pretrained T5 fine-tuning, audio, frame-level visuals, original MGT algorithm'},
      'config': {'epochs':args.epochs,'batch_size':args.batch_size,'seed':args.seed,
        'max_length':args.max_length,'max_missing':args.max_missing,
        'lr':args.lr,'aux_weight':args.aux_weight,'gpu':torch.cuda.get_device_name(0),
        'torch':torch.__version__},
      'history':hist,'best_validation_epoch':int(chosen['epoch']),
      'best_validation_macro_f1':float(chosen['validation_macro_f1']),
      'test_metrics':test,
      'test_protocol':'one held-out Test evaluation after validation checkpoint selection; same weights used for inference ablations',
      'local_weights_only':str(RUN),'completed_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
    RESULT.mkdir(parents=True,exist_ok=True)
    output_metrics.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    report = ['# P07 MGT-inspired Twitter-2015 transfer baseline (5 epochs)','',
      '**Not an exact author reproduction.** Original MGT uses T5 with text/audio/vision on CMU-MOSI/MOSEI.',
      'This baseline uses text+aspect+real-image cached BERT/ResNet18 embeddings on Twitter-2015.','',
      '## Validation model selection',
      f'- Best epoch: {chosen["epoch"]} / 5',
      f'- Validation Macro-F1: {chosen["validation_macro_f1"]:.6f}','',
      '## Test evaluation','| Image condition | Accuracy | Macro-F1 |','|---|---:|---:|']
    for mode, metric in test.items():
        report.append(f'| {mode} | {metric["accuracy"]:.6f} | {metric["macro_f1"]:.6f} |')
    report += ['', '## Methodological constraints',
      '- All 3179/1122/1037 original train/val/test aspect rows retained; no missing images.',
      '- Source TSV SHA256 and ordered feature-cache vectors verified before training.',
      '- Frozen ResNet18 global pooled image vector has NO patch/region granularity.',
      '- Validation selects checkpoint; Test is evaluated once only on that checkpoint.',
      '- No visual ablation is claimed as a separately retrained model.',
      '- The auxiliary alignment loss uses only train batch matched/different-image pairs.',
      '- Small test fluctuations do not establish statistical significance.',
      '- No data downloads, raw media, pretrained backbones or checkpoints are published.', '',
      'Paper DOI: https://doi.org/10.1109/TAFFC.2025.3553149',
      'Authors README: https://github.com/TmacMai/Multimodal-Gating-Transformer','']
    output_report.write_text('\n'.join(report),encoding='utf-8')
    say('=== P07 FINAL TEST METRICS ===')
    say(json.dumps({k:{'accuracy':v['accuracy'],'macro_f1':v['macro_f1']}
                    for k,v in test.items()},indent=2))
    say('Saved metrics: ' + str(output_metrics))
    say('Saved report: ' + str(output_report))
    say('Checkpoints saved LOCAL only: ' + str(RUN))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--mode',choices=('check','prepare','train'),required=True)
    arg.add_argument('--epochs',type=int,default=5)
    arg.add_argument('--batch-size',type=int,default=32)
    arg.add_argument('--max-length',type=int,default=96)
    arg.add_argument('--max-missing',type=int,default=0)
    arg.add_argument('--seed',type=int,default=42)
    arg.add_argument('--lr',type=float,default=7e-4)
    arg.add_argument('--aux-weight',type=float,default=0.10)
    args = arg.parse_args()
    try:
        if args.mode=='check':
            check()
        elif args.mode=='prepare':
            verified_data(args.max_length,args.max_missing)
            say('P07 prepared. P05 cached real text/image features verified. No downloads or training.')
        else:
            train(args)
    except Exception as e:
        say(f'P07 ERROR: {type(e).__name__}: {e}')
        raise SystemExit(1)

if __name__=='__main__':
    main()
