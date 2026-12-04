"""P06 CorMulT-inspired two-stage transfer on real P05 Twitter-2015 cached features.

Run from paper-reproductions using repository ROOT GPU Python .venv. No network needed.
P06 IS NOT ORIGINAL CorMulT: original is audio+visual+language on CMU-MOSEI.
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
from paperlab.p06_cormult import (CorrelationEvaluator, CorrelationAwareTransformer,
    contrastive_loss, unique_image_indices, validate_feature_object, accuracy_macro_f1, sha256)

RUN_ID = 'twitter2015_cormult_transfer_5pre5ft_seed42'
RAW = HERE / 'data' / 'raw' / 'p05_twitter_mabsa'
CACHED = HERE / 'data' / 'processed' / 'p05_andf'
MODEL_RUN = HERE / 'runs' / 'p06_cormult' / RUN_ID
OUT = HERE / 'results' / 'p06_cormult'
SHA = {'train': 'ae0877588f155de80fc8858513e881562795fe644b59c808d31af3ded06f31fd',
       'val': 'cb0321455406ff7d41e191724d8f8b5507695fc6b9e35e117ab006f962a2aebe',
       'test': '60ffbf389c6adf12425af5199821890b17a15e4544a8557a6f5f34051ec62f2a'}


def status(message):
    print(message, flush=True)


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check():
    import torch
    import torchvision
    import transformers
    print(f'Python {sys.version.split()[0]} | torch {torch.__version__} | '
          f'torchvision {torchvision.__version__} | transformers {transformers.__version__}')
    print(f'CUDA: {torch.cuda.is_available()} | GPU: '
          f'{torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE"}')
    test_python = HERE / '.venv' / 'Scripts' / 'python.exe'
    interpreter = str(test_python) if test_python.is_file() else sys.executable
    cmd = [interpreter, '-m', 'pytest', '-q', str(HERE / 'tests' / 'test_p06_cormult.py')]
    status('Offline tests (no downloads): ' + ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)
    status('P06 checks passed. No training or model download started.')


def load_verified(max_length: int, max_missing: int):
    import torch
    from paperlab.p05_andf import index_images, load_tsv, overlap_audit
    if max_missing != 0:
        raise ValueError('P06 comparison requires no exclusions: use --max-missing 0')
    image_path = RAW / 'twitter2015_images'
    image_index = index_images(image_path)
    all_samples, all_feats, audit = {}, {}, {}
    for split, basename in [('train', 'train.tsv'), ('val', 'dev.tsv'), ('test', 'test.tsv')]:
        source = RAW / 'twitter2015' / basename
        if not source.is_file():
            raise FileNotFoundError(f'P05 TSV missing: {source}')
        digest = sha256(source)
        if digest != SHA[split]:
            raise ValueError(f'{split}: TSV SHA-256 mismatch; no training allowed. Got {digest}')
        samples, source_audit = load_tsv(source, image_index, max_missing=0)
        cache = CACHED / f'twitter2015_{split}_bert_resnet18_mlen{max_length}.pt'
        if not cache.is_file():
            raise FileNotFoundError(f'P05 verified embedding cache missing: {cache}. '
                'Do not download images again; first locate existing P05 processed feature files.')
        feats = torch.load(cache, map_location='cpu', weights_only=True)
        stats = validate_feature_object(feats, samples, split)
        if source_audit['missing_images']:
            raise ValueError(f'{split}: unexpected missing image')
        all_samples[split] = samples
        all_feats[split] = feats
        audit[split] = {**stats, 'tsv_sha256': digest, 'cache_path': str(cache),
                        'dropped': 0}
    overlap = overlap_audit(all_samples)
    image_sets = {key: {sample.image_id.casefold() for sample in rows}
                  for key, rows in all_samples.items()}
    shared_images = {f'{a}_{b}': len(image_sets[a] & image_sets[b])
                     for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
    if any(overlap.values()):
        raise ValueError(f'Cross-split duplicate text+aspect+image keys: {overlap}')
    report = {'paper': 'Li, Zhu, Li (2025), CorMulT, IEEE TAFFC 16(3)',
      'source_paper_doi': '10.1109/TAFFC.2025.3559866',
      'original': 'audio+video+text, CMU-MOSEI, two-stage semi-supervised correlation learning',
      'this_experiment': 'TRANSFER BASELINE, NOT original reproduction: gold-aspect Twitter-2015 text+image',
      'dataset_source': 'https://github.com/CopotronicRifat/TwitterDataMABSA',
      'feature_source': 'P05 audited frozen BERT-base CLS(text/aspect) + ResNet18 real-image vectors',
      'split_policy': 'original train/dev/test retained, no missing images or exclusions',
      'duplicate_policy': 'one unique image per stage1 contrastive epoch; all aspect rows in stage2',
      'splits': audit, 'text_aspect_image_overlap': overlap,
      'shared_image_ids_across_splits': shared_images,
      'zero_test_for_selection': True,
      'no_extra_downloads': True}
    status('=== P06 DATA & CACHE AUDIT ===')
    status(json.dumps(report, indent=2, ensure_ascii=False))
    return all_feats, report


def batch_iter(indices, batch_size):
    for i in range(0, len(indices), batch_size):
        piece = indices[i:i + batch_size]
        if piece:
            yield piece


def move_batch(feats, ids, device):
    return (feats['text'][ids].to(device), feats['aspect'][ids].to(device),
            feats['vision'][ids].to(device))


def pretrain_epoch(model, feats, device, batch_size, epoch_seed, lr_optimizer=None):
    import torch
    chosen = unique_image_indices(feats['images'], epoch_seed)
    if lr_optimizer is None:
        model.eval()
    else:
        model.train()
        random.Random(epoch_seed + 123).shuffle(chosen)
    sums, count = 0., 0
    for ids in batch_iter(chosen, batch_size):
        if len(ids) < 2:
            continue
        text, aspect, image = move_batch(feats, ids, device)
        with torch.set_grad_enabled(lr_optimizer is not None):
            a, b = model(text, aspect, image)
            loss = contrastive_loss(a, b)
            if lr_optimizer is not None:
                lr_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                lr_optimizer.step()
        sums += loss.item() * len(ids)
        count += len(ids)
    if count == 0:
        raise ValueError('Too few distinct images for contrastive learning')
    return sums / count, len(chosen)


def fit_epoch(model, feats, device, batch_size, epoch_seed, optimizer=None):
    import torch
    from torch.nn import functional as F
    ids = list(range(feats['count']))
    if optimizer is None:
        model.eval()
    else:
        model.train()
        random.Random(epoch_seed).shuffle(ids)
    sums, count = 0., 0
    for ix in batch_iter(ids, batch_size):
        text, aspect, image = move_batch(feats, ix, device)
        target = feats['label'][ix].to(device)
        with torch.set_grad_enabled(optimizer is not None):
            scores = model(text, aspect, image)
            loss = F.cross_entropy(scores, target)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.)
                optimizer.step()
        sums += loss.item() * len(ix)
        count += len(ix)
    return sums / count


def evaluate(model, feats, device, mode='clean', seed=42, batch_size=256):
    import torch
    model.eval()
    image_features = feats['vision']
    generator = torch.Generator().manual_seed(seed)
    if mode == 'image_shuffled':
        image_features = image_features[torch.randperm(feats['count'], generator=generator)]
    elif mode == 'vision_feature_mask30':
        image_features = image_features * (torch.rand(image_features.shape, generator=generator) > 0.30)
    pred = []
    with torch.inference_mode():
        for ids in batch_iter(list(range(feats['count'])), batch_size):
            logits = model(feats['text'][ids].to(device), feats['aspect'][ids].to(device),
                 image_features[ids].to(device), no_image=(mode == 'no_image'),
                 no_correlation=(mode == 'no_correlation'))
            pred.extend(logits.argmax(-1).cpu().tolist())
    return accuracy_macro_f1(feats['label'].tolist(), pred)


def save_last(path, epoch, model, optimizer, history, best):
    import torch
    torch.save({'epoch': epoch, 'state': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'history': history, 'best': best}, path)


def train(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('P06 GPU training requires CUDA (root .venv).')
    if args.epochs != 5 or args.pretrain_epochs != 5 or args.seed != 42 or args.max_length != 96:
        raise ValueError('This canonical run is fixed at pretrain=5, train=5, seed=42, max-length=96.')
    if args.batch_size < 1 or args.pretrain_batch_size < 2:
        raise ValueError('Need batch_size >=1 and pretrain_batch_size >=2')
    metric_path = OUT / (RUN_ID + '_metrics.json')
    report_path = OUT / (RUN_ID + '_report.md')
    if metric_path.exists() or report_path.exists():
        raise FileExistsError('P06 final results already exist. Do not overwrite or retest on Test.')
    feats, audit = load_verified(args.max_length, args.max_missing)
    device = torch.device('cuda')
    set_seed(args.seed)
    MODEL_RUN.mkdir(parents=True, exist_ok=True)
    status(f'GPU: {torch.cuda.get_device_name(0)} | stage1={args.pretrain_epochs} epochs | '
           f'stage2={args.epochs} epochs | no model downloads')

    # Pretrain contrastive correlation on TRAIN only, validate with VAL only.
    evaluator = CorrelationEvaluator().to(device)
    pre_opt = torch.optim.AdamW(evaluator.parameters(), lr=args.pretrain_lr, weight_decay=0.01)
    pre_last, pre_best = MODEL_RUN / 'pretrain_last.pt', MODEL_RUN / 'pretrain_best.pt'
    pre_hist, pre_score, start = [], float('inf'), 1
    if pre_last.exists():
        existing = torch.load(pre_last, map_location=device, weights_only=True)
        evaluator.load_state_dict(existing['state'])
        pre_opt.load_state_dict(existing['optimizer'])
        pre_hist, pre_score = existing['history'], float(existing['best'])
        start = int(existing['epoch']) + 1
        status(f'Resuming local pretraining at epoch {start}')
    for epoch in range(start, args.pretrain_epochs + 1):
        set_seed(args.seed + epoch)
        tr, n_tr = pretrain_epoch(evaluator, feats['train'], device, args.pretrain_batch_size,
                                  args.seed + epoch, pre_opt)
        with torch.no_grad():
            va, n_va = pretrain_epoch(evaluator, feats['val'], device, args.pretrain_batch_size,
                                      args.seed + 10000, None)
        record = {'epoch': epoch, 'train_contrastive_loss': tr, 'val_contrastive_loss': va,
                  'unique_train_images': n_tr, 'unique_val_images': n_va}
        pre_hist.append(record)
        status(json.dumps({'stage': 'contrastive_pretraining', **record}))
        if va < pre_score:
            pre_score = va
            torch.save({'epoch': epoch, 'state': evaluator.state_dict(),
                        'val_contrastive_loss': va}, pre_best)
            status('Best contrastive validation checkpoint saved.')
        save_last(pre_last, epoch, evaluator, pre_opt, pre_hist, pre_score)
    if not pre_best.exists():
        raise RuntimeError('Missing best pretrain checkpoint; original data not changed.')
    selected_pre = torch.load(pre_best, map_location=device, weights_only=True)
    evaluator.load_state_dict(selected_pre['state'])
    status('=== P06 STAGE 2: CORRELATION-AWARE SUPERVISED TRAINING ===')
    set_seed(args.seed + 2000)  # deterministic classifier init even after interrupted stage 1
    model = CorrelationAwareTransformer(evaluator).to(device)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=args.lr, weight_decay=0.01)
    fit_last, fit_best = MODEL_RUN / 'classifier_last.pt', MODEL_RUN / 'classifier_best.pt'
    fit_hist, best_macro, start = [], -1., 1
    if fit_last.exists():
        existing = torch.load(fit_last, map_location=device, weights_only=True)
        model.load_state_dict(existing['state'])
        opt.load_state_dict(existing['optimizer'])
        fit_hist, best_macro = existing['history'], float(existing['best'])
        start = int(existing['epoch']) + 1
        status(f'Resuming local classifier at epoch {start}')
    for epoch in range(start, args.epochs + 1):
        set_seed(args.seed + 3000 + epoch)
        loss = fit_epoch(model, feats['train'], device, args.batch_size, args.seed + epoch, opt)
        valid = evaluate(model, feats['val'], device)
        record = {'epoch': epoch, 'train_loss': loss,
                  'validation_accuracy': valid['accuracy'], 'validation_macro_f1': valid['macro_f1']}
        fit_hist.append(record)
        status(json.dumps({'stage': 'classifier_training', **record}))
        if valid['macro_f1'] > best_macro:
            best_macro = valid['macro_f1']
            torch.save({'epoch': epoch, 'state': model.state_dict(),
                        'val_macro_f1': best_macro}, fit_best)
            status('Best validation Macro-F1 checkpoint saved.')
        save_last(fit_last, epoch, model, opt, fit_hist, best_macro)
    if not fit_best.exists():
        raise RuntimeError('Missing validation-selected stage2 checkpoint')
    selected = torch.load(fit_best, map_location=device, weights_only=True)
    model.load_state_dict(selected['state'])
    status(f'FINAL TEST (ONCE): stage1 epoch {selected_pre["epoch"]}, '
           f'stage2 epoch {selected["epoch"]}')
    test = {mode: evaluate(model, feats['test'], device, mode=mode)
            for mode in ('clean', 'no_image', 'image_shuffled', 'no_correlation', 'vision_feature_mask30')}
    data = {'experiment': 'P06_CorMulT_inspired_TEXT_IMAGE_TRANSFER',
      'not_official_reproduction': True,
      'explanation': 'Original CorMulT used text/audio/video CMU-MOSEI. Here: Twitter-2015 MASC text+image transfer.',
      'dataset_audit': audit, 'architecture': {'pretrain': 'symmetric InfoNCE on frozen P05 BERT+ResNet18 features, unique image per epoch',
        'classifier': 'frozen contrastive cosine correlation weighting + four-token Transformer (2 layers)',
        'pretrained_backbones': 'P05 frozen BERT-base/ResNet18',
        'supervised_task': 'gold-aspect MASC, negative/neutral/positive'},
      'config': {'epochs_stage1': args.pretrain_epochs, 'epochs_stage2': args.epochs,
                 'batch_size_stage1': args.pretrain_batch_size, 'batch_size_stage2': args.batch_size,
                 'max_length': args.max_length, 'seed': args.seed,
                 'pretrain_lr': args.pretrain_lr, 'learning_rate': args.lr, 'max_missing': args.max_missing,
                 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__},
      'best_validation_stage1': {'epoch': int(selected_pre['epoch']),
                 'contrastive_loss': float(selected_pre['val_contrastive_loss'])},
      'best_validation_stage2': {'epoch': int(selected['epoch']),
                 'macro_f1': float(selected['val_macro_f1'])},
      'history_stage1': pre_hist, 'history_stage2': fit_hist, 'test_metrics': test,
      'test_protocol': 'one validation-selected checkpoint; test used only for final evaluation and ablations',
      'saved_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
      'local_weights_only': str(MODEL_RUN)}
    OUT.mkdir(parents=True, exist_ok=True)
    metric_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    lines = ['# P06 CorMulT-inspired transfer baseline - 5+5 epochs', '',
      '**NOT an exact reproduction.** Original CorMulT is text/audio/video on CMU-MOSEI;',
      'this experiment transfers the two-stage correlation learning idea to text/image gold-aspect Twitter-2015.', '',
      '## Validation selection',
      f'- Contrastive stage: epoch {selected_pre["epoch"]}; validation loss {selected_pre["val_contrastive_loss"]:.6f}',
      f'- Classifier: epoch {selected["epoch"]}; validation Macro-F1 {selected["val_macro_f1"]:.6f}', '',
      '## Held-out test', '| Mode | Accuracy | Macro-F1 |', '|---|---:|---:|']
    for key, value in test.items():
        lines.append(f'| {key} | {value["accuracy"]:.4f} | {value["macro_f1"]:.4f} |')
    lines += ['', '## Method and limitations',
      '- All 3,179 train, 1,122 validation and 1,037 test aspect rows from P05 retained; zero missing images.',
      '- P05 frozen feature cache reused; no image/weight re-download; model learns correlations and classification only.',
      '- Contrastive positives: original matched text-aspect/image; negatives: within-batch nonmatching images.',
      '- Duplicate image IDs within each contrastive batch excluded by selecting one row per image each epoch.',
      '- Frozen feature pooling loses token/frame-level alignment; not audio/visual/language CMU-MOSEI.',
      '- Ablations measured on selected Test checkpoint, not separate retrained models.',
      '- Original data, TSV, image files, and P02-P05 outputs are not modified.', '',
      'Source paper: https://doi.org/10.1109/TAFFC.2025.3559866',
      'Author code: https://github.com/YAMY1234/CorMulT', '']
    report_path.write_text('\n'.join(lines), encoding='utf-8')
    status('=== P06 FINAL TEST (Accuracy / Macro-F1) ===')
    status(json.dumps({k: {'accuracy': v['accuracy'], 'macro_f1': v['macro_f1']} for k,v in test.items()}, indent=2))
    status('Saved metrics: ' + str(metric_path))
    status('Saved report: ' + str(report_path))
    status('Model checkpoints kept LOCAL ONLY: ' + str(MODEL_RUN))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['check', 'prepare', 'train'], required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--pretrain-epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--pretrain-batch-size', type=int, default=64)
    parser.add_argument('--max-length', type=int, default=96)
    parser.add_argument('--max-missing', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--pretrain-lr', type=float, default=2e-4)
    args = parser.parse_args()
    try:
        if args.mode == 'check':
            check()
        elif args.mode == 'prepare':
            load_verified(args.max_length, args.max_missing)
            status('P06 prepared. Reused cached P05 real text/image features; no downloads, no training.')
        else:
            train(args)
    except Exception as exc:
        status(f'P06 ERROR: {type(exc).__name__}: {exc}')
        raise SystemExit(1)

if __name__ == '__main__':
    main()
