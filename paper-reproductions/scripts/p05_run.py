"""Prepare, train and evaluate P05's explicitly non-author ANDF-inspired MASC baseline."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / 'src'))
from paperlab.p05_andf import (GatedFusion, LABELS, compute_scores, digest, index_images,
                               load_tsv, open_image, overlap_audit)

DATA = HERE / 'data' / 'raw' / 'p05_twitter_mabsa'
RUN_ID = 'twitter2015_bert_resnet18_gated_5epochs_seed42'
MODEL = 'google-bert/bert-base-uncased'
SOURCE = 'https://github.com/CopotronicRifat/TwitterDataMABSA'


def abort(message):
    raise RuntimeError(message)


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def paths(dataset: str, data: Path):
    # Keep official split identities; don't create a new test/validation split.
    stem = data / dataset
    candidates = {'train': ('train.tsv',), 'val': ('dev.tsv', 'val.tsv', 'valid.tsv', 'validation.tsv'),
                  'test': ('test.tsv',)}
    split_paths = {}
    for split, names in candidates.items():
        found = next((stem / name for name in names if (stem / name).is_file()), None)
        if found is None:
            raise FileNotFoundError(f'{split} split missing under {stem}. Expected one of: {names}. '
                                    f'Source: {SOURCE}')
        split_paths[split] = found
    image_folder = data / f'{dataset}_images'
    return split_paths, image_folder


def prepare(dataset: str, data: Path, max_missing: int):
    splits, image_dir = paths(dataset, data)
    img_lookup = index_images(image_dir)
    parts, stats = {}, {}
    for split, path in splits.items():
        part, audit = load_tsv(path, img_lookup, max_missing=max_missing)
        parts[split] = part
        stats[split] = {**audit, 'path': str(path), 'sha256': digest(path)}
    overlap = overlap_audit(parts)
    # Duplicate rows across split boundaries are a contamination risk, not a license to alter benchmark test.
    report = {'dataset': dataset, 'source': SOURCE, 'split_policy': 'original source train/dev/test unchanged',
              'image_policy': f'never fabricate images; missing image exclusions limited to {max_missing}',
              'image_source_files': len({p for p in img_lookup.values()}),
              'splits': stats, 'cross_split_overlap_by_text_aspect_image': overlap,
              'task': 'gold-aspect MASC: negative/neutral/positive',
              'model': 'ANDF-inspired frozen BERT + ResNet18 gated fusion; NOT official ANDF'}
    print('=== P05 MULTIMODAL DATA AUDIT ===')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if any(overlap.values()):
        abort('Cross-split duplicate text-aspect-image tuples detected. Review source; test remains unchanged.')
    return parts, report


def check():
    import torch
    try:
        import torchvision, transformers
    except ImportError as e:
        abort(f'Missing dependency in root .venv: {e}. Install torch, torchvision, transformers, scikit-learn and Pillow.')
    print(f'Python: {sys.version.split()[0]} | torch: {torch.__version__} | '
          f'torchvision: {torchvision.__version__} | transformers: {transformers.__version__}')
    print('CUDA:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('GPU:', torch.cuda.get_device_name(0))
    project_python = HERE / '.venv' / 'Scripts' / 'python.exe'
    python = str(project_python) if project_python.is_file() else sys.executable
    # pytest is installed in this project's test venv for P02/P03/P04.
    command = [python, '-m', 'pytest', '-q', str(HERE / 'tests' / 'test_p05_andf.py')]
    print('Offline tests:', ' '.join(command), flush=True)
    subprocess.run(command, check=True, cwd=str(HERE))
    print('P05 checks passed. No model weights downloaded; no training executed.')


def extract_features(partitions, dataset, batch_size, text_max_length, device):
    import torch
    from torchvision.models import resnet18, ResNet18_Weights
    from transformers import AutoModel, AutoTokenizer

    print('Loading frozen BERT and pretrained ResNet18 for actual text+image features...', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    bert = AutoModel.from_pretrained(MODEL).to(device).eval()
    for p in bert.parameters(): p.requires_grad_(False)
    vision_weights = ResNet18_Weights.IMAGENET1K_V1
    vision = resnet18(weights=vision_weights)
    vision.fc = torch.nn.Identity()
    vision = vision.to(device).eval()
    for p in vision.parameters(): p.requires_grad_(False)
    transform = vision_weights.transforms()
    feature_dir = HERE / 'data' / 'processed' / 'p05_andf'
    feature_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for split, samples in partitions.items():
        cache_path = feature_dir / f'{dataset}_{split}_bert_resnet18_mlen{text_max_length}.pt'
        if cache_path.exists():
            obj = torch.load(cache_path, map_location='cpu', weights_only=True)
            if (obj.get('count') == len(samples) and obj.get('images') == [x.image_id for x in samples]
                    and obj.get('texts') == [x.text for x in samples] and obj.get('aspects') == [x.aspect for x in samples]):
                print(f'Cached frozen features: {split} {len(samples)} samples', flush=True)
                saved[split] = obj
                continue
            abort(f'Feature cache content mismatch: {cache_path}. Remove only this P05 cache after inspection.')
        print(f'Extracting frozen text, aspect and REAL image features for {split}: {len(samples)}', flush=True)
        pooled_text, pooled_aspect, pooled_vision = [], [], []
        with torch.inference_mode():
            for start in range(0, len(samples), batch_size):
                chunk = samples[start:start + batch_size]
                txt = tokenizer([x.text for x in chunk], truncation=True, padding=True,
                                max_length=text_max_length, return_tensors='pt').to(device)
                asp = tokenizer([x.aspect for x in chunk], truncation=True, padding=True,
                                max_length=32, return_tensors='pt').to(device)
                im = torch.stack([open_image(x.image, transform) for x in chunk]).to(device)
                pooled_text.append(bert(**txt).last_hidden_state[:, 0, :].cpu())
                pooled_aspect.append(bert(**asp).last_hidden_state[:, 0, :].cpu())
                pooled_vision.append(vision(im).cpu())
                if (start // batch_size + 1) % 50 == 0:
                    print(f'  {split}: {min(start + batch_size, len(samples))}/{len(samples)}')
        obj = {'text': torch.cat(pooled_text).float(), 'aspect': torch.cat(pooled_aspect).float(),
               'vision': torch.cat(pooled_vision).float(), 'label': torch.tensor([x.label for x in samples], dtype=torch.long),
               'count': len(samples), 'images': [x.image_id for x in samples],
               'texts': [x.text for x in samples], 'aspects': [x.aspect for x in samples]}
        torch.save(obj, cache_path)
        saved[split] = obj
        print(f'Saved LOCAL features: {cache_path}', flush=True)
    del bert, vision
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return saved


def evaluate(model, feats, device, *, mode: str = 'clean', seed: int = 42, batch_size: int = 256):
    import torch
    model.eval()
    predictions = []
    n = feats['label'].numel()
    # Deterministic perturbations, only applied to held-out test after validation selection.
    generator = torch.Generator().manual_seed(seed)
    vision = feats['vision']
    if mode == 'image_shuffled':
        vision = vision[torch.randperm(n, generator=generator)]
    elif mode == 'vision_feature_mask30':
        vision = vision * (torch.rand(vision.shape, generator=generator) > 0.30)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            logits = model(feats['text'][start:stop].to(device), feats['aspect'][start:stop].to(device),
                           vision[start:stop].to(device), no_image=(mode == 'no_image'))
            predictions += logits.argmax(dim=-1).cpu().tolist()
    return compute_scores(feats['label'].tolist(), predictions)


def train(args):
    import torch
    from torch.nn.utils import clip_grad_norm_

    if not torch.cuda.is_available():
        abort('CUDA unavailable in root .venv. P05 training configured for NVIDIA GPU; check installation.')
    if args.epochs != 5:
        abort('This package uses a named 5-epoch run. Use --epochs 5 for reproducible result filenames.')
    device = torch.device('cuda')
    set_seed(args.seed)
    parts, data_report = prepare(args.dataset, args.data, args.max_missing)
    run_id = RUN_ID if args.dataset == 'twitter2015' and args.seed == 42 else f'{args.dataset}_bert_resnet18_gated_5epochs_seed{args.seed}'
    base = HERE / 'runs' / 'p05_andf' / run_id
    result_dir = HERE / 'results' / 'p05_andf'
    metrics_file = result_dir / f'{run_id}_metrics.json'
    report_file = result_dir / f'{run_id}_report.md'
    if base.exists() or metrics_file.exists() or report_file.exists():
        abort('This P05 run already exists. Refusing overwrite of results/checkpoint.')
    print(f'GPU: {torch.cuda.get_device_name(0)} | epochs={args.epochs} | dataset={args.dataset} | batch_size={args.batch_size}')
    print('This is a frozen BERT+ResNet18 ANDF-inspired baseline, NOT official ANDF.', flush=True)
    feats = extract_features(parts, args.dataset, args.feature_batch_size, args.max_length, device)
    base.mkdir(parents=True)
    model = GatedFusion(text_dim=int(feats['train']['text'].shape[1]),
                        image_dim=int(feats['train']['vision'].shape[1])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    history, best, best_state, best_epoch = [], -1, None, None
    train_set = feats['train']
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(train_set['label'].numel())
        losses = []
        for offset in range(0, len(order), args.batch_size):
            idx = order[offset:offset + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_set['text'][idx].to(device), train_set['aspect'][idx].to(device),
                           train_set['vision'][idx].to(device))
            loss = torch.nn.functional.cross_entropy(logits, train_set['label'][idx].to(device))
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        val = evaluate(model, feats['val'], device)
        history.append({'epoch': epoch, 'train_loss': sum(losses) / len(losses), 'validation_accuracy': val['accuracy'],
                        'validation_macro_f1': val['macro_f1']})
        print(json.dumps(history[-1]), flush=True)
        if val['macro_f1'] > best:
            best = val['macro_f1']
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            torch.save({'state_dict': best_state, 'epoch': epoch, 'config': vars(args)}, base / 'best_model.pt')
            print(f'Best validation Macro-F1 saved: epoch {epoch}', flush=True)
    model.load_state_dict(best_state)
    print(f'FINAL TEST: validation-selected epoch {best_epoch}', flush=True)
    final = {variant: evaluate(model, feats['test'], device, mode=variant)
             for variant in ('clean', 'no_image', 'image_shuffled', 'vision_feature_mask30')}
    metrics = {'paper': 'Yang et al 2026 ANDF, inspired but NOT author reproduction',
               'run_id': run_id, 'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
               'dataset': data_report, 'model': MODEL, 'vision_backbone': 'torchvision resnet18 ImageNet weights V1',
               'encoder_policy': 'frozen BERT and frozen ResNet18; gated fusion and Transformer trained',
               'epochs': args.epochs, 'best_validation_epoch': best_epoch,
               'best_validation_macro_f1': best, 'history': history,
               'test_metrics': final,
               'noise_protocol': {'no_image': 'model vision token zeroed after projection and gate',
                                  'image_shuffled': 'test image embeddings permuted deterministically',
                                  'vision_feature_mask30': '30% visual feature elements masked at fixed seed; not pixel occlusion'},
               'seed': args.seed, 'gpu': torch.cuda.get_device_name(0)}
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics_file.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    markdown = [f'# P05 ANDF-inspired MASC baseline: {run_id}', '',
                'This is NOT the original ANDF implementation or its published Accuracy/F1 reproduction.', '',
                f'- Dataset: {args.dataset}; source: {SOURCE}',
                '- Input: real tweet text, gold aspect and real image.',
                '- Encoders: frozen BERT-base-uncased and frozen pretrained ResNet18.',
                '- Learned: aspect-conditioned visual gate, Transformer fusion, sentiment classifier.',
                f'- Epochs: {args.epochs}; selected by validation Macro-F1: {best_epoch}.',
                '- Official train/dev/test split identities untouched; test held out until model selection.',
                f"- Clean test Accuracy: {final['clean']['accuracy']:.6f}",
                f"- Clean test Macro-F1: {final['clean']['macro_f1']:.6f}",
                f"- No-image test Macro-F1: {final['no_image']['macro_f1']:.6f}",
                f"- Shuffled-image test Macro-F1: {final['image_shuffled']['macro_f1']:.6f}",
                f"- Masked-feature test Macro-F1: {final['vision_feature_mask30']['macro_f1']:.6f}",
                '', 'Feature perturbations are proxy ablations, not image-space occlusion tests.',
                'Source images, model weights and pretrained feature caches remain local.', '']
    report_file.write_text('\n'.join(markdown), encoding='utf-8')
    print('=== P05 FINAL TEST ===')
    print(json.dumps({key: {m: val[m] for m in ('accuracy', 'macro_f1')} for key, val in final.items()}, indent=2))
    print('Saved metrics:', metrics_file)
    print('Saved report:', report_file)
    print('Local weights:', base / 'best_model.pt')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['check', 'prepare', 'train'], required=True)
    parser.add_argument('--dataset', choices=['twitter2015', 'twitter2017'], default='twitter2015')
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--max-missing', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--feature-batch-size', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=96)
    parser.add_argument('--lr', type=float, default=0.0004)
    args = parser.parse_args()
    if args.max_missing < 0:
        parser.error('--max-missing cannot be negative')
    try:
        if args.mode == 'check': check()
        if args.mode == 'prepare':
            prepare(args.dataset, args.data, args.max_missing)
            print('P05 data prepared. Original splits unchanged; no training executed.')
        if args.mode == 'train': train(args)
    except Exception as exc:
        print(f'P05 ERROR: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
