"""P10 research experiment: fine-tuned BERT text-only control vs image-tag fusion."""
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

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / 'src'))
from paperlab.p10_ekmg import (LABEL_NAMES, MultigranularFusion, digest,
                                index_images, load_split, overlap_check, scores)

SOURCE = 'https://github.com/CopotronicRifat/TwitterDataMABSA'
DATA = ROOT / 'data' / 'raw' / 'p05_twitter_mabsa'
TEXT_MODEL = 'google-bert/bert-base-uncased'


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data(args):
    dataset_dir = args.data / args.dataset
    image_dir = args.data / f'{args.dataset}_images'
    path_map = {'train': dataset_dir / 'train.tsv',
                'dev': dataset_dir / 'dev.tsv', 'test': dataset_dir / 'test.tsv'}
    # Never search for alternative split names; benchmark identity is fixed.
    lookup = index_images(image_dir)
    sections, stats = {}, {}
    for name, path in path_map.items():
        sections[name], stats[name] = load_split(path, lookup)
        stats[name]['relative_path'] = str(path.relative_to(args.data))
    overlap = overlap_check(sections)
    if any(overlap.values()):
        raise RuntimeError(f'Cross-split duplicate (text, aspect, image) tuples: {overlap}')
    expected = {'twitter2015': (3179, 1122, 1037), 'twitter2017': (3562, 1176, 1234)}
    count = tuple(len(sections[s]) for s in ('train', 'dev', 'test'))
    if count != expected[args.dataset]:
        raise RuntimeError(f'{args.dataset} expected official split sizes {expected[args.dataset]}, got {count}. '
                           'Inspect source; training will not silently omit records.')
    manifest = {'source': SOURCE, 'source_commit': None, 'split_policy': 'original train/dev/test; no test selection',
                'dataset': args.dataset, 'split': stats, 'cross_split_overlap': overlap,
                'image_files_found': len({str(p) for p in lookup.values()}),
                'target_task': 'gold-aspect sentiment classification (MASC) only',
                'label_order': list(LABEL_NAMES)}
    source_git = args.data / '.git'
    if source_git.exists():
        cmd = subprocess.run(['git', '-C', str(args.data), 'rev-parse', 'HEAD'],
                             capture_output=True, text=True, check=False)
        if cmd.returncode == 0:
            manifest['source_commit'] = cmd.stdout.strip()
    print('=== P10 DATA AUDIT ===', flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return sections, manifest


class Dataset:
    def __init__(self, records, tokenizer, transform, max_length, use_images, shuffled=False, seed=42):
        import torch
        self.records = records
        self.transform = transform
        self.use_images = use_images
        self.encoded = tokenizer([r.text for r in records], [r.aspect for r in records],
                                 truncation=True, padding='max_length', max_length=max_length,
                                 return_token_type_ids=True, return_tensors='pt')
        if 'token_type_ids' not in self.encoded:
            raise RuntimeError('BERT tokenizer must return token_type_ids for aspect-pair segments.')
        if not (self.encoded['token_type_ids'] == 1).any(dim=1).all():
            raise RuntimeError('Aspect segment missing after text truncation. Reduce max length or inspect input.')
        self.permutation = list(range(len(records)))
        if shuffled:
            import random as r
            r.Random(seed).shuffle(self.permutation)
            if len(self.permutation) > 1 and self.permutation == list(range(len(records))):
                self.permutation = self.permutation[1:] + self.permutation[:1]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        import torch
        from PIL import Image
        row = self.records[i]
        out = {key: val[i] for key, val in self.encoded.items()}
        out['labels'] = torch.tensor(row.label, dtype=torch.long)
        if self.use_images:
            with Image.open(self.records[self.permutation[i]].image_path) as im:
                out['pixel_values'] = self.transform(im.convert('RGB'))
        return out


class VisionTower:
    def __init__(self):
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        self.torch = torch
        weights = ResNet18_Weights.IMAGENET1K_V1
        backbone = resnet18(weights=weights)
        self.transform = weights.transforms()
        self.categories = weights.meta['categories']
        self.stem = torch.nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu,
                                        backbone.maxpool, backbone.layer1, backbone.layer2, backbone.layer3)
        self.last = backbone.layer4
        self.imagenet_classifier = backbone.fc
        for p in self.stem.parameters():
            p.requires_grad_(False)
        for p in self.imagenet_classifier.parameters():
            p.requires_grad_(False)


class TransferModel(__import__('torch').nn.Module):
    def __init__(self, variant, tokenizer, text_model=TEXT_MODEL, dropout=0.15):
        import torch
        from transformers import AutoModel
        super().__init__()
        self.variant = variant
        self.bert = AutoModel.from_pretrained(text_model)
        if not hasattr(self.bert.config, 'type_vocab_size') or self.bert.config.type_vocab_size < 2:
            raise ValueError('Text backbone must support pair token_type_ids.')
        if hasattr(self.bert, 'gradient_checkpointing_enable'):
            self.bert.gradient_checkpointing_enable()
        text_dim = self.bert.config.hidden_size
        self.fusion = MultigranularFusion(text_dim=text_dim, dropout=dropout)
        if variant == 'multimodal':
            from torchvision.models import ResNet18_Weights
            vision = VisionTower()
            self.image_stem = vision.stem
            self.image_last = vision.last
            self.image_label_head = vision.imagenet_classifier
            categories = vision.categories
            if len(categories) != 1000:
                raise RuntimeError('Pretrained ImageNet-1K category table must have 1000 entries.')
            # Semantic label vectors are initialized from pretrained BERT lexical embeddings.
            with torch.no_grad():
                ids = tokenizer(categories, padding=True, truncation=True, max_length=16, return_tensors='pt')
                emb = self.bert.get_input_embeddings()(ids['input_ids'])
                mask = ids['attention_mask'].unsqueeze(-1)
                vectors = (emb * mask).sum(1) / mask.sum(1).clamp_min(1)
            self.register_buffer('category_semantics', vectors.detach().clone())
        elif variant != 'text_only':
            raise ValueError(f'Unsupported model variant {variant}')

    def train(self, mode=True):
        super().train(mode)
        if self.variant == 'multimodal':
            self.image_stem.eval()
            self.image_label_head.eval()
        return self

    def forward(self, batch, ablation='clean'):
        import torch
        tokens = {name: batch[name] for name in ('input_ids', 'attention_mask', 'token_type_ids')}
        hidden = self.bert(**tokens).last_hidden_state
        visual, tags = None, None
        if self.variant == 'multimodal' and ablation != 'no_image':
            with torch.no_grad():
                bottom = self.image_stem(batch['pixel_values'])
            grid = self.image_last(bottom)
            visual = grid.flatten(2).transpose(1, 2)
            with torch.no_grad():
                pooled = grid.mean(dim=(2, 3))
                imagenet_scores = self.image_label_head(pooled)
                values, top_ids = imagenet_scores.topk(5, dim=-1)
                weights = torch.softmax(values, dim=-1)
                tags = (self.category_semantics[top_ids] * weights.unsqueeze(-1)).sum(1)
        return self.fusion(hidden, batch['attention_mask'], batch['token_type_ids'],
                           visual, tags, no_image=(ablation == 'no_image'),
                           no_tags=(ablation == 'no_tags'))


def dataloader(records, tokenizer, image_transform, args, variant, train=False, shuffle_images=False):
    import torch
    ds = Dataset(records, tokenizer, image_transform, args.max_length,
                 use_images=(variant == 'multimodal'), shuffled=shuffle_images, seed=args.seed + 77)
    return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=train,
                                       num_workers=0, pin_memory=True)


def evaluation(model, records, tokenizer, transform, args, variant, device, ablation='clean'):
    import torch
    loader = dataloader(records, tokenizer, transform, args, variant,
                        shuffle_images=(ablation == 'shuffled_image'))
    model.eval()
    gold, pred = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device.type == 'cuda')):
                logits = model(batch, ablation='clean' if ablation == 'shuffled_image' else ablation)
            gold.extend(batch['labels'].cpu().tolist())
            pred.extend(logits.argmax(-1).cpu().tolist())
    return scores(gold, pred)


def fit_variant(args, variant, sections, device, run_dir):
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from torchvision.models import ResNet18_Weights

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, use_fast=True)
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    model = TransferModel(variant, tokenizer).to(device)
    optimizer = torch.optim.AdamW([
        {'params': list(model.bert.parameters()), 'lr': args.text_lr},
        {'params': list(model.fusion.parameters()), 'lr': args.head_lr},
        *([{'params': list(model.image_last.parameters()), 'lr': args.vision_lr}]
          if variant == 'multimodal' else [])], weight_decay=0.01)
    train_loader = dataloader(sections['train'], tokenizer, transform, args, variant, train=True)
    total_steps = ((len(train_loader) + args.accumulation - 1) // args.accumulation) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 10),
                                                num_training_steps=total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))
    best_epoch = None
    best_score = -1.0
    best_ckpt = run_dir / f'{variant}_best_model.pt'
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=True):
                logits = model(batch)
                loss = torch.nn.functional.cross_entropy(logits.float(), batch['labels'])
            (loss / args.accumulation).backward() if not scaler.is_enabled() else scaler.scale(loss / args.accumulation).backward()
            total_loss += float(loss.detach().item())
            if idx % args.accumulation == 0 or idx == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        val = evaluation(model, sections['dev'], tokenizer, transform, args, variant, device)
        entry = {'epoch': epoch, 'train_loss': total_loss / len(train_loader),
                 'validation_accuracy': val['accuracy'], 'validation_macro_f1': val['macro_f1']}
        history.append(entry)
        print(json.dumps({'variant': variant, **entry}), flush=True)
        if val['macro_f1'] > best_score:
            best_epoch, best_score = epoch, val['macro_f1']
            torch.save({'state_dict': {key: val.detach().cpu() for key, val in model.state_dict().items()},
                        'epoch': epoch, 'variant': variant,
                        'model': TEXT_MODEL, 'selection': 'validation_macro_f1',
                        'seed': args.seed}, best_ckpt)
            print(f'Saved {variant} validation-selected checkpoint: epoch {epoch}', flush=True)
    try:
        state = torch.load(best_ckpt, map_location='cpu', weights_only=True)
        model.load_state_dict(state['state_dict'])
    except Exception as exc:
        raise RuntimeError(f'Cannot load validation-selected checkpoint: {best_ckpt}') from exc
    model.to(device)
    print(f'TEST ONCE: variant={variant}, epoch={best_epoch}', flush=True)
    test = {'clean': evaluation(model, sections['test'], tokenizer, transform, args, variant, device)}
    if variant == 'multimodal':
        for ablation in ('no_image', 'no_tags', 'shuffled_image'):
            test[ablation] = evaluation(model, sections['test'], tokenizer, transform,
                                       args, variant, device, ablation=ablation)
    del model, optimizer, scheduler, train_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {'variant': variant, 'history': history, 'best_epoch': best_epoch,
            'best_validation_macro_f1': best_score, 'test': test,
            'checkpoint_local': str(best_ckpt)}


def train(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('NVIDIA GPU/CUDA required for the 5-epoch BERT training protocol.')
    if args.epochs != 5:
        raise ValueError('P10 configured for 5 epochs per variant; other epochs require a different run ID.')
    if args.batch_size < 1 or args.accumulation < 1:
        raise ValueError('batch-size and accumulation must be positive.')
    sections, manifest = load_data(args)
    identifier = f'{args.dataset}_ekmgtransfer_5epochs_seed{args.seed}'
    result_dir = ROOT / 'results' / 'p10_ekmg'
    metrics_path = result_dir / f'{identifier}_metrics.json'
    report_path = result_dir / f'{identifier}_report.md'
    run_dir = ROOT / 'runs' / 'p10_ekmg' / identifier
    if metrics_path.exists() or report_path.exists() or run_dir.exists():
        raise FileExistsError('P10 outputs already exist. Refusing to overwrite models or research results.')
    run_dir.mkdir(parents=True)
    results = {}
    for variant in ('text_only', 'multimodal'):
        print(f'=== P10 TRAIN {variant} ON {torch.cuda.get_device_name(0)} ===', flush=True)
        results[variant] = fit_variant(args, variant, sections, torch.device('cuda'), run_dir)
    baseline, fused = results['text_only']['test']['clean'], results['multimodal']['test']['clean']
    content = {'paper': 'Liu et al. (2025) EKMG, DOI 10.1007/s11063-025-11737-x',
               'experiment_scope': 'independent MASC transfer; NOT full EKMG or JMABSA',
               'official_reference_twitter15_masc': {'accuracy': .803, 'f1_as_reported': .765},
               'references_not_directly_comparable': ['full EKMG uses joint training, BART, AMR, Faster R-CNN, ResNet-101'],
               'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
               'dataset_audit': manifest, 'text_model': TEXT_MODEL,
               'vision': 'ResNet18 ImageNet1K frozen stem/layer1-3; trainable layer4; spatial 7x7 and global features',
               'tag_knowledge': 'pretrained ResNet18 ImageNet top-5 category labels semantically embedded by pretrained BERT; not AMR',
               'optimization': {'epochs_per_model': args.epochs, 'micro_batch': args.batch_size,
                                'gradient_accumulation': args.accumulation, 'max_text_tokens': args.max_length,
                                'seed': args.seed, 'text_lr': args.text_lr,
                                'vision_lr': args.vision_lr, 'fusion_lr': args.head_lr,
                                'checkpoint_selector': 'development Macro-F1; test evaluated after selection'},
               'experiments': results,
               'test_delta_multimodal_minus_text': {'accuracy': fused['accuracy'] - baseline['accuracy'],
                                                    'macro_f1': fused['macro_f1'] - baseline['macro_f1']}}
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(content, indent=2) + '\n', encoding='utf-8')
    report = [f'# P10 — MASC transfer experiment ({identifier})', '',
              'Liu et al., Neural Processing Letters (2025), DOI: 10.1007/s11063-025-11737-x.',
              '', '## Scope', '',
              'Aspect-conditioned MASC on the original Twitter-2015 or Twitter-2017 train/dev/test splits.',
              'Independent PyTorch transfer model, **not the author’s EKMG implementation**.',
              'The paper additionally uses BART, AMR, constituency parsing, ResNet-101, Faster R-CNN,',
              'and joint aspect-term extraction; these components are not reproduced here.',
              '', '## Model and validation protocol', '',
              '- Finetuned pretrained BERT-base for both variants; contrast with P05–P07 frozen-encoder baselines.',
              '- Multimodal model fine-tunes ResNet18 layer4, integrates spatial/global image evidence,',
              '  aspect attention, multiscale text convolution and ImageNet category label semantics.',
              '- Independent text-only control trained for an equal number of epochs.',
              f'- Five epochs per variant; seed {args.seed}; best validation Macro-F1 selects checkpoints.',
              '- Test used once per selected model; image ablations apply to the fixed multimodal checkpoint.',
              '', '## Held-out MASC test', '',
              '| Model | Accuracy | Macro-F1 | Micro-F1 |', '|---|---:|---:|---:|',
              f"| Text-only BERT | {baseline['accuracy']:.4f} | {baseline['macro_f1']:.4f} | {baseline['micro_f1']:.4f} |",
              f"| Image/tag fusion | {fused['accuracy']:.4f} | {fused['macro_f1']:.4f} | {fused['micro_f1']:.4f} |",
              '', '### Multimodal checkpoint ablations', '',
              '| Ablation | Accuracy | Macro-F1 |', '|---|---:|---:|']
    for key, score in results['multimodal']['test'].items():
        report.append(f"| {key} | {score['accuracy']:.4f} | {score['macro_f1']:.4f} |")
    report += ['', f"Test accuracy difference (multimodal − text-only): {fused['accuracy'] - baseline['accuracy']:+.4f}.",
               f"Test Macro-F1 difference: {fused['macro_f1'] - baseline['macro_f1']:+.4f}.",
               '', 'Macro-F1, Micro-F1, and Accuracy are distinct; single-label three-class Micro-F1 equals Accuracy.',
               'No JMABSA/MATE scores are claimed. No direct comparison with EKMG end-to-end JMABSA F1.',
               'Image weights, raw data and checkpoints remain local.']
    report_path.write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('=== P10 FINAL MASC COMPARISON ===')
    print(json.dumps({'text_only': {'accuracy': baseline['accuracy'], 'macro_f1': baseline['macro_f1']},
                      'multimodal': {'accuracy': fused['accuracy'], 'macro_f1': fused['macro_f1']},
                      'delta_accuracy': fused['accuracy'] - baseline['accuracy'],
                      'delta_macro_f1': fused['macro_f1'] - baseline['macro_f1']}, indent=2))
    print('Metrics:', metrics_path)
    print('Report:', report_path)
    print('Local checkpoints:', run_dir)


def check():
    import torch
    try:
        import torchvision, transformers, sklearn, pytest
    except ImportError as exc:
        raise RuntimeError('Missing dependency: install torch torchvision transformers scikit-learn Pillow pytest.') from exc
    print(f'Python {sys.version.split()[0]} | torch {torch.__version__} | '
          f'transformers {transformers.__version__} | torchvision {torchvision.__version__}')
    print('CUDA:', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('GPU:', torch.cuda.get_device_name(0))
    cmd = [sys.executable, '-m', 'pytest', '-q', str(ROOT / 'tests' / 'test_p10_ekmg.py')]
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    print('P10 offline tests passed. No weights or data downloaded; no training performed.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('check', 'prepare', 'train'), required=True)
    ap.add_argument('--dataset', choices=('twitter2015', 'twitter2017'), default='twitter2015')
    ap.add_argument('--data', type=Path, default=DATA)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-length', type=int, default=96)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--accumulation', type=int, default=2)
    ap.add_argument('--text-lr', type=float, default=2e-5)
    ap.add_argument('--vision-lr', type=float, default=1e-5)
    ap.add_argument('--head-lr', type=float, default=3e-4)
    args = ap.parse_args()
    if args.mode == 'check':
        check()
    elif args.mode == 'prepare':
        load_data(args)
        print('P10 prepare successful. Train/dev/test untouched; no training executed.')
    else:
        train(args)


if __name__ == '__main__':
    main()
