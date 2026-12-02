"""Create leak-checked train/validation/test CSVs from official 3-line ABSA .raw files.

This produces a NEW validation split from training, not necessarily the published
paper's exact validation strategy. Do not claim strict paper replication.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


def read_raw(path: Path):
    rows = path.read_text(encoding="utf-8").splitlines()
    if len(rows) % 3:
        raise ValueError(f"{path}: expected exactly 3 lines per example")
    result = []
    for i in range(0, len(rows), 3):
        text, aspect, label = [r.strip() for r in rows[i:i + 3]]
        if "$T$" not in text or label not in {"-1", "0", "1"}:
            raise ValueError(f"{path}: invalid record starting at line {i+1}")
        result.append({"text": text.replace("$T$", aspect), "aspect": aspect,
                       "label": {"-1": "negative", "0": "neutral", "1": "positive"}[label]})
    if not result:
        raise ValueError(f"{path}: no records")
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["text", "aspect", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-raw", type=Path, required=True)
    ap.add_argument("--test-raw", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--valid-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not 0.01 <= args.valid_fraction <= 0.5:
        raise ValueError("valid-fraction must be between 0.01 and 0.5")
    train_records = read_raw(args.train_raw)
    test_records = read_raw(args.test_raw)

    # Some published ABSA-PyTorch SemEval files contain identical sentences
    # in their original train and test sets. Keep the benchmark test untouched
    # and exclude matching sentence groups from training BEFORE splitting.
    # Matching on the whole normalized sentence also prevents leakage between
    # different aspects annotated within the same sentence.
    test_sentences = {row["text"].strip().casefold() for row in test_records}
    shared_sentences = {
        row["text"].strip().casefold() for row in train_records
        if row["text"].strip().casefold() in test_sentences
    }
    removed_train_rows = sum(
        row["text"].strip().casefold() in shared_sentences for row in train_records
    )
    train_records = [
        row for row in train_records
        if row["text"].strip().casefold() not in shared_sentences
    ]
    if removed_train_rows:
        print(
            f"Removed {removed_train_rows} original training records from "
            f"{len(shared_sentences)} sentence groups overlapping the untouched test set."
        )

    # All aspects of the same sentence must stay in the SAME split.
    groups: dict[str, list[dict]] = {}
    for row in train_records:
        key = row["text"].strip().casefold()
        groups.setdefault(key, []).append(row)
    keys = sorted(groups)
    if len(keys) < 2:
        raise ValueError("Need at least 2 distinct training sentences")
    random.Random(args.seed).shuffle(keys)
    nvalid = max(1, min(len(keys)-1, round(len(keys) * args.valid_fraction)))
    valid_groups = set(keys[:nvalid])
    train = [r for k in keys if k not in valid_groups for r in groups[k]]
    valid = [r for k in keys if k in valid_groups for r in groups[k]]

    for name, rows in [('train',train),('valid',valid)]:
        leakage = {r['text'].strip().casefold() for r in rows} & test_sentences
        if leakage:
            raise ValueError(f"Potential {name}/test sentence overlap: {len(leakage)} groups")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [('train', train), ('valid', valid), ('test', test_records)]:
        write_csv(args.out_dir / f'{name}.csv', rows)
    meta = {
        'splitting_policy': 'Group by exact case-folded sentence; random 10% validation (NOT official author split)',
        'seed': args.seed, 'validation_fraction': args.valid_fraction,
        'train_raw_sha256': hashlib.sha256(args.train_raw.read_bytes()).hexdigest(),
        'test_raw_sha256': hashlib.sha256(args.test_raw.read_bytes()).hexdigest(),
        'counts': {'train': len(train), 'valid': len(valid), 'test': len(test_records)},
        'original_train_records': len(train_records) + removed_train_rows,
        'overlap_audit': {
            'policy': 'Exclude exact case-folded test sentence groups from train only; leave test unchanged',
            'overlapping_sentence_groups': len(shared_sentences),
            'excluded_original_train_records': removed_train_rows,
        },
        'label_counts': {n: dict(Counter(r['label'] for r in rows)) for n,rows in [('train',train),('valid',valid),('test',test_records)]}
    }
    (args.out_dir/'split_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2))
    print('All output files are local training data and excluded from Git by .gitignore.')

if __name__=='__main__':
    main()
