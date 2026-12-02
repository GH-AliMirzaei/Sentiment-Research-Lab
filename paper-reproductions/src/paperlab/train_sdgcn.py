"""Train/test paper-inspired SD-GCN on aspect-level sentiment CSVs.

This trainer is a transparent educational baseline. It is NOT the exact authors'
SD-GCN implementation. Use their linked repository for paper-faithful results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.paperlab.datasets import AspectsDataset, make_vocab, raw_to_csv, read_csv
from src.paperlab.sdgcn import HuggingFaceBertEncoder, SDGCNInspired, TinyContextEncoder

ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_args():
    p = argparse.ArgumentParser(description="SD-GCN inspired baseline (not exact paper reproduction)")
    p.add_argument("--train", type=Path, default=ROOT / "data/toy/train.csv")
    p.add_argument("--valid", type=Path, default=ROOT / "data/toy/valid.csv")
    p.add_argument("--test", type=Path, default=ROOT / "data/toy/test.csv")
    p.add_argument("--encoder", choices=["simple", "bert"], default="simple")
    p.add_argument("--bert-model", default="google-bert/bert-base-uncased")
    p.add_argument("--max-length", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--channels", type=int, default=3)
    p.add_argument("--arc-dim", type=int, default=64)
    p.add_argument("--gcn-layers", type=int, default=2)
    p.add_argument("--output", type=Path, default=ROOT / "runs/sdgcn_baseline")
    p.add_argument("--smoke-test", action="store_true", help="2 train steps on toy data")
    p.add_argument("--convert-raw", type=Path, help="Convert 3-line ABSA raw data to CSV and exit")
    p.add_argument("--csv-out", type=Path)
    return p.parse_args()


def evaluate(model, dataloader, device):
    model.eval()
    ys, preds = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch["input_ids"], batch["attention_mask"], batch["aspect_mask"])
            total_loss += nn.functional.cross_entropy(logits, batch["labels"]).item() * len(batch["labels"])
            ys.extend(batch["labels"].cpu().tolist())
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return {"accuracy": accuracy_score(ys, preds),
            "macro_f1": f1_score(ys, preds, labels=[0, 1, 2], average="macro", zero_division=0),
            "loss": total_loss / len(ys),
            "confusion_matrix": confusion_matrix(ys, preds, labels=[0, 1, 2]).tolist(),
            "classification_report": classification_report(ys, preds, labels=[0, 1, 2],
                  target_names=["negative", "neutral", "positive"], zero_division=0, output_dict=True)}


def main():
    args = build_args()
    if args.convert_raw:
        if not args.csv_out:
            raise SystemExit("--convert-raw requires --csv-out")
        print(f"Converted {raw_to_csv(args.convert_raw, args.csv_out)} rows to {args.csv_out}")
        return
    if args.max_length < 4 or args.batch_size < 1:
        raise SystemExit("max-length must be >=4 and batch-size >=1")
    seed_everything(args.seed)
    if args.smoke_test:
        args.epochs = 1
        args.encoder = "simple"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_examples = read_csv(args.train)
    valid_examples = read_csv(args.valid)
    test_examples = read_csv(args.test)
    tokenizer = None
    vocab = None
    if args.encoder == "simple":
        vocab = make_vocab(train_examples)
        encoder = TinyContextEncoder(len(vocab), hidden=48, max_length=args.max_length)
    else:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install requirements-bert.txt first") from exc
        tokenizer = AutoTokenizer.from_pretrained(args.bert_model, use_fast=True)
        if not tokenizer.is_fast:
            raise RuntimeError("Fast tokenizer needed for accurate aspect character spans")
        encoder = HuggingFaceBertEncoder(args.bert_model)
    loaders = {}
    for name, examples in [("train", train_examples), ("valid", valid_examples), ("test", test_examples)]:
        ds = AspectsDataset(examples, args.encoder, args.max_length, vocab=vocab, tokenizer=tokenizer)
        loaders[name] = DataLoader(ds, batch_size=args.batch_size, shuffle=(name == "train"))
    model = SDGCNInspired(encoder, channels=args.channels, arc_dim=args.arc_dim,
                          gcn_layers=args.gcn_layers).to(device)
    lr = args.lr if args.lr is not None else (2e-5 if args.encoder == "bert" else 2e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | encoder: {args.encoder} | train={len(train_examples)}, "
          f"valid={len(valid_examples)}, test={len(test_examples)}", flush=True)
    best_f1 = float("-inf")
    epoch_history = []
    for epoch in range(args.epochs):
        model.train()
        step_count, accumulated = 0, 0.0
        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"], batch["attention_mask"], batch["aspect_mask"])
            loss = nn.functional.cross_entropy(logits, batch["labels"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            accumulated += float(loss.item())
            step_count += 1
            if args.smoke_test and step_count >= 2:
                break
        metrics = evaluate(model, loaders["valid"], device)
        record = {"epoch": epoch + 1, "train_loss": accumulated / step_count,
                  "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"]}
        epoch_history.append(record)
        print(json.dumps(record), flush=True)
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), args.output / "best_weights.pt")
    # We only look at test once, after selecting weights by validation score.
    model.load_state_dict(torch.load(args.output / "best_weights.pt", map_location=device,
                                     weights_only=True))
    results = evaluate(model, loaders["test"], device)
    record = {"reproduction_level": "architecture-inspired educational baseline; not official SD-GCN",
              "warning": "Toy examples are not suitable for reporting scientific accuracy.",
              "encoder": args.encoder, "encoder_name": args.bert_model if args.encoder == "bert" else "TinyContextEncoder",
              "split_sha256": {key: sha256(getattr(args, key)) for key in ["train", "valid", "test"]},
              "data_counts": {"train": len(train_examples), "valid": len(valid_examples), "test": len(test_examples)},
              "seed": args.seed, "learning_rate": lr, "epochs": args.epochs,
              "batch_size": args.batch_size, "max_length": args.max_length,
              "best_validation_macro_f1": best_f1,
              "training_history": epoch_history, "test_metrics": results}
    (args.output / "metrics.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    if vocab is not None:
        (args.output / "vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
    print(f"Saved {args.output / 'metrics.json'}", flush=True)
    print(f"FINAL test accuracy={results['accuracy']:.4f}, macro_f1={results['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
