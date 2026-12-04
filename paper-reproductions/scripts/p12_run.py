"""P12 reproducible multilingual sentiment fine-tuning; modes check/prepare/train."""
from __future__ import annotations
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER / "src"))
from paperlab.p12_multilingual_prompt import (LANGUAGES, LABEL_NAMES, audit,
    classification_metrics, download_data, fewshot_indices, load_rows,
    prefix_text, verbalizer_ids)

RAW = PAPER / "data" / "raw" / "p12_umsab"
RUNS = PAPER / "runs" / "p12_multilingual_prompt"
RESULTS = PAPER / "results" / "p12_multilingual_prompt"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "prepare", "train"], required=True)
    parser.add_argument("--model", default="xlm-roberta-base")
    parser.add_argument("--source", choices=LANGUAGES, default="english")
    parser.add_argument("--methods", default="standard,prefix,cloze")
    parser.add_argument("--k-per-class", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed, torch):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def collate(batch, tokenizer, method, max_length, torch):
    texts = [prefix_text(row["text"], method, tokenizer.mask_token) for row in batch]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                    return_tensors="pt")
    enc["gold"] = torch.tensor([row["label"] for row in batch], dtype=torch.long)
    return enc


def forward_logits(model, batch, method, mask_id, verbalizers, torch):
    inputs = {k: v for k, v in batch.items() if k != "gold"}
    outputs = model(**inputs)
    if method != "cloze":
        return outputs.logits
    positions = batch["input_ids"].eq(mask_id)
    if not torch.all(positions.sum(dim=1) == 1).item():
        raise RuntimeError("Cloze prompt must have exactly one untruncated mask per row")
    indices = positions.long().argmax(dim=1)
    masked = outputs.logits[torch.arange(indices.numel(), device=indices.device), indices]
    ids = torch.tensor([verbalizers[i] for i in (0, 1, 2)], device=masked.device)
    return masked.index_select(-1, ids)


def evaluate(model, tokenizer, rows, method, device, batch_size, max_length, verbalizers, torch):
    from torch.utils.data import DataLoader
    loader = DataLoader(rows, batch_size=batch_size, shuffle=False,
        collate_fn=lambda batch: collate(batch, tokenizer, method, max_length, torch))
    gold, pred = [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = forward_logits(model, batch, method, tokenizer.mask_token_id, verbalizers, torch)
            pred.extend(logits.argmax(dim=1).cpu().tolist())
            gold.extend(batch["gold"].cpu().tolist())
    return classification_metrics(gold, pred)


def train_method(method, args, train_rows, val_rows, data_audit):
    import torch
    from transformers import AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer
    from torch.utils.data import DataLoader

    set_seed(args.seed, torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nP12 {method}: {args.model} on {device} | source={args.source} | seed={args.seed}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if method == "cloze":
        if tokenizer.mask_token is None or tokenizer.mask_token_id is None:
            raise RuntimeError("Masked LM tokenizer with mask_token required")
        verbalizers = verbalizer_ids(tokenizer)
        model = AutoModelForMaskedLM.from_pretrained(args.model)
    else:
        verbalizers = None
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=3, id2label=dict(enumerate(LABEL_NAMES)),
            label2id={name: i for i, name in enumerate(LABEL_NAMES)})
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_loader = DataLoader(train_rows, batch_size=args.batch_size, shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer, method, args.max_length, torch))

    run_name = f"{args.model.replace('/', '-')}_{args.source}_{method}_k{args.k_per_class}_seed{args.seed}"
    output = RUNS / run_name
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "best_model_state.pt"
    best_f1 = -1.0
    best_epoch = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for idx, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = forward_logits(model, batch, method, tokenizer.mask_token_id, verbalizers, torch)
            loss = torch.nn.functional.cross_entropy(logits, batch["gold"])
            (loss / args.gradient_accumulation).backward()
            running_loss += loss.item()
            if (idx + 1) % args.gradient_accumulation == 0 or (idx + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        validation = evaluate(model, tokenizer, val_rows, method, device,
                              args.batch_size, args.max_length, verbalizers, torch)
        record = {"epoch": epoch, "train_loss": running_loss / len(train_loader),
                  "val_accuracy": validation["accuracy"], "val_macro_f1": validation["macro_f1"]}
        history.append(record)
        print(json.dumps({"method": method, **record}), flush=True)
        if validation["macro_f1"] > best_f1:
            best_f1 = validation["macro_f1"]
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)
    # Only best source-language validation checkpoint is evaluated on target test splits.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    test_metrics = {}
    for lang in LANGUAGES:
        rows = load_rows(RAW, lang, "test")
        test_metrics[lang] = evaluate(model, tokenizer, rows, method, device,
                                       args.batch_size, args.max_length, verbalizers, torch)
        print(f"TEST {lang:>10s}: macro_F1={test_metrics[lang]['macro_f1']:.4f} "
              f"acc={test_metrics[lang]['accuracy']:.4f}", flush=True)
    data = {"study": "P12 exploratory transfer implementation, not exact paper reproduction",
            "paper_doi": "10.1038/s41598-025-03559-7", "dataset": "UMSAB / cardiffnlp/tweet_sentiment_multilingual",
            "source_language": args.source, "source_training_rows": len(train_rows),
            "source_validation_rows": len(val_rows), "test_languages": list(LANGUAGES),
            "method": method, "model": args.model, "verbalizer_token_ids": verbalizers,
            "k_per_class": args.k_per_class, "seed": args.seed, "best_epoch": best_epoch,
            "selection": "best source validation macro-F1 only; each test split evaluated once at end",
            "training": {"epochs": args.epochs, "batch_size": args.batch_size,
                         "gradient_accumulation": args.gradient_accumulation,
                         "learning_rate": args.learning_rate, "max_length": args.max_length},
            "validation_history": history, "test": test_metrics,
            "source_dataset_hashes": data_audit["languages"][args.source]}
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS / f"{run_name}_metrics.json"
    metrics_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# P12 {run_name}", "", "## Protocol", "Exploratory implementation; not an exact replication of the paper.",
             f"Source training language: {args.source}; {args.k_per_class} rows/class; seed: {args.seed}.",
             f"Model: {args.model}; method: {method}; source validation selected epoch: {best_epoch}.",
             "All target-language test sets were held out until checkpoint selection.", "",
             "## Test results", "", "| Language | Macro-F1 | Accuracy |", "|---|---:|---:|"]
    for lang, metric in test_metrics.items():
        lines.append(f"| {lang} | {metric['macro_f1']:.4f} | {metric['accuracy']:.4f} |")
    lines += ["", "Paper: https://doi.org/10.1038/s41598-025-03559-7",
              "Data: https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual",
              "", "The cloze verbalizer is English and single-token; cross-language bias is a study limitation."]
    report_path = RESULTS / f"{run_name}_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved metrics: {metrics_path}\nSaved report: {report_path}", flush=True)
    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return data


def main():
    args = parse_args()
    if args.mode == "check":
        cmd = [sys.executable, "-m", "pytest", "-q", str(PAPER / "tests" / "test_p12_multilingual_prompt.py")]
        print(" ".join(cmd), flush=True)
        raise SystemExit(subprocess.call(cmd, cwd=str(PAPER)))
    if args.mode == "prepare":
        download_data(RAW)
        report = audit(RAW)
        RAW.mkdir(parents=True, exist_ok=True)
        (RAW / "p12_data_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("P12 UMSAB audit:\n" + json.dumps(report, indent=2))
        print("Dataset audit completed. No training performed.")
        return
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation < 1 or args.max_length < 16:
        raise ValueError("epochs, batch-size, gradient-accumulation >=1; max-length >=16")
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]
    if not methods or any(s not in ("standard", "prefix", "cloze") for s in methods) or len(set(methods)) != len(methods):
        raise ValueError("--methods must list unique standard,prefix,cloze values")
    source_train = load_rows(RAW, args.source, "train")
    source_val = load_rows(RAW, args.source, "validation")
    data_audit = audit(RAW)
    selection = fewshot_indices(source_train, args.k_per_class, args.seed)
    train_rows = [source_train[i] for i in selection]
    print(f"P12 split audit OK; using {len(train_rows)} {args.source} training examples; "
          f"validation={len(source_val)}; 8 untouched test splits", flush=True)
    for method in methods:
        train_method(method, args, train_rows, source_val, data_audit)
    print("P12 train/evaluate completed; review results before committing. No push performed.")


if __name__ == "__main__":
    main()
