"""Run P03 two-stage ATESA-BÆRT-inspired BERT baseline on laptop GPU.

Modes: check (no network), prepare (original MAMS-ATSA XML), train (real fine-tuning).
Only creates P03 data/runs/results; never touches P02 or existing research code.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(PROJECT))
from src.paperlab.p03_atesa import (
    ATEDataset, ATSADataset, BertHeadModel, batch_logits, dataset_summary,
    evaluate_ate, evaluate_atsa, evaluate_pipeline, read_mams_xml, sha256,
    task_loss, training_seed,
)

DATA = PROJECT / "data" / "raw" / "p03_mams"
RESULTS = PROJECT / "results" / "p03_atesa"
RUNS = PROJECT / "runs" / "p03_atesa"
GITHUB = "https://github.com/siat-nlp/MAMS-for-ABSA"
DATA_URL = "https://raw.githubusercontent.com/siat-nlp/MAMS-for-ABSA/master/data/MAMS-ATSA/raw/"
DATA_NAMES = {"train": "train.xml", "val": "val.xml", "test": "test.xml"}


def check():
    import torch
    import transformers
    print(f"Python {sys.version.split()[0]} | torch {torch.__version__} | transformers {transformers.__version__}", flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Testing P03 parser, model heads and loss (no BERT download)...", flush=True)
    # The user's root CUDA venv is known to lack pytest; the project CPU venv has it.
    # Do not install anything into either existing environment just to run tests.
    test_python = PROJECT / ".venv" / "Scripts" / "python.exe"
    if not test_python.is_file():
        test_python = PROJECT / ".venv" / "bin" / "python"
    if not test_python.is_file():
        test_python = Path(sys.executable)
    print("Test interpreter:", test_python, flush=True)
    proc = subprocess.run([str(test_python), "-m", "pytest", "tests/test_p03_atesa.py", "-q"], cwd=PROJECT)
    if proc.returncode:
        raise RuntimeError("P03 unit tests failed; no training attempted. Verify project .venv has pytest")
    print("P03 checks completed. No training started.")


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    for split, filename in DATA_NAMES.items():
        path = DATA / filename
        if not path.is_file():
            url = DATA_URL + filename
            print("Downloading official MAMS-ATSA", split, url, flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "P03-Research-Reproduction/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=45) as r:
                    payload = r.read(25_000_001)
            except Exception as e:
                raise RuntimeError(f"Dataset download failed: {url} ({e}). Data source: {GITHUB}") from e
            if len(payload) > 25_000_000 or not payload.lstrip().startswith(b"<?xml") and not payload.lstrip().startswith(b"<sentences"):
                raise RuntimeError(f"Unexpected dataset data returned from {url}; not saving")
            import xml.etree.ElementTree as ET
            ET.fromstring(payload)  # ensure valid XML before atomic replacement
            temp = path.with_suffix(".xml.partial")
            temp.write_bytes(payload)
            os.replace(temp, path)
        else:
            print(f"Using existing official split {split}: {path}")
    splits = {name: read_mams_xml(DATA / fname) for name, fname in DATA_NAMES.items()}
    summary = dataset_summary(splits)
    summary["dataset"] = "MAMS-ATSA (original XML, not ACSA)"
    summary["source"] = GITHUB
    summary["source_files_sha256"] = {name: sha256(DATA / f) for name, f in DATA_NAMES.items()}
    (DATA / "p03_split_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== MAMS DATA AUDIT ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("Data prepared. Original train/val/test kept intact; no training executed.")


def require_data():
    missing = [str(DATA / f) for f in DATA_NAMES.values() if not (DATA / f).is_file()]
    if missing:
        raise RuntimeError("Original dataset files not found; run --mode prepare first: " + ", ".join(missing))
    return {name: read_mams_xml(DATA / f) for name, f in DATA_NAMES.items()}


def train_one(task, head, rows, tokenizer, args, device, run_folder):
    import torch
    from torch.utils.data import DataLoader
    print(f"=== TRAIN: {task.upper()} | {head} | {args.epochs} epochs ===", flush=True)
    dataset_cls = ATEDataset if task == "ate" else ATSADataset
    train_ds = dataset_cls(rows["train"], tokenizer, args.max_length)
    val_ds = dataset_cls(rows["val"], tokenizer, args.max_length)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = BertHeadModel(task=task, head=head, model_name=args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    checkpoint = run_folder / f"{task}_{head}_best.pt"
    best = -1.0
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = 0.0
        examples = 0
        for batch_ix, batch in enumerate(train_dl, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = batch_logits(model, batch, device)
                loss = task_loss(logits, batch["labels"].to(device), task)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss in {task}/{head} epoch {epoch}")
            size = len(batch["labels"])
            losses += loss.item() * size
            examples += size
            if batch_ix % 250 == 0:
                print(f"{task}/{head} epoch {epoch}: {batch_ix}/{len(train_dl)} batches", flush=True)
        val, _ = evaluate_ate(model, val_ds, args.batch_size, device) if task == "ate" else (evaluate_atsa(model, val_ds, args.batch_size, device), None)
        key = "f1" if task == "ate" else "macro_f1"
        score = float(val[key])
        summary = {"epoch": epoch, "train_loss": losses / max(examples, 1), "validation": val}
        history.append(summary)
        print(json.dumps({"task": task, "head": head, **summary}, ensure_ascii=False), flush=True)
        if score > best:
            best = score
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
            print(f"Best validation {key} updated; local checkpoint saved: epoch {epoch}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"task": task, "head": head, "best_epoch": best_epoch, "best_validation_score": best,
            "validation_selection": "ATE span exact F1" if task == "ate" else "ATSA macro F1",
            "history": history, "local_weights": str(checkpoint.relative_to(PROJECT))}


def load_best(task, head, model_name, run_folder, device):
    import torch
    model = BertHeadModel(task=task, head=head, model_name=model_name).to(device)
    path = run_folder / f"{task}_{head}_best.pt"
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


def run_train(args):
    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("GPU not found; training requires CUDA unless --allow-cpu is explicitly used. Use REPO root CUDA Python.")
    rows = require_data()
    split_meta_path = DATA / "p03_split_manifest.json"
    if not split_meta_path.exists():
        raise RuntimeError("Missing dataset provenance manifest; run --mode prepare first")
    meta = json.loads(split_meta_path.read_text(encoding="utf-8"))
    for split, filename in DATA_NAMES.items():
        if meta["source_files_sha256"][split] != sha256(DATA / filename):
            raise RuntimeError(f"Dataset {split} changed since preparation, stop for reproducibility")
    run_name = args.run_id or f"mams_bert_{args.head}_{args.epochs}epochs_seed{args.seed}"
    if not all(c.isalnum() or c in "_-" for c in run_name):
        raise ValueError("--run-id may contain only letters, numbers, underscores and hyphens")
    run_folder = RUNS / run_name
    output_file = RESULTS / f"{run_name}_metrics.json"
    report_file = RESULTS / f"{run_name}_report.md"
    if run_folder.exists() or output_file.exists() or report_file.exists():
        raise RuntimeError(f"Run already exists: {run_name}. Choose a different --run-id; previous results preserved.")
    run_folder.mkdir(parents=True)
    print(f"Output: {run_folder}", flush=True)
    training_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("ATE offset-based labeling requires a fast tokenizer")
    completed = []
    for task in ("ate", "atsa"):
        res = train_one(task, args.head, rows, tokenizer, args, device, run_folder)
        completed.append(res)
    print("=== VALIDATION-SELECTED TEST EVALUATION ===", flush=True)
    ate_model = load_best("ate", args.head, args.model, run_folder, device)
    atsa_model = load_best("atsa", args.head, args.model, run_folder, device)
    test_ate = ATEDataset(rows["test"], tokenizer, args.max_length)
    test_atsa = ATSADataset(rows["test"], tokenizer, args.max_length)
    ate_metrics, _ = evaluate_ate(ate_model, test_ate, args.batch_size, device)
    atsa_metrics = evaluate_atsa(atsa_model, test_atsa, args.batch_size, device)
    pipeline_metrics = evaluate_pipeline(ate_model, atsa_model, test_ate, tokenizer,
                                         args.max_length, args.batch_size, device)
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = None
    results = {
        "project": "P03 ATESA-BAERT inspired two-stage BERT-only linear head baseline",
        "not_an_exact_reproduction": True,
        "limitations": ["No BART or six-member heterogeneous ensemble", "MAMS-ATSA only, not SemEval 2016",
                        "Independent subword IOB + aspect-pair implementation; not author code"],
        "dataset": "MAMS-ATSA", "split_manifest": meta, "git_commit_before_this_run": git_commit,
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                        "device": str(device)},
        "hyperparameters": {"encoder": args.model, "head": args.head, "epochs": args.epochs,
                            "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                            "max_length": args.max_length, "seed": args.seed},
        "validation_selected_training": completed,
        "test_ate_exact_span": ate_metrics,
        "test_atsa_gold_aspect": atsa_metrics,
        "test_end_to_end_exact_aspect_polarity": pipeline_metrics,
        "test_evaluated_once_after_validation_selection": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    temp = output_file.with_suffix(".json.tmp")
    temp.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, output_file)
    report = (
        "# P03 ATESA-BÆRT — MAMS-ATSA local BERT baseline\n\n"
        "**Not the complete author ensemble.** This independently trains BERT+Linear ATE and BERT+Linear ATSA.\n\n"
        f"- Source Git commit (pre-run): `{git_commit}`\n"
        f"- Dataset: MAMS-ATSA, original official train/val/test XML\n"
        f"- Epochs per task: {args.epochs}; batch={args.batch_size}; seed={args.seed}\n"
        f"- ATE exact span Test F1: **{ate_metrics['f1']:.4f}**\n"
        f"- ATSA Test accuracy (gold aspects): **{atsa_metrics['accuracy']:.4f}**\n"
        f"- ATSA Test macro-F1 (gold aspects): **{atsa_metrics['macro_f1']:.4f}**\n"
        f"- End-to-end Test exact span + polarity F1: **{pipeline_metrics['f1']:.4f}**\n\n"
        "Validation used to select checkpoints; test used only after both models were trained.\n"
        "Original model weights are under ignored `runs/`; do not push them.\n"
        "Overlapping MAMS gold aspects are preserved; single-label IOB ATE training can represent "
        "only a deterministic non-overlapping subset. See split_manifest.splits[*].ate_single_iob_overlap_audit.\n"
        "Official paper also evaluates BART, BiLSTM, CNN-BiLSTM ensembles and SemEval2016; do not claim score parity.\n"
    )
    report_file.write_text(report, encoding="utf-8")
    print("=== P03 FINAL TEST METRICS ===", flush=True)
    print(json.dumps({"ate_exact_span_f1": ate_metrics["f1"],
                      "atsa_accuracy_gold_aspect": atsa_metrics["accuracy"],
                      "atsa_macro_f1_gold_aspect": atsa_metrics["macro_f1"],
                      "pipeline_exact_aspect_polarity_f1": pipeline_metrics["f1"]}, indent=2), flush=True)
    print("Saved metrics:", output_file)
    print("Saved report:", report_file)
    print("Weights saved only locally under:", run_folder)


def main():
    p = argparse.ArgumentParser(description="P03 ATESA-BAERT inspired MAMS BERT linear two-stage reproduction")
    p.add_argument("--mode", required=True, choices=["check", "prepare", "train"])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-length", type=int, default=96)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="google-bert/bert-base-uncased")
    p.add_argument("--head", choices=["linear", "bilstm", "cnn_bilstm"], default="linear")
    p.add_argument("--run-id", default=None)
    p.add_argument("--allow-cpu", action="store_true")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 16 or args.learning_rate <= 0:
        p.error("epochs and batch-size >= 1, max-length >= 16, learning-rate > 0")
    if args.mode == "check":
        check()
    elif args.mode == "prepare":
        prepare()
    elif args.mode == "train":
        run_train(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"P03 ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
