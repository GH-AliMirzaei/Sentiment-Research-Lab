"""P04 Fehle (2026) research companion: Rest-16 ACSA, Qwen-0.5B LoRA.

Author paper: LLaMA-3-8B QLoRA, multiple tasks, Rest-16 + GERestaurant.
This implementation is an independently authored laptop baseline, NOT a reproduction
of the author code/model. The initial condition uses 50 training sentences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.paperlab.p04_fehle import (  # noqa: E402
    TRAIN_URL, TEST_URL, MODEL_ID, parse_rest16, split_training, sample_training,
    target_json, prompt, decode_prediction, evaluate_sets, file_sha256, audit,
)

DATA = ROOT / "data" / "raw" / "p04_rest16"
RUNS = ROOT / "runs" / "p04_fehle"
RESULTS = ROOT / "results" / "p04_fehle"


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def download(source: str, path: Path) -> bytes:
    if path.exists():
        print(f"Cached: {path}", flush=True)
        return path.read_bytes()
    print(f"Downloading: {source}", flush=True)
    req = urllib.request.Request(source, headers={"User-Agent": "P04-ABSA-research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        payload = response.read()
    if not payload.strip().startswith(b"<"):
        raise RuntimeError(f"Expected XML from {source}, got another response")
    # Parse before writing: invalid downloads should not poison the cache.
    parse_rest16(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def prepare(seed: int, valid_fraction: float) -> tuple[dict, dict]:
    train_file = DATA / "restaurants_train_english.xml"
    test_file = DATA / "restaurants_test_english.xml"
    train_xml = download(TRAIN_URL, train_file)
    test_xml = download(TEST_URL, test_file)
    train_orig = parse_rest16(train_xml)
    test = parse_rest16(test_xml)
    train, valid, leakage = split_training(train_orig, test, seed=seed, fraction=valid_fraction)
    metadata = audit(train, valid, test, {
        "original_training_sentences": len(train_orig),
        "raw_xml_sha256": {"train": file_sha256(train_file), "test": file_sha256(test_file)},
        "validation_split": leakage,
        "test_policy": "Original SemEval2016 corrected mirrored test unchanged; test never used for checkpoint selection",
        "original_paper_pipeline": "LLaMA3-8B QLoRA/Unsloth, 4 tasks, EN/DE; THIS BASELINE: Qwen0.5B LoRA, Rest16 ACSA",
    })
    saved = {"train": train, "valid": valid, "test": test, "audit": metadata}
    DATA.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        out = DATA / f"{split}_p04.jsonl"
        out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in saved[split]), encoding="utf-8")
    atomic_json(DATA / "data_audit_p04.json", metadata)
    print("=== P04 REST16 DATA AUDIT ===", flush=True)
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)
    print("Data prepared. Original test untouched; no training executed.", flush=True)
    return saved, metadata


def check() -> None:
    import subprocess
    print("=== P04 PYTHON TESTS ===", flush=True)
    tests_python = ROOT / ".venv" / "Scripts" / "python.exe"
    tests_exe = str(tests_python) if tests_python.exists() else sys.executable
    cmd = [tests_exe, "-m", "pytest", "tests/test_p04_fehle.py", "-q"]
    ret = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if ret.returncode:
        raise RuntimeError("P04 unit tests failed")
    print("=== P04 TRAINING ENVIRONMENT ===", flush=True)
    import torch
    import transformers
    import peft
    print(json.dumps({"python": sys.version.split()[0], "torch": torch.__version__,
                      "transformers": transformers.__version__, "peft": peft.__version__,
                      "cuda": torch.cuda.is_available(),
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, indent=2), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA is required; use the original repository CUDA .venv")
    print("P04 checks passed. No model downloaded and no training performed.", flush=True)


def text_prompt(tokenizer, text: str, task: str) -> str:
    messages = [{"role": "system", "content": "You are a careful aspect-based sentiment analyzer. Respond with valid JSON only."},
                {"role": "user", "content": prompt(text, task)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class SupervisedDataset:
    def __init__(self, tokenizer, rows: list[dict], max_length: int, task: str):
        self.items = []
        for i, row in enumerate(rows):
            p = tokenizer(text_prompt(tokenizer, row["text"], task), add_special_tokens=False)["input_ids"]
            y = tokenizer(target_json(row, task) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
            if len(p) + len(y) > max_length:
                raise ValueError(
                    f"Row {i}: {len(p)} prompt tokens + {len(y)} target tokens > --max-length={max_length}; "
                    "increase max length, do not silently truncate gold labels")
            self.items.append({"input_ids": p + y, "labels": [-100] * len(p) + y})
        if not self.items:
            raise ValueError("No usable training examples")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, ix):
        return self.items[ix]


def collate_fn(items: list[dict], pad_token_id: int):
    import torch
    length = max(len(x["input_ids"]) for x in items)
    ids = [x["input_ids"] + [pad_token_id] * (length - len(x["input_ids"])) for x in items]
    labels = [x["labels"] + [-100] * (length - len(x["labels"])) for x in items]
    mask = [[1] * len(x["input_ids"]) + [0] * (length - len(x["input_ids"])) for x in items]
    return {"input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)}


def predict_rows(model, tokenizer, rows: list[dict], task: str, max_new_tokens: int):
    import torch
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    gold, prediction = [], []
    failed = []
    started = time.time()
    for ix, row in enumerate(rows):
        input_text = text_prompt(tokenizer, row["text"], task)
        inputs = tokenizer(input_text, add_special_tokens=False, return_tensors="pt")
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                                       pad_token_id=tokenizer.pad_token_id,
                                       eos_token_id=tokenizer.eos_token_id,
                                       use_cache=True)
        output_text = tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        parsed, valid = decode_prediction(output_text, task)
        if not valid:
            failed.append({"row_id": row["id"], "prediction_excerpt": output_text[:160]})
        gold.append(json.loads(target_json(row, task)))
        prediction.append(parsed)
        if (ix + 1) % 100 == 0:
            print(f"Evaluation {ix + 1}/{len(rows)}", flush=True)
    metrics = evaluate_sets(gold, prediction)
    metrics.update({"invalid_json_or_labels": len(failed), "invalid_prediction_examples_first_5": failed[:5],
                    "generation_seconds": round(time.time() - started, 2),
                    "evaluation_protocol": "set-based exact CATEGORY|polarity tuple micro-F1; invalid output -> empty list"})
    return metrics, prediction


def enable_training_mode(model):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()


def train(args):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. P04 laptop GPU run requires CUDA.")
    if args.batch_size < 1 or args.grad_accum < 1 or args.epochs < 1:
        raise ValueError("batch-size, grad-accum and epochs must be >= 1")
    if args.max_length < 128 or args.max_new_tokens < 8:
        raise ValueError("max-length must be >= 128 and max-new-tokens >= 8")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    saved, audit_info = prepare(args.seed, args.valid_fraction)
    training = sample_training(saved["train"], args.train_size, args.seed)
    # Evaluation on full validation and original held-out test by default.
    validation = saved["valid"]
    test = saved["test"]
    slug = f"rest16_qwen05b_lora_{args.task}_{'full' if args.train_size == 0 else str(args.train_size) + 'shot'}_{args.epochs}epochs_seed{args.seed}"
    run_path = RUNS / slug
    dest = RESULTS / (slug + "_metrics.json")
    report = RESULTS / (slug + "_report.md")
    if dest.exists():
        raise FileExistsError(f"Result exists: {dest}. Choose another condition/seed; prior results must be preserved.")
    if (run_path / "best_lora_adapter").exists():
        raise FileExistsError(f"Checkpoint exists: {run_path}; choose a fresh run condition.")
    run_path.mkdir(parents=True, exist_ok=True)
    print(f"MODEL: {args.model} | task={args.task} | training={len(training)} | validation={len(validation)} | test={len(test)}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | epochs={args.epochs} | batch_size={args.batch_size} | grad_accum={args.grad_accum}", flush=True)
    print("This is LoRA (NOT QLoRA) and a smaller Qwen baseline, NOT Fehle LLaMA3-8B reproduction.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id is None:
        raise RuntimeError("Model tokenizer has no EOS token")
    training_set = SupervisedDataset(tokenizer, training, args.max_length, args.task)
    data_loader = DataLoader(training_set, batch_size=args.batch_size, shuffle=True,
                             collate_fn=lambda items: collate_fn(items, tokenizer.pad_token_id))
    print(f"Tokenized train sentences: {len(training_set)}; steps/epoch: {len(data_loader)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16,
                                                 low_cpu_mem_usage=True, trust_remote_code=False)
    model = model.to("cuda")
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    enable_training_mode(model)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best_f1 = -1.0
    best_epoch = -1
    best_state = None
    for epoch in range(1, args.epochs + 1):
        enable_training_mode(model)
        epoch_loss = 0.
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(data_loader):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}, batch {batch_idx}")
            scaler.scale(loss / args.grad_accum).backward()
            epoch_loss += loss.item()
            steps += 1
            if (batch_idx + 1) % args.grad_accum == 0 or batch_idx + 1 == len(data_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        val, _ = predict_rows(model, tokenizer, validation, args.task, args.max_new_tokens)
        current = {"epoch": epoch, "train_loss": epoch_loss / max(1, steps), "validation": val}
        history.append(current)
        print(json.dumps({"epoch": epoch, "train_loss": round(current["train_loss"], 5),
                          "val_micro_f1": round(val["micro_f1"], 5),
                          "invalid_generations": val["invalid_json_or_labels"]}), flush=True)
        if val["micro_f1"] > best_f1:
            best_epoch, best_f1 = epoch, val["micro_f1"]
            # Keep only trainable LoRA weights on CPU for lossless restoration.
            best_state = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}
            adapter = run_path / "best_lora_adapter"
            model.save_pretrained(adapter)
            tokenizer.save_pretrained(adapter)
            print(f"Best validation checkpoint saved: epoch {epoch}", flush=True)
        torch.cuda.empty_cache()

    if best_state is None:
        raise RuntimeError("No checkpoint was selected")
    for name, param in model.named_parameters():
        if name in best_state:
            param.data.copy_(best_state[name].to(device=param.device, dtype=param.dtype))
    del best_state
    print(f"FINAL TEST: using validation-selected epoch {best_epoch}", flush=True)
    final, preds = predict_rows(model, tokenizer, test, args.task, args.max_new_tokens)
    acd_derived = None
    if args.task == "acsa":
        gold_acd = [sorted({x.split("|", 1)[0] for x in row["labels"]}) for row in test]
        pred_acd = [sorted({x.split("|", 1)[0] for x in arr}) for arr in preds]
        acd_derived = evaluate_sets(gold_acd, pred_acd)
        acd_derived["note"] = "ACD derived from ACSA predictions, not a separately fine-tuned ACD model"
    print("FINAL ACSA/ACD METRICS:", json.dumps({"test_acsa": final, "derived_acd": acd_derived}, indent=2), flush=True)

    meta = {
        "status": "completed", "paper": "Fehle et al. 2026, Knowledge-Based Systems 336 115277",
        "method": "Independent architecture-inspired laptop baseline; not official reproduction",
        "model": args.model, "model_revision": getattr(model.config, "_commit_hash", None),
        "fine_tuning": "fp16 LoRA, not quantized QLoRA", "task": args.task,
        "data": audit_info,
        "hyperparameters": {"epochs": args.epochs, "batch_size": args.batch_size,
            "gradient_accumulation": args.grad_accum, "train_size_requested": args.train_size,
            "train_size_actual": len(training), "learning_rate": args.lr,
            "max_length": args.max_length, "max_new_tokens": args.max_new_tokens,
            "seed": args.seed, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05},
        "selection": "Maximize full validation set-based exact tuple micro-F1; test evaluated once after selection",
        "best_epoch": best_epoch, "best_validation_micro_f1": best_f1,
        "training_history": history, "test_metrics": final,
        "derived_acd_metrics": acd_derived,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                     "transformers": __import__("transformers").__version__, "peft": __import__("peft").__version__},
        "gpu": torch.cuda.get_device_name(0),
        "commit_before_training": None,
        "checkpoint_local_only": str(run_path / "best_lora_adapter"),
    }
    import subprocess
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
    if rev.returncode == 0:
        meta["commit_before_training"] = rev.stdout.strip()
    atomic_json(dest, meta)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        f"# P04 Fehle-inspired Rest-16 {args.task.upper()} laptop experiment\n\n"
        "**Not the original paper's LLaMA3-8B QLoRA implementation.**\n\n"
        f"- Architecture: {args.model}, fp16 LoRA rank 8; task: {args.task.upper()}\n"
        f"- Training sentences: {len(training)}; epochs: {args.epochs}; batch: {args.batch_size}; grad accum: {args.grad_accum}\n"
        f"- Original train/test mirror: {TRAIN_URL} / {TEST_URL}\n"
        f"- Original test untouched; best epoch {best_epoch} selected on validation only\n"
        f"- Best validation tuple micro-F1: {best_f1:.4f}\n"
        f"- Held-out test tuple micro-F1: {final['micro_f1']:.4f}\n"
        f"- Held-out test exact sentence accuracy: {final['exact_sentence_accuracy']:.4f}\n"
        f"- Invalid test predictions: {final['invalid_json_or_labels']}/{len(test)}\n"
        + (f"- Derived ACD test micro-F1: {acd_derived['micro_f1']:.4f} (not a separate model)\n" if acd_derived else "")
        + "\n## Research caveats\n"
          "Different model, LoRA rather than QLoRA, third-party corrected SemEval XML mirror, "
          "separately seeded validation split; these metrics must not be presented as Fehle et al.'s reproduction.\n"
          "The small 50-sentence condition is a pilot; confirm across seeds and 500/full training settings.\n",
        encoding="utf-8")
    print(f"Saved metrics: {dest}", flush=True)
    print(f"Saved report: {report}", flush=True)
    print(f"LoRA adapter local only: {run_path / 'best_lora_adapter'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["check", "prepare", "train"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--train-size", type=int, default=50, help="50/500/1000, or 0 for full train")
    ap.add_argument("--task", choices=["acsa", "acd"], default="acsa")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=320)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--valid-fraction", type=float, default=.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--model", default=MODEL_ID)
    args = ap.parse_args()
    if args.mode == "check":
        check()
    elif args.mode == "prepare":
        prepare(args.seed, args.valid_fraction)
    else:
        train(args)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"P04 ERROR: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
