#!/usr/bin/env python3
"""P11 CMU-MOSI aligned-feature training, validation and independent test evaluation."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from paperlab.p11_tmfn import TMFNTransfer, paired_contrastive_loss, read_mosi_pickle, regression_metrics


class Records(Dataset):
    def __init__(self, samples):
        self.x = samples

    def __len__(self):
        return len(self.x["labels"])

    def __getitem__(self, index):
        return {k: torch.tensor(self.x[k][index], dtype=torch.float32 if k == "labels" or k in ("text", "audio", "vision") else torch.bool) for k in ("text", "audio", "vision", "text_mask", "audio_mask", "vision_mask", "labels")}


def locate_data(given: str | None) -> Path:
    if given:
        return Path(given).expanduser().resolve()
    possibilities = (
        ROOT / "data/raw/p11_tmfn_mosi/MOSI/aligned_50.pkl",
        ROOT / "data/raw/p11_tmfn_mosi/aligned_50.pkl",
    )
    for candidate in possibilities:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("CMU-MOSI aligned features absent. Download Self-MM MOSI/aligned_50.pkl from https://github.com/thuiar/Self-MM (MMSA Google Drive link), save it at paper-reproductions/data/raw/p11_tmfn_mosi/MOSI/aligned_50.pkl, then run prepare. Never substitute Twitter-2015.")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def batches(split: dict, batch_size: int, *, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(Records(split), batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)


def device_batch(b, device):
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


@torch.inference_mode()
def evaluate(model, loader, device, **ablations):
    model.eval()
    targets, estimates = [], []
    for batch in loader:
        batch = device_batch(batch, device)
        predicted = model(batch, **ablations)["prediction"]
        targets.append(batch["labels"].cpu().numpy())
        estimates.append(predicted.cpu().numpy())
    return regression_metrics(np.concatenate(targets), np.concatenate(estimates))


def fit_model(samples, dims, *, variant, args, run_dir, device):
    seed_everything(args.seed)
    model = TMFNTransfer(dims, hidden=args.hidden, text_only=(variant == "text_only")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    train_loader = batches(samples["train"], args.batch_size, shuffle=True, seed=args.seed)
    valid_loader = batches(samples["valid"], args.batch_size, shuffle=False, seed=args.seed)
    path = run_dir / f"best_{variant}.pt"
    best_mae = float("inf")
    best_epoch = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for raw_batch in train_loader:
            batch = device_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch)
            regression = torch.nn.functional.smooth_l1_loss(outputs["prediction"], batch["labels"])
            contrastive = outputs["prediction"].new_zeros(()) if variant == "text_only" else paired_contrastive_loss(outputs["fusion"], outputs["text"])
            loss = regression + (args.contrastive_weight * contrastive)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {variant}, epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation = evaluate(model, valid_loader, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mae": validation["mae"], "val_corr": validation["pearson_corr"], "val_acc2_nonnegative": validation["acc2_negative_nonnegative"]["accuracy"]}
        history.append(row)
        print(json.dumps({"variant": variant, **row}), flush=True)
        if validation["mae"] < best_mae:
            best_mae, best_epoch = validation["mae"], epoch
            torch.save({"model_state": model.state_dict(), "dims": dims, "variant": variant, "epoch": epoch, "seed": args.seed, "input_sha1": args.input_sha1}, path)
            print(f"Selected {variant} validation checkpoint: epoch {epoch}", flush=True)
    if best_epoch is None:
        raise RuntimeError("No valid checkpoint selected")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test_loader = batches(samples["test"], args.batch_size, shuffle=False, seed=args.seed)
    print(f"TEST ONCE: variant={variant} validation-selected epoch={best_epoch}", flush=True)
    test_result = evaluate(model, test_loader, device)
    return model, {"best_epoch": best_epoch, "validation_best_mae": best_mae, "history": history, "test": test_result, "checkpoint": str(path)}


def _report(results):
    text = results["experiments"]["text_only"]["test"]
    fused = results["experiments"]["multimodal"]["test"]
    fmt = lambda m: f"{m['mae']:.4f} | {m['pearson_corr']:.4f} | {m['acc2_negative_nonnegative']['accuracy'] * 100:.2f}% | {m['acc2_negative_positive_exclude_zeros']['accuracy'] * 100:.2f}%"
    return f"""# P11 — MOSI multimodal sentiment regression

**Reference:** Fu, J.; Fu, Y.; Xue, H.; Xu, Z. (2025). TMFN: a text-based multimodal fusion network with multi-scale feature extraction and unsupervised contrastive learning for multimodal sentiment analysis. *Complex & Intelligent Systems* 11:133. https://doi.org/10.1007/s40747-024-01724-5

**Protocol:** CMU-MOSI, Self-MM `MOSI/aligned_50.pkl`; original train/valid/test partitions; seed {results['settings']['seed']}; {results['settings']['epochs']} epochs. Select checkpoint by validation MAE; held-out test evaluated once per selected variant. Acoustic and vision features are precomputed; model contains trainable multi-scale, gating, cross-attention and InfoNCE layers.

| Variant | Test MAE ↓ | Pearson Corr ↑ | Acc2 (negative/nonnegative) ↑ | Acc2 (negative/positive; zeros excluded) ↑ |
|---|---:|---:|---:|---:|
| Text-only | {fmt(text)} |
| Text+audio+vision | {fmt(fused)} |

**Held-out ablations:** no-audio, no-vision, shuffled-audio and shuffled-vision results are recorded in the JSON metrics file. Any improvement over text alone must be interpreted in light of these ablations and repeat-seed uncertainty.

**Scope:** Independent TMFN-inspired transfer model, **not the authors' complete implementation**. Original TMFN includes BERT, COVAREP/FACET and distinct feature-processing/optimization choices. Published reference scores cannot be presented as reproduced results. F1 values in this experiment are explicitly labeled weighted and macro binary F1 and may use different aggregation conventions from the source paper.

**Source validation:** Self-MM feature-file SHA1 `{results['source_audit']['sha1']}`, reference SHA1 `{results['source_audit']['reference_sha1']}`, match `{results['source_audit']['matches_reference_sha1']}`.
"""


def main():
    p = argparse.ArgumentParser(description="P11 TMFN-inspired CMU-MOSI aligned-feature regression")
    p.add_argument("--mode", required=True, choices=("check", "prepare", "train"))
    p.add_argument("--dataset-path", default=None, help="Explicit path to trusted Self-MM MOSI/aligned_50.pkl")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=0.0008)
    p.add_argument("--contrastive-weight", type=float, default=0.05)
    args = p.parse_args()
    if args.mode == "check":
        import pytest
        print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}; CUDA={torch.cuda.is_available()}, GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
        status = pytest.main([str(ROOT / "tests/test_p11_tmfn.py"), "-q"])
        if status:
            raise SystemExit(status)
        print("P11 local unit tests passed. This does not verify performance on MOSI.")
        return
    if args.epochs <= 0 or args.batch_size <= 1 or args.hidden < 16:
        p.error("Expected epochs >= 1, batch-size >= 2 and hidden >= 16")
    source = locate_data(args.dataset_path)
    samples, audit = read_mosi_pickle(source)
    print("=== P11 MOSI DATA AUDIT ===")
    print(json.dumps(audit, indent=2), flush=True)
    if args.mode == "prepare":
        print("P11 prepare successful. No training performed.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("P11 training requires CUDA for the planned local GPU experiment")
    run_id = f"mosi_tmfn_transfer_{args.epochs}epochs_seed{args.seed}"
    runs = ROOT / "runs" / "p11_tmfn" / run_id
    results = ROOT / "results" / "p11_tmfn"
    metrics_file = results / (run_id + "_metrics.json")
    report_file = results / (run_id + "_report.md")
    if runs.exists() or metrics_file.exists() or report_file.exists():
        raise FileExistsError("Run already exists; do not overwrite or rerun. Inspect outputs or use a new seed.")
    runs.mkdir(parents=True)
    results.mkdir(parents=True, exist_ok=True)
    args.input_sha1 = audit["sha1"]
    device = torch.device("cuda")
    completed = {}
    for name in ("text_only", "multimodal"):
        print(f"=== P11 TRAIN {name} ON {torch.cuda.get_device_name(0)} ===", flush=True)
        model, result = fit_model(samples, audit["feature_dimensions"], variant=name, args=args, run_dir=runs, device=device)
        completed[name] = result
        if name == "multimodal":
            testloader = batches(samples["test"], args.batch_size, shuffle=False, seed=args.seed)
            completed[name]["ablations"] = {k: evaluate(model, testloader, device, **kw) for k, kw in {
                "no_audio": {"no_audio": True},
                "no_vision": {"no_vision": True},
                "shuffled_audio": {"shuffle_audio": True},
                "shuffled_vision": {"shuffle_vision": True},
            }.items()}
        del model
        torch.cuda.empty_cache()
    metrics = {
        "paper": "Fu et al. (2025) TMFN",
        "doi": "10.1007/s40747-024-01724-5",
        "experiment_scope": "Independent TMFN-inspired transfer baseline; not author-code reproduction",
        "dataset": "CMU-MOSI, original Self-MM aligned_50.pkl",
        "settings": {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "hidden": args.hidden, "learning_rate": args.learning_rate, "contrastive_weight": args.contrastive_weight, "selection": "validation MAE"},
        "source_audit": audit,
        "experiments": completed,
    }
    metrics_file.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_file.write_text(_report(metrics), encoding="utf-8")
    print("=== P11 FINAL TEST RESULTS ===")
    print(json.dumps({v: {"mae": x["test"]["mae"], "corr": x["test"]["pearson_corr"], "acc2": x["test"]["acc2_negative_nonnegative"]["accuracy"]} for v, x in completed.items()}, indent=2))
    print(f"Metrics: {metrics_file}\nReport: {report_file}\nLocal checkpoints: {runs}")


if __name__ == "__main__":
    main()
