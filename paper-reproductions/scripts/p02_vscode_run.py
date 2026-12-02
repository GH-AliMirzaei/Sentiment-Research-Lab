"""P02 VS Code runner: SemEval-14 Restaurant, REAL training, independent baseline.

Only new orchestration; reuses existing train_sdgcn.py, sdgcn.py and
prepare_absa_splits.py without modifying them. It is NOT the authors' exact model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
DATA = PROJECT / "data" / "raw" / "p02_rest14"
RUN = PROJECT / "runs" / "p02_rest14_local_bert"
RESULTS = PROJECT / "results" / "p02_sdgcn"
SOURCE = "https://raw.githubusercontent.com/songyouwei/ABSA-PyTorch/master/datasets/semeval14/"
FILES = {
    "train": "Restaurants_Train.xml.seg",
    "test": "Restaurants_Test_Gold.xml.seg",
}


def windows_python(venv: Path) -> Path:
    p = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return p.resolve()


def run(*command: object, cwd: Path = PROJECT) -> None:
    cmd = [str(x) for x in command]
    print("\n$", subprocess.list2cmdline(cmd) if os.name == "nt" else " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def git_commit() -> str | None:
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                           capture_output=True, text=True, check=True)
        return p.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def run_tests(project_py: Path) -> None:
    if not project_py.is_file():
        raise RuntimeError(f"Project test Python not found: {project_py}")
    run(project_py, "-m", "pytest", "tests", "-q")


def check_training_python(train_py: Path, allow_cpu: bool) -> dict:
    if not train_py.is_file():
        raise RuntimeError(f"Training Python not found: {train_py}")
    # The -c argument is passed as a Python subprocess list, not pasted into PowerShell.
    code = (
        "import json,sys,torch,transformers,sklearn; "
        "from transformers import AutoModel,AutoTokenizer; "
        "cuda=torch.cuda.is_available(); "
        "print(json.dumps({'python':sys.version.split()[0],"
        "'torch':torch.__version__,'transformers':transformers.__version__,"
        "'cuda':cuda,'gpu':torch.cuda.get_device_name(0) if cuda else None}))"
    )
    p = subprocess.run([str(train_py), "-c", code], cwd=PROJECT,
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError("Training environment dependency check failed:\n" +
                           p.stdout[-1200:] + "\n" + p.stderr[-2500:])
    try:
        info = json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError("Could not parse training environment check:\n" + p.stdout) from exc
    print("TRAINING ENVIRONMENT:", json.dumps(info, ensure_ascii=False), flush=True)
    if not info["cuda"] and not allow_cpu:
        raise RuntimeError("CUDA is unavailable in the chosen training Python. "
                           "The paper-reproductions/.venv is CPU-only. "
                           "Use the repository-root .venv (GPU) or explicitly --allow-cpu.")
    return info


def validate_raw(payload: bytes, name: str) -> int:
    lines = payload.decode("utf-8-sig").splitlines()
    if not lines or len(lines) % 3:
        raise ValueError(f"Unexpected 3-line raw format in {name}")
    for i in range(0, len(lines), 3):
        text, aspect, label = [x.strip() for x in lines[i:i + 3]]
        if "$T$" not in text or not aspect or label not in {"-1", "0", "1"}:
            raise ValueError(f"Invalid raw entry in {name} at line {i+1}")
    return len(lines) // 3


def download_sources() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for split, filename in FILES.items():
        target = DATA / filename
        url = SOURCE + filename
        if target.exists():
            payload = target.read_bytes()
            try:
                n = validate_raw(payload, filename)
                print(f"Using cached {split}: {target} ({n} samples)", flush=True)
            except (UnicodeDecodeError, ValueError):
                target.unlink()
                payload = None
        else:
            payload = None
        if payload is None:
            print(f"Downloading {split} from: {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "sentiment-research-lab-p02/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    payload = resp.read()
            except Exception as exc:
                raise RuntimeError(f"Download failed for {url}: {exc}") from exc
            n = validate_raw(payload, filename)
            target.write_bytes(payload)
            print(f"Downloaded {n} samples", flush=True)
        provenance[split] = {
            "url": url, "sha256": hashlib.sha256(payload).hexdigest(), "records": n,
            "local_file": target.name,
        }
    return provenance


def prepare_splits(python: Path, seed: int) -> dict:
    run(python, "scripts/prepare_absa_splits.py",
        "--train-raw", DATA / FILES["train"],
        "--test-raw", DATA / FILES["test"],
        "--out-dir", DATA, "--valid-fraction", "0.1", "--seed", seed)
    return json.loads((DATA / "split_metadata.json").read_text(encoding="utf-8"))


def train(python: Path, epochs: int, batch_size: int, max_length: int, seed: int) -> None:
    run(python, "-m", "src.paperlab.train_sdgcn",
        "--encoder", "bert", "--bert-model", "google-bert/bert-base-uncased",
        "--train", DATA / "train.csv", "--valid", DATA / "valid.csv",
        "--test", DATA / "test.csv", "--epochs", epochs,
        "--batch-size", batch_size, "--max-length", max_length,
        "--seed", seed, "--output", RUN)


def save_report(provenance: dict, split: dict, env: dict) -> None:
    src = RUN / "metrics.json"
    if not src.is_file():
        raise FileNotFoundError(f"Training finished without metrics: {src}")
    raw_metrics = json.loads(src.read_text(encoding="utf-8"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = {
        "paper_id": "P02",
        "dataset": "SemEval 2014 Restaurant (ABSA-PyTorch processed 3-line version)",
        "reproduction_level": "independent architecture-inspired baseline; NOT exact SD-GCN author code",
        "evaluation_note": "Test is evaluated once after validation Macro-F1 checkpoint selection; "
                           "validation is created from original training data, not the authors' split.",
        "method": "BERT-base-uncased + learned biaffine relation graph + multi-channel GCN",
        "data_sources": provenance,
        "data_splitting": split,
        "git_commit_at_run": git_commit(),
        "environment": env,
        "config": {k: raw_metrics.get(k) for k in (
            "encoder", "encoder_name", "seed", "learning_rate", "epochs",
            "batch_size", "max_length", "data_counts", "split_sha256")},
        "training_history": raw_metrics["training_history"],
        "best_validation_macro_f1": raw_metrics["best_validation_macro_f1"],
        "test_metrics": raw_metrics["test_metrics"],
    }
    output = RESULTS / "p02_rest14_local_metrics.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    m = report["test_metrics"]
    summary = RESULTS / "P02_REST14_LOCAL_REPORT.md"
    summary.write_text(
        "# P02 — SemEval 2014 Restaurant local training\n\n"
        "**Status:** real dataset trained; independent architecture-inspired baseline, "
        "NOT an exact reproduction of the SD-GCN authors' implementation.\n\n"
        f"- Train / valid / test: {raw_metrics['data_counts']}\n"
        f"- Test accuracy: {m['accuracy']:.4f}\n"
        f"- Test macro-F1: {m['macro_f1']:.4f}\n"
        f"- Test loss: {m['loss']:.4f}\n"
        f"- Epochs: {raw_metrics['epochs']}\n"
        f"- Seed: {raw_metrics['seed']}\n"
        f"- Model selection: validation macro-F1 = {raw_metrics['best_validation_macro_f1']:.4f}\n"
        "- Data: ABSA-PyTorch SemEval14 Restaurant raw splits; valid is grouped "
        "10% from training, seeded; test kept separate.\n"
        "- Metric and source hashes: `p02_rest14_local_metrics.json`.\n"
        "- Not comparable as exact author-code reproduction without matching "
        "architecture, preprocessing, splits, and hyperparameters.\n",
        encoding="utf-8",
    )
    print("\n=== REAL DATA TRAINING RESULTS ===", flush=True)
    print(f"Accuracy: {m['accuracy']:.4f}", flush=True)
    print(f"Macro-F1: {m['macro_f1']:.4f}", flush=True)
    print(f"Loss: {m['loss']:.4f}", flush=True)
    print(f"Saved report: {summary}", flush=True)
    print(f"Saved metrics: {output}", flush=True)
    print(f"Weights stay local/ignored: {RUN / 'best_weights.pt'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="VS Code P02 workflow; no changes to existing model source")
    p.add_argument("--mode", choices=["check", "prepare", "train", "all"], default="all")
    p.add_argument("--epochs", type=int, default=1,
                   help="Start with 1 for integration; use 3 for a later research run")
    p.add_argument("--batch-size", type=int, default=2, help="Small batch for 6GB GPU")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-cpu", action="store_true", help="Opt in to slow CPU training")
    p.add_argument("--train-python", type=Path,
                   default=windows_python(REPO / ".venv"))
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 4:
        p.error("epochs/batch-size >= 1 and max-length >= 4 are required")

    required_files = [PROJECT / x for x in (
        "src/paperlab/train_sdgcn.py", "src/paperlab/sdgcn.py",
        "scripts/prepare_absa_splits.py", "tests/test_sdgcn.py")]
    for f in required_files:
        if not f.is_file():
            raise FileNotFoundError(f"Project is incomplete; missing {f}")

    project_python = windows_python(PROJECT / ".venv")
    if args.mode in {"check", "all"}:
        run_tests(project_python)
    if args.mode in {"check", "train", "all"}:
        env = check_training_python(args.train_python, args.allow_cpu or args.mode == "check")
        if args.mode == "check":
            print("Checks completed; no training executed.", flush=True)
            return
    else:
        env = {}

    provenance = download_sources()
    # Use the project venv for preprocessing if available; otherwise the training venv.
    prep_python = project_python if project_python.is_file() else args.train_python
    split = prepare_splits(prep_python, args.seed)
    if args.mode == "prepare":
        print("Real dataset is ready; no training executed.", flush=True)
        return
    train(args.train_python, args.epochs, args.batch_size, args.max_length, args.seed)
    save_report(provenance, split, env)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, FileNotFoundError, subprocess.CalledProcessError, ValueError) as exc:
        print(f"\nP02 FAILED: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
