"""P13 BOPSO research pipeline; read docs/P13_BOPSO_RESEARCH_NOTES.md first.

Only P13 files are read/written. No Git operations; no raw datasets in the ZIP.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paperlab.p13_bopso import OBJECTIVES, bopso_select, filter_scores


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or not {"text", "label"}.issubset(rows[0]):
        raise ValueError("CSV requires non-empty text,label columns")
    clean = []
    for idx, row in enumerate(rows, 2):
        text = (row.get("text") or "").strip()
        label = (row.get("label") or "").strip()
        if not text or not label:
            raise ValueError(f"Missing text/label in {path} row {idx}")
        clean.append({"text": text, "label": label})
    return clean


def _sample_stratified(rows: list[dict], limit: int, seed: int) -> list[dict]:
    if limit <= 0 or limit >= len(rows):
        return rows
    from sklearn.model_selection import train_test_split
    labels = [r["label"] for r in rows]
    chosen, _ = train_test_split(
        np.arange(len(rows)), train_size=limit, stratify=labels,
        random_state=seed,
    )
    return [rows[int(i)] for i in sorted(chosen)]


def dataset_key(args) -> str:
    key = args.dataset_tag if args.dataset == "local" else args.dataset
    if not key or not all(c.isalnum() or c in "-_" for c in key):
        raise ValueError("--dataset-tag must contain only letters, digits, - or _")
    return key


def prepare(args) -> None:
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    target = ROOT / "data" / "raw" / "p13_bopso" / dataset_key(args)
    if args.dataset == "imdb":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install missing dependency: pip install datasets") from exc
        print("Loading public stanfordnlp/imdb (SUBSTITUTE dataset, NOT the paper's nine datasets)", flush=True)
        ds = load_dataset("stanfordnlp/imdb")
        train_full = [{"text": r["text"], "label": str(r["label"])} for r in ds["train"]]
        test = [{"text": r["text"], "label": str(r["label"])} for r in ds["test"]]
        train_full = _sample_stratified(train_full, args.max_train, args.seed)
        test = _sample_stratified(test, args.max_test, args.seed)
        ids_train, ids_valid = train_test_split(
            np.arange(len(train_full)), test_size=0.15, random_state=args.seed,
            stratify=[r["label"] for r in train_full],
        )
        train = [train_full[int(i)] for i in sorted(ids_train)]
        valid = [train_full[int(i)] for i in sorted(ids_valid)]
        provenance = "Hugging Face stanfordnlp/imdb, train-test official; stratified subset and train-validation split"
    else:
        if args.dataset != "local":
            raise ValueError("Supported --dataset values: imdb, local")
        if args.train_csv and args.valid_csv and args.test_csv:
            train = read_csv(args.train_csv)
            valid = read_csv(args.valid_csv)
            test = read_csv(args.test_csv)
            provenance = "User-provided train/validation/test CSV partitions"
        elif args.input_csv:
            rows = read_csv(args.input_csv)
            # Group by exact normalized text so duplicates cannot cross splits.
            groups = [r["text"].strip().casefold() for r in rows]
            if len(set(groups)) < 6:
                raise ValueError("Need at least 6 different normalized texts")
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=args.seed)
            i_train, i_rem = next(splitter.split(rows, groups=groups))
            rem = [rows[int(i)] for i in i_rem]
            rem_groups = [r["text"].strip().casefold() for r in rem]
            splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=args.seed)
            i_valid, i_test = next(splitter2.split(rem, groups=rem_groups))
            train = [rows[int(i)] for i in i_train]
            valid = [rem[int(i)] for i in i_valid]
            test = [rem[int(i)] for i in i_test]
            provenance = f"User CSV {args.input_csv.name}; 70/15/15 approximate group split"
        else:
            raise ValueError("Local data requires --input-csv or all of --train-csv/--valid-csv/--test-csv")
    labels = sorted(set(r["label"] for part in (train, valid, test) for r in part))
    if len(labels) != 2:
        raise ValueError(f"P13 comparison expects binary sentiment labels; found {labels}")
    if any(len(set(r["label"] for r in rows)) != 2 for rows in (train, valid, test)):
        raise ValueError("Train, valid, and test must each contain both labels")
    label_map = {label: ix for ix, label in enumerate(labels)}
    splits = {"train": train, "valid": valid, "test": test}
    target.mkdir(parents=True, exist_ok=True)
    fingerprints = {}
    for name, rows in splits.items():
        p = target / f"{name}.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps({"text": r["text"], "label": label_map[r["label"]]}, ensure_ascii=False) + "\n")
        fingerprints[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    text_sets = {k: set(r["text"].strip().casefold() for r in rows) for k, rows in splits.items()}
    overlap = {f"{a}_{b}": len(text_sets[a] & text_sets[b]) for a, b in (("train", "valid"), ("train", "test"), ("valid", "test"))}
    audit = {"dataset": dataset_key(args), "source": provenance, "seed": args.seed,
             "rows": {k: len(v) for k, v in splits.items()},
             "labels": label_map, "sha256": fingerprints,
             "overlap_normalized_exact_text": overlap,
             "notes": ["Data source is NOT asserted to match the article's nine datasets.",
                       "Feature scoring and TF-IDF fit ONLY on training split.",
                       "Any duplicates across splits are flagged; not silently deleted."]}
    (target / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)
    print("P13 prepare complete. No training performed.")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(s) for s in fh if s.strip()]


def _get_classifier(classifier: str, X, y, seed: int, epochs: int, batch_size: int):
    if classifier == "nb":
        from sklearn.naive_bayes import MultinomialNB
        model = MultinomialNB().fit(X, y)
        return lambda Xq: model.predict(Xq), []
    if classifier == "svm":
        from sklearn.svm import LinearSVC
        model = LinearSVC(random_state=seed, max_iter=5000).fit(X, y)
        return lambda Xq: model.predict(Xq), []
    if classifier != "ann":
        raise ValueError("Unknown classifier")
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = torch.Generator().manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(0.15), nn.Linear(128, 2)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    X_t = torch.from_numpy(X.toarray().astype("float32"))
    y_t = torch.tensor(np.asarray(y, dtype=np.int64))
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True, generator=rng)
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = loss_fn(prediction, labels)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses))
        history.append({"epoch": epoch + 1, "train_loss": train_loss})
        print(f" ANN epoch {epoch + 1}/{epochs} loss={train_loss:.5f}", flush=True)

    def predict(Xq):
        model.eval()
        out = []
        # Batched transform prevents GPU memory spikes.
        with torch.no_grad():
            for j in range(0, Xq.shape[0], batch_size):
                values = torch.from_numpy(Xq[j:j + batch_size].toarray().astype("float32")).to(device)
                out.extend(model(values).argmax(dim=1).cpu().tolist())
        return np.asarray(out)
    return predict, history


def evaluate(y_true, y_pred):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f), "macro_precision": float(p), "macro_recall": float(r)}


def train(args):
    from sklearn.feature_extraction.text import TfidfVectorizer
    target = ROOT / "data" / "raw" / "p13_bopso" / dataset_key(args)
    required = [target / f"{x}.jsonl" for x in ("train", "valid", "test")]
    if not all(p.is_file() for p in required):
        raise FileNotFoundError("Prepared P13 splits missing. Run --mode prepare first.")
    splits = [read_jsonl(p) for p in required]
    texts = [[r["text"] for r in group] for group in splits]
    labels = [np.asarray([r["label"] for r in group], dtype=int) for group in splits]
    if any(set(y) != {0, 1} for y in labels):
        raise ValueError("Each split must have both binary classes 0/1")
    vectorizer = TfidfVectorizer(max_features=args.max_features, min_df=2, ngram_range=(1, 1))
    X_train = vectorizer.fit_transform(texts[0])
    X_valid = vectorizer.transform(texts[1])
    X_test = vectorizer.transform(texts[2])
    if X_train.shape[1] < 2:
        raise ValueError("Insufficient text features")
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    classifiers = [x.strip() for x in args.classifiers.split(",") if x.strip()]
    if len(methods) != len(set(methods)) or not set(methods) <= set(OBJECTIVES):
        raise ValueError(f"Methods must be unique subset of {OBJECTIVES}")
    if len(classifiers) != len(set(classifiers)) or not set(classifiers) <= {"nb", "svm", "ann"}:
        raise ValueError("Classifiers must be subset of nb,svm,ann")
    print(f"P13 dataset={dataset_key(args)}; vectorizer TRAIN ONLY; features={X_train.shape[1]}, train/valid/test={[len(t) for t in texts]}", flush=True)
    print(f"BOPSO swarm={args.swarm_size} iterations={args.iterations} w=0.729 c1=c2=1.494 update={args.update} seed={args.seed}", flush=True)
    start = time.time()
    runs = {}
    for method in methods:
        scores = filter_scores(X_train, labels[0], method)
        selection = bopso_select(scores, swarm_size=args.swarm_size, iterations=args.iterations,
                                 seed=args.seed, update=args.update, alpha=args.alpha)
        mask = selection.mask
        if not mask.any():
            raise RuntimeError("Empty subset unexpectedly produced")
        runs[method] = {"selected_features": selection.feature_count,
                        "reduction_fraction": 1. - selection.feature_count / X_train.shape[1],
                        "fitness": selection.fitness,
                        "convergence": selection.history,
                        "top_selected_terms": vectorizer.get_feature_names_out()[mask][:50].tolist(),
                        "valid": {}}
        print(f"{method}: selected {selection.feature_count}/{X_train.shape[1]}, reduction={runs[method]['reduction_fraction']:.1%}", flush=True)
        for kind in classifiers:
            prediction, history = _get_classifier(kind, X_train[:, mask], labels[0], args.seed, args.epochs, args.batch_size)
            valid = evaluate(labels[1], prediction(X_valid[:, mask]))
            runs[method]["valid"][kind] = valid
            print(f"  VAL {kind} macro_F1={valid['macro_f1']:.4f} acc={valid['accuracy']:.4f}", flush=True)
    # All-features baseline is evaluated on validation before testing.
    baseline = {}
    selected = {}
    for kind in classifiers:
        # Choose once based on validation macro-F1; tie-break selects fewer features.
        best_method = max(methods, key=lambda m: (runs[m]["valid"][kind]["macro_f1"], -runs[m]["selected_features"]))
        mask = filter_scores(X_train, labels[0], best_method)
        mask = bopso_select(mask, swarm_size=args.swarm_size, iterations=args.iterations,
                            seed=args.seed, update=args.update, alpha=args.alpha).mask
        predictor, training_history = _get_classifier(kind, X_train[:, mask], labels[0], args.seed, args.epochs, args.batch_size)
        final = evaluate(labels[2], predictor(X_test[:, mask]))
        selected[kind] = {"best_method_by_validation": best_method, "test": final,
                          "selected_feature_count": int(mask.sum()),
                          "ann_history_when_applicable": training_history}
        base_predict, base_history = _get_classifier(kind, X_train, labels[0], args.seed, args.epochs, args.batch_size)
        baseline[kind] = {"valid": evaluate(labels[1], base_predict(X_valid)),
                          "test": evaluate(labels[2], base_predict(X_test)),
                          "ann_history_when_applicable": base_history}
        print(f"TEST {kind} BOPSO({best_method}): macro_F1={final['macro_f1']:.4f}, baseline={baseline[kind]['test']['macro_f1']:.4f}", flush=True)
    meta = {"paper_doi": "10.1038/s41598-025-22894-3", "reproduction_level": "INDEPENDENT APPROXIMATION - not source-code replication",
            "dataset": dataset_key(args), "paper_nine_datasets_reproduced": False,
            "protocol_note": "Original paper's control-variable Boolean mapping and original nine raw datasets not provided. Stochastic gate is a documented modeling assumption.",
            "epochs_ann": args.epochs, "ann_epochs_not_paper_prescribed": True,
            "swarm_size": args.swarm_size, "iterations": args.iterations,
            "w": 0.729, "c1": 1.494, "c2": 1.494, "seed": args.seed,
            "alpha": args.alpha, "update": args.update, "methods": methods,
            "classifiers": classifiers, "features_total": X_train.shape[1],
            "splits": {name: len(rows) for name, rows in zip(("train", "valid", "test"), splits)},
            "runs": runs, "selected": selected, "baseline": baseline,
            "seconds": round(time.time() - start, 1), "selection_uses_only_training": True,
            "method_choice_uses_only_validation": True, "test_after_selection": True}
    out = ROOT / "results" / "p13_bopso"
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{dataset_key(args)}_bopso_{args.update}_{args.epochs}epochs_seed{args.seed}"
    metrics_path = out / f"{prefix}_metrics.json"
    report_path = out / f"{prefix}_report.md"
    metrics_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write(f"# P13 BOPSO independent reproduction: {dataset_key(args)}\n\n")
        fh.write("**Paper:** https://doi.org/10.1038/s41598-025-22894-3\n\n")
        fh.write("**Status:** independent approximation, not paper-exact; original nine datasets and Boolean control conversion not verified.\n\n")
        fh.write(f"**BOPSO:** 30/100 paper defaults (actual run {args.swarm_size}/{args.iterations}); update={args.update}; seed={args.seed}; ANN epochs={args.epochs}.\n\n")
        fh.write("| Classifier | Validation-chosen feature filter | Features | Test accuracy | Test Macro-F1 | Baseline Macro-F1 |\n|---|---|---:|---:|---:|---:|\n")
        for classifier, record in selected.items():
            fh.write(f"| {classifier} | {record['best_method_by_validation']} | {record['selected_feature_count']} | {record['test']['accuracy']:.4f} | {record['test']['macro_f1']:.4f} | {baseline[classifier]['test']['macro_f1']:.4f} |\n")
        fh.write("\n**Leakage prevention:** training-only vectorization and filters; validation-only method choice; held-out test.\n")
        fh.write("\n**Limitations:** one seed, possibly substitute IMDB data, optimizer convergence ambiguity (OR is monotone), non-paper ANN hyperparameters. Do not claim reproduction of paper's reported accuracy.\n")
    print("Saved metrics:", metrics_path, flush=True)
    print("Saved report:", report_path, flush=True)
    print("P13 training/evaluation completed; NO Git push performed.")


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("check", "prepare", "train"), required=True)
    ap.add_argument("--dataset", choices=("imdb", "local"), default="imdb")
    ap.add_argument("--dataset-tag", default="local", help="Unique tag when --dataset local: camera, laptop, etc.")
    ap.add_argument("--input-csv", type=Path)
    ap.add_argument("--train-csv", type=Path)
    ap.add_argument("--valid-csv", type=Path)
    ap.add_argument("--test-csv", type=Path)
    ap.add_argument("--max-train", type=int, default=1800, help="IMDB sample size from official train split")
    ap.add_argument("--max-test", type=int, default=600, help="IMDB sample size from official test split")
    ap.add_argument("--swarm-size", type=int, default=30)
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--max-features", type=int, default=1840)
    ap.add_argument("--epochs", type=int, default=5, help="Only ANN uses epochs; PSO uses iterations")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--methods", default=",".join(OBJECTIVES))
    ap.add_argument("--classifiers", default="nb,svm,ann")
    ap.add_argument("--update", choices=("paper_or", "reversible_xor"), default="paper_or")
    return ap.parse_args()


def main():
    args = parse()
    if args.mode == "check":
        cmd = [sys.executable, "-m", "pytest", "-q", str(ROOT / "tests" / "test_p13_bopso.py")]
        print(" ".join(cmd), flush=True)
        raise SystemExit(subprocess.call(cmd))
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "train":
        if args.epochs < 1:
            raise ValueError("--epochs must be >=1")
        train(args)


if __name__ == "__main__":
    main()
