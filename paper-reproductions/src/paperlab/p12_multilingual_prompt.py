"""P12 multilingual sentiment benchmark utilities; no import-time network calls."""
from __future__ import annotations
import hashlib
import json
import random
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

LANGUAGES = ("arabic", "english", "french", "german", "hindi", "italian", "portuguese", "spanish")
SPLITS = ("train", "validation", "test")
EXPECTED = {"train": 1839, "validation": 324, "test": 870}
LABEL_NAMES = ("negative", "neutral", "positive")
SOURCE = "https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual/resolve/main/data"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fp:
        for number, line in enumerate(fp, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"Invalid text at {path}:{number}")
            raw_label = row.get("label")
            if type(raw_label) is int and raw_label in (0, 1, 2):
                label = raw_label
            elif type(raw_label) is str and raw_label in ("0", "1", "2"):
                label = int(raw_label)
            else:
                raise ValueError(f"Invalid label at {path}:{number}: {raw_label!r}")
            rows.append({"text": row["text"], "label": label})
    if not rows:
        raise ValueError(f"Empty file: {path}")
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_data(root: Path, languages=LANGUAGES, *, timeout=90):
    """Download ONLY missing raw JSONLs, not model weights; write atomically."""
    root.mkdir(parents=True, exist_ok=True)
    for lang in languages:
        if lang not in LANGUAGES:
            raise ValueError(f"Unknown language {lang!r}")
        folder = root / lang
        folder.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            dest = folder / f"{split}.jsonl"
            if dest.exists():
                continue
            url = f"{SOURCE}/{lang}/{split}.jsonl"
            print(f"Downloading {lang}/{split} ...", flush=True)
            try:
                with urllib.request.urlopen(url, timeout=timeout) as response:
                    data = response.read()
            except Exception as err:
                raise RuntimeError(f"Cannot retrieve {url}: {err}") from err
            if not data:
                raise RuntimeError(f"Empty response: {url}")
            with tempfile.NamedTemporaryFile(dir=folder, prefix=".partial_", delete=False) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)
            try:
                rows = read_jsonl(tmp_path)
                if len(rows) != EXPECTED[split]:
                    raise RuntimeError(f"Unexpected {lang}/{split} rows: {len(rows)} (expected {EXPECTED[split]})")
                tmp_path.replace(dest)
            finally:
                tmp_path.unlink(missing_ok=True)


def audit(root: Path, languages=LANGUAGES) -> dict:
    out = {"source": SOURCE, "label_order": list(LABEL_NAMES), "languages": {}, "notes": [
        "Benchmark card reports 1838/323/869 examples for train/validation/test per language.",
        "Paper's total counts may not match published benchmark card; record exact downloaded counts.",
        "Duplicate text across different splits is flagged, not silently removed."]}
    for lang in languages:
        files = {}
        sets = {}
        for split in SPLITS:
            path = root / lang / f"{split}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Missing {path}; run --mode prepare first")
            rows = read_jsonl(path)
            if len(rows) != EXPECTED[split]:
                raise ValueError(f"Unexpected count for {lang}/{split}: {len(rows)} (expected {EXPECTED[split]})")
            files[split] = {"rows": len(rows), "labels": dict(sorted(Counter(x["label"] for x in rows).items())), "sha256": sha256(path)}
            sets[split] = {" ".join(x["text"].casefold().split()) for x in rows}
        files["overlap_unique_text"] = {
            "train_validation": len(sets["train"] & sets["validation"]),
            "train_test": len(sets["train"] & sets["test"]),
            "validation_test": len(sets["validation"] & sets["test"])}
        out["languages"][lang] = files
    return out


def fewshot_indices(rows: list[dict], k: int, seed: int) -> list[int]:
    if k < 1:
        raise ValueError("k must be >= 1")
    rng = random.Random(seed)
    selected = []
    for label in (0, 1, 2):
        candidates = [i for i, row in enumerate(rows) if row["label"] == label]
        if len(candidates) < k:
            raise ValueError(f"Class {label}: {len(candidates)} < requested {k}")
        selected.extend(rng.sample(candidates, k))
    rng.shuffle(selected)
    return selected


def classification_metrics(gold: list[int], predicted: list[int]) -> dict:
    if len(gold) != len(predicted) or not gold:
        raise ValueError("Nonempty aligned gold and predicted labels required")
    f1s = []
    per_class = {}
    for c in (0, 1, 2):
        tp = sum(a == c and b == c for a, b in zip(gold, predicted))
        fp = sum(a != c and b == c for a, b in zip(gold, predicted))
        fn = sum(a == c and b != c for a, b in zip(gold, predicted))
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom else 0.0
        per_class[LABEL_NAMES[c]] = f1
        f1s.append(f1)
    return {"accuracy": sum(a == b for a, b in zip(gold, predicted)) / len(gold),
            "macro_f1": sum(f1s) / 3, "per_class_f1": per_class, "samples": len(gold)}


def prefix_text(text: str, method: str, mask_token: str = "[MASK]") -> str:
    if method == "standard":
        return text
    if method == "prefix":
        return f"Classify the sentiment of this post: {text}"
    if method == "cloze":
        # Mask first: survives right-side truncation on long tweets.
        return f"Sentiment: {mask_token}. Post: {text}"
    raise ValueError(f"Unknown method: {method}")


def verbalizer_ids(tokenizer) -> dict[int, int]:
    """Single-token English verbalizers, recorded in results; never silently map multi-token words."""
    suggestions = {0: ("bad", "terrible", "negative"),
                   1: ("neutral", "okay", "average"),
                   2: ("good", "great", "positive")}
    used = set()
    picked = {}
    for label, words in suggestions.items():
        choice = None
        for word in words:
            ids = tokenizer.encode(word, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in used:
                choice = ids[0]
                break
        if choice is None:
            raise ValueError(f"No valid one-token verbalizer for {LABEL_NAMES[label]}; adjust suggestions for tokenizer")
        picked[label] = choice
        used.add(choice)
    return picked


def load_rows(root: Path, lang: str, split: str) -> list[dict]:
    if lang not in LANGUAGES or split not in SPLITS:
        raise ValueError("Unsupported language/split")
    return read_jsonl(root / lang / f"{split}.jsonl")
