"""P04 local ABSA ACSA baseline utilities; independent of the Fehle author's code.

Data provenance: YaxinCui/ABSADataset SemEval2016Task5Corrected (not the
exactly preprocessed data used by Fehle et al.).  Never use test for selection.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import random
from pathlib import Path
import xml.etree.ElementTree as ET

TRAIN_URL = "https://raw.githubusercontent.com/YaxinCui/ABSADataset/main/SemEval2016Task5Corrected/train/restaurants_train_english.xml"
TEST_URL = "https://raw.githubusercontent.com/YaxinCui/ABSADataset/main/SemEval2016Task5Corrected/test/restaurants_test_english.xml"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
CATEGORIES = (
    "RESTAURANT#GENERAL", "RESTAURANT#PRICES", "RESTAURANT#MISCELLANEOUS",
    "FOOD#QUALITY", "FOOD#PRICES", "FOOD#STYLE_OPTIONS",
    "DRINKS#QUALITY", "DRINKS#PRICES", "DRINKS#STYLE_OPTIONS",
    "SERVICE#GENERAL", "AMBIENCE#GENERAL", "LOCATION#GENERAL",
)
POLARITIES = ("positive", "negative", "neutral", "conflict")


def _strip_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def parse_rest16(xml_bytes: bytes) -> list[dict]:
    """Return sentence-level ACSA records; preserve implicit category opinions."""
    root = ET.fromstring(xml_bytes)
    rows = []
    for node in root.iter():
        if _strip_namespace(node.tag) != "sentence":
            continue
        text = ""
        for child in node:
            if _strip_namespace(child.tag) == "text":
                text = "".join(child.itertext()).strip()
                break
        if not text:
            continue
        labels = set()
        for descendant in node.iter():
            if _strip_namespace(descendant.tag) != "opinion":
                continue
            cat = (descendant.attrib.get("category") or "").upper().strip()
            pol = (descendant.attrib.get("polarity") or "").lower().strip()
            if cat and pol:
                # An unexpected annotation must never be silently erased.
                if cat not in CATEGORIES:
                    raise ValueError(f"Unknown category {cat!r} in sentence {node.attrib.get('id')!r}")
                if pol not in POLARITIES:
                    raise ValueError(f"Unknown polarity {pol!r} in sentence {node.attrib.get('id')!r}")
                labels.add(f"{cat}|{pol}")
        rows.append({"id": node.attrib.get("id", str(len(rows))), "text": text, "labels": sorted(labels)})
    if not rows:
        raise ValueError("No annotated Rest-16 sentences found in XML")
    return rows


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


def split_training(train: list[dict], test: list[dict], *, seed: int, fraction: float) -> tuple[list, list, dict]:
    """Group by exact normalized text, exclude overlaps from TRAIN ONLY."""
    if not 0 < fraction < 0.5:
        raise ValueError("Validation fraction must be between 0 and 0.5")
    test_texts = {norm(r["text"]) for r in test}
    filtered = [r for r in train if norm(r["text"]) not in test_texts]
    excluded = len(train) - len(filtered)
    groups: dict[str, list] = defaultdict(list)
    for row in filtered:
        groups[norm(row["text"])].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_valid = max(1, round(len(keys) * fraction))
    valid_set = set(keys[:n_valid])
    tr = [r for k in keys if k not in valid_set for r in groups[k]]
    va = [r for k in keys if k in valid_set for r in groups[k]]
    assert not ({norm(r["text"]) for r in tr} & {norm(r["text"]) for r in va})
    assert not ({norm(r["text"]) for r in tr + va} & test_texts)
    return tr, va, {"excluded_train_records_overlapping_original_test": excluded,
                    "split_policy": "original test untouched; 15% validation grouped by normalized sentence",
                    "seed": seed, "validation_fraction": fraction}


def sample_training(train: list[dict], n: int, seed: int) -> list[dict]:
    if n == 0:
        return list(train)
    if n < 1 or n > len(train):
        raise ValueError(f"Requested {n} training sentences, but only {len(train)} available")
    # One example is one sentence, not one aspect-polarity pair.
    positions = random.Random(seed + 11).sample(range(len(train)), n)
    return [train[i] for i in sorted(positions)]


def target_json(row: dict, task: str = "acsa") -> str:
    labels = sorted(set(row["labels"]))
    if task == "acd":
        labels = sorted({x.split("|", 1)[0] for x in labels})
    return json.dumps(labels, ensure_ascii=False, separators=(",", ":"))


def prompt(text: str, task: str = "acsa") -> str:
    categories = ", ".join(CATEGORIES)
    if task == "acsa":
        rule = "Return a JSON array of strings CATEGORY|polarity. Allowed polarities: positive, negative, neutral, conflict."
    elif task == "acd":
        rule = "Return a JSON array of category strings; do not output polarities."
    else:
        raise ValueError(f"Unsupported task {task}")
    return (
        "### Instruction\n"
        "Analyze all aspect categories mentioned or implied in this restaurant review. "
        "A single sentence can contain multiple opinions. "
        f"Allowed categories: {categories}. "
        f"{rule} No explanations, no markdown. Output [] if no aspect is present.\n"
        f"### Input\n{text}\n### Output\n"
    )


def decode_prediction(text: str, task: str = "acsa") -> tuple[list[str], bool]:
    """Strict JSON set evaluator; invalid generations count as empty."""
    text = text.strip()
    try:
        values = json.loads(text)
    except (ValueError, TypeError):
        return [], False
    if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
        return [], False
    allowed = (set(CATEGORIES) if task == "acd"
               else {f"{c}|{p}" for c in CATEGORIES for p in POLARITIES})
    if any(value not in allowed for value in values):
        return [], False
    return sorted(set(values)), True


def evaluate_sets(golds: list[list[str]], predictions: list[list[str]]) -> dict:
    if len(golds) != len(predictions):
        raise ValueError("Gold/prediction lengths differ")
    tp = fp = fn = exact = 0
    for gold, pred in zip(golds, predictions):
        a, b = set(gold), set(pred)
        tp += len(a & b)
        fp += len(b - a)
        fn += len(a - b)
        exact += (a == b)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {"micro_precision": precision, "micro_recall": recall, "micro_f1": f1,
            "exact_sentence_accuracy": exact / len(golds) if golds else 0.,
            "tp": tp, "fp": fp, "fn": fn, "sentences": len(golds)}


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def audit(train: list[dict], valid: list[dict], test: list[dict], info: dict) -> dict:
    def summary(rows):
        polarities = Counter(x.rsplit("|", 1)[-1] for r in rows for x in r["labels"])
        return {"sentences": len(rows), "category_polarity_pairs": sum(len(r["labels"]) for r in rows),
                "polarities": dict(sorted(polarities.items()))}
    return {"dataset": "SemEval-2016 Task5 Restaurants (corrected XML third-party mirror)",
            "source_train_url": TRAIN_URL, "source_test_url": TEST_URL,
            "splits": {"train": summary(train), "validation": summary(valid), "test": summary(test)},
            **info}
