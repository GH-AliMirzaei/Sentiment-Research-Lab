"""CSV loading and aspect-target token masks for the SD-GCN baseline."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

LABELS = {"negative": 0, "neutral": 1, "positive": 2, "-1": 0, "0": 1, "1": 2}
_WORD_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


@dataclass(frozen=True)
class Example:
    text: str
    aspect: str
    label: int


def read_csv(path: Path):
    examples = []
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"text", "aspect", "label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: required headers text,aspect,label")
        for rownum, row in enumerate(reader, start=2):
            label = str(row["label"]).strip().lower()
            if label not in LABELS:
                raise ValueError(f"{path}:{rownum}: invalid label {label!r}")
            text, aspect = row["text"].strip(), row["aspect"].strip()
            if not text or not aspect:
                raise ValueError(f"{path}:{rownum}: empty text or aspect")
            if text.casefold().find(aspect.casefold()) < 0:
                raise ValueError(f"{path}:{rownum}: aspect must appear literally within text")
            examples.append(Example(text, aspect, LABELS[label]))
    if not examples:
        raise ValueError(f"{path}: empty CSV")
    return examples


def spans(text):
    return [(m.group(), m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def make_vocab(examples, min_frequency=1):
    counts = {}
    for example in examples:
        for word, _, _ in spans(example.text):
            word = word.lower()
            counts[word] = counts.get(word, 0) + 1
    words = sorted(word for word, count in counts.items() if count >= min_frequency)
    return {"[PAD]": 0, "[UNK]": 1, **{w: i + 2 for i, w in enumerate(words)}}


class AspectsDataset(Dataset):
    def __init__(self, examples, mode, max_length, vocab=None, tokenizer=None):
        self.examples = examples
        self.mode = mode
        self.max_length = max_length
        self.vocab = vocab
        self.tokenizer = tokenizer
        if mode == "simple" and not vocab:
            raise ValueError("Simple mode requires vocabulary")
        if mode == "bert" and not tokenizer:
            raise ValueError("BERT mode requires a fast tokenizer")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        e = self.examples[i]
        aspect_start = e.text.casefold().find(e.aspect.casefold())
        if aspect_start < 0:
            raise ValueError(f"Aspect truncated or not tokenized: {e.aspect!r} in {e.text!r}")
        aspect_end = aspect_start + len(e.aspect)
        if self.mode == "simple":
            tokens = spans(e.text)[:self.max_length]
            ids = [self.vocab.get(w.lower(), 1) for w, _, _ in tokens]
            target = [int(a < aspect_end and b > aspect_start) for _, a, b in tokens]
        else:
            encoded = self.tokenizer(e.text, e.aspect, add_special_tokens=True,
                                     truncation=True, max_length=self.max_length,
                                     return_offsets_mapping=True)
            ids = encoded["input_ids"]
            seq = encoded.sequence_ids()
            target = [int(s == 0 and a < aspect_end and b > aspect_start and b > a)
                      for s, (a, b) in zip(seq, encoded["offset_mapping"])]
        if not any(target):
            raise ValueError(f"Aspect truncated or not tokenized: {e.aspect!r} in {e.text!r}")
        padding = self.max_length - len(ids)
        return {"input_ids": torch.tensor(ids + [0] * padding, dtype=torch.long),
                "attention_mask": torch.tensor([1] * len(ids) + [0] * padding, dtype=torch.float32),
                "aspect_mask": torch.tensor(target + [0] * padding, dtype=torch.float32),
                "labels": torch.tensor(e.label, dtype=torch.long)}


def raw_to_csv(src: Path, out: Path):
    """Convert legacy ABSA 3-line format: sentence with $T$, target, polarity -1/0/1."""
    lines = src.read_text(encoding="utf-8").splitlines()
    if len(lines) % 3:
        raise ValueError("Expected groups of exactly three lines: sentence, aspect, label")
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["text", "aspect", "label"])
        for i in range(0, len(lines), 3):
            text, aspect, label = (s.strip() for s in lines[i:i + 3])
            if "$T$" not in text:
                raise ValueError(f"Missing $T$ at source line {i + 1}")
            if label not in LABELS:
                raise ValueError(f"Invalid label at source line {i + 3}: {label}")
            writer.writerow([text.replace("$T$", aspect), aspect, label])
            count += 1
    return count
