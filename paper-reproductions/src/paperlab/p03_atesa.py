"""P03 ATESA-BÆRT inspired two-stage baseline: BERT token ATE + aspect-pair ATSA.

Independent teaching implementation, NOT the authors' full BERT+BART ensemble.
No network, file or training side effects on import.
"""
from __future__ import annotations

import hashlib
import json
import random
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import Dataset

POLARITIES = ("negative", "neutral", "positive")
POLARITY_TO_ID = {name: i for i, name in enumerate(POLARITIES)}
TAGS = ("O", "B", "I")


@dataclass(frozen=True)
class Aspect:
    start: int
    end: int
    term: str
    polarity: str


@dataclass(frozen=True)
class Sentence:
    text: str
    aspects: tuple[Aspect, ...]
    uid: str


def read_mams_xml(path: str | Path) -> list[Sentence]:
    """Read original MAMS-ATSA XML with exact character offsets. No silent repair."""
    root = ET.parse(path).getroot()
    sentences = []
    for idx, elem in enumerate(root.findall(".//sentence")):
        text_node = elem.find("text")
        if text_node is None or text_node.text is None:
            continue
        txt = text_node.text
        node = elem.find("aspectTerms")
        aspects = []
        if node is not None:
            for term in node.findall("aspectTerm"):
                polarity = term.get("polarity", "").lower()
                if polarity not in POLARITY_TO_ID:
                    raise ValueError(f"Unsupported polarity {polarity!r} at sentence {idx}")
                a, b = int(term.attrib["from"]), int(term.attrib["to"])
                aspect_text = term.get("term", "")
                if not 0 <= a < b <= len(txt) or txt[a:b] != aspect_text:
                    raise ValueError(f"Invalid MAMS character offset at sentence {idx}: {a}:{b} {aspect_text!r}")
                aspects.append(Aspect(a, b, aspect_text, polarity))
        spans = [(a.start, a.end) for a in aspects]
        if len(spans) != len(set(spans)):
            raise ValueError(f"Repeated aspect spans at sentence {idx}")
        ordered = tuple(sorted(aspects, key=lambda a: (a.start, a.end)))
        # MAMS contains genuinely overlapping aspect spans. Keep ALL original
        # annotations for ATSA and gold-standard evaluation. The single-label
        # IOB projection for ATE is handled separately in ate_iob_projection().
        sentences.append(Sentence(txt, ordered, str(elem.get("id", idx))))
    if not sentences:
        raise ValueError(f"No MAMS sentences parsed from {path}")
    return sentences


def ate_iob_projection(aspects: tuple[Aspect, ...]) -> tuple[Aspect, ...]:
    """Deterministic maximum-cardinality non-overlapping IOB target projection.

    One single-label IOB sequence cannot represent overlapping gold spans.
    Greedy earliest-finish interval scheduling retains as many spans as
    possible (ties: earlier start, then term/polarity), independently of
    source annotation ordering. ATSA and test gold keep *all* original spans.
    No original XML or Sentence object is altered.
    """
    chosen: list[Aspect] = []
    last_end = -1
    for aspect in sorted(aspects, key=lambda a: (a.end, a.start, a.term, a.polarity)):
        if aspect.start >= last_end:
            chosen.append(aspect)
            last_end = aspect.end
    return tuple(sorted(chosen, key=lambda a: (a.start, a.end)))


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dataset_summary(splits: dict[str, list[Sentence]]) -> dict[str, Any]:
    counts = {}
    for name, rows in splits.items():
        label_counts = Counter(a.polarity for row in rows for a in row.aspects)
        omitted_by_iob = [(row.uid, len(row.aspects) - len(ate_iob_projection(row.aspects)))
                          for row in rows]
        affected = [(uid, missing) for uid, missing in omitted_by_iob if missing]
        counts[name] = {
            "sentences": len(rows), "aspect_instances": sum(len(r.aspects) for r in rows),
            "polarities": dict(sorted(label_counts.items())),
            "ate_single_iob_overlap_audit": {
                "affected_sentences": len(affected),
                "gold_aspects_not_encodable_in_one_iob_sequence": sum(n for _, n in affected),
                "example_sentence_ids_first_10": [uid for uid, _ in affected[:10]],
                "policy": "ATSA and evaluation retain ALL original spans; only ATE training labels use deterministic maximum-cardinality non-overlap projection",
            },
        }
    overlaps = {}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        # Explicit audit: text equality does not prove identical annotated sample,
        # but is a possible leakage signal. Preserve official splits unchanged.
        a = set(s.text.casefold() for s in splits[first])
        b = set(s.text.casefold() for s in splits[second])
        overlaps[f"{first}_{second}_text_groups"] = len(a & b)
    return {"splits": counts, "cross_split_duplicate_sentence_audit": overlaps,
            "policy": "official MAMS ATSA splits unchanged; no test use for model selection"}


def encode_ate_labels(offsets: list[tuple[int, int]], aspects: tuple[Aspect, ...]) -> list[int]:
    """IOB labels for tokenizer subwords; -100 masks special/padding tokens."""
    out = []
    previous_aspect = None
    for start, end in offsets:
        if end <= start:
            out.append(-100)
            previous_aspect = None
            continue
        match = next((i for i, a in enumerate(aspects) if max(start, a.start) < min(end, a.end)), None)
        if match is None:
            out.append(0)
            previous_aspect = None
        else:
            out.append(1 if match != previous_aspect else 2)
            previous_aspect = match
    return out


def decode_ate_spans(tags: list[int], offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    spans = []
    active = None
    for tag, (start, end) in zip(tags, offsets):
        if end <= start or tag in (-100, 0):
            if active is not None:
                spans.append(tuple(active))
                active = None
            continue
        if tag == 1 or active is None:
            if active is not None:
                spans.append(tuple(active))
            active = [start, end]
        else:
            active[1] = end
    if active is not None:
        spans.append(tuple(active))
    return spans


def span_scores(pred_sets: list[list[tuple]], gold_sets: list[list[tuple]]) -> dict[str, float | int]:
    """Exact-match micro precision/recall/F1 (per-sentence sets)."""
    tp = fp = fn = 0
    for predicted, expected in zip(pred_sets, gold_sets):
        p, g = set(predicted), set(expected)
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn}


class ATEDataset(Dataset):
    def __init__(self, rows: list[Sentence], tokenizer, max_length: int):
        self.rows = rows
        self.encodings = []
        for row in rows:
            enc = tokenizer(row.text, truncation=True, max_length=max_length,
                            padding="max_length", return_offsets_mapping=True)
            offsets = [tuple(o) for o in enc.pop("offset_mapping")]
            labels = encode_ate_labels(offsets, ate_iob_projection(row.aspects))
            self.encodings.append((enc, offsets, labels))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, ix):
        enc, offsets, labels = self.encodings[ix]
        data = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")}
        data["labels"] = torch.tensor(labels, dtype=torch.long)
        data["row_id"] = torch.tensor(ix, dtype=torch.long)
        return data


class ATSADataset(Dataset):
    def __init__(self, rows: list[Sentence], tokenizer, max_length: int):
        self.examples = []
        for row_ix, row in enumerate(rows):
            for a in row.aspects:
                enc = tokenizer(row.text, a.term, truncation=True,
                                max_length=max_length, padding="max_length")
                self.examples.append((row_ix, a, enc))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, ix):
        row_ix, a, enc = self.examples[ix]
        data = {k: torch.tensor(v, dtype=torch.long) for k, v in enc.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")}
        data["labels"] = torch.tensor(POLARITY_TO_ID[a.polarity], dtype=torch.long)
        data["row_id"] = torch.tensor(row_ix, dtype=torch.long)
        return data


class BertHeadModel(nn.Module):
    """Trainable BERT with Linear/BiLSTM/CNN-BiLSTM head for ATE or ATSA.

    For testing, a compatible encoder module can be injected without downloading BERT.
    """
    def __init__(self, task="ate", head="linear", model_name="google-bert/bert-base-uncased", encoder=None):
        super().__init__()
        if task not in ("ate", "atsa") or head not in ("linear", "bilstm", "cnn_bilstm"):
            raise ValueError("task=ate|atsa; head=linear|bilstm|cnn_bilstm")
        if encoder is None:
            from transformers import AutoModel
            encoder = AutoModel.from_pretrained(model_name)
        self.encoder = encoder
        h = self.encoder.config.hidden_size
        self.task, self.head = task, head
        self.dropout = nn.Dropout(0.15)
        d = h
        if head == "cnn_bilstm":
            self.conv = nn.Conv1d(h, 256, kernel_size=3, padding=1)
            d = 256
        if head in ("bilstm", "cnn_bilstm"):
            self.lstm = nn.LSTM(d, 128, batch_first=True, bidirectional=True)
            d = 256
        self.classifier = nn.Linear(d, 3)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        args = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            args["token_type_ids"] = token_type_ids
        h = self.encoder(**args).last_hidden_state
        h = self.dropout(h)
        if self.head == "cnn_bilstm":
            h = torch.relu(self.conv(h.transpose(1, 2))).transpose(1, 2)
        if self.head in ("bilstm", "cnn_bilstm"):
            h, _ = self.lstm(h)
        if self.task == "ate":
            return self.classifier(self.dropout(h))
        if self.head == "linear":
            pooled = h[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.classifier(self.dropout(pooled))


def batch_logits(model, batch, device):
    inputs = {k: v.to(device) for k, v in batch.items()
              if k in ("input_ids", "attention_mask", "token_type_ids")}
    return model(**inputs)


def task_loss(logits, labels, task):
    if task == "ate":
        return nn.functional.cross_entropy(logits.reshape(-1, 3), labels.reshape(-1), ignore_index=-100)
    return nn.functional.cross_entropy(logits, labels)


def evaluate_ate(model, dataset, batch_size, device):
    from torch.utils.data import DataLoader
    model.eval()
    pred = [[] for _ in dataset.rows]
    gold = [[(a.start, a.end) for a in r.aspects] for r in dataset.rows]
    loss_total = 0.0
    with torch.no_grad():
        for b in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            logits = batch_logits(model, b, device)
            loss = task_loss(logits, b["labels"].to(device), "ate")
            loss_total += loss.item() * len(b["row_id"])
            tags = logits.argmax(dim=-1).cpu().tolist()
            for i, indices in enumerate(tags):
                idx = int(b["row_id"][i])
                offsets = dataset.encodings[idx][1]
                pred[idx] = decode_ate_spans(indices, offsets)
    scores = span_scores(pred, gold)
    scores["loss"] = loss_total / max(len(dataset), 1)
    return scores, pred


def evaluate_atsa(model, dataset, batch_size, device):
    from torch.utils.data import DataLoader
    model.eval()
    gold, pred = [], []
    total_loss = 0.0
    with torch.no_grad():
        for b in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            logits = batch_logits(model, b, device)
            y = b["labels"].to(device)
            total_loss += task_loss(logits, y, "atsa").item() * len(y)
            gold.extend(y.cpu().tolist())
            pred.extend(logits.argmax(dim=-1).cpu().tolist())
    if not gold:
        raise ValueError("No ATSA aspects in evaluation split")
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_f1": float(f1_score(gold, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "loss": total_loss / len(gold),
        "confusion_matrix": confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            gold, pred, labels=[0, 1, 2], target_names=list(POLARITIES),
            zero_division=0, output_dict=True),
    }


def evaluate_pipeline(ate_model, atsa_model, ate_dataset, tokenizer, max_length, batch_size, device):
    """Exact-aspect-span + correct-polarity micro F1 on the untouched test set.

    ATSA is conditioned on ATE-predicted spans, NOT gold aspects.
    """
    _, predicted_spans = evaluate_ate(ate_model, ate_dataset, batch_size, device)
    gold = [[(a.start, a.end, a.polarity) for a in row.aspects] for row in ate_dataset.rows]
    pred = [[] for _ in ate_dataset.rows]
    examples = []
    for row_ix, spans in enumerate(predicted_spans):
        txt = ate_dataset.rows[row_ix].text
        for start, end in spans:
            term = txt[start:end]
            if not term.strip():
                continue
            enc = tokenizer(txt, term, truncation=True, max_length=max_length, padding="max_length")
            examples.append((row_ix, start, end, enc))
    atsa_model.eval()
    with torch.no_grad():
        for st in range(0, len(examples), batch_size):
            chunk = examples[st:st + batch_size]
            b = {k: torch.tensor([e[3][k] for e in chunk], dtype=torch.long, device=device)
                 for k in ("input_ids", "attention_mask", "token_type_ids") if k in chunk[0][3]}
            choices = atsa_model(**b).argmax(dim=-1).cpu().tolist()
            for ex, label_id in zip(chunk, choices):
                pred[ex[0]].append((ex[1], ex[2], POLARITIES[label_id]))
    return span_scores(pred, gold)


def training_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
