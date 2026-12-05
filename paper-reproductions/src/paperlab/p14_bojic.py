"""P14 BOJIC: independent annotation re-analysis tools.

Input CSV schema:
 item_id,annotator_id,source,model,dimension,round,score
Sources human or llm. 1..5 scores. No synthetic results are shipped.
Article: https://doi.org/10.1038/s41598-025-96508-3
"""
from __future__ import annotations
import csv
import hashlib
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

DIMENSIONS = ("sentiment", "political_leaning", "emotional_intensity", "sarcasm")
REQUIRED = ("item_id", "annotator_id", "source", "model", "dimension", "round", "score")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_normalized_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Normalized annotation CSV not found: {path}")
    items = []
    seen = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not set(REQUIRED).issubset(reader.fieldnames):
            raise ValueError(f"CSV must include columns: {', '.join(REQUIRED)}")
        for lineno, record in enumerate(reader, 2):
            d = {col: (record[col] or "").strip() for col in REQUIRED}
            if any(not d[c] for c in REQUIRED):
                raise ValueError(f"Missing field at line {lineno}")
            d["source"] = d["source"].lower()
            d["dimension"] = d["dimension"].lower()
            if d["source"] not in ("human", "llm"):
                raise ValueError(f"Invalid source at line {lineno}: {d['source']}")
            if d["dimension"] not in DIMENSIONS:
                raise ValueError(f"Invalid dimension at line {lineno}: {d['dimension']}")
            try:
                score = float(d["score"])
                round_value = int(d["round"])
            except ValueError as e:
                raise ValueError(f"Non-numeric score or round at line {lineno}") from e
            if not score.is_integer() or not 1 <= score <= 5:
                raise ValueError(f"Score must be integer 1..5 at line {lineno}")
            if round_value < 1:
                raise ValueError(f"Round must be positive at line {lineno}")
            if d["source"] == "human" and round_value != 1:
                raise ValueError(f"Human rows must have round=1 at line {lineno}")
            d["score"] = int(score)
            d["round"] = round_value
            unique = (d["item_id"], d["annotator_id"], d["source"], d["model"], d["dimension"], d["round"])
            if unique in seen:
                raise ValueError(f"Duplicate annotation identity at line {lineno}: {unique}")
            seen.add(unique)
            items.append(d)
    if not items:
        raise ValueError("Empty normalized CSV")
    return items


def _paired_by_item(rows: list[dict]) -> dict[str, list[int]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["item_id"]].append(row["score"])
    return dict(grouped)


def ordinal_alpha(units: dict[str, list[int]]) -> float | None:
    """Krippendorff alpha, ordinal (coincidences with marginal-weighted ordinal distance).

    Returns None when agreement is not estimable. Input: item -> rater scores (1..5).
    """
    o = [[0.0] * 5 for _ in range(5)]
    for scores in units.values():
        if len(scores) < 2:
            continue
        freq = Counter(scores)
        n = len(scores)
        for i in range(1, 6):
            for j in range(1, 6):
                o[i-1][j-1] += freq[i] * (freq[j] - (i == j)) / (n - 1)
    marginals = [sum(o[i]) for i in range(5)]
    N = sum(marginals)
    if N <= 1:
        return None
    observed, expected = 0.0, 0.0
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            lo, hi = sorted((i, j))
            # Ordinal Krippendorff distance from cumulative marginal frequencies.
            delta = sum(marginals[lo:hi+1]) - (marginals[lo] + marginals[hi]) / 2
            distance = delta * delta
            observed += o[i][j] * distance
            expected += marginals[i] * marginals[j] / (N - 1) * distance
    if expected == 0:
        return None
    return 1 - observed / expected


def icc3_1(rounds_by_item: dict[str, dict[int, int]]) -> dict:
    """Two-way mixed, consistency, single-rating ICC(3,1) for complete repeated panels.

    It is a specified analysis choice, not a claim about the source article ICC variant.
    """
    all_rounds = sorted({r for visits in rounds_by_item.values() for r in visits})
    if len(all_rounds) < 2:
        return {"icc3_1": None, "n_items": 0, "n_rounds": len(all_rounds)}
    panel = [[v[r] for r in all_rounds] for v in rounds_by_item.values() if all(r in v for r in all_rounds)]
    n, k = len(panel), len(all_rounds)
    if n < 2:
        return {"icc3_1": None, "n_items": n, "n_rounds": k}
    grand = statistics.mean(x for row in panel for x in row)
    means_rows = [statistics.mean(row) for row in panel]
    means_cols = [statistics.mean(row[j] for row in panel) for j in range(k)]
    msr = k * sum((x-grand)**2 for x in means_rows)/(n-1)
    mse = sum((panel[i][j]-means_rows[i]-means_cols[j]+grand)**2 for i in range(n) for j in range(k))/((n-1)*(k-1))
    denom = msr + (k-1) * mse
    return {"icc3_1": (msr-mse)/denom if denom else None, "n_items": n, "n_rounds": k}


def safe_corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    vx = sum((x-mx)**2 for x in xs)
    vy = sum((y-my)**2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    return sum((x-mx)*(y-my) for x,y in zip(xs,ys)) / math.sqrt(vx*vy)


def _item_means(rows: list[dict]) -> dict[str,float]:
    grouped = _paired_by_item(rows)
    return {item: statistics.mean(scores) for item,scores in grouped.items()}


def analyze(rows: list[dict]) -> dict:
    result = {"paper_doi": "10.1038/s41598-025-96508-3", "is_exact_paper_replication": False,
              "annotations": len(rows), "items": len({r['item_id'] for r in rows}),
              "human_annotators": len({r['annotator_id'] for r in rows if r['source']=='human'}),
              "llm_models": sorted({r['model'] for r in rows if r['source']=='llm'}),
              "dimensions": {}}
    for dimension in DIMENSIONS:
        data = [r for r in rows if r["dimension"] == dimension]
        if not data:
            continue
        humans = [r for r in data if r["source"] == "human"]
        llms = [r for r in data if r["source"] == "llm"]
        hmeans = _item_means(humans)
        # Do not pool all repeated prompt days for inter-model alpha.
        first_round = [r for r in llms if r["round"]==1]
        groups = {
            "n_human_annotations": len(humans),
            "n_llm_annotations": len(llms),
            "human_ordinal_alpha": ordinal_alpha(_paired_by_item(humans)),
            "llm_first_round_ordinal_alpha": ordinal_alpha(_paired_by_item(first_round)),
            "models": {}
        }
        for model in sorted({r["model"] for r in llms}):
            selected = [r for r in llms if r["model"] == model]
            lmeans = _item_means(selected)
            common = sorted(set(hmeans) & set(lmeans))
            # Do not compare unrelated items or assume human mean is ground truth.
            a = [hmeans[i] for i in common]
            b = [lmeans[i] for i in common]
            rounds = defaultdict(dict)
            for row in selected:
                # One model may have several variants/annotators; if so reject ICC pooling.
                if row["round"] in rounds[row["item_id"]]:
                    raise ValueError(f"Multiple rows per item/time for model {model}. Split model variants before analyzing")
                rounds[row["item_id"]][row["round"]] = row["score"]
            groups["models"][model] = {
                "n_annotations": len(selected), "n_paired_items": len(common),
                "llm_mean": statistics.mean(r["score"] for r in selected),
                "human_mean_on_paired_items": statistics.mean(a) if a else None,
                "mean_absolute_deviation_from_human_item_mean": statistics.mean(abs(x-y) for x,y in zip(a,b)) if a else None,
                "item_mean_pearson_r": safe_corr(a,b),
                "temporal_consistency_icc3_1": icc3_1(rounds),
            }
        result["dimensions"][dimension] = groups
    if not result["dimensions"]:
        raise ValueError("No valid dimension data to analyze")
    return result
