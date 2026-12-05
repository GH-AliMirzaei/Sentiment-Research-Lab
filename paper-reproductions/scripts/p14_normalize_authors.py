"""P14: explicit, read-only normalization of authors' published agreement tables.

Source tables inspected in repository:
 agreement/answers_salamanca_transposed.csv (100 texts x 33 human columns)
 agreement/answers_salamanca_LLM_transposed.csv (2 metadata rows + 100 texts x 24 columns)

This is a subset of the paper's reported LLM annotations. Never assert
that these 2,400 source ratings represent all 19,200 reported LLM annotations.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'data' / 'raw' / 'p14_bojic' / 'authors_repo' / 'agreement'
DEFAULT_OUTPUT = ROOT / 'data' / 'processed' / 'p14_bojic' / 'annotations.csv'
DEFAULT_AUDIT = ROOT / 'results' / 'p14_bojic' / 'p14_author_mapping_audit.json'
COLUMNS = ('item_id', 'annotator_id', 'source', 'model', 'dimension', 'round', 'score')
DIMENSIONS = ('sentiment', 'political_leaning', 'emotional_intensity', 'sarcasm')


def _load(path: Path) -> list[list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f'Author data missing: {path}')
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.reader(f))


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _score(value: str, source: str, item: int, column: int) -> int:
    try:
        score = int(value)
    except (ValueError, TypeError):
        raise ValueError(f'Non-integer/missing {source} rating, item={item}, column={column}: {value!r}') from None
    if not 1 <= score <= 5:
        raise ValueError(f'Out-of-range {source} rating, item={item}, column={column}: {score}')
    return score


def _validate_index_header(header: list[str], expected: int, source: str) -> None:
    if len(header) != expected + 1 or header[0] != '' or header[1:] != [str(i) for i in range(expected)]:
        raise ValueError(f'{source}: unexpected column IDs; expected 0..{expected - 1}')


def normalize(human_path: Path, llm_path: Path, output_path: Path, audit_path: Path) -> dict:
    h = _load(human_path)
    l = _load(llm_path)
    if len(h) != 101 or len(l) != 103:
        raise ValueError(f'Unexpected source rows: humans={len(h)} (expected 101), LLMs={len(l)} (expected 103)')
    _validate_index_header(h[0], 33, 'human')
    _validate_index_header(l[0], 24, 'LLM')

    if l[1][0] != 'Time of test' or l[2][0] != 'Short name':
        raise ValueError('Expected LLM metadata rows Time of test and Short name')
    if len(l[1]) != 25 or len(l[2]) != 25:
        raise ValueError('Expected LLM 24 values in each metadata row')

    dates = []
    names = []
    for col in range(1, 25):
        try:
            dt = datetime.fromisoformat(l[1][col].strip())
        except ValueError:
            raise ValueError(f'Invalid author LLM test date at column {col}') from None
        dates.append(dt.date().isoformat())
        name = l[2][col].strip()
        if not name:
            raise ValueError(f'Missing model name at column {col}')
        names.append(name)
    unique_dates = sorted(set(dates))
    if len(unique_dates) != 3:
        raise ValueError(f'Expected three collection dates, got {unique_dates}')
    counts = Counter(names)
    if len(counts) != 8 or any(n != 3 for n in counts.values()):
        raise ValueError(f'Expected eight distinct LLM variants, each appearing three times: {dict(counts)}')
    for name in counts:
        cols = [i for i, n in enumerate(names) if n == name]
        if sorted(dates[i] for i in cols) != unique_dates:
            raise ValueError(f'Model {name!r} does not have each collection date exactly once')

    output_rows = []
    for index in range(100):
        human = h[index + 1]
        model = l[index + 3]
        if len(human) != 34 or len(model) != 25:
            raise ValueError(f'Unexpected column count for item {index + 1}')
        # Keep a positional ID: the author's 1..25 text numbers restart by dimension.
        text_h = human[0].strip()
        text_l = model[0].strip()
        if not text_h or text_h != text_l:
            raise ValueError(f'Human/LLM item text mismatch at global item {index + 1}')
        dimension = DIMENSIONS[index // 25]
        item_id = f'item_{index + 1:03d}'
        for col in range(1, 34):
            output_rows.append({'item_id': item_id,
                'annotator_id': f'human_{col - 1:02d}', 'source': 'human', 'model': 'human',
                'dimension': dimension, 'round': 1,
                'score': _score(human[col], 'human', index + 1, col)})
        for col in range(1, 25):
            name = names[col - 1]
            round_num = unique_dates.index(dates[col - 1]) + 1
            output_rows.append({'item_id': item_id, 'annotator_id': f'llm_{sorted(counts).index(name):02d}',
                'source': 'llm', 'model': name, 'dimension': dimension, 'round': round_num,
                'score': _score(model[col], 'LLM', index + 1, col)})

    # All 100 author item rows contain 33 human scores and 24 LLM scores.
    n_human = sum(r['source'] == 'human' for r in output_rows)
    n_llm = sum(r['source'] == 'llm' for r in output_rows)
    assert (n_human, n_llm) == (3300, 2400)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    audit = {
        'description': 'Selected author GitHub agreement CSV tables; not all study annotations',
        'is_exact_replication': False,
        'human_source': {'file': human_path.name, 'sha256': _hash(human_path)},
        'llm_source': {'file': llm_path.name, 'sha256': _hash(llm_path)},
        'num_items': 100, 'items_per_dimension': 25,
        'human_raters': 33, 'llm_variants': sorted(counts),
        'llm_dates_by_round': {str(i+1): date for i, date in enumerate(unique_dates)},
        'rows': {'human': n_human, 'llm': n_llm, 'total': len(output_rows)},
        'study_reported_llm_annotations': 19200,
        'warning': 'The two selected GitHub CSV tables have only 2,400 LLM scores, not the 19,200 reported in the paper. Do not represent their re-analysis as reproducing the full study.',
        'no_source_data_modified': True,
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return audit


def main():
    p = argparse.ArgumentParser(description='Normalize two inspected Bojic author agreement CSVs only.')
    p.add_argument('--source-dir', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--audit', type=Path, default=DEFAULT_AUDIT)
    args = p.parse_args()
    audit = normalize(args.source_dir / 'answers_salamanca_transposed.csv',
                      args.source_dir / 'answers_salamanca_LLM_transposed.csv',
                      args.output, args.audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f'Normalized CSV: {args.output}')
    print(f'Mapping audit: {args.audit}')


if __name__ == '__main__':
    main()
