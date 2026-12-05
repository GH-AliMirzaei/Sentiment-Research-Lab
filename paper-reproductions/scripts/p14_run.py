"""P14 BOJIC CLI. No model training required: independent annotation analysis."""
from __future__ import annotations
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from paperlab.p14_bojic import sha256_file, load_normalized_csv, analyze, REQUIRED

RAW = ROOT / 'data' / 'raw' / 'p14_bojic'
PROCESSED = ROOT / 'data' / 'processed' / 'p14_bojic'
RESULTS = ROOT / 'results' / 'p14_bojic'
SOURCE_FILES = {'.csv', '.tsv', '.xlsx', '.xls', '.sav', '.json', '.jsonl', '.parquet'}


def audit_raw(folder: Path) -> dict:
    if not folder.is_dir():
        raise FileNotFoundError(f"Raw data folder not found: {folder}. See P14 docs.")
    found = []
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in SOURCE_FILES:
            continue
        item = {"path": path.relative_to(folder).as_posix(), "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path)}
        if path.suffix.lower() in ('.csv', '.tsv'):
            with path.open('r', encoding='utf-8-sig', newline='', errors='replace') as f:
                delimiter = '\t' if path.suffix.lower()=='.tsv' else ','
                reader = csv.reader(f, delimiter=delimiter)
                item['header'] = next(reader, [])
        found.append(item)
    if not found:
        raise FileNotFoundError(f"No data files in {folder}. Download author OSF/GitHub data first (see notes).")
    return {"source": "user-downloaded source files (not modified)", "files": found,
            "note": "Inventory does not imply annotations are normalized or analyzed."}


def report_md(result: dict) -> str:
    lines = ["# P14 – Human vs LLM Annotation Re-analysis", "",
             "**This is an independent re-analysis of supplied annotations, not a verified exact reproduction.**", "",
             f"- Input SHA256: `{result['input_sha256']}`",
             f"- Total rows: {result['annotations']}",
             f"- Unique item IDs: {result['items']}",
             f"- Human annotators: {result['human_annotators']}",
             f"- LLM model variants: {', '.join(result['llm_models'])}", "",
             "Inter-rater alpha is ordinal; repeat-time ICC is ICC(3,1) (explicit assumption);",
             "human item means are *reference judgments*, not definitive gold labels.", ""]
    for name, data in result['dimensions'].items():
        lines += [f"## {name}", "", f"- Human ordinal alpha: {data['human_ordinal_alpha']}",
                  f"- LLM first-round ordinal alpha: {data['llm_first_round_ordinal_alpha']}", "",
                  "| Model | Paired items | MAE vs human mean | Pearson r | ICC(3,1) |",
                  "|---|---:|---:|---:|---:|"]
        for model, s in data['models'].items():
            def fmt(v): return f"{v:.4f}" if isinstance(v, (int,float)) else 'N/A'
            lines.append(f"| {model} | {s['n_paired_items']} | {fmt(s['mean_absolute_deviation_from_human_item_mean'])} | {fmt(s['item_mean_pearson_r'])} | {fmt(s['temporal_consistency_icc3_1']['icc3_1'])} |")
        lines.append('')
    lines += ["## Reproducibility / caveats", "",
              "- The 2025 paper studies 100 texts, 33 humans, 8 LLM variants, 4 dimensions, 3 LLM time points.",
              "- Paper-specific SPSS t-tests, ANOVAs and all 1000 simulations are not claimed to be reproduced by this package.",
              "- Do not upload raw human annotation data, API keys, or OSF private material to GitHub."]
    return '\n'.join(lines) + '\n'


def main():
    p=argparse.ArgumentParser(description='P14 BOJIC data audit and independent annotation analysis')
    p.add_argument('--mode', choices=('check','prepare','analyze'),required=True)
    p.add_argument('--raw-dir',type=Path,default=RAW)
    p.add_argument('--input',type=Path,default=PROCESSED/'annotations.csv')
    args=p.parse_args()
    if args.mode == 'check':
        completed=subprocess.run([sys.executable,'-m','pytest','-q',str(ROOT/'tests'/'test_p14_bojic.py')])
        raise SystemExit(completed.returncode)
    if args.mode == 'prepare':
        details=audit_raw(args.raw_dir)
        RESULTS.mkdir(parents=True,exist_ok=True)
        path=RESULTS/'p14_source_inventory.json'
        path.write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(details,ensure_ascii=False,indent=2))
        print(f"Inventory saved: {path}. Next: map author's actual columns into normalized annotations.csv.")
        return
    rows=load_normalized_csv(args.input)
    report=analyze(rows)
    report['input_sha256']=sha256_file(args.input)
    RESULTS.mkdir(parents=True,exist_ok=True)
    json_path=RESULTS/'p14_bojic_real_annotations_seed42_metrics.json'
    md_path=RESULTS/'p14_bojic_real_annotations_seed42_report.md'
    json_path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    md_path.write_text(report_md(report),encoding='utf-8')
    print(json.dumps({"rows":len(rows),"dimensions":list(report['dimensions']),"models":report['llm_models'],
                      "metrics":str(json_path),"report":str(md_path)},indent=2))
    print('No Git push performed; review results and their scientific validity first.')

if __name__ == '__main__': main()
