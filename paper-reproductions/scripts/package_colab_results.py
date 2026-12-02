"""Package reproducibility artifacts only; NEVER model weights or raw data."""
from __future__ import annotations
import argparse
import csv
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

def cmd(args):
    run=Path(args.run_dir)
    source=run/'metrics.json'
    if not source.is_file():
        raise SystemExit(f'Missing metrics JSON: {source}')
    metrics=json.loads(source.read_text(encoding='utf-8'))
    if metrics.get('reproduction_level', '').strip().lower() == 'official':
        raise SystemExit('Check reproduction provenance manually before labelling an official run.')
    import torch
    try:
        import transformers
        tversion=transformers.__version__
    except ImportError:
        tversion=None
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
    except Exception:
        commit='not-captured'
    environment={
       'paper_id':'p02_sdgcn', 'reproduction_level':metrics['reproduction_level'],
       'git_commit':commit, 'python':sys.version.split()[0],
       'platform':platform.platform(), 'torch':torch.__version__,
       'transformers':tversion, 'cuda_available':torch.cuda.is_available(),
       'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       'dataset_hashes_sha256':metrics.get('split_sha256',{}),
       'warning':'This is an architecture-inspired baseline, not the published SD-GCN implementation.'}
    labels=['negative','neutral','positive']
    cm=metrics['test_metrics'].get('confusion_matrix')
    with zipfile.ZipFile(args.output,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('metrics.json',json.dumps(metrics,indent=2,ensure_ascii=False))
        z.writestr('environment.json',json.dumps(environment,indent=2,ensure_ascii=False))
        if cm:
            import io
            output=io.StringIO(); writer=csv.writer(output)
            writer.writerow(['actual/predicted',*labels]); [writer.writerow([lab,*row]) for lab,row in zip(labels,cm)]
            z.writestr('confusion_matrix.csv',output.getvalue())
        m=metrics['test_metrics']
        z.writestr('SUMMARY.md',f"""# P02 — SD-GCN-inspired run (our results)

- Reproduction level: {metrics['reproduction_level']}
- Git commit: {commit}
- Dataset: train={metrics['data_counts']['train']}, valid={metrics['data_counts']['valid']}, test={metrics['data_counts']['test']}
- Test accuracy: {m['accuracy']*100:.2f}%
- Test macro-F1: {m['macro_f1']*100:.2f}%
- Seed: {metrics['seed']}

DO NOT compare these values directly with Table 3 until the official split/preprocessing/F1 convention have been matched.
No raw dataset, model checkpoints or personal credentials are included.
""")
    print(f'Created: {args.output}')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-dir',required=True)
    ap.add_argument('--output',required=True)
    cmd(ap.parse_args())
