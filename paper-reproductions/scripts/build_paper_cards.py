"""Generate one study card per paper from the versioned manifest."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
for paper in manifest["papers"]:
    folder = root / "experiments" / paper["id"]
    folder.mkdir(parents=True, exist_ok=True)
    text = f"""# {paper['short']} — {paper['year']}

**Title:** {paper['title']}

**DOI:** https://doi.org/{paper['doi']}

**Task:** {paper['task']}

**Architecture:** {paper['architecture']}

**Original data:** {', '.join(paper['datasets'])}

**Author code:** {paper['official_code'] or 'Not verified in reviewed source PDF'}

**Status:** {paper['status']}

## Reproduction checklist

- [ ] Explain each architecture component and all relevant equations.
- [ ] Confirm dataset provenance and license.
- [ ] Verify identical train/validation/test splits and preprocessing.
- [ ] Record official author commit if available.
- [ ] Freeze dependency versions and record hardware.
- [ ] Train a tiny smoke run without reporting paper-level scores.
- [ ] Train full experiment and record seeds, hyperparameters and checkpoints.
- [ ] Evaluate using metrics appropriate for THIS paper's task.
- [ ] Compare author-reported and reproduced results without mixing datasets.
- [ ] Run ablation and analyze error cases.

The presence of this study card does not mean its architecture has been reproduced.
"""
    (folder / "README.md").write_text(text, encoding="utf-8")
print(f"Cards ready: {len(manifest['papers'])}")
