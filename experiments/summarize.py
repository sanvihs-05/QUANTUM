"""Quick table: mean ROC-AUC / PR-AUC per method for result folders matching a glob."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
pattern = sys.argv[1] if len(sys.argv) > 1 else "*"
for d in sorted((ROOT / "results" / "classification").glob(pattern)):
    files = sorted(d.glob("seed*.json"))
    if not files:
        continue
    recs = [json.loads(f.read_text()) for f in files]
    methods = list(recs[0]["methods"])
    print(f"\n{d.relative_to(ROOT / 'results' / 'classification')}  (seeds={len(recs)})")
    for m in methods:
        roc = [r["methods"][m]["roc_auc"] for r in recs if m in r["methods"]]
        pr = [r["methods"][m]["pr_auc"] for r in recs if m in r["methods"]]
        print(f"  {m:14s} ROC {np.mean(roc):.4f} ± {np.std(roc):.3f}   PR {np.mean(pr):.4f} ± {np.std(pr):.3f}")
