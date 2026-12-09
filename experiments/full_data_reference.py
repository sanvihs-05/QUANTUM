"""Context for the absolute numbers: XGBoost trained on (almost) the full datasets.

The kernel experiments use n_train = 200-600 rows because a kernel matrix needs O(N^2)
circuits. This script shows what a strong classical model reaches with all rows, so the
paper can separate "small-sample regime" from "method quality":

  * credit: 5 stratified 80/20 splits of all 30,000 rows, all 23 features, ROC-AUC (and PR-AUC)
  * fraud : 5 stratified 80/20 splits of all 284,807 rows at the natural 0.17% rate, PR-AUC
  * learning curve: the same model with n_train in {400, 2000, 10000, all}, test fixed

Writes results/full_data_reference.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from qfin import data
from qfin.stats import fast_average_precision, fast_roc_auc

ROOT = Path(__file__).resolve().parents[1]


def fit_eval(X_tr, y_tr, X_te, y_te, seed):
    spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    m = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                      n_jobs=4, random_state=seed, verbosity=0)
    m.fit(X_tr, y_tr)
    s = m.predict_proba(X_te)[:, 1]
    return fast_roc_auc(y_te, s), fast_average_precision(y_te, s)


def main():
    out = {}
    for name in ("credit", "fraud"):
        df, y = data.load_raw(name)
        X = df.to_numpy(float)
        res = {"n_rows": int(len(y)), "positive_rate": float(y.mean()), "curve": {}}
        for seed in range(5):
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
            rng = np.random.default_rng(seed)
            for n in (400, 2000, 10000, len(y_tr)):
                if n < len(y_tr):
                    # stratified subsample; guarantee >= 5 positives so the model can train
                    pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
                    k = max(5, int(round(n * y_tr.mean())))
                    idx = np.concatenate([rng.choice(pos, min(k, len(pos)), replace=False),
                                          rng.choice(neg, n - min(k, len(pos)), replace=False)])
                else:
                    idx = np.arange(len(y_tr))
                roc, pr = fit_eval(X_tr[idx], y_tr[idx], X_te, y_te, seed)
                key = "all" if n == len(y_tr) else str(n)
                res["curve"].setdefault(key, {"roc_auc": [], "pr_auc": []})
                res["curve"][key]["roc_auc"].append(roc)
                res["curve"][key]["pr_auc"].append(pr)
                print(f"{name} seed {seed} n_train={key}: ROC {roc:.4f} PR {pr:.4f}", flush=True)
        out[name] = res
    path = ROOT / "results" / "full_data_reference.json"
    path.write_text(json.dumps(out, indent=1))
    for name, res in out.items():
        for key, v in res["curve"].items():
            print(f"{name:6s} n_train={key:>6s}  ROC {np.mean(v['roc_auc']):.4f} ± {np.std(v['roc_auc'], ddof=1):.4f}"
                  f"  PR {np.mean(v['pr_auc']):.4f} ± {np.std(v['pr_auc'], ddof=1):.4f}")


if __name__ == "__main__":
    main()
