"""Statistics across seeds.

* mean_ci          mean and 95% t-interval over seeds
* paired_tests     proposed vs. each comparator over seeds: paired t-test, Wilcoxon
                   signed-rank, mean difference with 95% t-interval, Holm-adjusted p-values
* paired_bootstrap test-set resampling CI for the mean (over seeds) metric difference;
                   stratified resampling of each seed's test set, paired across methods

Note on power: with 5 seeds the smallest attainable two-sided Wilcoxon p-value is 0.0625,
so the paired t-test and the bootstrap interval carry the inferential weight; Wilcoxon is
reported for robustness only.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from scipy.stats import rankdata


def fast_roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney statistic (average ranks for ties) == sklearn's value."""
    r = rankdata(s)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fast_average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision with sklearn's convention (one threshold per distinct score)."""
    o = np.argsort(-s, kind="mergesort")
    ys, ss = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tps = np.cumsum(ys)[last]
    prec = tps / (last + 1)
    rec = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def score(metric: str, y, s) -> float:
    y, s = np.asarray(y), np.asarray(s, float)
    return fast_roc_auc(y, s) if metric == "roc_auc" else fast_average_precision(y, s)


def mean_ci(vals, level=0.95) -> tuple[float, float, float]:
    v = np.asarray(vals, float)
    m = v.mean()
    if len(v) < 2:
        return m, np.nan, np.nan
    h = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    out, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def paired_tests(per_seed: dict[str, list[float]], reference: str) -> dict:
    ref = np.asarray(per_seed[reference])
    res, pt = {}, {}
    for name, vals in per_seed.items():
        if name == reference:
            continue
        d = ref - np.asarray(vals)
        m, lo, hi = mean_ci(d)
        t_p = stats.ttest_rel(ref, vals).pvalue if np.any(d != 0) else 1.0
        try:
            w_p = stats.wilcoxon(ref, vals).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            w_p = np.nan
        res[name] = {"diff": m, "diff_lo": lo, "diff_hi": hi, "t_p": float(t_p), "wilcoxon_p": float(w_p)}
        pt[name] = float(t_p)
    for name, p in holm(pt).items():
        res[name]["t_p_holm"] = p
    return res


def paired_bootstrap(y_by_seed: list[np.ndarray], s_ref: list[np.ndarray], s_other: list[np.ndarray],
                     metric: str, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    point = np.mean([score(metric, y, a) - score(metric, y, b) for y, a, b in zip(y_by_seed, s_ref, s_other)])
    diffs = np.empty(B)
    for i in range(B):
        acc = []
        for y, a, b in zip(y_by_seed, s_ref, s_other):
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
            acc.append(score(metric, y[idx], a[idx]) - score(metric, y[idx], b[idx]))
        diffs[i] = np.mean(acc)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)
