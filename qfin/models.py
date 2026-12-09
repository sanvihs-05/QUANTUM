"""Classifiers and the method registry.

Every kernel method is an SVC with a precomputed kernel and class_weight='balanced'.
Hyper-parameters (C, and the scale for the bandwidth-optimised baselines) are picked by
stratified inner cross-validation on the training set with the dataset's primary metric
(ROC-AUC for credit, PR-AUC for fraud). The test set is never used for any selection.

Method names
------------
Proposed
  nams_qk        multi-scale {global fidelity, local fidelity, projected} quantum kernels; weights
                 proportional to class-balanced centred alignment (after unit-variance
                 normalisation of each base kernel), shrunk by the noise-aware (Wiener) factor
Quantum baselines (bandwidth-optimised, Shaydulin & Wild 2022; scale chosen by CV)
  bw_global      global fidelity kernel
  bw_projected   projected (local Gaussian) kernel
Ablations
  ms_qp          as nams_qk but weights from the alignment-maximising QP (Cortes et al. 2012)
                 instead of alignment-proportional weights
  ms_kta         as nams_qk but ordinary (unbalanced) alignment
  ms_cbkta       as nams_qk without noise-aware weighting
  ms_uniform     equal weights over the same base kernels
  ms_global      nams_qk restricted to global kernels
  ms_local       nams_qk restricted to local kernels
  ms_rbf_cbkta   classical analogue: multi-scale RBF + Laplacian kernels, class-balanced alignment
Closest prior work (Miyabe et al. 2023, quantum MKL for financial classification), the same
base-kernel pool as nams_qk so that only the weighting rule differs
  mkl_cent       centred alignment, Cortes et al. alignf QP (unbalanced, no noise factor)
  mkl_sdp        uncentred alignment maximisation (Lanckriet-type SDP/QCQP)
  mkl_proj       greedy projection onto the uncentred target kernel
  (their AVE rule is ms_uniform)
Trainable quantum embedding (Hubregtsen et al. 2022)
  qek            global fidelity kernel of the IQP map on per-feature-rescaled inputs w * x, with
                 w trained to maximise class-balanced centred alignment on the training set
Extension
  nams_hybrid    nams_qk base set plus the classical multi-scale RBF/Laplacian kernels
                 (quantum-classical MKL, cf. Ghukasyan et al. 2023) with the same weighting
Classical baselines
  rbf_svm        RBF SVC, gamma and C by CV
  logreg         logistic regression (balanced)
  xgboost        XGBoost on the same n_qubits selected features
  xgboost_full   XGBoost on all original features (reference upper bound for the subsample)
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from . import alignment as al
from . import kernels as kz

C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
PROPOSED = "nams_qk"
QUANTUM_BASELINES = ("bw_global", "bw_projected")
QK_ALL = ("global", "local", "projected")
ABLATIONS = ("ms_qp", "ms_kta", "ms_cbkta", "ms_uniform", "ms_global", "ms_local", "ms_rbf_cbkta")
CLASSICAL = ("rbf_svm", "logreg", "xgboost", "xgboost_full")
EXTENSIONS = ("nams_hybrid",)
PRIOR_MKL = ("mkl_cent", "mkl_sdp", "mkl_proj")
TRAINED = ("qek",)
ALL_METHODS = (PROPOSED,) + QUANTUM_BASELINES + ABLATIONS + CLASSICAL + EXTENSIONS + PRIOR_MKL + TRAINED


def score(metric: str, y, s) -> float:
    return float(roc_auc_score(y, s) if metric == "roc_auc" else average_precision_score(y, s))


def _folds(y, k=3, seed=0):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def _svc(C):
    return SVC(C=C, kernel="precomputed", class_weight="balanced")


def cv_score_kernel(K: np.ndarray, y: np.ndarray, C: float, metric: str, folds) -> float:
    vals = []
    for a, b in folds:
        clf = _svc(C).fit(K[np.ix_(a, a)], y[a])
        vals.append(score(metric, y[b], clf.decision_function(K[np.ix_(b, a)])))
    return float(np.mean(vals))


def select_and_fit(cands: dict, y_tr, metric, folds) -> tuple[np.ndarray, dict]:
    """cands: name -> (K_tr, K_te). Picks (candidate, C) by inner CV, refits on all of train.
    Returns test decision scores and the chosen settings."""
    best = (-np.inf, None, None)
    for name, (K_tr, _) in cands.items():
        for C in C_GRID:
            s = cv_score_kernel(K_tr, y_tr, C, metric, folds)
            if s > best[0]:
                best = (s, name, C)
    _, name, C = best
    K_tr, K_te = cands[name]
    clf = _svc(C).fit(K_tr, y_tr)
    return clf.decision_function(K_te), {"choice": name, "C": C, "cv": best[0]}


def combined(bases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray | None]], y_tr,
             balanced=True, noise_aware=True, uniform=False, solver="qp"):
    """bases: list of (name, K_tr, K_te, train-variance). Returns (K_tr, K_te, info).

    Each base kernel is first rescaled to unit (weighted) feature-space variance,
    sum_i w_i Kc_ii = 1, so that weights compare contributions on an equal footing (otherwise
    a nearly constant kernel, e.g. a global kernel at a tiny bandwidth, needs a huge weight to
    matter and dominates the normalised weight vector). Variances are rescaled accordingly.
    """
    w = al.sample_weights(y_tr, balanced)
    scaled = []
    for name, K_tr, K_te, var in bases:
        c = float(w @ np.diag(al.center(K_tr, w)))
        c = c if c > 1e-12 else 1.0
        # test kernels are scaled lazily below (no copies: large natural-rate test sets)
        scaled.append((name, K_tr / c, (K_te, c), None if var is None else var / c ** 2))
    bases = scaled
    names = [b[0] for b in bases]
    if uniform:
        mu = np.full(len(bases), 1.0 / len(bases))
        info = {"mu": mu}
    else:
        info = al.combine_weights([b[1] for b in bases], y_tr, balanced=balanced,
                                  variances=[b[3] for b in bases], noise_aware=noise_aware,
                                  solver=solver)
        mu = info["mu"]
    K_tr = sum(m * b[1] for m, b in zip(mu, bases))
    K_te = 0
    for m, b in zip(mu, bases):  # same arithmetic as sum(m * (K_te / c)), one temporary at a time
        K_te = K_te + m * (b[2][0] / b[2][1])
    K_tr = kz.nearest_psd(K_tr)
    weights = {n: float(m) for n, m in zip(names, mu) if m > 1e-6}
    extra = {k: {n: float(v) for n, v in zip(names, info[k])} for k in ("rho", "alignment") if k in info}
    return K_tr, K_te, {"weights": weights, **extra}


def classical_bases(X_tr, X_te, factors=(0.25, 0.5, 1.0, 2.0, 4.0)):
    D = kz._sq_dists(X_tr, X_tr)
    g0 = kz.median_gamma(D)
    out = []
    for f in factors:
        out.append((f"rbf_x{f}", kz.rbf(X_tr, X_tr, f * g0), kz.rbf(X_te, X_tr, f * g0), None))
    L = np.abs(X_tr[:, None] - X_tr[None]).sum(-1)
    gl = 1.0 / np.median(L[L > 0])
    for f in factors:
        out.append((f"lap_x{f}", kz.laplacian(X_tr, X_tr, f * gl), kz.laplacian(X_te, X_tr, f * gl), None))
    return out


def run_classical(name, split, metric, folds, seed):
    X_tr, X_te, y_tr = split.X_tr, split.X_te, split.y_tr
    if name == "rbf_svm":
        g0 = kz.median_gamma(kz._sq_dists(X_tr, X_tr))
        cands = {f"gamma_x{f}": (kz.rbf(X_tr, X_tr, f * g0), kz.rbf(X_te, X_tr, f * g0))
                 for f in (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0)}
        return select_and_fit(cands, y_tr, metric, folds)
    if name == "ms_rbf_cbkta":
        K_tr, K_te, info = combined(classical_bases(X_tr, X_te), y_tr, solver="proportional")
        s, sel = select_and_fit({"combined": (K_tr, K_te)}, y_tr, metric, folds)
        return s, {**sel, **info}
    if name == "logreg":
        best = (-np.inf, None)
        for C in (0.01, 0.1, 1.0, 10.0):
            vals = []
            for a, b in folds:
                m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X_tr[a], y_tr[a])
                vals.append(score(metric, y_tr[b], m.decision_function(X_tr[b])))
            if np.mean(vals) > best[0]:
                best = (np.mean(vals), C)
        m = LogisticRegression(C=best[1], class_weight="balanced", max_iter=2000).fit(X_tr, y_tr)
        return m.decision_function(X_te), {"C": best[1], "cv": best[0]}
    if name in ("xgboost", "xgboost_full"):
        from xgboost import XGBClassifier

        A_tr, A_te = (split.F_tr, split.F_te) if name == "xgboost_full" else (X_tr, X_te)
        spw = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

        def make(depth):
            return XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
                                 scale_pos_weight=spw, eval_metric="logloss",
                                 random_state=seed, n_jobs=4, verbosity=0)

        best = (-np.inf, None)
        for depth in (2, 3, 4):
            vals = []
            for a, b in folds:
                m = make(depth).fit(A_tr[a], y_tr[a])
                vals.append(score(metric, y_tr[b], m.predict_proba(A_tr[b])[:, 1]))
            if np.mean(vals) > best[0]:
                best = (np.mean(vals), depth)
        m = make(best[1]).fit(A_tr, y_tr)
        return m.predict_proba(A_te)[:, 1], {"max_depth": best[1], "cv": best[0]}
    raise ValueError(name)


def run_quantum(name, qk: dict, y_tr, metric, folds, classical=None):
    """qk: (kind, scale) -> (K_tr, K_te, var_tr). classical: output of classical_bases (hybrid)."""
    def bases(kinds):
        return [(f"{k}@{s:g}", *v) for (k, s), v in sorted(qk.items()) if k in kinds]

    if name == "qek":
        K_tr, K_te, _ = qk[("qek", 0)]
        return select_and_fit({"qek": (K_tr, K_te)}, y_tr, metric, folds)

    if name.startswith("bw_"):
        kind = name[3:]
        cands = {f"{kind}@{s:g}": v[:2] for (k, s), v in sorted(qk.items()) if k == kind}
        return select_and_fit(cands, y_tr, metric, folds)

    if name == "nams_hybrid":
        K_tr, K_te, info = combined(bases(QK_ALL) + list(classical), y_tr, solver="proportional")
        s, sel = select_and_fit({"combined": (K_tr, K_te)}, y_tr, metric, folds)
        return s, {**sel, **info}

    P = "proportional"
    cfg = {
        "nams_qk": dict(kinds=QK_ALL, balanced=True, noise_aware=True, solver=P),
        "ms_qp": dict(kinds=QK_ALL, balanced=True, noise_aware=True, solver="qp"),
        "ms_kta": dict(kinds=QK_ALL, balanced=False, noise_aware=True, solver=P),
        "ms_cbkta": dict(kinds=QK_ALL, balanced=True, noise_aware=False, solver=P),
        "ms_uniform": dict(kinds=QK_ALL, uniform=True),
        "ms_global": dict(kinds=("global",), balanced=True, noise_aware=True, solver=P),
        "ms_local": dict(kinds=("local", "projected"), balanced=True, noise_aware=True, solver=P),
        "mkl_cent": dict(kinds=QK_ALL, balanced=False, noise_aware=False, solver="qp"),
        "mkl_sdp": dict(kinds=QK_ALL, balanced=False, noise_aware=False, solver="sdp"),
        "mkl_proj": dict(kinds=QK_ALL, balanced=False, noise_aware=False, solver="proj"),
    }[name]
    kinds = cfg.pop("kinds")
    K_tr, K_te, info = combined(bases(kinds), y_tr, **cfg)
    s, sel = select_and_fit({"combined": (K_tr, K_te)}, y_tr, metric, folds)
    return s, {**sel, **info}
