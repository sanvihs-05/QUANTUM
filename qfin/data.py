"""Datasets and per-seed preprocessing.

* credit - UCI "Default of Credit Card Clients" (Yeh & Lien, 2009): 30,000 clients,
           23 features, ~22.1% default. OpenML id 42477.
* fraud  - ULB "Credit Card Fraud Detection" (Dal Pozzolo et al., 2015): 284,807
           transactions, PCA features V1..V28 + Amount, 0.172% fraud. OpenML id 1597.
* bank   - UCI "Bank Marketing" (Moro et al., 2014): 45,211 clients, 16 attributes, 11.7%
           subscribe a term deposit. OpenML id 1461. The call duration (V12) is dropped: it is
           only known after the call and makes the task trivial (UCI documentation).
* german - UCI "Statlog German Credit" (Hofmann, 1994): 1,000 applicants, 20 attributes,
           30% bad credit risk. OpenML id 31.
bank and german are the public datasets of Miyabe et al. (2023). Categorical attributes are
one-hot encoded.

Quantum kernels are O(N^2) circuits, so every seed draws a stratified subsample. Fraud
is too rare to subsample at its natural rate (300 rows would hold ~0.5 frauds), so
negatives are undersampled to a fixed positive rate (`fraud_prevalence`, default 5%).
PR-AUC depends strongly on that rate: always report it next to the numbers.

Preprocessing per seed (no test leakage): choose test rows first; fit StandardScaler ->
PCA(n_qubits) -> StandardScaler on an unlabeled pool drawn from the remaining rows; clip to
+-clip. Training rows are drawn from the same non-test rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

PRIMARY_METRIC = {"credit": "roc_auc", "fraud": "pr_auc", "bank": "roc_auc", "german": "roc_auc"}
DATASETS = tuple(PRIMARY_METRIC)


PARQUET = {
    "credit": "https://openml.org/datasets/0004/42477/dataset_42477.pq",
    "fraud": "https://openml.org/datasets/0000/1597/dataset_1597.pq",
    "bank": "https://openml.org/datasets/0000/1461/dataset_1461.pq",
    "german": "https://openml.org/datasets/0000/0031/dataset_31.pq",
}
TARGET = {"credit": "y", "fraud": "Class", "bank": "Class", "german": "class"}
POSITIVE = {"credit": "1", "fraud": "1", "bank": "2", "german": "bad"}
DROP = {"credit": ["id"], "fraud": ["Time"], "bank": ["V12"], "german": []}


def load_raw(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Full dataset as (features DataFrame, binary labels {0,1}). Cached under data/raw/."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{name}.pq"
    if not path.exists():
        import urllib.request

        urllib.request.urlretrieve(PARQUET[name], path)
    df = pd.read_parquet(path)
    y = (df.pop(TARGET[name]).astype(str).str.strip("'\" ") == POSITIVE[name]).astype(int).to_numpy()
    df = df.drop(columns=DROP[name])
    cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if cat:
        df = pd.get_dummies(df, columns=cat, dtype=float)
    if name == "fraud":
        df["Amount"] = np.log1p(df["Amount"].astype(float))
    return df.astype(float), y


@dataclass
class Split:
    X_tr: np.ndarray      # quantum-ready features (n_qubits columns)
    X_te: np.ndarray
    y_tr: np.ndarray
    y_te: np.ndarray
    F_tr: np.ndarray      # all original (standardised) features, for full-feature baselines
    F_te: np.ndarray
    explained_variance: float
    prevalence_tr: float
    prevalence_te: float


def _draw(idx_pos, idx_neg, n, prevalence, rng):
    n_pos = int(round(n * prevalence))
    n_pos = min(max(n_pos, 2), len(idx_pos))
    pos = rng.choice(idx_pos, n_pos, replace=False)
    neg = rng.choice(idx_neg, n - n_pos, replace=False)
    return np.concatenate([pos, neg])


def _univariate_rank(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Feature order by univariate separability |ROC-AUC - 0.5| on the *training* rows only."""
    from sklearn.metrics import roc_auc_score

    sep = np.array([abs(roc_auc_score(y, Z[:, j]) - 0.5) if np.ptp(Z[:, j]) > 0 else 0.0
                    for j in range(Z.shape[1])])
    return np.argsort(-sep)


def make_split(name: str, n_qubits: int, n_train: int, n_test: int, seed: int,
               fraud_prevalence: float = 0.05, pool_size: int = 20000, clip: float = 4.0,
               features: str = "pca", test_prevalence: float | None = None) -> Split:
    """features:
    pca     StandardScaler -> PCA(n_qubits) -> StandardScaler (unsupervised, fit on pool)
    qpca    QuantileTransformer(normal) -> PCA -> StandardScaler (robust to heavy tails / ordinals)
    select  QuantileTransformer(normal) -> top-n_qubits features by univariate train AUC
            (labels of the training rows only) -> StandardScaler
    test_prevalence: positive rate of the test set (default: the training rate). Use the
            natural rate (e.g. 0.00172 for fraud) to evaluate a model trained on an
            undersampled set under deployment conditions.
    """
    from sklearn.preprocessing import QuantileTransformer

    X, y = load_raw(name)
    X = X.to_numpy()
    rng = np.random.default_rng(seed)
    prevalence = fraud_prevalence if name == "fraud" else y.mean()

    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    te = _draw(pos, neg, n_test, prevalence if test_prevalence is None else test_prevalence, rng)
    rest = np.setdiff1d(np.arange(len(y)), te)
    pos_r, neg_r = rest[y[rest] == 1], rest[y[rest] == 0]
    tr = _draw(pos_r, neg_r, n_train, prevalence, rng)
    pool = rng.choice(rest, min(pool_size, len(rest)), replace=False)

    s1 = StandardScaler().fit(X[pool])
    if features == "pca":
        t1 = s1
    else:
        t1 = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                 random_state=seed).fit(X[pool])
    Zp = t1.transform(X[pool])
    if features in ("pca", "qpca"):
        red = PCA(n_components=n_qubits, random_state=seed).fit(Zp)
        reduce = red.transform
        explained = float(red.explained_variance_ratio_.sum())
    elif features == "select":
        cols = _univariate_rank(t1.transform(X[tr]), y[tr])[:n_qubits]
        reduce = lambda Z: Z[:, cols]  # noqa: E731
        explained = float(len(cols) / X.shape[1])
    else:
        raise ValueError(features)
    s2 = StandardScaler().fit(reduce(Zp))

    def q(rows):
        return np.clip(s2.transform(reduce(t1.transform(X[rows]))), -clip, clip)

    rng.shuffle(tr)
    rng.shuffle(te)
    return Split(
        X_tr=q(tr), X_te=q(te), y_tr=y[tr], y_te=y[te],
        F_tr=s1.transform(X[tr]), F_te=s1.transform(X[te]),
        explained_variance=explained,
        prevalence_tr=float(y[tr].mean()), prevalence_te=float(y[te].mean()),
    )
