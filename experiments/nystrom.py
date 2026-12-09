"""Nystrom-approximated global kernels: O((N + M) m) circuits instead of O(N^2 + M N).

The global fidelity kernel needs one compute-uncompute circuit per pair, N(N+1)/2 + M N + M per
bandwidth, which dominates the circuit budget (the Bloch-vector kernels need only 3 (N + M)).
With m landmark training points L (stratified random, the same for every bandwidth):

    W = K(L, L)  m(m+1)/2 circuits,   C = K(X_tr \\ L, L)  (N - m) m,   C_te = K(X_te, L)  M m
    K_tr ~ C W^+ C^T,   K_te ~ C_te W^+ C^T,   then unit-diagonal normalisation and clipping to [0, 1].

W^+ is a truncated pseudo-inverse: eigenvalues below the spectral norm of the shot noise,
2 sqrt(m) sigma (sigma^2 = mean binomial variance of the off-diagonal entries; Wigner semicircle
edge), are dropped; with exact kernels below 1e-8 lambda_max. The noise-aware variance of the
approximated kernel is a parametric bootstrap that resamples W and C.

Compared, all at 1024 shots: NAMS-QK with full global kernels, NAMS-QK with Nystrom global kernels
(m landmarks), and the Bloch-only combination (ms_local), which needs no pairwise circuit at all.

    python -m experiments.nystrom --dataset credit --n-train 400 1000 2000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qfin import alignment as al  # noqa: E402
from qfin import data, models  # noqa: E402
from qfin import estimation as est  # noqa: E402
from qfin import feature_maps as fm  # noqa: E402
from qfin import kernels as kz  # noqa: E402
from qfin.models import score  # noqa: E402

OUT = ROOT / "results" / "nystrom"


def _pinv(W, shots):
    W = (W + W.T) / 2
    lam, V = np.linalg.eigh(W)
    if shots:
        off = W[~np.eye(len(W), dtype=bool)]
        sigma = np.sqrt(np.mean(np.clip(off * (1 - off), 0, None)) / shots)
        tau = max(2 * np.sqrt(len(W)) * sigma, 1e-8 * lam.max())
    else:
        tau = 1e-8 * lam.max()
    keep = lam > tau
    return (V[:, keep] / lam[keep]) @ V[:, keep].T, int(keep.sum())


def nystrom_kernels(W, C_tr, C_te, shots):
    """C_tr: (N, m) for all training rows (landmark rows equal W). Unit-diagonal train/test kernels."""
    P, rank = _pinv(W, shots)
    K_tr = C_tr @ P @ C_tr.T
    K_te = C_te @ P @ C_tr.T
    d_tr = np.clip(np.diag(K_tr), 1e-12, None)
    d_te = np.clip(np.einsum("ij,jk,ik->i", C_te, P, C_te), 1e-12, None)
    K_tr = np.clip(K_tr / np.sqrt(np.outer(d_tr, d_tr)), 0, 1)
    np.fill_diagonal(K_tr, 1.0)
    K_te = np.clip(K_te / np.sqrt(np.outer(d_te, d_tr)), 0, 1)
    return K_tr, K_te, rank


def sample_nystrom(G_tr, G_te, L, shots, rng):
    """Shot-sampled W, C_tr, C_te from exact fidelities. G_tr: (N, N) exact, G_te: (M, N)."""
    m = len(L)
    W = G_tr[np.ix_(L, L)]
    C_tr, C_te = G_tr[:, L].copy(), G_te[:, L].copy()
    if shots:
        iu = np.triu_indices(m)
        W = est._sym_from_upper(rng.binomial(shots, np.clip(W[iu], 0, 1)) / shots, m)
        C_tr = rng.binomial(shots, np.clip(C_tr, 0, 1)) / shots
        C_tr[L] = W  # landmark rows are the W circuits, not new ones
        C_te = rng.binomial(shots, np.clip(C_te, 0, 1)) / shots
    return W, C_tr, C_te


def resample_nystrom(W, C_tr, C_te, L, shots, rng):
    m = len(L)
    iu = np.triu_indices(m)
    W2 = est._sym_from_upper(rng.binomial(shots, np.clip(W[iu], 0, 1)) / shots, m)
    C2 = rng.binomial(shots, np.clip(C_tr, 0, 1)) / shots
    C2[L] = W2
    return W2, C2, C_te


def landmarks(y, m, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    k = min(max(2, int(round(m * len(pos) / len(y)))), len(pos))
    return np.sort(np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, m - k, replace=False)]))


def rel_err(K_hat, K, w):
    D, Kc = al.center(K_hat - K, w), al.center(K, w)
    return al.inner_w(D, D, w) / al.inner_w(Kc, Kc, w)


def run(a, n_train, seed):
    sp = data.make_split(a.dataset, a.qubits, n_train, a.n_test, seed, a.fraud_prevalence, features="select")
    y, metric = sp.y_tr, data.PRIMARY_METRIC[a.dataset]
    folds = models._folds(y, 3, seed)
    N, M = len(sp.X_tr), len(sp.X_te)
    w = al.sample_weights(y, True)
    rng = np.random.default_rng([seed, n_train, 7])
    S = a.shots
    ms = [m for m in a.landmarks if m < N]
    Ls = {m: landmarks(y, m, np.random.default_rng([seed, m])) for m in ms}

    bloch, full, nys = {}, {}, {m: {} for m in ms}
    diag = {"full": {}, **{f"nys{m}": {} for m in ms}}
    for s in a.scales:
        psi_tr, psi_te = fm.statevectors(sp.X_tr, s, a.reps), fm.statevectors(sp.X_te, s, a.reps)
        G_tr, G_te = kz.global_fidelity(psi_tr, psi_tr), kz.global_fidelity(psi_te, psi_tr)
        # Bloch-vector kernels (shared by every design)
        e = est.Estimates(G_tr, G_te, np.ones(M),
                          est._bloch_from_probs(est._basis_probs_exact(psi_tr), S, rng),
                          est._bloch_from_probs(est._basis_probs_exact(psi_te), S, rng), S)
        iu = np.triu_indices(N)
        e.g_tr = est._sym_from_upper(rng.binomial(S, np.clip(G_tr[iu], 0, 1)) / S, N)
        e.g_te = rng.binomial(S, np.clip(G_te, 0, 1)) / S
        for kind in ("local", "projected"):
            K_tr, K_te, g = est.train_test_kernels(e, kind)
            bloch[(kind, s)] = (K_tr, K_te, est.train_kernel_variance(e, kind, g, a.bootstrap, rng))
        K_tr, K_te, _ = est.train_test_kernels(e, "global")
        full[("global", s)] = (K_tr, K_te, est.train_kernel_variance(e, "global", None, a.bootstrap, rng))
        diag["full"][f"{s:g}"] = float(rel_err(K_tr, G_tr, w))
        for m in ms:
            L = Ls[m]
            W, C_tr, C_te = sample_nystrom(G_tr, G_te, L, S, rng)
            K_tr, K_te, rank = nystrom_kernels(W, C_tr, C_te, S)
            reps = [nystrom_kernels(*resample_nystrom(W, C_tr, C_te, L, S, rng), S)[0] for _ in range(a.bootstrap)]
            nys[m][("global", s)] = (K_tr, K_te, np.var(np.stack(reps), axis=0, ddof=1))
            diag[f"nys{m}"][f"{s:g}"] = {"rel_err": float(rel_err(K_tr, G_tr, w)), "rank": rank}
        print(f"[{a.dataset} n{n_train}] seed {seed} scale {s:g} done", flush=True)

    n_bloch = 3 * (N + M) * len(a.scales)
    rec = {"seed": seed, "n_train": N, "n_test": M, "diagnostics": diag, "designs": {}}

    def fit(name, qk, methods, circuits):
        r = {"circuits": int(circuits)}
        for meth in methods:
            s_te, _ = models.run_quantum(meth, qk, y, metric, folds)
            r[meth] = {"roc_auc": score("roc_auc", sp.y_te, s_te), "pr_auc": score("pr_auc", sp.y_te, s_te)}
        rec["designs"][name] = r
        print(f"[{a.dataset} n{n_train}] seed {seed} {name:8s} circuits {circuits:>10d} " +
              " ".join(f"{k} {r[k][metric]:.4f}" for k in methods), flush=True)

    fit("local", bloch, ["ms_local"], n_bloch)
    fit("full", {**bloch, **full}, ["nams_qk", "ms_global"],
        n_bloch + (N * (N + 1) // 2 + M * N + M) * len(a.scales))
    for m in ms:
        fit(f"nys{m}", {**bloch, **nys[m]}, ["nams_qk", "ms_global"],
            n_bloch + (m * (m + 1) // 2 + (N - m) * m + M * m) * len(a.scales))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(data.DATASETS), required=True)
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--n-train", type=int, nargs="+", default=[400, 1000, 2000])
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--landmarks", type=int, nargs="+", default=[25, 50, 100, 200])
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--fraud-prevalence", type=float, default=0.05)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.025, 0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--bootstrap", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for n in a.n_train:
        for seed in a.seeds:
            path = OUT / f"{a.dataset}_q{a.qubits}_n{n}_s{a.shots}_seed{seed}.json"
            if path.exists():
                continue
            t0 = time.time()
            rec = run(a, n, seed)
            rec["config"] = vars(a)
            rec["seconds"] = time.time() - t0
            path.write_text(json.dumps(rec, default=float))


if __name__ == "__main__":
    main()
