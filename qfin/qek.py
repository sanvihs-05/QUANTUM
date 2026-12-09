"""Trainable quantum embedding kernel (QEK) baseline, after Hubregtsen et al. (2022).

The IQP map of `feature_maps` is applied to per-feature-rescaled inputs x' = w * x (scale 1),
so feature i is encoded with its own bandwidth w_i and each ZZ term with w_i w_j. The weights
are trained on the training set to maximise class-balanced centred alignment of the exact
global fidelity kernel (L-BFGS-B on log w, finite-difference gradients, several starts).

Training uses the exact kernel, which favours this baseline: on hardware, alignment training
itself costs O(N^2) circuits per optimisation step. The trained map is then evaluated in the
same mode (exact / shots / Aer) as every other method.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from . import alignment as al
from . import feature_maps as fm
from . import kernels as kz


def _kernel(X, w, reps):
    psi = fm.statevectors(X * w, 1.0, reps)
    return kz.global_fidelity(psi, psi)


def train(X: np.ndarray, y: np.ndarray, reps: int = 2, starts=(0.05, 0.1, 0.2),
          max_points: int = 400, seed: int = 0, maxiter: int = 60) -> dict:
    rng = np.random.default_rng(seed)
    if len(X) > max_points:  # stratified subsample keeps training cheap at large n_train
        idx = np.concatenate([rng.choice(np.flatnonzero(y == c), max(2, int(round(max_points * np.mean(y == c)))),
                                         replace=False) for c in np.unique(y)])
        X, y = X[idx], y[idx]

    def loss(logw):
        return -al.alignment(_kernel(X, np.exp(logw), reps), y, True)

    best = None
    for s0 in starts:
        r = minimize(loss, np.full(X.shape[1], np.log(s0)), method="L-BFGS-B",
                     bounds=[(np.log(1e-3), np.log(2.0))] * X.shape[1], options={"maxiter": maxiter})
        if best is None or r.fun < best.fun:
            best = r
    return {"w": np.exp(best.x).tolist(), "alignment": float(-best.fun), "nfev": int(best.nfev)}
