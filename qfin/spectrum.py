"""Kernel concentration and eigenspectrum diagnostics.

Concentration (Thanasilp et al., 2024): as qubits grow, off-diagonal fidelity-kernel values
concentrate around their mean (variance -> 0 exponentially), so a polynomial number of
shots cannot resolve them and the Gram matrix approaches the identity (global) or a
constant (local). We track mean and variance of the off-diagonal entries.

Eigenspectrum: all spectral quantities are computed on the *centred* Gram matrix
H K H (H = I - 11^T/N). Without centring, kernels whose entries are all close to one are
dominated by the trivial constant direction, which makes every effective dimension ~1 and
every leading-eigenspace overlap trivially 1.
  * effective dimension: participation ratio (sum lambda)^2 / sum lambda^2 of H K H
  * normalised spectrum lambda_i / sum(lambda) of H K H
  * preservation of an estimated kernel K^ versus the exact K:
      - kernel_alignment   centred alignment <K_c, K^_c> / (||K_c|| ||K^_c||)
      - subspace_overlap   ||U_k^T U^_k||_F^2 / k for the leading k eigenvectors of the
                           centred kernels, k = min(10, #eigenvalues holding 90% of the
                           exact centred spectrum)
      - rel_frobenius_error ||K^ - K||_F / ||K||_F
"""
from __future__ import annotations

import numpy as np


def offdiag(K: np.ndarray) -> np.ndarray:
    return K[~np.eye(len(K), dtype=bool)]


def concentration(K: np.ndarray) -> dict:
    o = offdiag(K)
    return {"offdiag_mean": float(o.mean()), "offdiag_var": float(o.var())}


def centred(K: np.ndarray) -> np.ndarray:
    n = len(K)
    H = np.eye(n) - 1.0 / n
    return H @ (0.5 * (K + K.T)) @ H


def eig_desc(K: np.ndarray):
    w, V = np.linalg.eigh(0.5 * (K + K.T))
    order = np.argsort(w)[::-1]
    return np.clip(w[order], 0, None), V[:, order]


def effective_dimension(K: np.ndarray) -> float:
    w, _ = eig_desc(centred(K))
    return float(w.sum() ** 2 / (w ** 2).sum()) if w.sum() > 0 else 0.0


def spectrum(K: np.ndarray, top: int = 50) -> list[float]:
    w, _ = eig_desc(centred(K))
    return (w / w.sum())[:top].tolist() if w.sum() > 0 else []


def preservation(K_true: np.ndarray, K_est: np.ndarray, k: int = 10, mass: float = 0.9) -> dict:
    A, B = centred(K_true), centred(K_est)
    w, U = eig_desc(A)
    _, Uh = eig_desc(B)
    cum = np.cumsum(w) / max(w.sum(), 1e-300)
    k_eff = int(min(k, np.searchsorted(cum, mass) + 1))
    ov = np.linalg.norm(U[:, :k_eff].T @ Uh[:, :k_eff]) ** 2 / k_eff
    ka = float(np.sum(A * B) / np.sqrt(np.sum(A * A) * np.sum(B * B)))
    rel = np.linalg.norm(K_est - K_true) / np.linalg.norm(K_true)
    return {"subspace_overlap": float(ov), "k_eff": k_eff, "kernel_alignment": ka,
            "rel_frobenius_error": float(rel)}
