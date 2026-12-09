"""Quantum and classical kernel functions.

Quantum kernels are built from two kinds of measurable quantities:

* Global fidelity   K_G(x, x') = |<phi(x)|phi(x')>|^2
  (compute-uncompute circuit, probability of the all-zeros outcome)
* Local quantities  b_k(x) = Bloch vector of qubit k's reduced state rho_k(x)
  (3 measurement settings per sample, independent of the training-set size)

From the Bloch vectors we form
* Local fidelity    K_LF(x, x') = (1/n) sum_k Tr[rho_k(x) rho_k(x')] = (1/n) sum_k (1 + b_k.b'_k) / 2
* Projected kernel  K_P(x, x')  = exp(-gamma sum_k ||rho_k(x) - rho_k(x')||_F^2)
                                = exp(-gamma/2 sum_k ||b_k - b'_k||^2)      (Huang et al., 2021)
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- quantum
def global_fidelity(psi_a: np.ndarray, psi_b: np.ndarray) -> np.ndarray:
    return np.abs(psi_a.conj() @ psi_b.T) ** 2


def bloch_vectors(psi: np.ndarray) -> np.ndarray:
    """Single-qubit Bloch vectors of each state. Returns (N, n_qubits, 3) with (x, y, z)."""
    N, dim = psi.shape
    n = int(np.log2(dim))
    t = psi.reshape((N,) + (2,) * n)
    out = np.empty((N, n, 3))
    for k in range(n):
        axis = n - k  # little-endian: qubit k is axis n-k (axis 0 is the batch)
        tk = np.moveaxis(t, axis, -1).reshape(N, -1, 2)
        rho = np.einsum("nab,nac->nbc", tk, tk.conj())
        out[:, k, 0] = 2 * rho[:, 0, 1].real
        out[:, k, 1] = -2 * rho[:, 0, 1].imag
        out[:, k, 2] = (rho[:, 0, 0] - rho[:, 1, 1]).real
    return out


def local_fidelity(b_a: np.ndarray, b_b: np.ndarray) -> np.ndarray:
    n = b_a.shape[1]
    dots = np.einsum("akc,bkc->ab", b_a, b_b)
    return 0.5 + 0.5 * dots / n


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d, 0.0)


def bloch_sq_dists(b_a: np.ndarray, b_b: np.ndarray) -> np.ndarray:
    """sum_k ||rho_k - rho'_k||_F^2 = 1/2 sum_k ||b_k - b'_k||^2."""
    return 0.5 * _sq_dists(b_a.reshape(len(b_a), -1), b_b.reshape(len(b_b), -1))


def median_gamma(sq_dists_train: np.ndarray) -> float:
    off = sq_dists_train[~np.eye(len(sq_dists_train), dtype=bool)]
    med = np.median(off[off > 0]) if np.any(off > 0) else 1.0
    return 1.0 / med


def projected(b_a: np.ndarray, b_b: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * bloch_sq_dists(b_a, b_b))


# --------------------------------------------------------------------------- classical
def rbf(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * _sq_dists(A, B))


def laplacian(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    d = np.abs(A[:, None, :] - B[None, :, :]).sum(-1)
    return np.exp(-gamma * d)


# --------------------------------------------------------------------------- post-processing
def normalize_unit_diag(K: np.ndarray, diag_a: np.ndarray, diag_b: np.ndarray) -> np.ndarray:
    """Cosine normalisation K_ij / sqrt(K_ii K_jj). Under noise this is the standard
    error-mitigation step for fidelity kernels (Hubregtsen et al., 2022)."""
    da = np.sqrt(np.clip(diag_a, 1e-12, None))
    db = np.sqrt(np.clip(diag_b, 1e-12, None))
    return K / np.outer(da, db)


def nearest_psd(K: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone (clip negative eigenvalues)."""
    Ks = 0.5 * (K + K.T)
    w, V = np.linalg.eigh(Ks)
    return (V * np.clip(w, eps, None)) @ V.T
