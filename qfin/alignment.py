"""Class-balanced centred kernel-target alignment and noise-aware kernel weighting.

Notation: base kernels K_1..K_M on the training set, labels y in {-1,+1}, sample weights w
(sum w = 1).

Class-balanced weights   w_i = 1 / (2 n_{c(i)})  -> each class carries total weight 1/2,
so the 78% majority in credit default (or 90%+ in fraud) no longer dominates the
alignment target y y^T. Uniform weights (w_i = 1/N) give ordinary centred alignment.

Weighted centring        Kc = (I - 1 w^T) K (I - w 1^T)   (centres the feature map at the
                                                            weighted mean)
Weighted inner product   <A, B>_w = sum_ij w_i w_j A_ij B_ij

Alignment-maximising combination (Cortes, Mohri & Rostamizadeh, 2012):
    mu* = argmin_{mu >= 0} mu^T M mu - 2 mu^T a,  M_ml = <Kc_m, Kc_l>_w,  a_m = <Kc_m, yy^T>_w
which maximises the alignment of sum_m mu_m K_m; mu* is then normalised to sum 1.

Noise-aware weighting. An estimated kernel K^_m = K_m + E_m carries estimation noise E_m
(finite shots, plus gate noise left over after mitigation). With per-entry variance
v_m,ij, the noise energy is  N_m = sum_ij w_i w_j v_m,ij, and the signal energy is
S_m = max(||Kc^_m||_w^2 - N_m, 0). Each weight is shrunk by the Wiener factor
    rho_m = S_m / (S_m + N_m)
so that kernels whose finite-shot estimates are dominated by noise (e.g. concentrated
global fidelity kernels at many qubits) are down-weighted. With exact kernels rho_m = 1 and
the method reduces to plain class-balanced alignment.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def sample_weights(y: np.ndarray, balanced: bool = True) -> np.ndarray:
    y = np.asarray(y)
    if not balanced:
        return np.full(len(y), 1.0 / len(y))
    classes, counts = np.unique(y, return_counts=True)
    w = np.empty(len(y))
    for c, n in zip(classes, counts):
        w[y == c] = 1.0 / (len(classes) * n)
    return w


def center(K: np.ndarray, w: np.ndarray) -> np.ndarray:
    m = K @ w  # (K w)_i
    return K - m[:, None] - m[None, :] + w @ m


def inner_w(A: np.ndarray, B: np.ndarray, w: np.ndarray) -> float:
    """Weighted Frobenius inner product <A, B>_w."""
    return float(w @ (A * B) @ w)


def signed(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    return np.where(y == np.max(y), 1.0, -1.0)


def alignment(K: np.ndarray, y: np.ndarray, balanced: bool = True) -> float:
    """(Class-balanced) centred kernel-target alignment of a single kernel."""
    w = sample_weights(y, balanced)
    ys = signed(y)
    Kc = center(K, w)
    T = np.outer(ys, ys)
    Tc = center(T, w)
    den = np.sqrt(inner_w(Kc, Kc, w) * inner_w(Tc, Tc, w))
    return inner_w(Kc, Tc, w) / den if den > 0 else 0.0


def noise_energy(var: np.ndarray, w: np.ndarray) -> float:
    return float(w @ var @ w)


def combine_weights(
    kernels: list[np.ndarray],
    y: np.ndarray,
    balanced: bool = True,
    variances: list[np.ndarray] | None = None,
    noise_aware: bool = True,
    jitter: float = 1e-10,
    solver: str = "qp",
    ridge: float = 1.0,
) -> dict:
    """Compute non-negative combination weights for base kernels (training-set Gram matrices).

    Returns dict with 'mu' (sum to 1), 'mu_kta' (before noise shrinkage), 'rho' (Wiener factors),
    'alignment' per base kernel.

    Solvers: "proportional" (NAMS-QK), "qp" (Cortes et al. 2012 alignf), "ridge", and the two
    uncentred rules of Miyabe et al. (2023): "sdp" and "proj" (see `prior_mkl_weights`).
    """
    if solver in ("sdp", "proj"):
        v = prior_mkl_weights(kernels, y, solver)
        return {"mu": v, "mu_kta": v, "rho": np.ones(len(kernels)),
                "alignment": np.array([alignment(K, y, balanced) for K in kernels])}
    w = sample_weights(y, balanced)
    ys = signed(y)
    T = np.outer(ys, ys)
    Kcs = [center(K, w) for K in kernels]
    M = np.array([[inner_w(A, B, w) for B in Kcs] for A in Kcs])
    a = np.array([inner_w(A, T, w) for A in Kcs])

    if solver == "proportional":
        # mu_m proportional to the (positive part of the) alignment of each base kernel
        v = np.clip(a / np.sqrt(np.clip(np.diag(M), 1e-300, None)), 0, None)
    else:
        # "qp": alignment-maximising QP (Cortes et al. 2012). "ridge": the same QP with a
        # ridge term lambda*I, lambda = ridge * mean(diag M), which shrinks the (often sparse,
        # high-variance) QP solution towards alignment-proportional weights.
        lam = ridge * float(np.mean(np.diag(M))) if solver == "ridge" else 0.0
        Mr = M + (lam + jitter * np.trace(M) / max(len(M), 1)) * np.eye(len(M))
        L = np.linalg.cholesky(Mr)
        v, _ = nnls(L.T, np.linalg.solve(L, a))
    if v.sum() <= 0:  # every kernel anti-aligned: fall back to the best single kernel
        v = np.zeros(len(kernels))
        v[int(np.argmax(a / np.sqrt(np.diag(M))))] = 1.0
    mu_kta = v / v.sum()

    rho = np.ones(len(kernels))
    if noise_aware and variances is not None:
        for m, (Kc, var) in enumerate(zip(Kcs, variances)):
            if var is None:
                continue
            N = noise_energy(var, w)
            S = max(inner_w(Kc, Kc, w) - N, 0.0)
            rho[m] = S / (S + N) if (S + N) > 0 else 0.0
    mu = mu_kta * rho
    if mu.sum() <= 0:
        mu = mu_kta
    mu = mu / mu.sum()

    return {
        "mu": mu,
        "mu_kta": mu_kta,
        "rho": rho,
        "alignment": np.array([alignment(K, y, balanced) for K in kernels]),
    }


def prior_mkl_weights(kernels: list[np.ndarray], y: np.ndarray, rule: str,
                      max_iter: int = 100, tol: float = 1e-4) -> np.ndarray:
    """Uncentred weighting rules of Miyabe et al. (2023, arXiv:2312.00260), target
    (K_y)_ij = 1 if y_i = y_j else 0, Frobenius inner products.

    sdp   Lanckriet-type alignment maximisation; with w >= 0 it is the QCQP
          max_w q^T w  s.t. w^T S w <= 1, w >= 0  (q_i = <K_i, K_y>, S_ij = <K_i, K_j>),
          whose solution direction is argmin_{v >= 0} v^T S v - 2 q^T v (solved by NNLS).
    proj  greedy projection: starting from R = K_y, repeatedly add the base kernel whose unit-
          norm version has the largest inner product with the residual, subtract that
          projection, stop when the residual no longer decreases by more than `tol`
          (relative); weights are normalised at the end. (Our reading of their Eq. 20.)
    Returns weights summing to one.
    """
    y = np.asarray(y)
    Ky = (y[:, None] == y[None, :]).astype(float)
    if rule == "sdp":
        S = np.array([[float(np.sum(A * B)) for B in kernels] for A in kernels])
        q = np.array([float(np.sum(A * Ky)) for A in kernels])
        L = np.linalg.cholesky(S + 1e-10 * np.trace(S) / len(S) * np.eye(len(S)))
        v, _ = nnls(L.T, np.linalg.solve(L, q))
    elif rule == "proj":
        norms = np.array([np.linalg.norm(K) for K in kernels])
        U = [K / n for K, n in zip(kernels, norms)]
        v = np.zeros(len(kernels))
        R = Ky.copy()
        r = np.linalg.norm(R)
        for _ in range(max_iter):
            c = np.array([float(np.sum(Ui * R)) for Ui in U])
            i = int(np.argmax(c))
            if c[i] <= 0:
                break
            R_new = R - c[i] * U[i]
            r_new = np.linalg.norm(R_new)
            if r - r_new < tol * r:
                break
            v[i] += c[i] / norms[i]
            R, r = R_new, r_new
    else:
        raise ValueError(rule)
    if v.sum() <= 0:
        v = np.full(len(kernels), 1.0)
    return v / v.sum()
