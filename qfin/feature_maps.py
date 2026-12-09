"""IQP-style quantum feature map with a bandwidth (scale) parameter.

One layer of the map is

    U_s(x) = D_s(x) H^{(x)n},   D_s(x) = exp(i s [ sum_i x_i Z_i + sum_{(i,j) in E} x_i x_j Z_i Z_j ])

and the full map applies `reps` layers to |0...0>. E is a linear chain (hardware friendly).
The scale s is the "bandwidth" of Shaydulin & Wild (2022): s -> 0 makes every state
approach |+>^n, so the fidelity kernel tends to 1 and kernel concentration is avoided.

Two implementations are provided and must agree (see tests/test_feature_map.py):
  * `statevectors`  - batched, exact numpy simulation (fast; used for noiseless / shot-only runs)
  * `qiskit_circuit` - parameterised Qiskit circuit (used for Aer noisy simulation)

Qubit ordering follows Qiskit (little-endian): qubit k is bit k of the basis-state index.
"""
from __future__ import annotations

import numpy as np


def chain_edges(n_qubits: int) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(n_qubits - 1)]


def _z_signs(n_qubits: int) -> np.ndarray:
    """(2^n, n) array of Z eigenvalues (+1 for bit 0, -1 for bit 1), little-endian."""
    idx = np.arange(2 ** n_qubits)
    bits = (idx[:, None] >> np.arange(n_qubits)[None, :]) & 1
    return 1 - 2 * bits


def _hadamard_all(states: np.ndarray, n_qubits: int) -> np.ndarray:
    """Apply H to every qubit of a batch of states, shape (N, 2^n)."""
    N = states.shape[0]
    psi = states.reshape((N,) + (2,) * n_qubits)
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    for axis in range(1, n_qubits + 1):
        psi = np.moveaxis(np.tensordot(psi, h, axes=([axis], [1])), -1, axis)
    return psi.reshape(N, -1)


def phases(X: np.ndarray, scale: float) -> np.ndarray:
    """Diagonal phase angles theta(x)_z so that D_s(x)|z> = exp(i theta_z)|z>. Shape (N, 2^n)."""
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    Z = _z_signs(n)  # (2^n, n)
    theta = X @ Z.T  # sum_i x_i z_i
    for i, j in chain_edges(n):
        theta += np.outer(X[:, i] * X[:, j], Z[:, i] * Z[:, j])
    return scale * theta


def statevectors(X: np.ndarray, scale: float, reps: int = 2, batch: int = 512) -> np.ndarray:
    """Exact feature states |phi_s(x)> for each row of X. Returns complex array (N, 2^n)."""
    X = np.asarray(X, dtype=float)
    N, n = X.shape
    out = np.empty((N, 2 ** n), dtype=complex)
    for start in range(0, N, batch):
        xb = X[start:start + batch]
        ph = np.exp(1j * phases(xb, scale))
        psi = np.zeros((xb.shape[0], 2 ** n), dtype=complex)
        psi[:, 0] = 1.0
        for _ in range(reps):
            psi = _hadamard_all(psi, n) * ph
        out[start:start + batch] = psi
    return out


def qiskit_circuit(n_qubits: int, reps: int = 2, prefix: str = "x"):
    """Parameterised Qiskit circuit equal (up to global phase) to `statevectors`.

    Parameters are the *already scaled* features s*x_i and products s*x_i*x_j, so one
    compiled circuit serves every scale: bind `angle_params(X, scale)`.
    Returns (circuit, single_params, pair_params).
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    edges = chain_edges(n_qubits)
    a = ParameterVector(f"{prefix}_a", n_qubits)
    b = ParameterVector(f"{prefix}_b", len(edges))
    qc = QuantumCircuit(n_qubits)
    for _ in range(reps):
        qc.h(range(n_qubits))
        # exp(i a Z) = RZ(-2a);  exp(i b ZZ) = RZZ(-2b)
        for i in range(n_qubits):
            qc.rz(-2 * a[i], i)
        for k, (i, j) in enumerate(edges):
            qc.rzz(-2 * b[k], i, j)
    return qc, a, b


def angle_params(X: np.ndarray, scale: float) -> np.ndarray:
    """Parameter values for `qiskit_circuit`: [s*x_i ..., s*x_i*x_j ...], shape (N, n + |E|)."""
    X = np.asarray(X, dtype=float)
    edges = chain_edges(X.shape[1])
    pairs = np.stack([X[:, i] * X[:, j] for i, j in edges], axis=1) if edges else np.zeros((len(X), 0))
    return scale * np.hstack([X, pairs])
