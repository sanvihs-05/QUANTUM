"""Estimating quantum-kernel ingredients exactly, with finite shots, or under hardware noise.

Measured quantities
-------------------
* Global: compute-uncompute circuit U(x')^dag U(x); K_raw = P(outcome 0...0).
  Training Gram: N(N+1)/2 circuits (diagonal included, needed for mitigation);
  test block: N_test * N_train circuits + N_test diagonal circuits.
* Local: U(x) followed by a basis change to X, Y or Z on every qubit; one setting gives
  all n single-qubit expectations at once. 3 circuits per sample.

Modes
-----
* exact  - statevector simulation, no sampling noise.
* shots  - exact outcome probabilities + multinomial/binomial sampling with `shots`.
           Cheap, so it scales to 12 qubits.
* aer    - Qiskit Aer density-matrix simulation of the transpiled circuits under a gate
           noise model (depolarising + optional thermal relaxation), symmetric readout
           error, then sampling with `shots`. Taking exact noisy probabilities from Aer
           and sampling them is statistically identical to running Aer with `shots`,
           and much faster.

The bootstrap helpers resample the estimates (parametric bootstrap) to get per-entry
variances of the training kernels, which the noise-aware weighting uses.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import feature_maps as fm
from . import kernels as kz


@dataclass
class NoiseConfig:
    mode: str = "exact"          # exact | shots | aer
    shots: int = 1024
    p1: float = 3e-4             # 1-qubit depolarising probability (sx, x)
    p2: float = 8e-3             # 2-qubit depolarising probability (cx)
    readout: float = 1.5e-2      # symmetric readout flip probability
    t1_us: float | None = 150.0  # thermal relaxation (None disables)
    t2_us: float | None = 100.0
    time_1q_ns: float = 35.0
    time_2q_ns: float = 400.0
    bootstrap: int = 16
    batch: int = 250    # each bound circuit carries its own noise channels: keep batches small
    device: str | None = None    # calibration JSON (qfin/device.py): device-calibrated noise
    noise_scale: float = 1.0     # multiplies every device error rate (zero-noise extrapolation)

    @property
    def sampled(self) -> bool:
        return self.mode in ("shots", "aer")


@dataclass
class Estimates:
    """Raw estimates for one feature-map scale."""
    g_tr: np.ndarray             # (N, N) raw compute-uncompute probabilities, symmetric
    g_te: np.ndarray             # (M, N)
    g_diag_te: np.ndarray        # (M,)
    b_tr: np.ndarray             # (N, n, 3) Bloch vectors
    b_te: np.ndarray             # (M, n, 3)
    shots: int | None = None
    extra: dict = field(default_factory=dict)


# ============================================================================ helpers
def _bits(n: int) -> np.ndarray:
    idx = np.arange(2 ** n)
    return (idx[:, None] >> np.arange(n)[None, :]) & 1


def _readout_p0_weights(n: int, e: float) -> np.ndarray:
    """P_obs(0...0) = sum_z P(z) (1-e)^(n-|z|) e^|z|."""
    w = _bits(n).sum(1)
    return (1 - e) ** (n - w) * e ** w


def _readout_mats(n: int, cfg: "NoiseConfig") -> list[np.ndarray]:
    """Per-qubit confusion matrices R[observed, true] (qubit q = bit q of the outcome index)."""
    if cfg.device:
        from . import device as dev
        return dev.readout_matrices(dev.load(cfg.device), cfg.noise_scale)
    e = cfg.readout
    return [np.array([[1 - e, e], [e, 1 - e]])] * n


def _readout_p0_from_mats(mats: list[np.ndarray]) -> np.ndarray:
    """P_obs(0...0) = sum_z P(z) prod_q R_q[0, z_q]."""
    bits = _bits(len(mats))
    w = np.ones(len(bits))
    for q, R in enumerate(mats):
        w *= R[0, bits[:, q]]
    return w


def _apply_readout(P: np.ndarray, n: int, e) -> np.ndarray:
    """Apply independent readout error to probability vectors P (..., 2^n).
    e: symmetric flip probability, or a list of per-qubit matrices R[obs, true]."""
    mats = e if isinstance(e, list) else ([np.array([[1 - e, e], [e, 1 - e]])] * n if e > 0 else None)
    if mats is None:
        return P
    lead = P.shape[:-1]
    t = P.reshape(lead + (2,) * n)
    for q, R in enumerate(mats):
        ax = len(lead) + (n - 1 - q)  # C-order reshape: the first tensor axis is the top bit
        t = np.moveaxis(np.tensordot(t, R, axes=([ax], [1])), -1, ax)
    return t.reshape(P.shape)


def _sample_marginals(P: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    """Draw `shots` bitstrings from each row of P (N, 2^n); return per-qubit <Z> estimates (N, n)."""
    n = int(np.log2(P.shape[1]))
    bits = _bits(n)
    P = np.clip(P, 0, None)
    P = P / P.sum(1, keepdims=True)
    counts = np.stack([rng.multinomial(shots, p) for p in P])
    ones = counts @ bits
    return 1.0 - 2.0 * ones / shots


def _basis_probs_exact(psi: np.ndarray) -> dict[str, np.ndarray]:
    n = int(np.log2(psi.shape[1]))
    z = np.abs(psi) ** 2
    x = np.abs(fm._hadamard_all(psi, n)) ** 2
    phase = (-1j) ** _bits(n).sum(1)       # S^dag on every qubit
    y = np.abs(fm._hadamard_all(psi * phase, n)) ** 2
    return {"X": x, "Y": y, "Z": z}


def _bloch_from_probs(probs: dict[str, np.ndarray], shots: int | None, rng) -> np.ndarray:
    comps = []
    for basis in ("X", "Y", "Z"):
        P = probs[basis]
        if shots is None:
            n = int(np.log2(P.shape[1]))
            comps.append(1.0 - 2.0 * P @ _bits(n))
        else:
            comps.append(_sample_marginals(P, shots, rng))
    return np.stack(comps, axis=-1)


def _sym_from_upper(vals: np.ndarray, N: int) -> np.ndarray:
    iu = np.triu_indices(N)
    K = np.zeros((N, N))
    K[iu] = vals
    return K + np.triu(K, 1).T


# ============================================================================ Aer backend
@lru_cache(maxsize=None)
def _compiled(n: int, reps: int, kind: str, device: str | None = None):
    """Transpiled parameterised circuit (cached). kind: 'overlap' or a basis 'X'/'Y'/'Z'.
    With a device calibration: its native gates and directed couplings, trivial layout."""
    import qiskit_aer  # noqa: F401  (registers save_probabilities)
    from qiskit import transpile

    qa, a, b = fm.qiskit_circuit(n, reps, "p")
    params = list(a) + list(b)
    if kind == "overlap":
        qb, a2, b2 = fm.qiskit_circuit(n, reps, "q")
        qc = qa.compose(qb.inverse())
        params += list(a2) + list(b2)
    else:
        qc = qa.copy()
        if kind == "Y":
            qc.sdg(range(n))
        if kind in ("X", "Y"):
            qc.h(range(n))
    if device:
        from qiskit.transpiler import CouplingMap

        from . import device as dev
        cal = dev.load(device)
        qc = transpile(qc, basis_gates=cal["basis"], coupling_map=CouplingMap(cal["edges"]),
                       initial_layout=list(range(n)), optimization_level=1, seed_transpiler=0)
    else:
        qc = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=0)
    qc.save_probabilities(label="p")
    return qc, params


def noise_model(cfg: NoiseConfig):
    from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error

    if cfg.device:
        from . import device as dev
        return dev.noise_model_from_calibration(dev.load(cfg.device), cfg.noise_scale)
    nm = NoiseModel(basis_gates=["rz", "sx", "x", "cx"])
    e1 = depolarizing_error(cfg.p1, 1)
    e2 = depolarizing_error(cfg.p2, 2)
    if cfg.t1_us is not None and cfg.t2_us is not None:
        t1, t2 = cfg.t1_us * 1e3, cfg.t2_us * 1e3  # ns
        r1 = thermal_relaxation_error(t1, t2, cfg.time_1q_ns)
        r2 = thermal_relaxation_error(t1, t2, cfg.time_2q_ns)
        e1 = e1.compose(r1)
        e2 = e2.compose(r2.expand(r2))
    nm.add_all_qubit_quantum_error(e1, ["sx", "x"])
    nm.add_all_qubit_quantum_error(e2, ["cx"])
    return nm


def _aer_probs(n: int, reps: int, kind: str, values: np.ndarray, cfg: NoiseConfig,
               noisy: bool = True) -> np.ndarray:
    """Exact (noisy) outcome probabilities for each row of parameter values, (B, 2^n),
    computed by Qiskit Aer in a subprocess (qfin/aer_worker.py)."""
    import json
    import subprocess
    import sys
    import tempfile
    from dataclasses import asdict
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "in.npz", Path(tmp) / "out.npy"
        np.savez(inp, n=n, reps=reps, kind=kind, values=np.asarray(values, float), noisy=noisy,
                 cfg=json.dumps(asdict(cfg)))
        root = Path(__file__).resolve().parents[1]
        r = subprocess.run([sys.executable, "-m", "qfin.aer_worker", str(inp), str(out)],
                           cwd=root, capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"Aer worker failed ({r.returncode}): {r.stderr[-3000:]}")
        return np.load(out)


def _aer_probs_inprocess(n: int, reps: int, kind: str, values: np.ndarray, cfg: NoiseConfig,
                         noisy: bool = True) -> np.ndarray:
    from qiskit_aer import AerSimulator

    qc, params = _compiled(n, reps, kind, cfg.device)
    sim = AerSimulator(method="density_matrix", noise_model=noise_model(cfg) if noisy else None,
                       max_parallel_experiments=0)
    def run(chunk):
        binds = [{p: chunk[:, k].tolist() for k, p in enumerate(params)}]
        try:
            res = sim.run(qc, parameter_binds=binds).result()
            ok = res.success and len(res.results) == len(chunk)
        except MemoryError:
            ok = False
        if not ok:
            if len(chunk) <= 16:
                raise RuntimeError("Aer failed on a batch of <=16 circuits")
            h = len(chunk) // 2  # Aer's circuit loader can run out of memory: split and retry
            return np.vstack([run(chunk[:h]), run(chunk[h:])])
        return np.array([res.data(i)["p"] for i in range(len(chunk))])

    out = np.empty((len(values), 2 ** n))
    for s in range(0, len(values), cfg.batch):
        out[s:s + cfg.batch] = run(values[s:s + cfg.batch])
    return out


# ============================================================================ main entry point
def estimate(X_tr: np.ndarray, X_te: np.ndarray, scale: float, reps: int, cfg: NoiseConfig,
             rng: np.random.Generator) -> Estimates:
    n = X_tr.shape[1]
    N, M = len(X_tr), len(X_te)
    shots = cfg.shots if cfg.sampled else None

    if cfg.mode in ("exact", "shots"):
        psi_tr = fm.statevectors(X_tr, scale, reps)
        psi_te = fm.statevectors(X_te, scale, reps)
        g_tr = kz.global_fidelity(psi_tr, psi_tr)
        g_te = kz.global_fidelity(psi_te, psi_tr)
        g_diag_te = np.ones(M)
        if shots is not None:
            iu = np.triu_indices(N)
            g_tr = _sym_from_upper(rng.binomial(shots, np.clip(g_tr[iu], 0, 1)) / shots, N)
            g_te = rng.binomial(shots, np.clip(g_te, 0, 1)) / shots
            g_diag_te = rng.binomial(shots, np.ones(M)) / shots
        b_tr = _bloch_from_probs(_basis_probs_exact(psi_tr), shots, rng)
        b_te = _bloch_from_probs(_basis_probs_exact(psi_te), shots, rng)
        return Estimates(g_tr, g_te, g_diag_te, b_tr, b_te, shots)

    if cfg.mode != "aer":
        raise ValueError(f"unknown mode {cfg.mode}")

    A_tr = fm.angle_params(X_tr, scale)
    A_te = fm.angle_params(X_te, scale)
    mats = _readout_mats(n, cfg)
    w0 = _readout_p0_from_mats(mats)

    # global: train upper triangle (incl. diagonal), test block, test diagonal
    iu = np.triu_indices(N)
    pairs = np.vstack([
        np.hstack([A_tr[iu[0]], A_tr[iu[1]]]),
        np.hstack([np.repeat(A_te, N, axis=0), np.tile(A_tr, (M, 1))]),
        np.hstack([A_te, A_te]),
    ])
    p0 = _aer_probs(n, reps, "overlap", pairs, cfg) @ w0
    p0 = np.clip(p0, 0, 1)
    if shots is not None:
        p0 = rng.binomial(shots, p0) / shots
    n_tr = len(iu[0])
    g_tr = _sym_from_upper(p0[:n_tr], N)
    g_te = p0[n_tr:n_tr + M * N].reshape(M, N)
    g_diag_te = p0[n_tr + M * N:]

    # local: three basis settings per sample
    blochs = []
    for A in (A_tr, A_te):
        probs = {k: _apply_readout(_aer_probs(n, reps, k, A, cfg), n, mats) for k in "XYZ"}
        blochs.append(_bloch_from_probs(probs, shots, rng))
    return Estimates(g_tr, g_te, g_diag_te, blochs[0], blochs[1], shots)


# ============================================================================ kernels from estimates
QUANTUM_KINDS = ("global", "local", "projected")


def train_test_kernels(est: Estimates, kind: str, gamma: float | None = None):
    """Mitigated (unit-diagonal) train and test kernels. Returns (K_tr, K_te, gamma)."""
    if kind == "global":
        d_tr = np.diag(est.g_tr)
        K_tr = kz.normalize_unit_diag(est.g_tr, d_tr, d_tr)
        K_te = kz.normalize_unit_diag(est.g_te, est.g_diag_te, d_tr)
        K_tr = np.clip(K_tr, 0, 1)
        np.fill_diagonal(K_tr, 1.0)
        return K_tr, np.clip(K_te, 0, 1), None
    if kind == "local":
        K_tr = kz.local_fidelity(est.b_tr, est.b_tr)
        K_te = kz.local_fidelity(est.b_te, est.b_tr)
        d_tr, d_te = np.diag(K_tr), (0.5 + 0.5 * (est.b_te ** 2).sum((1, 2)) / est.b_te.shape[1])
        return (kz.normalize_unit_diag(K_tr, d_tr, d_tr), kz.normalize_unit_diag(K_te, d_te, d_tr), None)
    if kind == "projected":
        D_tr = kz.bloch_sq_dists(est.b_tr, est.b_tr)
        if gamma is None:
            gamma = kz.median_gamma(D_tr)
        return np.exp(-gamma * D_tr), kz.projected(est.b_te, est.b_tr, gamma), gamma
    raise ValueError(kind)


def _resample(est: Estimates, rng) -> Estimates:
    if "zne" in est.extra:  # resample both noise levels, then extrapolate (qfin/zne.py)
        from .zne import extrapolate
        e1, ec, c = est.extra["zne"]
        return extrapolate(_resample(e1, rng), _resample(ec, rng), c)
    S = est.shots
    Sb = est.extra.get("shots_bloch", S)  # shot allocation: Bloch circuits may use another budget
    N = len(est.g_tr)
    iu = np.triu_indices(N)
    g = _sym_from_upper(rng.binomial(S, np.clip(est.g_tr[iu], 0, 1)) / S, N)
    pb = np.clip((1 - est.b_tr) / 2, 0, 1)  # P(outcome 1) for each qubit/basis
    b = 1 - 2 * rng.binomial(Sb, pb) / Sb
    return Estimates(g, est.g_te, est.g_diag_te, b, est.b_te, S, extra=dict(est.extra))


def train_kernel_variance(est: Estimates, kind: str, gamma: float | None, B: int,
                          rng: np.random.Generator) -> np.ndarray | None:
    """Per-entry variance of the training kernel under re-sampling of the shot noise."""
    if est.shots is None or B <= 0:
        return None
    reps = [train_test_kernels(_resample(est, rng), kind, gamma)[0] for _ in range(B)]
    return np.var(np.stack(reps), axis=0, ddof=1)
