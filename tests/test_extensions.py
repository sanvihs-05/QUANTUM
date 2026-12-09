"""Tests for the extensions: theory checks (README section 3.11), prior-work MKL rules, ZNE,
device-calibrated noise, QEK, Nystrom kernels and shot allocation."""
import json

import numpy as np
import pytest

from qfin import alignment as al
from qfin import estimation as est
from qfin import feature_maps as fm
from qfin import kernels as kz


def _noisy_kernels(N=30, S=64, R=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N, 4))
    psi = fm.statevectors(X, 0.3, 2)
    K = kz.global_fidelity(psi, psi)
    y = (rng.random(N) < 0.3).astype(int)
    y[:2] = [0, 1]
    w = al.sample_weights(y, True)
    iu = np.triu_indices(N, 1)
    draws = []
    for _ in range(R):
        Kh = np.eye(N)
        Kh[iu] = rng.binomial(S, K[iu]) / S
        Kh[(iu[1], iu[0])] = Kh[iu]
        draws.append(Kh)
    var = K * (1 - K) / S
    np.fill_diagonal(var, 0)
    return K, np.array(draws), w, var


def test_prop1_debiased_signal_energy_and_noise_bound():
    K, D, w, var = _noisy_kernels()
    Kc = al.center(K, w)
    S_true = al.inner_w(Kc, Kc, w)
    E2 = np.array([al.inner_w(*(2 * [al.center(Kh - K, w)]), w) for Kh in D])
    N_c = E2.mean()                       # centred noise energy (Monte Carlo)
    N_unc = al.noise_energy(var, w)       # what NAMS-QK uses: w^T Var w
    hat = np.array([al.inner_w(*(2 * [al.center(Kh, w)]), w) for Kh in D])
    assert abs(hat.mean() - N_c - S_true) < 0.02 * S_true      # E||K^_c||^2 = ||K_c||^2 + N
    assert N_c <= N_unc * 1.01                                  # centring is a w-orthogonal projection
    assert N_unc < 1.5 * N_c                                     # ... removing only a small part


def test_prop2_wiener_factor_minimises_mse():
    K, D, w, _ = _noisy_kernels(S=16)
    Kc = al.center(K, w)
    S = al.inner_w(Kc, Kc, w)
    N = np.mean([al.inner_w(*(2 * [al.center(Kh - K, w)]), w) for Kh in D])
    rhos = np.linspace(0.5, 1.0, 101)
    Dc = [al.center(Kh, w) for Kh in D[:800]]
    mse = [np.mean([al.inner_w(r * A - Kc, r * A - Kc, w) for A in Dc]) for r in rhos]
    assert abs(rhos[int(np.argmin(mse))] - S / (S + N)) < 0.02
    assert min(mse) < np.mean([al.inner_w(A - Kc, A - Kc, w) for A in Dc])


def test_prop3_neyman_allocation_is_optimal():
    from experiments.shot_allocation import neyman
    rng = np.random.default_rng(1)
    g = list(range(8))
    n = {k: int(rng.integers(100, 100000)) for k in g}
    A = {k: float(rng.random() ** 3) for k in g}
    B = 1e6 * sum(n.values())
    S = neyman(n, A, B)
    obj = sum(A[k] / S[k] for k in g)
    assert sum(n[k] * S[k] for k in g) <= B
    assert np.isclose(obj, sum(np.sqrt(A[k] * n[k]) for k in g) ** 2 / B, rtol=1e-4)  # closed form
    uni = sum(A.values()) * sum(n.values()) / B
    assert obj <= uni
    for _ in range(200):  # no feasible perturbation does better
        z = {k: S[k] * np.exp(0.2 * rng.normal()) for k in g}
        f = B / sum(n[k] * z[k] for k in g)
        assert sum(A[k] / (f * z[k]) for k in g) >= obj * (1 - 1e-9)


def test_zne_removes_linear_bias_and_variance_factor():
    from qfin.zne import extrapolate
    rng = np.random.default_rng(0)
    x0 = {k: rng.random(s) for k, s in (("g_tr", (5, 5)), ("g_te", (3, 5)), ("g_diag_te", (3,)),
                                         ("b_tr", (5, 2, 3)), ("b_te", (3, 2, 3)))}
    a = {k: rng.normal(size=v.shape) for k, v in x0.items()}

    def at(lam):
        return est.Estimates(*(x0[k] + a[k] * lam for k in ("g_tr", "g_te", "g_diag_te", "b_tr", "b_te")), 100)

    e = extrapolate(at(0.01), at(0.03), 3.0)
    assert np.allclose(e.g_tr, x0["g_tr"]) and np.allclose(e.b_te, x0["b_te"])
    z1, z3 = rng.normal(size=(2, 200000))
    assert np.isclose(np.var((3 * z1 - z3) / 2), 2.5, rtol=0.02)


def test_prior_mkl_rules_pick_the_target_kernel():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    Ky = (y[:, None] == y[None]).astype(float)
    noise = [kz.rbf(X, X, 0.5) for X in rng.normal(size=(3, 40, 3))]
    for rule in ("sdp", "proj"):
        v = al.prior_mkl_weights([noise[0], Ky + 0.01 * noise[1], noise[2]], y, rule)
        assert np.isclose(v.sum(), 1) and np.all(v >= 0) and np.argmax(v) == 1


def test_device_noise_model_matches_calibration(tmp_path):
    from qiskit.quantum_info import average_gate_fidelity

    from qfin import device as dev
    cal = dev.load(dev.DEVICE_DIR / "fake_sherbrooke_chain6.json")
    for R in dev.readout_matrices(cal):
        assert np.allclose(R.sum(0), 1)
    nm = dev.noise_model_from_calibration(cal)
    from qiskit_aer.noise import thermal_relaxation_error
    for q, Q in enumerate(cal["qubits"]):
        err = nm._local_quantum_errors["sx"][(q,)]
        # total infidelity = reported gate error, unless relaxation alone exceeds it (as in Aer's
        # NoiseModel.from_backend: then only the relaxation channel is kept), e.g. a qubit with T2 = 16 us
        relax = 1 - average_gate_fidelity(thermal_relaxation_error(
            Q["t1_us"] * 1e3, Q["t2_us"] * 1e3, Q["t_1q_ns"]).to_quantumchannel())
        target = max(Q["sx_error"], relax)
        assert np.isclose(1 - average_gate_fidelity(err.to_quantumchannel()), target, rtol=0.02, atol=1e-6)
    for key, G in cal["gates2q"].items():
        a, c = map(int, key.split(","))
        err = nm._local_quantum_errors[cal["gate2q"]][(a, c)]
        Qa, Qc = cal["qubits"][a], cal["qubits"][c]
        r2 = thermal_relaxation_error(Qc["t1_us"] * 1e3, Qc["t2_us"] * 1e3, G["t_ns"]).expand(
            thermal_relaxation_error(Qa["t1_us"] * 1e3, Qa["t2_us"] * 1e3, G["t_ns"]))
        target = max(G["error"], 1 - average_gate_fidelity(r2.to_quantumchannel()))
        assert np.isclose(1 - average_gate_fidelity(err.to_quantumchannel()), target, rtol=0.02)


def test_device_readout_is_applied_per_qubit():
    rng = np.random.default_rng(0)
    n = 3
    P = rng.dirichlet(np.ones(2 ** n), size=4)
    mats = [np.array([[1 - a, b], [a, 1 - b]]) for a, b in rng.uniform(0, 0.1, size=(n, 2))]
    Q = est._apply_readout(P, n, mats)
    bits = est._bits(n)
    ref = np.zeros_like(P)  # brute force: P_obs(o) = sum_t P(t) prod_q R_q[o_q, t_q]
    for o in range(2 ** n):
        for t in range(2 ** n):
            ref[:, o] += P[:, t] * np.prod([mats[q][bits[o, q], bits[t, q]] for q in range(n)])
    assert np.allclose(Q, ref)
    inv = [np.linalg.inv(R) for R in mats]
    assert np.allclose(est._apply_readout(Q, n, inv), P)  # hardware mitigation inverts it


def test_qek_increases_alignment():
    from qfin import qek
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] + 0.3 * rng.normal(size=60) > 0).astype(int)
    r = qek.train(X, y, starts=(0.1,), maxiter=15)
    base = al.alignment(qek._kernel(X, np.full(3, 0.1), 2), y, True)
    assert r["alignment"] >= base


def test_nystrom_is_exact_with_all_landmarks():
    from experiments.nystrom import nystrom_kernels
    rng = np.random.default_rng(0)
    psi_tr = fm.statevectors(rng.normal(size=(12, 3)), 0.4, 2)
    psi_te = fm.statevectors(rng.normal(size=(5, 3)), 0.4, 2)
    G, Gt = kz.global_fidelity(psi_tr, psi_tr), kz.global_fidelity(psi_te, psi_tr)
    K_tr, K_te, rank = nystrom_kernels(G, G, Gt, None)
    assert np.allclose(K_tr, G, atol=1e-6)
    # test rows: exact only where the test state lies in the span of the training features
    assert K_te.shape == (5, 12) and np.all((K_te >= 0) & (K_te <= 1))


def test_resample_uses_bloch_shot_budget():
    rng = np.random.default_rng(0)
    b = rng.uniform(-0.5, 0.5, size=(50, 2, 3))
    g = np.eye(50)
    base = dict(g_tr=g, g_te=g[:3], g_diag_te=np.ones(3), b_tr=b, b_te=b[:3])
    lo = est.Estimates(**base, shots=64, extra={"shots_bloch": 16})
    hi = est.Estimates(**base, shots=64, extra={"shots_bloch": 4096})
    v_lo = np.var([est._resample(lo, rng).b_tr for _ in range(50)], axis=0).mean()
    v_hi = np.var([est._resample(hi, rng).b_tr for _ in range(50)], axis=0).mean()
    assert v_lo > 50 * v_hi
