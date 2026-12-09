import numpy as np
import pytest

from qfin import alignment as al
from qfin import estimation as est
from qfin import feature_maps as fm
from qfin import kernels as kz


def _qiskit_states(X, scale, reps):
    from qiskit.quantum_info import Statevector
    qc, a, b = fm.qiskit_circuit(X.shape[1], reps)
    vals = fm.angle_params(X, scale)
    params = list(a) + list(b)
    return np.array([Statevector(qc.assign_parameters(dict(zip(params, v)))).data for v in vals])


@pytest.mark.parametrize("n", [2, 3, 5])
def test_feature_map_matches_qiskit(n):
    rng = np.random.default_rng(n)
    X = rng.normal(size=(6, n))
    ours = fm.statevectors(X, 0.7, reps=2)
    ref = _qiskit_states(X, 0.7, 2)
    # equal up to a global phase -> fidelity 1 on the diagonal of the cross-overlap
    F = np.abs(np.sum(ours.conj() * ref, axis=1)) ** 2
    assert np.allclose(F, 1, atol=1e-10)


def test_bloch_vectors_match_qiskit():
    from qiskit.quantum_info import Statevector, partial_trace, DensityMatrix
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, 3))
    psi = fm.statevectors(X, 0.9)
    b = kz.bloch_vectors(psi)
    paulis = {
        0: np.array([[0, 1], [1, 0]]), 1: np.array([[0, -1j], [1j, 0]]), 2: np.array([[1, 0], [0, -1]])}
    for s in range(4):
        for k in range(3):
            rho = partial_trace(DensityMatrix(Statevector(psi[s])), [q for q in range(3) if q != k]).data
            for c in range(3):
                assert np.isclose(np.trace(rho @ paulis[c]).real, b[s, k, c], atol=1e-10)


def test_shot_estimates_are_unbiased_ish():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 4))
    exact = est.estimate(X, X[:5], 0.5, 2, est.NoiseConfig(mode="exact"), rng)
    shots = est.estimate(X, X[:5], 0.5, 2, est.NoiseConfig(mode="shots", shots=20000), rng)
    assert np.abs(exact.g_tr - shots.g_tr).max() < 0.03
    assert np.abs(exact.b_tr - shots.b_tr).max() < 0.05


def test_noiseless_aer_matches_exact():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 3))
    cfg = est.NoiseConfig(mode="aer", shots=1024, p1=0, p2=0, readout=0, t1_us=None)
    vals = fm.angle_params(X, 0.6)
    P = est._aer_probs(3, 2, "overlap", np.hstack([vals, vals[::-1]]), cfg, noisy=False)
    psi = fm.statevectors(X, 0.6)
    exact = np.abs(np.sum(psi.conj() * psi[::-1], axis=1)) ** 2
    assert np.allclose(P[:, 0], exact, atol=1e-8)
    Pz = est._aer_probs(3, 2, "Y", vals, cfg, noisy=False)
    assert np.allclose(Pz, est._basis_probs_exact(psi)["Y"], atol=1e-8)


def test_noise_lowers_fidelity_diagonal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3, 3))
    e = est.estimate(X, X, 0.5, 2, est.NoiseConfig(mode="aer", shots=100000), rng)
    assert np.all(np.diag(e.g_tr) < 0.99)


def test_alignment_perfect_and_balanced():
    y = np.array([0] * 8 + [1] * 2)
    ys = np.where(y == 1, 1.0, -1.0)
    K = np.outer(ys, ys)
    assert np.isclose(al.alignment(K, y, True), 1.0)
    assert np.isclose(al.alignment(K, y, False), 1.0)
    w = al.sample_weights(y)
    assert np.isclose(w[y == 1].sum(), 0.5) and np.isclose(w.sum(), 1.0)


def test_combination_prefers_aligned_kernel_and_noise_shrinks():
    rng = np.random.default_rng(0)
    y = (rng.random(60) < 0.2).astype(int)
    ys = np.where(y == 1, 1.0, -1.0)
    good = 0.5 * np.outer(ys, ys) + 0.5 * np.eye(60) + 1.0
    X = rng.normal(size=(60, 3))
    bad = kz.rbf(X, X, 1.0)
    out = al.combine_weights([good, bad], y, noise_aware=False)
    assert out["mu"][0] > 0.9
    out2 = al.combine_weights([good, bad], y, variances=[np.full((60, 60), 10.0), None])
    assert out2["rho"][0] < 0.5 and out2["rho"][1] == 1.0


def test_spectrum_is_centred():
    """A constant offset must not change centred spectral metrics; identical kernels are perfectly preserved."""
    from qfin import spectrum as sp
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(40, 5))
    K = Z @ Z.T
    K_shift = K + 50.0                       # adds a dominant constant direction
    assert abs(sp.effective_dimension(K) - sp.effective_dimension(K_shift)) < 1e-8
    assert 4.0 < sp.effective_dimension(K) <= 5.0 + 1e-9   # rank 5 (minus centring)
    p = sp.preservation(K, K_shift)
    assert p["kernel_alignment"] > 1 - 1e-10 and p["subspace_overlap"] > 1 - 1e-8
    p2 = sp.preservation(K, np.eye(40))
    assert p2["kernel_alignment"] < 0.6
