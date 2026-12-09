import numpy as np
import pytest

from qfin import qaoa


def _toy(n=4, k=2, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    return qaoa.Problem(rng.normal(0.1, 0.05, n), A @ A.T * 0.01, k, 1.0, [f"a{i}" for i in range(n)])


def test_xy_mixer_preserves_feasible_subspace():
    prob = _toy(6, 3)
    q = qaoa.QAOA(prob, "xy")
    psi = q.state(np.array([0.3, 1.1, 0.7, 0.2]))
    assert np.isclose(np.linalg.norm(psi), 1)
    assert np.isclose((np.abs(psi[prob.feasible]) ** 2).sum(), 1)


@pytest.mark.parametrize("mixer", ["x", "xy"])
def test_matches_qiskit_circuit(mixer):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from qiskit.circuit.library import XXPlusYYGate, DiagonalGate

    prob = _toy(4, 2)
    q = qaoa.QAOA(prob, mixer, penalty=0.5)
    params = np.array([0.4, 0.9, 0.3, 0.6])
    qc = QuantumCircuit(4)
    if mixer == "x":
        qc.h(range(4))
    else:
        qc.initialize(q.init, range(4))
    for g, b in zip(params[:2], params[2:]):
        qc.append(DiagonalGate(list(np.exp(-1j * g * q.cost))), range(4))
        if mixer == "x":
            qc.rx(2 * b, range(4))
        else:
            for i, j in qaoa.ring_parity_edges(4):
                qc.append(XXPlusYYGate(2 * b), [i, j])  # exp(-i b (XX+YY)/2)
    ref = Statevector(qc).data
    ours = q.state(params)
    assert np.isclose(np.abs(np.vdot(ref, ours)) ** 2, 1, atol=1e-9)


def test_ratio_bounds_and_optimum():
    prob = _toy(6, 3)
    q = qaoa.QAOA(prob, "xy")
    m = q.metrics(np.zeros(2))
    assert np.isclose(m["p_feasible"], 1)
    assert np.isclose(m["ratio"], prob.ft[prob.feasible].mean())
    _, best = prob.brute_force()
    assert np.isclose(best, prob.f_max)
