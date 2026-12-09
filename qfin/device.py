"""Device-calibrated noise: per-qubit / per-edge calibration of a real IBM device.

`extract_calibration` reads a snapshot of an IBM backend's calibration (a `qiskit-ibm-runtime`
fake backend, e.g. FakeSherbrooke, which ships real calibration data), chooses the best
linear chain of n physical qubits, and writes a small JSON file:

    {"backend": ..., "physical_qubits": [...], "basis": ["rz", "sx", "x", "ecr"],
     "edges": [[a, b], ...]           directed native 2-qubit gates on the chain (virtual labels)
     "qubits": [{"t1_us", "t2_us", "p01", "p10", "sx_error", "x_error", "t_1q_ns"}, ...],
     "gates2q": {"a,b": {"error", "t_ns"}}}

Only this function needs qiskit-ibm-runtime. `noise_model_from_calibration` (used inside the
Aer worker) rebuilds an Aer noise model from the JSON with qiskit-aer only: for every gate a
thermal-relaxation channel for its duration, composed with a depolarising channel whose
strength makes the total average gate infidelity equal to the reported gate error (the same
construction as Aer's `NoiseModel.from_backend`). Readout errors are asymmetric per qubit and
applied to the exact output distributions in numpy (`readout_matrices`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEVICE_DIR = ROOT / "data" / "device"


# ============================================================================ extraction
def _chains(adj: dict[int, set[int]], n: int):
    """All simple paths with n nodes (each undirected path once)."""
    out = []

    def dfs(path):
        if len(path) == n:
            if path[0] < path[-1]:
                out.append(tuple(path))
            return
        for nb in adj[path[-1]]:
            if nb not in path:
                dfs(path + [nb])

    for q in adj:
        dfs([q])
    return out


def extract_calibration(backend_name: str, n: int, out: Path | None = None) -> Path:
    from qiskit_ibm_runtime import fake_provider

    b = getattr(fake_provider, backend_name)()
    t = b.target
    props = b.properties()
    g2 = next(g for g in ("ecr", "cz", "cx") if g in t.operation_names)
    err2 = {k: v.error for k, v in t[g2].items() if v is not None and v.error is not None}
    adj: dict[int, set[int]] = {q: set() for q in range(b.num_qubits)}
    for (a, c) in err2:
        adj[a].add(c)
        adj[c].add(a)

    def ro(q):
        return t["measure"][(q,)].error or 0.0

    def edge_err(a, c):
        return min(err2.get((a, c), np.inf), err2.get((c, a), np.inf))

    best, best_cost = None, np.inf
    for ch in _chains(adj, n):
        cost = sum(edge_err(a, c) for a, c in zip(ch, ch[1:])) + sum(ro(q) for q in ch)
        if np.isfinite(cost) and cost < best_cost:
            best, best_cost = ch, cost
    if best is None:
        raise RuntimeError(f"no {n}-qubit chain on {backend_name}")
    phys = list(best)
    v = {p: i for i, p in enumerate(phys)}

    qubits = []
    for p in phys:
        qp = t.qubit_properties[p]
        t1, t2 = qp.t1 * 1e6, qp.t2 * 1e6
        p01 = props.qubit_property(p).get("prob_meas1_prep0", (ro(p),))[0]
        p10 = props.qubit_property(p).get("prob_meas0_prep1", (ro(p),))[0]
        qubits.append({"t1_us": t1, "t2_us": min(t2, 2 * t1), "p01": p01, "p10": p10,
                       "sx_error": t["sx"][(p,)].error, "x_error": t["x"][(p,)].error,
                       "t_1q_ns": t["sx"][(p,)].duration * 1e9})
    edges, gates2q = [], {}
    for a, c in zip(phys, phys[1:]):
        for (u, w) in ((a, c), (c, a)):
            if (u, w) in err2:
                edges.append([v[u], v[w]])
                gates2q[f"{v[u]},{v[w]}"] = {"error": err2[(u, w)], "t_ns": t[g2][(u, w)].duration * 1e9}
    cal = {"backend": b.name, "n": n, "physical_qubits": phys, "basis": ["rz", "sx", "x", g2],
           "gate2q": g2, "edges": edges, "qubits": qubits, "gates2q": gates2q,
           "chain_cost": best_cost}
    out = out or DEVICE_DIR / f"{b.name}_chain{n}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cal, indent=1))
    return out


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


# ============================================================================ noise model (Aer)
def _depol_param(target_err: float, relax, d: int) -> float:
    from qiskit.quantum_info import average_gate_fidelity

    relax_err = 1 - average_gate_fidelity(relax) if relax is not None else 0.0
    return float(np.clip((target_err - relax_err) * d / (d - 1), 0.0, 4 ** np.log2(d) / (4 ** np.log2(d) - 1)))


def noise_model_from_calibration(cal: dict, scale: float = 1.0):
    """Aer noise model on virtual qubits 0..n-1. `scale` multiplies every error rate and
    divides T1/T2 (noise amplification for zero-noise extrapolation)."""
    from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error

    nm = NoiseModel(basis_gates=cal["basis"])
    relax1 = []
    for q, Q in enumerate(cal["qubits"]):
        t1, t2 = Q["t1_us"] * 1e3 / scale, Q["t2_us"] * 1e3 / scale
        r = thermal_relaxation_error(t1, t2, Q["t_1q_ns"])
        relax1.append((t1, t2))
        for g in ("sx", "x"):
            lam = _depol_param(min(scale * Q[f"{g}_error"], 0.5), r, 2)
            nm.add_quantum_error(r.compose(depolarizing_error(lam, 1)) if lam > 0 else r, g, [q])
    for key, G in cal["gates2q"].items():
        a, c = map(int, key.split(","))
        ra = thermal_relaxation_error(*relax1[a], G["t_ns"])
        rc = thermal_relaxation_error(*relax1[c], G["t_ns"])
        r2 = rc.expand(ra)  # qubit order (a, c)
        lam = _depol_param(min(scale * G["error"], 0.5), r2, 4)
        nm.add_quantum_error(r2.compose(depolarizing_error(lam, 2)) if lam > 0 else r2, cal["gate2q"], [a, c])
    return nm


def readout_matrices(cal: dict, scale: float = 1.0) -> list[np.ndarray]:
    """Per-qubit confusion matrices R[obs, true]."""
    out = []
    for Q in cal["qubits"]:
        p01, p10 = min(scale * Q["p01"], 0.5), min(scale * Q["p10"], 0.5)
        out.append(np.array([[1 - p01, p10], [p01, 1 - p10]]))
    return out
