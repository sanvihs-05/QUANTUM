"""Run the kernel circuits on an IBM Quantum backend (or a fake backend) with SamplerV2.

    python -m qfin.hardware_sampler <input.npz> <output.npz> <workdir>

Run as a subprocess by `experiments/hardware.py` (numpy / qiskit / qiskit-ibm-runtime only, like
`aer_worker`). input.npz holds n, reps, backend, shots, opt_level and, per circuit group k,
`kind_k` ("overlap", "X", "Y" or "Z") and `values_k` (parameter rows). For every group one
parameterised template is transpiled once (so every row runs on the same physical qubits) and
submitted as one primitive unified bloc (PUB). Job ids are written to <workdir>/jobs.json as soon
as they exist: a rerun with the same workdir retrieves the results instead of resubmitting.

Output: per group `probs_k` (rows, 2^n) raw outcome frequencies (bit q of the index = virtual
qubit q, the convention of `qfin.estimation`), `p01_k`, `p10_k` readout errors of the physical
qubits used, `layout_k`, and `twoq_k` (number of two-qubit gates after transpilation).
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from qfin import feature_maps as fm  # noqa: E402


def template(n, reps, kind):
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
    qc.measure_all()
    return qc, params


def get_backend(name):
    if name.startswith("Fake"):
        from qiskit_ibm_runtime import fake_provider
        return getattr(fake_provider, name)(), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()  # uses the account saved with QiskitRuntimeService.save_account
    return service.backend(name), service


def readout(backend, q):
    try:
        p = backend.properties().qubit_property(q)
        return p["prob_meas1_prep0"][0], p["prob_meas0_prep1"][0]
    except Exception:  # noqa: BLE001  (backends without the asymmetric numbers)
        e = backend.target["measure"][(q,)].error or 0.0
        return e, e


def main(inp, out, workdir):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2

    z = np.load(inp, allow_pickle=False)
    n, reps, shots = int(z["n"]), int(z["reps"]), int(z["shots"])
    backend, service = get_backend(str(z["backend"]))
    groups = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("kind_"))
    pm = generate_preset_pass_manager(optimization_level=int(z["opt_level"]), backend=backend,
                                      seed_transpiler=0)
    pubs, res = [], {}
    for k in groups:
        kind = str(z[f"kind_{k}"])
        qc, params = template(n, reps, kind)
        t = pm.run(qc)
        phys = t.layout.final_index_layout()[:n]
        res[f"layout_{k}"] = np.array(phys)
        ro = [readout(backend, q) for q in phys]
        res[f"p01_{k}"] = np.array([r[0] for r in ro])
        res[f"p10_{k}"] = np.array([r[1] for r in ro])
        res[f"twoq_{k}"] = np.array(sum(v for g, v in t.count_ops().items() if g in ("ecr", "cz", "cx")))
        # the template's parameters, in the transpiled circuit's order
        order = {p.name: i for i, p in enumerate(params)}
        vals = z[f"values_{k}"][:, [order[p.name] for p in t.parameters]]
        pubs.append((t, vals))

    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    jf = wd / "jobs.json"
    sampler = SamplerV2(mode=backend)
    if jf.exists() and service is not None:
        job = service.job(json.loads(jf.read_text())["job_id"])
    else:
        job = sampler.run(pubs, shots=shots)
        jf.write_text(json.dumps({"job_id": job.job_id(), "backend": str(z["backend"])}))
        print(f"submitted job {job.job_id()}", flush=True)
    result = job.result()
    for k, pr in zip(groups, result):
        ba = pr.data.meas
        rows = z[f"values_{k}"].shape[0]
        P = np.zeros((rows, 2 ** n))
        for i in range(rows):
            for v, c in ba.get_int_counts(loc=i).items():
                P[i, v] += c
        res[f"probs_{k}"] = P / P.sum(1, keepdims=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
