"""Multi-scale quantum kernels on IBM Quantum hardware (or a calibrated fake backend).

Small by design, to fit the free IBM Quantum plan (10 QPU minutes / month): 4 qubits, two
bandwidths, N = 40 training and M = 60 test points. Bloch-vector kernels (local, projected)
need 3 (N + M) circuits per bandwidth = 600 circuits in total; `--global` adds the
compute-uncompute circuits for the global kernel (N(N+1)/2 + M N + M = 3,280 per bandwidth).

Readout errors are mitigated by inverting the backend's reported per-qubit confusion matrices
(tensored) on the measured distributions. The global kernel is then normalised to unit diagonal
as in simulation. The same split is evaluated with exact statevector kernels for reference.

One-off set-up for real hardware (the token is never stored in this repository):
    python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token='<API key>', instance='<CRN>')"
Dry run on a fake backend (real calibration snapshot, local Aer simulation):
    python -m experiments.hardware --backend FakeSherbrooke
Real hardware (an interrupted run resumes from results/hardware/<tag>/jobs.json):
    python -m experiments.hardware --backend ibm_brisbane
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qfin import data, models  # noqa: E402
from qfin import estimation as est  # noqa: E402
from qfin import feature_maps as fm  # noqa: E402
from qfin.models import score  # noqa: E402

METHODS = ("nams_qk", "ms_local", "bw_projected", "bw_local")


def mitigate(P, p01, p10):
    n = len(p01)
    inv = [np.linalg.inv(np.array([[1 - a, b], [a, 1 - b]])) for a, b in zip(p01, p10)]
    Q = est._apply_readout(P, n, inv)
    Q = np.clip(Q, 0, None)
    return Q / Q.sum(1, keepdims=True)


def run_methods(qk, y, y_te, metric, folds, methods):
    out = {}
    for m in methods:
        if m == "bw_local":
            cands = {f"local@{s:g}": v[:2] for (k, s), v in sorted(qk.items()) if k == "local"}
            s_te, info = models.select_and_fit(cands, y, metric, folds)
        else:
            s_te, info = models.run_quantum(m, qk, y, metric, folds)
        out[m] = {"roc_auc": score("roc_auc", y_te, s_te), "pr_auc": score("pr_auc", y_te, s_te),
                  "info": info}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="FakeSherbrooke")
    ap.add_argument("--dataset", choices=list(data.DATASETS), default="credit")
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.1, 0.4])
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraud-prevalence", type=float, default=0.2)
    ap.add_argument("--global", dest="glob", action="store_true", help="also run the global-kernel circuits")
    ap.add_argument("--opt-level", type=int, default=3)
    a = ap.parse_args()

    tag = f"{a.backend}_{a.dataset}_q{a.qubits}_n{a.n_train}_seed{a.seed}" + ("_global" if a.glob else "")
    wd = ROOT / "results" / "hardware" / tag
    wd.mkdir(parents=True, exist_ok=True)
    sp = data.make_split(a.dataset, a.qubits, a.n_train, a.n_test, a.seed, a.fraud_prevalence, features="select")
    N, M, n = len(sp.X_tr), len(sp.X_te), a.qubits
    y, metric = sp.y_tr, data.PRIMARY_METRIC[a.dataset]
    folds = models._folds(y, 3, a.seed)

    # circuits: per scale, X/Y/Z on train+test, and optionally the overlap pairs
    groups, k = {}, 0
    for s in a.scales:
        A = fm.angle_params(np.vstack([sp.X_tr, sp.X_te]), s)
        for basis in "XYZ":
            groups[k] = (s, basis, A)
            k += 1
        if a.glob:
            A_tr, A_te = A[:N], A[N:]
            iu = np.triu_indices(N)
            pairs = np.vstack([np.hstack([A_tr[iu[0]], A_tr[iu[1]]]),
                               np.hstack([np.repeat(A_te, N, axis=0), np.tile(A_tr, (M, 1))]),
                               np.hstack([A_te, A_te])])
            groups[k] = (s, "overlap", pairs)
            k += 1
    n_circ = sum(len(v[2]) for v in groups.values())
    print(f"[{tag}] {n_circ} circuits x {a.shots} shots on {a.backend}", flush=True)

    out = wd / "probs.npz"
    if not out.exists():
        inp = wd / "circuits.npz"
        np.savez(inp, n=n, reps=a.reps, backend=a.backend, shots=a.shots, opt_level=a.opt_level,
                 **{f"kind_{k}": v[1] for k, v in groups.items()},
                 **{f"values_{k}": v[2] for k, v in groups.items()})
        r = subprocess.run([sys.executable, "-m", "qfin.hardware_sampler", str(inp), str(out), str(wd)],
                           cwd=ROOT, text=True)
        if r.returncode != 0 or not out.exists():
            raise SystemExit("sampling failed (see the output above); rerun to resume a submitted job")
    z = np.load(out)

    rng = np.random.default_rng(a.seed)
    qk_hw, qk_ex, diag = {}, {}, {}
    for s in a.scales:
        ks = [k for k, v in groups.items() if v[0] == s]
        probs = {groups[k][1]: mitigate(z[f"probs_{k}"], z[f"p01_{k}"], z[f"p10_{k}"]) for k in ks}
        b = est._bloch_from_probs({c: probs[c] for c in "XYZ"}, None, None)
        psi = fm.statevectors(np.vstack([sp.X_tr, sp.X_te]), s, a.reps)
        b_ex = est._bloch_from_probs(est._basis_probs_exact(psi), None, None)
        if "overlap" in probs:
            p0 = np.clip(probs["overlap"][:, 0], 0, 1)
            n_tr = N * (N + 1) // 2
            g_tr, g_te, g_d = est._sym_from_upper(p0[:n_tr], N), p0[n_tr:n_tr + M * N].reshape(M, N), p0[n_tr + M * N:]
        else:
            g_tr, g_te, g_d = np.eye(N), np.zeros((M, N)), np.ones(M)
        e = est.Estimates(g_tr, g_te, g_d, b[:N], b[N:], a.shots)
        G = np.abs(psi.conj() @ psi[:N].T) ** 2
        e_ex = est.Estimates(G[:N], G[N:], np.ones(M), b_ex[:N], b_ex[N:], None)
        kinds = ("global", "local", "projected") if a.glob else ("local", "projected")
        for kind in kinds:
            K_tr, K_te, g = est.train_test_kernels(e, kind)
            qk_hw[(kind, s)] = (K_tr, K_te, est.train_kernel_variance(e, kind, g, 16, rng))
            K_tr_ex, K_te_ex, _ = est.train_test_kernels(e_ex, kind)
            qk_ex[(kind, s)] = (K_tr_ex, K_te_ex, None)
            diag[f"{kind}@{s:g}"] = {"rel_frobenius_error": float(np.linalg.norm(K_tr - K_tr_ex) / np.linalg.norm(K_tr_ex)),
                                     "corr": float(np.corrcoef(K_tr.ravel(), K_tr_ex.ravel())[0, 1])}
        diag[f"bloch@{s:g}"] = {"mean_abs_error": float(np.abs(b - b_ex).mean()),
                                "mean_norm_hw": float(np.linalg.norm(b, axis=-1).mean()),
                                "mean_norm_exact": float(np.linalg.norm(b_ex, axis=-1).mean())}

    methods = list(METHODS) + (["bw_global", "ms_global"] if a.glob else [])
    rec = {"config": vars(a), "tag": tag, "n_circuits": n_circ,
           "layout": {str(k): z[f"layout_{k}"].tolist() for k in groups},
           "twoq_gates": {str(k): int(z[f"twoq_{k}"]) for k in groups},
           "diagnostics": diag,
           "hardware": run_methods(qk_hw, y, sp.y_te, metric, folds, methods),
           "exact": run_methods(qk_ex, y, sp.y_te, metric, folds, methods)}
    rec["classical"] = {}
    for m in ("rbf_svm", "logreg"):
        s_te, _ = models.run_classical(m, sp, metric, folds, a.seed)
        rec["classical"][m] = {"roc_auc": score("roc_auc", sp.y_te, s_te), "pr_auc": score("pr_auc", sp.y_te, s_te)}
    (wd / "result.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(diag, indent=1))
    for m in methods:
        print(f"{m:14s} hardware {rec['hardware'][m][metric]:.4f}  exact {rec['exact'][m][metric]:.4f}")
    for m, v in rec["classical"].items():
        print(f"{m:14s} {v[metric]:.4f}")


if __name__ == "__main__":
    main()
