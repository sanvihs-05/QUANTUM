"""Kernel concentration and eigenspectrum preservation from 2 to 12 qubits.

    python -m experiments.concentration --dataset credit
    python -m experiments.concentration --dataset fraud --aer-max-qubits 8

For each qubit count n and bandwidth s, on N training points of one seed's split:
  * exact kernels (global / local / projected): off-diagonal mean & variance (concentration),
    effective dimension, class-balanced alignment, leading normalised eigenvalues;
  * finite-shot estimates (shots mode, all n) and Aer gate-noise estimates (n <= aer-max-qubits):
    relative Frobenius error and top-k eigen-subspace overlap with the exact kernel;
  * the same preservation metrics for the multi-scale combination, with and without the
    noise-aware weighting, against the combination built from exact kernels.
Writes results/concentration/<dataset>_seed<k>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qfin import alignment as al  # noqa: E402
from qfin import data, models  # noqa: E402
from qfin import estimation as est  # noqa: E402
from qfin import spectrum as sp  # noqa: E402


def kernel_set(e, scales_kinds, cfg, rng, with_var):
    out = {}
    for (kind, s), ee in scales_kinds(e):
        K_tr, _, g = est.train_test_kernels(ee, kind)
        var = est.train_kernel_variance(ee, kind, g, cfg.bootstrap, rng) if with_var else None
        out[(kind, s)] = (K_tr, var)
    return out


def combo(ks: dict, y, noise_aware: bool):
    bases = [(f"{k}@{s:g}", K, K, v) for (k, s), (K, v) in sorted(ks.items())]
    K, _, info = models.combined(bases, y, noise_aware=noise_aware, solver="proportional")
    return K, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["credit", "fraud"], required=True)
    ap.add_argument("--qubits", type=int, nargs="+", default=list(range(2, 13)))
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--aer-samples", type=int, default=60)
    ap.add_argument("--aer-max-qubits", type=int, default=8)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.025, 0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--shots", type=int, nargs="+", default=[256, 1024, 4096])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraud-prevalence", type=float, default=0.05)
    ap.add_argument("--topk", type=int, default=10)
    a = ap.parse_args()
    out = ROOT / "results" / "concentration"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.dataset}_seed{a.seed}.json"
    records = json.loads(path.read_text()) if path.exists() else []
    done = {(r["qubits"], r["mode"], r.get("shots")) for r in records}

    for n in a.qubits:
        split = data.make_split(a.dataset, n, a.n_samples, 50, a.seed, a.fraud_prevalence, features="select")
        X, y = split.X_tr, split.y_tr
        rng = np.random.default_rng(a.seed)
        exact_cfg = est.NoiseConfig(mode="exact")
        E = {s: est.estimate(X, X[:2], s, 2, exact_cfg, rng) for s in a.scales}

        def per_kind(Es):
            return [((k, s), Es[s]) for s in a.scales for k in est.QUANTUM_KINDS]

        exact = kernel_set(E, per_kind, exact_cfg, rng, False)
        K_ex_combo, info_ex = combo(exact, y, noise_aware=False)

        if (n, "exact", None) not in done:
            rec = {"qubits": n, "mode": "exact", "shots": None, "kernels": {}}
            for (k, s), (K, _) in exact.items():
                rec["kernels"][f"{k}@{s:g}"] = {
                    **sp.concentration(K), "effective_dim": sp.effective_dimension(K),
                    "cb_alignment": al.alignment(K, y, True), "alignment": al.alignment(K, y, False),
                    "spectrum": sp.spectrum(K, 20)}
            rec["combo"] = {"effective_dim": sp.effective_dimension(K_ex_combo),
                            "cb_alignment": al.alignment(K_ex_combo, y, True), "weights": info_ex["weights"]}
            records.append(rec)
            print(f"{a.dataset} n={n} exact done", flush=True)

        settings = [("shots", S, a.n_samples) for S in a.shots]
        if n <= a.aer_max_qubits:
            settings.append(("aer", 1024, a.aer_samples))
        for mode, S, N in settings:
            if (n, mode, S) in done:
                continue
            t0 = time.time()
            cfg = est.NoiseConfig(mode=mode, shots=S)
            Xs, ys = X[:N], y[:N]
            if N < len(X):  # Aer uses a subset: recompute exact references on it
                E_ref = {s: est.estimate(Xs, Xs[:2], s, 2, exact_cfg, rng) for s in a.scales}
                ref = kernel_set(E_ref, per_kind, exact_cfg, rng, False)
                K_ref_combo, _ = combo(ref, ys, noise_aware=False)
            else:
                ref, K_ref_combo = exact, K_ex_combo
            En = {s: est.estimate(Xs, Xs[:2], s, 2, cfg, rng) for s in a.scales}
            noisy = kernel_set(En, per_kind, cfg, rng, True)
            rec = {"qubits": n, "mode": mode, "shots": S, "n_samples": N, "kernels": {}}
            for key, (K, var) in noisy.items():
                K_true = ref[key][0]
                rec["kernels"][f"{key[0]}@{key[1]:g}"] = {
                    **sp.preservation(K_true, K, a.topk), **sp.concentration(K),
                    "cb_alignment": al.alignment(K, ys, True),
                    "raw_diag_mean": float(np.diag(En[key[1]].g_tr).mean()) if key[0] == "global" else None}
            for name, na in (("combo_noise_aware", True), ("combo_plain", False)):
                Kc, info = combo(noisy, ys, noise_aware=na)
                rec[name] = {**sp.preservation(K_ref_combo, Kc, a.topk),
                             "cb_alignment": al.alignment(Kc, ys, True), "weights": info["weights"]}
            records.append(rec)
            print(f"{a.dataset} n={n} {mode} S={S} done ({time.time() - t0:.0f}s)", flush=True)
            path.write_text(json.dumps(records, default=float))
        path.write_text(json.dumps(records, default=float))


if __name__ == "__main__":
    main()
