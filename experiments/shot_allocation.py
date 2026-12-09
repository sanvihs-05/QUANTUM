"""Noise-aware shot allocation across the base kernels of NAMS-QK, at a fixed total budget.

Every base kernel is estimated from one of two measurement groups per bandwidth s:
    global@s     compute-uncompute circuits, n_g = N(N+1)/2 + M N + M circuits
    bloch@s      X, Y, Z single-qubit tomography of every sample, n_g = 3 (N + M) circuits
                 (shared by local@s and projected@s)
Uniform design: every circuit gets S_bar shots, total budget B = S_bar * sum_g n_g executions.

Two-stage (Neyman) design at the same B:
  1. pilot: every circuit gets S_p = S_bar / 4 shots;
  2. from the pilot kernels estimate the unshrunk NAMS weights mu_m (class-balanced alignment,
     unit-variance scaled kernels) and the shot-noise energy per unit shot c_m = N_m * S_p
     (parametric bootstrap); group importance A_g = sum_{m in g} mu_m^2 c_m;
  3. the remaining budget B - S_p sum_g n_g goes to S2_g = B_rem sqrt(A_g / n_g) / sum_h sqrt(A_h n_h)
     extra shots per circuit of group g, which minimises the noise energy of the combined kernel
     sum_g A_g / S_g subject to sum_g n_g S_g = B (Lagrange; README section 3.11, Proposition 3);
  4. pilot and stage-2 counts are pooled; every method sees the pooled estimates.

Both designs are evaluated with NAMS-QK (noise-aware) and the noise-unaware CB-KTA combination.
Diagnostic: relative centred error of the combined training kernel with the exact-kernel NAMS
weights held fixed (the quantity the allocation minimises), next to test ROC / PR-AUC.

    python -m experiments.shot_allocation --dataset credit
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
from qfin import feature_maps as fm  # noqa: E402
from qfin import kernels as kz  # noqa: E402
from qfin.models import score  # noqa: E402

OUT = ROOT / "results" / "shot_allocation"
METHODS = ("nams_qk", "ms_cbkta")


def exact_parts(X_tr, X_te, s, reps):
    psi_tr, psi_te = fm.statevectors(X_tr, s, reps), fm.statevectors(X_te, s, reps)
    return {"g_tr": kz.global_fidelity(psi_tr, psi_tr), "g_te": kz.global_fidelity(psi_te, psi_tr),
            "p_tr": est._basis_probs_exact(psi_tr), "p_te": est._basis_probs_exact(psi_te)}


def draw(P, S_g, S_b, rng):
    """Raw estimates of one group pair with S_g shots per global circuit, S_b per Bloch circuit."""
    N = len(P["g_tr"])
    iu = np.triu_indices(N)
    out = {}
    if S_g > 0:
        out["g_tr"] = est._sym_from_upper(rng.binomial(S_g, np.clip(P["g_tr"][iu], 0, 1)) / S_g, N)
        out["g_te"] = rng.binomial(S_g, np.clip(P["g_te"], 0, 1)) / S_g
    if S_b > 0:
        out["b_tr"] = est._bloch_from_probs(P["p_tr"], S_b, rng)
        out["b_te"] = est._bloch_from_probs(P["p_te"], S_b, rng)
    return out


def pool(a, Sa, b, Sb):
    if Sb == 0:
        return a
    return {k: (Sa * a[k] + Sb * b[k]) / (Sa + Sb) for k in a}


def to_estimates(g, b, S_g, S_b):
    M = len(g["g_te"])
    return est.Estimates(g["g_tr"], g["g_te"], np.ones(M), b["b_tr"], b["b_te"], int(S_g),
                         extra={"shots_bloch": int(S_b)})


def kernels_from(E: dict, B: int, rng, gammas=None):
    """E: scale -> Estimates. Returns qk dict as in experiments/classification.py."""
    qk = {}
    for s, e in E.items():
        for kind in est.QUANTUM_KINDS:
            g0 = None if gammas is None else gammas.get(s) if kind == "projected" else None
            K_tr, K_te, g = est.train_test_kernels(e, kind, g0)
            var = est.train_kernel_variance(e, kind, g, B, rng) if B > 0 else None
            qk[(kind, s)] = (K_tr, K_te, var)
    return qk


def scaled_weights(qk, y):
    """Unshrunk NAMS weights mu_m on unit-variance kernels, scaling constants and scaled noise energy."""
    w = al.sample_weights(y, True)
    keys = sorted(qk)
    cs, Ks, Ns = [], [], []
    for k in keys:
        K, _, var = qk[k]
        c = float(w @ np.diag(al.center(K, w)))
        c = c if c > 1e-12 else 1.0
        cs.append(c)
        Ks.append(K / c)
        Ns.append(None if var is None else al.noise_energy(var, w) / c ** 2)
    info = al.combine_weights(Ks, y, balanced=True, noise_aware=False, solver="proportional")
    return keys, np.asarray(info["mu_kta"]), np.asarray(cs), Ns


def combined_error(qk_hat, qk_ref, ref, y):
    """Relative weighted centred error of sum_m mu_m K_m / c_m, reference weights held fixed."""
    keys, mu, cs, _ = ref
    w = al.sample_weights(y, True)
    D = sum(m / c * (qk_hat[k][0] - qk_ref[k][0]) for k, m, c in zip(keys, mu, cs))
    K = sum(m / c * qk_ref[k][0] for k, m, c in zip(keys, mu, cs))
    Dc, Kc = al.center(D, w), al.center(K, w)
    return al.inner_w(Dc, Dc, w) / al.inner_w(Kc, Kc, w)


def neyman(n_g: dict, A: dict, B_rem: float) -> dict:
    tot = sum(np.sqrt(A[g] * n_g[g]) for g in n_g)
    if tot <= 0:
        return {g: int(B_rem // sum(n_g.values())) for g in n_g}
    return {g: int(np.floor(B_rem * np.sqrt(A[g] / n_g[g]) / tot)) for g in n_g}


def run_seed(a, seed):
    sp = data.make_split(a.dataset, a.qubits, a.n_train, a.n_test, seed, a.fraud_prevalence, features="select")
    y, metric = sp.y_tr, data.PRIMARY_METRIC[a.dataset]
    folds = models._folds(y, 3, seed)
    N, M = len(sp.X_tr), len(sp.X_te)
    n_glob, n_bloch = N * (N + 1) // 2 + M * N + M, 3 * (N + M)
    groups = [("global", s) for s in a.scales] + [("bloch", s) for s in a.scales]
    n_g = {g: (n_glob if g[0] == "global" else n_bloch) for g in groups}
    parts = {s: exact_parts(sp.X_tr, sp.X_te, s, a.reps) for s in a.scales}

    # exact reference: kernels, weights, projected-kernel bandwidths
    E_ex = {s: est.Estimates(P["g_tr"], P["g_te"], np.ones(M),
                             est._bloch_from_probs(P["p_tr"], None, None),
                             est._bloch_from_probs(P["p_te"], None, None), None) for s, P in parts.items()}
    qk_ex = kernels_from(E_ex, 0, None)
    gam = {s: est.train_test_kernels(E_ex[s], "projected")[2] for s in a.scales}
    ref = scaled_weights(qk_ex, y)
    rec = {"seed": seed, "n_circuits": {f"{k}@{s:g}": v for (k, s), v in n_g.items()}, "exact": {}, "budgets": {}}
    for m in METHODS:
        s_te, _ = models.run_quantum(m, qk_ex, y, metric, folds)
        rec["exact"][m] = {"roc_auc": score("roc_auc", sp.y_te, s_te), "pr_auc": score("pr_auc", sp.y_te, s_te)}

    for S_bar in a.budgets:
        B = S_bar * sum(n_g.values())
        rng = np.random.default_rng([seed, S_bar])
        designs = {}
        # uniform
        raw = {s: draw(parts[s], S_bar, S_bar, rng) for s in a.scales}
        designs["uniform"] = ({s: to_estimates(raw[s], raw[s], S_bar, S_bar) for s in a.scales},
                              {g: S_bar for g in groups})
        # two-stage Neyman
        S_p = max(1, int(round(a.pilot * S_bar)))
        pil = {s: draw(parts[s], S_p, S_p, rng) for s in a.scales}
        qk_p = kernels_from({s: to_estimates(pil[s], pil[s], S_p, S_p) for s in a.scales}, a.bootstrap, rng, gam)
        keys, mu, _, Ns = scaled_weights(qk_p, y)
        mu_k = dict(zip(keys, mu))
        c_k = {k: (Nm or 0.0) * S_p for k, Nm in zip(keys, Ns)}
        A = {("global", s): mu_k[("global", s)] ** 2 * c_k[("global", s)] for s in a.scales}
        A.update({("bloch", s): sum(mu_k[(k, s)] ** 2 * c_k[(k, s)] for k in ("local", "projected"))
                  for s in a.scales})
        S2 = neyman(n_g, A, B - S_p * sum(n_g.values()))
        E_n = {}
        for s in a.scales:
            sg, sb = S2[("global", s)], S2[("bloch", s)]
            extra = draw(parts[s], sg, sb, rng)
            g = pool({k: pil[s][k] for k in ("g_tr", "g_te")}, S_p, {k: extra[k] for k in ("g_tr", "g_te")} if sg else {}, sg)
            b = pool({k: pil[s][k] for k in ("b_tr", "b_te")}, S_p, {k: extra[k] for k in ("b_tr", "b_te")} if sb else {}, sb)
            E_n[s] = to_estimates(g, b, S_p + sg, S_p + sb)
        designs["neyman"] = (E_n, {g: S_p + S2[g] for g in groups})

        out = {"pilot_shots": S_p, "A": {f"{k}@{s:g}": float(v) for (k, s), v in A.items()}}
        for d, (E, alloc) in designs.items():
            qk = kernels_from(E, a.bootstrap, rng)
            qk_err = kernels_from(E, 0, None, gam)
            r = {"shots": {f"{k}@{s:g}": int(v) for (k, s), v in alloc.items()},
                 "executions": int(sum(n_g[g] * alloc[g] for g in groups)), "budget": int(B),
                 "kernel_error": float(combined_error(qk_err, qk_ex, ref, y)),
                 "predicted_noise": float(sum(A[g] / alloc[g] for g in groups))}
            for m in METHODS:
                s_te, info = models.run_quantum(m, qk, y, metric, folds)
                r[m] = {"roc_auc": score("roc_auc", sp.y_te, s_te), "pr_auc": score("pr_auc", sp.y_te, s_te)}
            out[d] = r
        share = sum(n_g[g] * designs["neyman"][1][g] for g in groups if g[0] == "bloch") / B
        out["neyman"]["bloch_share"] = float(share)
        out["uniform"]["bloch_share"] = float(sum(n_g[g] for g in groups if g[0] == "bloch") / sum(n_g.values()))
        rec["budgets"][str(S_bar)] = out
        print(f"[{a.dataset}] seed {seed} S={S_bar:5d}  err uni {out['uniform']['kernel_error']:.4f} "
              f"ney {out['neyman']['kernel_error']:.4f} | {metric} nams uni {out['uniform']['nams_qk'][metric]:.4f} "
              f"ney {out['neyman']['nams_qk'][metric]:.4f} | bloch share {share:.3f}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(data.DATASETS), required=True)
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--fraud-prevalence", type=float, default=0.05)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.025, 0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--budgets", type=int, nargs="+", default=[16, 32, 64, 128, 256, 1024])
    ap.add_argument("--pilot", type=float, default=0.25)
    ap.add_argument("--bootstrap", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        path = OUT / f"{a.dataset}_q{a.qubits}_n{a.n_train}_seed{seed}.json"
        if path.exists():
            print(f"[{a.dataset}] seed {seed} done, skipping", flush=True)
            continue
        t0 = time.time()
        rec = run_seed(a, seed)
        rec["config"] = vars(a)
        rec["seconds"] = time.time() - t0
        path.write_text(json.dumps(rec, default=float))
        print(f"[{a.dataset}] seed {seed} written ({rec['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
