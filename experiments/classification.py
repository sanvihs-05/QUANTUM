"""Run the classification benchmark for one (dataset, n_qubits, noise mode) over several seeds.

Examples:
    python -m experiments.classification --dataset credit --qubits 8 --mode exact
    python -m experiments.classification --dataset fraud --qubits 6 --mode aer --n-train 200 --n-test 400
    # device-calibrated noise (calibration JSON from experiments/device_calibration.py)
    python -m experiments.classification --dataset credit --qubits 6 --mode aer \
        --device data/device/fake_sherbrooke_chain6.json --n-train 200 --n-test 400
    # zero-noise extrapolation from two cached Aer runs at noise x1 and x3
    python -m experiments.classification --dataset credit --qubits 6 --mode zne --n-train 200 --n-test 400 \
        --zne-tags credit_q6_select_aer_s1024_n200 credit_q6_select_aerx3_s1024_n200 --zne-factor 3
    # add new methods to finished runs (kernels are recomputed identically or read from the cache)
    python -m experiments.classification ... --add-methods mkl_cent mkl_sdp mkl_proj qek

Writes results/classification/<tag>/seed<k>.json with test metrics, selected hyper-parameters,
kernel weights and the test decision scores (for paired bootstrap tests later).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qfin import data, models  # noqa: E402
from qfin import estimation as est  # noqa: E402
from qfin import qek as qekm  # noqa: E402
from qfin import zne  # noqa: E402
from qfin.models import score  # noqa: E402

CLASSICAL_RUN = set(models.CLASSICAL) | {"ms_rbf_cbkta"}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(data.DATASETS), required=True)
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--mode", choices=["exact", "shots", "aer", "zne"], default="exact")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--fraud-prevalence", type=float, default=0.05)
    ap.add_argument("--test-prevalence", type=float, default=None,
                    help="positive rate of the test set (default: as training); e.g. 0.00172 for fraud")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--features", choices=["pca", "qpca", "select"], default="pca")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.025, 0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--methods", nargs="+", default=list(models.ALL_METHODS))
    ap.add_argument("--add-methods", nargs="+", default=None,
                    help="only run these methods and merge them into existing seed files")
    ap.add_argument("--p1", type=float, default=3e-4)
    ap.add_argument("--p2", type=float, default=8e-3)
    ap.add_argument("--readout", type=float, default=1.5e-2)
    ap.add_argument("--no-thermal", action="store_true")
    ap.add_argument("--t1", type=float, default=150.0, help="T1 in microseconds")
    ap.add_argument("--t2", type=float, default=100.0, help="T2 in microseconds")
    ap.add_argument("--device", default=None, help="device calibration JSON (device-calibrated noise)")
    ap.add_argument("--noise-scale", type=float, default=1.0, help="device error-rate multiplier")
    ap.add_argument("--zne-tags", nargs=2, default=None, help="cached Aer runs at noise x1 and x c")
    ap.add_argument("--zne-factor", type=float, default=3.0)
    ap.add_argument("--bootstrap", type=int, default=16)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--recompute", action="store_true",
                    help="refit methods even if seed results exist (quantum kernels come from the cache)")
    return ap.parse_args()


def default_tag(a, cfg) -> str:
    mode = a.mode
    if a.mode == "aer" and a.device:
        mode = "aerdev" + (f"x{a.noise_scale:g}" if a.noise_scale != 1 else "")
    t = f"{a.dataset}_q{a.qubits}_{a.features}_{mode}" + (f"_s{a.shots}" if cfg.sampled else "") + f"_n{a.n_train}"
    if a.test_prevalence is not None:
        t += f"_te{a.n_test}p{a.test_prevalence:g}"
    return t


def load_cache(path: Path) -> est.Estimates:
    z = np.load(path)
    return est.Estimates(z["g_tr"], z["g_te"], z["g_diag_te"], z["b_tr"], z["b_te"],
                         int(z["shots"]) if z["shots"] > 0 else None)


def save_cache(path: Path, e: est.Estimates) -> None:
    np.savez_compressed(path, g_tr=e.g_tr, g_te=e.g_te, g_diag_te=e.g_diag_te, b_tr=e.b_tr, b_te=e.b_te,
                        shots=e.shots or 0)


def main():
    a = parse()
    mode = "aer" if a.mode == "zne" else a.mode
    cfg = est.NoiseConfig(mode=mode, shots=a.shots, p1=a.p1, p2=a.p2, readout=a.readout,
                          bootstrap=a.bootstrap, t1_us=a.t1, t2_us=a.t2, device=a.device,
                          noise_scale=a.noise_scale)
    if a.no_thermal:
        cfg.t1_us = cfg.t2_us = None
    tag = a.tag or default_tag(a, cfg)
    out_dir = ROOT / "results" / "classification" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = ROOT / "results" / "cache" / tag
    metric = data.PRIMARY_METRIC[a.dataset]
    methods = a.add_methods or a.methods
    if a.mode == "zne":
        methods = [m for m in methods if m != "qek"]  # the x1/x3 caches predate the QEK circuits

    for seed in a.seeds:
        path = out_dir / f"seed{seed}.json"
        old = json.loads(path.read_text()) if path.exists() else None
        if old is not None and not a.recompute:
            if not a.add_methods:
                print(f"[{tag}] seed {seed} done, skipping", flush=True)
                continue
            todo = [m for m in methods if m not in old["methods"]]
            if not todo:
                print(f"[{tag}] seed {seed}: nothing to add", flush=True)
                continue
        else:
            if a.add_methods:
                print(f"[{tag}] seed {seed}: no base results, skipping --add-methods", flush=True)
                continue
            todo = list(methods)
        t0 = time.time()
        sp = data.make_split(a.dataset, a.qubits, a.n_train, a.n_test, seed, a.fraud_prevalence,
                             features=a.features, test_prevalence=a.test_prevalence)
        folds = models._folds(sp.y_tr, 3, seed)
        rng = np.random.default_rng(1000 + seed)

        need_q = any(m not in CLASSICAL_RUN for m in todo)
        need_std = any(m not in CLASSICAL_RUN and m != "qek" for m in todo) or (old is None)
        qk, diag = {}, {}
        if need_q and (need_std or "qek" in todo):
            for s in a.scales:  # the standard kernels are always built first: identical RNG stream
                if a.mode == "zne":
                    e1, ec = (load_cache(ROOT / "results" / "cache" / t / f"seed{seed}_scale{s:g}.npz") for t in a.zne_tags)
                    e = zne.extrapolate(e1, ec, a.zne_factor)
                else:
                    cpath = cache_dir / f"seed{seed}_scale{s:g}.npz"
                    if cfg.mode == "aer" and cpath.exists():
                        e = load_cache(cpath)
                    else:
                        e = est.estimate(sp.X_tr, sp.X_te, s, a.reps, cfg, rng)
                        if cfg.mode == "aer":  # only Aer is expensive; exact/shots are seeded and cheap
                            cache_dir.mkdir(parents=True, exist_ok=True)
                            save_cache(cpath, e)
                for kind in est.QUANTUM_KINDS:
                    K_tr, K_te, g = est.train_test_kernels(e, kind)
                    var = est.train_kernel_variance(e, kind, g, cfg.bootstrap, rng) if cfg.sampled else None
                    qk[(kind, s)] = (K_tr, K_te, var)
                    off = K_tr[~np.eye(len(K_tr), dtype=bool)]
                    diag[f"{kind}@{s:g}"] = {"offdiag_mean": float(off.mean()), "offdiag_var": float(off.var()),
                                             "raw_diag_mean": float(np.diag(e.g_tr).mean()) if kind == "global" else None}
                print(f"[{tag}] seed {seed} scale {s:g} kernels ready ({time.time() - t0:.0f}s)", flush=True)
            if old is not None:  # the recomputed kernels must be the ones the stored results used
                for k, v in old.get("kernel_diagnostics", {}).items():
                    if k in diag and abs(v["offdiag_mean"] - diag[k]["offdiag_mean"]) > 1e-9 and cfg.mode != "aer":
                        raise RuntimeError(f"[{tag}] seed {seed}: kernel {k} differs from the stored run")
        qek_info = None
        if "qek" in todo:
            qek_info = qekm.train(sp.X_tr, sp.y_tr, a.reps, seed=seed)
            w = np.asarray(qek_info["w"])
            cpath = cache_dir / f"seed{seed}_qek.npz"
            if cfg.mode == "aer" and cpath.exists():
                e = load_cache(cpath)
            else:
                e = est.estimate(sp.X_tr * w, sp.X_te * w, 1.0, a.reps, cfg, rng)
                if cfg.mode == "aer":
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    save_cache(cpath, e)
            K_tr, K_te, _ = est.train_test_kernels(e, "global")
            qk[("qek", 0)] = (K_tr, K_te, None)
            print(f"[{tag}] seed {seed} QEK trained (alignment {qek_info['alignment']:.3f}) and estimated", flush=True)

        if old is not None and not a.recompute:
            rec = old
        else:
            rec = {"config": {**vars(a), "noise": asdict(cfg), "seed": seed, "tag": tag},
                   "split": {"explained_variance": sp.explained_variance, "prevalence_tr": sp.prevalence_tr,
                             "prevalence_te": sp.prevalence_te},
                   "kernel_diagnostics": diag, "y_te": sp.y_te.tolist(), "methods": {}}
        if qek_info is not None:
            rec["qek"] = qek_info
        cls_bases = None
        for m in todo:
            t1 = time.time()
            if m in CLASSICAL_RUN:
                s_te, info = models.run_classical(m, sp, metric, folds, seed)
            else:
                if m == "nams_hybrid" and cls_bases is None:
                    cls_bases = models.classical_bases(sp.X_tr, sp.X_te)
                s_te, info = models.run_quantum(m, qk, sp.y_tr, metric, folds, classical=cls_bases)
            rec["methods"][m] = {"roc_auc": score("roc_auc", sp.y_te, s_te),
                                 "pr_auc": score("pr_auc", sp.y_te, s_te),
                                 "info": info, "scores": np.asarray(s_te).tolist(),
                                 "seconds": time.time() - t1}
            print(f"[{tag}] seed {seed} {m:14s} ROC {rec['methods'][m]['roc_auc']:.4f} "
                  f"PR {rec['methods'][m]['pr_auc']:.4f}", flush=True)
        rec["seconds"] = rec.get("seconds", 0) + time.time() - t0
        path.write_text(json.dumps(rec, default=float))


if __name__ == "__main__":
    main()
