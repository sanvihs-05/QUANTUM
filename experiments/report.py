"""Build results/REPORT.md (tables + statistics) and results/figures/* from raw result files.

    python -m experiments.report

Every number in the report is computed here from results/classification/*/seed*.json,
results/concentration/*.json and results/qaoa/*.json; nothing is typed in by hand.
Missing experiments are skipped with a note.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qfin import data, stats  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
CLS = RES / "classification"

# validated categorical palette (fixed order) + text inks; markers give a non-colour cue
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#b7d3f5", "#82b2ea", "#4f8fdc", "#257de0", "#164f91"]  # sequential, light -> dark

NAMES = {
    "nams_qk": "NAMS-QK (proposed)", "bw_global": "BW-opt. global QK", "bw_projected": "BW-opt. projected QK",
    "mkl_cent": "Miyabe et al. CENT (centred alignment, QP)", "mkl_sdp": "Miyabe et al. SDP (uncentred)",
    "mkl_proj": "Miyabe et al. PROJ (projection)", "qek": "Trained embedding kernel (QEK)",
    "ms_qp": "– QP alignment weights (Cortes et al.)", "ms_kta": "– unbalanced KTA", "ms_cbkta": "– no noise-aware weighting", "ms_uniform": "– uniform weights",
    "ms_global": "– global kernels only", "ms_local": "– local kernels only",
    "ms_rbf_cbkta": "Classical multi-scale (RBF+Lap.) CB-KTA", "rbf_svm": "RBF-SVM", "logreg": "Logistic regression",
    "xgboost": "XGBoost (same features)", "xgboost_full": "XGBoost (all features)",
    "nams_hybrid": "NAMS hybrid (quantum + classical)",
}
ORDER = list(NAMES)
PRIMARY = dict(data.PRIMARY_METRIC)
MLABEL = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}


def style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load(tag):
    d = CLS / tag
    files = sorted(d.glob("seed*.json"), key=lambda p: int(p.stem[4:])) if d.exists() else []
    return [json.loads(f.read_text()) for f in files]


def tag(ds, q, mode, n=400, shots=None):
    return f"{ds}_q{q}_select_{mode}" + (f"_s{shots}" if shots else "") + f"_n{n}"


def fmt_ci(vals):
    m, lo, hi = stats.mean_ci(vals)
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else f"{m:.3f}"


def per_seed(recs, metric):
    out = defaultdict(list)
    for r in recs:
        for m, v in r["methods"].items():
            out[m].append(v[metric])
    return out


def common_methods(recs):
    ms = set(recs[0]["methods"])
    for r in recs[1:]:
        ms &= set(r["methods"])
    return [m for m in ORDER if m in ms]


# ============================================================================ classification tables
def main_table(ds, t, out, title):
    recs = load(t)
    if not recs:
        out.append(f"\n_{title}: not run yet (`{t}`)._\n")
        return None
    metric = PRIMARY[ds]
    methods = common_methods(recs)
    roc, pr = per_seed(recs, "roc_auc"), per_seed(recs, "pr_auc")
    prim = {m: (roc if metric == "roc_auc" else pr)[m] for m in methods}
    tests = stats.paired_tests(prim, "nams_qk") if "nams_qk" in prim and len(recs) > 1 else {}
    sp = recs[0]["split"]
    out.append(f"\n### {title}\n")
    out.append(f"`{t}` — {len(recs)} seeds; train/test positives rate {sp['prevalence_tr']:.3f}/"
               f"{sp['prevalence_te']:.3f}; n_train={recs[0]['config']['n_train']}, "
               f"n_test={recs[0]['config']['n_test']}. Mean [95% t-CI over seeds]. "
               f"Δ = NAMS-QK − method on {MLABEL[metric]} (paired by seed); p: paired t-test, Holm-adjusted "
               f"over the comparisons in this table; Wilcoxon p unadjusted (min. attainable "
               f"{2 / 2 ** len(recs):.3g} with {len(recs)} seeds).\n")
    out.append("| Method | ROC-AUC | PR-AUC | Δ primary [95% CI] | p (t, Holm) | p (Wilcoxon) |")
    out.append("|---|---|---|---|---|---|")
    for m in methods:
        row = f"| {NAMES[m]} | {fmt_ci(roc[m])} | {fmt_ci(pr[m])} |"
        if m in tests:
            tt = tests[m]
            row += f" {tt['diff']:+.3f} [{tt['diff_lo']:+.3f}, {tt['diff_hi']:+.3f}] | {tt['t_p_holm']:.3f} | {tt['wilcoxon_p']:.3f} |"
        else:
            row += " — | — | — |"
        out.append(row)
    # paired bootstrap over test sets for key comparisons
    keys = [m for m in ("bw_global", "bw_projected", "mkl_cent", "mkl_sdp", "mkl_proj", "qek", "ms_cbkta", "ms_qp",
                        "rbf_svm", "xgboost", "ms_rbf_cbkta") if m in methods]
    if "nams_qk" in methods and keys:
        ys = [np.asarray(r["y_te"]) for r in recs]
        ref = [np.asarray(r["methods"]["nams_qk"]["scores"]) for r in recs]
        out.append(f"\nPaired stratified bootstrap of the test sets (2000 resamples, all seeds jointly), "
                   f"Δ{MLABEL[metric]} = NAMS-QK − method:\n")
        for m in keys:
            oth = [np.asarray(r["methods"][m]["scores"]) for r in recs]
            d, lo, hi = stats.paired_bootstrap(ys, ref, oth, metric, B=2000)
            out.append(f"- vs {NAMES[m]}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return recs


def weights_summary(ds, t, out):
    recs = load(t)
    if not recs or "nams_qk" not in recs[0]["methods"]:
        return
    fam = defaultdict(list)
    scales = defaultdict(float)
    rhos = defaultdict(list)
    for r in recs:
        info = r["methods"]["nams_qk"]["info"]
        acc = defaultdict(float)
        for k, w in info["weights"].items():
            acc[k.split("@")[0]] += w
            scales[k] += w / len(recs)
        for f in ("global", "local", "projected"):
            fam[f].append(acc[f])
        for k, v in info.get("rho", {}).items():
            rhos[k].append(v)
    out.append(f"\nNAMS-QK kernel weights (`{t}`), mean over seeds — by family: " +
               ", ".join(f"{f} {np.mean(v):.2f}" for f, v in fam.items()))
    top = sorted(scales.items(), key=lambda kv: -kv[1])[:5]
    out.append("; largest base kernels: " + ", ".join(f"{k} {v:.2f}" for k, v in top))
    if rhos and any(np.mean(v) < 0.999 for v in rhos.values()):
        low = sorted(((k, np.mean(v)) for k, v in rhos.items()), key=lambda kv: kv[1])[:5]
        out.append("; smallest noise-aware factors ρ: " + ", ".join(f"{k} {v:.2f}" for k, v in low))
    out.append("\n")


def noise_table(ds, out):
    """Same splits (6 qubits, 200/400): exact vs 1024 shots vs Aer noise; then exact vs Aer x3."""
    base = [("exact", tag(ds, 6, "exact", 200)), ("1024 shots", tag(ds, 6, "shots", 200, 1024)),
            ("Aer noise", tag(ds, 6, "aer", 200, 1024))]
    _noise_table(ds, base, out)
    x3 = [("exact", tag(ds, 6, "exact", 200)), ("Aer noise", tag(ds, 6, "aer", 200, 1024)),
          ("Aer noise x3", tag(ds, 6, "aerx3", 200, 1024)), ("ZNE (x1, x3)", tag(ds, 6, "zne", 200, 1024))]
    if load(x3[2][1]):
        _noise_table(ds, x3, out)
    dev = [("exact", tag(ds, 6, "exact", 200)), ("1024 shots", tag(ds, 6, "shots", 200, 1024)),
           ("Aer noise", tag(ds, 6, "aer", 200, 1024)), ("Aer device", tag(ds, 6, "aerdev", 200, 1024))]
    if load(dev[-1][1]):
        _noise_table(ds, dev, out)


def _noise_table(ds, settings, out):
    recs = {name: load(t) for name, t in settings}
    recs = {k: v for k, v in recs.items() if v}
    if "exact" not in recs or len(recs) < 2:
        out.append(f"\n_Noise table for {ds}: waiting for runs._\n")
        return None
    metric = PRIMARY[ds]
    seeds = sorted(set.intersection(*[{r["config"]["seed"] for r in v} for v in recs.values()]))
    by = {name: {r["config"]["seed"]: r for r in v} for name, v in recs.items()}
    methods = [m for m in ORDER if all(m in by[n][s]["methods"] for n in by for s in seeds)]
    noisy = [n for n in by if n != "exact"]
    out.append(f"\n### Noise robustness — {ds} ({MLABEL[metric]}, 6 qubits, n_train=200, n_test=400, "
               f"{len(seeds)} seeds, identical splits)\n")
    out.append("Loss = exact − noisy, paired by seed, mean [95% t-CI]. 'Aer noise x3': all error rates "
               "x3 and T1/T2 / 3. 'ZNE': first-order Richardson extrapolation of the raw x1 and x3 estimates. "
               "'Aer device': per-qubit / per-edge calibration of IBM Sherbrooke (FakeSherbrooke snapshot, best "
               "6-qubit chain, ECR basis, asymmetric readout). Classical rows do not depend on the quantum "
               "noise and are shown for reference.\n")
    hdr = "| Method | " + " | ".join(by) + " | " + " | ".join(f"Loss ({n})" for n in noisy) + " |"
    out.append(hdr)
    out.append("|" + "---|" * (hdr.count("|") - 1))
    loss = defaultdict(dict)
    for m in methods:
        vals = {n: [by[n][s]["methods"][m][metric] for s in seeds] for n in by}
        row = f"| {NAMES[m]} | " + " | ".join(f"{np.mean(v):.3f}" for v in vals.values())
        for n in noisy:
            l = np.subtract(vals["exact"], vals[n])
            loss[n][m] = l
            row += f" | {fmt_ci(l)}"
        out.append(row + " |")
    from scipy.stats import ttest_rel
    for n in noisy:
        if n == "1024 shots" or "nams_qk" not in loss[n] or len(seeds) < 2:
            continue
        out.append(f"\nPaired t-test on the loss under '{n}', NAMS-QK vs:")
        for m in ("bw_global", "bw_projected", "mkl_cent", "mkl_sdp", "mkl_proj", "qek", "ms_cbkta", "ms_qp",
                  "ms_uniform", "ms_global"):
            if m in loss[n]:
                p = ttest_rel(loss[n]["nams_qk"], loss[n][m]).pvalue
                out.append(f"- {NAMES[m]}: loss {np.mean(loss[n][m]):+.3f} vs NAMS-QK {np.mean(loss[n]['nams_qk']):+.3f} (p = {p:.3f})")
    return by


def sweep_figure(ds, out):
    metric = PRIMARY[ds]
    shots = [64, 256, 1024, 4096]
    methods = ["nams_qk", "ms_cbkta", "bw_global", "bw_projected"]
    rows = {}
    for S in shots:
        recs = load(tag(ds, 8, "shots", 400, S))
        if recs:
            rows[S] = per_seed(recs, metric)
    ex = load(tag(ds, 8, "exact"))
    if len(rows) < 2 or not ex:
        out.append(f"\n_Shot sweep for {ds}: waiting for runs._\n")
        return
    exs = per_seed(ex, metric)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    out.append(f"\n### Shot budget — {ds} ({MLABEL[metric]}, 8 qubits)\n")
    out.append("| Method | " + " | ".join(f"{S} shots" for S in rows) + " | exact |")
    out.append("|---|" + "---|" * (len(rows) + 1))
    for i, m in enumerate(methods):
        xs = sorted(rows)
        mu = [np.mean(rows[S][m]) for S in xs]
        ax.plot(xs, mu, color=C[i], lw=2, marker=MARK[i], ms=6, label=NAMES[m])
        ax.axhline(np.mean(exs[m]), color=C[i], lw=1, ls=":")
        out.append(f"| {NAMES[m]} | " + " | ".join(f"{v:.3f}" for v in mu) + f" | {np.mean(exs[m]):.3f} |")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(rows), [str(S) for S in sorted(rows)])
    ax.minorticks_off()
    style(ax, f"{ds}: {MLABEL[metric]} vs shots per kernel entry (dotted: exact)", "shots", MLABEL[metric])
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, f"shots_{ds}")
    out.append(f"\n![shots {ds}](figures/shots_{ds}.png)\n")


def qubit_figure(ds, out):
    metric = PRIMARY[ds]
    qs = [4, 6, 8, 10, 12]
    methods = ["nams_qk", "bw_global", "bw_projected", "rbf_svm"]
    data = {}
    for mode, S in (("exact", None), ("shots", 1024)):
        for q in qs:
            recs = load(tag(ds, q, mode, 400, S))
            if recs:
                data[(mode, q)] = per_seed(recs, metric)
    if len({q for (_, q) in data}) < 3:
        out.append(f"\n_Qubit scaling for {ds}: waiting for runs._\n")
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    out.append(f"\n### Qubit scaling — {ds} ({MLABEL[metric]}, n_train=400, n_test=1000)\n")
    out.append("| Method | mode | " + " | ".join(f"{q}q" for q in qs) + " |")
    out.append("|---|---|" + "---|" * len(qs))
    for ax, mode in zip(axes, ("exact", "shots")):
        for i, m in enumerate(methods):
            xs = [q for q in qs if (mode, q) in data and m in data[(mode, q)]]
            if not xs:
                continue
            mu = [np.mean(data[(mode, q)][m]) for q in xs]
            ax.plot(xs, mu, color=C[i], lw=2, marker=MARK[i], ms=6, label=NAMES[m])
            out.append(f"| {NAMES[m]} | {mode} | " + " | ".join(
                f"{np.mean(data[(mode, q)][m]):.3f}" if (mode, q) in data and m in data[(mode, q)] else "—" for q in qs) + " |")
        ax.set_xticks(qs)
        style(ax, f"{ds}: {'exact kernels' if mode == 'exact' else '1024 shots'}", "qubits (= features)",
              MLABEL[metric] if mode == "exact" else None)
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, f"qubits_{ds}")
    out.append(f"\n![qubits {ds}](figures/qubits_{ds}.png)\n")


def learning_curve(ds, out):
    """Exact kernels, 8 qubits, n_train in {400, 1000, 2000}, n_test = 1000 (same protocol)."""
    metric = PRIMARY[ds]
    ns = [400, 1000, 2000]
    methods = ["nams_qk", "ms_rbf_cbkta", "rbf_svm", "xgboost", "xgboost_full", "bw_projected"]
    data = {n: per_seed(r, metric) for n in ns if (r := load(tag(ds, 8, "exact", n)))}
    if len(data) < 2:
        out.append(f"\n_Learning curve for {ds}: waiting for runs._\n")
        return
    xs = sorted(data)
    out.append(f"\n### Learning curve — {ds} ({MLABEL[metric]}, 8 qubits, exact kernels, n_test=1000)\n")
    out.append("| Method | " + " | ".join(f"n_train={n}" for n in xs) + " |")
    out.append("|---|" + "---|" * len(xs))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, m in enumerate(methods):
        if not all(m in data[n] for n in xs):
            continue
        out.append(f"| {NAMES[m]} | " + " | ".join(fmt_ci(data[n][m]) for n in xs) + " |")
        ax.plot(xs, [np.mean(data[n][m]) for n in xs], color=C[i], lw=2, marker=MARK[i], ms=6, label=NAMES[m])
    ref = RES / "full_data_reference.json"
    if ref.exists() and ds == "credit":
        v = json.loads(ref.read_text())["credit"]["curve"]["all"][metric]
        ax.axhline(np.mean(v), color=INK2, lw=1, ls=":")
        out.append(f"\nDotted line: XGBoost on all 23 features and all 24,000 training rows (80/20 split, 5 seeds): "
                   f"{fmt_ci(v)} — see `experiments/full_data_reference.py`.\n")
    ax.set_xscale("log")
    ax.set_xticks(xs, [str(n) for n in xs])
    ax.minorticks_off()
    style(ax, f"{ds}: {MLABEL[metric]} vs training-set size", "n_train", MLABEL[metric])
    ax.legend(frameon=False, fontsize=7, loc="upper left" if ds == "credit" else "lower right")
    save(fig, f"learning_{ds}")
    out.append(f"\n![learning curve {ds}](figures/learning_{ds}.png)\n")


def full_data_section(out):
    ref = RES / "full_data_reference.json"
    if not ref.exists():
        return
    d = json.loads(ref.read_text())
    out.append("\n## Full-data classical reference (context for absolute numbers)\n")
    out.append("XGBoost (400 trees, depth 4) on all original features; 5 stratified 80/20 splits of the full "
               "dataset; training rows subsampled (stratified) for the smaller sizes. Fraud is evaluated at its "
               "natural 0.17% rate here, so its PR-AUC is NOT comparable with the 5%-prevalence kernel experiments.\n")
    out.append("| dataset | n_train | ROC-AUC | PR-AUC |")
    out.append("|---|---|---|---|")
    for ds, res in d.items():
        for k, v in res["curve"].items():
            out.append(f"| {ds} | {k} | {fmt_ci(v['roc_auc'])} | {fmt_ci(v['pr_auc'])} |")


# ============================================================================ concentration
def concentration_section(out):
    files = sorted((RES / "concentration").glob("*_seed0.json"))
    if not files:
        out.append("\n_Concentration study: waiting for runs._\n")
        return
    for f in files:
        ds = f.stem.split("_")[0]
        recs = json.loads(f.read_text())
        exact = {r["qubits"]: r for r in recs if r["mode"] == "exact"}
        if not exact:
            continue
        qs = sorted(exact)
        scales = sorted({float(k.split("@")[1]) for k in exact[qs[0]]["kernels"]})
        kinds = ["global", "local", "projected"]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
        for ax, kind in zip(axes, kinds):
            for j, s in enumerate(scales):
                v = [exact[q]["kernels"][f"{kind}@{s:g}"]["offdiag_var"] for q in qs]
                ax.plot(qs, np.maximum(v, 1e-12), color=BLUES[j % len(BLUES)], lw=2, marker="o", ms=4, label=f"s = {s:g}")
            ax.set_yscale("log")
            style(ax, f"{ds}: {kind} kernel", "qubits", "Var of off-diagonal entries" if kind == "global" else None)
        axes[0].legend(frameon=False, fontsize=7, title="bandwidth", title_fontsize=7)
        save(fig, f"concentration_{ds}")

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
        for ax, kind in zip(axes, kinds):
            for j, s in enumerate(scales):
                v = [exact[q]["kernels"][f"{kind}@{s:g}"]["effective_dim"] for q in qs]
                ax.plot(qs, v, color=BLUES[j % len(BLUES)], lw=2, marker="o", ms=4, label=f"s = {s:g}")
            ax.set_yscale("log")
            style(ax, f"{ds}: {kind} kernel", "qubits", "effective dimension" if kind == "global" else None)
        axes[0].legend(frameon=False, fontsize=7, title="bandwidth", title_fontsize=7)
        save(fig, f"effdim_{ds}")

        out.append(f"\n### Concentration and spectrum — {ds} (N=200 training points, seed 0)\n")
        out.append(f"![concentration {ds}](figures/concentration_{ds}.png)\n")
        out.append(f"![effective dimension {ds}](figures/effdim_{ds}.png)\n")
        mid = 0.1 if 0.1 in scales else scales[len(scales) // 2]
        out.append(f"Exact kernels at s = {mid:g}: off-diagonal variance / effective dimension of the centred Gram matrix / class-balanced alignment\n")
        out.append("| qubits | " + " | ".join(kinds) + " | combined (CB-KTA) eff. dim / CB-align |")
        out.append("|---|---|---|---|---|")
        for q in qs:
            ks = exact[q]["kernels"]
            cells = [f"{ks[f'{k}@{mid:g}']['offdiag_var']:.2e} / {ks[f'{k}@{mid:g}']['effective_dim']:.1f} / "
                     f"{ks[f'{k}@{mid:g}']['cb_alignment']:.3f}" for k in kinds]
            cb = exact[q]["combo"]
            out.append(f"| {q} | " + " | ".join(cells) + f" | {cb['effective_dim']:.1f} / {cb['cb_alignment']:.3f} |")

        # preservation under shots / Aer
        pres = {}
        for mode, S in (("shots", 1024), ("shots", 256), ("aer", 1024)):
            rr = {r["qubits"]: r for r in recs if r["mode"] == mode and r["shots"] == S}
            if not rr:
                continue
            q2 = sorted(rr)
            out.append(f"\nEigen-structure preservation, {mode} (S={S}, N={rr[q2[0]]['n_samples']}): "
                       f"centred kernel alignment / leading-eigenspace overlap (adaptive k <= 10) with the exact kernel (1 = perfect)\n")
            cols = [f"global@{mid:g}", f"local@{mid:g}", f"projected@{mid:g}"]
            out.append("| qubits | " + " | ".join(cols) + " | combo plain | combo noise-aware |"
                       + (" raw global diag |" if mode == "aer" else ""))
            out.append("|---|" + "---|" * (len(cols) + 2) + ("---|" if mode == "aer" else ""))
            def cell(d):
                return f"{d.get('kernel_alignment', float('nan')):.3f} / {d['subspace_overlap']:.3f}"
            for q in q2:
                r = rr[q]
                row = f"| {q} | " + " | ".join(cell(r['kernels'][c]) for c in cols)
                row += f" | {cell(r['combo_plain'])} | {cell(r['combo_noise_aware'])} |"
                if mode == "aer":
                    row += f" {r['kernels'][f'global@{mid:g}']['raw_diag_mean']:.3f} |"
                out.append(row)
            if mode == "shots":
                pres[S] = (q2, rr)
        if 1024 in pres and 256 in pres:
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
            series = [(f"global@{mid:g}", "global (s=%g)" % mid), (f"local@{mid:g}", "local (s=%g)" % mid),
                      (f"projected@{mid:g}", "projected (s=%g)" % mid),
                      ("combo_plain", "multi-scale, plain CB-KTA"), ("combo_noise_aware", "multi-scale, noise-aware")]
            for ax, S in zip(axes, (1024, 256)):
                q2, rr = pres[S]
                for i, (key, lab) in enumerate(series):
                    v = [rr[q]["kernels"][key]["kernel_alignment"] if "@" in key else rr[q][key]["kernel_alignment"] for q in q2]
                    ax.plot(q2, v, color=C[i], lw=2, marker=MARK[i], ms=5, label=lab)
                ax.set_xticks(q2)
                style(ax, f"{ds}: {S} shots", "qubits", "centred alignment with exact kernel" if S == 1024 else None)
            axes[0].set_ylim(0.8, 1.0)
            axes[1].legend(frameon=False, fontsize=7, loc="lower right")
            save(fig, f"preservation_{ds}")
            out.append(f"\n![preservation {ds}](figures/preservation_{ds}.png)\n")


# ============================================================================ QAOA
def qaoa_section(out):
    files = sorted((RES / "qaoa").glob("instance*_n12_k6.json"))
    if not files:
        out.append("\n_QAOA: waiting for runs._\n")
        return
    recs = [json.loads(f.read_text()) for f in files]
    mixers = [m for m in ("x", "xy", "xy_complete") if all(m in r["mixers"] for r in recs)]
    label = {"x": "X mixer + penalty", "xy": "XY ring mixer (Dicke init)", "xy_complete": "XY complete mixer (Dicke init)"}
    p_max = min(len(r["mixers"][mixers[0]]) for r in recs)
    out.append(f"\n## QAOA portfolio selection (n=12 assets, k=6, {len(recs)} instances)\n")
    out.append("Normalised approximation ratio r = E[(f−f_min)/(f_max−f_min)] with infeasible outcomes scored 0; "
               "mean [95% t-CI over instances]. Random feasible portfolio: "
               f"{np.mean([r['random_feasible_ratio'] for r in recs]):.3f}.\n")
    out.append("| Mixer | " + " | ".join(f"p={p}" for p in range(1, p_max + 1)) + " |")
    out.append("|---|" + "---|" * p_max)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, m in enumerate(mixers):
        vals = [[r["mixers"][m][p]["ratio"] for r in recs] for p in range(p_max)]
        out.append(f"| {label[m]} | " + " | ".join(fmt_ci(v) for v in vals) + " |")
        mu = [np.mean(v) for v in vals]
        ci = [stats.mean_ci(v) for v in vals]
        xs = list(range(1, p_max + 1))
        ax.plot(xs, mu, color=C[i], lw=2, marker=MARK[i], ms=6, label=label[m])
        ax.fill_between(xs, [c[1] for c in ci], [c[2] for c in ci], color=C[i], alpha=0.12, lw=0)
    ax.axhline(np.mean([r["random_feasible_ratio"] for r in recs]), color=INK2, lw=1, ls=":")
    ax.set_xticks(xs)
    style(ax, "Approximation ratio vs depth (dotted: random feasible)", "QAOA depth p", "approximation ratio")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    save(fig, "qaoa_ratio")
    out.append("\n![qaoa](figures/qaoa_ratio.png)\n")
    out.append("\nAt the deepest p: probability of a feasible outcome / probability of the optimal portfolio\n")
    out.append("| Mixer | P(feasible) | P(optimum) | post-selected ratio |")
    out.append("|---|---|---|---|")
    for m in mixers:
        last = [r["mixers"][m][p_max - 1] for r in recs]
        out.append(f"| {label[m]} | {fmt_ci([x['p_feasible'] for x in last])} | {fmt_ci([x['p_optimal'] for x in last])} | "
                   f"{fmt_ci([x['ratio_postselected'] for x in last])} |")
    if "x" in mixers:
        pens = defaultdict(int)
        for r in recs:
            for x in r["mixers"]["x"]:
                pens[x["penalty"]] += 1
        out.append(f"\nX-mixer penalty chosen (count over instances × depths): " +
                   ", ".join(f"A={k}: {v}" for k, v in sorted(pens.items())))


# ============================================================================ extensions
def qek_note(t, out):
    recs = load(t)
    al_ = [r["qek"]["alignment"] for r in recs if "qek" in r]
    if al_:
        w = np.array([r["qek"]["w"] for r in recs if "qek" in r])
        out.append(f"QEK (`{t}`): trained class-balanced alignment {np.mean(al_):.3f} (mean over {len(al_)} seeds); "
                   f"learned per-feature bandwidths range {w.min():.3f}–{w.max():.3f} (median {np.median(w):.3f}).\n")


def shot_allocation_section(out):
    out.append("\n## Shot allocation: uniform vs two-stage Neyman at equal total budget\n")
    out.append("8 qubits, n_train=400, n_test=1000, 5 seeds. Budget B = S̄ x (number of circuits), i.e. what "
               "uniform allocation spends with S̄ shots per circuit. Neyman: 25% pilot, then S_g ∝ sqrt(A_g / n_g) "
               "(README §3.11, Proposition 3). Kernel error: relative centred error ‖ΔK_c‖²_w / ‖K_c‖²_w of the "
               "combined training kernel with the exact-kernel NAMS weights held fixed. Ratio = Neyman / uniform "
               "per seed (geometric mean over seeds); 'predicted' is the Cauchy–Schwarz gain "
               "(Σ√(A_g n_g))² / (Σ A_g Σ n_g) computed from the pilot weights and noise levels (the measured "
               "error uses the exact-kernel weights, so the two need not agree). Δ = Neyman − uniform, paired by seed.\n")
    D = RES / "shot_allocation"
    figdat = {}
    for ds in data.DATASETS:
        recs = [json.loads(f.read_text()) for f in sorted(D.glob(f"{ds}_q8_n400_seed*.json"))] if D.exists() else []
        if not recs:
            continue
        metric = PRIMARY[ds]
        budgets = sorted({int(b) for r in recs for b in r["budgets"]})
        out.append(f"\n### {ds} ({MLABEL[metric]}, {len(recs)} seeds; exact NAMS-QK "
                   f"{np.mean([r['exact']['nams_qk'][metric] for r in recs]):.3f})\n")
        out.append("| S̄ | kernel err. uniform | kernel err. Neyman | ratio | predicted | NAMS-QK uniform | "
                   "NAMS-QK Neyman | Δ NAMS-QK [95% CI] | CB-KTA uniform | CB-KTA Neyman | Δ CB-KTA | Bloch share of budget |")
        out.append("|" + "---|" * 12)
        fd = defaultdict(list)
        for b in budgets:
            rs = [r["budgets"][str(b)] for r in recs if str(b) in r["budgets"]]
            eu = np.array([r["uniform"]["kernel_error"] for r in rs])
            en = np.array([r["neyman"]["kernel_error"] for r in rs])
            ratio = np.exp(np.mean(np.log(en / eu)))
            pred_ = np.exp(np.mean(np.log([r["neyman"]["predicted_noise"] / r["uniform"]["predicted_noise"] for r in rs])))
            nu = [r["uniform"]["nams_qk"][metric] for r in rs]
            nn = [r["neyman"]["nams_qk"][metric] for r in rs]
            cu = [r["uniform"]["ms_cbkta"][metric] for r in rs]
            cn = [r["neyman"]["ms_cbkta"][metric] for r in rs]
            sh = np.mean([r["neyman"]["bloch_share"] for r in rs])
            shu = np.mean([r["uniform"]["bloch_share"] for r in rs])
            out.append(f"| {b} | {np.mean(eu):.4f} | {np.mean(en):.4f} | {ratio:.2f} | {pred_:.2f} | {np.mean(nu):.3f} | "
                       f"{np.mean(nn):.3f} | {fmt_ci(np.subtract(nn, nu))} | {np.mean(cu):.3f} | {np.mean(cn):.3f} | "
                       f"{fmt_ci(np.subtract(cn, cu))} | {sh:.2f} (uniform {shu:.2f}) |")
            for k, v in (("eu", eu), ("en", en), ("nu", nu), ("nn", nn)):
                fd[k].append(np.mean(v))
        allu = [r["budgets"][str(b)]["uniform"]["nams_qk"][metric] for r in recs for b in budgets]
        alln = [r["budgets"][str(b)]["neyman"]["nams_qk"][metric] for r in recs for b in budgets]
        d = np.subtract(alln, allu)
        out.append(f"\nAll budgets pooled ({len(d)} seed x budget pairs): Δ NAMS-QK {np.mean(d):+.4f}, Neyman better in "
                   f"{int((d > 0).sum())}, worse in {int((d < 0).sum())}.\n")
        figdat[ds] = (budgets, fd, np.mean([r["exact"]["nams_qk"][metric] for r in recs]), metric)
    if not figdat:
        out.append("_not run yet._\n")
        return
    fig, axes = plt.subplots(2, len(figdat), figsize=(4.6 * len(figdat), 6.4), squeeze=False)
    for j, (ds, (budgets, fd, ex, metric)) in enumerate(figdat.items()):
        ax = axes[0, j]
        ax.loglog(budgets, fd["eu"], marker=MARK[0], color=C[0], lw=2, ms=6, label="uniform")
        ax.loglog(budgets, fd["en"], marker=MARK[1], color=C[1], lw=2, ms=6, label="two-stage Neyman")
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.minorticks_off()
        style(ax, f"{ds}: combined-kernel error", "budget (equivalent uniform shots S̄)", "relative centred error")
        ax.legend(frameon=False, fontsize=8)
        ax = axes[1, j]
        ax.semilogx(budgets, fd["nu"], marker=MARK[0], color=C[0], lw=2, ms=6, label="uniform")
        ax.semilogx(budgets, fd["nn"], marker=MARK[1], color=C[1], lw=2, ms=6, label="two-stage Neyman")
        ax.axhline(ex, color=INK2, ls=":", lw=1.2, label="exact kernels")
        ax.set_xticks(budgets, [str(b) for b in budgets])
        ax.minorticks_off()
        style(ax, f"{ds}: NAMS-QK test {MLABEL[metric]}", "budget (equivalent uniform shots S̄)", MLABEL[metric])
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "shot_allocation")
    out.append("\n![shot allocation](figures/shot_allocation.png)\n")


def nystrom_section(out):
    out.append("\n## Nyström global kernels: circuit count vs accuracy (8 qubits, 1024 shots)\n")
    out.append("Circuits: all bandwidths together, train + test. 'local' = Bloch-vector kernels only (ms_local, "
               "3(N+M) circuits per bandwidth); 'full' = NAMS-QK with exact-size global kernels; 'nys m' = NAMS-QK "
               "with Nyström global kernels from m stratified random landmarks. Global-kernel error: relative "
               "centred error vs the exact global kernel, mean over bandwidths. Δ = design − full on NAMS-QK, "
               "paired by seed.\n")
    D = RES / "nystrom"
    figdat = {}
    for ds in data.DATASETS:
        files = sorted(D.glob(f"{ds}_q8_n*_s1024_seed*.json")) if D.exists() else []
        if not files:
            continue
        metric = PRIMARY[ds]
        by_n = defaultdict(list)
        for f in files:
            r = json.loads(f.read_text())
            by_n[r["n_train"]].append(r)
        out.append(f"\n### {ds} ({MLABEL[metric]})\n")
        out.append("| n_train | design | circuits | NAMS-QK | Δ vs full [95% CI] | global-only NAMS | global-kernel error |")
        out.append("|---|---|---|---|---|---|---|")
        fd = {}
        for n in sorted(by_n):
            rs = by_n[n]
            designs = [d for d in rs[0]["designs"] if all(d in r["designs"] for r in rs)]
            full = [r["designs"]["full"]["nams_qk"][metric] for r in rs]
            pts = []
            for d in designs:
                circ = rs[0]["designs"][d]["circuits"]
                meth = "ms_local" if d == "local" else "nams_qk"
                v = [r["designs"][d][meth][metric] for r in rs]
                g = [r["designs"][d]["ms_global"][metric] for r in rs] if d != "local" else None
                if d == "full":
                    err = np.mean([np.mean(list(r["diagnostics"]["full"].values())) for r in rs])
                elif d.startswith("nys"):
                    err = np.mean([np.mean([x["rel_err"] for x in r["diagnostics"][d].values()]) for r in rs])
                else:
                    err = None
                delta = "—" if d == "full" else fmt_ci(np.subtract(v, full))
                out.append(f"| {n} | {d} | {circ:,} | {fmt_ci(v)} | {delta} | "
                           f"{'—' if g is None else f'{np.mean(g):.3f}'} | {'—' if err is None else f'{err:.3f}'} |")
                pts.append((d, circ, np.mean(v)))
            fd[n] = pts
            out.append(f"| | ({len(rs)} seeds) | | | | | |")
        figdat[ds] = (fd, metric)
    if not figdat:
        out.append("_not run yet._\n")
        return
    fig, axes = plt.subplots(1, len(figdat), figsize=(4.8 * len(figdat), 3.6), squeeze=False)
    for j, (ds, (fd, metric)) in enumerate(figdat.items()):
        ax = axes[0, j]
        cols = [BLUES[1], BLUES[3], BLUES[4]] if len(fd) <= 3 else BLUES
        for k, (n, pts) in enumerate(sorted(fd.items())):
            col = cols[min(k, len(cols) - 1)]
            nys = sorted([p for p in pts if p[0].startswith("nys")], key=lambda p: p[1])
            ax.semilogx([p[1] for p in nys], [p[2] for p in nys], marker="o", color=col, lw=2, ms=5,
                        label=f"n={n}: Nyström (m = {', '.join(p[0][3:] for p in nys)})")
            for p in pts:
                if p[0] == "full":
                    ax.semilogx(p[1], p[2], marker="s", color=col, ms=8, ls="none", mec="white", mew=1.5)
                if p[0] == "local":
                    ax.semilogx(p[1], p[2], marker="^", color=col, ms=8, ls="none", mec="white", mew=1.5)
        ax.plot([], [], marker="s", color=INK2, ls="none", label="full global kernels")
        ax.plot([], [], marker="^", color=INK2, ls="none", label="Bloch kernels only")
        style(ax, f"{ds}: NAMS-QK vs circuit count", "circuits (all bandwidths, train + test)", MLABEL[metric])
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    save(fig, "nystrom")
    out.append("\n![nystrom](figures/nystrom.png)\n")


def hardware_section(out):
    files = sorted((RES / "hardware").glob("*/result.json")) if (RES / "hardware").exists() else []
    out.append("\n## Hardware runs (`experiments/hardware.py`)\n")
    if not files:
        out.append("_none yet._\n")
        return
    out.append("Fake backends run locally on Aer with the device's calibration snapshot; real backends on IBM "
               "Quantum. Readout mitigated by inverting the reported per-qubit confusion matrices. One split per "
               "run: no confidence intervals, treat as a feasibility check. Without `--global` only Bloch-vector "
               "kernels are measured, so NAMS-QK and the local-only combination coincide.\n")
    for f in files:
        r = json.loads(f.read_text())
        c = r["config"]
        metric = PRIMARY[c["dataset"]]
        out.append(f"\n**{r['tag']}** — {r['n_circuits']} circuits x {c['shots']} shots, bandwidths {c['scales']}, "
                   f"2-qubit gates per circuit {sorted(set(r['twoq_gates'].values()))}, physical qubits "
                   f"{sorted({tuple(v) for v in r['layout'].values()})}.\n")
        out.append(f"| Method | {MLABEL[metric]} (hardware) | {MLABEL[metric]} (exact, same split) |")
        out.append("|---|---|---|")
        for m, v in r["hardware"].items():
            lab = {"bw_local": "BW-opt. local QK"}.get(m, NAMES.get(m, m))
            out.append(f"| {lab} | {v[metric]:.3f} | {r['exact'][m][metric]:.3f} |")
        for m, v in r["classical"].items():
            out.append(f"| {NAMES.get(m, m)} | {v[metric]:.3f} | |")
        out.append("\nKernel fidelity to the exact kernels: " + "; ".join(
            f"{k} corr {v['corr']:.3f}" for k, v in r["diagnostics"].items() if "corr" in v) + "\n")


def main():
    out = ["# Results report (auto-generated by `python -m experiments.report`)\n",
           "All numbers below are computed from the raw result files; re-run the script after new runs.\n"]
    out.append("\n## Classification — main results (8 qubits, n_train=400, 5 seeds)\n")
    out.append("n_test = 1000 (german: 400, the dataset has 1,000 rows). bank and german are the public datasets "
               "of Miyabe et al. (2023).\n")
    for ds in data.DATASETS:
        for mode, S, title in (("exact", None, "exact kernels"), ("shots", 1024, "1024 shots"), ("shots", 256, "256 shots")):
            t = tag(ds, 8, mode, 400, S)
            main_table(ds, t, out, f"{ds} — {title}")
            weights_summary(ds, t, out)
            if mode == "exact":
                qek_note(t, out)
    out.append("\n## Fraud at its natural prevalence (trained at 5%, tested at 0.172%)\n")
    out.append("8 qubits, n_train=400 (5% fraud), n_test=40,000 drawn at the natural rate 0.172% (about 69 "
               "frauds per test set). PR-AUC of a random scorer = prevalence = 0.0017.\n")
    for mode, S in (("exact", None), ("shots", 1024)):
        t = f"fraud_q8_select_{mode}" + (f"_s{S}" if S else "") + "_n400_te40000p0.00172"
        main_table("fraud", t, out, f"fraud, natural test prevalence, {mode}")
    out.append("\n## Classification — hardware noise (Qiskit Aer)\n")
    out.append("Generic noise model: depolarising p1=3e-4 (sx, x), p2=8e-3 (cx), thermal relaxation T1=150 µs, "
               "T2=100 µs (35 ns / 400 ns gates), symmetric readout error 1.5%; circuits transpiled to "
               "{rz, sx, x, cx} on a linear chain; 1024 shots per circuit; global kernels mitigated by "
               "diagonal normalisation K_ij/sqrt(K_ii K_jj). Device model: see the 'Aer device' tables.\n")
    for ds in data.DATASETS:
        if not load(tag(ds, 6, "exact", 200)):
            continue
        noise_table(ds, out)
        for mode, title in (("aer", "Aer noise"), ("aerx3", "Aer noise x3"), ("zne", "ZNE (x1, x3)"),
                            ("aerdev", "Aer device (IBM Sherbrooke calibration)")):
            if load(tag(ds, 6, mode, 200, 1024)):
                main_table(ds, tag(ds, 6, mode, 200, 1024), out, f"{ds} — {title}, full comparison")
                weights_summary(ds, tag(ds, 6, mode, 200, 1024), out)
    shot_allocation_section(out)
    nystrom_section(out)
    hardware_section(out)
    out.append("\n## Classification — shot budget and qubit scaling\n")
    for ds in ("credit", "fraud"):
        sweep_figure(ds, out)
        qubit_figure(ds, out)
        learning_curve(ds, out)
    full_data_section(out)
    out.append("\n## Fraud prevalence stress test (8 qubits, n_train=600, n_test=2000)\n")
    for prev in ("0.02", "0.10"):
        for mode in ("exact", "shots"):
            main_table("fraud", f"fraud_q8_select_{mode}_prev{prev}_n600", out, f"fraud, prevalence {prev}, {mode}")
    out.append("\n## Kernel concentration and eigenspectrum\n")
    concentration_section(out)
    qaoa_section(out)
    (RES / "REPORT.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote", RES / "REPORT.md")


if __name__ == "__main__":
    main()
