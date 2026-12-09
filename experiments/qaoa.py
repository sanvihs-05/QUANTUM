"""QAOA for cardinality-constrained portfolio selection: X (penalty) vs XY mixers.

    python -m experiments.qaoa --instances 0 1 2 3 4 --p-max 5

Each instance draws 12 of 24 large-cap stocks (2019-2024 daily prices), k = 6, risk aversion q.
For the X mixer the penalty A is chosen from a grid per depth by best final approximation
ratio (i.e. the X mixer gets its most favourable penalty). Writes results/qaoa/instance<s>.json.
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

from qfin import qaoa  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--q", type=float, default=2.0)
    ap.add_argument("--p-max", type=int, default=5)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--penalties", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--mixers", nargs="+", default=["x", "xy", "xy_complete"])
    a = ap.parse_args()
    out = ROOT / "results" / "qaoa"
    out.mkdir(parents=True, exist_ok=True)

    for inst in a.instances:
        path = out / f"instance{inst}_n{a.n}_k{a.k}.json"
        if path.exists():
            print("skip", path.name)
            continue
        prob = qaoa.make_instance(a.n, a.k, a.q, seed=inst)
        best_set, best_val = prob.brute_force()
        rec = {"config": vars(a), "instance": inst, "tickers": prob.tickers,
               "optimum": {"assets": best_set, "f": best_val, "f_min": float(prob.f_min)},
               "random_feasible_ratio": float(prob.ft[prob.feasible].mean()),
               "n_feasible": int(prob.feasible.sum()), "mixers": {}}
        for mixer in a.mixers:
            t0 = time.time()
            if mixer == "x":
                per_pen = {}
                for A in a.penalties:
                    per_pen[A] = qaoa.optimise(qaoa.QAOA(prob, "x", penalty=A), a.p_max, a.restarts, seed=inst)
                res = []
                for i in range(a.p_max):
                    A_best = max(a.penalties, key=lambda A: per_pen[A][i]["ratio"])
                    res.append({**per_pen[A_best][i], "penalty": A_best,
                                "by_penalty": {str(A): per_pen[A][i]["ratio"] for A in a.penalties}})
            else:
                res = qaoa.optimise(qaoa.QAOA(prob, mixer), a.p_max, a.restarts, seed=inst)
            rec["mixers"][mixer] = res
            print(f"instance {inst} {mixer:12s} " + " ".join(f"p{r['p']}:{r['ratio']:.3f}" for r in res)
                  + f"  ({time.time() - t0:.0f}s)", flush=True)
        path.write_text(json.dumps(rec, default=float))


if __name__ == "__main__":
    main()
