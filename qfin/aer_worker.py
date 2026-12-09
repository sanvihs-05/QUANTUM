"""Subprocess entry point for Qiskit Aer simulations (see qfin/__init__.py for why).

    python -m qfin.aer_worker <input.npz> <output.npy>

input.npz holds n, reps, kind, values, noisy, cfg (JSON). Only numpy, qiskit and qiskit-aer
are imported here; OpenBLAS is limited to one thread so it cannot clash with Aer's OpenMP.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from qfin import estimation as est  # noqa: E402  (numpy/qiskit only)


def main(inp: str, out: str) -> None:
    z = np.load(inp)
    cfg = est.NoiseConfig(**json.loads(str(z["cfg"])))
    P = est._aer_probs_inprocess(int(z["n"]), int(z["reps"]), str(z["kind"]), z["values"], cfg,
                                 bool(z["noisy"]))
    np.save(out, P)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
