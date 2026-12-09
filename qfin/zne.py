"""Zero-noise extrapolation (ZNE) of quantum-kernel ingredients.

Two estimates of the same circuits, at the device noise level (x1) and with every error rate
multiplied by c (in hardware: pulse stretching, Kandala et al. 2019; here: the Aer noise model
with scaled rates), are combined by first-order Richardson extrapolation

    E_0 = (c E_1 - E_c) / (c - 1)

for every raw quantity: compute-uncompute probabilities (train, test, test diagonal) and
single-qubit Bloch vectors. The bias of first order in the noise strength is removed, at the
price of a larger shot-noise variance, Var(E_0) = (c^2 Var E_1 + Var E_c) / (c - 1)^2
(x 2.5 for c = 3). The noise-aware weighting sees that larger variance through the bootstrap,
which resamples both inputs (see `estimation._resample`).
"""
from __future__ import annotations

from .estimation import Estimates


def _lin(x1, xc, c):
    return (c * x1 - xc) / (c - 1.0)


def extrapolate(e1: Estimates, ec: Estimates, c: float) -> Estimates:
    if e1.shots != ec.shots:
        raise ValueError("ZNE inputs must use the same number of shots")
    return Estimates(_lin(e1.g_tr, ec.g_tr, c), _lin(e1.g_te, ec.g_te, c), _lin(e1.g_diag_te, ec.g_diag_te, c),
                     _lin(e1.b_tr, ec.b_tr, c), _lin(e1.b_te, ec.b_te, c), e1.shots,
                     extra={"zne": (e1, ec, c)})
