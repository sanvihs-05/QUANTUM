"""Cardinality-constrained portfolio selection with QAOA: X mixer vs XY mixer.

Problem. Choose exactly k of n assets, equally weighted (weight 1/k each):
    maximise  f(x) = mu^T x / k  -  q * x^T Sigma x / k^2,   x in {0,1}^n,  sum x = k
(mu, Sigma: annualised mean and covariance of daily log returns; q: risk aversion).
This is a QUBO once the constraint is handled.

Normalisation. f is mapped affinely onto [0, 1] over the feasible set:
    f~(x) = (f(x) - f_min) / (f_max - f_min)
(f_min, f_max: worst and best feasible values from exhaustive enumeration, C(12,6) = 924).
The approximation ratio reported everywhere is
    r = E_{x ~ |psi|^2}[ f~(x) * 1{x feasible} ]
i.e. infeasible outcomes score as the worst feasible portfolio. r = 1 iff all probability
sits on the optimum; a uniformly random feasible portfolio scores mean(f~). This is stricter
than the ratio <f>/f_max, which flatters methods when f_min > 0.

Ansatze (p layers, parameters gamma_l, beta_l):
  X mixer   |+>^n,  cost C = f~ - A (sum x - k)^2 (penalty A chosen from a grid), mixer
            exp(-i beta sum_i X_i)                            (Farhi et al., 2014)
  XY mixer  Dicke state |D^n_k>, cost f~, ring XY mixer in parity order
            (odd edges, even edges, closing edge) of exp(-i beta (XX+YY)/2) gates. The mixer
            preserves Hamming weight, so the state never leaves the feasible subspace
            (Hadfield et al., 2019; Wang et al., 2020).
  XY-complete  as XY, but one Trotter step of the complete-graph XY mixer (all n(n-1)/2
            pairs) per layer: more mixing per layer, more two-qubit gates.

Optimisation: L-BFGS-B on the exact expectation; for depth p, start from INTERP
interpolation of the depth p-1 optimum (Zhou et al., 2020), from the depth p-1 optimum padded
with an identity layer (so the objective is monotone in p), and from random restarts; keep
the best.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
PRICES = ROOT / "data" / "portfolio_prices.csv"

# 24 large caps across sectors; instances draw 12 of them.
UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "JPM", "BAC", "GS", "V",
            "XOM", "CVX", "JNJ", "PFE", "UNH", "PG", "KO", "PEP", "WMT", "HD",
            "CAT", "BA", "NEE", "DIS"]


# ============================================================================ data
def load_prices(start="2019-01-01", end="2024-12-31") -> "pd.DataFrame":
    import pandas as pd

    if not PRICES.exists():
        import yfinance as yf

        df = yf.download(UNIVERSE, start=start, end=end, auto_adjust=True, progress=False)["Close"]
        df = df.dropna(how="any")
        PRICES.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PRICES)
    return pd.read_csv(PRICES, index_col=0, parse_dates=True)


def moments(tickers: list[str]) -> tuple[np.ndarray, np.ndarray]:
    px = load_prices()[tickers]
    r = np.log(px).diff().dropna()
    return r.mean().to_numpy() * 252, r.cov().to_numpy() * 252


# ============================================================================ problem
@dataclass
class Problem:
    mu: np.ndarray
    sigma: np.ndarray
    k: int
    q: float
    tickers: list[str]

    @property
    def n(self) -> int:
        return len(self.mu)

    def __post_init__(self):
        n = self.n
        idx = np.arange(2 ** n)
        self.bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
        self.weight = self.bits.sum(1).astype(int)
        self.feasible = self.weight == self.k
        x = self.bits / self.k
        self.f = x @ self.mu - self.q * np.einsum("zi,ij,zj->z", x, self.sigma, x)
        ff = self.f[self.feasible]
        self.f_min, self.f_max = ff.min(), ff.max()
        self.ft = (self.f - self.f_min) / (self.f_max - self.f_min)
        self.opt_index = int(np.flatnonzero(self.feasible)[np.argmax(ff)])

    def brute_force(self):
        best = max(combinations(range(self.n), self.k),
                   key=lambda s: self.f[sum(1 << i for i in s)])
        return [self.tickers[i] for i in best], float(self.f[sum(1 << i for i in best)])


def make_instance(n=12, k=6, q=2.0, seed=0) -> Problem:
    rng = np.random.default_rng(seed)
    tickers = sorted(rng.choice(UNIVERSE, n, replace=False).tolist())
    mu, sigma = moments(tickers)
    return Problem(mu, sigma, k, q, tickers)


# ============================================================================ simulator
def _flip_index(n):
    idx = np.arange(2 ** n)
    return [idx ^ (1 << i) for i in range(n)]


def complete_edges(n):
    """All pairs, ordered as a round-robin tournament so each round is a perfect matching."""
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def ring_parity_edges(n):
    odd = [(i, i + 1) for i in range(0, n - 1, 2)]
    even = [(i, i + 1) for i in range(1, n - 1, 2)]
    close = [(n - 1, 0)] if n > 2 else []
    return odd + even + close


class QAOA:
    def __init__(self, prob: Problem, mixer: str, penalty: float = 0.0):
        self.prob, self.mixer, self.penalty = prob, mixer, penalty
        n = prob.n
        self.n = n
        self.flips = _flip_index(n)
        if mixer == "x":
            self.cost = prob.ft - penalty * (prob.weight - prob.k) ** 2
            self.init = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
        elif mixer in ("xy", "xy_complete"):
            self.cost = np.where(prob.feasible, prob.ft, 0.0)
            init = prob.feasible.astype(complex)
            self.init = init / np.linalg.norm(init)
            idx = np.arange(2 ** n)
            self.swaps = []
            edges = ring_parity_edges(n) if mixer == "xy" else complete_edges(n)
            for i, j in edges:
                bi, bj = (idx >> i) & 1, (idx >> j) & 1
                sel = np.flatnonzero(bi != bj)  # |..01..> and |..10..> components
                partner = sel ^ ((1 << i) | (1 << j))
                self.swaps.append((sel, partner))
        else:
            raise ValueError(mixer)

    def state(self, params: np.ndarray) -> np.ndarray:
        p = len(params) // 2
        gammas, betas = params[:p], params[p:]
        psi = self.init.copy()
        for g, b in zip(gammas, betas):
            psi = psi * np.exp(-1j * g * self.cost)  # phase separator for maximising cost
            c, s = np.cos(b), -1j * np.sin(b)
            if self.mixer == "x":
                for fl in self.flips:
                    psi = c * psi + s * psi[fl]
            else:
                for sel, partner in self.swaps:
                    new = psi.copy()
                    new[sel] = c * psi[sel] + s * psi[partner]
                    psi = new
        return psi

    def expectation(self, params) -> float:
        return float(np.abs(self.state(params)) ** 2 @ self.cost)

    def metrics(self, params) -> dict:
        P = np.abs(self.state(params)) ** 2
        pr = self.prob
        return {
            "ratio": float(P @ np.where(pr.feasible, pr.ft, 0.0)),
            "p_feasible": float(P[pr.feasible].sum()),
            "p_optimal": float(P[pr.opt_index]),
            "ratio_postselected": float(P[pr.feasible] @ pr.ft[pr.feasible] / max(P[pr.feasible].sum(), 1e-12)),
        }


def _interp(prev: np.ndarray) -> np.ndarray:
    """INTERP initialisation (Zhou et al., 2020): depth p-1 -> p by linear interpolation."""
    p = len(prev) // 2
    def up(v):
        out = np.zeros(p + 1)
        for i in range(p + 1):
            left = v[i - 1] if i - 1 >= 0 else 0.0
            right = v[i] if i < p else 0.0
            out[i] = (i / p) * left + ((p - i) / p) * right
        return out
    return np.concatenate([up(prev[:p]), up(prev[p:])])


def optimise(q: QAOA, p_max: int, restarts: int = 10, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    results, prev = [], None
    for p in range(1, p_max + 1):
        # INTERP start, plus the depth p-1 optimum padded with an identity layer (gamma = beta = 0),
        # which guarantees the optimised objective never decreases with depth
        starts = [] if prev is None else [_interp(prev), np.concatenate([prev[:p - 1], [0.0], prev[p - 1:], [0.0]])]
        for _ in range(restarts):
            starts.append(np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)]))
        best = None
        for x0 in starts:
            r = minimize(lambda t: -q.expectation(t), x0, method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        prev = best.x
        results.append({"p": p, "params": best.x.tolist(), "objective": -best.fun, **q.metrics(best.x)})
    return results
