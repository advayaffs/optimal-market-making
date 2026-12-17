"""How close do simple market-making rules get to the optimal one?

One order may arrive per step. The maker posts a bid `db` ticks below the mid
and an ask `da` ticks above it. The state is (inventory q, signal s), where
s in {-1, 0, +1} is an observed order-flow signal.

  chance bid is hit     A * exp(-k * db) * (1 - beta * s)
  chance ask is lifted  A * exp(-k * da) * (1 + beta * s)
  after a fill          the mid jumps `kappa` ticks against the maker
  every step            the mid drifts mu * s and has noise with std sigma
  score                 average profit per step - phi * sigma^2 * average q^2

The score of any rule is computed exactly from its long-run state frequencies,
so comparisons carry no simulation noise. simulate() is an independent check.
"""
from dataclasses import dataclass, replace
from itertools import product

import numpy as np

SIGNALS = (-1, 0, 1)
DEPTHS = np.arange(0, 10.25, 0.25)          # allowed quote distances, in ticks


@dataclass(frozen=True)
class Market:
    A: float = 0.4        # arrival chance per side at zero depth
    k: float = 0.5        # how fast fills fade with depth
    kappa: float = 0.5    # adverse selection: mid jump after a fill
    sigma: float = 1.0    # mid noise per step
    mu: float = 0.1       # drift per step when the signal is on
    beta: float = 0.3     # how lopsided order flow is when the signal is on
    stay: float = 0.95    # chance the signal keeps its value
    phi: float = 0.005    # dislike of inventory risk
    limit: int = 10       # largest position allowed

    def signal_matrix(self):
        move = (1 - self.stay) / 2
        return np.full((3, 3), move) + np.eye(3) * (self.stay - move)


def fill_chances(m, s, db, da):
    return (m.A * np.exp(-m.k * db) * (1 - m.beta * s),
            m.A * np.exp(-m.k * da) * (1 + m.beta * s))


def carry(m, q, s):
    """Expected value, per step, of holding q after trading."""
    return q * m.mu * s - m.phi * m.sigma ** 2 * q * q


def evaluate(m, policy):
    """Exact long-run averages for policy[(q, s)] = (bid depth, ask depth)."""
    qs = range(-m.limit, m.limit + 1)
    index = {state: i for i, state in enumerate(product(qs, SIGNALS))}
    n, S = len(index), m.signal_matrix()
    P, profit, risk = np.zeros((n, n)), np.zeros(n), np.zeros(n)
    for (q, s), i in index.items():
        db, da = policy[q, s]
        fb, fa = fill_chances(m, s, db, da)
        fb, fa = fb * (q < m.limit), fa * (q > -m.limit)
        for p, q2, edge in ((fb, q + 1, db - m.kappa * (q + 1)),
                            (fa, q - 1, da + m.kappa * (q - 1)),
                            (1 - fb - fa, q, 0.0)):
            if p == 0:
                continue
            profit[i] += p * (edge + q2 * m.mu * s)
            risk[i] += p * q2 * q2
            for j, s2 in enumerate(SIGNALS):
                P[i, index[q2, s2]] += p * S[SIGNALS.index(s), j]
    # Long-run frequencies solve pi P = pi with sum(pi) = 1.
    pi = np.linalg.lstsq(np.vstack([P.T - np.eye(n), np.ones(n)]),
                         np.append(np.zeros(n), 1), rcond=None)[0]
    mean, q2 = pi @ profit, pi @ risk
    return {"score": mean - m.phi * m.sigma ** 2 * q2, "profit": mean, "inventory_rms": q2 ** 0.5}


def solve(m, tol=1e-10, max_iter=200_000):
    """Optimal quotes by relative value iteration on the Bellman equation."""
    Q, S = m.limit, m.signal_matrix()
    h, qs = np.zeros((2 * Q + 1, 3)), np.arange(-Q, Q + 1)
    for _ in range(max_iter):
        future = h @ S.T + np.array([[carry(m, q, s) for s in SIGNALS] for q in qs])
        new, choice = np.empty_like(h), {}
        for j, s in enumerate(SIGNALS):
            fb, fa = fill_chances(m, s, DEPTHS, DEPTHS)
            for i, q in enumerate(qs):
                stay = future[i, j]
                bid = fb * (DEPTHS - m.kappa * (q + 1) + future[i + 1, j] - stay) if q < Q else np.zeros(1)
                ask = fa * (DEPTHS + m.kappa * (q - 1) + future[i - 1, j] - stay) if q > -Q else np.zeros(1)
                b, a = bid.argmax(), ask.argmax()
                choice[q, s] = (DEPTHS[b], DEPTHS[a])
                new[i, j] = stay + bid[b] + ask[a]
        step = new - h
        h = new - new[Q, 1]
        if step.max() - step.min() < tol:
            return choice, step.mean()
    raise RuntimeError("value iteration did not converge")


def rule(m, base, skew=0.0, tilt=0.0):
    """Simple rule: centre quotes at mid - skew * q + tilt * s, `base` ticks each side."""
    def snap(x):
        return float(np.clip(round(x * 4) / 4, DEPTHS[0], DEPTHS[-1]))
    return {(q, s): (snap(base + skew * q - tilt * s), snap(base - skew * q + tilt * s))
            for q in range(-m.limit, m.limit + 1) for s in SIGNALS}


BASES, SKEWS, TILTS = np.arange(1, 5.1, 0.25), np.arange(0, 1.01, 0.05), np.arange(0, 3.1, 0.25)


def best_rule(m, use_skew=True, use_tilt=True):
    """Best settings of the simple rule, by exact scoring on a grid."""
    grid = product(BASES, SKEWS if use_skew else [0], TILTS if use_tilt else [0])
    if use_skew and use_tilt:               # coordinate search: the full grid is slow
        x = [2.5, 0.2, 0.5]
        for _ in range(6):
            old = list(x)
            for i, axis in enumerate((BASES, SKEWS, TILTS)):
                x[i] = max(axis, key=lambda v: evaluate(m, rule(m, *(x[:i] + [v] + x[i + 1:])))["score"])
            if x == old:
                break
        return tuple(float(v) for v in x)
    return tuple(float(v) for v in max(grid, key=lambda g: evaluate(m, rule(m, *g))["score"]))


def simulate(m, policy, steps=20_000, paths=400, seed=0):
    """Monte Carlo check that shares no code with evaluate() beyond the fill formula."""
    rng, S = np.random.default_rng(seed), m.signal_matrix()
    db = np.array([[policy[q, s][0] for s in SIGNALS] for q in range(-m.limit, m.limit + 1)])
    da = np.array([[policy[q, s][1] for s in SIGNALS] for q in range(-m.limit, m.limit + 1)])
    q, j = np.zeros(paths, int), np.ones(paths, int)
    cash, mid, sumq2 = np.zeros(paths), np.zeros(paths), np.zeros(paths)
    edges = S.cumsum(axis=1)
    for _ in range(steps):
        s = j - 1
        b, a = db[q + m.limit, j], da[q + m.limit, j]
        fb, fa = fill_chances(m, s, b, a)
        u = rng.random(paths)
        bought = (u < fb) & (q < m.limit)
        sold = (u > 1 - fa) & (q > -m.limit)
        cash += np.where(sold, mid + a, 0) - np.where(bought, mid - b, 0)
        q += bought.astype(int) - sold
        mid += m.kappa * (sold.astype(int) - bought) + m.mu * s + m.sigma * rng.standard_normal(paths)
        sumq2 += q * q
        j = (rng.random(paths)[:, None] > edges[j]).sum(axis=1).clip(0, 2)
    score = (cash + q * mid) / steps - m.phi * m.sigma ** 2 * sumq2 / steps
    return score.mean(), score.std(ddof=1) / paths ** 0.5


def with_changes(m, **kw):
    return replace(m, **kw)
