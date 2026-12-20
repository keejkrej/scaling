"""Greedy extremal search on a two-level (architecture x tuning) landscape: a stochastic
model of relay swarms.

State of one lineage (= one artifact passed from leg to leg; the relay's context wipe makes
the dynamics Markov in the artifact):
  score  y = y* + eta + x       eta >= 0 architectural ceiling gap,  x >= 0 tuning headroom
  polish coordinate u = x^(-alpha)          (Jones / record-dynamics coordinate)

One leg (spend c, drawn from the empirical solo leg-cost distribution given its outcome):
  * scratch leg (no artifact yet): eta ~ Weibull(shape b, scale eta0), u = xi_s   (always succeeds)
  * structural leg, prob q:  new architecture  eta' = eta * U^(1/b)  (same density-of-states
      exponent b), tuning is lost: u' = xi_s, with xi_s a fresh successful increment
  * polish leg, prob 1-q:    u' = u + xi,  xi = 0 w.p. 1-p,  else xi = mu * GPD(zeta) (mean-one generalised Pareto)
  Greedy screening: the leg's artifact replaces the incumbent iff its score is strictly lower.
  Lock-in is NOT put in by hand: a structural leg has to beat the polished incumbent within one
  leg, which becomes impossible once the incumbent's headroom x is below a fresh design's.

Greedy swarm of K workers (nanoclimb `greedy` mode): asynchronous, every worker starts each leg
from the incumbent at that moment; pool spend = K * t (all workers spend at a common rate);
within a leg u grows linearly in the leg's spend, which fixes in-leg hitting times.
q = 0 gives the quenched-ceiling limit.
"""
from __future__ import annotations

import heapq
from dataclasses import asdict, dataclass

import numpy as np

Y_STAR = 855.0


@dataclass
class Params:
    alpha: float = 1.5     # polish (Jones) exponent
    p: float = 0.5         # success probability of a polish leg
    log_mu: float = -6.0   # log mean u-increment of a successful leg
    zeta: float = 0.0      # GPD shape of increments: 0 exponential (Gumbel), >0 heavy (Frechet), <0 bounded
    eta0: float = 25.0     # Weibull scale of the scratch ceiling gap (cycles)
    b: float = 2.0         # density-of-states exponent of good architectures
    q: float = 0.0         # probability that a leg attempts a structural move

    def dict(self):
        return {k: float(v) for k, v in asdict(self).items()}


class LegCosts:
    """Empirical leg spends (USD) for successful / stalled legs, resampled i.i.d."""

    def __init__(self, succ, fail):
        self.succ = np.asarray(succ, float)
        self.fail = np.asarray(fail, float)

    def draw(self, rng, success, size=None):
        if size is None:
            return float(rng.choice(self.succ if success else self.fail))
        return np.where(success, rng.choice(self.succ, size), rng.choice(self.fail, size))


def gpd_unit(U, zeta):
    """Generalised-Pareto variate with mean 1 from uniforms U (inverse CDF)."""
    if abs(zeta) < 1e-6:
        return -np.log(U)
    return (U ** (-zeta) - 1.0) / zeta * (1.0 - zeta)


def _xi(rng, P, size=None):
    return np.exp(P.log_mu) * gpd_unit(1.0 - rng.random(size), P.zeta)


def _score(eta, u, alpha):
    return Y_STAR + eta + np.maximum(u, 1e-300) ** (-1.0 / alpha)


def _hit_cost(eta, u0, u1, y, alpha):
    """Fraction of a leg (u: u0 -> u1 linearly) at which the score first reaches <= y (nan: never)."""
    gap = y - Y_STAR - eta
    if gap <= 0:
        return np.nan
    need = gap ** (-alpha)
    if u1 < need:
        return np.nan
    if u0 >= need:
        return 0.0
    return (need - u0) / (u1 - u0)


# ----------------------------------------------------------------------------- K = 1 (vectorised)
def simulate_solo(P: Params, n: int, n_legs: int, costs: LegCosts, rng, targets=(), tol=0.5):
    """n independent solo relays. Returns (hits[n, T], integer scores[n, L], cum spend[n, L])."""
    targets = np.asarray(targets, float) + tol
    eta = P.eta0 * rng.weibull(P.b, n)
    xs = _xi(rng, P, n)
    u = xs.copy()
    c = costs.draw(rng, np.ones(n, bool), n)
    spent = np.zeros(n)
    hits = np.full((n, len(targets)), np.inf)
    scores = np.empty((n, n_legs))
    cum = np.empty((n, n_legs))

    def update_hits(eta_l, u0, u1, t0, cl, mask):
        for j, y in enumerate(targets):
            gap = y - Y_STAR - eta_l
            need = np.where(gap > 0, np.maximum(gap, 1e-12) ** (-P.alpha), np.inf)
            ok = mask & (u1 >= need) & ~np.isfinite(hits[:, j])
            f = np.clip((need - u0) / np.maximum(u1 - u0, 1e-300), 0, 1)
            hits[:, j] = np.where(ok, t0 + f * cl, hits[:, j])

    update_hits(eta, np.zeros(n), u, spent, c, np.ones(n, bool))
    spent = spent + c
    scores[:, 0] = np.round(_score(eta, u, P.alpha))
    cum[:, 0] = spent
    for l in range(1, n_legs):
        struct = rng.random(n) < P.q
        succ = rng.random(n) < P.p
        xi = _xi(rng, P, n)
        # structural candidate
        eta_s = eta * rng.random(n) ** (1.0 / P.b)
        xs = _xi(rng, P, n)
        # polish candidate
        u_p = u + np.where(succ, xi, 0.0)
        eta_c = np.where(struct, eta_s, eta)
        u_c = np.where(struct, xs, u_p)
        u_start = np.where(struct, 0.0, u)
        better = _score(eta_c, u_c, P.alpha) < _score(eta, u, P.alpha)
        cl = costs.draw(rng, better, n)
        update_hits(eta_c, u_start, u_c, spent, cl, better)
        eta = np.where(better, eta_c, eta)
        u = np.where(better, u_c, u)
        spent = spent + cl
        scores[:, l] = np.round(_score(eta, u, P.alpha))
        cum[:, l] = spent
    scores = np.minimum.accumulate(scores, 1)
    return hits, scores, cum


# ----------------------------------------------------------------------------- K workers (event driven)
def simulate_pool(P: Params, K: int, budget: float, costs: LegCosts, rng, targets, tol=0.5,
                  return_trace=False):
    """Asynchronous greedy K-worker relay pool. Returns target -> pool spend at first hit (inf)."""
    targets = np.asarray(targets, float) + tol
    hit = np.full(len(targets), np.inf)
    inc = None  # (eta, u, score)
    heap = []
    trace = []

    def start_leg(w, t):
        if inc is None:
            eta, u0, u1 = P.eta0 * rng.weibull(P.b), 0.0, _xi(rng, P)
            succ = True
        else:
            eta, u, _ = inc
            if rng.random() < P.q:
                eta, u0, u1 = eta * rng.random() ** (1.0 / P.b), 0.0, _xi(rng, P)
                succ = True
            else:
                succ = rng.random() < P.p
                u0, u1 = u, u + (_xi(rng, P) if succ else 0.0)
            succ = bool(_score(eta, u1, P.alpha) < inc[2])
        c = costs.draw(rng, succ)
        heapq.heappush(heap, (t + c, w, eta, u0, u1, t, c))

    for w in range(K):
        start_leg(w, 0.0)
    while heap:
        t_end, w, eta, u0, u1, t0, c = heapq.heappop(heap)
        if K * t0 >= budget:
            continue
        if u1 > u0:
            for i, y in enumerate(targets):
                f = _hit_cost(eta, u0, u1, y, P.alpha)
                if f == f:
                    hit[i] = min(hit[i], K * (t0 + f * c))
            y1 = float(_score(eta, u1, P.alpha))
            if inc is None or y1 < inc[2]:
                inc = (eta, u1, y1)
                if return_trace:
                    trace.append((K * t_end, y1, eta))
        start_leg(w, t_end)
    hit[hit > budget] = np.inf
    return (hit, trace) if return_trace else hit


def quantile_curve(hits, q=0.5):
    """Quantile over runs of hitting cost per target (inf-aware)."""
    hits = np.sort(hits, 0)
    idx = int(np.ceil(q * hits.shape[0])) - 1
    return hits[idx]
