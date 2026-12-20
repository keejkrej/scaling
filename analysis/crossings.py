"""Median hitting cost C(y, K) from raw pool trajectories (Kaplan-Meier, right-censored)."""
import numpy as np
import pandas as pd

from data import SCALING_POOLS, evals, final_spend, hitting_cost, pool_K

TARGETS = [958, 950, 940, 930, 920, 915, 910, 905, 900, 897, 894, 891, 888, 886, 884, 882, 880, 878, 876, 874]


def km_quantile(times, censored, q=0.5, min_at_risk=2):
    """Kaplan-Meier q-quantile of hitting cost; nan if not identified (or if the
    estimate rests on fewer than `min_at_risk` surviving runs, the usual KM tail instability)."""
    t = np.asarray(times, float)
    c = np.asarray(censored, bool)
    if not c.any():  # no censoring: ordinary sample quantile (midpoint convention)
        return float(np.quantile(t, q))
    order = np.lexsort((c, t))  # events before censorings at ties
    t, c = t[order], c[order]
    n = len(t)
    S = 1.0
    for i in range(n):
        at_risk = n - i
        if at_risk < min_at_risk:
            return np.nan
        if not c[i]:
            S *= 1 - 1 / at_risk
            if S <= 1 - q + 1e-12:
                return t[i]
    return np.nan


def run_table(pools=SCALING_POOLS, targets=TARGETS):
    rows = []
    for p in pools:
        B = final_spend(p)
        for y in targets:
            h = hitting_cost(p, y)
            rows.append(dict(pool=p, K=pool_K(p), y=y, cost=min(h, B), censored=not np.isfinite(h), budget=B))
    return pd.DataFrame(rows)


def median_crossings(tab: pd.DataFrame, q=0.5) -> pd.DataFrame:
    out = []
    for (K, y), g in tab.groupby(["K", "y"]):
        m = km_quantile(g.cost, g.censored, q)
        out.append(dict(K=K, y=y, n=len(g), hits=int((~g.censored).sum()), median_cost=m))
    return pd.DataFrame(out)
