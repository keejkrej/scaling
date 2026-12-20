"""Calibrate the two-level greedy-search model on SOLO (K=1) relays only.

Fit targets (all K=1; swarm data is held out for predict_swarms.py):
  * Kaplan-Meier 25/50/75% quantiles of the hitting cost C(y) at every target y
  * score distribution after the first (from-scratch) leg
  * per-leg probability of improving the integer score, binned by the gap y - y*
  * score distribution at $110 (all 32 relays) and at $480 (the 12 long relays)
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from crossings import km_quantile
from data import SCALING_POOLS, evals
from model import LegCosts, Params, Y_STAR, quantile_curve, simulate_solo

QS = (0.25, 0.5, 0.75)
BINS = [0, 20, 25, 30, 35, 45, 60, 80, 200]
W_DY = float(__import__('os').environ.get('W_DY', 0.7))
NAMES = list(Params.__dataclass_fields__)
BOUNDS = dict(alpha=(0.02, 4.0), p=(0.05, 0.95), log_mu=(-14, 0), zeta=(-0.9, 0.9),
              eta0=(3, 80), b=(0.5, 12), q=(0.0, 0.5))


def solo_targets():
    tab = pd.read_csv("results/run_crossings.csv")
    legs = pd.read_csv("results/legs_v4.csv")
    t1 = tab[tab.K == 1]
    data = {q: {y: km_quantile(g.cost, g.censored, q) for y, g in t1.groupby("y")} for q in QS}
    l1 = legs[legs.K == 1]
    poli = l1[l1.s < 1e5]
    costs = LegCosts(poli[poli.imp].c.values, poli[~poli.imp].c.values)
    b = pd.cut(poli.d0, BINS)
    micro = dict(fresh=l1[l1.s > 1e5].e.values,
                 p_imp=poli.groupby(b, observed=False).imp.mean().values,
                 n_imp=poli.groupby(b, observed=False).imp.size().values,
                 dy=[(poli.d0 - poli.d1)[(b.cat.codes == j) & poli.imp].values for j in range(len(BINS) - 1)],
                 y110=np.array([evals(p)[evals(p).usd <= 110].score.min() for p in SCALING_POOLS[:32]]),
                 y480=np.array([evals(p)[evals(p).usd <= 480].score.min() for p in SCALING_POOLS[20:32]]))
    return data, costs, micro


def make_objective(data, costs, micro, fixed=None, n=2500, n_legs=70, seed=0):
    ys = sorted(data[0.5])
    fixed = fixed or {}
    free = [k for k in NAMES if k not in fixed]

    def params(v):
        d = dict(fixed)
        d.update(zip(free, v))
        return Params(**d)

    def obj(v, detail=False):
        P = params(v)
        rng = np.random.default_rng(seed)
        hits, sc, cs = simulate_solo(P, n, n_legs, costs, rng, ys)
        res = []
        for q in QS:  # macro: hitting-cost quantiles
            mod = quantile_curve(hits, q)
            for j, y in enumerate(ys):
                d = data[q][y]
                if not np.isnan(d):
                    res.append(np.log(mod[j]) - np.log(d) if np.isfinite(mod[j]) else 3.0)
        n_macro = len(res)
        qs = [0.1, 0.25, 0.5, 0.75, 0.9]  # first leg
        res += list((np.quantile(sc[:, 0], qs) - np.quantile(micro["fresh"], qs)) / 10.0)
        s0, s1 = sc[:, :-1].ravel(), sc[:, 1:].ravel()  # per-leg improvement probability
        live = cs[:, :-1].ravel() < 900
        d0, imp = s0[live] - Y_STAR, (s1 < s0)[live]
        idx = np.digitize(d0, BINS) - 1
        for j in range(len(BINS) - 1):
            m = idx == j
            pm = imp[m].mean() if m.sum() > 20 else 0.0
            pd_, nd = micro["p_imp"][j], micro["n_imp"][j]
            res.append((pm - pd_) / max(np.sqrt(pd_ * (1 - pd_) / nd), 0.04) / 3)
            dyd = micro["dy"][j]  # size distribution of visible gains (pins the EVT tail of xi)
            dym = (s0 - s1)[live][m & imp]
            if len(dyd) >= 9 and len(dym) >= 20:
                res += list(np.log(np.quantile(dym, [0.5, 0.75, 0.9]) / np.quantile(dyd, [0.5, 0.75, 0.9])) * W_DY)
            elif len(dyd) >= 9:
                res += [3.0 * W_DY] * 3
        for key, B in (("y110", 110), ("y480", 480)):  # score at fixed budget
            k = np.clip(np.argmax(cs > B, 1) - 1, 0, None)
            at = sc[np.arange(len(sc)), k]
            res += list((np.quantile(at, QS) - np.quantile(micro[key], QS)) / 5.0)
        res = np.array(res)
        if detail:
            return res, n_macro
        return float(np.mean(res ** 2))

    return obj, params, [BOUNDS[k] for k in free]


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "plastic"
    fixed = {"q": 0.0} if which.startswith("quenched") else {}
    data, costs, micro = solo_targets()
    obj, params, bounds = make_objective(data, costs, micro, fixed)
    r = differential_evolution(obj, bounds, seed=1, maxiter=int(sys.argv[2]) if len(sys.argv) > 2 else 80,
                               popsize=15, tol=1e-8, polish=True, updating="immediate")
    P = params(r.x)
    res, nm = obj(r.x, detail=True)
    print(which, P, f"loss={r.fun:.4f} macro logRMSE={np.sqrt(np.mean(res[:nm]**2)):.3f}")
    json.dump(P.dict(), open(f"results/solo_calibration_{which}.json", "w"), indent=1)
