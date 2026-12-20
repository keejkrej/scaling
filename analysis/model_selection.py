"""Compare candidate macro laws on the raw median crossings (in-sample, AIC, leave-one-K-out).

  twoterm   cp d^-a K^(1-l) + ci d^-b / K                         (blog, 5 params)
  crit      A K^(1-l) (d - dc(K))^-a,  dc(K) = dc1 K^-th           (EVT wall, 5)
  crit_c0   c0 K + crit                                            (+ Nelson exploration cost, 6)
  log_c0    c0 K + A K^(1-l) ln(x0 / (d - dc(K))),  x0 = 100        (alpha -> 0 polish limit, 5)
  boxcox_c0 c0 K + A K^(1-l) (x^-a - x0^-a)/a,  x = d - dc(K)      (Jones polish, 6)
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from data import Y_STAR

X0 = 100.0  # headroom after a scratch leg (median first-leg score ~955 => d ~ 100)


def _boxcox(x, a):
    """(x^-a - x0^-a)/a  ->  ln(x0/x) as a -> 0 (Jones polish cost to reach headroom x)."""
    x = np.minimum(x, X0 / 1.0001)
    if a < 1e-6:
        return np.log(X0 / x)
    return (x ** -a - X0 ** -a) / a


def _dc(dc1, th, K):
    return dc1 * K ** (-th)


MODELS = {
    "twoterm": (lambda p, d, K: np.exp(p[0]) * d ** -p[1] * K ** (1 - p[2]) + np.exp(p[3]) * d ** -p[4] / K,
                [[8, 1.4, .3, 14, 3.7], [6, 1, .2, 10, 3]], ([-50, 0, -1, -50, 0], [50, 10, 2, 50, 15])),
    "crit": (lambda p, d, K: np.exp(p[0]) * K ** (1 - p[2]) * np.clip(d - _dc(p[3], p[4], K), 1e-9, None) ** -p[1],
             [[8, 1.5, .3, 15, .3], [6, 1, .3, 18, .5], [10, 2.5, .2, 10, .2]], ([-50, .01, -1, 0, 0], [50, 10, 2, 60, 5])),
    "crit_c0": (lambda p, d, K: np.exp(p[5]) * K + np.exp(p[0]) * K ** (1 - p[2]) * np.clip(d - _dc(p[3], p[4], K), 1e-9, None) ** -p[1],
                [[8, 1.5, .3, 15, .3, 2], [6, 1, .3, 18, .5, 3], [10, 2.5, .2, 10, .2, 1]], ([-50, .01, -1, 0, 0, -10], [50, 10, 2, 60, 5, 8])),
    "log_c0": (lambda p, d, K: np.exp(p[4]) * K + np.exp(p[0]) * K ** (1 - p[1]) * np.log(np.clip(X0 / np.clip(d - _dc(p[2], p[3], K), 1e-9, None), 1.0001, None)),
               [[4, .3, 15, .3, 2], [3, .2, 18, .6, 3], [5, .5, 10, .2, 1]], ([-50, -1, 0, 0, -10], [50, 2, 60, 5, 8])),
    "boxcox_c0": (lambda p, d, K: np.exp(p[5]) * K + np.exp(p[0]) * K ** (1 - p[1]) * _boxcox(np.clip(d - _dc(p[2], p[3], K), 1e-9, None), p[4]),
                  [[4, .3, 25, .2, 0.1, 1.6], [3, .2, 18, .6, 1.0, 3], [8, .3, 15, .3, 1.5, 1]], ([-50, -1, 0, 0, 0, -10], [50, 2, 60, 5, 6, 8])),
}
NAMES = {"twoterm": ["lcp", "alpha", "lam", "lci", "beta"], "crit": ["lA", "alpha", "lam", "dc1", "theta"],
         "crit_c0": ["lA", "alpha", "lam", "dc1", "theta", "lc0"], "log_c0": ["lA", "lam", "dc1", "theta", "lc0"],
         "boxcox_c0": ["lA", "lam", "dc1", "theta", "alpha", "lc0"]}


def fit(name, m):
    f, x0s, bounds = MODELS[name]
    d, K, C = m.y.values - Y_STAR, m.K.values.astype(float), m.median_cost.values
    best = None
    for x0 in x0s:
        r = least_squares(lambda p: np.log(f(p, d, K)) - np.log(C), x0=x0, bounds=bounds)
        if best is None or r.cost < best.cost:
            best = r
    return best.x, best.fun


def evaluate(med):
    m = med.dropna(subset=["median_cost"])
    out = {}
    for name, (f, _, _) in MODELS.items():
        p, res = fit(name, m)
        n, k = len(res), len(p)
        rss = float(np.sum(res ** 2))
        loo = {}
        for K in sorted(m.K.unique()):
            tr, te = m[m.K != K], m[m.K == K]
            pp, _ = fit(name, tr)
            e = np.log(f(pp, te.y.values - Y_STAR, te.K.values.astype(float))) - np.log(te.median_cost.values)
            loo[int(K)] = float(np.sqrt(np.mean(e ** 2)))
        out[name] = dict(params=dict(zip(NAMES[name], map(float, p))), k=k, n=n, logRMSE=float(np.sqrt(rss / n)),
                         AIC=float(n * np.log(rss / n) + 2 * k), loo=loo,
                         loo_swarms=float(np.sqrt(np.mean([loo[K] ** 2 for K in loo if K > 1]))))
    return out


if __name__ == "__main__":
    med = pd.read_csv("results/median_crossings.csv")
    out = evaluate(med)
    for k, v in out.items():
        print(f"{k:8s} k={v['k']} logRMSE={v['logRMSE']:.3f} AIC={v['AIC']:.1f} LOO-K(swarms)={v['loo_swarms']:.3f} "
              f"LOO={ {kk: round(vv, 2) for kk, vv in v['loo'].items()} }")
        print("          ", {kk: round(vv, 3) for kk, vv in v["params"].items()})
    json.dump(out, open("results/model_selection.json", "w"), indent=1)
