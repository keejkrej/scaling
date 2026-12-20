"""Fit the finite-size-scaling ("critical wall") law derived from extreme-value statistics:

    C(y, K) = A * K^(1-lam) * (d - d_c(K))^(-alpha),   d = y - y*,   d_c(K) = d_c1 * K^(-theta)

and compare with the blog's two-term law (same number of parameters, 5)."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from data import Y_STAR
from fit_twoterm import fit as fit_twoterm, twoterm


def critical(p, d, K):
    lA, a, lam, dc1, th = p
    dc = dc1 * K ** (-th)
    return np.exp(lA) * K ** (1 - lam) * np.clip(d - dc, 1e-9, None) ** (-a)


def fit_critical(med):
    m = med.dropna()
    d, K, C = m.y.values - Y_STAR, m.K.values.astype(float), m.median_cost.values
    best = None
    for x0 in ([8, 1.5, 0.3, 15, 0.3], [6, 1.0, 0.3, 18, 0.5], [10, 2.5, 0.2, 10, 0.2]):
        r = least_squares(lambda p: np.log(critical(p, d, K)) - np.log(C), x0=x0,
                          bounds=([-50, 0.01, -1, 0, 0], [50, 10, 2, 60, 5]))
        if best is None or r.cost < best.cost:
            best = r
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    return best.x, rmse, len(m)


def loo(med, fitter, model):
    """Leave-one-K-out cross-validation: fit on 4 swarm sizes, predict the 5th."""
    m = med.dropna()
    errs = []
    for K in sorted(m.K.unique()):
        tr, te = m[m.K != K], m[m.K == K]
        p = fitter(tr)[0]
        e = np.log(model(p, te.y.values - Y_STAR, te.K.values.astype(float))) - np.log(te.median_cost.values)
        errs.append((K, float(np.sqrt(np.mean(e ** 2)))))
    return errs


if __name__ == "__main__":
    med = pd.read_csv("results/median_crossings.csv")
    pc, rc, n = fit_critical(med)
    pt, rt, _, _ = fit_twoterm(med)
    print(f"critical  : A={np.exp(pc[0]):.3g} alpha={pc[1]:.2f} lam={pc[2]:.2f} d_c1={pc[3]:.1f} (y={Y_STAR+pc[3]:.1f}) theta={pc[4]:.2f}  logRMSE={rc:.3f} n={n}")
    print(f"two-term  : alpha={pt[1]:.2f} lam={pt[2]:.2f} beta={pt[4]:.2f} logRMSE={rt:.3f}")
    lc = loo(med, fit_critical, critical)
    lt = loo(med, lambda m: fit_twoterm(m), twoterm)
    print("leave-one-K-out logRMSE  critical:", [(k, round(e, 3)) for k, e in lc])
    print("leave-one-K-out logRMSE  two-term:", [(k, round(e, 3)) for k, e in lt])
    json.dump(dict(params=dict(zip(["logA", "alpha", "lam", "d_c1", "theta"], map(float, pc))), rmse=rc,
                   loo={str(k): e for k, e in lc}, twoterm_loo={str(k): e for k, e in lt}),
              open("results/critical_fit.json", "w"), indent=1)
