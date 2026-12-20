"""Re-fit the blog's two-term law C = cp d^-a K^(1-l) + ci d^-b / K  (d = y - y*) to raw medians."""
import json

import numpy as np
from scipy.optimize import least_squares

from crossings import median_crossings, run_table
from data import Y_STAR


def twoterm(p, d, K):
    lcp, a, lam, lci, b = p
    return np.exp(lcp) * d ** -a * K ** (1 - lam) + np.exp(lci) * d ** -b / K


def fit(med, y_star=Y_STAR):
    m = med.dropna()
    d, K, C = m.y.values - y_star, m.K.values.astype(float), m.median_cost.values
    res = least_squares(lambda p: np.log(twoterm(p, d, K)) - np.log(C), x0=[8, 1.4, 0.3, 14, 3.7],
                        bounds=([-50, 0, -1, -50, 0], [50, 10, 2, 50, 15]))
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    ss = np.sum((np.log(C) - np.log(C).mean()) ** 2)
    r2 = 1 - np.sum(res.fun ** 2) / ss
    return res.x, rmse, r2, len(m)


if __name__ == "__main__":
    tab = run_table()
    tab.to_csv("results/run_crossings.csv", index=False)
    med = median_crossings(tab)
    med.to_csv("results/median_crossings.csv", index=False)
    print(med.pivot(index="y", columns="K", values="median_cost").round(0))
    p, rmse, r2, n = fit(med)
    print(f"n={n} alpha={p[1]:.2f} lambda={p[2]:.2f} beta={p[4]:.2f} cp={np.exp(p[0]):.3g} ci={np.exp(p[3]):.3g} logRMSE={rmse:.3f} R2(log)={r2:.3f}")
    json.dump(dict(alpha=p[1], lam=p[2], beta=p[4], lcp=p[0], lci=p[3], rmse=rmse, r2=r2, n=n), open("results/twoterm_fit.json", "w"), indent=1)
