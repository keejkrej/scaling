"""Joint fit of the microscopic simulator to ALL median crossings (K = 1..32).

Demonstrates that the two-level greedy-search model generates the observed scaling law with
physically interpretable micro-parameters (compare with the micro measurements in micro.py)."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from calibrate_solo import solo_targets
from crossings import TARGETS
from model import Params, quantile_curve, simulate_pool, simulate_solo

NAMES = list(Params.__dataclass_fields__)
LO = dict(alpha=0.02, p=0.05, log_mu=-14, zeta=-0.9, eta0=3, b=0.5, q=0.0)
HI = dict(alpha=4.0, p=0.98, log_mu=3, zeta=0.9, eta0=80, b=12, q=0.6)
N_RUNS = {1: 1500, 4: 64, 8: 48, 16: 40, 32: 32}


def simulate_medians(P, costs, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    hits, _, _ = simulate_solo(P, N_RUNS[1], 90, costs, rng, TARGETS)
    out[1] = quantile_curve(hits, 0.5)
    for K in (4, 8, 16, 32):
        h = np.array([simulate_pool(P, K, 160.0 * K, costs, rng, TARGETS) for _ in range(N_RUNS[K])])
        out[K] = quantile_curve(h, 0.5)
    return out


def objective(costs, med):
    m = med.dropna(subset=["median_cost"])

    def f(v):
        v = np.clip(v, [LO[k] for k in NAMES], [HI[k] for k in NAMES])
        P = Params(*v)
        sim = simulate_medians(P, costs)
        res = []
        for r in m.itertuples():
            s = sim[r.K][TARGETS.index(r.y)]
            res.append(np.log(s / r.median_cost) if np.isfinite(s) else 3.0)
        return float(np.sqrt(np.mean(np.square(res))))

    return f


if __name__ == "__main__":
    _, costs, _ = solo_targets()
    med = pd.read_csv("results/median_crossings.csv")
    f = objective(costs, med)
    bounds = [(LO[k], HI[k]) for k in NAMES]
    bounds[NAMES.index("log_mu")] = (-8, 1)
    bounds[NAMES.index("alpha")] = (0.02, 2.5)
    r = differential_evolution(f, bounds, seed=2, maxiter=int(sys.argv[1]) if len(sys.argv) > 1 else 50, popsize=15,
                               tol=1e-6, polish=False, updating="immediate")
    print("joint", dict(zip(NAMES, np.round(r.x, 3))), "logRMSE", round(r.fun, 4), flush=True)
    json.dump(dict(zip(NAMES, map(float, r.x))) | {"logRMSE": float(r.fun)}, open("results/joint_calibration.json", "w"), indent=1)
