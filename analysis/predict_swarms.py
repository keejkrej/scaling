"""Out-of-sample test: swarm hitting costs predicted from the K=1-calibrated QCGES model.

No parameter is fitted on swarm data. The model is simulated as an asynchronous greedy
K-worker relay pool (exactly nanoclimb's `greedy` mode) and its median hitting cost
C(y, K) is compared with the observed medians for K = 4, 8, 16, 32.
"""
import json
import sys

import numpy as np
import pandas as pd

from calibrate_solo import solo_targets
from crossings import TARGETS
from model import Params, simulate_pool

KS = [1, 4, 8, 16, 32]


def predict(P, costs, n_runs=400, seed=7, ks=KS, budget_per_worker=4000.0):
    out = []
    rng = np.random.default_rng(seed)
    for K in ks:
        hits = np.array([simulate_pool(P, K, budget_per_worker * K, costs, rng, TARGETS) for _ in range(n_runs)])
        for j, y in enumerate(TARGETS):
            h = np.sort(hits[:, j])
            q = lambda a: float(np.quantile(h, a)) if np.isfinite(np.quantile(h, a)) else np.inf
            out.append(dict(K=K, y=y, pred_q25=q(0.25), pred_median=q(0.5), pred_q75=q(0.75),
                            p_hit=float(np.isfinite(h).mean())))
    return pd.DataFrame(out)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "plastic"
    calib = f"results/solo_calibration_{which}.json"
    P = Params(**json.load(open(calib)))
    _, costs, _ = solo_targets()
    pred = predict(P, costs)
    med = pd.read_csv("results/median_crossings.csv")
    m = med.merge(pred, on=["K", "y"])
    m.to_csv(f"results/swarm_prediction_{which}.csv", index=False)
    ok = m.dropna(subset=["median_cost"])
    ok = ok[np.isfinite(ok.pred_median)]
    for K, g in ok.groupby("K"):
        e = np.log(g.pred_median) - np.log(g.median_cost)
        print(f"K={K:2d} n={len(g):2d} bias={e.mean():+.3f} logRMSE={np.sqrt((e**2).mean()):.3f}")
    sw = ok[ok.K > 1]
    e = np.log(sw.pred_median) - np.log(sw.median_cost)
    print(f"held-out swarms: n={len(sw)} logRMSE={np.sqrt((e**2).mean()):.3f}")
    print(m.pivot(index="y", columns="K", values="pred_median").round(0))
