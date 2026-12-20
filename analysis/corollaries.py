"""Corollaries of the fitted critical-wall law + a model-free swarm-vs-fleet comparison."""
import json

import numpy as np
import pandas as pd

from data import SCALING_POOLS, Y_STAR, evals
from model_selection import MODELS, _boxcox, _dc, fit

med = pd.read_csv("results/median_crossings.csv").dropna(subset=["median_cost"])
p, _ = fit("boxcox_c0", med)
f = MODELS["boxcox_c0"][0]
lA, lam, dc1, th, a, lc0 = p
out = dict(params=dict(A=float(np.exp(lA)), lam=float(lam), dc1=float(dc1), theta=float(th), alpha=float(a),
                       c0=float(np.exp(lc0)), b_implied=float((1 - lam) / th)))

# optimal constant swarm size and cost ratio vs solo
Ks = np.unique(np.round(np.logspace(0, np.log10(512), 400)).astype(int))
rows = []
for y in [950, 930, 910, 900, 895, 890, 886, 884, 882, 880, 878, 876, 874, 870]:
    d = y - Y_STAR
    C = np.array([f(p, np.array([d]), np.array([float(K)]))[0] if d > _dc(dc1, th, K) else np.inf for K in Ks])
    k = int(np.argmin(C))
    c1 = C[0]
    rows.append(dict(y=y, K_star=int(Ks[k]), C_star=float(C[k]), C_solo=float(c1),
                     C4=float(C[Ks.tolist().index(4)]), C32=float(C[Ks.tolist().index(32)])))
kt = pd.DataFrame(rows)
print(kt.round(1).to_string(index=False))
# local effective exponent of the polish term (what a power-law fit "sees")
for K in (1, 4, 32):
    for y in (950, 900, 885):
        d = y - Y_STAR
        x = d - _dc(dc1, th, K)
        beff = d * x ** (-a - 1) / _boxcox(x, a)
        print(f"K={K:2d} y={y}: local exponent -dlnC_polish/dln(y-y*) = {beff:.2f}")


# model-free swarm vs fleet at equal total spend: bootstrap fleets of 4 solo relays at $100 each
def score_at(pool, B):
    e = evals(pool)
    s = e[e.usd <= B].score
    return s.min() if len(s) else np.inf


solo100 = np.array([score_at(q, 100) for q in SCALING_POOLS[:32]])
swarm400 = np.array([score_at(q, 400) for q in SCALING_POOLS[32:40]])
rng = np.random.default_rng(0)
fleets = rng.choice(solo100, (20000, 4)).min(1)
out["fleet_vs_swarm"] = dict(fleet4x100_median=float(np.median(fleets)), fleet_IQR=list(map(float, np.percentile(fleets, [25, 75]))),
                             swarm4_400_median=float(np.median(swarm400)), swarm_IQR=list(map(float, np.percentile(swarm400, [25, 75]))),
                             swarm_scores=swarm400.tolist(),
                             P_swarm_beats_random_fleet=float(np.mean(rng.choice(swarm400, 20000) < fleets)))
print(out["fleet_vs_swarm"])
out["K_star"] = rows
json.dump(out, open("results/corollaries.json", "w"), indent=1)
