"""Emergent behaviour of the jointly calibrated microscopic simulator (nothing below was fitted):
  * the two-term law fitted to simulated medians -> effective (alpha, lambda, beta)
  * theory S(K) / lambda for the calibrated gain law
  * emergent aging p(s) and emergent structural-acceptance (lock-in) hazard vs leg number
"""
import json

import numpy as np
import pandas as pd

from calibrate_solo import solo_targets
from crossings import TARGETS
from fit_twoterm import fit as fit2
from model import Params, Y_STAR, _score, _xi, quantile_curve, simulate_pool, simulate_solo
from predict_swarms import predict
from theory import lambda_secant

J = json.load(open("results/joint_calibration.json"))
P = Params(**{k: J[k] for k in Params.__dataclass_fields__})
_, costs, _ = solo_targets()

pred = predict(P, costs, n_runs=200, budget_per_worker=400.0)
med = pd.read_csv("results/median_crossings.csv")
m = med.merge(pred, on=["K", "y"])
m.to_csv("results/swarm_prediction_joint.csv", index=False)
ok = m.dropna(subset=["median_cost"])
ok = ok[np.isfinite(ok.pred_median)]
e = np.log(ok.pred_median) - np.log(ok.median_cost)
print("joint simulator vs data: logRMSE", round(float(np.sqrt(np.mean(e ** 2))), 3), "n", len(ok))

syn = pred[np.isfinite(pred.pred_median) & (pred.y >= 874)].rename(columns={"pred_median": "median_cost"})
q, r, _, n = fit2(syn[["K", "y", "median_cost"]])
print(f"two-term fitted to SIMULATED medians: alpha={q[1]:.2f} lambda={q[2]:.2f} beta={q[4]:.2f} rmse={r:.3f} n={n}")
lam_th = lambda_secant([1, 4, 8, 16, 32], P.p, P.zeta)
print("theory lambda (sync EVT, calibrated gain law):", round(lam_th, 3))

# emergent aging and lock-in in solo relays (instrumented re-implementation of simulate_solo's leg loop)
rng = np.random.default_rng(11)
n, L = 4000, 60
eta = P.eta0 * rng.weibull(P.b, n)
u = _xi(rng, P, n)
age = np.zeros(n, int)
imp_by_age, acc_struct = {}, np.zeros(L)
y_int = np.round(_score(eta, u, P.alpha))
for l in range(1, L):
    struct = rng.random(n) < P.q
    succ = rng.random(n) < P.p
    eta_s = eta * rng.random(n) ** (1 / P.b)
    u_c = np.where(struct, _xi(rng, P, n), u + np.where(succ, _xi(rng, P, n), 0))
    eta_c = np.where(struct, eta_s, eta)
    better = _score(eta_c, u_c, P.alpha) < _score(eta, u, P.alpha)
    acc_struct[l] = np.mean(better & struct)
    eta, u = np.where(better, eta_c, eta), np.where(better, u_c, u)
    y_new = np.round(_score(eta, u, P.alpha))
    vis = y_new < y_int
    for a in range(13):
        msk = np.minimum(age, 12) == a
        imp_by_age.setdefault(a, []).extend(vis[msk].tolist())
    age = np.where(vis, 0, age + 1)
    y_int = np.minimum(y_int, y_new)
aging = {a: float(np.mean(v)) for a, v in imp_by_age.items() if len(v) > 50}
print("emergent aging p(s):", {a: round(v, 3) for a, v in aging.items()})
legs = np.arange(1, L)
h = acc_struct[1:]
mask = (legs >= 2) & (legs <= 30) & (h > 0)
gamma = -np.polyfit(np.log(legs[mask]), np.log(h[mask]), 1)[0]
print("emergent structural-acceptance hazard h(l): l=1..8", np.round(h[:8], 3), " power-law slope (l=2..30) gamma =", round(gamma, 2))
json.dump(dict(params=P.dict(), joint_rmse=J["logRMSE"], twoterm_on_sim=dict(alpha=q[1], lam=q[2], beta=q[4], rmse=r),
               lambda_theory=lam_th, aging=aging, lockin_hazard=h.tolist(), lockin_gamma=gamma),
          open("results/sim_check.json", "w"), indent=1, default=float)
