"""Per-leg table for the v4 scaling pools -> results/legs_v4.csv (used by calibrate_solo.py)."""
import numpy as np
import pandas as pd

from data import SCALING_POOLS, Y_STAR, legs, pool_K

rows = []
for p in SCALING_POOLS:
    for r in legs(p).sort_values("leg").itertuples():
        rows.append(dict(pool=p, K=pool_K(p), leg=r.leg, s=r.starting_score, e=r.leg_best_score, c=r.spent_usd,
                         stop=r.stop_reason, stalls=r.consecutive_stalls_at_start))
L = pd.DataFrame(rows)
L["e"] = np.minimum(L.e.fillna(L.s), L.s)
L["d0"], L["d1"] = L.s - Y_STAR, L.e - Y_STAR
L["imp"] = L.e < L.s
L.to_csv("results/legs_v4.csv", index=False)
print(len(L), "legs")
