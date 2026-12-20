"""Micro-level tests of the theory on per-leg relay data (Opus 5.5, v4 study).

  aging     P(leg improves | stall age s) for solo relays: hidden-ceiling (trap) signature
  exchange  per-leg kernel in swarms vs solo at matched stall age
  jones     alpha from the headroom dependence of the per-dollar drift in long solo relays
  evt       lambda from the per-leg gain distribution via extreme-value resampling S(K)
"""
import json

import numpy as np
import pandas as pd

from data import SCALING_POOLS, Y_STAR, legs, pool_K


def leg_table():
    rows = []
    for p in SCALING_POOLS:
        l = legs(p).sort_values("leg")
        stall = 0
        for r in l.itertuples():
            e = r.leg_best_score if r.leg_best_score == r.leg_best_score else r.starting_score
            e = min(e, r.starting_score)
            rows.append(dict(pool=p, K=pool_K(p), leg=r.leg, s=r.starting_score, e=e, c=r.spent_usd,
                             stalls=r.consecutive_stalls_at_start if r.consecutive_stalls_at_start == r.consecutive_stalls_at_start else np.nan,
                             inc_after=r.incumbent_after))
    d = pd.DataFrame(rows)
    d["imp"] = d.e < d.s
    d["fresh"] = d.s > 1e5
    return d


def solo_stall_age(d):
    """Recompute stall age for solo relays from the leg sequence (legs since last improvement)."""
    out = []
    for p, g in d[(d.K == 1)].sort_values("leg").groupby("pool"):
        s = 0
        for r in g.itertuples():
            if r.fresh:
                s = 0
                continue
            out.append(dict(pool=p, age=s, imp=r.imp, d0=r.s - Y_STAR, c=r.c, dy=r.s - r.e))
            s = 0 if r.imp else s + 1
    return pd.DataFrame(out)


def aging(d):
    a = solo_stall_age(d)
    tab = a.groupby(a.age.clip(upper=12)).imp.agg(["mean", "size"]).rename(columns={"mean": "p_imp", "size": "n"})
    # trap-model check: fit p(s) = p0 * (1 + s/s0)^(-g) by weighted least squares in the binomial sense
    from scipy.optimize import minimize
    s, k, n = tab.index.values.astype(float), (tab.p_imp * tab.n).values, tab.n.values

    def nll(v, form):
        p0, s0, g = v
        pr = p0 * (1 + s / s0) ** (-g) if form == "power" else p0 * np.exp(-s / s0)
        pr = np.clip(pr, 1e-6, 1 - 1e-6)
        return -np.sum(k * np.log(pr) + (n - k) * np.log(1 - pr))

    pw = minimize(nll, [0.55, 1.0, 1.0], args=("power",), bounds=[(0.01, 0.99), (0.05, 50), (0.01, 10)])
    ex = minimize(nll, [0.55, 3.0, 0], args=("exp",), bounds=[(0.01, 0.99), (0.05, 100), (0, 0)])
    # constant-hazard (memoryless, no hidden heterogeneity) null
    p_all = k.sum() / n.sum()
    nll0 = -np.sum(k * np.log(p_all) + (n - k) * np.log(1 - p_all))
    return tab, dict(power=dict(p0=pw.x[0], s0=pw.x[1], gamma=pw.x[2], nll=pw.fun),
                     exp=dict(p0=ex.x[0], s0=ex.x[1], nll=ex.fun), const=dict(p=p_all, nll=nll0))


def exchangeability(d):
    """Per-leg improvement probability for legs that start right after an improvement (age 0)."""
    out = []
    for p, g in d[~d.fresh].groupby("pool"):
        K = pool_K(p)
        if K == 1:
            continue
        # swarm legs: "fresh incumbent" = starting score equal to the incumbent and first leg launched on it
        g = g.sort_values("leg")
        seen = set()
        for r in g.itertuples():
            first = r.s not in seen
            seen.add(r.s)
            out.append(dict(K=K, first_on_incumbent=first, imp=r.imp, d0=r.s - Y_STAR))
    sw = pd.DataFrame(out)
    so = solo_stall_age(d)
    rows = []
    for lo, hi in [(20, 30), (30, 45), (45, 80)]:
        a = so[(so.d0 > lo) & (so.d0 <= hi)]
        b = sw[(sw.d0 > lo) & (sw.d0 <= hi)]
        rows.append(dict(gap=f"({lo},{hi}]", solo_all=a.imp.mean(), solo_age0=a[a.age == 0].imp.mean(),
                         n_solo_age0=int((a.age == 0).sum()), swarm_all=b.imp.mean(), n_swarm=len(b)))
    return pd.DataFrame(rows)


def jones(d, n_bins=7):
    """alpha from long solo relays: drift of headroom x = y - F_end per dollar vs x."""
    rows = []
    for p, g in d[(d.K == 1) & d.pool.str.startswith("SL") & ~d.fresh].groupby("pool"):
        F = g.e.min() - 0.5  # terminal plateau ~ architectural ceiling
        for r in g.itertuples():
            x = r.s - F
            if x > 1:
                rows.append(dict(pool=p, x=x, dx=(r.s - r.e), c=r.c))
    j = pd.DataFrame(rows)
    j["bin"] = pd.qcut(np.log(j.x), n_bins, duplicates="drop")
    t = j.groupby("bin", observed=True).agg(x=("x", "median"), drift=("dx", "sum"), cost=("c", "sum"), n=("x", "size"))
    t["v"] = t.drift / t.cost  # cycles of headroom removed per dollar
    t = t[t.v > 0]
    slope, icpt = np.polyfit(np.log(t.x), np.log(t.v), 1)
    # bootstrap over lineages
    pools = j.pool.unique()
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(400):
        jj = pd.concat([j[j.pool == q] for q in rng.choice(pools, len(pools))])
        jj["bin"] = pd.qcut(np.log(jj.x), n_bins, duplicates="drop")
        tt = jj.groupby("bin", observed=True).agg(x=("x", "median"), drift=("dx", "sum"), cost=("c", "sum"))
        tt = tt[tt.drift > 0]
        if len(tt) >= 3:
            bs.append(np.polyfit(np.log(tt.x), np.log(tt.drift / tt.cost), 1)[0] - 1)
    return t, dict(alpha=slope - 1, ci=list(np.percentile(bs, [5, 95])))


def evt_speedup(d, alpha, Ks=(1, 4, 8, 16, 32), n_boot=4000, seed=0):
    """lambda from the per-leg gain law: resample K legs that start at the same headroom state and
    take the best (greedy wave), in the Jones coordinate u = x^-alpha where gains are stationary.

    Uses solo legs only; headroom is measured from the eventual ceiling of long relays."""
    rows = []
    for p, g in d[(d.K == 1) & d.pool.str.startswith("SL") & ~d.fresh].groupby("pool"):
        F = g.e.min() - 0.5
        for r in g.itertuples():
            x0, x1 = r.s - F, r.e - F
            if x0 > 1:
                rows.append(dict(pool=p, du=x1 ** (-alpha) - x0 ** (-alpha), u0=x0 ** (-alpha), c=r.c))
    t = pd.DataFrame(rows)
    # gains normalised by the local scale (Jones: increments in u are stationary), so legs are pooled
    du = t.du.values / np.median(t.du[t.du > 0])
    c = t.c.values
    rng = np.random.default_rng(seed)
    S = []
    for K in Ks:
        idx = rng.integers(0, len(du), (n_boot, K))
        S.append(np.mean(du[idx].max(1)) / np.mean(du))
    S = np.array(S)
    lam = float(np.polyfit(np.log(Ks), np.log(S), 1)[0])
    pos = du[du > 0]
    # GPD tail index by Hill-type estimate on the top 25% (0 = exponential tail)
    top = np.sort(pos)[-max(8, len(pos) // 4):]
    hill = float(np.mean(np.log(top / top[0])))
    return dict(S=dict(zip(map(int, Ks), map(float, S))), lam_evt=lam, p_success=float((du > 0).mean()),
                hill_tail_index=hill, n_legs=len(du))


if __name__ == "__main__":
    d = leg_table()
    tab, fits = aging(d)
    print("AGING (solo relays): P(improve | legs since last improvement)\n", tab.round(3))
    print({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in fits.items()})
    ex = exchangeability(d)
    print("EXCHANGEABILITY\n", ex.round(3))
    jt, ja = jones(d)
    print("JONES drift\n", jt.round(4), "\nalpha_micro =", round(ja["alpha"], 2), "90% CI", np.round(ja["ci"], 2))
    ev = evt_speedup(d, ja["alpha"])
    print("EVT speedup", ev)
    tab.to_csv("results/aging.csv")
    ex.to_csv("results/exchangeability.csv", index=False)
    jt.to_csv("results/jones_drift.csv")
    json.dump(dict(aging=fits, jones=ja, evt=ev), open("results/micro.json", "w"), indent=1, default=float)


def redundancy(d, seed=0, n_perm=2000):
    """Stepping on toes, measured directly: swarm legs launched from the SAME incumbent artifact.

    For every group of g >= 2 legs that started from one incumbent, compare the best gain in the
    group with the best of g gains drawn from legs in OTHER groups at a similar gap (null of
    independent draws). Ratio < 1 means correlated (redundant) parallel work."""
    rng = np.random.default_rng(seed)
    sw = d[(d.K > 1) & ~d.fresh].copy()
    sw["gain"] = sw.s - sw.e
    sw["gid"] = sw.pool + ":" + sw.s.astype(str)
    groups = [g for _, g in sw.groupby("gid") if len(g) >= 2]
    obs, null, same_gain, nul_same = [], [], [], []
    for g in groups:
        d0, n = g.s.iloc[0] - Y_STAR, len(g)
        pool = sw[(sw.gid != g.gid.iloc[0]) & ((sw.s - Y_STAR) / d0).between(0.85, 1.15)].gain.values
        if len(pool) < 10:
            continue
        obs.append(g.gain.max())
        null.append(np.mean(rng.choice(pool, (n_perm, n)).max(1)))
        imp = g.gain[g.gain > 0].values
        if len(imp) >= 2:  # do successful siblings land on the same score? (same idea found twice)
            same_gain.append(float(len(imp) - len(np.unique(g.e[g.gain > 0]))) / (len(imp) - 1))
            sims = []
            for _ in range(200):
                draw = rng.choice(pool[pool > 0], len(imp)) if (pool > 0).sum() >= 2 else np.array([0])
                sims.append((len(draw) - len(np.unique(draw))) / max(len(draw) - 1, 1))
            nul_same.append(np.mean(sims))
    obs, null = np.array(obs), np.array(null)
    return dict(n_groups=len(obs), mean_best_obs=float(obs.mean()), mean_best_indep=float(null.mean()),
                ratio=float(obs.mean() / null.mean()),
                p_value=float(np.mean([np.mean(rng.choice(obs - null, len(obs))) > 0 for _ in range(2000)])),
                collision_rate_obs=float(np.mean(same_gain)) if same_gain else None,
                collision_rate_indep=float(np.mean(nul_same)) if nul_same else None)


if __name__ == "__main__":
    r = redundancy(leg_table())
    print("REDUNDANCY", r)
    m = json.load(open("results/micro.json"))
    m["redundancy"] = r
    json.dump(m, open("results/micro.json", "w"), indent=1, default=float)
