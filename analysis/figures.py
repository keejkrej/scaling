"""Figures for the paper (PNG for PAPER.md, vector PDF for the LaTeX paper; light mode)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from data import Y_STAR
from model_selection import MODELS, X0, _boxcox, _dc, fit

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # validated categorical slots 1-5
KS = [1, 4, 8, 16, 32]
COL = dict(zip(KS, SERIES))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
    "lines.linewidth": 2, "axes.titleweight": "bold", "axes.titlesize": 11,
})


PAPER = False  # paper mode: print-size layouts written as vector PDF for paper/swarm_scaling.tex
PAPER_RC = {"font.size": 7.2, "axes.titlesize": 7.8, "axes.labelsize": 7.2, "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5, "lines.linewidth": 1.3, "grid.linewidth": 0.4, "axes.linewidth": 0.6,
            "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
            "legend.handlelength": 1.6, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3}


def fs(x):
    return x * 0.74 if PAPER else x


def ms(x):
    return x * 0.65 if PAPER else x


def lw_(x):
    return x * 0.65 if PAPER else x


def size(screen, paper):
    return paper if PAPER else screen


def T(screen, paper):
    return paper if PAPER else screen


def _save(fig, name):
    fig.savefig(f"figures/{name}.pdf" if PAPER else f"figures/{name}.png")


def _med():
    return pd.read_csv("results/median_crossings.csv").dropna(subset=["median_cost"])


def fig_law():
    med = _med()
    pb, _ = fit("boxcox_c0", med)
    pt, _ = fit("twoterm", med)
    fb, ft = MODELS["boxcox_c0"][0], MODELS["twoterm"][0]
    lA, lam, dc1, th, a, lc0 = pb
    fig, axs = plt.subplots(1, 2, figsize=size((11.5, 4.6), (7.0, 2.9)))
    ax = axs[0]
    for K in KS:
        g = med[med.K == K]
        ax.plot(g.y, g.median_cost, "o", ms=ms(6), color=COL[K], mec="white", mew=1, label=f"K = {K}", zorder=3)
        dcK = _dc(dc1, th, K)
        yy = np.linspace(Y_STAR + dcK + 0.3, 960, 300)
        ax.plot(yy, fb(pb, yy - Y_STAR, K), color=COL[K], lw=lw_(2))
        ax.plot(yy, ft(pt, yy - Y_STAR, K), color=COL[K], lw=lw_(1), ls=":", alpha=0.9)
        ax.axvline(Y_STAR + dcK, color=COL[K], lw=lw_(0.8), ls="--", alpha=0.6)
    ax.set_xlim(962, 862)
    ax.set_yscale("log")
    ax.set_ylim(8, 12000)
    ax.set_xlabel("target score y (cycles, harder →)")
    ax.set_ylabel("median spend to reach y (USD)")
    ax.set_title(T("A. Raw medians: wall law (solid), two-term (dotted)", "A. Medians: wall law (solid), two-term (dotted)"), loc="left")
    ax.legend(loc="upper left", ncol=5, fontsize=fs(8.5), handletextpad=0.2, columnspacing=0.8)
    ax.text(0.99, 0.03, "dashed verticals: fitted walls y* + δc(K)", transform=ax.transAxes, ha="right", fontsize=fs(8), color=INK2)

    ax = axs[1]
    for K in KS:
        g = med[med.K == K]
        d = g.y.values - Y_STAR
        X = d - _dc(dc1, th, K)
        Y = (g.median_cost.values - np.exp(lc0) * K) / (np.exp(lA) * K ** (1 - lam))
        ok = (X > 0) & (Y > 0)
        ax.plot(X[ok], Y[ok], "o", ms=ms(6), color=COL[K], mec="white", mew=1, label=f"K = {K}", zorder=3)
    xx = np.logspace(-1.3, np.log10(99), 200)
    ax.plot(xx, _boxcox(xx, a), color=INK, lw=lw_(2), label=f"g_α(x), α = {a:.2f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("distance to the wall  x = y − y* − δc(K)  (cycles)")
    ax.set_ylabel("(C − c₀K) / (A K^(1−λ))")
    ax.set_title(T("B. Data collapse onto one scaling function", "B. Data collapse"), loc="left")
    ax.legend(fontsize=fs(8.5))
    fig.tight_layout()
    _save(fig, "fig1_law_and_collapse")
    plt.close(fig)


def fig_micro():
    m = json.load(open("results/micro.json"))
    ag = pd.read_csv("results/aging.csv")
    jt = pd.read_csv("results/jones_drift.csv")
    fig, axs = plt.subplots(1, 3, figsize=size((13, 4.0), (7.0, 2.75)))
    ax = axs[0]
    se = np.sqrt(ag.p_imp * (1 - ag.p_imp) / ag.n)
    ax.errorbar(ag.age, ag.p_imp, yerr=se, fmt="o", color=SERIES[0], ms=ms(6), mec="white", lw=lw_(1), capsize=0, label="solo relays (v4)")
    s = np.linspace(0, 12, 100)
    pw = m["aging"]["power"]
    ax.plot(s, pw["p0"] * (1 + s / pw["s0"]) ** (-pw["gamma"]), color=SERIES[0], label=f"power law, γ = {pw['gamma']:.2f}")
    ax.axhline(m["aging"]["const"]["p"], color=INK2, ls="--", lw=lw_(1), label="memoryless null (rejected)")
    try:
        sc = json.load(open("results/sim_check.json"))
        sa = sorted((int(k), v) for k, v in sc["aging"].items())
        ax.plot([a for a, _ in sa], [v for _, v in sa], "s", color=SERIES[1], ms=ms(5), mec="white",
                label="simulator (emergent, not fitted)")
    except FileNotFoundError:
        pass
    ax.set_xlabel("legs since the last improvement, s  (12 = ≥12)")
    ax.set_ylabel("P(next leg improves)")
    ax.set_title(T("A. Aging: hidden ceilings", "A. Aging"), loc="left")
    ax.legend(fontsize=fs(8))

    ax = axs[1]
    ax.plot(jt.x, jt.v, "o", color=SERIES[1], ms=ms(7), mec="white")
    xx = np.logspace(np.log10(2), np.log10(60), 50)
    c = np.polyfit(np.log(jt.x), np.log(jt.v), 1)
    ax.plot(xx, np.exp(np.polyval(c, np.log(xx))), color=SERIES[1],
            label=T(f"slope 1+α, α = {m['jones']['alpha']:.2f} (90% CI {m['jones']['ci'][0]:.2f}–{m['jones']['ci'][1]:.2f})",
                    f"fit: α = {m['jones']['alpha']:.2f}  [{m['jones']['ci'][0]:.2f}, {m['jones']['ci'][1]:.2f}]"))
    ax.plot(xx, 0.012 * (xx / 2.5) ** 2.25, color=INK2, ls=":", lw=lw_(1.2), label="slope if α = 1.25 (blog)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 5, 10, 20, 50])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("headroom to own final ceiling, x (cycles)")
    ax.set_ylabel("drift: cycles removed per USD")
    ax.set_title(T("B. Polish law inside a lineage", "B. Polish law in a lineage"), loc="left")
    ax.legend(fontsize=fs(8), loc=T("best", "lower right"))

    ax = axs[2]
    Ks = np.array([1, 4, 8, 16, 32])
    S = np.array([m["evt"]["S"][str(k)] for k in Ks])
    ax.plot(Ks, S, "o-", color=SERIES[2], ms=ms(6), mec="white", label=f"i.i.d. best-of-K legs, λ = {m['evt']['lam_evt']:.2f}")
    r = m["redundancy"]["ratio"]
    ax.plot(Ks, S * np.where(Ks > 1, r, 1), "s--", color=SERIES[2], ms=ms(5), lw=lw_(1.2), mec="white",
            label=f"× measured sibling redundancy {r:.2f}")
    try:
        from theory import S as S_th
        sc = json.load(open("results/sim_check.json"))
        pp, zz = sc["params"]["p"], sc["params"]["zeta"]
        ax.plot(Ks, [S_th(k, pp, zz) for k in Ks], "^-", color=SERIES[3], ms=ms(6), mec="white", lw=lw_(1.5),
                label=f"bounded gain law of joint fit, λ = {sc['lambda_theory']:.2f}")
    except FileNotFoundError:
        pass
    ax.plot(Ks, Ks ** 0.27, color=INK2, ls=":", lw=lw_(1.5), label="K^0.27 (macro fit)")
    ax.plot(Ks, Ks, color=GRID, lw=lw_(1), label="linear")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("swarm size K")
    ax.set_ylabel("polish speedup per wave S(K)")
    ax.set_title(T("C. Extreme-value speedup", "C. Extreme-value speedup"), loc="left")
    ax.legend(fontsize=fs(8))
    fig.tight_layout()
    _save(fig, "fig2_micro")
    plt.close(fig)


def fig_catalog():
    c = pd.DataFrame(json.load(open("data/campaigns/04-dan-nanoclimb-swarms-and-scaling/04-v4-scaling-law-opus55/super_corpus/catalog.json")))
    c = c[c.verified_cycles < 1000]
    fig, ax = plt.subplots(figsize=size((5.2, 4.4), (3.5, 3.0)))
    ax.plot(c.hw_floor, c.verified_cycles, "o", ms=ms(5), color=SERIES[0], mec="white", mew=0.8, alpha=0.9)
    xx = np.array([865, 1000])
    ax.plot(xx, xx, color=INK2, lw=lw_(1), ls="--", label="score = op-count floor")
    ax.set_xlabel("hardware op-count floor of the solution (cycles)")
    ax.set_ylabel("verified score (cycles)")
    ax.set_title(T("Two-level landscape", "Two-level landscape"), loc="left")
    ax.text(0.03, 0.9, f"n = {len(c)} independent best solutions\nmedian gap = {c.sched_gap.median():.1f} cycles",
            transform=ax.transAxes, fontsize=fs(8.5), color=INK, va="top")
    ax.legend(loc="lower right", fontsize=fs(8.5))
    fig.tight_layout()
    _save(fig, "fig3_catalog")
    plt.close(fig)


def fig_sim(pred_file, title, out):
    p = pd.read_csv(pred_file)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for K in KS:
        g = p[p.K == K]
        ax.plot(g.y, g.median_cost, "o", ms=ms(6), color=COL[K], mec="white", mew=1, label=f"K = {K}", zorder=3)
        gg = g[np.isfinite(g.pred_median)]
        ax.plot(gg.y, gg.pred_median, color=COL[K])
        ok = np.isfinite(gg.pred_q25) & np.isfinite(gg.pred_q75)
        ax.fill_between(gg.y[ok], gg.pred_q25[ok], gg.pred_q75[ok], color=COL[K], alpha=0.12, lw=lw_(0))
    ax.set_xlim(962, 870)
    ax.set_yscale("log")
    ax.set_xlabel("target score y (cycles, harder →)")
    ax.set_ylabel("spend to reach y (USD)")
    ax.set_title(title, loc="left", fontsize=fs(10))
    ax.legend(fontsize=fs(8.5), ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_sim_panel():
    sc = json.load(open("results/sim_check.json"))
    fig, axs = plt.subplots(1, 2, figsize=size((11.5, 4.4), (7.0, 2.8)))
    p = pd.read_csv("results/swarm_prediction_joint.csv")
    ax = axs[0]
    for K in KS:
        g = p[p.K == K]
        ax.plot(g.y, g.median_cost, "o", ms=ms(6), color=COL[K], mec="white", mew=1, label=f"K = {K}", zorder=3)
        gg = g[np.isfinite(g.pred_median)]
        ax.plot(gg.y, gg.pred_median, color=COL[K])
        ok = np.isfinite(gg.pred_q25) & np.isfinite(gg.pred_q75)
        ax.fill_between(gg.y[ok], gg.pred_q25[ok], gg.pred_q75[ok], color=COL[K], alpha=0.12, lw=lw_(0))
    ax.set_xlim(962, 870)
    ax.set_yscale("log")
    ax.set_xlabel("target score y (cycles, harder →)")
    ax.set_ylabel("spend to reach y (USD)")
    ax.set_title(T(f"A. Microscopic simulator (7 params), log-RMSE {sc['joint_rmse']:.2f}", f"A. Simulator, 7 params, log-RMSE {sc['joint_rmse']:.2f}"), loc="left")
    ax.legend(fontsize=fs(8.5), ncol=2)
    ax = axs[1]
    h = np.array(sc["lockin_hazard"])
    legs = np.arange(2, len(h) + 2)  # h[0] is the first leg after the scratch build (leg 1)
    ok = h > 0
    ax.plot(legs[ok], h[ok], "s-", color=SERIES[1], ms=ms(5), mec="white", lw=lw_(1.5),
            label="simulator: accepted structural moves (emergent)")
    blog = [(1, 0.17), (5, 0.056), (13.5, 0.009)]
    ax.plot([b[0] for b in blog], [b[1] for b in blog], "o", color=SERIES[0], ms=ms(8), mec="white",
            label="blog: discovery odds of an unfound idea (legs 1, 4–6, 11–16)")
    lg = np.arange(1, 40)
    ax.plot(lg, 0.17 * lg ** -1.55, color=SERIES[0], lw=lw_(1), ls=":", label="blog fit ℓ^−1.55")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 0.4)
    ax.set_xlabel("relay leg ℓ (leg 1 = scratch build)")
    ax.set_ylabel("per-leg probability")
    ax.set_title(T("B. Lock-in emerges from greedy screening", "B. Emergent lock-in"), loc="left")
    ax.legend(fontsize=fs(8))
    fig.tight_layout()
    _save(fig, "fig4_simulator")
    plt.close(fig)


def _all():
    fig_sim_panel()
    fig_law()
    fig_micro()
    fig_catalog()


if __name__ == "__main__":
    _all()
    PAPER = True
    with plt.rc_context(PAPER_RC):
        _all()
