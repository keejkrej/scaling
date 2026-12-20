"""Closed-form pieces of the theory (see paper/PAPER.md).

S(K)        extreme-value speedup of greedy parallel polishing:  E[max_{j<=K} xi_j] / E[xi]
lambda_eff  d ln S / d ln K  (Toby Ord's parallelism exponent, local in K)
"""
import numpy as np
from scipy import integrate


def gpd_sf(v, zeta):
    """Survival function of the mean-one generalised Pareto law used for leg gains."""
    v = np.asarray(v, float)
    s = 1.0 - zeta  # scale so that the mean is 1
    if abs(zeta) < 1e-9:
        return np.exp(-v)
    z = 1.0 + zeta * v / s
    out = np.where(z > 0, np.maximum(z, 1e-300) ** (-1.0 / zeta), 0.0)
    return out


def S(K, p, zeta):
    """E[max of K zero-inflated GPD gains] / E[one gain]."""
    if zeta >= 1:
        return np.inf
    upper = np.inf if zeta >= 0 else (1 - zeta) / (-zeta)

    def integrand(v):
        F = 1.0 - p * gpd_sf(v, zeta)
        return 1.0 - F ** K

    val, _ = integrate.quad(integrand, 0, upper, limit=400)
    return val / p


def lambda_eff(K, p, zeta, h=0.05):
    """Local parallelism exponent d ln S / d ln K (K treated as continuous)."""
    k1, k2 = K * np.exp(-h), K * np.exp(h)
    return (np.log(S(k2, p, zeta)) - np.log(S(k1, p, zeta))) / (2 * h)


def lambda_secant(Ks, p, zeta):
    """Least-squares slope of ln S vs ln K over a set of swarm sizes (what a fit sees)."""
    x = np.log(Ks)
    y = np.log([S(k, p, zeta) for k in Ks])
    return float(np.polyfit(x, y, 1)[0])


if __name__ == "__main__":
    for zeta in (-0.5, 0.0, 0.3, 0.6):
        for p in (0.3, 0.6, 0.9):
            print(f"zeta={zeta:+.1f} p={p:.1f}  S(4,8,16,32)=",
                  [round(S(k, p, zeta), 2) for k in (4, 8, 16, 32)],
                  " lambda_fit[1..32]=", round(lambda_secant([1, 4, 8, 16, 32], p, zeta), 3))
