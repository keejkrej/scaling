# Swarm scaling laws from statistical physics

A statistical-physics derivation of the scaling laws in Paradigm's
[Swarm Scaling Laws](https://www.paradigm.xyz/writing/swarm-scaling-laws), tested on the public raw data
(`paradigmxyz/nanoclimb`, release `experimental-runs-v1`).

**Read:** [`paper/PAPER.md`](paper/PAPER.md). Figures are in `figures/`; numeric outputs are in `results/`.

Main result: the median cost to reach target y with K greedy relay agents is

    C(y, K) = c0*K + A*K^(1-lambda) * g_alpha(y - y* - dc(K)),   dc(K) = dc(1)*K^(-theta)

The three terms are a Nelson exploration overhead, an extreme-value (best-of-K) polishing speedup, and a
K-dependent critical wall coming from extreme-value statistics of quenched architectural ceilings. All
K = 1…32 collapse onto one scaling function. The blog's exponents (alpha ≈ 1.3, beta ≈ 3.7–4) come out as
effective exponents of this wall law.

Setup: `uv sync`, download the release zip, unzip it, and symlink `experimental-runs` to `./data`. See the
end of the paper for the full pipeline.
