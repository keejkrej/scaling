"""Loaders for the public Paradigm nanoclimb experimental-runs-v1 archive.

Set SWARM_DATA to the extracted `experimental-runs` directory.
"""
import gzip
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("SWARM_DATA", str(Path(__file__).resolve().parents[1] / "data")))
V4 = DATA / "campaigns/04-dan-nanoclimb-swarms-and-scaling/04-v4-scaling-law-opus55"
Y_STAR = 855.0  # all-time leaderboard floor used by the blog post

# unseeded Opus 5.5 pools that enter the scaling law
SCALING_POOLS = (
    [f"SS{i:02d}" for i in range(1, 21)]
    + [f"SL{i:02d}" for i in range(1, 13)]
    + [f"W04_{i:02d}" for i in range(1, 9)]
    + [f"W08_{i:02d}" for i in range(1, 3)]
    + [f"W16_{i:02d}" for i in range(1, 3)]
    + [f"W32_{i:02d}" for i in range(1, 3)]
)


def pool_K(pool: str) -> int:
    return int(pool[1:3]) if pool.startswith("W") else 1


def _jsonl(p: Path):
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


@lru_cache(None)
def evals(pool: str) -> pd.DataFrame:
    """Ground-truth evaluations with live pool spend (USD) at evaluation time."""
    df = pd.DataFrame(_jsonl(V4 / "pools" / pool / "eval_events.jsonl"))
    df["usd"] = df["pool_live_usd"].astype(float)
    df = df.sort_values("unix_ms").reset_index(drop=True)
    df["best"] = df["score"].cummin()
    return df


@lru_cache(None)
def legs(pool: str) -> pd.DataFrame:
    df = pd.DataFrame(_jsonl(V4 / "pools" / pool / "history.jsonl"))
    df["spent_usd"] = df["spent_usd"].astype(float)
    return df


def all_legs() -> pd.DataFrame:
    df = pd.read_csv(DATA / "unified/nanoclimb_legs.csv")
    return df


def hitting_cost(pool: str, y: float) -> float:
    """Pool spend at which the best verified score first reaches <= y (inf if never)."""
    e = evals(pool)
    hit = e[e.score <= y]
    return float(hit.usd.iloc[0]) if len(hit) else np.inf


def final_spend(pool: str) -> float:
    e = evals(pool)
    st = json.load(open(V4 / "pools" / pool / "state.json"))
    return max(float(e.usd.max()), float(st.get("total_spent_usd", 0) or 0))
