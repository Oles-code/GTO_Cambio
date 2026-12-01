"""Evaluation helpers built on cambio.evaluate.

`par_play_match` plays exactly the same deals as `cambio.evaluate.play_match`
(deal k uses seed*1_000_003 + k, seats swapped on the same shuffle) but splits
the deals over worker processes. For deterministic policies the result is
identical to play_match; stochastic policies get an independent RNG stream per
chunk (policy sampling noise only, the deals are unchanged).
"""
from __future__ import annotations

import copy
import multiprocessing as mp
import random
from typing import Optional

import numpy as np

from cambio.engine import CambioGame
from cambio.evaluate import MatchResult, play_game, play_match


def reseed_policy(pol, seed: int):
    """Return a copy of `pol` whose internal RNG (if any) is reseeded."""
    pol = copy.copy(pol)
    rng = getattr(pol, "rng", None)
    if isinstance(rng, random.Random):
        pol.rng = random.Random(seed)
    elif isinstance(rng, np.random.Generator):
        pol.rng = np.random.default_rng(seed)
    if hasattr(pol, "reseed"):
        pol.reseed(seed)
    return pol


def _pair_scores(args):
    a, b, seed, k0, k1, chunk_seed = args
    a, b = reseed_policy(a, chunk_seed), reseed_policy(b, chunk_seed + 7_919)
    g = CambioGame()
    out = np.empty((k1 - k0, 2))
    for i, k in enumerate(range(k0, k1)):
        s = seed * 1_000_003 + k
        out[i, 0] = play_game(a, b, s, g).returns()[0]
        out[i, 1] = play_game(b, a, s, g).returns()[1]
    return out


def _summarise(games: np.ndarray) -> MatchResult:
    pair = games.mean(axis=1)
    n = len(pair)
    se = pair.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    flat = games.ravel()
    return MatchResult(float(pair.mean()), float(se), int((flat > 0).sum()),
                       int((flat == 0).sum()), int((flat < 0).sum()), 2 * n)


_POOL: Optional[mp.pool.Pool] = None


def get_pool(workers: int):
    global _POOL
    if _POOL is None or _POOL._processes != workers:
        if _POOL is not None:
            _POOL.close()
        _POOL = mp.get_context("spawn").Pool(workers)   # fork is unsafe once torch threads exist
    return _POOL


def par_play_match(a, b, n_deals: int, seed: int = 0, workers: int = 1,
                   chunks_per_worker: int = 2) -> MatchResult:
    """Parallel version of play_match (same deals). workers=1 runs in-process."""
    n_chunks = max(1, workers * chunks_per_worker) if workers > 1 else 1
    edges = np.linspace(0, n_deals, n_chunks + 1).astype(int)
    jobs = [(a, b, seed, int(edges[i]), int(edges[i + 1]), seed * 7_777 + i)
            for i in range(n_chunks) if edges[i + 1] > edges[i]]
    if workers > 1:
        parts = get_pool(workers).map(_pair_scores, jobs)
    else:
        parts = [_pair_scores(j) for j in jobs]
    return _summarise(np.concatenate(parts))


def fmt(r: MatchResult) -> str:
    return f"{r.mean:+.3f} ± {r.stderr:.3f}"
