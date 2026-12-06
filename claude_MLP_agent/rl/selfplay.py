"""Opponent pools for self-play / PSRO.

`OpponentPool` holds named policies in groups and samples ONE opponent per
episode (CambioEnv calls the sampler at reset). `SelfPlayEnv` is a CambioEnv
whose opponent_sampler is a pool living inside the (sub)process, plus methods
the trainer can call through VecEnv.env_method to add snapshots or change the
sampling weights. The opponent's name is reported in info["opponent"].
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from cambio.env import CambioEnv
from claude_MLP_agent.rl.eval_utils import reseed_policy


class OpponentPool:
    """Groups: "fixed" (e.g. heuristics), "snapshots" (past agents).

    Sampling per episode:
      with prob p_fixed  -> uniform over fixed
      with prob p_latest -> most recent snapshot
      otherwise          -> uniform over all snapshots (fictitious-play-like)
    Missing groups have their probability mass moved to the others."""

    def __init__(self, fixed: dict, p_fixed: float = 0.2, p_latest: float = 0.2,
                 seed: int = 0):
        self.fixed = dict(fixed)
        self.snapshots: list[tuple[str, object]] = []
        self.p_fixed, self.p_latest = p_fixed, p_latest
        self.rng = np.random.default_rng(seed)
        self.last_name: Optional[str] = None
        self._seed = seed
        self.fixed = {k: reseed_policy(v, seed + i) for i, (k, v) in enumerate(self.fixed.items())}

    def add_snapshot(self, name: str, policy) -> None:
        policy = reseed_policy(policy, self._seed * 1_000 + len(self.snapshots))
        self.snapshots.append((name, policy))

    def sample(self):
        u = self.rng.random()
        if self.fixed and (not self.snapshots or u < self.p_fixed):
            name = list(self.fixed)[self.rng.integers(len(self.fixed))]
            pol = self.fixed[name]
        elif u < self.p_fixed + self.p_latest:
            name, pol = self.snapshots[-1]
        else:
            name, pol = self.snapshots[self.rng.integers(len(self.snapshots))]
        self.last_name = name
        return pol


class SelfPlayEnv(CambioEnv):
    def __init__(self, pool: OpponentPool, **kw):
        self.pool = pool
        super().__init__(opponent_sampler=pool.sample, **kw)

    def add_to_pool(self, name: str, policy) -> None:
        self.pool.add_snapshot(name, policy)

    def set_pool_probs(self, p_fixed: float, p_latest: float) -> None:
        self.pool.p_fixed, self.pool.p_latest = p_fixed, p_latest

    def pool_names(self) -> list[str]:
        return list(self.pool.fixed) + [n for n, _ in self.pool.snapshots]

    def _info(self) -> dict:
        info = super()._info()
        info["opponent"] = self.pool.last_name
        return info
