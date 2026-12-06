"""MixturePolicy: a mixed strategy over a population of policies.

One member is sampled at the START OF EACH GAME and plays the whole game
(a mixed strategy over the population, not a per-action behavioural mixture).

* As a callable policy(game, p) (e.g. in play_match): a new game is detected
  by a change of the game's rng OBJECT (`game.rng is not last_rng`):
  CambioGame.reset() and CambioGame() always create a fresh random.Random.
  We keep a strong reference to the last one, so its memory cannot be reused
  by the next game's rng (comparing bare id()s could collide when a fresh
  CambioGame is created per game).
* In CambioEnv, prefer `opponent_sampler=mix.sample`, which draws explicitly
  at every episode reset.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from claude_MLP_agent.rl.eval_utils import reseed_policy


class MixturePolicy:
    def __init__(self, members: Sequence, weights: Sequence[float], seed: Optional[int] = None,
                 names: Optional[Sequence[str]] = None, min_weight: float = 1e-6):
        w = np.asarray(weights, dtype=float)
        keep = w > min_weight
        self.members = [m for m, k in zip(members, keep) if k]
        self.names = [n for n, k in zip(names or [str(i) for i in range(len(w))], keep) if k]
        self.weights = w[keep] / w[keep].sum()
        self.rng = np.random.default_rng(seed)
        self._game_rng = None
        self._current = None
        self.last_index: Optional[int] = None

    @property
    def current_name(self) -> Optional[str]:
        return None if self.last_index is None else self.names[self.last_index]

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.members = [reseed_policy(m, seed * 101 + i) for i, m in enumerate(self.members)]
        self._game_rng = None

    def sample(self):
        i = int(self.rng.choice(len(self.members), p=self.weights))
        self.last_index = i
        self._current = self.members[i]
        return self._current

    def __call__(self, game, p: int) -> int:
        if game.rng is not self._game_rng:
            self._game_rng = game.rng
            self.sample()
        return self._current(game, p)

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_game_rng"] = None          # do not ship the last game's rng to another process
        return d

    def __repr__(self) -> str:
        parts = ", ".join(f"{n}:{w:.3f}" for n, w in zip(self.names, self.weights))
        return f"MixturePolicy({parts})"
