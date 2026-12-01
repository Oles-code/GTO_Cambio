"""Gymnasium single-agent wrapper around CambioGame.

The learning agent occupies one seat; the other seat is played by an
opponent policy (any callable `policy(game, player) -> action`). After each
agent action the environment auto-plays opponent decisions until the agent
must act again or the game ends.

Reward: +1 win, -1 loss, 0 draw, given only at the end of the game.

Action masking: `env.action_masks()` returns the legal-action mask, which is
what sb3-contrib's MaskablePPO looks for. Illegal actions raise ValueError.

Opponents: pass `opponent=` for a fixed opponent, or `opponent_sampler=` (a
zero-argument callable returning a policy) to draw a fresh opponent every
episode, e.g. from a self-play pool or a PSRO meta-strategy.
"""
from __future__ import annotations

from typing import Callable, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .engine import N_ACTIONS, CambioGame
from .obs import OBS_DIM, OBS_DIM_HIST, encoder
from .policies import RandomPolicy

Policy = Callable[[CambioGame, int], int]


class CambioEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, opponent: Optional[Policy] = None,
                 opponent_sampler: Optional[Callable[[], Policy]] = None,
                 agent_seat: Optional[int] = None,
                 kings_match_across_colours: bool = True,
                 render_mode: Optional[str] = None, hist: bool = False):
        """agent_seat: 0 (moves first), 1, or None = random each episode.
        hist: append the per-slot public-history block (cambio/obs.py encode_hist)."""
        super().__init__()
        self.hist = hist
        self._encode = encoder(hist)
        dim = OBS_DIM_HIST if hist else OBS_DIM
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.opponent: Policy = opponent if opponent is not None else RandomPolicy()
        self.opponent_sampler = opponent_sampler
        self.fixed_seat = agent_seat
        self.render_mode = render_mode
        self.game = CambioGame(kings_match_across_colours=kings_match_across_colours)
        self.seat = 0

    # -- opponent management -------------------------------------------------
    def set_opponent(self, opponent: Policy) -> None:
        self.opponent = opponent
        self.opponent_sampler = None

    def set_opponent_sampler(self, sampler: Callable[[], Policy]) -> None:
        self.opponent_sampler = sampler

    # -- gym API ---------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if self.opponent_sampler is not None:
            self.opponent = self.opponent_sampler()
        self.seat = (self.fixed_seat if self.fixed_seat is not None
                     else int(self.np_random.integers(2)))
        game_seed = int(self.np_random.integers(2**31 - 1))
        self.game.reset(seed=game_seed, first_player=0)
        self._play_opponent()
        assert not self.game.is_terminal, "game cannot end before the agent acts"
        return self._encode(self.game, self.seat), self._info()

    def step(self, action):
        g = self.game
        g.step(int(action))                 # raises on illegal actions
        self._play_opponent()
        terminated = g.is_terminal
        reward = g.returns()[self.seat] if terminated else 0.0
        return self._encode(g, self.seat), float(reward), terminated, False, self._info()

    def action_masks(self) -> np.ndarray:
        if self.game.is_terminal:
            return np.ones(N_ACTIONS, dtype=bool)
        return self.game.legal_mask()

    def render(self):
        return self.game.render(viewer=self.seat)

    # -- internals -------------------------------------------------------------
    def _play_opponent(self) -> None:
        g = self.game
        while not g.is_terminal and g.to_act != self.seat:
            g.step(self.opponent(g, g.to_act))

    def _info(self) -> dict:
        g = self.game
        info = {"seat": self.seat, "phase": g.phase}
        if g.is_terminal:
            info.update(winner=g.winner, scores=(g.score(0), g.score(1)),
                        caller=g.caller, turns=g.turn)
        return info
