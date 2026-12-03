"""Cross-check against the full rules engine (cambio/engine.py).

`small_engine()` patches the engine module in memory to the 10-card deck (the file
on disk is untouched), so games can be simulated with the real rules code and
compared with exact values computed on the 2-draw tree.
"""
from __future__ import annotations

import contextlib
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cambio import engine as E  # noqa: E402

SMALL_TYPES = np.array([E.JOKER, E.JOKER, 1, 1, 7, 7, 9, 9, E.KING_BLACK, E.KING_RED])


@contextlib.contextmanager
def small_engine():
    saved = {k: getattr(E, k) for k in ("N_CARDS", "CARD_TYPE", "CARD_VALUE", "_CV", "_DECK_TOTAL")}
    try:
        E.N_CARDS = len(SMALL_TYPES)
        E.CARD_TYPE = SMALL_TYPES
        E.CARD_VALUE = E.TYPE_VALUE[SMALL_TYPES]
        E._CV = [int(v) for v in E.CARD_VALUE]
        E._DECK_TOTAL = sum(E._CV)
        yield E
    finally:
        for k, v in saved.items():
            setattr(E, k, v)


def random_play_mean(n_games: int, seed: int = 0, policy=None) -> tuple[float, float]:
    """Mean and standard error of P0's payoff when both players pick uniformly
    at random among legal actions (or use `policy(game, rng) -> action`)."""
    rng = random.Random(seed)
    out = np.empty(n_games)
    with small_engine():
        g = E.CambioGame(seed=seed)
        for k in range(n_games):
            g.reset(seed=rng.randrange(1 << 30))
            while not g.is_terminal:
                acts = g.legal_actions()
                g.step(policy(g, rng) if policy else rng.choice(acts))
            out[k] = g.returns()[0]
    return float(out.mean()), float(out.std() / np.sqrt(n_games))


# ---------------------------------------------------------------------------
# Test policies that both implementations can run: action weights depend on the
# player, the action code and (at the DRAWN decision) the drawn card's type.
ENGINE_TO_SMALL = {E.JOKER: 0, 1: 1, 7: 2, 9: 3, E.KING_BLACK: 4, E.KING_RED: 5}
SMALL_VALUE = [0, 1, 7, 9, -1, 20]


def policy_probs(spec: dict, player: int, actions: list[int], drawn: int | None) -> np.ndarray:
    """spec: {'w': {player: {action: weight}}, 'discard_at': int or None}."""
    if drawn is not None and spec.get("discard_at") is not None:
        keep = SMALL_VALUE[drawn] < spec["discard_at"]
        w = np.array([0.0 if (a == E.A_DISCARD) == keep else 1.0 + (a - E.OWN0) * keep
                      for a in actions])
    else:
        table = spec["w"][player]
        w = np.array([table.get(a, 1.0) for a in actions])
    return w / w.sum()


def engine_policy(spec: dict):
    def pol(g, rng):
        acts = g.legal_actions()
        drawn = ENGINE_TO_SMALL[int(E.CARD_TYPE[g.drawn])] if g.phase == E.DRAWN else None
        pr = policy_probs(spec, g.to_act, acts, drawn)
        return rng.choices(acts, weights=pr)[0]
    return pol


def tree_sigma(tree, spec: dict) -> np.ndarray:
    sigma = np.zeros(tree.n_slots)
    for I, (key, acts) in enumerate(zip(tree.i_keys, tree.i_actions)):
        player = int(key[0])
        last = key.rsplit(" ", 1)[-1]
        drawn = int(last[1:]) if last.startswith("d") else None
        s0 = tree.i_start[I]
        sigma[s0:s0 + len(acts)] = policy_probs(spec, player, acts, drawn)
    return sigma


TEST_SPECS = [
    {"w": {0: {E.A_CALL: 0.2, E.A_DISCARD: 3.0, E.A_SKIP: 0.5, E.OWN0 + 2: 4.0},
           1: {E.A_CALL: 3.0, E.A_DISCARD: 0.3, E.OPP0: 5.0, E.OWN0 + 1: 2.0}},
     "discard_at": None},
    {"w": {0: {E.A_CALL: 0.0, E.A_SKIP: 0.1, E.OWN0 + 3: 3.0},
           1: {E.A_CALL: 0.1, E.A_SKIP: 0.1, E.OPP0 + 2: 3.0}},
     "discard_at": 7},
    {"w": {0: {E.A_CALL: 1.0, E.A_SKIP: 0.0}, 1: {E.A_CALL: 0.0, E.A_SKIP: 0.0}},
     "discard_at": 2},
]
