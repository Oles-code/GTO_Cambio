"""Tests for 2-draw Cambio (tree, rules fidelity vs cambio/engine.py, CFR)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from cfr import Solver  # noqa: E402
from game import (A_DISCARD, A_DRAW, ACE, BK, GIVE, JK, NINE, OPP0, OWN0, RK,  # noqa: E402
                  SEVEN, State, expected_payoff, payoff)
from tree import CHANCE_NODE, build_tree  # noqa: E402


@pytest.fixture(scope="module")
def solver():
    return Solver(build_tree())


def test_tree_shape(solver):
    t = solver.t
    # every chance node's probabilities sum to 1
    ch = t.kind[t.e_par] == CHANCE_NODE
    sums = np.bincount(t.e_par[ch], t.e_prob[ch], minlength=t.n_nodes)
    assert np.allclose(sums[t.kind == CHANCE_NODE], 1.0)
    # at most two cards are ever drawn from the deck
    assert all(k.count("D") <= 2 for k in t.i_keys)


def test_payoff_rules():
    assert payoff(-1, 4, 4, None) == 1.0          # lower score wins
    assert payoff(0, 4, 3, 0) == 1.0              # equal score: more cards wins
    assert payoff(0, 4, 4, 0) == -1.0             # caller loses full ties
    assert payoff(0, 4, 4, None) == 0.0           # deck ran out: draw
    # all hands unseen, pool = full deck minus nothing in the deck: symmetric => 0
    assert abs(expected_payoff(0, 4, 4, (2, 2, 2, 2, 1, 1), 4, 4, None)) < 1e-12


def _deal(seen):
    s = State()
    for t in seen:                 # P0 slot 0, P0 slot 1, P1 slot 0, P1 slot 1
        s.apply_chance(t)
    return s


def test_own_black_king_and_joker_never_snapped():
    s = _deal((ACE, ACE, BK, JK))
    s.apply(A_DRAW, reveal=RK)
    s.apply(A_DISCARD)             # Kings match, but P1's known King is its own bK
    assert not any(tok.startswith("S") for tok in s.obs[0])
    assert len(s.hands[1]) == 4 and s.to_act == 1
    s.apply(A_DRAW, reveal=JK)
    s.apply(A_DISCARD)             # P1 knows its own Joker: still not snapped
    assert s.is_terminal and len(s.hands[1]) == 4


def test_snap_own_card_and_opponent_card_then_give():
    s = _deal((ACE, SEVEN, NINE, JK))
    s.apply(A_DRAW, reveal=ACE)
    s.apply(A_DISCARD)             # P0 snaps its own known Ace
    assert "S000:1" in s.obs[1] and len(s.hands[0]) == 3
    # if P1 knew its own 9 it would snap the discarded 9 before the peek
    s = _deal((ACE, SEVEN, NINE, JK))
    s.apply(A_DRAW, reveal=NINE)
    s.apply(A_DISCARD)
    assert "S110:3" in s.obs[0] and s.phase == 4   # PEEK_OPP still follows
    # 9: P0 peeks P1's unseen slot 2, finds the other 9 and snaps it
    s = _deal((ACE, SEVEN, JK, JK))
    s.apply(A_DRAW, reveal=NINE)
    s.apply(A_DISCARD)
    s.apply(OPP0 + 2, reveal=NINE)
    assert s.phase == GIVE and s.to_act == 0
    s.apply(OWN0 + 3)              # give the unseen slot 3
    assert len(s.hands[0]) == 3 and len(s.hands[1]) == 4


def test_engine_agreement(solver):
    """Exact tree values equal Monte Carlo with the real engine (10-card deck)."""
    from engine_check import TEST_SPECS, engine_policy, random_play_mean, tree_sigma
    for k, spec in enumerate(TEST_SPECS):
        exact = solver.values(tree_sigma(solver.t, spec))[0]
        mean, se = random_play_mean(100_000, seed=10 + k, policy=engine_policy(spec))
        assert abs(mean - exact) < 4 * se, (k, exact, mean, se)


def test_cfr_converges(solver):
    solver.iterate(40)
    sigma = solver.average_strategy()
    ex = solver.exploitability(sigma)
    assert ex["br0"] >= ex["value"] - 1e-9 and ex["br1"] >= -ex["value"] - 1e-9
    assert ex["exploitability"] < 3e-3


def test_play_optimal_vs_bot():
    """The terminal game runs end to end; optimal play vs the bot is roughly even."""
    import random

    from play import HERE as PLAY_DIR, Game, Policy
    path = os.path.join(PLAY_DIR, "results", "policy.npz")
    if not os.path.exists(path):
        pytest.skip("results/policy.npz not built")
    pol = Policy(path)

    class Auto(Game):
        def human_turn(self):
            acts, sigma, hints = self.pol.lookup(self.s.infoset_key())
            assert not np.isnan(hints).any()
            assert np.allclose(hints.sum(1), 1.0)
            self.apply(acts[self.optimal_index(sigma, hints)])
            return True

    rng = random.Random(0)
    res = []
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        for k in range(400):
            res.append(Auto(pol, k % 2, rng, hints=False).play())
    assert all(r in (-1, 0, 1) for r in res)
    assert abs(np.mean(res)) < 0.15
