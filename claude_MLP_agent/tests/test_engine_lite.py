"""The shareable game ships a pure-Python copy of the engine
(claude_MLP_agent/engine_lite.py). It must behave exactly like cambio/engine.py."""
import random

import pytest

from cambio import engine as E
from cambio.policies import HeuristicPolicy
from claude_MLP_agent import engine_lite as L


def test_constants_identical():
    assert list(E.CARD_TYPE) == L.CARD_TYPE
    assert list(E.CARD_VALUE) == L.CARD_VALUE
    assert list(E.TYPE_VALUE) == L.TYPE_VALUE
    assert E.DECK_MEAN == L.DECK_MEAN
    assert (E.N_ACTIONS, E.OWN0, E.OPP0, E.MAX_SLOTS) == (L.N_ACTIONS, L.OWN0, L.OPP0, L.MAX_SLOTS)


@pytest.mark.parametrize("kings", [True, False])
def test_identical_trajectories(kings):
    ge, gl = E.CambioGame(kings_match_across_colours=kings), L.CambioGame(kings_match_across_colours=kings)
    h = HeuristicPolicy(9, 1, 5)
    for seed in range(1500):
        ge.reset(seed=seed); gl.reset(seed=seed)
        rng = random.Random(seed)
        use_h = seed % 3 == 0
        while not ge.is_terminal:
            assert gl.legal_mask() == list(ge.legal_mask())
            assert gl.legal_actions() == ge.legal_actions()
            assert (gl.hands, gl.known, gl.phase, gl.to_act, gl.current, gl.deck, gl.discard,
                    gl.caller, gl.final_turn, gl.turn, gl.drawn) == \
                   (ge.hands, ge.known, ge.phase, ge.to_act, ge.current, ge.deck, ge.discard,
                    ge.caller, ge.final_turn, ge.turn, ge.drawn)
            p = ge.to_act
            assert gl.unseen_mean(p) == ge.unseen_mean(p)
            assert gl.estimated_total(p, 1 - p) == ge.estimated_total(p, 1 - p)
            a = h(ge, p) if use_h else rng.choice(ge.legal_actions())
            ge.step(a); gl.step(a)
        assert gl.is_terminal and gl.winner == ge.winner and gl.returns() == ge.returns()
        assert gl.score(0) == ge.score(0) and gl.score(1) == ge.score(1)
