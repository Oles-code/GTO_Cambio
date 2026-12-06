"""Per-card public move history (engine) and the encode_hist observation block."""
import random

import numpy as np
import pytest

from cambio import engine as E
from cambio.engine import MAX_SLOTS, NO_KEEP, CambioGame, opp, own
from cambio.env import CambioEnv
from cambio.obs import HIST_DIM, OBS_DIM, OBS_DIM_HIST, encode, encode_hist
from cambio.policies import HeuristicPolicy
from claude_MLP_agent import engine_lite as L

from test_engine import HEARTS, SPADES, card, make_deck


def hist_row(x, side, slot):
    b = OBS_DIM + (side * MAX_SLOTS + slot) * HIST_DIM
    return x[b:b + HIST_DIM]


def test_prefix_is_old_encoding_and_dims():
    env, h = CambioEnv(opponent=HeuristicPolicy(), hist=True), HeuristicPolicy()
    obs, _ = env.reset(seed=3)
    assert obs.shape == (OBS_DIM_HIST,) == env.observation_space.shape
    for _ in range(300):
        assert np.array_equal(obs[:OBS_DIM], encode(env.game, env.seat))
        obs, _, d, _, _ = env.step(h(env.game, env.seat))
        if d:
            obs, _ = env.reset()


def test_keep_from_draw_is_visible_to_both_players():
    # P0 hand: 9 9? ... P0 has seen slots 0,1. P0 draws a 2 and keeps it over slot 0 (a 9).
    h0 = [card(9, SPADES), card(5, SPADES), card(4, SPADES), card(3, SPADES)]
    h1 = [card(8, HEARTS), card(7, HEARTS), card(6, HEARTS), card(1, HEARTS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(2, SPADES)]))
    g.step(E.A_DRAW)
    g.step(own(0))
    two = card(2, SPADES)
    assert g.hands[0][0] == two and g.taken_by[two] == 0 and g.kept_over[two] == 9
    assert g.kept_over_seen[two] == 1 and g.moved_turn[two] == 0
    # P1's view: opponent slot 0 was kept by the opponent over a seen 9
    r = hist_row(encode_hist(g, 1), 1, 0)
    assert list(r[:7]) == [0, 1, 0, 0, 1, pytest.approx(0.9), 1]
    # P0's view: own slot 0 kept by me
    r = hist_row(encode_hist(g, 0), 0, 0)
    assert list(r[:4]) == [1, 0, 0, 0]
    # untouched dealt card: no flags, age grows with turns
    assert list(hist_row(encode_hist(g, 1), 1, 1)) == [0] * 7 + [pytest.approx(1 / 20)]


def test_jack_swap_marks_taken_and_sent():
    h0 = [card(9, SPADES), card(5, SPADES), card(4, SPADES), card(3, SPADES)]
    h1 = [card(8, HEARTS), card(7, HEARTS), card(6, HEARTS), card(1, HEARTS)]
    g = CambioGame()
    g.reset(deck=make_deck(h0, h1, [card(11, SPADES)]))
    g.step(E.A_DRAW); g.step(E.A_DISCARD)          # Jack ability
    assert g.phase == E.JACK_OWN
    g.step(own(0)); g.step(opp(2))
    mine, theirs = g.hands[0][0], g.hands[1][2]
    assert (g.taken_by[mine], g.sent_by[mine]) == (0, -1)
    assert (g.taken_by[theirs], g.sent_by[theirs]) == (-1, 0)
    assert g.kept_over[mine] == NO_KEEP
    r = hist_row(encode_hist(g, 1), 0, 2)          # P1's own slot 2: sent there by opponent
    assert list(r[:5]) == [0, 0, 0, 1, 0]


@pytest.mark.parametrize("kings", [True, False])
def test_engine_lite_history_identical(kings):
    ge, gl = E.CambioGame(kings_match_across_colours=kings), L.CambioGame(kings_match_across_colours=kings)
    for seed in range(400):
        ge.reset(seed=seed); gl.reset(seed=seed)
        rng = random.Random(seed)
        while not ge.is_terminal:
            assert (gl.taken_by, gl.sent_by, gl.kept_over, gl.kept_over_seen, gl.moved_turn) == \
                   (ge.taken_by, ge.sent_by, ge.kept_over, ge.kept_over_seen, ge.moved_turn)
            a = rng.choice(ge.legal_actions())
            ge.step(a); gl.step(a)


def test_clone_copies_history():
    g = CambioGame(seed=1)
    g.step(E.A_DRAW); g.step(own(0))
    c = g.clone()
    c.taken_by[0] = 1
    assert g.taken_by[0] != 1 or g.taken_by is not c.taken_by
    assert c.taken_by is not g.taken_by and c.moved_turn is not g.moved_turn
