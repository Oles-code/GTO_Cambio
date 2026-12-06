import numpy as np

from cambio.evaluate import payoff_matrix, play_game, play_match
from cambio.policies import HeuristicPolicy, RandomPolicy
from claude_MLP_agent.rl.eval_utils import par_play_match
from claude_MLP_agent.rl.mixture import MixturePolicy


class Counting:
    """Wraps a policy and records the id of each game it played in."""
    def __init__(self, pol, log, tag):
        self.pol, self.log, self.tag = pol, log, tag

    def __call__(self, game, p):
        self.log.append((self.tag, id(game.rng)))
        return self.pol(game, p)


def test_one_member_per_game():
    log = []
    mix = MixturePolicy([Counting(HeuristicPolicy(), log, 0), Counting(HeuristicPolicy(5, 0, 4), log, 1)],
                        [0.5, 0.5], seed=0)
    for s in range(200):
        log.clear()
        play_game(mix, RandomPolicy(s), seed=s)
        assert len({t for t, _ in log}) == 1          # a single member played the whole game


def test_sampling_frequencies():
    picks = []
    class Tag:
        def __init__(self, i): self.i = i
        def __call__(self, game, p):
            return HeuristicPolicy()(game, p)
    mix = MixturePolicy([HeuristicPolicy(), HeuristicPolicy(5, 0, 4), HeuristicPolicy(11, 3, 6)],
                        [0.6, 0.3, 0.1], seed=1)
    for s in range(6000):
        play_game(mix, RandomPolicy(0), seed=s)
        picks.append(mix.last_index)
    freq = np.bincount(picks, minlength=3) / len(picks)
    assert np.allclose(freq, [0.6, 0.3, 0.1], atol=0.025)


def test_pure_mixture_equals_member():
    h = HeuristicPolicy(5, 0, 4)
    mix = MixturePolicy([h, HeuristicPolicy()], [1.0, 0.0], seed=0)
    assert play_match(mix, HeuristicPolicy(), 100, seed=2).mean == play_match(h, HeuristicPolicy(), 100, seed=2).mean


def test_incremental_cells_match_payoff_matrix():
    pols = [HeuristicPolicy(), HeuristicPolicy(5, 0, 4), HeuristicPolicy(11, 3, 6)]
    M, S = payoff_matrix(pols, n_deals=150, seed=9)
    for j in range(2):
        r = par_play_match(pols[j], pols[2], 150, seed=9, workers=2)
        assert np.isclose(M[j, 2], r.mean) and np.isclose(S[j, 2], r.stderr)


def test_resamples_every_game_with_fresh_game_objects():
    """Regression: detecting new games via id(game.rng) could miss a game when
    a fresh CambioGame reused the freed address of the previous game's rng."""
    mix = MixturePolicy([HeuristicPolicy(), HeuristicPolicy(5, 0, 4)], [0.5, 0.5], seed=0)
    draws = []
    orig = mix.sample
    mix.sample = lambda: (draws.append(1), orig())[1]
    for s in range(3000):
        play_game(mix, RandomPolicy(s), seed=s)        # a fresh CambioGame each time
    assert len(draws) == 3000


def test_packaged_agent_resamples_every_game():
    import os
    from claude_MLP_agent.agent import Agent
    w = os.path.join(os.path.dirname(__file__), "..", "dist", "cambio_vs_agent", "agent.weights")
    if not os.path.exists(w):
        import pytest; pytest.skip("package not built")
    a = Agent(w, seed=0)
    n = 0
    orig = a.new_game
    def counting(game=None):
        nonlocal n; n += 1; orig(game)
    a.new_game = counting
    for s in range(300):
        play_game(a, RandomPolicy(s), seed=s)
    assert n == 300
