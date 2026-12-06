from cambio.evaluate import play_match
from cambio.policies import HeuristicPolicy, RandomPolicy
from claude_MLP_agent.rl.eval_utils import par_play_match


def test_par_play_match_matches_serial_for_deterministic_policies():
    a, b = HeuristicPolicy(), HeuristicPolicy(5, 0, 4)
    r1 = play_match(a, b, n_deals=200, seed=5)
    for w in (1, 3):
        r2 = par_play_match(a, b, n_deals=200, seed=5, workers=w)
        assert (r1.mean, r1.wins, r1.draws, r1.losses) == (r2.mean, r2.wins, r2.draws, r2.losses)
        assert abs(r1.stderr - r2.stderr) < 1e-12


def test_par_play_match_stochastic_runs():
    r = par_play_match(HeuristicPolicy(), RandomPolicy(0), n_deals=100, seed=1, workers=2)
    assert r.n_games == 200 and r.mean > 0.2
