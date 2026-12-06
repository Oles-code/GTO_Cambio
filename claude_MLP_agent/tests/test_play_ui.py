import itertools
import json
import os

import numpy as np
import pytest

from cambio.policies import HeuristicPolicy
from play_ui import ui


def test_ui_plays_full_games(capsys):
    # cycle through keys; invalid ones are rejected and the next is tried
    answers = itertools.cycle(["d", "x", "0", "s", "c", "1", "a0", "y0", "w", "2", "a1"])
    score = [0, 0, 0]
    for seed in range(12):
        for seat in (0, 1):
            r = ui.play_game(HeuristicPolicy(8, 3, 6), seat, seed, score, 1, delay=0,
                             input_fn=lambda prompt="": next(answers))
            assert r in (-1, 0, 1)
    assert sum(score) == 24
    assert "Game over" in capsys.readouterr().out


def test_game_log_replays(tmp_path, capsys):
    from claude_MLP_agent.rl import human_games
    answers = itertools.cycle(["d", "x", "0", "s", "c", "1", "a0", "y0", "w", "2", "a1"])
    path = str(tmp_path / "sub" / "games.jsonl")
    for seed in range(6):
        rec = []
        ui.play_game(HeuristicPolicy(8, 3, 6), seed % 2, 100 + seed, [0, 0, 0], 1, delay=0,
                     input_fn=lambda prompt="": next(answers), record=rec)
        ui.append_record(path, rec[0])
    games = human_games.load([path])
    assert len(games) == 6
    for g in games:
        human_games.replay(g)            # raises on any mismatch
    human_games.main([path])
    assert "failed replay" not in capsys.readouterr().out


def test_action_keys_unique_and_complete():
    from cambio.engine import CambioGame
    from cambio.policies import RandomPolicy
    g = CambioGame()
    for seed in range(50):
        g.reset(seed=seed)
        pol = RandomPolicy(seed)
        while not g.is_terminal:
            keys = ui.action_keys(g)
            assert sorted(keys.values()) == g.legal_actions()
            g.step(pol(g, g.to_act))


WEIGHTS = os.path.join(os.path.dirname(__file__), "..", "dist", "cambio_vs_agent", "agent.weights")


@pytest.mark.skipif(not os.path.exists(WEIGHTS), reason="package not built")
def test_packaged_agent_matches_trained_models():
    pytest.importorskip("torch")
    from cambio.env import CambioEnv
    from claude_MLP_agent.agent import Agent
    import re
    from claude_MLP_agent.rl.common import RESULTS
    from claude_MLP_agent.rl.fast_policy import fast_policy
    from claude_MLP_agent.rl.train import load_model
    agent = Agent(WEIGHTS, seed=0)
    run = re.search(r"results/psro/(\w+)", agent.description).group(1)   # which PSRO run was packaged
    st = json.load(open(os.path.join(RESULTS, "psro", run, "state.json")))
    paths = {m["name"]: m["path"] for m in st["members"] if m["kind"] == "nn"}
    ref = [fast_policy(load_model(paths[n])) for n in agent.names]
    hist = agent.nets[0].hist
    env, h = CambioEnv(opponent=HeuristicPolicy(), hist=hist), HeuristicPolicy()
    obs, _ = env.reset(seed=0)
    for _ in range(400):
        mask = env.action_masks()
        for net, r in zip(agent.nets, ref):
            assert np.allclose(net.probs(env.game, env.seat), r.probs(obs, mask), atol=1e-5)
        obs, _, d, _, _ = env.step(h(env.game, env.seat))
        if d:
            obs, _ = env.reset()


def test_packaged_agent_hist_model_matches(tmp_path):
    """A history-aware network exported to the pure-Python agent gives the same
    probabilities as the numpy actor on encode_hist observations."""
    torch = pytest.importorskip("torch")
    from cambio.env import CambioEnv
    from claude_MLP_agent.agent import Agent, save_weights
    from claude_MLP_agent.rl.common import make_vec_env
    from claude_MLP_agent.rl.fast_policy import fast_policy
    from claude_MLP_agent.rl.train import PPOConfig, build_model
    venv = make_vec_env(2, seed=0, subproc=False, opponent=HeuristicPolicy(), hist=True)
    m = build_model(PPOConfig(policy="equiv", n_steps=64, batch_size=64, n_envs=2,
                              d_slot=16, d_ctx=32, hist=True), venv, seed=0)
    with torch.no_grad():
        for p in m.policy.parameters():
            p.add_(0.2 * torch.randn_like(p))
    sd = m.policy.mlp_extractor.policy_net.state_dict()
    path = str(tmp_path / "a.weights")
    save_weights(path, [{k: v.numpy() for k, v in sd.items()}], ["H"], [1.0])
    agent, ref = Agent(path, seed=0), fast_policy(m)
    assert agent.nets[0].hist and ref.hist
    env, h = CambioEnv(opponent=HeuristicPolicy(), hist=True), HeuristicPolicy()
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        g, p = env.game, env.seat
        assert np.allclose(agent.nets[0].probs(g, p), ref.probs(obs, env.action_masks()),
                           atol=1e-5)
        obs, _, d, _, _ = env.step(h(g, p))
        if d:
            obs, _ = env.reset()
