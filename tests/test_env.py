import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from cambio.engine import N_ACTIONS
from cambio.env import CambioEnv
from cambio.obs import OBS_DIM
from cambio.policies import HeuristicPolicy, RandomPolicy


def run_episodes(env, n, seed=0):
    rng = np.random.default_rng(seed)
    rewards = []
    for ep in range(n):
        obs, info = env.reset(seed=seed + ep)
        assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
        done = False
        total = 0.0
        while not done:
            mask = env.action_masks()
            assert mask.shape == (N_ACTIONS,) and mask.any()
            a = rng.choice(np.flatnonzero(mask))
            obs, r, terminated, truncated, info = env.step(a)
            total += r
            done = terminated or truncated
        assert total in (-1.0, 0.0, 1.0)
        assert "winner" in info
        rewards.append(total)
    return rewards


def test_env_random_agent_vs_heuristic():
    env = CambioEnv(opponent=HeuristicPolicy())
    rewards = run_episodes(env, 200)
    assert np.mean(rewards) < 0          # random agent should lose on average


@pytest.mark.parametrize("seat", [0, 1])
def test_env_fixed_seats(seat):
    env = CambioEnv(opponent=RandomPolicy(1), agent_seat=seat)
    run_episodes(env, 50)


def test_env_opponent_sampler():
    pool = [RandomPolicy(1), HeuristicPolicy(), HeuristicPolicy(call_threshold=12)]
    rng = np.random.default_rng(0)
    env = CambioEnv(opponent_sampler=lambda: pool[rng.integers(len(pool))])
    run_episodes(env, 50)


def test_illegal_action_raises():
    env = CambioEnv()
    env.reset(seed=0)
    mask = env.action_masks()
    illegal = int(np.flatnonzero(~mask)[0])
    with pytest.raises(ValueError):
        env.step(illegal)
