"""Golden regression test: pins exact behaviour of engine + obs + heuristics.

Used to check that performance optimisations do not change behaviour. The hash
covers every observation vector (bytes), legal mask, action, reward and final
info over many seeded episodes with several opponent settings. If you change
the rules on purpose, regenerate GOLDEN with `python tests/test_regression.py`.
"""
import hashlib

import numpy as np

from cambio.env import CambioEnv
from cambio.evaluate import play_match
from cambio.policies import HeuristicPolicy, RandomPolicy

GOLDEN = "da185a48588ef37f3420c0beff2889f08981d72e63d16e4005f1da9a91254ee4"
GOLDEN_MATCH = "-0.0133333333 0.0302252168 296 0 304"


def trajectory_hash(n_eps: int = 300) -> str:
    h = hashlib.sha256()
    opponents = [HeuristicPolicy(), HeuristicPolicy(5, 0, 4), HeuristicPolicy(11, 3, 6, False),
                 RandomPolicy(7)]
    for k, opp in enumerate(opponents):
        env = CambioEnv(opponent=opp)
        rng = np.random.default_rng(k)
        agent = HeuristicPolicy(9, 1, 5) if k % 2 else None
        for ep in range(n_eps):
            obs, info = env.reset(seed=1000 * k + ep)
            done = False
            while not done:
                mask = env.action_masks()
                h.update(obs.tobytes()); h.update(mask.tobytes())
                if agent is not None:
                    a = agent(env.game, env.seat)
                else:
                    a = int(rng.choice(np.flatnonzero(mask)))
                obs, r, done, _, info = env.step(a)
                h.update(bytes([a])); h.update(np.float64(r).tobytes())
            h.update(obs.tobytes())
            h.update(repr((info["winner"], info["scores"], info["caller"], info["turns"])).encode())
    return h.hexdigest()


def match_repr() -> str:
    r = play_match(HeuristicPolicy(), HeuristicPolicy(5, 0, 4), n_deals=300, seed=3)
    return f"{r.mean:.10f} {r.stderr:.10f} {r.wins} {r.draws} {r.losses}"


def test_trajectories_unchanged():
    assert trajectory_hash() == GOLDEN


def test_match_unchanged():
    assert match_repr() == GOLDEN_MATCH


if __name__ == "__main__":
    print(trajectory_hash())
    print(match_repr())
