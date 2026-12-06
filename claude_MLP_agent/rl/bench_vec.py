"""PPO training throughput vs number of envs (Dummy vs Subproc), CPU.

    python -m claude_MLP_agent.rl.bench_vec [--envs 1 2 4 8]
"""
import argparse
import time

import torch
from stable_baselines3.common.callbacks import BaseCallback

from cambio.policies import HeuristicPolicy
from claude_MLP_agent.rl.common import make_vec_env


class RolloutTimer(BaseCallback):
    def __init__(self):
        super().__init__()
        self.t_roll = 0.0

    def _on_rollout_start(self):
        self._t = time.perf_counter()

    def _on_rollout_end(self):
        self.t_roll += time.perf_counter() - self._t

    def _on_step(self):
        return True


def bench(n_envs, subproc, rollout=8192, steps=4 * 8192, opponent="heuristic"):
    from sb3_contrib import MaskablePPO
    torch.set_num_threads(1)
    if opponent == "nn":
        from cambio.env import CambioEnv
        from claude_MLP_agent.rl.fast_policy import NumpyPolicy
        opp = NumpyPolicy.from_model(MaskablePPO("MlpPolicy", CambioEnv(), seed=1, device="cpu"), seed=0)
    else:
        opp = HeuristicPolicy()
    venv = make_vec_env(n_envs, seed=0, subproc=subproc, opponent=opp)
    m = MaskablePPO("MlpPolicy", venv, n_steps=rollout // n_envs, batch_size=256,
                    seed=0, device="cpu", verbose=0)
    m.learn(rollout)                                    # warm-up
    cb = RolloutTimer()
    t = time.perf_counter(); m.learn(steps, callback=cb); dt = time.perf_counter() - t
    venv.close()
    return steps / dt, steps / cb.t_roll


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--opponent", choices=["heuristic", "nn"], default="heuristic")
    args = ap.parse_args()
    for subproc in (False, True):
        for n in args.envs:
            if subproc and n == 1:
                continue
            tot, roll = bench(n, subproc, opponent=args.opponent)
            print(f"{'Subproc' if subproc else 'Dummy  '} n_envs={n:2d}: "
                  f"train {tot:7,.0f} steps/s | rollout phase {roll:7,.0f} steps/s", flush=True)
