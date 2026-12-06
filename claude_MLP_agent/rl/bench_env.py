"""Measure single-env throughput (agent steps/sec) with a random-legal agent.

    python -m claude_MLP_agent.rl.bench_env --steps 50000 [--opponent heuristic|random] [--profile]
"""
import argparse
import cProfile
import pstats
import time

import numpy as np

from cambio.env import CambioEnv
from cambio.policies import HeuristicPolicy, RandomPolicy


def run(env, n_steps, seed=0):
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    eps = 0
    t0 = time.perf_counter()
    for _ in range(n_steps):
        a = rng.choice(np.flatnonzero(env.action_masks()))
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            eps += 1
            env.reset()
    dt = time.perf_counter() - t0
    return n_steps / dt, eps / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--opponent", choices=["heuristic", "random"], default="heuristic")
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    opp = HeuristicPolicy() if args.opponent == "heuristic" else RandomPolicy(0)
    env = CambioEnv(opponent=opp)
    if args.profile:
        pr = cProfile.Profile()
        pr.enable()
        run(env, args.steps)
        pr.disable()
        pstats.Stats(pr).sort_stats("tottime").print_stats(15)
    else:
        sps, eps = run(env, args.steps)
        print(f"opponent={args.opponent}: {sps:,.0f} agent steps/s, {eps:,.0f} episodes/s")


if __name__ == "__main__":
    main()
