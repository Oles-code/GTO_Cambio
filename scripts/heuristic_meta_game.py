"""Empirical meta-game over a grid of heuristic strategies.

Simulates every pair (seat-swapped, common random numbers), then solves the
resulting zero-sum matrix game with the max-min LP.

    python scripts/heuristic_meta_game.py --deals 2000
"""
import argparse
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cambio.evaluate import payoff_matrix, solve_zero_sum
from cambio.policies import HeuristicPolicy

parser = argparse.ArgumentParser()
parser.add_argument("--deals", type=int, default=1000)
args = parser.parse_args()

grid = list(itertools.product([5, 8, 11], [0, 3], [4, 6]))   # tau, margin, theta
policies = [HeuristicPolicy(call_threshold=t, call_margin=m, replace_unknown_below=th)
            for t, m, th in grid]
labels = [f"tau={t:<2} m={m} th={th}" for t, m, th in grid]

M, S = payoff_matrix(policies, n_deals=args.deals, seed=0)
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("Payoff matrix (row vs column), typical stderr ~", round(float(S[S > 0].mean()), 4))
print(M)
p, v = solve_zero_sum(M)
print(f"\nGame value (should be ~0 for a symmetric game): {v:+.4f}")
print("Max-min mixture:")
for lab, w in sorted(zip(labels, p), key=lambda x: -x[1]):
    if w > 1e-3:
        print(f"  {lab}  {w:.3f}")
