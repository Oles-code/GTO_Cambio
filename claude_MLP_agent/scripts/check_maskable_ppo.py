"""Smoke test: train MaskablePPO briefly against the random bot, then evaluate.

    pip install sb3-contrib
    python scripts/check_maskable_ppo.py --steps 50000
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))   # repo root

from sb3_contrib import MaskablePPO

from cambio.env import CambioEnv
from cambio.evaluate import play_match
from cambio.policies import HeuristicPolicy, RandomPolicy, SB3Policy

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=50_000)
args = parser.parse_args()

env = CambioEnv(opponent=RandomPolicy(0))
model = MaskablePPO("MlpPolicy", env, verbose=0, seed=0, device="cpu")
model.learn(total_timesteps=args.steps)

agent = SB3Policy(model)
print("PPO vs random   :", play_match(agent, RandomPolicy(1), n_deals=500, seed=123))
print("PPO vs heuristic:", play_match(agent, HeuristicPolicy(), n_deals=500, seed=123))
print("heuristic vs random (reference):",
      play_match(HeuristicPolicy(), RandomPolicy(1), n_deals=500, seed=123))
