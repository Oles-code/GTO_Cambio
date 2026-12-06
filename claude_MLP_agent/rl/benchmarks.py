"""Fixed benchmark opponents used across stages 2-4."""
from __future__ import annotations

import os

from cambio.policies import HeuristicPolicy, RandomPolicy
from claude_MLP_agent.rl.common import MODELS

TRAIN_HEURISTICS = {
    "H8-3-5": HeuristicPolicy(8, 3, 5),
    "H5-0-4": HeuristicPolicy(5, 0, 4),
    "H11-3-6": HeuristicPolicy(11, 3, 6),
}
HELDOUT_HEURISTICS = {
    "H5-3-6": HeuristicPolicy(5, 3, 6),
    "H11-0-4": HeuristicPolicy(11, 0, 4),
    "H8-3-5-noab": HeuristicPolicy(8, 3, 5, use_abilities=False),
}
STAGE1_MODEL = os.path.join(MODELS, "br", "final_equiv.zip")


def benchmark_set(include_stage1: bool = True, include_random: bool = True) -> dict:
    b = {**TRAIN_HEURISTICS, **HELDOUT_HEURISTICS}
    if include_stage1 and os.path.exists(STAGE1_MODEL):
        from claude_MLP_agent.rl.fast_policy import fast_policy
        from claude_MLP_agent.rl.train import load_model
        b["stage1"] = fast_policy(load_model(STAGE1_MODEL), seed=4242, name="stage1")
    if include_random:
        b["random"] = RandomPolicy(12345)
    return b
