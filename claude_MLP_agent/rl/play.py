"""Play against a trained agent in the terminal (repo version; the shareable
standalone version is built by claude_MLP_agent/rl/package_game.py).
The usual way in is the top-level launcher:  python play_cambio.py

    python -m claude_MLP_agent.rl.play                       # vs the final PSRO mixture
    python -m claude_MLP_agent.rl.play --opponent selfplay   # vs the Stage-2 self-play policy
    python -m claude_MLP_agent.rl.play --opponent heuristic  # vs HeuristicPolicy(8, 3, 6)
    python -m claude_MLP_agent.rl.play --seat 0 --seed 7 --delay 0.5

Every finished game is appended to results/human/games.jsonl (--log PATH, --no-log);
summarise with  python -m claude_MLP_agent.rl.human_games
"""
from __future__ import annotations

import argparse
import os
import random

from play_ui.ui import run


def load_opponent(name: str, seed: int):
    if name == "heuristic":
        from cambio.policies import HeuristicPolicy
        return HeuristicPolicy(8, 3, 6), "a heuristic bot"
    from claude_MLP_agent.rl.common import MODELS
    from claude_MLP_agent.rl.fast_policy import fast_policy
    from claude_MLP_agent.rl.train import load_model
    if name in ("selfplay", "selfplay_hist"):
        run = "sp_main" if name == "selfplay" else "sp_hist"
        pol = fast_policy(load_model(os.path.join(MODELS, "selfplay", run, "final.zip")), seed=seed)
        pol.description = f"selfplay/{run}"
        return pol, "the self-play agent"
    from claude_MLP_agent.rl.exploitability import final_psro_mixture
    run = "psro_main" if name == "psro" else "psro_hist"
    mix = final_psro_mixture(seed=seed, run=run)
    mix.description = f"psro/{run}"
    return mix, "the PSRO agent"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opponent", choices=["psro", "selfplay", "heuristic", "psro_hist", "selfplay_hist"], default="psro_hist")
    ap.add_argument("--seat", type=int, choices=[0, 1], default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--delay", type=float, default=0.9, help="pause after agent moves (s)")
    ap.add_argument("--log", default=None,
                    help="JSON-lines game record (default results/human/games.jsonl)")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args()
    from claude_MLP_agent.rl.common import RESULTS
    log = None if args.no_log else (args.log or os.path.join(RESULTS, "human", "games.jsonl"))
    opp, name = load_opponent(args.opponent, seed=random.SystemRandom().randrange(10**6))
    run(opp, name, seat=args.seat, seed=args.seed, delay=args.delay, log_path=log)


if __name__ == "__main__":
    main()
