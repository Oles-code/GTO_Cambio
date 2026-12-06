"""Play Cambio in the terminal.

    .venv/bin/python play_cambio.py                    # menus: pick the game, then the opponent

Asks first which game to play:
  1. 2-draw Cambio: the solved 10-card game. Runs 2_draw_cambio/play.py unchanged
     (the opponent is the exact equilibrium, so there is no agent to choose).
  2. Heads-up Cambio: the full 54-card game. You then pick which agent to play.

Skip the menus with flags. Any arguments after the known ones are passed on to
the 2-draw game, e.g.:

    .venv/bin/python play_cambio.py --game 2draw --seat first --hints
    .venv/bin/python play_cambio.py --game full --agent claude_mlp --variant psro_hist --seat 0

To add an agent, add an entry to AGENTS below: a label, a one-line description,
optional variants and a loader returning (policy, display name, game-log path).
A policy is any callable policy(game, player) -> action (see play_ui/ui.py).
"""
from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

TWO_DRAW_PLAY = os.path.join(ROOT, "2_draw_cambio", "play.py")


# --------------------------------------------------------------------------- agents
@dataclass
class AgentSpec:
    label: str
    description: str
    # loader(variant, seed) -> (policy, display name, log path or None)
    loader: Callable[[Optional[str], int], tuple]
    variants: dict = field(default_factory=dict)      # key -> description
    default_variant: Optional[str] = None


def _load_claude_mlp(variant: Optional[str], seed: int):
    from claude_MLP_agent.rl.common import RESULTS
    from claude_MLP_agent.rl.play import load_opponent
    pol, name = load_opponent(variant or "psro_hist", seed=seed)
    return pol, name, os.path.join(RESULTS, "human", "games.jsonl")


def _load_heuristic(variant: Optional[str], seed: int):
    from cambio.policies import HeuristicPolicy
    return HeuristicPolicy(8, 3, 6), "a heuristic bot", None


AGENTS: dict[str, AgentSpec] = {
    "claude_mlp": AgentSpec(
        label="Claude MLP agent",
        description="neural-net RL agent (self-play + PSRO), claude_MLP_agent/",
        loader=_load_claude_mlp,
        variants={
            "psro_hist": "final PSRO agent with move history (strongest)",
            "selfplay_hist": "self-play agent with move history",
            "psro": "older PSRO mixture (no move history, trained on old rules)",
            "selfplay": "older self-play agent (no move history, trained on old rules)",
        },
        default_variant="psro_hist",
    ),
    "heuristic": AgentSpec(
        label="Heuristic bot",
        description="hand-written baseline, HeuristicPolicy(8, 3, 6) in cambio/policies.py",
        loader=_load_heuristic,
    ),
}


# --------------------------------------------------------------------------- menus
def choose(title: str, options: list[tuple[str, str]], default: Optional[str] = None) -> str:
    """options: [(key, text)]. Returns the chosen key. Enter picks the default."""
    print(f"\n{title}")
    for i, (key, text) in enumerate(options, 1):
        mark = "  (default)" if key == default else ""
        print(f"  {i}. {text}{mark}")
    keys = [k for k, _ in options]
    while True:
        try:
            ans = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        if ans in ("q", "quit"):
            sys.exit(0)
        if not ans and default is not None:
            return default
        if ans.isdigit() and 1 <= int(ans) <= len(options):
            return keys[int(ans) - 1]
        if ans in keys:
            return ans
        print(f"  Type 1-{len(options)} (or q to quit).")


def play_two_draw(extra: list[str]) -> int:
    """Run the solved 2-draw game exactly as it runs on its own."""
    return subprocess.call([sys.executable, TWO_DRAW_PLAY, *extra])


def play_full(agent_key: Optional[str], variant: Optional[str], seat, seed, delay, no_log) -> None:
    if agent_key is None:
        agent_key = choose("Which agent do you want to play?",
                           [(k, f"{a.label}: {a.description}") for k, a in AGENTS.items()],
                           default=next(iter(AGENTS)))
    spec = AGENTS[agent_key]
    if spec.variants:
        if variant is None:
            variant = choose(f"Which version of the {spec.label}?",
                             list(spec.variants.items()), default=spec.default_variant)
        elif variant not in spec.variants:
            sys.exit(f"unknown variant {variant!r} for {agent_key}; "
                     f"choose from {', '.join(spec.variants)}")
    print(f"\nLoading {spec.label}{f' ({variant})' if variant else ''}...")
    policy, name, log_path = spec.loader(variant, random.SystemRandom().randrange(10**6))
    from play_ui.ui import run
    run(policy, name, seat=seat, seed=seed, delay=delay,
        log_path=None if no_log else log_path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--game", choices=["2draw", "full"], default=None)
    ap.add_argument("--agent", choices=list(AGENTS), default=None, help="full game only")
    ap.add_argument("--variant", default=None, help="agent version (full game only)")
    ap.add_argument("--seat", type=int, choices=[0, 1], default=None,
                    help="full game: 0 = you move first")
    ap.add_argument("--seed", type=int, default=None, help="full game: seed of the first deal")
    ap.add_argument("--delay", type=float, default=0.9, help="full game: pause after agent moves (s)")
    ap.add_argument("--no-log", action="store_true", help="full game: do not record games")
    args, extra = ap.parse_known_args()

    game = args.game or choose("Which game do you want to play?", [
        ("2draw", "2-draw Cambio (10-card deck, solved: you play the exact equilibrium)"),
        ("full", "Heads-up Cambio (full game: you pick an agent)"),
    ])
    if game == "2draw":
        sys.exit(play_two_draw(extra))
    if extra:
        ap.error(f"unrecognized arguments: {' '.join(extra)}")
    play_full(args.agent, args.variant, args.seat, args.seed, args.delay, args.no_log)


if __name__ == "__main__":
    main()
