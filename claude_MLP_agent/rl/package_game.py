"""Build a shareable, torch-free folder to play against the final agent.

    python -m claude_MLP_agent.rl.package_game            # -> dist/cambio_vs_agent/ and dist/cambio_vs_agent.zip

The folder contains the game engine (cambio/), the dependency-free agent and UI
(play_ui/: shared ui.py + this agent's agent.py), the agent weights (agent.weights, the final PSRO mixture) and
launchers. Recipients need only Python 3.8+ (standard library; no numpy/torch).
"""
from __future__ import annotations

import json
import os
import shutil
import stat

import numpy as np

from claude_MLP_agent.rl.common import REPO_ROOT, ROOT

DIST = os.path.join(ROOT, "dist")
NAME = "cambio_vs_agent"

PLAY_PY = '''#!/usr/bin/env python3
"""Play heads-up Cambio against a reinforcement-learning agent.

    python3 play.py                 # alternate who goes first
    python3 play.py --seat 0        # you always go first
    python3 play.py --delay 0.4     # faster agent moves
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if sys.version_info < (3, 8):
    sys.exit("This game needs Python 3.8 or newer.")

from play_ui.agent import Agent
from play_ui.ui import run

ap = argparse.ArgumentParser()
ap.add_argument("--seat", type=int, choices=[0, 1], default=None, help="0 = you move first")
ap.add_argument("--seed", type=int, default=None, help="seed of the first deal")
ap.add_argument("--delay", type=float, default=0.9, help="pause after each agent move (s)")
ap.add_argument("--log", default=os.path.join(HERE, "games.jsonl"),
                help="file that records every finished game (for analysis)")
ap.add_argument("--no-log", action="store_true", help="do not record games")
args = ap.parse_args()
run(Agent(os.path.join(HERE, "agent.weights")), "the agent",
    seat=args.seat, seed=args.seed, delay=args.delay, log_path=None if args.no_log else args.log)
'''

README = '''CAMBIO vs THE AGENT
===================

A two-player Cambio game in the terminal against an AI trained with
reinforcement learning (self-play + PSRO, a game-theoretic training method).
The agent is a mix of {n} neural networks; one is picked at random each game.

REQUIREMENTS: just Python 3.8 or newer -- nothing else to install.
  Check:    python3 --version   (Windows: py --version)
  Get it:   https://www.python.org/downloads/  (macOS may offer to install it
            automatically the first time you type python3 in Terminal)

HOW TO START
  macOS:    Most reliable: open Terminal, type "cd " (with a space), drag this
            folder onto the Terminal window, press Enter, then type:
                python3 play.py
            Double-clicking "play.command" also works, BUT macOS blocks
            downloaded scripts that are not signed with a paid Apple developer
            account and says the file "is damaged" / "cannot be verified".
            The file is fine. To unblock it, run this once in Terminal (type
            the first part, then drag this folder onto the window, press Enter):
                xattr -dr com.apple.quarantine <this folder>
            and then double-click "play.command" again.
  Windows:  double-click "play.bat"  (or: py play.py)
  Linux:    python3 play.py
Use a terminal at least ~90 characters wide. Options: --seat 0 (always go first),
--delay 0.4 (faster agent), --seed N (fixed deals).

RULES (short)
  Lowest total wins. Values: Joker 0, A 1, 2-10 face value, J 11, Q 12,
  black King -1, red King 20. You have 4 face-down cards and have seen the two
  on the left. Each turn: draw, then either put the card into one of your slots
  (old card is discarded) or discard it. Discarding a drawn special card uses it:
  6/7 peek own card, 8/9 peek agent card, 10 swap hands, J blind swap,
  Q look at an agent card and optionally swap. Cards you have seen are snapped
  automatically when a card of the same rank is discarded (Kings match Kings),
  including a card you just peeked at with that discarded card's power. The
  Cambio caller's cards can't be snapped, and the caller can't snap. Nobody
  snaps their own black King (-1) or Joker (0); the other player's are fair game.
  Instead of drawing you may call CAMBIO: your hand is frozen, the agent gets one
  last turn, then everything is revealed. Ties: more cards wins, then the caller
  loses. Press h in the game for the full rules.

The agent only uses information it is allowed to know (it never sees your
face-down cards).
'''


def export_weights(path: str, psro_run: str = "psro_main") -> dict:
    from claude_MLP_agent.agent import save_weights
    from claude_MLP_agent.rl.common import RESULTS
    from claude_MLP_agent.rl.train import load_model
    st = json.load(open(os.path.join(RESULTS, "psro", psro_run, "state.json")))
    sigma = np.array(st["final"]["sigma"])
    members, names, weights = [], [], []
    for m, w in zip(st["members"], sigma):
        if w <= 1e-3:
            continue
        sd = load_model(m["path"]).policy.mlp_extractor.policy_net.state_dict()
        members.append({k: v.detach().cpu().numpy() for k, v in sd.items()})
        names.append(m["name"]); weights.append(float(w))
    desc = f"final PSRO mixture (results/psro/{psro_run})"
    save_weights(path, members, names, weights, desc)
    return dict(names=names, weights=weights, description=desc)


def build(out_dir: str = DIST, psro_run: str = "psro_main") -> str:
    folder = os.path.join(out_dir, NAME)
    saved_log = None
    if os.path.exists(os.path.join(folder, "games.jsonl")):     # keep recorded games
        saved_log = open(os.path.join(folder, "games.jsonl"), "rb").read()
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(os.path.join(folder, "cambio")); os.makedirs(os.path.join(folder, "play_ui"))
    # pure-Python engine copy (tests/test_engine_lite.py checks it matches cambio/engine.py)
    shutil.copy(os.path.join(ROOT, "engine_lite.py"),
                os.path.join(folder, "cambio", "engine.py"))
    open(os.path.join(folder, "cambio", "__init__.py"), "w").write(
        '"""Heads-up Cambio engine (pure-Python copy, no dependencies)."""\n')
    for f in ("__init__.py", "ui.py"):                  # shared terminal UI (repo root)
        shutil.copy(os.path.join(REPO_ROOT, "play_ui", f), os.path.join(folder, "play_ui", f))
    shutil.copy(os.path.join(ROOT, "agent.py"), os.path.join(folder, "play_ui", "agent.py"))
    meta = export_weights(os.path.join(folder, "agent.weights"), psro_run)
    open(os.path.join(folder, "play.py"), "w").write(PLAY_PY)
    if saved_log is not None:
        open(os.path.join(folder, "games.jsonl"), "wb").write(saved_log)
    open(os.path.join(folder, "README.txt"), "w").write(README.format(n=len(meta["names"])))
    cmd = os.path.join(folder, "play.command")
    open(cmd, "w").write('#!/bin/bash\ncd "$(dirname "$0")"\npython3 play.py "$@"\n'
                         'echo; read -n 1 -s -r -p "Press any key to close"\n')
    os.chmod(cmd, os.stat(cmd).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    open(os.path.join(folder, "play.bat"), "w", newline="\r\n").write(
        '@echo off\r\ncd /d "%~dp0"\r\nchcp 65001 >nul\r\n'
        'where py >nul 2>nul && (py play.py %*) || (python play.py %*)\r\npause\r\n')
    zip_path = shutil.make_archive(os.path.join(out_dir, NAME), "zip", out_dir, NAME)
    print(f"built {folder}\n      {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
    print("agent members:", dict(zip(meta["names"], [round(w, 3) for w in meta["weights"]])))
    return folder


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--psro-run", default="psro_main",
                    help="which results/psro/<run> final mixture to ship (e.g. psro_hist)")
    build(psro_run=ap.parse_args().psro_run)
