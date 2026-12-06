"""Summarise games played by a human against the agent (play UI game logs).

    python -m claude_MLP_agent.rl.human_games                          # default log locations
    python -m claude_MLP_agent.rl.human_games path/to/games.jsonl ...  # e.g. a friend's dist/ log

Each game is replayed through cambio/engine.py from (seed, actions) to check the
record. Reports the human's results with standard errors overall and split by
seat, agent network, and who called Cambio. Payoff = P(human win) - P(human loss),
the same scale as the rest of results/ (seen from the human's side).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

from cambio.engine import RULES_VERSION, CambioGame
from claude_MLP_agent.rl.common import RESULTS, ROOT

DEFAULT_LOGS = [os.path.join(RESULTS, "human", "games.jsonl"),
                os.path.join(ROOT, "dist", "cambio_vs_agent", "games.jsonl")]


def load(paths):
    games = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    g = json.loads(line)
                    g["_file"] = p
                    games.append(g)
    return games


def replay(rec) -> CambioGame:
    g = CambioGame()
    g.reset(seed=rec["seed"], first_player=0)
    for actor, a in rec["actions"]:
        assert g.to_act == actor, "actor mismatch"
        g.step(a)
    assert g.is_terminal
    h = rec["human_seat"]
    assert int(g.returns()[h]) == rec["result"] and g.score(h) == rec["human_score"]
    return g


def stats(results):
    n = len(results)
    if n == 0:
        return None
    w = sum(r > 0 for r in results); l = sum(r < 0 for r in results); d = n - w - l
    mean = sum(results) / n
    var = sum((r - mean) ** 2 for r in results) / max(n - 1, 1)
    se = math.sqrt(var / n) if n > 1 else float("nan")
    return dict(n=n, w=w, d=d, l=l, mean=mean, se=se)


def line(label, s):
    if s is None:
        return f"  {label:<26} -"
    z = s["mean"] / s["se"] if s["se"] and s["se"] > 0 else float("nan")
    return (f"  {label:<26} n={s['n']:<4} W/D/L {s['w']}/{s['d']}/{s['l']}  "
            f"win {s['w'] / s['n']:.0%}  payoff {s['mean']:+.3f} ± {s['se']:.3f}  (z={z:+.1f})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=DEFAULT_LOGS)
    args = ap.parse_args(argv)
    games = load(args.paths)
    if not games:
        print("no games found in", ", ".join(args.paths))
        return
    bad = 0
    old = sum(g.get("rules", 1) != RULES_VERSION for g in games)
    for g in games:
        if g.get("rules", 1) != RULES_VERSION:
            continue                 # played under older rules: cannot be replayed exactly
        try:
            replay(g)
        except Exception as e:       # noqa: BLE001 - report, keep going
            bad += 1
            print(f"replay mismatch ({g['_file']}, seed {g['seed']}): {e}")
    res = [g["result"] for g in games]
    print(f"{len(games)} games from {sorted({g['_file'] for g in games})}"
          + (f"  ({bad} failed replay)" if bad else "")
          + (f"  ({old} played under older rules, not replayed)" if old else ""))
    print("Human results (payoff > 0 means you beat the agent; |z| > 2 is significant):")
    print(line("all", stats(res)))
    groups = [("seat", lambda g: "you first" if g["human_seat"] == 0 else "you second"),
              ("agent", lambda g: g.get("agent_desc") or g["agent"]),
              ("agent network", lambda g: f"{g.get('agent_desc') or g['agent']} / "
                                          f"{g.get('agent_member') or '-'}"),
              ("caller", lambda g: f"Cambio by {g['caller'] or 'nobody (deck out)'}")]
    for name, key in groups:
        by = defaultdict(list)
        for g in games:
            by[key(g)].append(g["result"])
        print(f" by {name}:")
        for k in sorted(by):
            print(line(k, stats(by[k])))
    n = len(games)
    print(f" mean turns {sum(g['turns'] for g in games) / n:.1f}; mean final score "
          f"you {sum(g['human_score'] for g in games) / n:.1f} vs agent "
          f"{sum(g['agent_score'] for g in games) / n:.1f}")
    called = [g for g in games if g["caller"] == "agent"]
    if called:
        lost = sum(g["result"] > 0 for g in called)
        print(f" agent called Cambio {len(called)}x and lost {lost} of those "
              f"(mean agent score when calling {sum(g['agent_score'] for g in called) / len(called):.1f})")


if __name__ == "__main__":
    main()
