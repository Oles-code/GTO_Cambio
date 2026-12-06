"""Solve 2-draw Cambio with full-tree CFR+ and write the equilibrium.

    python 2_draw_cambio/solve.py --iters 3000     # solve (~12 min)
    python 2_draw_cambio/solve.py --load           # rebuild outputs from strategy.json.gz

Outputs (in 2_draw_cambio/results/):
  convergence.csv      iteration, game value, exploitability
  strategy.json.gz     {infoset key: {action: probability}} for every infoset
  policy.npz           strategy + per-action win/draw/loss table (used by play.py)
  summary.md           readable summary of the equilibrium
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import time
from collections import defaultdict

import numpy as np

from cfr import Solver
from game import (A_CALL, A_DISCARD, A_DRAW, A_SKIP, DEAL, OWN0, State, action_name,
                  card_text, describe_key)
from tree import build_tree

HERE = os.path.dirname(os.path.abspath(__file__))
SEAT = ["first player", "second player"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _category(a: int) -> str:
    return action_name(a) if a in (A_DRAW, A_CALL, A_DISCARD, A_SKIP) else "slot"


def _action_text(a: int) -> str:
    if a == A_DRAW:
        return "draw"
    if a == A_CALL:
        return "call Cambio"
    if a == A_DISCARD:
        return "discard it"
    if a == A_SKIP:
        return "skip"
    if a < OWN0 + 12:
        return f"own slot {a - OWN0 + 1}"
    return f"opponent slot {a - OWN0 - 12 + 1}"


def deal_nodes(t) -> list[tuple[int, tuple, tuple, float]]:
    """(node, P0's two seen cards, P1's two seen cards, probability) for every deal."""
    first_edge = np.full(t.n_nodes, -1, np.int64)
    first_edge[t.e_par[::-1]] = np.arange(len(t.e_par))[::-1]
    out = []

    def walk(node, s, prob):
        if s.phase != DEAL:
            h = s.hands
            out.append((node, (h[0][0][0], h[0][1][0]), (h[1][0][0], h[1][1][0]), prob))
            return
        e = first_edge[node]
        for k, (o, pr) in enumerate(s.chance_outcomes()):
            c = s.copy()
            c.apply_chance(o)
            walk(int(t.e_child[e + k]), c, prob * pr)

    walk(0, State(), 1.0)
    return out


def summary(t, s: Solver, sigma: np.ndarray, ex: dict, iters: int, secs: float) -> str:
    r = s.reaches(sigma)
    node_reach = r[0] * r[1] * r[2]
    dec = t.iset >= 0
    i_reach = np.bincount(t.iset[dec], node_reach[dec], minlength=len(t.i_n))
    win0 = s.values(sigma, t.p_win0)
    draw = s.values(sigma, t.p_draw)
    pw0, pd = win0[0], draw[0]
    pw1 = 1.0 - pw0 - pd

    L = ["# 2-draw Cambio: what optimal play looks like", "",
         "Both players play the Nash equilibrium found by CFR+. Neither player can "
         "do better by changing their own strategy, and the strategy is unexploitable "
         f"to within {ex['exploitability']:.1e} of a game.", ""]

    # ------------------------------------------------------------ who wins
    L += ["## Who wins?", "",
          "| outcome | probability |", "|---|---|",
          f"| first player wins | **{pct(pw0)}** |",
          f"| second player wins | **{pct(pw1)}** |",
          f"| draw | {pct(pd)} |", "",
          f"- Score each game as +1 win, 0 draw, −1 loss. The first player then expects "
          f"**{ex['value']:+.4f}** per game (= {pct(pw0)} − {pct(pw1)}), and the second "
          f"player expects {-ex['value']:+.4f}. The game is almost exactly fair, with a "
          f"very slight edge for the second player.",
          "- Draws happen when the deck runs out (nobody called Cambio) with equal "
          "scores and equal numbers of cards.",
          "- The expected score is the same in every equilibrium. The split between "
          "wins and draws is for this particular equilibrium. Another equilibrium could "
          "trade some wins and losses for draws and still have the same expected score.",
          ""]

    # ------------------------------------------------------------ starting hands
    deals = deal_nodes(t)
    acc = defaultdict(lambda: np.zeros(7))   # dealt, P0 w/d/l, P1 w/d/l
    for node, h0, h1, prob in deals:
        w, d = win0[node], draw[node]
        k0, k1 = tuple(sorted(h0)), tuple(sorted(h1))
        acc[k0][0] += prob
        acc[k0][1:4] += prob * np.array([w, d, 1 - w - d])
        acc[k1][4:7] += prob * np.array([1 - w - d, d, w])
    L += ["## Starting hands", "",
          "Each player looks at 2 of their 4 cards at the start. The table gives each "
          "player's chances given the two cards they looked at, with optimal play from "
          "both sides. \"Chance of this hand\" is how likely a player is to see this "
          "pair (the column sums to 100%).", "",
          "| cards you looked at | chance of this hand | as first player: win / draw / loss "
          "| as second player: win / draw / loss |",
          "|---|---|---|---|"]
    for hand in sorted(acc, key=lambda h: -(acc[h][1] / acc[h][0])):
        a = acc[hand]
        n = a[0]
        L.append(f"| {card_text(hand[0])} + {card_text(hand[1])} | {pct(n)} | "
                 f"{pct(a[1] / n)} / {pct(a[2] / n)} / {pct(a[3] / n)} | "
                 f"{pct(a[4] / n)} / {pct(a[5] / n)} / {pct(a[6] / n)} |")
    L.append("")

    # ------------------------------------------------------------ decisions
    agg = defaultdict(lambda: defaultdict(float))
    for I, (key, acts) in enumerate(zip(t.i_keys, t.i_actions)):
        if i_reach[I] <= 0:
            continue
        p = int(key[0])
        last = key.rsplit(" ", 1)[-1]
        s0 = t.i_start[I]
        probs = sigma[s0:s0 + len(acts)]
        if acts[0] == A_DRAW:
            if len(acts) == 1:
                continue                      # forced draw on the final turn
            ctx, vals = "start of turn", {"draw": probs[0], "call Cambio": probs[1]}
        elif acts[0] == A_DISCARD and last.startswith("d"):
            ctx = f"drew {card_text(int(last[1:]), True)}"
            vals = {"discard it": probs[0], "keep it (swap into hand)": probs[1:].sum()}
        elif acts[0] == A_SKIP and acts[1] == OWN0:
            ctx, vals = "discarded a 7 (may peek at own card)", \
                {"peek": probs[1:].sum(), "skip": probs[0]}
        elif acts[0] == A_SKIP:
            ctx, vals = "discarded a 9 (may peek at opponent's card)", \
                {"peek": probs[1:].sum(), "skip": probs[0]}
        else:
            continue
        for lab, v in vals.items():
            agg[(p, ctx)][lab] += i_reach[I] * v
        agg[(p, ctx)]["_reach"] += i_reach[I]
    order = ["start of turn"] + [f"drew {card_text(x, True)}" for x in range(6)] + \
        ["discarded a 7 (may peek at own card)", "discarded a 9 (may peek at opponent's card)"]
    L += ["## What each player does", "",
          "\"How often\" is the chance the situation comes up in a game. The last "
          "column says how often the player takes each option when it does.", ""]
    for p in (0, 1):
        L += [f"### {SEAT[p].capitalize()}", "",
              "| situation | how often | what they do |", "|---|---|---|"]
        for ctx in order:
            if (p, ctx) not in agg:
                continue
            d = dict(agg[(p, ctx)])
            rr = d.pop("_reach")
            what = ", ".join(f"{k} {pct(v / rr)}" for k, v in d.items())
            L.append(f"| {ctx} | {pct(rr)} | {what} |")
        L.append("")
    L += ["Takeaways: nobody ever calls Cambio. Low cards (Joker, Ace, black King) are "
          "always kept and the red King is almost always thrown away. A drawn 7 or 9 is "
          "a close call either way.", "",
          "**Why does the second player sometimes skip a peek?** Peeking is never worse "
          "than skipping. After a 7 you might find the other 7 in your hand and snap it. "
          "After a 9 you might find the other 9 in the opponent's hand and snap it. "
          "With win/loss scoring, though, a better score only matters if it changes who "
          "wins. In every spot where the equilibrium skips, peeking gives exactly the "
          "same win chance. Example: you hold Joker + Ace + the other 7 + one unknown "
          "card, and the opponent's total is about 9 or 18. Snapping the 7 takes 7 points "
          "off your total, but your unknown card decides the game either way: a Joker "
          "wins both ways and a 9 loses both ways. Spots where skipping really costs "
          "something exist only after the player has already made a move the "
          "equilibrium never makes. Nash equilibrium does not constrain play there, and "
          "the chance of reaching them is below 1e-7 per game.", ""]

    # ------------------------------------------------------------ mixed spots
    L += ["## Spots where optimal play mixes", "",
          "These are the most common situations where the equilibrium splits between "
          "different kinds of action (e.g. 49% discard, 51% keep). Splits between "
          "interchangeable cards, such as two unseen slots, are left out, and so are mirror images "
          "(the same two cards looked at in the other order). Many of these are "
          "ties: with win/loss scoring, all the options are often exactly equally good.",
          ""]
    for p, cap in ((0, 8), (1, 6)):
        rows = []
        for I in np.argsort(-i_reach):
            if i_reach[I] < 1e-4 or len(rows) >= cap:
                break
            if t.i_player[I] != p:
                continue
            seen = [x for x in t.i_keys[I][2:].split() if x.startswith("h")]
            if seen != sorted(seen):
                continue                          # mirror image of a listed spot
            s0, n = t.i_start[I], t.i_n[I]
            probs = sigma[s0:s0 + n]
            cats = {_category(a) for a, q in zip(t.i_actions[I], probs) if q > 0.02}
            if len(cats) >= 2:
                mix = ", ".join(f"{_action_text(a)} {pct(q)}"
                                for a, q in zip(t.i_actions[I], probs) if q > 5e-3)
                rows.append(f"- (comes up in {pct(i_reach[I])} of games) "
                            f"{describe_key(t.i_keys[I])}  \n  → {mix}")
        L += [f"### {SEAT[p].capitalize()}", ""] + rows + [""]
    # ------------------------------------------------------------ technical
    L += ["## Technical details", "",
          f"- Game tree: {t.n_nodes:,} nodes, {(t.kind == 0).sum():,} terminal nodes, "
          f"{len(t.i_n):,} information sets ({(t.i_player == 0).sum():,} first player / "
          f"{(t.i_player == 1).sum():,} second player), {t.n_slots:,} infoset-actions.",
          f"- CFR+ iterations: {iters}" + (f" ({secs:.0f}s)." if secs else "."),
          f"- Best response against the equilibrium: first player {ex['br0']:+.6f}, "
          f"second player {ex['br1']:+.6f}. Exploitability "
          f"{ex['exploitability']:.1e} (0 = exact equilibrium).", ""]
    return "\n".join(L)


def save_policy(path: str, t, sigma: np.ndarray, hints: np.ndarray) -> None:
    acts = np.concatenate([np.array(a, np.int16) for a in t.i_actions])
    np.savez_compressed(path, keys=np.array(t.i_keys), i_start=t.i_start, i_n=t.i_n,
                        actions=acts, sigma=sigma, hints=hints)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--load", action="store_true",
                    help="skip CFR: rebuild outputs from <out>/strategy.json.gz")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    t = build_tree(verbose=True)
    print(f"built tree in {time.time() - t0:.1f}s")
    s = Solver(t)
    secs = 0.0
    if args.load:
        with gzip.open(os.path.join(args.out, "strategy.json.gz"), "rt") as f:
            strat = json.load(f)
        sigma = np.zeros(t.n_slots)
        for I, (key, acts) in enumerate(zip(t.i_keys, t.i_actions)):
            sigma[t.i_start[I]:t.i_start[I] + len(acts)] = [strat[key][action_name(a)]
                                                             for a in acts]
        sigma = s._normalise(sigma)
    else:
        t0 = time.time()
        hist = s.iterate(args.iters, log_every=args.log_every, exploit_every=args.log_every)
        secs = time.time() - t0
        sigma = s.average_strategy()
        with open(os.path.join(args.out, "convergence.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["iteration", "value", "exploitability"])
            w.writerows(hist)
        strat = {key: {action_name(a): round(float(sigma[t.i_start[I] + k]), 6)
                       for k, a in enumerate(acts)}
                 for I, (key, acts) in enumerate(zip(t.i_keys, t.i_actions))}
        with gzip.open(os.path.join(args.out, "strategy.json.gz"), "wt") as f:
            json.dump(strat, f)

    ex = s.exploitability(sigma)
    print(f"value {ex['value']:+.6f}  exploitability {ex['exploitability']:.3e}")
    save_policy(os.path.join(args.out, "policy.npz"), t, sigma,
                s.hint_table(sigma, ex["br_sigma"]))
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(summary(t, s, sigma, ex, args.iters, secs))
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
