"""Solve 2-draw Cambio with full-tree CFR+ and write the equilibrium.

    python 2_draw_cambio/solve.py --iters 3000     # solve (~12 min)
    python 2_draw_cambio/solve.py --load           # rebuild outputs from strategy.json.gz

Outputs (in 2_draw_cambio/results/):
  convergence.csv      iteration, game value, exploitability
  convergence.png      plot of convergence.csv (exploitability and game value)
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
from game import (A_CALL, A_DISCARD, A_DRAW, A_SKIP, BK, DEAL, OPP0, OWN0, RK, State,
                  action_name, card_text, describe_key)
from tree import build_tree

HERE = os.path.dirname(os.path.abspath(__file__))
SEAT = ["first player", "second player"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def known_hands(key: str) -> tuple[list, list]:
    """Replay an infoset key: the chooser's view of (own hand, opponent hand), each a
    list of card types, with None for cards the chooser has not seen."""
    me = int(key[0])
    hands = [[None] * 4, [None] * 4]
    mine, theirs = hands[me], hands[1 - me]
    seen, drawn, peek = 0, None, None
    for tok in key[2:].split():
        c = tok[0]
        if c == "h":
            mine[seen] = int(tok[1:])
            seen += 1
        elif c == "d":
            drawn = int(tok[1:])
        elif c == "=":
            peek[0][peek[1]] = int(tok[1:])
        elif c == "S":
            hands[int(tok[2])].pop(int(tok[3]))
        elif c == "P":
            hands[int(tok[1])].append(None)
        elif c == "G":
            q = int(tok[1])
            hands[1 - q].append(hands[q].pop(int(tok[2:])))
        elif c in "01" and len(tok) > 1:
            q, a = int(c), tok[1]
            if a == "R":
                hands[q][int(tok[2:].split(":")[0])] = drawn if q == me else None
            elif a in "KQ" and tok[2] != "-":
                peek = (hands[q] if a == "K" else hands[1 - q], int(tok[2:]))
    return mine, theirs


def _card_in(hand: list, i: int) -> str:
    t = hand[i] if i < len(hand) else None
    return "unknown card" if t is None else card_text(t)


def action_text(a: int, acts: list, key: str) -> str:
    """Plain-English label for action `a` at the infoset `key` (actions `acts`)."""
    if a == A_DRAW:
        return "draw"
    if a == A_CALL:
        return "call Cambio"
    mine, theirs = known_hands(key)
    if acts[0] == A_DISCARD:                       # just drew a card
        if a == A_DISCARD:
            return "discard it"
        i = a - OWN0
        return f"keep it in place of your slot {i + 1} ({_card_in(mine, i)})"
    if a == A_SKIP:
        return "don't peek"
    if a < OPP0:
        i = a - OWN0
        return f"peek at your slot {i + 1} ({_card_in(mine, i)})"
    j = a - OPP0
    return f"peek at opponent's slot {j + 1} ({_card_in(theirs, j)})"


def _category(a: int) -> str:
    return action_name(a) if a in (A_DRAW, A_CALL, A_DISCARD, A_SKIP) else "slot"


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


def summary(t, s: Solver, sigma: np.ndarray, hints: np.ndarray, ex: dict, iters: int,
            secs: float) -> str:
    r = s.reaches(sigma)
    node_reach = r[0] * r[1] * r[2]
    dec = t.iset >= 0
    i_reach = np.bincount(t.iset[dec], node_reach[dec], minlength=len(t.i_n))
    win0 = s.values(sigma, t.p_win0)
    draw = s.values(sigma, t.p_draw)
    pw0, pd = win0[0], draw[0]
    pw1 = 1.0 - pw0 - pd

    L = ["# 2-draw Cambio: what optimal play looks like", "",
         "Both players play the Nash equilibrium found by CFR+. Neither can gain by "
         f"changing strategy (exploitability {ex['exploitability']:.1e} of a game).", ""]

    # ------------------------------------------------------------ who wins
    L += ["## Who wins?", "",
          "| outcome | probability |", "|---|---|",
          f"| first player wins | **{pct(pw0)}** |",
          f"| second player wins | **{pct(pw1)}** |",
          f"| draw | {pct(pd)} |", "",
          f"Scoring +1 / 0 / −1, the first player expects **{ex['value']:+.4f}** per game: "
          "the game is almost exactly fair. That value is the same in every equilibrium. "
          "The win/draw split is not: another equilibrium could swap some wins and losses "
          "for draws. Draws only happen when the deck runs out with equal scores and "
          "equal hand sizes.", ""]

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
          "Your chances given the two cards you looked at, with optimal play from both "
          "sides.", "",
          "| cards you looked at | chance of this hand | first player: win / draw / loss "
          "| second player: win / draw / loss |",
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
            drawn = int(last[1:])
            ctx = f"drew {card_text(drawn, True)}"
            vals = {"discard": probs[0], "keep": 0.0}
            if drawn == RK:
                vals["swap for your black King, then snap it"] = 0.0
            mine, _ = known_hands(key)
            for a, q in zip(acts[1:], probs[1:]):
                i = a - OWN0
                if drawn == RK and i < len(mine) and mine[i] == BK:
                    vals["swap for your black King, then snap it"] += q
                else:
                    vals["keep"] += q
        elif acts[0] == A_SKIP:
            what = "own" if acts[1] == OWN0 else "opponent's"
            ctx = f"discarded a {'7' if acts[1] == OWN0 else '9'} (may peek at {what} card)"
            vals = {"peek": probs[1:].sum(), "don't peek": probs[0]}
        else:
            continue
        for lab, v in vals.items():
            agg[(p, ctx)][lab] += i_reach[I] * v
        agg[(p, ctx)]["_reach"] += i_reach[I]
    order = ["start of turn"] + [f"drew {card_text(x, True)}" for x in range(6)] + \
        ["discarded a 7 (may peek at own card)", "discarded a 9 (may peek at opponent's card)"]
    L += ["## What each player does", "",
          "\"How often\" is the share of games where the situation comes up.", "",
          "| situation | how often (1st / 2nd) | first player | second player |", "|---|---|---|---|"]
    for ctx in order:
        cells = []
        for p in (0, 1):
            d = dict(agg.get((p, ctx), {}))
            rr = d.pop("_reach", 0.0)
            cells.append((rr, ", ".join(f"{k} {pct(v / rr)}" for k, v in d.items()
                                        if v / rr >= 5e-4 or k in ("discard", "keep",
                                                                    "peek", "draw",
                                                                    "call Cambio"))
                          if rr else "—"))
        L.append(f"| {ctx} | {pct(cells[0][0])} / {pct(cells[1][0])} | "
                 f"{cells[0][1]} | {cells[1][1]} |")
    L += ["",
          "Nobody ever calls Cambio. Low cards are kept, the red King is thrown away, and "
          "a drawn 7 or 9 is close to a coin flip.", "",
          "**Why does the second player ever keep the red King or skip a peek?** "
          "Only winning counts, not the margin, so many late spots are exact ties:",
          "",
          "- *Swap for your black King, then snap it:* put the red King where your black "
          "King was. The black King goes on the pile, and you snap the red King onto it "
          "(Kings match across colours), so both Kings leave your hand. This is usually "
          "tied with discarding, and better when the opponent knows where your black King "
          "is: discarding the red King would let them snap it.",
          "- *Keep* (the red King really stays): only in positions that are already lost "
          "whatever you do.",
          "- *Don't peek:* finding and snapping a card would not change who wins, so "
          "peeking and skipping win equally often.", ""]

    # ------------------------------------------------------------ mixed spots
    L += ["## Spots where optimal play mixes", "",
          "The most common spots where the equilibrium splits between different kinds of "
          "move. The options it mixes between always do equally well for you; the split "
          "matters only to stop the opponent from exploiting you. Left out: spots where every option wins equally often, mirror "
          "images, and repeats that differ only in slot numbers.", ""]
    for p, cap in ((0, 5), (1, 5)):
        rows, shown = [], set()
        for I in np.argsort(-i_reach):
            if i_reach[I] < 1e-4 or len(rows) >= cap:
                break
            if t.i_player[I] != p:
                continue
            key = t.i_keys[I]
            seen = [x for x in key[2:].split() if x.startswith("h")]
            if seen != sorted(seen):
                continue                          # mirror image of a listed spot
            s0, n = t.i_start[I], t.i_n[I]
            probs, h = sigma[s0:s0 + n], hints[s0:s0 + n]
            margin = h[:, 0] - h[:, 2]
            if np.ptp(margin) < 1e-4:
                continue                          # every option equally good
            acts = t.i_actions[I]
            cats = {_category(a) for a, q in zip(acts, probs) if q > 0.02}
            if len(cats) < 2:
                continue
            text = describe_key(key)
            shape = "".join(ch if not ch.isdigit() else "#" for ch in text)
            if shape in shown:
                continue                          # same spot, other slot numbers
            shown.add(shape)
            mix = "; ".join(f"{action_text(a, acts, key)} {pct(q)}"
                            for a, q in zip(acts, probs) if q > 5e-3)
            w, d, l = h[np.argmax(probs)]
            rows.append(f"- ({pct(i_reach[I])} of games) {text}  \n  → {mix}  \n"
                        f"  Each played option: win {pct(w)} / draw {pct(d)} / loss {pct(l)}.")
        L += [f"### {SEAT[p].capitalize()}", ""] + (rows or ["(none)"]) + [""]

    # ------------------------------------------------------------ technical
    L += ["## Technical details", "",
          f"- Tree: {t.n_nodes:,} nodes ({(t.kind == 0).sum():,} terminal), "
          f"{len(t.i_n):,} information sets ({(t.i_player == 0).sum():,} first player / "
          f"{(t.i_player == 1).sum():,} second player), {t.n_slots:,} infoset-actions.",
          f"- CFR+ iterations: {iters}" + (f" ({secs:.0f}s)." if secs else "."),
          f"- Best responses: first player {ex['br0']:+.6f}, second player "
          f"{ex['br1']:+.6f}. Exploitability {ex['exploitability']:.1e}.", ""]
    return "\n".join(L)


def save_policy(path: str, t, sigma: np.ndarray, hints: np.ndarray) -> None:
    acts = np.concatenate([np.array(a, np.int16) for a in t.i_actions])
    np.savez_compressed(path, keys=np.array(t.i_keys), i_start=t.i_start, i_n=t.i_n,
                        actions=acts, sigma=sigma, hints=hints)


def plot_convergence(csv_path: str, png_path: str) -> None:
    """Plot exploitability (log-log, with a 1/T reference) and game value per iteration."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    it = np.array([float(r["iteration"]) for r in rows])
    ex = np.array([float(r["exploitability"]) for r in rows])
    v = np.array([float(r["value"]) for r in rows])
    ok = ex > 0
    slope = np.polyfit(np.log(it[ok]), np.log(ex[ok]), 1)[0] if ok.sum() >= 2 else float("nan")

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    a.loglog(it[ok], ex[ok], "o-", color="#2a6fdb", label="exploitability")
    # Reference slopes anchored at the first point. The O(1/sqrt T) line is the rate CFR
    # and CFR+ are guaranteed to reach (the true bound's constant is far larger);
    # O(1/T) is what CFR+ typically achieves in practice.
    x0, y0 = it[ok][0], ex[ok][0]
    a.loglog(it, y0 * np.sqrt(x0 / it), "-.", color="#c0392b", lw=1.2,
             label="guaranteed rate O(1/√T)")
    a.loglog(it, y0 * x0 / it, "--", color="gray", lw=1, label="O(1/T) reference")
    a.set_title(f"Exploitability (fitted slope {slope:.2f})")
    a.set_xlabel("CFR+ iteration")
    a.set_ylabel("exploitability (games)")
    a.grid(True, which="both", alpha=.3)
    a.legend()
    b.plot(it, v, "o-", color="#d9822b")
    b.axhline(v[-1], ls=":", color="gray")
    b.set_title("Game value (first player)")
    b.set_xlabel("CFR+ iteration")
    b.set_ylabel("expected value")
    b.grid(alpha=.3)
    b.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    fig.suptitle("CFR+ convergence — 2-draw Cambio")
    fig.tight_layout()
    fig.savefig(png_path, dpi=130)
    plt.close(fig)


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

    conv_csv = os.path.join(args.out, "convergence.csv")
    if os.path.exists(conv_csv):
        plot_convergence(conv_csv, os.path.join(args.out, "convergence.png"))

    ex = s.exploitability(sigma)
    print(f"value {ex['value']:+.6f}  exploitability {ex['exploitability']:.3e}")
    hints = s.hint_table(sigma, ex["br_sigma"])
    save_policy(os.path.join(args.out, "policy.npz"), t, sigma, hints)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(summary(t, s, sigma, hints, ex, args.iters, secs))
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
