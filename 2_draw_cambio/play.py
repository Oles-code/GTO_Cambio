"""Play 2-draw Cambio in the terminal against the equilibrium (CFR+) bot.

    .venv/bin/python 2_draw_cambio/play.py               # you play first or second at random
    .venv/bin/python 2_draw_cambio/play.py --seat first --hints

At each decision, type the number of a move, or:
    h   turn hints on/off (chance of win / draw / loss for every move)
    o   let the optimal strategy make this move for you
    q   quit

Hints assume you play perfectly from then on and the bot keeps playing its
equilibrium strategy. Your belief about the hidden cards is the exact posterior
given everything you have seen, including what the bot chose to do.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

from game import (A_CALL, A_DISCARD, A_DRAW, A_SKIP, DRAWN, GIVE, NINE, OPP0, OWN0,
                  PEEK_OPP, PEEK_OWN, SEVEN, SNAP_CHOOSE, START, TYPE_VALUE, UNSEEN,
                  State, card_text, describe_token, payoff)

HERE = os.path.dirname(os.path.abspath(__file__))
SHORT = ["Jk", "A", "7", "9", "bK", "rK"]
BOT_MIN_PROB = 1e-3          # bot ignores CFR's leftover tiny probabilities

_TTY = sys.stdout.isatty()


def bold(s: str) -> str:
    return f"\033[1m{s}\033[0m" if _TTY else s


def dim(s: str) -> str:
    return f"\033[2m{s}\033[0m" if _TTY else s


class Policy:
    def __init__(self, path: str):
        d = np.load(path)
        self.index = {k: i for i, k in enumerate(d["keys"].tolist())}
        self.i_start, self.i_n = d["i_start"], d["i_n"]
        self.actions, self.sigma, self.hints = d["actions"], d["sigma"], d["hints"]

    def lookup(self, key: str):
        I = self.index[key]
        s0, n = int(self.i_start[I]), int(self.i_n[I])
        return (self.actions[s0:s0 + n].tolist(), self.sigma[s0:s0 + n],
                self.hints[s0:s0 + n])


class Game:
    def __init__(self, policy: Policy, human: int, rng: random.Random, hints: bool):
        self.pol, self.me, self.rng, self.hints = policy, human, rng, hints
        self.s = State(first_player=0)
        self.shown = 0                                 # obs tokens already printed

    # ------------------------------------------------------------ display
    def card_cell(self, slot, viewer_knows: bool, opp_knows: bool) -> str:
        txt = SHORT[slot[0]] if viewer_knows else "??"
        return f"{txt}{'°' if opp_knows else ' '}"

    def render(self) -> None:
        s, me, op = self.s, self.me, 1 - self.me
        top = card_text(s.top) if s.top is not None else "(empty)"
        cambio = ("you" if s.caller == me else "opponent") if s.caller is not None else "-"
        print()
        print(dim(f"  deck: {s.deck_n} card(s)   discard pile: {top}   Cambio called by: {cambio}"))
        for who, q in (("Opponent", op), ("You     ", me)):
            cells = []
            for i, c in enumerate(s.hands[q]):
                cells.append(f"[{i + 1}] {self.card_cell(c, bool(c[1 + me]), bool(c[1 + op]))}")
            line = "  ".join(cells) if cells else "(no cards)"
            print(f"  {bold(who)}  {line}")
        if s.phase == DRAWN and s.to_act == me:
            print(f"  {bold('In your hand from the deck:')} {card_text(s.drawn)}")
        mine = s.hands[me]
        known = [TYPE_VALUE[c[0]] for c in mine if c[1 + me]]
        print(dim(f"  your known cards add up to {sum(known)}; "
                  f"{len(mine) - len(known)} of your cards are unknown to you.  "
                  f"° = the opponent has seen this card"))

    def flush_events(self) -> None:
        toks = self.s.obs[self.me]
        for tok in toks[self.shown:]:
            line = describe_token(tok, self.me)
            if line:
                print(f"  • {line}")
        self.shown = len(toks)

    def action_text(self, a: int) -> str:
        s, me, op = self.s, self.me, 1 - self.me
        ph = s.phase

        def mycard(i):
            c = s.hands[me][i]
            return card_text(c[0]) if c[1 + me] else "unknown card"

        def oppcard(j):
            c = s.hands[op][j]
            return card_text(c[0]) if c[1 + me] else "unknown card"

        if ph == START:
            return "Draw a card" if a == A_DRAW else "Call CAMBIO (opponent gets one last turn)"
        if ph == DRAWN:
            d = s.drawn
            if a == A_DISCARD:
                extra = ""
                if d == SEVEN:
                    extra = " - then peek at one of your cards"
                elif d == NINE and not s.final_turn:
                    extra = " - then peek at one of the opponent's cards"
                return f"Discard the {card_text(d)}{extra}"
            return f"Keep the {card_text(d)}: swap it for your slot {a - OWN0 + 1} ({mycard(a - OWN0)})"
        if ph == PEEK_OWN:
            return "Don't peek" if a == A_SKIP else \
                f"Peek at your slot {a - OWN0 + 1} ({mycard(a - OWN0)})"
        if ph == PEEK_OPP:
            return "Don't peek" if a == A_SKIP else \
                f"Peek at opponent's slot {a - OPP0 + 1} ({oppcard(a - OPP0)})"
        if ph == SNAP_CHOOSE:
            if a < OPP0:
                return f"Snap your slot {a - OWN0 + 1} ({mycard(a - OWN0)})"
            return f"Snap opponent's slot {a - OPP0 + 1} ({oppcard(a - OPP0)})"
        if ph == GIVE:
            return f"Give the opponent your slot {a - OWN0 + 1} ({mycard(a - OWN0)})"
        return str(a)

    # ------------------------------------------------------------ moves
    def apply(self, a: int) -> None:
        s = self.s
        if s.reveal_needed(a):
            types, probs = zip(*s.reveal_dist())
            s.apply(a, reveal=self.rng.choices(types, weights=probs)[0])
        else:
            s.apply(a)

    def best_actions(self, hints) -> set:
        ev = hints[:, 0] - hints[:, 2]
        if np.isnan(ev).all():
            return set(range(len(ev)))
        return set(np.flatnonzero(ev >= np.nanmax(ev) - 1e-6).tolist())

    def _useful_peek(self, a: int) -> bool:
        """Peeking at a card you have not seen is never worse than skipping."""
        s, me = self.s, self.me
        if s.phase == PEEK_OWN and a != A_SKIP:
            return not s.hands[me][a - OWN0][1 + me]
        if s.phase == PEEK_OPP and a != A_SKIP:
            return not s.hands[1 - me][a - OPP0][1 + me]
        return False

    def optimal_index(self, sigma, hints) -> int:
        """Best move by expected score (win - loss). Among tied moves, prefer peeking
        at an unseen card (never worse), then the equilibrium's favourite."""
        acts = self.s.legal_actions()
        return max(self.best_actions(hints),
                   key=lambda j: (self._useful_peek(acts[j]), sigma[j]))

    def human_turn(self) -> bool:
        """Returns False if the player quits."""
        s = self.s
        acts, sigma, hints = self.pol.lookup(s.infoset_key())
        if len(acts) == 1:
            print(f"  → {self.action_text(acts[0])} (your only option)")
            self.apply(acts[0])
            return True
        self.render()
        while True:
            print(bold("\n  Your move:"))
            best = self.best_actions(hints) if self.hints else set()
            rec = self.optimal_index(sigma, hints) if self.hints else -1
            for k, a in enumerate(acts):
                line = f"   {k + 1}. {self.action_text(a)}"
                if self.hints:
                    w, d, l = hints[k]
                    line = f"{line:<66} win {100 * w:5.1f}%  draw {100 * d:4.1f}%  loss {100 * l:5.1f}%"
                    if k == rec:
                        line += "  ★ recommended"
                    elif k in best:
                        line += "  ★"
                    if sigma[k] > 0.005 and len(best) < len(acts):
                        line += dim(f"  (optimal mix {100 * sigma[k]:.0f}%)")
                print(line)
            hint_state = "on" if self.hints else "off"
            try:
                cmd = input(dim(f"  [1-{len(acts)}] move, h hints ({hint_state}), "
                                f"o optimal move, q quit > ")).strip().lower()
            except EOFError:
                return False
            if cmd == "q":
                return False
            if cmd == "h":
                self.hints = not self.hints
                continue
            if cmd == "o":
                k = self.optimal_index(sigma, hints)
                print(f"  → optimal: {self.action_text(acts[k])}")
                self.apply(acts[k])
                return True
            if cmd.isdigit() and 1 <= int(cmd) <= len(acts):
                self.apply(acts[int(cmd) - 1])
                return True
            print("  ?")

    def bot_turn(self) -> None:
        acts, sigma, _ = self.pol.lookup(self.s.infoset_key())
        p = np.where(sigma >= BOT_MIN_PROB, sigma, 0.0)
        a = self.rng.choices(acts, weights=p / p.sum())[0]
        self.apply(a)

    def chance(self) -> None:
        outs, probs = zip(*self.s.chance_outcomes())
        self.s.apply_chance(self.rng.choices(outs, weights=probs)[0])

    # ------------------------------------------------------------ game loop
    def play(self) -> int | None:
        """Play one game. Returns +1/0/-1 for the human, or None if they quit."""
        s, me = self.s, self.me
        while s.phase == 0:                     # deal
            self.chance()
        seat = "first" if me == s.current else "second"
        print(bold(f"\n=== New game: you play {seat} ==="))
        while not s.is_terminal:
            if s.is_chance:
                self.chance()
            elif s.to_act == me:
                self.flush_events()
                if not self.human_turn():
                    return None
            else:
                self.bot_turn()
        self.flush_events()
        return self.finish()

    def finish(self) -> int:
        s, me = self.s, self.me
        w0, d, _ = s.outcome
        p_me = w0 if me == 0 else s.outcome[2]
        # turn over every card nobody has seen
        pool = [t for t, c in enumerate(s.pool) for _ in range(c)]
        self.rng.shuffle(pool)
        for h in s.hands:
            for c in h:
                if c[0] == UNSEEN:
                    c[0] = pool.pop()
        score = [sum(TYPE_VALUE[c[0]] for c in h) for h in s.hands]
        r0 = payoff(score[0] - score[1], len(s.hands[0]), len(s.hands[1]), s.caller)
        r = int(r0 if me == 0 else -r0)
        print(bold("\n=== Game over: all cards turned over ==="))
        for who, q in (("Opponent", 1 - me), ("You     ", me)):
            cells = "  ".join(f"{SHORT[c[0]]:>2}" for c in s.hands[q]) or "(no cards)"
            print(f"  {bold(who)}  {cells}   = {score[q]}  ({len(s.hands[q])} cards)")
        print(dim(f"  before the reveal your chances were: win {100 * p_me:.1f}%, "
                  f"draw {100 * d:.1f}%"))
        print(bold({1: "  You win!", 0: "  Draw.", -1: "  You lose."}[r]))
        return r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seat", choices=["first", "second", "random"], default="random")
    ap.add_argument("--hints", action="store_true", help="start with hints on")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--policy", default=os.path.join(HERE, "results", "policy.npz"))
    args = ap.parse_args()
    if not os.path.exists(args.policy):
        sys.exit(f"{args.policy} not found: run solve.py (or solve.py --load) first")

    pol = Policy(args.policy)
    rng = random.Random(args.seed)
    print(bold("2-draw Cambio vs the equilibrium bot"))
    print("Deck: 2 Jokers (0), 2 Aces (1), 2 Sevens (7, peek own), 2 Nines (9, peek "
          "opponent), black King (-1), red King (20). Lowest total wins.")
    hints = args.hints
    tally = {1: 0, 0: 0, -1: 0}
    while True:
        seat = {"first": 0, "second": 1}.get(args.seat, rng.randrange(2))
        g = Game(pol, seat, rng, hints)
        r = g.play()
        hints = g.hints
        if r is None:
            break
        tally[r] += 1
        print(dim(f"  record: {tally[1]} won, {tally[0]} drawn, {tally[-1]} lost"))
        try:
            again = input("\n  Play again? [Y/n] ").strip().lower()
        except EOFError:
            break
        if again.startswith("n") or again == "q":
            break
    print("Bye.")


if __name__ == "__main__":
    main()
