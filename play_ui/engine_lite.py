"""Heads-up Cambio game engine -- PURE-PYTHON COPY (no numpy) for the shareable game.

Ported from cambio/engine.py; tests/test_engine_lite.py checks that it behaves
identically (same deals, masks, transitions and winners). Do not edit the rules
here: change cambio/engine.py and port the change.

Original docstring:
Heads-up Cambio game engine.

Implements the rules in README.md as a turn-based state machine.

Design
------
* Every decision (including sub-decisions such as "which slot to peek") is a
  separate step from ONE flat discrete action space, so the same engine serves
  heuristic bots, game-tree code and RL agents.
* `to_act` is the player who must choose the next action. Usually this is the
  player whose turn it is, but snapping and the give-a-card step can hand the
  decision to the other player.
* Cards are integers 0..53. Each card id is unique, so a player's knowledge is
  simply the set of card ids they have seen. All card *movements* (swaps,
  gives, penalties) are public, so knowledge travels with the card id.
* Slot actions are relative to the player choosing: OWN(i) means slot i of the
  chooser's hand, OPP(j) slot j of the other player's hand.

Modelling choices that the README leaves open are documented in README.md
under "Engine modelling choices".
"""
from __future__ import annotations

import random
from typing import Optional

# --------------------------------------------------------------------------
# Cards
# --------------------------------------------------------------------------
N_CARDS = 54
JOKER = 0              # card types 1..10 are Ace..10
JACK, QUEEN, KING_BLACK, KING_RED = 11, 12, 13, 14
N_TYPES = 15
TYPE_NAMES = ["Jk", "A", "2", "3", "4", "5", "6", "7", "8", "9", "10",
              "J", "Q", "bK", "rK"]
TYPE_VALUE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1, 20]
# Rank used for matching ("snapping"). Kings share a rank by default.
TYPE_RANK = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13]
TYPE_RANK_KINGS_SPLIT = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]


def _build_card_types() -> list:
    types = [JOKER, JOKER]
    for suit in range(4):                      # suits 0,1 black; 2,3 red
        for r in range(1, 14):
            if r == 13:
                types.append(KING_BLACK if suit < 2 else KING_RED)
            else:
                types.append(r)
    return types


CARD_TYPE = _build_card_types()
CARD_VALUE = [TYPE_VALUE[t] for t in CARD_TYPE]
DECK_MEAN = sum(CARD_VALUE) / len(CARD_VALUE)  # 350/54 ~= 6.48
_CV = list(CARD_VALUE)
_DECK_TOTAL = sum(_CV)                          # 350


def card_name(c: int) -> str:
    return TYPE_NAMES[CARD_TYPE[c]]


# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------
MAX_SLOTS = 12          # hand-size cap (penalty cards beyond it are skipped)
A_DRAW, A_CALL, A_DISCARD, A_USE, A_SKIP = range(5)
OWN0 = 5
OPP0 = OWN0 + MAX_SLOTS
N_ACTIONS = OPP0 + MAX_SLOTS


def own(i: int) -> int:
    return OWN0 + i


def opp(j: int) -> int:
    return OPP0 + j


def action_name(a: int) -> str:
    if a < OWN0:
        return ["DRAW", "CALL", "DISCARD", "USE", "SKIP"][a]
    if a < OPP0:
        return f"OWN({a - OWN0})"
    return f"OPP({a - OPP0})"


# --------------------------------------------------------------------------
# Phases
# --------------------------------------------------------------------------
(START, DRAWN, PEEK_OWN, PEEK_OPP, SWAP_HANDS, JACK_OWN, JACK_OPP,
 QUEEN_LOOK, QUEEN_SWAP, SNAP_CHOOSE, GIVE, TERMINAL) = range(12)
N_PHASES = 12
PHASE_NAMES = ["START", "DRAWN", "PEEK_OWN", "PEEK_OPP", "SWAP_HANDS",
               "JACK_OWN", "JACK_OPP", "QUEEN_LOOK", "QUEEN_SWAP",
               "SNAP_CHOOSE", "GIVE", "TERMINAL"]
_END_TURN = -1          # continuation marker
# Rules version (game logs record it). 1: original; 2: snapping stays open after an
# ability (peeked card can snap the ability card), own black Kings are never snapped.
# 3: own Jokers are never snapped either.
RULES_VERSION = 3
NO_KEEP = -100          # kept_over value of cards that were not kept from a draw


class CambioGame:
    """Full game state plus transition function."""

    def __init__(self, seed: Optional[int] = None, kings_match_across_colours: bool = True,
                 log: bool = False):
        self.rank_of_type = TYPE_RANK if kings_match_across_colours else TYPE_RANK_KINGS_SPLIT
        self.card_rank = [self.rank_of_type[t] for t in CARD_TYPE]
        self.log_enabled = log
        self.reset(seed)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: Optional[int] = None, first_player: int = 0,
              deck: Optional[list[int]] = None) -> None:
        """Start a new game.

        `deck`, if given, is the full card order (cards are drawn from the END
        of the list); used for constructing test scenarios. The first 8 cards
        dealt go hand0 slots 0-3 then hand1 slots 0-3.
        """
        self.rng = random.Random(seed)
        if deck is None:
            deck = list(range(N_CARDS))
            self.rng.shuffle(deck)
        else:
            deck = list(deck)
        self.deck: list[int] = deck
        self.hands: list[list[int]] = [[self.deck.pop() for _ in range(4)] for _ in range(2)]
        # Each player looks at slots 0 and 1 of their own hand.
        self.known: list[set[int]] = [set(self.hands[0][:2]), set(self.hands[1][:2])]
        self.discard: list[int] = []
        self.current = first_player      # whose turn it is
        self.to_act = first_player       # who must choose the next action
        self.phase = START
        self.drawn: Optional[int] = None
        self.caller: Optional[int] = None
        self.final_turn = False          # True during the responder's last turn
        self.turn = 0
        self.pending_own: Optional[int] = None   # Jack: chosen own slot
        self.pending_opp: Optional[int] = None   # Queen: looked-at opp slot
        self.cont = _END_TURN            # what happens after snap resolution
        self.snapper: Optional[int] = None
        self.snap_options: list[tuple[int, int]] = []   # (owner, slot)
        # discarded ability card that nobody snapped: after its ability is used,
        # cards that became known can still snap it (see _after_ability)
        self.post_snap: Optional[int] = None
        self.winner: Optional[int] = None  # 0, 1, or None for a draw
        self.log: list[str] = []
        # Public per-card history (indexed by card id; describes the card's most
        # recent move into the hand that holds it). All of it is visible to both
        # players, so it may be used in observations (cambio/obs.py, encode_hist).
        #   taken_by:  player who chose to bring the card into their hand
        #              (kept from a draw, or took it with a Jack/Queen swap), else -1
        #   sent_by:   player who chose to send the card out of their hand
        #              (Jack/Queen swap, or giving it after a snap), else -1
        #   kept_over: value of the card it replaced when kept from a draw, else NO_KEEP
        #   kept_over_seen: 1 if the keeper had seen that replaced card
        #   moved_turn: turn of that most recent move (0 for dealt cards)
        self.taken_by: list[int] = [-1] * N_CARDS
        self.sent_by: list[int] = [-1] * N_CARDS
        self.kept_over: list[int] = [NO_KEEP] * N_CARDS
        self.kept_over_seen: list[int] = [0] * N_CARDS
        self.moved_turn: list[int] = [0] * N_CARDS

    def clone(self) -> "CambioGame":
        g = CambioGame.__new__(CambioGame)
        g.__dict__.update(self.__dict__)
        g.rng = random.Random()
        g.rng.setstate(self.rng.getstate())
        g.deck = list(self.deck)
        g.hands = [list(h) for h in self.hands]
        g.known = [set(k) for k in self.known]
        g.discard = list(self.discard)
        g.snap_options = list(self.snap_options)
        g.log = list(self.log)
        g.taken_by = list(self.taken_by)
        g.sent_by = list(self.sent_by)
        g.kept_over = list(self.kept_over)
        g.kept_over_seen = list(self.kept_over_seen)
        g.moved_turn = list(self.moved_turn)
        return g

    # ------------------------------------------------------------ queries
    @property
    def is_terminal(self) -> bool:
        return self.phase == TERMINAL

    def score(self, p: int) -> int:
        cv = _CV
        return sum(cv[c] for c in self.hands[p])

    def returns(self) -> tuple[float, float]:
        """(+1, -1) if player 0 won, (-1, +1) if player 1 won, (0, 0) draw."""
        if not self.is_terminal:
            return (0.0, 0.0)
        if self.winner is None:
            return (0.0, 0.0)
        return (1.0, -1.0) if self.winner == 0 else (-1.0, 1.0)

    def legal_mask(self) -> list:
        """Boolean mask (list) over N_ACTIONS for the player `to_act`."""
        m = [False] * N_ACTIONS
        p = self.to_act
        o = 1 - p
        ph = self.phase
        nown, nopp = len(self.hands[p]), len(self.hands[o])
        if ph == START:
            m[A_DRAW] = True
            if self.caller is None:
                m[A_CALL] = True
        elif ph == DRAWN:
            m[A_DISCARD] = True
            m[OWN0:OWN0 + nown] = [True] * nown
        elif ph == PEEK_OWN:
            m[A_SKIP] = True
            m[OWN0:OWN0 + nown] = [True] * nown
        elif ph == PEEK_OPP:
            m[A_SKIP] = True
            m[OPP0:OPP0 + nopp] = [True] * nopp
        elif ph == SWAP_HANDS:
            m[A_USE] = m[A_SKIP] = True
        elif ph == JACK_OWN:
            m[A_SKIP] = True
            m[OWN0:OWN0 + nown] = [True] * nown
        elif ph == JACK_OPP:
            m[OPP0:OPP0 + nopp] = [True] * nopp
        elif ph == QUEEN_LOOK:
            m[A_SKIP] = True
            m[OPP0:OPP0 + nopp] = [True] * nopp
        elif ph == QUEEN_SWAP:
            m[A_SKIP] = True
            m[OWN0:OWN0 + nown] = [True] * nown
        elif ph == SNAP_CHOOSE:
            for owner, slot in self.snap_options:
                m[own(slot) if owner == p else opp(slot)] = True
        elif ph == GIVE:
            m[OWN0:OWN0 + nown] = [True] * nown
        return m

    def legal_actions(self) -> list[int]:
        return [a for a, ok in enumerate(self.legal_mask()) if ok]

    # ---- belief helpers (use only information available to player p) ----
    def unseen_mean(self, p: int) -> float:
        """Mean value of cards p has never seen (deck + unknown hand cards)."""
        # Closed form of mean([value(c) for c never seen]); integer sums are
        # exact, so this equals the numpy version of the engine bit for bit.
        k = self.known[p]
        n = N_CARDS - len(k)
        if n == 0:
            return 0.0
        cv = _CV
        return (_DECK_TOTAL - sum(cv[c] for c in k)) / n

    def estimated_total(self, p: int, owner: int, mu: Optional[float] = None) -> float:
        """p's expected value of `owner`'s hand total (unknown cards = mu)."""
        if mu is None:
            mu = self.unseen_mean(p)
        k = self.known[p]
        cv = _CV
        return float(sum(cv[c] if c in k else mu for c in self.hands[owner]))

    # ------------------------------------------------------------ transition
    def step(self, a: int) -> None:
        if self.phase == TERMINAL:
            raise RuntimeError("game is over")
        if not self.legal_mask()[a]:
            raise ValueError(f"illegal action {action_name(a)} in phase "
                             f"{PHASE_NAMES[self.phase]} for player {self.to_act}")
        p = self.to_act
        o = 1 - p
        ph = self.phase
        self._log(f"P{p} {PHASE_NAMES[ph]}: {action_name(a)}")

        if ph == START:
            if a == A_CALL:
                self.caller = p
                self._end_turn()
            else:
                self.drawn = self.deck.pop()
                self.known[p].add(self.drawn)
                self.phase = DRAWN

        elif ph == DRAWN:
            d, self.drawn = self.drawn, None
            if a == A_DISCARD:
                self._discard_card(d, discarder_saw=True, cont=self._ability_phase(d))
            else:
                i = a - OWN0
                old = self.hands[p][i]
                saw = old in self.known[p]
                self.hands[p][i] = d
                self._moved(d, taken=p)
                self.kept_over[d] = _CV[old]
                self.kept_over_seen[d] = int(saw)
                self._discard_card(old, discarder_saw=saw, cont=_END_TURN)

        elif ph == PEEK_OWN:
            if a != A_SKIP:
                self.known[p].add(self.hands[p][a - OWN0])
            self._after_ability()

        elif ph == PEEK_OPP:
            if a != A_SKIP:
                self.known[p].add(self.hands[o][a - OPP0])
            self._after_ability()

        elif ph == SWAP_HANDS:
            if a == A_USE:
                self.hands[0], self.hands[1] = self.hands[1], self.hands[0]
            self._after_ability()

        elif ph == JACK_OWN:
            if a == A_SKIP:
                self._after_ability()
            else:
                self.pending_own = a - OWN0
                self.phase = JACK_OPP

        elif ph == JACK_OPP:
            i, j = self.pending_own, a - OPP0
            self.hands[p][i], self.hands[o][j] = self.hands[o][j], self.hands[p][i]
            self._moved(self.hands[p][i], taken=p)
            self._moved(self.hands[o][j], sent=p)
            self.pending_own = None
            self._after_ability()

        elif ph == QUEEN_LOOK:
            if a == A_SKIP:
                self._after_ability()
            else:
                j = a - OPP0
                self.known[p].add(self.hands[o][j])
                self.pending_opp = j
                self.phase = QUEEN_SWAP

        elif ph == QUEEN_SWAP:
            if a != A_SKIP:
                i, j = a - OWN0, self.pending_opp
                self.hands[p][i], self.hands[o][j] = self.hands[o][j], self.hands[p][i]
                self._moved(self.hands[p][i], taken=p)
                self._moved(self.hands[o][j], sent=p)
            self.pending_opp = None
            self._after_ability()

        elif ph == SNAP_CHOOSE:
            if a < OPP0:
                self._apply_snap(p, p, a - OWN0)
            else:
                self._apply_snap(p, o, a - OPP0)

        elif ph == GIVE:
            c = self.hands[p].pop(a - OWN0)
            self.hands[o].append(c)
            self._moved(c, sent=p)
            self._continue()

    # ---------------------------------------------------------- internals
    def _log(self, s: str) -> None:
        if self.log_enabled:
            self.log.append(s)

    def _ability_phase(self, card: int) -> int:
        """Phase entered after `current` discards the drawn `card`."""
        t = CARD_TYPE[card]
        if t in (6, 7):
            return PEEK_OWN
        if self.final_turn:          # 8, 9, 10, J, Q are dead on the final turn
            return _END_TURN
        if t in (8, 9):
            return PEEK_OPP
        if t == 10:
            return SWAP_HANDS
        if t == JACK:
            return JACK_OWN
        if t == QUEEN:
            return QUEEN_LOOK
        return _END_TURN

    def _discard_card(self, card: int, discarder_saw: bool, cont: int) -> None:
        """Put `card` face-up on the pile, then resolve snapping, then `cont`."""
        self.discard.append(card)
        self.known[0].add(card)
        self.known[1].add(card)
        self.post_snap = card
        self._resolve_snap(card, discarder_saw, cont)

    def _after_ability(self) -> None:
        """End of an ability: the discarded ability card is still on top of the
        pile, and a card that just became known (peek, Queen look) can snap it."""
        c, self.post_snap = self.post_snap, None
        if c is not None and self.discard and self.discard[-1] == c:
            self._resolve_snap(c, discarder_saw=True, cont=_END_TURN)
        else:
            self._end_turn()

    def _resolve_snap(self, card: int, discarder_saw: bool, cont: int) -> None:
        """Snap resolution for `card` (top of the pile), then continue with `cont`."""
        self.cont = cont
        rank = self.card_rank[card]

        options = [self._snap_options(q, rank) for q in (0, 1)]
        able = [q for q in (0, 1) if options[q]]
        if not able:
            self._continue()
            return
        self.post_snap = None               # matched: no second snap on this card
        if len(able) == 1:
            snapper = able[0]
        else:
            if discarder_saw:
                snapper = self.current
            else:
                snapper = self.rng.randrange(2)
            self._penalty(1 - snapper)
            # the loser's penalty card cannot change the winner's options
        self.snapper = snapper
        self.snap_options = options[snapper]
        if len(self.snap_options) == 1:
            owner, slot = self.snap_options[0]
            self._apply_snap(snapper, owner, slot)
        else:
            self.phase = SNAP_CHOOSE
            self.to_act = snapper

    def _snap_options(self, q: int, rank: int) -> list[tuple[int, int]]:
        if self.caller is not None and q == self.caller:
            return []                       # caller's hand is frozen
        k = self.known[q]
        out = []
        for owner in (0, 1):
            if self.caller is not None and owner == self.caller:
                continue                    # caller's cards cannot be matched
            for slot, c in enumerate(self.hands[owner]):
                if c in k and self.card_rank[c] == rank:
                    if owner == q and CARD_TYPE[c] in (KING_BLACK, JOKER):
                        continue            # nobody throws away their own black King (-1) or Joker (0)
                    out.append((owner, slot))
        return out

    def _apply_snap(self, snapper: int, owner: int, slot: int) -> None:
        c = self.hands[owner].pop(slot)
        self.discard.append(c)              # matched card: public, no ability
        self._log(f"P{snapper} snaps {card_name(c)} from P{owner}")
        self.snap_options = []
        if owner != snapper and self.hands[snapper]:
            self.phase = GIVE
            self.to_act = snapper
        else:
            self._continue()

    def _penalty(self, p: int) -> None:
        if self.deck and len(self.hands[p]) < MAX_SLOTS:
            c = self.deck.pop()
            self.hands[p].append(c)
            self._moved(c)
            self._log(f"P{p} takes a penalty card")

    def _moved(self, c: int, taken: int = -1, sent: int = -1) -> None:
        """Record a public move of card c (see reset() for the fields)."""
        self.taken_by[c] = taken
        self.sent_by[c] = sent
        self.kept_over[c] = NO_KEEP
        self.kept_over_seen[c] = 0
        self.moved_turn[c] = self.turn

    def _continue(self) -> None:
        """After snap resolution: go to the stored continuation."""
        self.snapper = None
        cont, self.cont = self.cont, _END_TURN
        p, o = self.current, 1 - self.current
        # abilities that cannot be used (empty hands) are skipped
        if cont == PEEK_OWN and not self.hands[p]:
            cont = _END_TURN
        if cont in (PEEK_OPP, QUEEN_LOOK) and not self.hands[o]:
            cont = _END_TURN
        if cont == JACK_OWN and (not self.hands[p] or not self.hands[o]):
            cont = _END_TURN
        if cont == _END_TURN:
            self._end_turn()
        else:
            self.phase = cont
            self.to_act = p

    def _end_turn(self) -> None:
        self.post_snap = None
        self.turn += 1
        if self.final_turn or not self.deck:
            self._finish()
            return
        if self.caller is not None:
            self.final_turn = True
        self.current = 1 - self.current
        self.to_act = self.current
        self.phase = START

    def _finish(self) -> None:
        self.phase = TERMINAL
        s0, s1 = self.score(0), self.score(1)
        if s0 != s1:
            self.winner = 0 if s0 < s1 else 1
        elif len(self.hands[0]) != len(self.hands[1]):
            self.winner = 0 if len(self.hands[0]) > len(self.hands[1]) else 1
        elif self.caller is not None:
            self.winner = 1 - self.caller
        else:
            self.winner = None
        self._log(f"END scores {s0} vs {s1}, winner {self.winner}")

    # ------------------------------------------------------------ display
    def render(self, viewer: Optional[int] = None) -> str:
        """Text view. viewer=None shows everything; else only viewer's knowledge."""
        lines = [f"turn {self.turn}  phase {PHASE_NAMES[self.phase]}  to_act P{self.to_act}"
                 f"  deck {len(self.deck)}  caller {self.caller}"]
        for p in (0, 1):
            cells = []
            for c in self.hands[p]:
                if viewer is None or c in self.known[viewer]:
                    cells.append(card_name(c))
                else:
                    cells.append("??")
            lines.append(f"P{p}: " + " ".join(cells))
        if self.discard:
            lines.append(f"discard top: {card_name(self.discard[-1])}")
        return "\n".join(lines)
