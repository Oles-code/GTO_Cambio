"""2-draw Cambio: heads-up Cambio with a 10-card deck.

Deck: 2 Jokers (0), 2 Aces (1), 2 Sevens (7, peek own), 2 Nines (9, peek opponent),
1 black King (-1), 1 red King (20). Each player gets 4 cards, so 2 cards remain in
the deck and at most 2 draws happen (penalty cards also come from the deck).

All other rules and modelling choices are exactly those of `cambio/engine.py`
(see the top-level README), including the order of snap resolution, the snap race,
the final-turn rules and the tie-breaks.

Lazy chance
-----------
No action ever depends on a card that nobody has seen (snapping needs a seen card,
and every other rule only looks at public positions). The cards nobody has seen
are therefore exchangeable, so instead of dealing all 10 cards at the root the
type of a card is sampled from the unseen pool at the moment a player first looks
at it (deal of the two cards each player sees, a draw, a peek, or a card discarded
from a hand without having been seen). Cards that are never seen are averaged out
exactly at the terminal node. This gives an equivalent game with a much smaller tree.

Information sets
----------------
Each player keeps a list of observation tokens: public events (actions, snaps,
penalties, race winners, discarded types) and private ones (types they see).
An information set is (player, observation history), so perfect recall holds by
construction.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product
from math import comb

# ---------------------------------------------------------------- cards
JK, ACE, SEVEN, NINE, BK, RK = range(6)
N_TYPES = 6
TYPE_NAMES = ["Jk", "A", "7", "9", "bK", "rK"]
TYPE_VALUE = [0, 1, 7, 9, -1, 20]
TYPE_RANK = [0, 1, 7, 9, 13, 13]          # Kings match across colours (engine default)
DECK_COUNTS = (2, 2, 2, 2, 1, 1)
HAND_SIZE = 4
MAX_SLOTS = 12

# ---------------------------------------------------------------- actions
# Same codes as cambio/engine.py so the two can be compared action by action.
A_DRAW, A_CALL, A_DISCARD, A_USE, A_SKIP = range(5)
OWN0 = 5
OPP0 = OWN0 + MAX_SLOTS


def action_name(a: int) -> str:
    if a < OWN0:
        return ["DRAW", "CALL", "DISCARD", "USE", "SKIP"][a]
    if a < OPP0:
        return f"OWN({a - OWN0})"
    return f"OPP({a - OPP0})"


# ---------------------------------------------------------------- phases
(DEAL, START, DRAWN, PEEK_OWN, PEEK_OPP, SNAP_CHOOSE, GIVE, RACE, TERMINAL) = range(9)
PHASE_NAMES = ["DEAL", "START", "DRAWN", "PEEK_OWN", "PEEK_OPP", "SNAP_CHOOSE",
               "GIVE", "RACE", "TERMINAL"]
_END_TURN = -1
CHANCE = -1          # to_act value at chance nodes

# A slot is [type, known_by_0, known_by_1]; type -1 means nobody has seen it yet.
UNSEEN = -1


class State:
    __slots__ = ("hands", "pool", "deck_n", "current", "to_act", "phase", "drawn",
                 "caller", "final_turn", "cont", "post_snap", "top", "snap_opts",
                 "deal_i", "obs", "returns", "outcome")

    def __init__(self, first_player: int = 0):
        self.hands = [[[UNSEEN, 0, 0] for _ in range(HAND_SIZE)] for _ in range(2)]
        self.pool = list(DECK_COUNTS)       # counts of types nobody has seen
        self.deck_n = sum(DECK_COUNTS) - 2 * HAND_SIZE
        self.current = first_player
        self.to_act = CHANCE
        self.phase = DEAL
        self.drawn = None
        self.caller = None
        self.final_turn = False
        self.cont = _END_TURN
        self.post_snap = False              # ability card on top may still be snapped
        self.top = None                     # type on top of the discard pile
        self.snap_opts = None               # RACE: options of both players
        self.deal_i = 0                     # DEAL: which seen card is dealt next
        self.obs = [[], []]
        self.returns = None                 # P0 expected payoff once terminal
        self.outcome = None                 # (P0 wins, draw, P1 wins) once terminal

    def copy(self) -> "State":
        s = State.__new__(State)
        s.hands = [[list(c) for c in h] for h in self.hands]
        s.pool = list(self.pool)
        s.deck_n = self.deck_n
        s.current = self.current
        s.to_act = self.to_act
        s.phase = self.phase
        s.drawn = self.drawn
        s.caller = self.caller
        s.final_turn = self.final_turn
        s.cont = self.cont
        s.post_snap = self.post_snap
        s.top = self.top
        s.snap_opts = self.snap_opts
        s.deal_i = self.deal_i
        s.obs = [list(self.obs[0]), list(self.obs[1])]
        s.returns = self.returns
        s.outcome = self.outcome
        return s

    # ------------------------------------------------------------ queries
    @property
    def is_terminal(self) -> bool:
        return self.phase == TERMINAL

    @property
    def is_chance(self) -> bool:
        return self.to_act == CHANCE and self.phase != TERMINAL

    def infoset_key(self) -> str:
        p = self.to_act
        return f"{p}|" + " ".join(self.obs[p])

    def legal_actions(self) -> list[int]:
        p, ph = self.to_act, self.phase
        nown, nopp = len(self.hands[p]), len(self.hands[1 - p])
        if ph == START:
            return [A_DRAW] if self.caller is not None else [A_DRAW, A_CALL]
        if ph == DRAWN:
            return [A_DISCARD] + [OWN0 + i for i in range(nown)]
        if ph == PEEK_OWN:
            return [A_SKIP] + [OWN0 + i for i in range(nown)]
        if ph == PEEK_OPP:
            return [A_SKIP] + [OPP0 + j for j in range(nopp)]
        if ph == SNAP_CHOOSE:
            return sorted(OWN0 + s if ow == p else OPP0 + s for ow, s in self.snap_opts)
        if ph == GIVE:
            return [OWN0 + i for i in range(nown)]
        raise RuntimeError(f"no actions in phase {PHASE_NAMES[ph]}")

    def chance_outcomes(self) -> list[tuple[object, float]]:
        """[(outcome, probability)] at a chance node."""
        if self.phase == RACE:
            return [(0, 0.5), (1, 0.5)]
        return self._type_dist()

    def reveal_needed(self, a: int) -> bool:
        """True if action `a` makes someone look at a card nobody has seen yet;
        its type is then sampled (chance) before the action is applied."""
        p, ph = self.to_act, self.phase
        if ph == START:
            return a == A_DRAW
        if ph == DRAWN:
            return a != A_DISCARD and self.hands[p][a - OWN0][0] == UNSEEN
        if ph == PEEK_OWN:
            return a != A_SKIP and self.hands[p][a - OWN0][0] == UNSEEN
        if ph == PEEK_OPP:
            return a != A_SKIP and self.hands[1 - p][a - OPP0][0] == UNSEEN
        return False

    def reveal_dist(self) -> list[tuple[int, float]]:
        return self._type_dist()

    def _type_dist(self) -> list[tuple[int, float]]:
        n = sum(self.pool)
        return [(t, c / n) for t, c in enumerate(self.pool) if c]

    # ------------------------------------------------------------ transitions
    def apply_chance(self, outcome) -> None:
        if self.phase == DEAL:
            # deal i: P0 slot 0, P0 slot 1, P1 slot 0, P1 slot 1 (each seen by its owner)
            q, slot = divmod(self.deal_i, 2)
            self._set_type(self.hands[q][slot], outcome)
            self.hands[q][slot][1 + q] = 1
            self.obs[q].append(f"h{outcome}")
            self.deal_i += 1
            if self.deal_i == 4:
                self.phase = START
                self.to_act = self.current
        elif self.phase == RACE:
            w = outcome
            opts = self.snap_opts
            self.snap_opts = None
            self._pub(f"W{w}")
            self._penalty(1 - w)
            self._start_snap(w, opts[w])
        else:
            raise RuntimeError("not a chance node")

    def apply(self, a: int, reveal: int | None = None) -> None:
        """Apply action `a` of player `to_act`; `reveal` is the sampled type when
        reveal_needed(a)."""
        p, o, ph = self.to_act, 1 - self.to_act, self.phase
        if ph == START:
            if a == A_CALL:
                self.caller = p
                self._pub(f"{p}C")
                self._end_turn()
            else:
                self._pub(f"{p}D")
                self.pool[reveal] -= 1
                self.deck_n -= 1
                self.drawn = reveal
                self.obs[p].append(f"d{reveal}")
                self.phase = DRAWN
        elif ph == DRAWN:
            d, self.drawn = self.drawn, None
            if a == A_DISCARD:
                self._pub(f"{p}X{d}")
                self._discard(d, discarder_saw=True, cont=self._ability_phase(d))
            else:
                i = a - OWN0
                old = self.hands[p][i]
                if old[0] == UNSEEN:
                    self._set_type(old, reveal)
                saw = bool(old[1 + p])
                new = [d, 0, 0]
                new[1 + p] = 1
                self.hands[p][i] = new
                self._pub(f"{p}R{i}:{old[0]}")
                self._discard(old[0], discarder_saw=saw, cont=_END_TURN)
        elif ph in (PEEK_OWN, PEEK_OPP):
            tag = "K" if ph == PEEK_OWN else "Q"
            if a == A_SKIP:
                self._pub(f"{p}{tag}-")
            else:
                hand = self.hands[p] if ph == PEEK_OWN else self.hands[o]
                slot = hand[a - OWN0] if ph == PEEK_OWN else hand[a - OPP0]
                if slot[0] == UNSEEN:
                    self._set_type(slot, reveal)
                slot[1 + p] = 1
                idx = a - OWN0 if ph == PEEK_OWN else a - OPP0
                self._pub(f"{p}{tag}{idx}")
                self.obs[p].append(f"={slot[0]}")
            self._after_ability()
        elif ph == SNAP_CHOOSE:
            if a < OPP0:
                self._apply_snap(p, p, a - OWN0)
            else:
                self._apply_snap(p, o, a - OPP0)
        elif ph == GIVE:
            i = a - OWN0
            c = self.hands[p].pop(i)
            self.hands[o].append(c)
            self._pub(f"G{p}{i}")
            self._continue()
        else:
            raise RuntimeError(f"cannot act in phase {PHASE_NAMES[ph]}")

    # ------------------------------------------------------------ internals
    def _pub(self, tok: str) -> None:
        self.obs[0].append(tok)
        self.obs[1].append(tok)

    def _set_type(self, slot: list, t: int) -> None:
        assert self.pool[t] > 0
        self.pool[t] -= 1
        slot[0] = t

    def _ability_phase(self, t: int) -> int:
        if t == SEVEN:
            return PEEK_OWN
        if self.final_turn:          # 9 is dead on the final turn
            return _END_TURN
        if t == NINE:
            return PEEK_OPP
        return _END_TURN

    def _discard(self, t: int, discarder_saw: bool, cont: int) -> None:
        self.top = t
        self.post_snap = True
        self._resolve_snap(t, discarder_saw, cont)

    def _after_ability(self) -> None:
        if self.post_snap:
            self.post_snap = False
            self._resolve_snap(self.top, discarder_saw=True, cont=_END_TURN)
        else:
            self._end_turn()

    def _snap_options(self, q: int, rank: int) -> list[tuple[int, int]]:
        if self.caller is not None and q == self.caller:
            return []
        out = []
        for owner in (0, 1):
            if self.caller is not None and owner == self.caller:
                continue
            for s, (t, k0, k1) in enumerate(self.hands[owner]):
                if (k1 if q else k0) and TYPE_RANK[t] == rank:
                    if owner == q and t in (BK, JK):
                        continue
                    out.append((owner, s))
        return out

    def _resolve_snap(self, t: int, discarder_saw: bool, cont: int) -> None:
        self.cont = cont
        rank = TYPE_RANK[t]
        opts = [self._snap_options(q, rank) for q in (0, 1)]
        able = [q for q in (0, 1) if opts[q]]
        if not able:
            self._continue()
            return
        self.post_snap = False
        if len(able) == 1:
            self._start_snap(able[0], opts[able[0]])
        elif discarder_saw:
            w = self.current
            self._penalty(1 - w)
            self._start_snap(w, opts[w])
        else:
            self.phase = RACE
            self.to_act = CHANCE
            self.snap_opts = opts

    def _start_snap(self, snapper: int, opts: list[tuple[int, int]]) -> None:
        if len(opts) == 1:
            self._apply_snap(snapper, *opts[0])
        else:
            self.snap_opts = opts
            self.phase = SNAP_CHOOSE
            self.to_act = snapper

    def _apply_snap(self, snapper: int, owner: int, s: int) -> None:
        c = self.hands[owner].pop(s)
        self.top = c[0]
        self.snap_opts = None
        self._pub(f"S{snapper}{owner}{s}:{c[0]}")
        if owner != snapper and self.hands[snapper]:
            self.phase = GIVE
            self.to_act = snapper
        else:
            self._continue()

    def _penalty(self, q: int) -> None:
        if self.deck_n > 0 and len(self.hands[q]) < MAX_SLOTS:
            self.deck_n -= 1
            self.hands[q].append([UNSEEN, 0, 0])
            self._pub(f"P{q}")

    def _continue(self) -> None:
        cont, self.cont = self.cont, _END_TURN
        p, o = self.current, 1 - self.current
        if cont == PEEK_OWN and not self.hands[p]:
            cont = _END_TURN
        if cont == PEEK_OPP and not self.hands[o]:
            cont = _END_TURN
        if cont == _END_TURN:
            self._end_turn()
        else:
            self.phase = cont
            self.to_act = p

    def _end_turn(self) -> None:
        self.post_snap = False
        if self.final_turn or self.deck_n == 0:
            self._finish()
            return
        if self.caller is not None:
            self.final_turn = True
        self.current = 1 - self.current
        self.to_act = self.current
        self.phase = START

    def _finish(self) -> None:
        self.phase = TERMINAL
        self.to_act = CHANCE
        known = [sum(TYPE_VALUE[c[0]] for c in h if c[0] != UNSEEN) for h in self.hands]
        unseen = [sum(1 for c in h if c[0] == UNSEEN) for h in self.hands]
        self.outcome = outcome_probs(known[0] - known[1], unseen[0], unseen[1],
                                     tuple(self.pool), len(self.hands[0]),
                                     len(self.hands[1]), self.caller)
        self.returns = self.outcome[0] - self.outcome[2]


def payoff(diff: int, n0: int, n1: int, caller) -> float:
    """P0's payoff given score0 - score1, hand sizes and caller (README winner rules)."""
    if diff != 0:
        return 1.0 if diff < 0 else -1.0
    if n0 != n1:
        return 1.0 if n0 > n1 else -1.0
    if caller is not None:
        return 1.0 if caller == 1 else -1.0
    return 0.0


def _multisets(pool: tuple, k: int):
    """All ways to draw k cards (as type counts) from `pool`, with probabilities."""
    n = sum(pool)
    total = comb(n, k)
    for draw in product(*(range(min(c, k) + 1) for c in pool)):
        if sum(draw) != k:
            continue
        w = 1
        for c, d in zip(pool, draw):
            w *= comb(c, d)
        yield draw, w / total


@lru_cache(maxsize=None)
def outcome_probs(known_diff: int, u0: int, u1: int, pool: tuple, n0: int, n1: int,
                  caller) -> tuple[float, float, float]:
    """(P0 wins, draw, P1 wins) when u0 / u1 cards in the hands are unseen by anyone
    and are a uniformly random draw from `pool` (the unseen cards)."""
    out = [0.0, 0.0, 0.0]
    for d0, p0 in _multisets(pool, u0):
        rest = tuple(c - d for c, d in zip(pool, d0))
        v0 = sum(d * TYPE_VALUE[t] for t, d in enumerate(d0))
        for d1, p1 in _multisets(rest, u1):
            v1 = sum(d * TYPE_VALUE[t] for t, d in enumerate(d1))
            r = payoff(known_diff + v0 - v1, n0, n1, caller)
            out[0 if r > 0 else 2 if r < 0 else 1] += p0 * p1
    return tuple(out)


def expected_payoff(known_diff: int, u0: int, u1: int, pool: tuple, n0: int, n1: int,
                    caller) -> float:
    """P0's expected payoff (+1 win, 0 draw, -1 loss)."""
    w, _, l = outcome_probs(known_diff, u0, u1, pool, n0, n1, caller)
    return w - l


# ---------------------------------------------------------------- text
LONG_NAMES = ["Joker", "Ace", "7", "9", "black King", "red King"]
_ARTICLE = ["a Joker", "an Ace", "a 7", "a 9", "the black King", "the red King"]


def card_text(t: int, article: bool = False) -> str:
    return _ARTICLE[t] if article else LONG_NAMES[t]


def describe_token(tok: str, me: int) -> str | None:
    """One observation token as an English sentence, from player `me`'s view.
    Slots are shown 1-based. Returns None for deal tokens."""
    def who(q):
        return "You" if int(q) == me else "Opponent"

    def verb(q, v):
        return v if int(q) == me else (v + "es" if v.endswith(("sh", "ch", "s")) else v + "s")

    def whose(q, subj):
        if int(q) == me:
            return "your own" if int(subj) == me else "your"
        return "their own" if int(subj) != me else "the opponent's"

    c = tok[0]
    if c == "h":
        return None
    if c == "d":
        return f"You drew {card_text(int(tok[1:]), True)}."
    if c == "=":
        return f"It is {card_text(int(tok[1:]), True)}."
    if c == "S":
        s, o, slot, t = tok[1], tok[2], int(tok[3]), int(tok.split(":")[1])
        return (f"{who(s)} {verb(s, 'snap')} {whose(o, s)} {card_text(t)} "
                f"(slot {slot + 1}) onto the pile.")
    if c == "W":
        return f"{who(tok[1])} {verb(tok[1], 'win')} the race to snap."
    if c == "P":
        return f"{who(tok[1])} {verb(tok[1], 'take')} a face-down penalty card."
    if c == "G":
        q = tok[1]
        return (f"{who(q)} {verb(q, 'give')} {'your' if int(q) == me else 'their'} "
                f"slot-{int(tok[2:]) + 1} card to {'the opponent' if int(q) == me else 'you'}.")
    q, a = tok[0], tok[1]
    if a == "D":
        return f"{who(q)} {verb(q, 'draw')} a card."
    if a == "C":
        return f"{who(q)} {verb(q, 'call')} CAMBIO!"
    if a == "X":
        return f"{who(q)} {verb(q, 'discard')} the drawn {card_text(int(tok[2:]))}."
    if a == "R":
        i, t = tok[2:].split(":")
        return (f"{who(q)} {verb(q, 'keep')} the drawn card in slot {int(i) + 1} and "
                f"{verb(q, 'discard')} the {card_text(int(t))} that was there.")
    if a in "KQ":
        if tok[2] == "-":
            return f"{who(q)} {verb(q, 'skip')} the peek."
        tgt = ("your own" if int(q) == me else "their own") if a == "K" else \
              ("the opponent's" if int(q) == me else "your")
        return f"{who(q)} {verb(q, 'peek')} at {tgt} slot-{int(tok[2:]) + 1} card."
    raise ValueError(tok)


def describe_key(key: str) -> str:
    """An infoset key in English (from the chooser's point of view)."""
    me = int(key[0])
    toks = key[2:].split()
    seen = [card_text(int(t[1:])) for t in toks if t.startswith("h")]
    parts = [f"You looked at {' and '.join(seen)}."] if seen else []
    parts += [s for s in (describe_token(t, me) for t in toks) if s]
    return " ".join(parts)
