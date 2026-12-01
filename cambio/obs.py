"""Observation encoding: what player p can see, as a flat float32 vector.

Only information available to p is used (their knowledge set, public
discards, public counts), so an agent trained on this cannot cheat.

Layout (OBS_DIM = 523):
  own hand   MAX_SLOTS x [present, known_by_me, known_by_opp, type one-hot(15)]
  opp hand   MAX_SLOTS x [present, known_by_me, known_by_opp, type one-hot(15)]
  drawn card type one-hot (15)          (only when p holds a drawn card)
  pending own slot one-hot (MAX_SLOTS)  (Jack: own slot chosen)
  pending opp slot one-hot (MAX_SLOTS)  (Queen: opp slot looked at)
  phase one-hot (N_PHASES)
  discard counts per type / 4 (15)
  top-of-discard type one-hot (15)
  scalars (8): deck_size/54, turn/60, cambio_called, i_am_caller, final_turn,
               own_hand_size/MAX_SLOTS, opp_hand_size/MAX_SLOTS,
               unseen_mean/10
  estimates (2): my estimated total/30, opp estimated total/30

History block (encode_hist only; appended AFTER the layout above, so
encode_hist(g, p)[:OBS_DIM] == encode(g, p) and old models are unaffected).
OBS_DIM_HIST = OBS_DIM + 2 * MAX_SLOTS * HIST_DIM, own slots then opp slots,
each HIST_DIM = 8 features of the card's most recent public move (engine
taken_by / sent_by / kept_over / moved_turn), relative to the observer p:
  [taken_by_me, taken_by_opp, sent_by_me, sent_by_opp,
   kept_from_draw, replaced_value/10, keeper_had_seen_replaced, age]
  age = min((turn - moved_turn) / 20, 1). Zeros for empty slots.
E.g. "opp kept a drawn card over a known 9, two turns ago" is the
behavioural signal a human uses to guess that the card is low.
"""
from __future__ import annotations

import numpy as np

from .engine import (CARD_TYPE, CARD_VALUE, MAX_SLOTS, N_CARDS, N_PHASES, N_TYPES, NO_KEEP,
                     CambioGame)

_CT = [int(t) for t in CARD_TYPE]      # plain ints: faster indexing in loops

SLOT_DIM = 3 + N_TYPES
OBS_DIM = (2 * MAX_SLOTS * SLOT_DIM + N_TYPES + 2 * MAX_SLOTS + N_PHASES
           + N_TYPES + N_TYPES + 8 + 2)
HIST_DIM = 8
OBS_DIM_HIST = OBS_DIM + 2 * MAX_SLOTS * HIST_DIM


def encode(game: CambioGame, p: int) -> np.ndarray:
    o = 1 - p
    x = np.zeros(OBS_DIM, dtype=np.float32)
    k_me, k_opp = game.known[p], game.known[o]

    mu = game.unseen_mean(p)

    pos = 0
    for owner in (p, o):
        for slot in range(MAX_SLOTS):
            base = pos + slot * SLOT_DIM
            if slot < len(game.hands[owner]):
                c = game.hands[owner][slot]
                x[base] = 1.0
                if c in k_me:
                    x[base + 1] = 1.0
                    x[base + 3 + _CT[c]] = 1.0
                if c in k_opp:
                    x[base + 2] = 1.0
        pos += MAX_SLOTS * SLOT_DIM

    if game.drawn is not None and game.current == p:
        x[pos + CARD_TYPE[game.drawn]] = 1.0
    pos += N_TYPES

    if game.current == p and game.pending_own is not None:
        x[pos + game.pending_own] = 1.0
    pos += MAX_SLOTS
    if game.current == p and game.pending_opp is not None:
        x[pos + game.pending_opp] = 1.0
    pos += MAX_SLOTS

    x[pos + game.phase] = 1.0
    pos += N_PHASES

    for c in game.discard:
        x[pos + _CT[c]] += 0.25
    pos += N_TYPES

    if game.discard:
        x[pos + CARD_TYPE[game.discard[-1]]] = 1.0
    pos += N_TYPES

    x[pos + 0] = len(game.deck) / N_CARDS
    x[pos + 1] = min(game.turn / 60.0, 1.0)
    x[pos + 2] = float(game.caller is not None)
    x[pos + 3] = float(game.caller == p)
    x[pos + 4] = float(game.final_turn)
    x[pos + 5] = len(game.hands[p]) / MAX_SLOTS
    x[pos + 6] = len(game.hands[o]) / MAX_SLOTS
    x[pos + 7] = mu / 10.0
    pos += 8

    x[pos + 0] = game.estimated_total(p, p, mu) / 30.0
    x[pos + 1] = game.estimated_total(p, o, mu) / 30.0
    pos += 2
    assert pos == OBS_DIM
    return x


def encode_hist(game: CambioGame, p: int) -> np.ndarray:
    """encode(game, p) followed by the per-slot history block (OBS_DIM_HIST)."""
    x = np.zeros(OBS_DIM_HIST, dtype=np.float32)
    x[:OBS_DIM] = encode(game, p)
    o = 1 - p
    tb, sb, ko, kos, mt = (game.taken_by, game.sent_by, game.kept_over,
                           game.kept_over_seen, game.moved_turn)
    turn = game.turn
    pos = OBS_DIM
    for owner in (p, o):
        for slot, c in enumerate(game.hands[owner]):
            b = pos + slot * HIST_DIM
            t, s = tb[c], sb[c]
            if t >= 0:
                x[b + (0 if t == p else 1)] = 1.0
            if s >= 0:
                x[b + (2 if s == p else 3)] = 1.0
            if ko[c] != NO_KEEP:
                x[b + 4] = 1.0
                x[b + 5] = ko[c] / 10.0
                x[b + 6] = kos[c]
            x[b + 7] = min((turn - mt[c]) / 20.0, 1.0)
        pos += MAX_SLOTS * HIST_DIM
    return x


def encoder(hist: bool):
    return encode_hist if hist else encode
