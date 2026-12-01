"""Baseline policies.

A policy is any callable `policy(game, player) -> action` that returns a legal
action for `player` (== game.to_act). Policies receive the full game object for
convenience but MUST only use information player p could know:
`game.known[p]`, public state (hand sizes, discards, deck size, phase, caller)
and the helpers `game.unseen_mean(p)` / `game.estimated_total(p, owner)`.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import engine as E
from .engine import CARD_TYPE, CARD_VALUE, CambioGame


class RandomPolicy:
    """Uniform over legal actions."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def __call__(self, game: CambioGame, p: int) -> int:
        return self.rng.choice(game.legal_actions())

    def __repr__(self) -> str:
        return "RandomPolicy()"


@dataclass
class HeuristicPolicy:
    """Parametrised threshold strategy (the 'pure strategies' of the meta-game).

    call_threshold : call Cambio when my estimated total <= this ...
    call_margin    : ... and my estimate is at least this much below the
                     opponent's estimated total.
    replace_unknown_below : replace an unknown own card with the drawn card
                     only if the drawn value is below this (and below the
                     unseen mean).
    use_abilities  : if False, abilities are always skipped (useful ablation).
    """
    call_threshold: float = 8.0
    call_margin: float = 3.0
    replace_unknown_below: float = 5.0
    use_abilities: bool = True

    def __call__(self, game: CambioGame, p: int) -> int:
        ph = game.phase
        o = 1 - p
        mu = game.unseen_mean(p)
        known = game.known[p]
        mask = game.legal_mask()

        def val(c: int) -> float:        # p's estimate of card c
            return float(CARD_VALUE[c]) if c in known else mu

        if ph == E.START:
            if mask[E.A_CALL]:
                me = game.estimated_total(p, p, mu)
                them = game.estimated_total(p, o, mu)
                if me <= self.call_threshold and me <= them - self.call_margin:
                    return E.A_CALL
            return E.A_DRAW

        if ph == E.DRAWN:
            d = float(CARD_VALUE[game.drawn])
            best_gain, best_slot = 0.0, None
            for i, c in enumerate(game.hands[p]):
                if c in known:
                    gain = CARD_VALUE[c] - d
                elif d < self.replace_unknown_below:
                    gain = mu - d
                else:
                    continue
                if gain > best_gain:
                    best_gain, best_slot = gain, i
            if best_slot is not None:
                return E.own(best_slot)
            return E.A_DISCARD

        if not self.use_abilities and mask[E.A_SKIP]:
            return E.A_SKIP

        if ph == E.PEEK_OWN:
            for i, c in enumerate(game.hands[p]):
                if c not in known:
                    return E.own(i)
            return E.A_SKIP

        if ph == E.PEEK_OPP:
            for j, c in enumerate(game.hands[o]):
                if c not in known:
                    return E.opp(j)
            return E.A_SKIP

        if ph == E.SWAP_HANDS:
            me = game.estimated_total(p, p, mu)
            them = game.estimated_total(p, o, mu)
            return E.A_USE if them < me - 1.0 else E.A_SKIP

        if ph == E.JACK_OWN:
            # give away my worst card if it is worse than an average card
            i = int(np.argmax([val(c) for c in game.hands[p]]))
            worst = val(game.hands[p][i])
            best_opp = min(val(c) for c in game.hands[o])
            return E.own(i) if worst > best_opp + 0.5 else E.A_SKIP

        if ph == E.JACK_OPP:
            j = int(np.argmin([val(c) for c in game.hands[o]]))
            return E.opp(j)

        if ph == E.QUEEN_LOOK:
            for j, c in enumerate(game.hands[o]):
                if c not in known:
                    return E.opp(j)
            j = int(np.argmin([val(c) for c in game.hands[o]]))
            return E.opp(j)

        if ph == E.QUEEN_SWAP:
            if not game.hands[p]:            # own hand emptied by a snap: only SKIP
                return E.A_SKIP
            q = float(CARD_VALUE[game.hands[o][game.pending_opp]])
            i = int(np.argmax([val(c) for c in game.hands[p]]))
            return E.own(i) if q < val(game.hands[p][i]) - 0.5 else E.A_SKIP

        if ph == E.SNAP_CHOOSE:
            # change in (my total - opp total) for each option; pick the smallest
            give_val = max((val(c) for c in game.hands[p]), default=0.0)
            best, best_a = None, None
            for owner, slot in game.snap_options:
                v = float(CARD_VALUE[game.hands[owner][slot]])
                if owner == p:
                    delta, a = -v, E.own(slot)
                else:
                    delta, a = v - 2 * give_val, E.opp(slot)
                if best is None or delta < best:
                    best, best_a = delta, a
            return best_a

        if ph == E.GIVE:
            i = int(np.argmax([val(c) for c in game.hands[p]]))
            return E.own(i)

        raise RuntimeError(f"unhandled phase {E.PHASE_NAMES[ph]}")


class SB3Policy:
    """Wrap a trained (Maskable)PPO model as a policy(game, p)."""

    def __init__(self, model, deterministic: bool = False):
        self.model = model
        self.deterministic = deterministic

    def __call__(self, game: CambioGame, p: int) -> int:
        from .obs import encode
        obs = encode(game, p)
        mask = game.legal_mask()
        try:
            a, _ = self.model.predict(obs, action_masks=mask,
                                      deterministic=self.deterministic)
        except TypeError:                  # plain SB3 model without masking
            a, _ = self.model.predict(obs, deterministic=self.deterministic)
        a = int(a)
        if not mask[a]:
            raise ValueError("model chose an illegal action; use MaskablePPO")
        return a
