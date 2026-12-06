"""Dependency-free Cambio agent: a mixture of permutation-equivariant policy
networks (forward pass in pure Python, standard library only).

Weights file (written by claude_MLP_agent/rl/package_game.py):  b"CAMBIOW1" + uint32 header length
+ JSON header + zlib-compressed little-endian float32 data. The header lists the
member names, mixture weights and, per tensor, (member, name, shape, offset).

One member network is sampled at the start of each game and plays the whole
game, sampling actions from its policy (a mixed strategy over the population).
The features are computed directly from the game exactly as cambio/obs.py +
claude_MLP_agent/rl/equivariant.py do; tests/test_play_ui.py checks the probabilities against the
trained models.
"""
from __future__ import annotations

import json
import math
import random
import struct
import sys
import zlib
from array import array
from operator import mul
from typing import Optional

from cambio.engine import CARD_TYPE, MAX_SLOTS, N_ACTIONS, N_CARDS, N_TYPES, OPP0, OWN0, TYPE_VALUE

MAGIC = b"CAMBIOW1"


def save_weights(path: str, members: list[dict], names: list[str], weights: list[float],
                 description: str = "") -> None:
    """members: list of {tensor_name: numpy array}. (Build-time helper, needs numpy.)"""
    import numpy as np
    tensors, chunks, off = [], [], 0
    for i, sd in enumerate(members):
        for k, v in sd.items():
            a = np.ascontiguousarray(v, dtype="<f4")
            tensors.append(dict(member=i, name=k, shape=list(a.shape), offset=off))
            chunks.append(a.tobytes()); off += a.size
    header = json.dumps(dict(names=names, weights=weights, description=description,
                             tensors=tensors)).encode()
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(header)) + header)
        f.write(zlib.compress(b"".join(chunks), 9))


def load_weights(path: str):
    raw = open(path, "rb").read()
    if raw[:8] != MAGIC:
        raise ValueError("not a Cambio agent weights file")
    n = struct.unpack("<I", raw[8:12])[0]
    header = json.loads(raw[12:12 + n])
    data = array("f")
    data.frombytes(zlib.decompress(raw[12 + n:]))
    if sys.byteorder != "little":
        data.byteswap()
    members = [dict() for _ in header["names"]]
    for t in header["tensors"]:
        size = math.prod(t["shape"])
        flat = data[t["offset"]:t["offset"] + size].tolist()
        if len(t["shape"]) == 2:
            r, c = t["shape"]
            members[t["member"]][t["name"]] = [flat[i * c:(i + 1) * c] for i in range(r)]
        else:
            members[t["member"]][t["name"]] = flat
    return header, members


def _linear(x, W, b, relu=True):
    """y = W x + b with W as a list of rows."""
    if relu:
        return [max(0.0, sum(map(mul, x, row)) + bi) for row, bi in zip(W, b)]
    return [sum(map(mul, x, row)) + bi for row, bi in zip(W, b)]


SLOT_IN = 3 + N_TYPES + 3      # claude_MLP_agent/rl/equivariant.py SLOT_IN
HIST_DIM = 8                   # cambio/obs.py HIST_DIM (per-slot public move history)
NO_KEEP = -100                 # cambio/engine.py NO_KEEP


class EquivNet:
    def __init__(self, P: dict):
        self.P = P
        self.d = len(P["phi.2.bias"])
        # history-aware networks (trained with --hist true) have a wider slot input
        self.hist = len(P["phi.0.weight"][0]) == SLOT_IN + HIST_DIM
        for k in ("psi_own", "psi_opp"):        # split first layer into slot / context parts
            W = P[f"{k}.0.0.weight"]
            P[f"{k}.Ws"] = [row[:self.d] for row in W]
            P[f"{k}.Wc"] = [row[self.d:] for row in W]

    def logits(self, g, p: int) -> list[float]:
        P, o, d = self.P, 1 - p, self.d
        k_me, k_opp = g.known[p], g.known[o]
        mu = g.unseen_mean(p)
        mine = g.current == p
        # ---- per-slot features: present, known_me, known_opp, type one-hot, pending, est, side
        emb = {0: [], 1: []}
        idx = {0: [], 1: []}
        for side, owner in ((0, p), (1, o)):
            pend = (g.pending_own if side == 0 else g.pending_opp) if mine else None
            for slot, c in enumerate(g.hands[owner]):
                f = [0.0] * (3 + N_TYPES + 3)
                f[0] = 1.0
                kn = c in k_me
                t = CARD_TYPE[c]
                if kn:
                    f[1] = 1.0
                    f[3 + t] = 1.0
                if c in k_opp:
                    f[2] = 1.0
                f[18] = 1.0 if pend == slot else 0.0
                f[19] = TYPE_VALUE[t] / 10.0 if kn else mu / 10.0
                f[20] = float(side)
                if self.hist:
                    f += self._hist(g, p, c)
                h = _linear(f, P["phi.0.weight"], P["phi.0.bias"])
                emb[side].append(_linear(h, P["phi.2.weight"], P["phi.2.bias"]))
                idx[side].append(slot)
        # ---- global features: drawn, phase, discard counts, top, scalars, estimates
        glob = [0.0] * N_TYPES
        if g.drawn is not None and mine:
            glob[CARD_TYPE[g.drawn]] = 1.0
        ph = [0.0] * 12; ph[g.phase] = 1.0
        disc = [0.0] * N_TYPES
        for c in g.discard:
            disc[CARD_TYPE[c]] += 0.25
        top = [0.0] * N_TYPES
        if g.discard:
            top[CARD_TYPE[g.discard[-1]]] = 1.0
        scal = [len(g.deck) / N_CARDS, min(g.turn / 60.0, 1.0), float(g.caller is not None),
                float(g.caller == p), float(g.final_turn), len(g.hands[p]) / MAX_SLOTS,
                len(g.hands[o]) / MAX_SLOTS, mu / 10.0,
                g.estimated_total(p, p, mu) / 30.0, g.estimated_total(p, o, mu) / 30.0]

        def pool(E_):
            if not E_:
                return [0.0] * (2 * d)
            n = len(E_)
            return [sum(col) / n for col in zip(*E_)] + [max(col) for col in zip(*E_)]
        x = glob + ph + disc + top + scal + pool(emb[0]) + pool(emb[1])
        c = _linear(x, P["ctx.0.weight"], P["ctx.0.bias"])
        c = _linear(c, P["ctx.2.weight"], P["ctx.2.bias"])
        out = [0.0] * N_ACTIONS
        out[:OWN0] = _linear(c, P["global_head.weight"], P["global_head.bias"], relu=False)
        for side, key, base in ((0, "psi_own", OWN0), (1, "psi_opp", OPP0)):
            if not emb[side]:
                continue
            cpart = _linear(c, P[f"{key}.Wc"], P[f"{key}.0.0.bias"], relu=False)
            w2, b2 = P[f"{key}.1.weight"][0], P[f"{key}.1.bias"][0]
            for e, slot in zip(emb[side], idx[side]):
                hh = [max(0.0, sum(map(mul, e, row)) + cb) for row, cb in zip(P[f"{key}.Ws"], cpart)]
                out[base + slot] = sum(map(mul, hh, w2)) + b2
        return out

    @staticmethod
    def _hist(g, p: int, c: int) -> list[float]:
        """cambio/obs.py encode_hist features of card c, seen by p."""
        h = [0.0] * HIST_DIM
        t, s = g.taken_by[c], g.sent_by[c]
        if t >= 0:
            h[0 if t == p else 1] = 1.0
        if s >= 0:
            h[2 if s == p else 3] = 1.0
        if g.kept_over[c] != NO_KEEP:
            h[4] = 1.0
            h[5] = g.kept_over[c] / 10.0
            h[6] = float(g.kept_over_seen[c])
        h[7] = min((g.turn - g.moved_turn[c]) / 20.0, 1.0)
        return h

    def probs(self, g, p: int) -> list[float]:
        mask = g.legal_mask()
        z = self.logits(g, p)
        zmax = max(v for v, ok in zip(z, mask) if ok)
        e = [math.exp(v - zmax) if ok else 0.0 for v, ok in zip(z, mask)]
        s = sum(e)
        return [v / s for v in e]


class Agent:
    """Mixed strategy over member networks; callable as policy(game, player)."""

    def __init__(self, path: str, seed: Optional[int] = None):
        header, members = load_weights(path)
        self.names = header["names"]
        w = header["weights"]
        self.weights = [x / sum(w) for x in w]
        self.description = header.get("description", "")
        self.nets = [EquivNet(m) for m in members]
        self.rng = random.Random(seed)
        self.current = 0
        self._game_rng = None          # rng object of the current game (strong ref, see __call__)

    @property
    def current_name(self) -> str:
        return self.names[self.current]

    def new_game(self, game=None) -> None:
        self.current = self.rng.choices(range(len(self.nets)), weights=self.weights)[0]
        if game is not None:
            self._game_rng = game.rng

    def probs(self, game, p: int) -> list[float]:
        return self.nets[self.current].probs(game, p)

    def __call__(self, game, p: int) -> int:
        # A new game has a new rng object; holding a reference to the old one
        # guarantees the new one cannot reuse its address (unlike comparing ids).
        if game.rng is not self._game_rng:
            self.new_game(game)
        pr = self.probs(game, p)
        return self.rng.choices(range(len(pr)), weights=pr)[0]
