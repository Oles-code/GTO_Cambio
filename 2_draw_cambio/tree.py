"""Build the complete 2-draw Cambio game tree as flat numpy arrays."""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from game import State

TERM, CHANCE_NODE, P0_NODE, P1_NODE = 0, 1, 2, 3


@dataclass
class Tree:
    # nodes (preorder ids; root = 0)
    kind: np.ndarray          # TERM / CHANCE_NODE / P0_NODE / P1_NODE
    depth: np.ndarray
    iset: np.ndarray          # infoset id at decision nodes, else -1
    util: np.ndarray          # P0 expected payoff at terminals
    p_win0: np.ndarray        # P(P0 wins) at terminals
    p_draw: np.ndarray        # P(draw) at terminals
    # edges (parent -> child)
    e_par: np.ndarray
    e_child: np.ndarray
    e_prob: np.ndarray        # chance probability (chance edges), else 0
    e_slot: np.ndarray        # global infoset-action index (decision edges), else -1
    # infosets
    i_player: np.ndarray
    i_start: np.ndarray       # first action slot of the infoset
    i_n: np.ndarray           # number of actions
    i_depth: np.ndarray       # number of earlier own decisions (perfect recall depth)
    i_rep: np.ndarray         # one node of the infoset
    i_keys: list              # observation-history key
    i_actions: list           # legal action codes
    n_slots: int

    @property
    def n_nodes(self) -> int:
        return len(self.kind)


def build_tree(root: State | None = None, verbose: bool = False) -> Tree:
    sys.setrecursionlimit(10000)
    kind, depth, iset, util, pwin, pdraw = [], [], [], [], [], []
    e_par, e_child, e_prob, e_slot = [], [], [], []
    key_to_id: dict[str, int] = {}
    i_player, i_start, i_n, i_depth, i_rep, i_keys, i_actions = [], [], [], [], [], [], []
    n_slots = 0

    def new_node(k: int, d: int, I: int = -1, out=(0.0, 0.0, 0.0)) -> int:
        kind.append(k)
        depth.append(d)
        iset.append(I)
        util.append(out[0] - out[2])
        pwin.append(out[0])
        pdraw.append(out[1])
        return len(kind) - 1

    def add_edges(par: int, children: list[tuple[int, float, int]]) -> None:
        for ch, pr, sl in children:
            e_par.append(par)
            e_child.append(ch)
            e_prob.append(pr)
            e_slot.append(sl)

    def build(s: State, d: int, own_depth: tuple[int, int]) -> int:
        nonlocal n_slots
        if s.is_terminal:
            return new_node(TERM, d, out=s.outcome)
        if s.is_chance:
            nid = new_node(CHANCE_NODE, d)
            kids = []
            for out, pr in s.chance_outcomes():
                c = s.copy()
                c.apply_chance(out)
                kids.append((build(c, d + 1, own_depth), pr, -1))
            add_edges(nid, kids)
            return nid

        p = s.to_act
        key = s.infoset_key()
        acts = s.legal_actions()
        I = key_to_id.get(key)
        if I is None:
            I = len(i_player)
            key_to_id[key] = I
            i_player.append(p)
            i_start.append(n_slots)
            i_n.append(len(acts))
            i_depth.append(own_depth[p])
            i_keys.append(key)
            i_actions.append(acts)
            n_slots += len(acts)
            i_rep.append(len(kind))
        else:
            assert i_actions[I] == acts, f"inconsistent actions at {key}"
            assert i_depth[I] == own_depth[p], f"imperfect recall at {key}"
        nid = new_node(P0_NODE if p == 0 else P1_NODE, d, I)
        nd = (own_depth[0] + (p == 0), own_depth[1] + (p == 1))
        kids = []
        for ai, a in enumerate(acts):
            if s.reveal_needed(a):
                # chance node: type of the card being looked at
                cid = new_node(CHANCE_NODE, d + 1)
                sub = []
                for t, pr in s.reveal_dist():
                    c = s.copy()
                    c.apply(a, reveal=t)
                    sub.append((build(c, d + 2, nd), pr, -1))
                add_edges(cid, sub)
            else:
                c = s.copy()
                c.apply(a)
                cid = build(c, d + 1, nd)
            kids.append((cid, 0.0, i_start[I] + ai))
        add_edges(nid, kids)
        return nid

    build(root if root is not None else State(), 0, (0, 0))
    t = Tree(
        kind=np.array(kind, np.int8), depth=np.array(depth, np.int32),
        iset=np.array(iset, np.int64), util=np.array(util, np.float64),
        p_win0=np.array(pwin, np.float64), p_draw=np.array(pdraw, np.float64),
        e_par=np.array(e_par, np.int64), e_child=np.array(e_child, np.int64),
        e_prob=np.array(e_prob, np.float64), e_slot=np.array(e_slot, np.int64),
        i_player=np.array(i_player, np.int8), i_start=np.array(i_start, np.int64),
        i_n=np.array(i_n, np.int64), i_depth=np.array(i_depth, np.int32),
        i_rep=np.array(i_rep, np.int64), i_keys=i_keys, i_actions=i_actions,
        n_slots=n_slots)
    if verbose:
        print(f"nodes {t.n_nodes:,}  terminals {(t.kind == TERM).sum():,}  "
              f"infosets {len(i_player):,} (P0 {(t.i_player == 0).sum():,}, "
              f"P1 {(t.i_player == 1).sum():,})  action slots {n_slots:,}  "
              f"max depth {t.depth.max()}")
    return t
