"""Full-tree CFR+ (alternating updates, linear averaging) and exact
best-response / exploitability, vectorised over the flat tree with numpy."""
from __future__ import annotations

import time

import numpy as np

from tree import CHANCE_NODE, P0_NODE, P1_NODE, TERM, Tree


class Solver:
    def __init__(self, t: Tree):
        self.t = t
        self.N, self.S = t.n_nodes, t.n_slots
        par_kind = t.kind[t.e_par]
        self.e_owner = np.where(par_kind == P0_NODE, 0,
                                np.where(par_kind == P1_NODE, 1, 2)).astype(np.int8)
        self.e_is_chance = self.e_owner == 2
        # slot -> infoset, slot -> player
        self.slot_iset = np.repeat(np.arange(len(t.i_n)), t.i_n)
        self.slot_player = t.i_player[self.slot_iset]
        # edges grouped by parent depth
        pd = t.depth[t.e_par]
        order = np.argsort(pd, kind="stable")
        bounds = np.searchsorted(pd[order], np.arange(pd.max() + 2))
        self.levels = []
        for d in range(pd.max() + 1):
            e = order[bounds[d]:bounds[d + 1]]
            par = t.e_par[e]
            uniq, inv = np.unique(par, return_inverse=True)
            self.levels.append(dict(
                e=e, par=par, child=t.e_child[e], owner=self.e_owner[e],
                slot=t.e_slot[e], prob=t.e_prob[e], chance=self.e_is_chance[e],
                uniq=uniq, inv=inv))
        self.dec_edges = [np.flatnonzero(self.e_owner == i) for i in (0, 1)]
        self.term = np.flatnonzero(t.kind == TERM)
        self.regret = np.zeros(self.S)
        self.avg_acc = np.zeros(self.S)
        self.iters = 0

    # ---------------------------------------------------------------- strategies
    def _normalise(self, x: np.ndarray) -> np.ndarray:
        t = self.t
        tot = np.add.reduceat(x, t.i_start)
        tot_s = tot[self.slot_iset]
        uni = 1.0 / t.i_n[self.slot_iset]
        safe = np.where(tot_s > 0, tot_s, 1.0)
        return np.where(tot_s > 0, x / safe, uni)

    def current_strategy(self) -> np.ndarray:
        return self._normalise(np.maximum(self.regret, 0.0))

    def average_strategy(self) -> np.ndarray:
        return self._normalise(self.avg_acc)

    # ---------------------------------------------------------------- passes
    def _edge_weights(self, lv: dict, sigma: np.ndarray) -> np.ndarray:
        return np.where(lv["chance"], lv["prob"], sigma[np.maximum(lv["slot"], 0)])

    def reaches(self, sigma: np.ndarray) -> np.ndarray:
        """reach[k] for k = P0, P1, chance (3 x N)."""
        r = np.ones((3, self.N))
        for lv in self.levels:
            w = self._edge_weights(lv, sigma)
            for k in range(3):
                f = np.where(lv["owner"] == k, w, 1.0)
                r[k, lv["child"]] = r[k, lv["par"]] * f
        return r

    def values(self, sigma: np.ndarray, util: np.ndarray | None = None) -> np.ndarray:
        """Expected P0 payoff at every node under profile `sigma` (or the expectation
        of another terminal quantity `util`, e.g. tree.p_win0)."""
        v = np.zeros(self.N)
        u = self.t.util if util is None else util
        v[self.term] = u[self.term]
        for lv in reversed(self.levels):
            w = self._edge_weights(lv, sigma)
            v[lv["uniq"]] = np.bincount(lv["inv"], w * v[lv["child"]], minlength=len(lv["uniq"]))
        return v

    # ---------------------------------------------------------------- CFR+
    def iterate(self, n: int, log_every: int = 0, exploit_every: int = 0) -> list:
        hist = []
        t0 = time.time()
        for _ in range(n):
            self.iters += 1
            T = self.iters
            for i in (0, 1):
                sigma = self.current_strategy()
                r = self.reaches(sigma)
                v = self.values(sigma)
                sgn = 1.0 if i == 0 else -1.0
                e = self.dec_edges[i]
                par, ch = self.t.e_par[e], self.t.e_child[e]
                opp_reach = r[1 - i, par] * r[2, par]
                inst = np.bincount(self.t.e_slot[e], opp_reach * sgn * (v[ch] - v[par]),
                                   minlength=self.S)
                mine = self.slot_player == i
                self.regret[mine] = np.maximum(self.regret[mine] + inst[mine], 0.0)
                # linear averaging, weighted by own reach probability
                own = r[i, self.t.i_rep[self.slot_iset[mine]]]
                self.avg_acc[mine] += T * own * sigma[mine]
            if log_every and T % log_every == 0:
                msg = f"iter {T:5d}  {time.time() - t0:7.1f}s"
                if exploit_every and T % exploit_every == 0:
                    ex = self.exploitability(self.average_strategy())
                    msg += (f"  value {ex['value']:+.5f}  exploitability {ex['exploitability']:.2e}")
                    hist.append((T, ex["value"], ex["exploitability"]))
                print(msg, flush=True)
        return hist

    # ---------------------------------------------------------------- best response
    def best_response(self, sigma: np.ndarray, i: int) -> tuple[float, np.ndarray]:
        """Exact best response of player i to `sigma`. Returns (value for player i,
        pure BR strategy over slots of player i (others copied from sigma))."""
        t = self.t
        r = self.reaches(sigma)
        opp_reach = r[1 - i] * r[2]
        sgn = 1.0 if i == 0 else -1.0
        br = sigma.copy()
        mine_isets = np.flatnonzero(t.i_player == i)
        e = self.dec_edges[i]
        # decide infosets deepest-own-decision first; deeper choices are fixed by then
        for d in range(t.i_depth[mine_isets].max(), -1, -1):
            v = self.values(br)
            score = np.bincount(t.e_slot[e], opp_reach[t.e_par[e]] * sgn * v[t.e_child[e]],
                                minlength=self.S)
            for I in mine_isets[t.i_depth[mine_isets] == d]:
                s0, n = t.i_start[I], t.i_n[I]
                sc = score[s0:s0 + n]
                # among (numerically) tied best actions, keep the one sigma likes most
                tied = sc >= sc.max() - 1e-12
                k = int(np.argmax(np.where(tied, sigma[s0:s0 + n] + 1.0, 0.0)))
                br[s0:s0 + n] = 0.0
                br[s0 + k] = 1.0
        v = self.values(br)
        return sgn * v[0], br

    def exploitability(self, sigma: np.ndarray) -> dict:
        v = self.values(sigma)[0]
        b0, s0 = self.best_response(sigma, 0)
        b1, s1 = self.best_response(sigma, 1)
        return dict(value=v, br0=b0, br1=b1, br_sigma=(s0, s1),
                    exploitability=(b0 + b1) / 2.0)   # = (NashConv)/2, 0 at equilibrium

    def hint_table(self, sigma: np.ndarray, br_sigma) -> np.ndarray:
        """(S x 3) array: for every infoset-action, the chooser's probability of
        (win, draw, loss) if they take that action and then play perfectly against
        an opponent who plays `sigma`. The chooser's belief over the hidden state is
        the posterior given the opponent playing `sigma`. NaN where the opponent's
        strategy never leads to the infoset."""
        t = self.t
        r = self.reaches(sigma)
        out = np.full((self.S, 3), np.nan)
        for i in (0, 1):
            win0 = self.values(br_sigma[i], t.p_win0)
            draw = self.values(br_sigma[i], t.p_draw)
            mine = win0 if i == 0 else 1.0 - win0 - draw
            e = self.dec_edges[i]
            par, ch, sl = t.e_par[e], t.e_child[e], t.e_slot[e]
            w = r[1 - i, par] * r[2, par]
            tot = np.bincount(sl, w, minlength=self.S)
            pw = np.bincount(sl, w * mine[ch], minlength=self.S)
            pd = np.bincount(sl, w * draw[ch], minlength=self.S)
            m = (self.slot_player == i) & (tot > 0)
            out[m, 0] = pw[m] / tot[m]
            out[m, 1] = pd[m] / tot[m]
            out[m, 2] = 1.0 - out[m, 0] - out[m, 1]
        return out
