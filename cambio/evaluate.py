"""Head-to-head evaluation, meta-game payoff matrices and the max-min LP."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from .engine import CambioGame

Policy = Callable[[CambioGame, int], int]


def play_game(p0: Policy, p1: Policy, seed: int, game: Optional[CambioGame] = None) -> CambioGame:
    """Play one game (seat 0 moves first). Returns the finished game."""
    g = game if game is not None else CambioGame()
    g.reset(seed=seed, first_player=0)
    pols = (p0, p1)
    while not g.is_terminal:
        g.step(pols[g.to_act](g, g.to_act))
    return g


@dataclass
class MatchResult:
    mean: float        # A's average payoff in [-1, 1]  (= P(win) - P(loss))
    stderr: float
    wins: int
    draws: int
    losses: int
    n_games: int

    def __str__(self) -> str:
        return (f"{self.mean:+.4f} ± {self.stderr:.4f}  "
                f"(W/D/L {self.wins}/{self.draws}/{self.losses} of {self.n_games})")


def play_match(a: Policy, b: Policy, n_deals: int, seed: int = 0) -> MatchResult:
    """A vs B over n_deals deals, each played twice with seats swapped on the
    same shuffle (common random numbers), so 2*n_deals games in total.

    The stderr is computed over deals (pairs), which is the correct unit since
    the two games of a pair share the deck."""
    g = CambioGame()
    pair_scores = np.empty(n_deals)
    w = d = l = 0
    for k in range(n_deals):
        s = seed * 1_000_003 + k
        r1 = play_game(a, b, s, g).returns()[0]      # A in seat 0
        r2 = play_game(b, a, s, g).returns()[1]      # A in seat 1
        pair_scores[k] = (r1 + r2) / 2
        for r in (r1, r2):
            if r > 0:
                w += 1
            elif r < 0:
                l += 1
            else:
                d += 1
    se = pair_scores.std(ddof=1) / np.sqrt(n_deals) if n_deals > 1 else float("nan")
    return MatchResult(float(pair_scores.mean()), float(se), w, d, l, 2 * n_deals)


def payoff_matrix(policies: Sequence[Policy], n_deals: int, seed: int = 0,
                  verbose: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric meta-game: M[i, j] = payoff to policy i against policy j.
    Uses the same deals for every cell. Returns (M, stderr). M is antisymmetric."""
    n = len(policies)
    M = np.zeros((n, n))
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            r = play_match(policies[i], policies[j], n_deals, seed)
            M[i, j], M[j, i] = r.mean, -r.mean
            S[i, j] = S[j, i] = r.stderr
            if verbose:
                print(f"[{i} vs {j}] {r}")
    return M, S


def solve_zero_sum(M: np.ndarray) -> tuple[np.ndarray, float]:
    """Max-min strategy for the row player of the zero-sum game M (row payoffs).

    LP from the proof of the minimax theorem:  maximise u  s.t.
    sum_i p_i M[i, j] >= u for all columns j,  p in the simplex."""
    from scipy.optimize import linprog
    n, m = M.shape
    c = np.r_[np.zeros(n), -1.0]
    A_ub = np.c_[-M.T, np.ones(m)]
    A_eq = np.r_[np.ones(n), 0.0][None, :]
    bounds = [(0, None)] * n + [(None, None)]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(m), A_eq=A_eq, b_eq=[1.0],
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    p = np.clip(res.x[:n], 0, None)
    return p / p.sum(), float(res.x[n])
