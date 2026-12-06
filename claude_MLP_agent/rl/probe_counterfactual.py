"""Counterfactual test of a probed behaviour: keep vs discard a drawn card.

From real sigma-vs-sigma games, take states where the player to act holds a
freshly drawn card of a given type (default: red King, value 20). Clone the game,
force (a) DISCARD and (b) KEEP (replace the own slot the policy itself would most
likely pick), and roll each branch out N times with the same sigma members. The
two branches share the same deck order (paired comparison), and the states are
drawn from real play, so averaging over states estimates
    E[return | keep] - E[return | discard]
under the player's information. Reports overall, by final/non-final turn, and
compares with the policy's actual P(keep).

    python -m claude_MLP_agent.rl.probe_counterfactual --card 14 --states 400 --rollouts 30
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from cambio import engine as E
from cambio.engine import CARD_TYPE, CambioGame
from cambio.obs import encode
from claude_MLP_agent.rl.common import RESULTS
from claude_MLP_agent.rl.eval_utils import reseed_policy


def rollout(g: CambioGame, pols, player: int, n: int, seed: int) -> np.ndarray:
    out = np.empty(n)
    for k in range(n):
        h = g.clone()
        h.rng.seed(seed + k)                          # snap-race coin flips
        ps = [reseed_policy(p, seed * 7 + k * 2 + i) for i, p in enumerate(pols)]
        while not h.is_terminal:
            h.step(ps[h.to_act](h, h.to_act))
        out[k] = h.returns()[player]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", type=int, default=E.KING_RED, help="card TYPE index (14 = red King)")
    ap.add_argument("--states", type=int, default=400)
    ap.add_argument("--rollouts", type=int, default=30)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--out", default=os.path.join(RESULTS, "probe"))
    args = ap.parse_args()
    from claude_MLP_agent.rl.exploitability import PSRO_STATE
    from claude_MLP_agent.rl.psro import load_member
    st = json.load(open(PSRO_STATE))
    sig = np.array(st["final"]["sigma"]); keep = sig > 1e-3
    members = [load_member(m, seed=i) for i, (m, k) in enumerate(zip(st["members"], keep)) if k]
    w = sig[keep] / sig[keep].sum()
    rng = np.random.default_rng(args.seed)
    g = CambioGame()
    rows = []
    k = 0
    while len(rows) < args.states:
        g.reset(seed=args.seed * 1_000_003 + k); k += 1
        pols = [members[rng.choice(len(members), p=w)] for _ in range(2)]
        while not g.is_terminal:
            p = g.to_act
            if g.phase == E.DRAWN and CARD_TYPE[g.drawn] == args.card and len(rows) < args.states:
                mask = g.legal_mask()
                probs = pols[p].probs(encode(g, p), mask)
                own = probs[E.OWN0:E.OWN0 + len(g.hands[p])]
                slot = int(np.argmax(own))
                res = {}
                for tag, a in (("discard", E.A_DISCARD), ("keep", E.own(slot))):
                    h = g.clone(); h.step(a)
                    res[tag] = rollout(h, pols, p, args.rollouts, seed=len(rows) * 1000) \
                        if not h.is_terminal else np.full(args.rollouts, h.returns()[p])
                rows.append(dict(final=g.final_turn, turn=g.turn, p_keep=1 - probs[E.A_DISCARD],
                                 v_keep=res["keep"].mean(), v_discard=res["discard"].mean()))
            g.step(pols[p](g, p))
    import pandas as pd
    D = pd.DataFrame(rows)
    D["diff"] = D.v_keep - D.v_discard
    def summ(d):
        return dict(n=int(len(d)), p_keep=float(d.p_keep.mean()), v_keep=float(d.v_keep.mean()),
                    v_discard=float(d.v_discard.mean()), diff=float(d["diff"].mean()),
                    diff_se=float(d["diff"].std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                    frac_states_keep_better=float((d["diff"] > 0).mean()))
    out = dict(card=E.TYPE_NAMES[args.card], rollouts=args.rollouts, all=summ(D),
               non_final=summ(D[~D.final]), final=summ(D[D.final]) if D.final.any() else None,
               early_turns_0_3=summ(D[D.turn <= 3]))
    print(json.dumps(out, indent=1))
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(os.path.join(args.out, f"counterfactual_{E.TYPE_NAMES[args.card]}.json"), "w"),
              indent=2)


if __name__ == "__main__":
    main()
