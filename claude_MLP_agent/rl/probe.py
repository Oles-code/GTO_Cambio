"""Stage 4: probe the learned strategy and compare it with HeuristicPolicy.

Plays the final PSRO mixture against itself (one member per seat per game) and
records, at every decision, the acting member's action PROBABILITIES together
with belief features (estimated own/opponent totals from the player's own
knowledge, lead = est. opp − est. own, drawn card, phase). On the very same
states it also records the action of a reference heuristic (counterfactual),
so the curves compare decisions, not state distributions. Heuristic-vs-
heuristic games give the reference for per-game statistics.

    python -m claude_MLP_agent.rl.probe --games 20000
Outputs: results/probe/*.png, results/probe/summary.json
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from cambio import engine as E
from cambio.engine import CARD_TYPE, CARD_VALUE, CambioGame
from cambio.obs import encode
from cambio.policies import HeuristicPolicy
from claude_MLP_agent.rl.common import RESULTS

ABILITY_PHASES = {E.PEEK_OWN: "peek own (6/7)", E.PEEK_OPP: "peek opp (8/9)",
                  E.SWAP_HANDS: "swap hands (10)", E.JACK_OWN: "Jack swap",
                  E.QUEEN_LOOK: "Queen look", E.QUEEN_SWAP: "Queen swap"}


def record_games(members, weights, ref: HeuristicPolicy, n_games: int, seed: int,
                 agent_is_heuristic: bool = False):
    rng = np.random.default_rng(seed)
    g = CambioGame()
    rows, games = [], []
    for k in range(n_games):
        g.reset(seed=seed * 1_000_003 + k)
        if agent_is_heuristic:
            pols = [None, None]
        else:
            pols = [members[rng.choice(len(members), p=weights)] for _ in range(2)]
        start = len(rows)
        n_ab = defaultdict(int)
        while not g.is_terminal:
            p, o = g.to_act, 1 - g.to_act
            mask = g.legal_mask()
            mu = g.unseen_mean(p)
            me, them = g.estimated_total(p, p, mu), g.estimated_total(p, o, mu)
            ref_a = ref(g, p)
            if agent_is_heuristic:
                probs = np.zeros(E.N_ACTIONS); probs[ref_a] = 1.0
            else:
                probs = pols[p].probs(encode(g, p), mask)
            a = int(rng.choice(E.N_ACTIONS, p=probs))
            row = dict(game=k, p=p, phase=g.phase, turn=g.turn, me=me, them=them,
                       lead=them - me, true_me=g.score(p), true_them=g.score(o),
                       caller_none=g.caller is None, final=g.final_turn,
                       drawn=int(CARD_TYPE[g.drawn]) if g.drawn is not None else -1,
                       n_unknown=sum(c not in g.known[p] for c in g.hands[p]),
                       p_call=probs[E.A_CALL], p_discard=probs[E.A_DISCARD],
                       p_skip=probs[E.A_SKIP], p_use=probs[E.A_USE], a=a, ref_a=ref_a,
                       ref_call=ref_a == E.A_CALL, ref_discard=ref_a == E.A_DISCARD,
                       ref_skip=ref_a == E.A_SKIP, ref_use=ref_a == E.A_USE)
            if g.phase == E.DRAWN:
                # replacing a KNOWN vs UNKNOWN own card
                known = [c in g.known[p] for c in g.hands[p]]
                row["p_rep_known"] = float(sum(probs[E.own(i)] for i, kn in enumerate(known) if kn))
                row["p_rep_unknown"] = float(sum(probs[E.own(i)] for i, kn in enumerate(known) if not kn))
                ra = ref_a - E.OWN0 if ref_a >= E.OWN0 else None
                row["ref_rep_known"] = ra is not None and known[ra]
                row["ref_rep_unknown"] = ra is not None and not known[ra]
                row["max_known"] = max((CARD_VALUE[c] for c in g.hands[p] if c in g.known[p]),
                                       default=-99)
            rows.append(row)
            g.step(a)
        w = g.winner
        for r in rows[start:]:
            r["result"] = 0 if w is None else (1 if w == r["p"] else -1)
        games.append(dict(turns=g.turn, caller=g.caller, winner=w))
    import pandas as pd
    return pd.DataFrame(rows), pd.DataFrame(games)


def binned(x, y, bins):
    idx = np.digitize(x, bins) - 1
    centers, means, ses, ns = [], [], [], []
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() >= 30:
            v = np.asarray(y[m], float)
            centers.append((bins[b] + bins[b + 1]) / 2); means.append(v.mean())
            ses.append(v.std(ddof=1) / np.sqrt(len(v))); ns.append(int(m.sum()))
    return np.array(centers), np.array(means), np.array(ses), ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(RESULTS, "probe"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from claude_MLP_agent.rl.exploitability import PSRO_STATE
    from claude_MLP_agent.rl.psro import load_member

    st = json.load(open(PSRO_STATE))
    sig = np.array(st["final"]["sigma"])
    keep = sig > 1e-3
    members = [load_member(m, seed=i) for i, (m, k) in enumerate(zip(st["members"], keep)) if k]
    names = [m["name"] for m, k in zip(st["members"], keep) if k]
    w = sig[keep] / sig[keep].sum()
    ref = HeuristicPolicy(8, 3, 6)
    os.makedirs(args.out, exist_ok=True)

    print("recording sigma vs sigma ...", flush=True)
    D, G = record_games(members, w, ref, args.games, args.seed)
    print("recording heuristic vs heuristic ...", flush=True)
    DH, GH = record_games(None, None, ref, args.games, args.seed, agent_is_heuristic=True)
    summary = dict(sigma={n: float(x) for n, x in zip(names, w)}, games=args.games, reference=repr(ref))

    # ---------------- 1. calling ------------------------------------------
    S = D[(D.phase == E.START) & D.caller_none]
    SH = DH[(DH.phase == E.START) & DH.caller_none]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    bins = np.arange(-2, 32, 2)
    for lab, x, y, st_ in (("σ: P(call)", S.me, S.p_call, "-o"),
                           ("H8-3-6 on same states", S.me, S.ref_call, "--s")):
        c, m, se, _ = binned(x.values, y.values, bins)
        axes[0].errorbar(c, m, yerr=2 * se, fmt=st_, ms=4, capsize=2, label=lab)
    axes[0].axvline(8, color="gray", ls=":", lw=1); axes[0].text(8.3, 0.9, "heuristic τ=8", fontsize=8)
    axes[0].set_xlabel("estimated own total (player's beliefs)"); axes[0].set_ylabel("P(call Cambio) at turn start")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    lb = np.arange(-20, 24, 2)
    for lab, y, st_ in (("σ: P(call)", S.p_call, "-o"), ("H8-3-6 on same states", S.ref_call, "--s")):
        c, m, se, _ = binned(S.lead.values, y.values, lb)
        axes[1].errorbar(c, m, yerr=2 * se, fmt=st_, ms=4, capsize=2, label=lab)
    axes[1].axvline(3, color="gray", ls=":", lw=1); axes[1].text(3.3, 0.9, "margin m=3", fontsize=8)
    axes[1].set_xlabel("estimated lead = est. opp − est. own"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    # 2D map of sigma's call probability
    H, xe, ye = np.histogram2d(S.me, S.lead, bins=[np.arange(-2, 31, 2), np.arange(-16, 25, 2)],
                               weights=S.p_call)
    N, _, _ = np.histogram2d(S.me, S.lead, bins=[xe, ye])
    P = np.where(N >= 20, H / np.maximum(N, 1), np.nan)
    im = axes[2].imshow(P.T, origin="lower", aspect="auto", extent=[xe[0], xe[-1], ye[0], ye[-1]],
                        cmap="viridis", vmin=0, vmax=1)
    axes[2].plot([-2, 8], [3, 3], "w--", lw=1); axes[2].plot([8, 8], [3, 24], "w--", lw=1)
    axes[2].set_xlabel("estimated own total"); axes[2].set_ylabel("estimated lead")
    axes[2].set_title("σ P(call); dashed = heuristic call region", fontsize=9)
    fig.colorbar(im, ax=axes[2]); fig.tight_layout(); fig.savefig(os.path.join(args.out, "call.png"), dpi=130)
    plt.close(fig)
    # per-member call curves
    summary["call"] = dict(
        sigma_call_rate_per_turn_start=float(S.p_call.mean()),
        heuristic_on_same_states=float(S.ref_call.mean()),
        mean_turns_sigma=float(G.turns.mean()), mean_turns_heur=float(GH.turns.mean()),
        frac_games_called_sigma=float(G.caller.notna().mean()),
        frac_games_called_heur=float(GH.caller.notna().mean()))

    # ---------------- 2. bluffing / weak calls ------------------------------
    C = D[D.a == E.A_CALL]
    CH = DH[DH.a == E.A_CALL]
    def call_stats(C_):
        return dict(n=int(len(C_)), est_own_mean=float(C_.me.mean()), true_own_mean=float(C_.true_me.mean()),
                    lead_mean=float(C_.lead.mean()),
                    frac_est_own_gt_8=float((C_.me > 8).mean()),
                    frac_est_own_gt_12=float((C_.me > 12).mean()),
                    frac_lead_lt_3=float((C_.lead < 3).mean()),
                    frac_lead_le_0=float((C_.lead <= 0).mean()),
                    frac_true_behind=float((C_.true_me >= C_.true_them).mean()),
                    win_rate=float((C_.result > 0).mean()),
                    call_turn_mean=float(C_.turn.mean()))
    summary["calls_sigma"] = call_stats(C); summary["calls_heuristic"] = call_stats(CH)
    weak = C[(C.lead <= 0)]
    summary["weak_calls_sigma"] = dict(n=int(len(weak)), frac=float(len(weak) / max(len(C), 1)),
                                       win_rate=float((weak.result > 0).mean()) if len(weak) else None,
                                       est_own_mean=float(weak.me.mean()) if len(weak) else None,
                                       turn_mean=float(weak.turn.mean()) if len(weak) else None)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].hist([C.me, CH.me], bins=np.arange(-4, 30, 1), density=True, label=["σ", "H8-3-6"], alpha=0.7)
    axes[0].set_xlabel("estimated own total when calling"); axes[0].legend()
    axes[1].hist([C.lead, CH.lead], bins=np.arange(-15, 30, 1), density=True, label=["σ", "H8-3-6"], alpha=0.7)
    axes[1].set_xlabel("estimated lead when calling"); axes[1].axvline(0, color="k", lw=0.6); axes[1].legend()
    axes[2].hist([C.turn, CH.turn], bins=np.arange(0, 40, 1), density=True, label=["σ", "H8-3-6"], alpha=0.7)
    axes[2].set_xlabel("turn of the Cambio call"); axes[2].legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "calls_hist.png"), dpi=130); plt.close(fig)

    # ---------------- 3. replace vs discard -------------------------------
    R = D[D.phase == E.DRAWN]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    order = sorted(range(E.N_TYPES), key=lambda t: E.TYPE_VALUE[t])
    labels = [f"{E.TYPE_NAMES[t]}\n({E.TYPE_VALUE[t]})" for t in order]
    rep = {k: [] for k in ("s_rep", "h_rep", "s_unk", "h_unk")}
    for t in order:
        m = R.drawn == t
        rep["s_rep"].append(1 - R.p_discard[m].mean()); rep["h_rep"].append(1 - R.ref_discard[m].mean())
        rep["s_unk"].append(R.p_rep_unknown[m].mean()); rep["h_unk"].append(R.ref_rep_unknown[m].mean())
    x = np.arange(len(order))
    axes[0].bar(x - 0.2, rep["s_rep"], 0.4, label="σ"); axes[0].bar(x + 0.2, rep["h_rep"], 0.4, label="H8-3-6 (same states)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=7); axes[0].set_ylabel("P(keep drawn card = replace)")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(x - 0.2, rep["s_unk"], 0.4, label="σ"); axes[1].bar(x + 0.2, rep["h_unk"], 0.4, label="H8-3-6 (same states)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=7); axes[1].set_ylabel("P(replace an UNKNOWN own card)")
    axes[1].axvline(order.index(5) - 0.5, color="gray", ls=":"); axes[1].text(order.index(5) - 0.4, 0.95, "heuristic θ=6", fontsize=8,
                 transform=axes[1].get_xaxis_transform())
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "replace.png"), dpi=130); plt.close(fig)
    summary["replace"] = {E.TYPE_NAMES[t]: dict(sigma=float(a), heur=float(b), sigma_unknown=float(c), heur_unknown=float(d))
                          for t, a, b, c, d in zip(order, rep["s_rep"], rep["h_rep"], rep["s_unk"], rep["h_unk"])}

    # ---------------- 4. abilities -----------------------------------------
    ab = {}
    for ph, lab in ABILITY_PHASES.items():
        m = D.phase == ph
        if not m.any():
            continue
        use_s = 1 - D.p_skip[m].mean() if ph != E.SWAP_HANDS else D.p_use[m].mean()
        use_h = 1 - D.ref_skip[m].mean() if ph != E.SWAP_HANDS else D.ref_use[m].mean()
        ab[lab] = dict(n=int(m.sum()), sigma=float(use_s), heur_same_states=float(use_h))
    # how often ability cards are discarded (to use) vs kept, when drawn
    for t, lab in ((6, "6"), (7, "7"), (8, "8"), (9, "9"), (10, "10"), (11, "J"), (12, "Q")):
        m = (R.drawn == t) & (~R.final)
        ab[f"discard drawn {lab}"] = dict(n=int(m.sum()), sigma=float(R.p_discard[m].mean()),
                                          heur_same_states=float(R.ref_discard[m].mean()))
    # per-game counts of abilities actually used
    def per_game(D_):
        used = D_[(D_.phase.isin(list(ABILITY_PHASES))) & (D_.a != E.A_SKIP)]
        return {ABILITY_PHASES[ph]: float((used.phase == ph).sum() / D_.game.nunique()) for ph in ABILITY_PHASES}
    summary["abilities"] = ab
    summary["abilities_used_per_game"] = dict(sigma=per_game(D), heuristic=per_game(DH))
    # Swap hands as a function of lead
    SW = D[D.phase == E.SWAP_HANDS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    labs = list(ab)
    x = np.arange(len(labs))
    axes[0].bar(x - 0.2, [ab[l]["sigma"] for l in labs], 0.4, label="σ")
    axes[0].bar(x + 0.2, [ab[l]["heur_same_states"] for l in labs], 0.4, label="H8-3-6 (same states)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labs, rotation=45, ha="right", fontsize=7)
    axes[0].set_ylabel("P(use)  /  P(discard drawn card)"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis="y")
    for lab_, y, st_ in (("σ: P(swap hands)", SW.p_use, "-o"), ("H8-3-6", SW.ref_use, "--s")):
        c, mm, se, _ = binned(-SW.lead.values, y.values, np.arange(-20, 22, 2))
        axes[1].errorbar(c, mm, yerr=2 * se, fmt=st_, ms=4, capsize=2, label=lab_)
    axes[1].set_xlabel("est. own − est. opp (how far behind the player believes it is)")
    axes[1].axvline(1, color="gray", ls=":"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "abilities.png"), dpi=130); plt.close(fig)

    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
