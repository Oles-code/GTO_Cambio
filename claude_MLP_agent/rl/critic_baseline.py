"""How good can a value function be? Critic explained variance vs regression baselines.

Rolls out a trained MaskablePPO agent (stochastic) against a heuristic, records
at every agent decision the observation, the critic's V(s) and the final
reward R (gamma = 1, so the Monte-Carlo return is just the outcome). Then
compares, on held-out episodes, EV = 1 - Var(R - f(s)) / Var(R) for:
  * the PPO critic
  * logistic regression on hand-made belief features (est. totals, lead, ...)
  * gradient boosting on the same features
  * an MLP regressor on the full observation, trained offline to convergence
Since R is +-1 and much of the game is hidden, EV has a ceiling well below 1:
Var(E[R|s]) / Var(R). The flexible regressors estimate how close we are to it.

    python -m claude_MLP_agent.rl.critic_baseline --model models/br/base_s0.zip --episodes 20000
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from cambio import engine as E
from cambio.env import CambioEnv
from cambio.obs import encode
from cambio.policies import HeuristicPolicy
from claude_MLP_agent.rl.fast_policy import fast_policy


def belief_features(g, p) -> np.ndarray:
    o = 1 - p
    mu = g.unseen_mean(p)
    me, them = g.estimated_total(p, p, mu), g.estimated_total(p, o, mu)
    n_unk_me = sum(c not in g.known[p] for c in g.hands[p])
    n_unk_opp = sum(c not in g.known[p] for c in g.hands[o])
    ph = np.zeros(E.N_PHASES); ph[g.phase] = 1
    drawn = float(E.CARD_VALUE[g.drawn]) if (g.drawn is not None and g.current == p) else -2.0
    return np.r_[me, them, them - me, mu, len(g.deck), g.turn, len(g.hands[p]), len(g.hands[o]),
                 n_unk_me, n_unk_opp, g.caller is not None, g.caller == p, g.final_turn, drawn, ph]


def collect(model, opponent, episodes, seed):
    pol = fast_policy(model, seed=seed)
    env = CambioEnv(opponent=opponent)
    X, F, V, R, EP = [], [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed * 1_000_003 + ep)
        done, start = False, len(R)
        while not done:
            X.append(obs); F.append(belief_features(env.game, env.seat)); EP.append(ep)
            obs, r, done, _, _ = env.step(pol.act(obs, env.action_masks()))
            R.append(0.0)
        R[start:] = [r] * (len(R) - start)
    X = np.array(X, dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            V.append(model.policy.predict_values(torch.as_tensor(X[i:i + 8192])).numpy().ravel())
    return X, np.array(F), np.concatenate(V), np.array(R), np.array(EP)


def fit_offline_mlp(X, R, tr, seed=0, epochs=40, arch=(256, 256), lr=1e-3, wd=1e-4):
    """Torch MLP regressor on full observations; validation split BY EPISODE
    (a slice of the training episodes) to avoid within-game leakage."""
    torch.manual_seed(seed)
    idx = np.flatnonzero(tr)
    cut = idx[int(0.85 * len(idx))]
    fit, val = idx[idx < cut], idx[idx >= cut]       # states are stored episode by episode
    layers, d = [], X.shape[1]
    for h in arch:
        layers += [torch.nn.Linear(d, h), torch.nn.Tanh()]; d = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(d, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    Xt, Rt = torch.as_tensor(X), torch.as_tensor(R, dtype=torch.float32)
    best, best_state = np.inf, None
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        perm = rng.permutation(fit)
        for i in range(0, len(perm), 1024):
            b = perm[i:i + 1024]
            loss = ((net(Xt[b]).squeeze(1) - Rt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            vl = float(((net(Xt[val]).squeeze(1) - Rt[val]) ** 2).mean())
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return lambda Z: net(torch.as_tensor(Z)).detach().numpy().ravel()


def ev(y, pred):
    return 1.0 - np.var(y - pred) / np.var(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(1)

    from claude_MLP_agent.rl.train import load_model
    model = load_model(args.model)
    X, F, V, R, EP = collect(model, HeuristicPolicy(), args.episodes, args.seed)
    tr = EP < int(0.7 * args.episodes)
    te = ~tr
    res = dict(model=args.model, n_states=int(len(R)), n_episodes=args.episodes,
               test_states=int(te.sum()), mean_R=float(R.mean()))
    res["critic"] = ev(R[te], V[te])

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(F[tr], R[tr] > 0)
    res["logreg_belief"] = ev(R[te], 2 * lr.predict_proba(F[te])[:, 1] - 1)
    lr2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr2.fit(F[tr][:, [2]], R[tr] > 0)     # lead only (them - me)
    res["logreg_lead_only"] = ev(R[te], 2 * lr2.predict_proba(F[te][:, [2]])[:, 1] - 1)
    gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
    gb.fit(F[tr], R[tr])
    res["gboost_belief"] = ev(R[te], gb.predict(F[te]))
    mlp = fit_offline_mlp(X, R, tr)
    res["mlp_full_obs_offline"] = ev(R[te], mlp(X[te]))

    # EV by game phase: how predictable is the outcome early vs late?
    turn = F[:, 5]
    res["by_turn"] = {}
    for lo, hi in [(0, 2), (2, 6), (6, 12), (12, 99)]:
        m = te & (turn >= lo) & (turn < hi)
        if m.sum() > 500:
            res["by_turn"][f"{lo}-{hi}"] = dict(n=int(m.sum()), critic=ev(R[m], V[m]),
                                               gboost=ev(R[m], gb.predict(F[m])),
                                               mlp=ev(R[m], mlp(X[m])))
    print(json.dumps(res, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
