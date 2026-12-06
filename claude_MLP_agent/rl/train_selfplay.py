"""Stage 2: self-play with a snapshot pool (+ a few heuristics).

Each episode's opponent is drawn from an OpponentPool (claude_MLP_agent/rl/selfplay.py) living
in every SubprocVecEnv worker; every --snapshot-every steps the current policy
is frozen (numpy copy, stochastic) and broadcast to all workers. Progress is
tracked against a fixed benchmark set (claude_MLP_agent/rl/benchmarks.py). At the end, a
cross-play matrix between snapshots checks for cycling / forgetting.

    python -m claude_MLP_agent.rl.train_selfplay --steps 12000000 --run-name sp_main
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from claude_MLP_agent.rl.benchmarks import TRAIN_HEURISTICS, benchmark_set
from claude_MLP_agent.rl.common import MODELS, RESULTS, make_vec_env_from, save_run_config
from claude_MLP_agent.rl.eval_utils import fmt, par_play_match
from claude_MLP_agent.rl.fast_policy import fast_policy
from claude_MLP_agent.rl.selfplay import OpponentPool, SelfPlayEnv
from claude_MLP_agent.rl.train import (EvalCallback, PPOConfig, add_dataclass_args, build_model,
                      dataclass_from_args, load_model, plot_curves)


class SnapshotCallback(BaseCallback):
    def __init__(self, every: int, model_dir: str):
        super().__init__()
        self.every, self.model_dir = every, model_dir
        self.next = 0
        self.names: list[str] = []

    def _on_training_start(self):
        self.snapshot()

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.snapshot()
        return True

    def snapshot(self):
        name = f"snap_{self.num_timesteps // 1000:06d}k"
        pol = fast_policy(self.model, name=name)
        self.training_env.env_method("add_to_pool", name, pol)
        self.model.save(os.path.join(self.model_dir, name + ".zip"))
        self.names.append(name)
        self.next = self.num_timesteps + self.every


class OpponentStats(BaseCallback):
    """Training-time mean reward split by opponent group (fixed vs snapshots)."""

    def __init__(self):
        super().__init__()
        self.r = defaultdict(list)

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                opp = info.get("opponent") or "?"
                grp = "fixed" if opp in TRAIN_HEURISTICS else "snap"
                self.r[grp].append(info["episode"]["r"])
        return True

    def pop(self):
        out = {f"train_r_vs_{k}": float(np.mean(v)) for k, v in self.r.items()}
        out.update({f"train_n_vs_{k}": len(v) for k, v in self.r.items()})
        self.r = defaultdict(list)
        return out


def crossplay(policies: dict, n_deals: int, seed: int, workers: int):
    names = list(policies)
    n = len(names)
    M, S = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            r = par_play_match(policies[names[i]], policies[names[j]], n_deals, seed, workers)
            M[i, j], M[j, i] = r.mean, -r.mean
            S[i, j] = S[j, i] = r.stderr
    return names, M, S


def plot_crossplay(names, M, S, path, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1 + 0.55 * len(names), 0.8 + 0.5 * len(names)))
    lim = max(0.05, np.abs(M).max())
    im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                sig = abs(M[i, j]) > 2 * S[i, j]
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                        fontweight="bold" if sig else "normal")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_title(title or "row vs column payoff (bold: >2 se)", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.7); fig.tight_layout(); fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=12_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "selfplay"))
    ap.add_argument("--init", default=None, help="warm-start from this model .zip")
    ap.add_argument("--snapshot-every", type=int, default=250_000)
    ap.add_argument("--p-fixed", type=float, default=0.2)
    ap.add_argument("--p-latest", type=float, default=0.2)
    ap.add_argument("--subproc", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--eval-deals", type=int, default=1000)
    ap.add_argument("--final-deals", type=int, default=5000)
    ap.add_argument("--crossplay-every", type=int, default=2_000_000)
    ap.add_argument("--crossplay-deals", type=int, default=1000)
    ap.add_argument("--eval-workers", type=int, default=6)
    ap.set_defaults(policy="equiv", batch_size=1024, n_epochs=4, ent_coef=0.005)
    add_dataclass_args(ap, PPOConfig)
    ap.set_defaults(policy="equiv", batch_size=1024, n_epochs=4, ent_coef=0.005)
    args = ap.parse_args(argv)
    cfg = dataclass_from_args(PPOConfig, args)

    run = args.run_name or f"sp_s{args.seed}_{time.strftime('%m%d_%H%M%S')}"
    run_dir = os.path.join(args.out, run)
    model_dir = os.path.join(MODELS, "selfplay", run)
    os.makedirs(model_dir, exist_ok=True)
    save_run_config(run_dir, dict(stage="2-selfplay", args=vars(args), ppo=cfg.__dict__,
                                  train_heuristics={k: repr(v) for k, v in TRAIN_HEURISTICS.items()}))

    def env_fn(rank, p_fixed=args.p_fixed, p_latest=args.p_latest, seed=args.seed,
               hist=cfg.hist):
        pool = OpponentPool(TRAIN_HEURISTICS, p_fixed, p_latest, seed=seed * 1000 + rank)
        return SelfPlayEnv(pool, hist=hist)

    venv = make_vec_env_from(env_fn, cfg.n_envs, seed=args.seed, subproc=bool(args.subproc))
    if args.init:
        model = load_model(args.init)
        model.set_env(venv)
        model.ent_coef = cfg.ent_coef
    else:
        model = build_model(cfg, venv, seed=args.seed)

    bench = benchmark_set()
    snap_cb = SnapshotCallback(args.snapshot_every, model_dir)
    stats_cb = OpponentStats()
    eval_cb = EvalCallback(bench, args.eval_every, args.eval_deals,
                           os.path.join(run_dir, "curve.csv"), workers=args.eval_workers,
                           extra=stats_cb.pop)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=CallbackList([snap_cb, stats_cb, eval_cb]))
    train_s = time.time() - t0
    model.save(os.path.join(model_dir, "final.zip"))
    venv.close()

    # final benchmark evaluation (fresh deals)
    pol = fast_policy(model, seed=777, name="final")
    final = {}
    for name, opp in bench.items():
        for tag, det in (("sto", False), ("det", True)):
            r = par_play_match(pol.with_mode(det, 777), opp, args.final_deals, seed=20_000,
                               workers=args.eval_workers)
            final[f"{name}_{tag}"] = dict(mean=r.mean, se=r.stderr, n=r.n_games)
            print(f"FINAL vs {name:12s} ({tag}): {fmt(r)}", flush=True)

    # cross-play between snapshots (every --crossplay-every steps) + final
    step = max(1, args.crossplay_every // args.snapshot_every)
    chosen = snap_cb.names[::step]
    pols = {n: fast_policy(load_model(os.path.join(model_dir, n + ".zip")), seed=i, name=n)
            for i, n in enumerate(chosen)}
    pols["final"] = pol
    names, M, S = crossplay(pols, args.crossplay_deals, seed=30_000, workers=args.eval_workers)
    np.savez(os.path.join(run_dir, "crossplay.npz"), names=names, M=M, S=S)
    plot_crossplay(names, M, S, os.path.join(run_dir, "crossplay.png"),
                   f"{run}: snapshot cross-play (row payoff, bold >2se)")

    summary = dict(run=run, steps=args.steps, train_seconds=round(train_s, 1),
                   steps_per_s=round(args.steps / train_s), final=final,
                   snapshots=snap_cb.names, ppo=cfg.__dict__, seed=args.seed)
    json.dump(summary, open(os.path.join(run_dir, "final.json"), "w"), indent=2)
    plot_curves(os.path.join(run_dir, "curve.csv"), os.path.join(run_dir, "curve.png"),
                title=f"self-play {run}")


if __name__ == "__main__":
    main()
