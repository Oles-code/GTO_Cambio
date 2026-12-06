"""Shared MaskablePPO training utilities: config dataclass, model builder,
periodic evaluation callback (CSV learning curves) and plotting."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from claude_MLP_agent.rl.eval_utils import par_play_match
from claude_MLP_agent.rl.fast_policy import fast_policy


@dataclass
class PPOConfig:
    lr: float = 3e-4
    n_steps: int = 256            # per env; rollout = n_steps * n_envs
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 1.0            # undiscounted: maximise win probability, not speed
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: str = "256,256"     # policy net hidden sizes
    vf_arch: str = ""             # value net hidden sizes ("" = same as net_arch)
    activation: str = "tanh"
    n_envs: int = 16
    lr_schedule: str = "constant"   # or "linear" (decay to 0)
    vf_lr_mult: float = 1.0       # critic learning rate = lr * vf_lr_mult
    policy: str = "mlp"           # "mlp" or "equiv" (permutation-equivariant, claude_MLP_agent/rl/equivariant.py)
    d_slot: int = 64              # equiv: slot embedding size
    d_ctx: int = 128              # equiv: context size
    hist: bool = False            # observe per-slot public move history (cambio/obs.py encode_hist)


def add_dataclass_args(ap: argparse.ArgumentParser, cls, prefix: str = "") -> None:
    for f in dataclasses.fields(cls):
        name = "--" + prefix + f.name.replace("_", "-")
        ap.add_argument(name, type=type(f.default) if not isinstance(f.default, bool) else
                        (lambda s: s.lower() in ("1", "true", "yes")),
                        default=f.default, dest=prefix.replace("-", "_") + f.name)


def dataclass_from_args(cls, args, prefix: str = ""):
    return cls(**{f.name: getattr(args, prefix.replace("-", "_") + f.name)
                  for f in dataclasses.fields(cls)})


def _make_ppo_class():
    from sb3_contrib import MaskablePPO

    class CambioPPO(MaskablePPO):
        """MaskablePPO with a separate learning-rate multiplier for the critic
        (value MLP + value head), via two Adam parameter groups. pi and vf are
        separate networks here (no shared trainable features), so the groups are
        disjoint. Save/load works with this class (it rebuilds the optimizer
        in _setup_model before the saved optimizer state is restored)."""
        vf_lr_mult: float = 1.0

        def _setup_model(self) -> None:
            super()._setup_model()
            pol = self.policy
            vf = set(map(id, list(pol.mlp_extractor.value_net.parameters())
                         + list(pol.value_net.parameters())))
            pi_params = [p for p in pol.parameters() if id(p) not in vf]
            vf_params = [p for p in pol.parameters() if id(p) in vf]
            lr = self.lr_schedule(1.0)
            pol.optimizer = pol.optimizer_class(
                [dict(params=pi_params, lr_mult=1.0),
                 dict(params=vf_params, lr_mult=self.vf_lr_mult)],
                lr=lr, **pol.optimizer_kwargs)

        def _update_learning_rate(self, optimizers) -> None:
            lr = self.lr_schedule(self._current_progress_remaining)
            self.logger.record("train/learning_rate", lr)
            for g in self.policy.optimizer.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)

        def __init__(self, *a, vf_lr_mult: float = 1.0, **kw):
            self.vf_lr_mult = vf_lr_mult
            super().__init__(*a, **kw)

    return CambioPPO


CambioPPO = None


def ppo_class():
    global CambioPPO
    if CambioPPO is None:
        CambioPPO = _make_ppo_class()
    return CambioPPO


def load_model(path: str):
    """Relative paths (e.g. "models/psro/psro_hist/BR6.zip", as stored in results/*.json)
    are resolved against the claude_MLP_agent/ folder."""
    import sys
    from claude_MLP_agent import rl as _rl
    from claude_MLP_agent.rl import equivariant as _equivariant
    from claude_MLP_agent.rl.common import ROOT
    # Models saved before the move to claude_MLP_agent/ pickle their policy class as
    # rl.equivariant.EquivariantPolicy; alias the old module names so they still load.
    sys.modules.setdefault("rl", _rl)
    sys.modules.setdefault("rl.equivariant", _equivariant)
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(ROOT, path)
    return ppo_class().load(path, device="cpu")


def build_model(cfg: PPOConfig, venv, seed: int, verbose: int = 0):
    MaskablePPO = ppo_class()
    torch.set_num_threads(1)
    arch = [int(x) for x in cfg.net_arch.split(",")]
    vf_arch = [int(x) for x in cfg.vf_arch.split(",")] if cfg.vf_arch else arch
    act = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[cfg.activation]
    lr = cfg.lr if cfg.lr_schedule == "constant" else (lambda frac: cfg.lr * frac)
    if cfg.policy == "equiv":
        from claude_MLP_agent.rl.equivariant import EquivariantPolicy
        policy = EquivariantPolicy
        pkw = dict(d_slot=cfg.d_slot, d_ctx=cfg.d_ctx)
        if cfg.hist:
            pkw["hist"] = True
    else:
        policy = "MlpPolicy"
        pkw = dict(net_arch=dict(pi=arch, vf=vf_arch), activation_fn=act)
    return MaskablePPO(
        policy, venv, learning_rate=lr, n_steps=cfg.n_steps, batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range, ent_coef=cfg.ent_coef, vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm, seed=seed, device="cpu", verbose=verbose,
        vf_lr_mult=cfg.vf_lr_mult,
        policy_kwargs=pkw)


class EvalCallback(BaseCallback):
    """Every `every` env steps: evaluate the current policy (stochastic and
    deterministic) against each benchmark opponent with play_match deals and
    append a row to `csv_path`."""

    def __init__(self, benchmarks: dict, every: int, n_deals: int, csv_path: str,
                 eval_seed: int = 10_000, workers: int = 1, det_too: bool = True,
                 extra: Optional[Callable[[], dict]] = None):
        super().__init__()
        self.benchmarks, self.every, self.n_deals = benchmarks, every, n_deals
        self.csv_path, self.eval_seed, self.workers = csv_path, eval_seed, workers
        self.det_too, self.extra = det_too, extra
        self.next_eval = 0
        self.t0 = time.time()
        self.rows: list[dict] = []
        self._ep_rewards: list[float] = []
        self._diag: dict[str, list[float]] = {}

    # PPO's train() records its stats, and learn() dumps the logger *before*
    # train(), so at the next rollout start name_to_value holds the stats of
    # the most recent update.
    DIAG_KEYS = ("explained_variance", "value_loss", "entropy_loss", "approx_kl",
                 "clip_fraction", "policy_gradient_loss")

    def _on_rollout_start(self):
        vals = self.model.logger.name_to_value
        for k in self.DIAG_KEYS:
            if "train/" + k in vals:
                self._diag.setdefault(k, []).append(float(vals["train/" + k]))

    def _on_training_start(self):
        self.t0 = time.time()
        self.evaluate()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
        if self.num_timesteps >= self.next_eval:
            self.evaluate()
        return True

    def _on_training_end(self):
        if not self.rows or self.rows[-1]["steps"] != self.num_timesteps:
            self.evaluate()

    def evaluate(self):
        pol = fast_policy(self.model, seed=self.eval_seed)
        row = dict(steps=self.num_timesteps, wall_s=round(time.time() - self.t0, 1),
                   train_reward=float(np.mean(self._ep_rewards)) if self._ep_rewards else np.nan)
        self._ep_rewards = []
        for k in self.DIAG_KEYS:
            v = self._diag.get(k)
            row[k] = float(np.mean(v)) if v else np.nan
        self._diag = {}
        for name, opp in self.benchmarks.items():
            modes = [("sto", False)] + ([("det", True)] if self.det_too else [])
            for tag, det in modes:
                r = par_play_match(pol.with_mode(det, self.eval_seed), opp, self.n_deals,
                                   seed=self.eval_seed, workers=self.workers)
                row[f"{name}_{tag}"] = r.mean
                row[f"{name}_{tag}_se"] = r.stderr
        if self.extra is not None:
            row.update(self.extra())
        self.rows.append(row)
        import pandas as pd                 # rewrite: columns may appear later (union)
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)
        msg = " ".join(f"{k}={v:+.3f}" for k, v in row.items()
                       if k.endswith(("_sto", "_det")))
        print(f"[{row['steps']:>9,} steps {row['wall_s']:>6.0f}s] {msg} "
              f"EV={row['explained_variance']:.3f}", flush=True)
        self.next_eval = self.num_timesteps + self.every


def plot_curves(csv_path: str, out_png: str, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(csv_path)
    names = sorted({c.rsplit("_", 1)[0] for c in df.columns if c.endswith("_sto")})
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, n in enumerate(names):
        col = f"C{i}"
        ax.plot(df.steps, df[f"{n}_sto"], color=col, label=f"vs {n} (stochastic)")
        ax.fill_between(df.steps, df[f"{n}_sto"] - 2 * df[f"{n}_sto_se"],
                        df[f"{n}_sto"] + 2 * df[f"{n}_sto_se"], color=col, alpha=0.15, lw=0)
        if f"{n}_det" in df:
            ax.plot(df.steps, df[f"{n}_det"], color=col, ls="--", lw=1, label=f"vs {n} (deterministic)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("training steps"); ax.set_ylabel("mean payoff  (P(win) − P(loss))")
    ax.set_title(title or os.path.basename(os.path.dirname(csv_path)))
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_png, dpi=130); plt.close(fig)
