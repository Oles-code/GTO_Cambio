"""Shared helpers for the RL experiments: env factories, seeding, logging."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from typing import Callable, Optional

import numpy as np

from cambio.env import CambioEnv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # claude_MLP_agent/
REPO_ROOT = os.path.dirname(ROOT)                                     # repo root (shared cambio/, play_ui/)
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")


def _limit_threads() -> None:
    """Small MLP: one torch thread per process is fastest (measured in Stage 0)."""
    import torch
    torch.set_num_threads(1)


def env_factory(opponent=None, opponent_sampler_factory: Optional[Callable] = None,
                agent_seat: Optional[int] = None, rank: int = 0, seed: int = 0,
                hist: bool = False):
    """Returns a thunk that builds one monitored CambioEnv in a (sub)process.

    opponent_sampler_factory(rank, seed) -> zero-arg sampler; it is called
    *inside* the worker so each worker gets its own RNG stream."""
    def _thunk():
        from stable_baselines3.common.monitor import Monitor
        _limit_threads()
        sampler = (opponent_sampler_factory(rank, seed)
                   if opponent_sampler_factory is not None else None)
        env = CambioEnv(opponent=opponent, opponent_sampler=sampler, agent_seat=agent_seat,
                        hist=hist)
        env.reset(seed=seed + 10_007 * rank)
        return Monitor(env)
    return _thunk


def make_vec_env(n_envs: int, seed: int, subproc: bool = True, **kw):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    thunks = [env_factory(rank=i, seed=seed, **kw) for i in range(n_envs)]
    if subproc and n_envs > 1:
        # fork is fastest and fine here (no torch threads are running yet)
        return SubprocVecEnv(thunks, start_method="fork")
    return DummyVecEnv(thunks)


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                       text=True).strip()
    except Exception:
        return "unknown"


def save_run_config(run_dir: str, config: dict) -> None:
    import sb3_contrib
    import stable_baselines3
    import torch
    os.makedirs(run_dir, exist_ok=True)
    meta = dict(config)
    meta["_env"] = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), git=git_rev(),
                        python=platform.python_version(), torch=torch.__version__,
                        sb3=stable_baselines3.__version__, sb3_contrib=sb3_contrib.__version__,
                        numpy=np.__version__, machine=platform.machine())
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def make_vec_env_from(env_fn: Callable[[int], object], n_envs: int, seed: int,
                      subproc: bool = True):
    """VecEnv from env_fn(rank) -> gym env (built inside the worker)."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    def thunk(rank):
        def _t():
            from stable_baselines3.common.monitor import Monitor
            _limit_threads()
            env = env_fn(rank)
            env.reset(seed=seed + 10_007 * rank)
            return Monitor(env)
        return _t
    thunks = [thunk(i) for i in range(n_envs)]
    if subproc and n_envs > 1:
        # forkserver: safe with torch threads in the parent, cheaper than spawn
        return SubprocVecEnv(thunks, start_method="forkserver")
    return DummyVecEnv(thunks)
