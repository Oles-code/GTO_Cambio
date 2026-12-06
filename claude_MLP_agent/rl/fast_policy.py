"""Pure-numpy copy of a MaskablePPO actor, usable as a Cambio policy.

SB3's `model.predict` costs ~130 us per call (torch overhead for a single
observation), which dominates the env when the *opponent* is a network
(self-play, PSRO). `NumpyPolicy` copies the actor weights once and runs the
forward pass in numpy. It is picklable (no torch objects), so snapshot pools
can be shipped to SubprocVecEnv workers cheaply.

The action distribution is identical to sb3-contrib's MaskableCategorical:
logits of illegal actions are replaced by -1e8, then softmax. deterministic=True
takes the argmax over legal actions.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from cambio.engine import CambioGame
from cambio.obs import OBS_DIM_HIST, encode, encoder

_ACTS = {"Tanh": np.tanh, "ReLU": lambda x: np.maximum(x, 0.0)}


class NumpyPolicy:
    def __init__(self, weights: list[tuple[np.ndarray, np.ndarray]], activation: str,
                 deterministic: bool = False, seed: Optional[int] = None, name: str = "nn"):
        self.weights = weights          # hidden layers then the action head
        self.activation = activation
        self.deterministic = deterministic
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.encode = encoder(weights[0][0].shape[0] == OBS_DIM_HIST)

    @classmethod
    def from_model(cls, model, deterministic: bool = False, seed: Optional[int] = None,
                   name: str = "nn") -> "NumpyPolicy":
        import torch.nn as nn
        pol = model.policy
        if not pol.share_features_extractor and not isinstance(
                pol.pi_features_extractor, type(pol.features_extractor)):
            raise NotImplementedError
        layers, act = [], None
        for mod in pol.mlp_extractor.policy_net:
            if isinstance(mod, nn.Linear):
                layers.append((mod.weight.detach().cpu().numpy().astype(np.float32).T.copy(),
                               mod.bias.detach().cpu().numpy().astype(np.float32).copy()))
            else:
                act = type(mod).__name__
        head = pol.action_net
        layers.append((head.weight.detach().cpu().numpy().astype(np.float32).T.copy(),
                       head.bias.detach().cpu().numpy().astype(np.float32).copy()))
        if act is not None and act not in _ACTS:
            raise NotImplementedError(f"activation {act}")
        return cls(layers, act or "Tanh", deterministic, seed, name)

    def with_mode(self, deterministic: bool, seed: Optional[int] = None) -> "NumpyPolicy":
        return NumpyPolicy(self.weights, self.activation, deterministic, seed, self.name)

    # ------------------------------------------------------------------
    def logits(self, obs: np.ndarray) -> np.ndarray:
        h = obs.astype(np.float32, copy=False)
        f = _ACTS[self.activation]
        for W, b in self.weights[:-1]:
            h = f(h @ W + b)
        W, b = self.weights[-1]
        return (h @ W + b).astype(np.float64)

    def probs(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        z = np.where(mask, self.logits(obs), -1e8)
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        if self.deterministic:
            z = np.where(mask, self.logits(obs), -np.inf)
            return int(np.argmax(z))
        p = self.probs(obs, mask)
        # inverse-CDF sampling (faster than rng.choice for small vectors)
        a = int(np.searchsorted(np.cumsum(p), self.rng.random() * p.sum(), side="right"))
        a = min(a, len(p) - 1)
        if not mask[a]:                 # numerical edge case: fall back to argmax
            a = int(np.argmax(p))
        return a

    def __call__(self, game: CambioGame, p: int) -> int:
        return self.act(self.encode(game, p), game.legal_mask())

    def __repr__(self) -> str:
        return f"NumpyPolicy({self.name}, det={self.deterministic})"


def fast_policy(model, deterministic: bool = False, seed: Optional[int] = None,
                name: str = "nn"):
    """Numpy actor for any model trained here (MLP or equivariant policy)."""
    from claude_MLP_agent.rl.equivariant import EquivariantPolicy, EquivNumpyPolicy
    if isinstance(model.policy, EquivariantPolicy):
        return EquivNumpyPolicy.from_model(model, deterministic, seed, name)
    return NumpyPolicy.from_model(model, deterministic, seed, name)
