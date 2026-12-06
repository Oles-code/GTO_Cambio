"""Permutation-equivariant actor-critic for Cambio (custom SB3 policy).

The flat observation (cambio/obs.py) is split into per-slot features for the
12 own and 12 opponent slots plus global features. A single slot encoder phi
(shared across all 24 slots, with an own/opp flag) embeds each slot; masked
mean+max pooling gives a summary of each hand; a context MLP combines the
summaries with the global features. Then

    logit OWN(i) = psi_own([phi(slot_i), context])
    logit OPP(j) = psi_opp([phi(slot_j), context])
    logits DRAW/CALL/DISCARD/USE/SKIP = Linear(context)
    value = Linear(context')   (separate network with the same architecture)

Permuting the slots of a hand permutes the corresponding logits and leaves the
value unchanged. The pending-Jack/Queen slot one-hots are moved into the slot
features so this holds exactly.

Use:  MaskablePPO(EquivariantPolicy, env, policy_kwargs=dict(d_slot=64, d_ctx=128))
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from cambio.engine import MAX_SLOTS, N_ACTIONS, N_PHASES, N_TYPES, OPP0, OWN0, TYPE_VALUE
from cambio.obs import HIST_DIM, OBS_DIM, SLOT_DIM, encoder
from claude_MLP_agent.rl.fast_policy import NumpyPolicy

# ---- observation layout (must match cambio/obs.py) ----
_HAND = MAX_SLOTS * SLOT_DIM
OWN_SL = slice(0, _HAND)
OPP_SL = slice(_HAND, 2 * _HAND)
_p = 2 * _HAND
DRAWN_SL = slice(_p, _p + N_TYPES); _p += N_TYPES
PEND_OWN_SL = slice(_p, _p + MAX_SLOTS); _p += MAX_SLOTS
PEND_OPP_SL = slice(_p, _p + MAX_SLOTS); _p += MAX_SLOTS
REST_SL = slice(_p, OBS_DIM)           # phase, discard counts, top, scalars, estimates
MU_IDX = _p + N_PHASES + 2 * N_TYPES + 7   # unseen_mean / 10
assert OBS_DIM - _p == N_PHASES + 2 * N_TYPES + 8 + 2
N_GLOBAL = N_TYPES + (OBS_DIM - _p)    # drawn + rest
SLOT_IN = SLOT_DIM + 3                  # + pending flag, est. value, side flag
HIST_SL = slice(OBS_DIM, OBS_DIM + 2 * MAX_SLOTS * HIST_DIM)   # encode_hist block
_VALS = torch.tensor(TYPE_VALUE, dtype=torch.float32) / 10.0
_VALS_NP = (TYPE_VALUE / 10.0).astype(np.float32)
_SIDE_NP = np.r_[np.zeros(MAX_SLOTS), np.ones(MAX_SLOTS)].astype(np.float32)


def split_obs(obs: torch.Tensor, hist: bool = False):
    """-> slots (B, 24, SLOT_IN [+ HIST_DIM]), present (B, 24), global (B, N_GLOBAL)."""
    B = obs.shape[0]
    own = obs[:, OWN_SL].reshape(B, MAX_SLOTS, SLOT_DIM)
    opp = obs[:, OPP_SL].reshape(B, MAX_SLOTS, SLOT_DIM)
    mu = obs[:, MU_IDX:MU_IDX + 1]                                   # (B,1), already /10
    def feats(h, pend, side):
        known = h[:, :, 1:2]
        est = known * (h[:, :, 3:] @ _VALS.to(h.device))[..., None] + (1 - known) * mu[:, None, :]
        est = est * h[:, :, 0:1]                                     # 0 for empty slots
        return torch.cat([h, pend[..., None], est, torch.full_like(est, side)], dim=2)
    slots = torch.cat([feats(own, obs[:, PEND_OWN_SL], 0.0),
                       feats(opp, obs[:, PEND_OPP_SL], 1.0)], dim=1)
    if hist:
        slots = torch.cat([slots, obs[:, HIST_SL].reshape(B, 2 * MAX_SLOTS, HIST_DIM)], dim=2)
    present = torch.cat([own[:, :, 0], opp[:, :, 0]], dim=1)
    glob = torch.cat([obs[:, DRAWN_SL], obs[:, REST_SL]], dim=1)
    return slots, present, glob


def _mlp(sizes, act):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    return nn.Sequential(*layers)


def _pool(e, m):
    """masked mean and max over slots. e (B,S,D), m (B,S) -> (B, 2D)."""
    m3 = m[..., None]
    n = m3.sum(1).clamp(min=1.0)
    mean = (e * m3).sum(1) / n
    mx = (e * m3 + (m3 - 1) * 1e4).max(1).values
    mx = torch.where(m3.sum(1) > 0, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=1)


class EquivNet(nn.Module):
    def __init__(self, d_slot=64, d_ctx=128, policy=True, act=nn.ReLU, hist=False):
        super().__init__()
        self.policy = policy
        self.hist = hist
        self.phi = _mlp([SLOT_IN + (HIST_DIM if hist else 0), d_slot, d_slot], act)
        self.ctx = _mlp([N_GLOBAL + 4 * d_slot, d_ctx, d_ctx], act)
        if policy:
            self.psi_own = nn.Sequential(_mlp([d_slot + d_ctx, d_ctx], act), nn.Linear(d_ctx, 1))
            self.psi_opp = nn.Sequential(_mlp([d_slot + d_ctx, d_ctx], act), nn.Linear(d_ctx, 1))
            self.global_head = nn.Linear(d_ctx, OWN0)
        self.out_dim = N_ACTIONS if policy else d_ctx

    def forward(self, obs):
        slots, present, glob = split_obs(obs, self.hist)
        e = self.phi(slots)                                          # (B, 24, d_slot)
        S = MAX_SLOTS
        c = self.ctx(torch.cat([glob, _pool(e[:, :S], present[:, :S]),
                                _pool(e[:, S:], present[:, S:])], dim=1))
        if not self.policy:
            return c
        cs = c[:, None, :].expand(-1, S, -1)
        l_own = self.psi_own(torch.cat([e[:, :S], cs], dim=2)).squeeze(2)
        l_opp = self.psi_opp(torch.cat([e[:, S:], cs], dim=2)).squeeze(2)
        return torch.cat([self.global_head(c), l_own, l_opp], dim=1)


class EquivExtractor(nn.Module):
    def __init__(self, d_slot, d_ctx, d_slot_vf, d_ctx_vf, hist=False):
        super().__init__()
        self.policy_net = EquivNet(d_slot, d_ctx, policy=True, hist=hist)
        self.value_net = EquivNet(d_slot_vf, d_ctx_vf, policy=False, hist=hist)
        self.latent_dim_pi = N_ACTIONS
        self.latent_dim_vf = d_ctx_vf

    def forward(self, x):
        return self.policy_net(x), self.value_net(x)

    def forward_actor(self, x):
        return self.policy_net(x)

    def forward_critic(self, x):
        return self.value_net(x)


class EquivariantPolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, d_slot=64, d_ctx=128, d_slot_vf=None, d_ctx_vf=None,
                 hist=False, **kw):
        self.d = (d_slot, d_ctx, d_slot_vf or d_slot, d_ctx_vf or d_ctx)
        self.hist = hist
        kw.setdefault("ortho_init", True)
        super().__init__(*args, **kw)

    def _get_constructor_parameters(self) -> dict:
        data = super()._get_constructor_parameters()
        data.update(d_slot=self.d[0], d_ctx=self.d[1], d_slot_vf=self.d[2], d_ctx_vf=self.d[3],
                    hist=self.hist)
        return data

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = EquivExtractor(*self.d, hist=self.hist)

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        self.action_net = nn.Identity()         # logits come straight from the extractor
        pn = self.mlp_extractor.policy_net      # small init for the output layers
        for head in (pn.psi_own[-1], pn.psi_opp[-1], pn.global_head):
            nn.init.orthogonal_(head.weight, gain=0.01); nn.init.zeros_(head.bias)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)


# ---------------------------------------------------------------- numpy copy
class EquivNumpyPolicy(NumpyPolicy):
    """Pure-numpy actor for EquivariantPolicy models (same sampling and
    interface as NumpyPolicy; only `logits` differs)."""

    def __init__(self, params: dict, deterministic=False, seed=None, name="equiv"):
        self.P = params
        self.deterministic = deterministic
        self.name = name
        self.rng = np.random.default_rng(seed)
        # history-aware networks have a wider slot encoder input
        self.hist = params["phi.0.weight"].shape[1] == SLOT_IN + HIST_DIM
        self.encode = encoder(self.hist)

    @classmethod
    def from_model(cls, model, deterministic=False, seed=None, name="equiv"):
        sd = model.policy.mlp_extractor.policy_net.state_dict()
        return cls({k: v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items()},
                   deterministic, seed, name)

    def with_mode(self, deterministic, seed=None):
        return EquivNumpyPolicy(self.P, deterministic, seed, self.name)

    def _prep(self):
        """Pre-transposed weights (computed lazily, not pickled twice)."""
        P = self.P
        T = {}
        for k in ("phi.0", "phi.2", "ctx.0", "ctx.2", "global_head"):
            T[k] = (np.ascontiguousarray(P[k + ".weight"].T), P[k + ".bias"])
        for k in ("psi_own", "psi_opp"):
            W = P[f"{k}.0.0.weight"]
            d = P["phi.2.weight"].shape[0]
            T[k] = (np.ascontiguousarray(W[:, :d].T), np.ascontiguousarray(W[:, d:].T),
                    P[f"{k}.0.0.bias"], P[f"{k}.1.weight"][0], float(P[f"{k}.1.bias"][0]))
        self._T = T
        return T

    def __getstate__(self):
        d = dict(self.__dict__); d.pop("_T", None)
        return d

    def logits(self, obs: np.ndarray) -> np.ndarray:
        """Logits for all actions; slot logits of EMPTY slots are left at 0
        (those actions are always illegal, so probabilities are unaffected)."""
        T = self.__dict__.get("_T") or self._prep()
        S = MAX_SLOTS
        o = obs.astype(np.float32, copy=False)
        hands = o[:2 * _HAND].reshape(2 * S, SLOT_DIM)
        present = hands[:, 0] > 0
        idx = np.flatnonzero(present)
        h = hands[idx]
        known = h[:, 1]
        est = known * (h[:, 3:] @ _VALS_NP) + (1 - known) * o[MU_IDX]
        pend = np.concatenate([o[PEND_OWN_SL], o[PEND_OPP_SL]])[idx]
        slots = np.column_stack([h, pend, est, _SIDE_NP[idx]])
        if self.hist:
            slots = np.column_stack([slots, o[HIST_SL].reshape(2 * S, HIST_DIM)[idx]])
        W, b = T["phi.0"]; e = np.maximum(slots @ W + b, 0)
        W, b = T["phi.2"]; e = np.maximum(e @ W + b, 0)
        own_m = idx < S
        d = e.shape[1] if len(e) else T["phi.2"][1].shape[0]
        def pool(ee):
            if len(ee) == 0:
                return np.zeros(2 * d)
            return np.concatenate([ee.mean(0), ee.max(0)])
        c = np.concatenate([o[DRAWN_SL], o[REST_SL], pool(e[own_m]), pool(e[~own_m])])
        W, b = T["ctx.0"]; c = np.maximum(c @ W + b, 0)
        W, b = T["ctx.2"]; c = np.maximum(c @ W + b, 0)
        W, b = T["global_head"]
        out = np.zeros(N_ACTIONS, dtype=np.float64)
        out[:OWN0] = c @ W + b
        for key, m, base in (("psi_own", own_m, OWN0), ("psi_opp", ~own_m, OPP0 - S)):
            if m.any():
                Ws, Wc, b1, w2, b2 = T[key]
                hh = np.maximum(e[m] @ Ws + (c @ Wc + b1), 0)
                out[base + idx[m]] = hh @ w2 + b2
        return out
