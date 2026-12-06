import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cambio.engine import MAX_SLOTS, OPP0, OWN0
from cambio.env import CambioEnv
from cambio.obs import SLOT_DIM
from cambio.policies import HeuristicPolicy
from claude_MLP_agent.rl.common import make_vec_env
from claude_MLP_agent.rl.equivariant import EquivariantPolicy, EquivNumpyPolicy, PEND_OPP_SL, PEND_OWN_SL
from claude_MLP_agent.rl.fast_policy import fast_policy
from claude_MLP_agent.rl.train import PPOConfig, build_model, load_model


def _model(n_envs=2):
    venv = make_vec_env(n_envs, seed=0, subproc=False, opponent=HeuristicPolicy())
    m = build_model(PPOConfig(policy="equiv", n_steps=64, batch_size=64, n_envs=n_envs,
                              d_slot=16, d_ctx=32), venv, seed=0)
    with torch.no_grad():                       # make outputs non-trivial
        for p in m.policy.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return m


def _states(n=200):
    env, h, out = CambioEnv(opponent=HeuristicPolicy()), HeuristicPolicy(), []
    obs, _ = env.reset(seed=0)
    while len(out) < n:
        out.append((obs, env.action_masks()))
        obs, _, d, _, _ = env.step(h(env.game, env.seat))
        if d:
            obs, _ = env.reset()
    return out


def _permute(obs, side, perm):
    """Permute the slots of one hand (side 0 own, 1 opp) incl. pending one-hot."""
    o = obs.copy()
    base = side * MAX_SLOTS * SLOT_DIM
    blk = obs[base:base + MAX_SLOTS * SLOT_DIM].reshape(MAX_SLOTS, SLOT_DIM)
    o[base:base + MAX_SLOTS * SLOT_DIM] = blk[perm].ravel()
    sl = PEND_OWN_SL if side == 0 else PEND_OPP_SL
    o[sl] = obs[sl][perm]
    return o


def test_equivariance_and_value_invariance():
    m = _model()
    rng = np.random.default_rng(0)
    for obs, _ in _states(100):
        for side, a0 in ((0, OWN0), (1, OPP0)):
            perm = rng.permutation(MAX_SLOTS)
            o2 = _permute(obs, side, perm)
            with torch.no_grad():
                t = torch.as_tensor(np.stack([obs, o2]))
                lat_pi, lat_vf = m.policy.mlp_extractor(t)
                v = m.policy.value_net(lat_vf)
            l1, l2 = lat_pi[0].numpy(), lat_pi[1].numpy()
            assert np.allclose(l2[a0:a0 + MAX_SLOTS], l1[a0:a0 + MAX_SLOTS][perm], atol=1e-5)
            other = np.r_[0:a0, a0 + MAX_SLOTS:len(l1)]
            assert np.allclose(l1[other], l2[other], atol=1e-5)
            assert torch.allclose(v[0], v[1], atol=1e-5)


def test_numpy_copy_matches_torch(tmp_path):
    m = _model()
    fast = fast_policy(m)
    assert isinstance(fast, EquivNumpyPolicy)
    for obs, mask in _states(150):
        with torch.no_grad():
            dist = m.policy.get_distribution(torch.as_tensor(obs[None]), action_masks=mask[None])
            p = dist.distribution.probs.numpy()[0]
        assert np.allclose(fast.probs(obs, mask), p, atol=1e-5)
        assert mask[fast.act(obs, mask)]


def _hist_model(n_envs=2):
    venv = make_vec_env(n_envs, seed=0, subproc=False, opponent=HeuristicPolicy(), hist=True)
    m = build_model(PPOConfig(policy="equiv", n_steps=64, batch_size=64, n_envs=n_envs,
                              d_slot=16, d_ctx=32, hist=True), venv, seed=0)
    with torch.no_grad():
        for p in m.policy.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return m


def _hist_states(n=150):
    env, h, out = CambioEnv(opponent=HeuristicPolicy(), hist=True), HeuristicPolicy(), []
    obs, _ = env.reset(seed=0)
    while len(out) < n:
        out.append((obs, env.action_masks()))
        obs, _, d, _, _ = env.step(h(env.game, env.seat))
        if d:
            obs, _ = env.reset()
    return out


def test_hist_numpy_matches_torch_and_equivariance(tmp_path):
    from cambio.obs import HIST_DIM, OBS_DIM
    m = _hist_model()
    fast = fast_policy(m)
    assert fast.hist
    rng = np.random.default_rng(1)
    for obs, mask in _hist_states():
        with torch.no_grad():
            dist = m.policy.get_distribution(torch.as_tensor(obs[None]), action_masks=mask[None])
            p = dist.distribution.probs.numpy()[0]
        assert np.allclose(fast.probs(obs, mask), p, atol=1e-5)
        # permuting own slots (incl. their history rows) permutes the OWN logits
        perm = rng.permutation(MAX_SLOTS)
        o2 = _permute(obs, 0, perm)
        hb = obs[OBS_DIM:OBS_DIM + MAX_SLOTS * HIST_DIM].reshape(MAX_SLOTS, HIST_DIM)
        o2[OBS_DIM:OBS_DIM + MAX_SLOTS * HIST_DIM] = hb[perm].ravel()
        with torch.no_grad():
            lat = m.policy.mlp_extractor.policy_net(torch.as_tensor(np.stack([obs, o2]))).numpy()
        assert np.allclose(lat[1][OWN0:OWN0 + MAX_SLOTS], lat[0][OWN0:OWN0 + MAX_SLOTS][perm],
                           atol=1e-5)
    m.learn(256)
    m.save(tmp_path / "h")
    m2 = load_model(str(tmp_path / "h.zip"))
    assert m2.policy.hist
    obs, mask = _hist_states(1)[0]
    assert np.allclose(fast_policy(m).probs(obs, mask), fast_policy(m2).probs(obs, mask))
    # as a game opponent it encodes its own (hist) observation
    from cambio.evaluate import play_match
    play_match(fast_policy(m2), HeuristicPolicy(), n_deals=5, seed=0)


def test_train_save_load(tmp_path):
    m = _model()
    m.learn(256)
    m.save(tmp_path / "e")
    m2 = load_model(str(tmp_path / "e.zip"))
    assert isinstance(m2.policy, EquivariantPolicy)
    obs, mask = _states(1)[0]
    assert np.allclose(fast_policy(m).probs(obs, mask), fast_policy(m2).probs(obs, mask))
