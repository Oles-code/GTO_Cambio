import numpy as np
import pytest

torch = pytest.importorskip("torch")
sb3c = pytest.importorskip("sb3_contrib")

from cambio.env import CambioEnv
from cambio.policies import HeuristicPolicy
from claude_MLP_agent.rl.fast_policy import NumpyPolicy


@pytest.mark.parametrize("arch,act", [([64, 64], torch.nn.Tanh), ([128, 32], torch.nn.ReLU)])
def test_numpy_policy_matches_torch(arch, act):
    env = CambioEnv(opponent=HeuristicPolicy())
    model = sb3c.MaskablePPO("MlpPolicy", env, seed=0, device="cpu",
                             policy_kwargs=dict(net_arch=arch, activation_fn=act))
    # perturb weights so the test is not dominated by near-uniform init
    with torch.no_grad():
        for p in model.policy.parameters():
            p.add_(0.3 * torch.randn_like(p))
    fast = NumpyPolicy.from_model(model)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    for _ in range(300):
        mask = env.action_masks()
        t_obs = torch.as_tensor(obs[None])
        with torch.no_grad():
            dist = model.policy.get_distribution(t_obs, action_masks=mask[None])
            p_torch = dist.distribution.probs.numpy()[0]
            a_det, _ = model.predict(obs, action_masks=mask, deterministic=True)
        p_np = fast.probs(obs, mask)
        assert np.allclose(p_np, p_torch, atol=1e-5)
        assert fast.with_mode(True).act(obs, mask) == int(a_det)
        a = fast.act(obs, mask)
        assert mask[a]
        obs, r, done, _, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
        if done:
            obs, _ = env.reset()


def test_numpy_policy_sampling_frequencies():
    env = CambioEnv(opponent=HeuristicPolicy())
    model = sb3c.MaskablePPO("MlpPolicy", env, seed=1, device="cpu")
    fast = NumpyPolicy.from_model(model, seed=0)
    obs, _ = env.reset(seed=3)
    mask = env.action_masks()
    p = fast.probs(obs, mask)
    n = 20000
    counts = np.bincount([fast.act(obs, mask) for _ in range(n)], minlength=len(p))
    assert np.all(np.abs(counts / n - p) < 4 * np.sqrt(p * (1 - p) / n) + 1e-9)


def test_cambio_ppo_vf_lr_mult_and_save_load(tmp_path):
    from claude_MLP_agent.rl.train import PPOConfig, build_model, load_model
    from claude_MLP_agent.rl.common import make_vec_env
    venv = make_vec_env(2, seed=0, subproc=False, opponent=HeuristicPolicy())
    m = build_model(PPOConfig(n_steps=64, batch_size=64, n_envs=2, vf_lr_mult=3.0,
                              net_arch="32,32", vf_arch="48,48"), venv, seed=0)
    m.learn(256)
    groups = m.policy.optimizer.param_groups
    assert len(groups) == 2 and np.isclose(groups[1]["lr"], 3 * groups[0]["lr"])
    n_vf = sum(p.numel() for p in groups[1]["params"])
    assert n_vf == sum(p.numel() for p in m.policy.mlp_extractor.value_net.parameters()) \
        + sum(p.numel() for p in m.policy.value_net.parameters())
    m.save(tmp_path / "m")
    m2 = load_model(str(tmp_path / "m.zip"))
    assert m2.vf_lr_mult == 3.0 and len(m2.policy.optimizer.param_groups) == 2
    obs = np.zeros((1, m.observation_space.shape[0]), dtype=np.float32)
    with torch.no_grad():
        assert torch.allclose(m.policy.predict_values(torch.as_tensor(obs)),
                              m2.policy.predict_values(torch.as_tensor(obs)))
