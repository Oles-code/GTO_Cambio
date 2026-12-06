"""Stage 3: PSRO (double oracle with an RL best-response step).

Population starts as a grid of HeuristicPolicy parameters. Each iteration:
  1. complete the meta-game payoff matrix M (only NEW cells are simulated;
     cell (j, k), j < k, is play_match(member_j, member_k, n_deals, seed) with the
     same seed/orientation as cambio.evaluate.payoff_matrix, so the initial
     heuristic block is computed with payoff_matrix() itself),
  2. sigma, v = solve_zero_sum(M),
  3. train a MaskablePPO best response against MixturePolicy(sigma) (one member
     sampled per game), warm-started from --init,
  4. best-response gain = payoff of the new policy vs sigma (direct match,
     --gain-deals deals); also reported via the new row of M,
  5. add it to the population; stop if gain < 2 se or after --iters.
State (members, M, S, log) is saved after every step to results/psro/<run>/state.json
and the run can be resumed with --resume.

    python -m claude_MLP_agent.rl.psro --run-name psro_main --iters 8 --br-steps 4000000
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import time

import numpy as np

from cambio.evaluate import payoff_matrix, solve_zero_sum
from cambio.env import CambioEnv
from cambio.policies import HeuristicPolicy
from claude_MLP_agent.rl.benchmarks import benchmark_set
from claude_MLP_agent.rl.common import MODELS, RESULTS, make_vec_env_from, save_run_config
from claude_MLP_agent.rl.eval_utils import fmt, par_play_match
from claude_MLP_agent.rl.fast_policy import fast_policy
from claude_MLP_agent.rl.mixture import MixturePolicy
from claude_MLP_agent.rl.train import EvalCallback, PPOConfig, add_dataclass_args, build_model, \
    dataclass_from_args, load_model, plot_curves

DEFAULT_INIT = os.path.join(MODELS, "selfplay", "sp_main", "final.zip")


# ---------------------------------------------------------------- members
def heuristic_grid():
    return [dict(name=f"H{t}-{m}-{th}", kind="heuristic",
                 params=dict(call_threshold=t, call_margin=m, replace_unknown_below=th))
            for t, m, th in itertools.product([5, 8, 11], [0, 3], [4, 6])]


_CACHE: dict = {}


def load_member(spec: dict, seed: int = 0):
    if spec["kind"] == "heuristic":
        return HeuristicPolicy(**spec["params"])
    key = spec["path"]
    if key not in _CACHE:
        _CACHE[key] = fast_policy(load_model(spec["path"]), seed=seed, name=spec["name"])
    return _CACHE[key]


def load_mixture(members: list[dict], weights, seed: int = 0) -> MixturePolicy:
    pols = [load_member(m, seed=i) for i, m in enumerate(members)]
    return MixturePolicy(pols, weights, seed=seed, names=[m["name"] for m in members])


# ---------------------------------------------------------------- matrix
def complete_matrix(state, n_deals, seed, workers):
    members = state["members"]
    n = len(members)
    M = np.full((n, n), np.nan); S = np.full((n, n), np.nan)
    old = np.array(state.get("M", [])) if state.get("M") else np.zeros((0, 0))
    olds = np.array(state.get("S", [])) if state.get("S") else np.zeros((0, 0))
    k0 = old.shape[0]
    M[:k0, :k0], S[:k0, :k0] = old, olds
    np.fill_diagonal(M, 0.0); np.fill_diagonal(S, 0.0)
    if k0 == 0:                                        # initial heuristic block
        pols = [load_member(m) for m in members]
        M, S = payoff_matrix(pols, n_deals=n_deals, seed=seed)
        return M, S
    pols = [load_member(m, seed=i) for i, m in enumerate(members)]
    for k in range(k0, n):
        for j in range(k):
            if np.isnan(M[j, k]):
                r = par_play_match(pols[j], pols[k], n_deals, seed=seed, workers=workers)
                M[j, k], M[k, j] = r.mean, -r.mean
                S[j, k] = S[k, j] = r.stderr
    return M, S


# ---------------------------------------------------------------- BR step
def train_best_response(mix: MixturePolicy, cfg: PPOConfig, steps: int, init: str | None,
                        seed: int, run_dir: str, model_path: str, eval_every: int,
                        eval_workers: int, subproc: bool = True):
    def env_fn(rank, mix=mix, seed=seed, hist=cfg.hist):
        m = copy.deepcopy(mix)
        m.reseed(seed * 1000 + rank)
        return CambioEnv(opponent_sampler=m.sample, hist=hist)

    venv = make_vec_env_from(env_fn, cfg.n_envs, seed=seed, subproc=subproc)
    if init:
        model = load_model(init)
        model.set_env(venv)
        model.ent_coef = cfg.ent_coef
        model.set_random_seed(seed)
    else:
        model = build_model(cfg, venv, seed=seed)
    cb = EvalCallback({"sigma": mix}, eval_every, 1000, os.path.join(run_dir, "curve.csv"),
                      workers=eval_workers, det_too=False)
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=True)
    model.save(model_path)
    venv.close()
    plot_curves(os.path.join(run_dir, "curve.csv"), os.path.join(run_dir, "curve.png"),
                title=os.path.basename(run_dir))
    return model


# ---------------------------------------------------------------- plots
def plot_progress(state, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = state["log"]
    if not log:
        return
    it = [r["iter"] for r in log]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    g = np.array([r["gain"] for r in log]); gs = np.array([r["gain_se"] for r in log])
    it_g = list(it)
    axes[0].errorbar(it_g, g, yerr=2 * gs, fmt="o-", capsize=3, label="direct match vs σ (±2se)")
    axes[0].plot(it_g, [r["gain_matrix"] for r in log], "s--", ms=4, label="from new row of M")
    axes[0].axhline(0, color="k", lw=0.6); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[0].set_xlabel("PSRO iteration"); axes[0].set_ylabel("best-response gain vs σ")
    names = [m["name"] for m in state["members"]]
    sigmas = [r["sigma"] for r in log]
    if "final" in state:                      # final mixture over the full population
        sigmas.append(state["final"]["sigma"]); it = it + [it[-1] + 1]
    W = np.zeros((len(sigmas), len(names)))
    for i, sg in enumerate(sigmas):
        W[i, :len(sg)] = sg
    used = W.max(0) > 0.01
    bottom = np.zeros(len(sigmas))
    cmap = plt.get_cmap("tab20")
    for c, j in enumerate(np.flatnonzero(used)):
        axes[1].bar(it, W[:, j], bottom=bottom, color=cmap(c % 20), label=names[j])
        bottom += W[:, j]
    axes[1].set_xlabel("PSRO iteration (last bar: final σ)"); axes[1].set_ylabel("σ (meta-strategy)")
    axes[1].legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1, 1))
    M = np.array(state["M"])
    lim = max(0.05, np.nanmax(np.abs(M)))
    im = axes[2].imshow(M, cmap="RdBu", vmin=-lim, vmax=lim)
    axes[2].set_xticks(range(len(names))); axes[2].set_xticklabels(names, rotation=90, fontsize=6)
    axes[2].set_yticks(range(len(names))); axes[2].set_yticklabels(names, fontsize=6)
    axes[2].set_title("meta-game payoff M (row vs column)", fontsize=9)
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "psro_progress.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def save_state(state, path):
    tmp = path + ".tmp"
    json.dump(state, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default="psro_main")
    ap.add_argument("--out", default=os.path.join(RESULTS, "psro"))
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--br-steps", type=int, default=4_000_000)
    ap.add_argument("--init", default=DEFAULT_INIT, help="warm start for each BR ('' = scratch)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--matrix-deals", type=int, default=2000)
    ap.add_argument("--gain-deals", type=int, default=4000)
    ap.add_argument("--bench-deals", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    ap.set_defaults(policy="equiv", batch_size=1024, n_epochs=4, ent_coef=0.005)
    add_dataclass_args(ap, PPOConfig)
    ap.set_defaults(policy="equiv", batch_size=1024, n_epochs=4, ent_coef=0.005)
    args = ap.parse_args(argv)
    cfg = dataclass_from_args(PPOConfig, args)

    run_dir = os.path.join(args.out, args.run_name)
    model_dir = os.path.join(MODELS, "psro", args.run_name)
    os.makedirs(run_dir, exist_ok=True); os.makedirs(model_dir, exist_ok=True)
    state_path = os.path.join(run_dir, "state.json")
    if args.resume and os.path.exists(state_path):
        state = json.load(open(state_path))
        print(f"resumed: {len(state['members'])} members, {len(state['log'])} iterations done")
    else:
        state = dict(members=heuristic_grid(), M=None, S=None, log=[])
        save_run_config(run_dir, dict(stage="3-psro", args=vars(args), ppo=cfg.__dict__))
    bench = benchmark_set()
    sp_final = os.path.join(MODELS, "selfplay", "sp_main", "final.zip")
    if os.path.exists(sp_final):
        bench["selfplay"] = fast_policy(load_model(sp_final), seed=4343, name="selfplay")
    sp_hist = os.path.join(MODELS, "selfplay", "sp_hist", "final.zip")
    if os.path.exists(sp_hist):
        bench["selfplay_hist"] = fast_policy(load_model(sp_hist), seed=4344, name="selfplay_hist")

    it = len(state["log"]) + 1
    while True:
        t0 = time.time()
        M, S = complete_matrix(state, args.matrix_deals, args.seed, args.workers)
        state["M"], state["S"] = M.tolist(), S.tolist()
        save_state(state, state_path)
        sigma, v = solve_zero_sum(M)
        names = [m["name"] for m in state["members"]]
        mix = load_mixture(state["members"], sigma, seed=args.seed + it)
        print(f"\n=== iter {it}: population {len(names)}, LP value {v:+.4f}, matrix {time.time()-t0:.0f}s")
        print("sigma:", {n: round(float(w), 3) for n, w in zip(names, sigma) if w > 1e-3}, flush=True)
        done_budget = it > args.iters
        # mixture vs benchmarks
        bres = {}
        for bn, bp in bench.items():
            r = par_play_match(mix, bp, args.bench_deals, seed=40_000, workers=args.workers)
            bres[bn] = (r.mean, r.stderr)
        print("sigma vs benchmarks:", {k: f"{m:+.3f}±{s:.3f}" for k, (m, s) in bres.items()},
              flush=True)
        if done_budget:
            state["final"] = dict(sigma=sigma.tolist(), value=v, names=names, bench=bres)
            save_state(state, state_path)
            break
        # best response
        t1 = time.time()
        name = f"BR{it}"
        br_dir = os.path.join(run_dir, name)
        os.makedirs(br_dir, exist_ok=True)
        path = os.path.join(model_dir, name + ".zip")
        model = train_best_response(mix, cfg, args.br_steps, args.init or None,
                                    seed=args.seed * 100 + it, run_dir=br_dir, model_path=path,
                                    eval_every=args.eval_every, eval_workers=args.workers)
        br_s = time.time() - t1
        br = fast_policy(model, seed=it, name=name)
        r = par_play_match(br, mix, args.gain_deals, seed=50_000 + it, workers=args.workers)
        rd = par_play_match(br.with_mode(True), mix, args.gain_deals, seed=50_000 + it,
                            workers=args.workers)
        state["members"].append(dict(name=name, kind="nn", path=path))
        M2, S2 = complete_matrix(state, args.matrix_deals, args.seed, args.workers)
        state["M"], state["S"] = M2.tolist(), S2.tolist()
        gain_matrix = float(M2[-1, :-1] @ sigma)
        row = dict(iter=it, pop_size=len(names), lp_value=v, sigma=sigma.tolist(),
                   support={n: float(w) for n, w in zip(names, sigma) if w > 1e-3},
                   gain=r.mean, gain_se=r.stderr, gain_det=rd.mean, gain_det_se=rd.stderr,
                   gain_matrix=gain_matrix, sigma_bench=bres, br_seconds=round(br_s),
                   iter_seconds=round(time.time() - t0))
        state["log"].append(row)
        save_state(state, state_path)
        plot_progress(state, run_dir)
        print(f"iter {it}: BR gain vs sigma {fmt(r)} (det {fmt(rd)}), via M {gain_matrix:+.3f}; "
              f"BR {br_s/60:.1f} min", flush=True)
        if r.mean < 2 * r.stderr:
            print("gain within 2 se of 0: stopping")
            args.iters = it                # one more pass computes the final sigma
        it += 1
    plot_progress(state, run_dir)
    print("final sigma:", {n: round(w, 3) for n, w in zip(state['final']['names'],
                                                       state['final']['sigma']) if w > 1e-3})


if __name__ == "__main__":
    main()
