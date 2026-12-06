"""Stage 1: MaskablePPO best response to a fixed HeuristicPolicy.

The agent's seat is random each episode. Every --eval-every steps the policy is
evaluated (stochastic and deterministic) against the training heuristic and the
random bot with play_match deals; the curve goes to results/br/<run>/curve.csv.

    python -m claude_MLP_agent.rl.train_br --steps 3000000 --seed 0 --run-name base
"""
from __future__ import annotations

import argparse
import json
import os
import time

from cambio.policies import HeuristicPolicy, RandomPolicy
from claude_MLP_agent.rl.common import MODELS, RESULTS, make_vec_env, save_run_config
from claude_MLP_agent.rl.eval_utils import fmt, par_play_match
from claude_MLP_agent.rl.fast_policy import fast_policy
from claude_MLP_agent.rl.train import EvalCallback, PPOConfig, add_dataclass_args, build_model, \
    dataclass_from_args, plot_curves


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out", default=os.path.join(RESULTS, "br"))
    # opponent (HeuristicPolicy parameters)
    ap.add_argument("--opp-call-threshold", type=float, default=8.0)
    ap.add_argument("--opp-call-margin", type=float, default=3.0)
    ap.add_argument("--opp-replace-below", type=float, default=5.0)
    ap.add_argument("--opp-no-abilities", action="store_true")
    # evaluation
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--eval-deals", type=int, default=1000)
    ap.add_argument("--final-deals", type=int, default=5000)
    ap.add_argument("--eval-workers", type=int, default=1)
    add_dataclass_args(ap, PPOConfig)
    args = ap.parse_args(argv)
    cfg = dataclass_from_args(PPOConfig, args)

    run = args.run_name or f"br_s{args.seed}_{time.strftime('%m%d_%H%M%S')}"
    run_dir = os.path.join(args.out, run)
    os.makedirs(run_dir, exist_ok=True)
    opponent = HeuristicPolicy(args.opp_call_threshold, args.opp_call_margin,
                               args.opp_replace_below, not args.opp_no_abilities)
    save_run_config(run_dir, dict(stage="1-best-response", args=vars(args),
                                  ppo=cfg.__dict__, opponent=repr(opponent)))

    venv = make_vec_env(cfg.n_envs, seed=args.seed, subproc=False, opponent=opponent,
                        hist=cfg.hist)
    model = build_model(cfg, venv, seed=args.seed)
    bench = {"heuristic": opponent, "random": RandomPolicy(12345)}
    cb = EvalCallback(bench, args.eval_every, args.eval_deals,
                      os.path.join(run_dir, "curve.csv"), workers=args.eval_workers)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    train_s = time.time() - t0

    os.makedirs(os.path.join(MODELS, "br"), exist_ok=True)
    model_path = os.path.join(MODELS, "br", run)
    model.save(model_path + ".zip")       # explicit suffix: SB3 skips it if the name has a "."

    # final evaluation on fresh deals (seed different from the curve evals)
    pol = fast_policy(model, seed=777)
    final = {}
    for name, opp in bench.items():
        for tag, det in (("sto", False), ("det", True)):
            r = par_play_match(pol.with_mode(det, 777), opp, args.final_deals, seed=20_000,
                               workers=args.eval_workers)
            final[f"{name}_{tag}"] = dict(mean=r.mean, se=r.stderr, w=r.wins, d=r.draws,
                                          l=r.losses, n=r.n_games)
            print(f"FINAL vs {name:9s} ({tag}): {fmt(r)}   {r}")
    summary = dict(run=run, steps=args.steps, train_seconds=round(train_s, 1),
                   steps_per_s=round(args.steps / train_s), model=model_path + ".zip",
                   final=final, ppo=cfg.__dict__, seed=args.seed)
    with open(os.path.join(run_dir, "final.json"), "w") as f:
        json.dump(summary, f, indent=2)
    plot_curves(os.path.join(run_dir, "curve.csv"), os.path.join(run_dir, "curve.png"),
                title=f"BR vs {opponent!r}"[:90])
    venv.close()
    return summary


if __name__ == "__main__":
    main()
