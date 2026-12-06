"""Stage 1 hyperparameter sweep: one-at-a-time variations around a base
config (+ several seeds of the base), run as parallel processes.

    python -m claude_MLP_agent.rl.sweep_br --steps 4000000 --parallel 10
Results: results/br/<run>/..., summary table results/br/sweep.csv + sweep.png
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from claude_MLP_agent.rl.common import REPO_ROOT, RESULTS

SWEEP = {
    "base_s0": [], "base_s1": ["--seed", "1"], "base_s2": ["--seed", "2"],
    "lr1e-4": ["--lr", "1e-4"], "lr1e-3": ["--lr", "1e-3"],
    "nsteps64": ["--n-steps", "64"], "nsteps1024": ["--n-steps", "1024"],
    "batch64": ["--batch-size", "64"], "batch1024": ["--batch-size", "1024"],
    "net64": ["--net-arch", "64,64"], "net512": ["--net-arch", "512,512"],
    "ent0": ["--ent-coef", "0.0"], "ent0.03": ["--ent-coef", "0.03"],
}

B = ["--batch-size", "1024"]
SWEEPS = {
    "sweep1": SWEEP,
    # sweep 2: base = batch 1024 (best of sweep 1); critic-focused variations
    "sweep2": {
        "B_s0": B, "B_s1": B + ["--seed", "1"],
        "B_lr1e-4": B + ["--lr", "1e-4"],
        "B_ent0.005": B + ["--ent-coef", "0.005"],
        "B_net64": B + ["--net-arch", "64,64"],
        "B_epochs4": B + ["--n-epochs", "4"],
        "B_vf512": B + ["--vf-arch", "512,512"],
        "B_vflr3": B + ["--vf-lr-mult", "3"],
        "B_vflr3_vf512": B + ["--vf-lr-mult", "3", "--vf-arch", "512,512"],
        "B_lam1.0": B + ["--gae-lambda", "1.0"],
        "B_lam0.8": B + ["--gae-lambda", "0.8"],
    },
    # MLP vs permutation-equivariant policy at the best sweep-2 settings
    "equiv": {
        "E_mlp_s0": B + ["--n-epochs", "4"],
        "E_mlp_s1": B + ["--n-epochs", "4", "--seed", "1"],
        "E_eq_s0": B + ["--n-epochs", "4", "--policy", "equiv"],
        "E_eq_s1": B + ["--n-epochs", "4", "--policy", "equiv", "--seed", "1"],
        "E_eq_small": B + ["--n-epochs", "4", "--policy", "equiv", "--d-slot", "32", "--d-ctx", "64"],
    },
}


def run_one(name, extra, steps, out):
    log = os.path.join(out, name, "train.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [sys.executable, "-m", "claude_MLP_agent.rl.train_br", "--steps", str(steps), "--run-name", name,
           "--out", out] + extra
    t = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO_ROOT,
                             env={**os.environ, "PYTHONWARNINGS": "ignore"})
    print(f"{name:12s} rc={rc} {time.time() - t:6.0f}s", flush=True)
    return name, rc


def summarise(out, names):
    import pandas as pd
    rows = []
    for n in names:
        p = os.path.join(out, n, "final.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p))
        row = dict(run=n, steps=s["steps"], train_s=s["train_seconds"])
        for k, v in s["final"].items():
            row[k] = v["mean"]; row[k + "_se"] = v["se"]
        curve = pd.read_csv(os.path.join(out, n, "curve.csv"))
        row["steps_to_0"] = next((int(r.steps) for r in curve.itertuples()
                                  if r.heuristic_sto > 0), None)
        if "explained_variance" in curve:
            row["EV_last1M"] = float(curve[curve.steps > curve.steps.max() - 1e6]
                                     .explained_variance.mean())
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def plot(out, df, tag="sweep"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, n in enumerate(df.run):
        c = pd.read_csv(os.path.join(out, n, "curve.csv"))
        ls = "-" if n.startswith(("base", "B_s")) else "--"
        axes[0].plot(c.steps, c.heuristic_sto, ls, label=n, color=f"C{i % 10}",
                     lw=2 if n.startswith(("base", "B_s")) else 1)
    axes[0].axhline(0, color="k", lw=0.6); axes[0].grid(alpha=0.3)
    axes[0].set_xlabel("steps"); axes[0].set_ylabel("payoff vs heuristic (stochastic, 1000 deals)")
    axes[0].legend(fontsize=7, ncol=2)
    d = df.sort_values("heuristic_sto")
    y = range(len(d))
    axes[1].errorbar(d.heuristic_sto, y, xerr=2 * d.heuristic_sto_se, fmt="o", label="stochastic")
    axes[1].errorbar(d.heuristic_det, [v + 0.25 for v in y], xerr=2 * d.heuristic_det_se,
                     fmt="s", ms=4, label="deterministic")
    axes[1].set_yticks(list(y)); axes[1].set_yticklabels(d.run)
    axes[1].set_xlabel("final payoff vs heuristic (5000 deals, ±2 se)")
    axes[1].axvline(0, color="k", lw=0.6); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"{tag}.png"), dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4_000_000)
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(RESULTS, "br"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--sweep", default="sweep1", choices=list(SWEEPS))
    ap.add_argument("--summarise-only", action="store_true")
    args = ap.parse_args()
    sw = SWEEPS[args.sweep]
    names = args.only or list(sw)
    if not args.summarise_only:
        with ThreadPoolExecutor(args.parallel) as ex:
            list(ex.map(lambda n: run_one(n, sw[n], args.steps, args.out), names))
    df = summarise(args.out, list(sw))
    df.to_csv(os.path.join(args.out, f"{args.sweep}.csv"), index=False)
    plot(args.out, df, args.sweep)
    cols = ["run", "heuristic_sto", "heuristic_sto_se", "heuristic_det", "heuristic_det_se",
            "random_sto", "steps_to_0", "train_s"] + (["EV_last1M"] if "EV_last1M" in df else [])
    print(df[cols].round(3).to_string(index=False))
