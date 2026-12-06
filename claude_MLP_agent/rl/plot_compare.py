"""Overlay learning curves of several runs vs steps and vs wall time.

    python -m claude_MLP_agent.rl.plot_compare results/br/E_mlp_s0 results/br/E_eq_s0 ... --out fig.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--metric", default="heuristic_sto")
ap.add_argument("--out", required=True)
ap.add_argument("--title", default="")
args = ap.parse_args()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
groups = {}
for r in args.runs:
    name = os.path.basename(r.rstrip("/"))
    g = name.rsplit("_s", 1)[0]
    groups.setdefault(g, len(groups))
    c = pd.read_csv(os.path.join(r, "curve.csv"))
    col = f"C{groups[g]}"
    axes[0].plot(c.steps / 1e6, c[args.metric], color=col, label=name)
    axes[0].fill_between(c.steps / 1e6, c[args.metric] - 2 * c[args.metric + "_se"],
                         c[args.metric] + 2 * c[args.metric + "_se"], color=col, alpha=0.08, lw=0)
    axes[1].plot(c.wall_s / 60, c[args.metric], color=col, label=name)
    axes[2].plot(c.steps / 1e6, c.explained_variance, color=col, label=name)
for ax, xl in zip(axes, ["steps (M)", "wall time (min, 5 runs in parallel)", "steps (M)"]):
    ax.set_xlabel(xl); ax.grid(alpha=0.3)
axes[0].set_ylabel(f"payoff vs heuristic ({args.metric}, ±2se)")
axes[1].set_ylabel("payoff vs heuristic")
axes[2].set_ylabel("critic explained variance (training, λ-returns)")
for ax in axes[:2]:
    ax.axhline(0, color="k", lw=0.6); ax.set_ylim(-0.15, 0.35)
axes[0].legend(fontsize=8)
fig.suptitle(args.title)
fig.tight_layout(); fig.savefig(args.out, dpi=130)
