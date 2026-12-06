"""Benchmark curves for a self-play run, grouped into panels.

    python -m claude_MLP_agent.rl.plot_selfplay results/selfplay/sp_main
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from claude_MLP_agent.rl.benchmarks import HELDOUT_HEURISTICS, TRAIN_HEURISTICS


def main(run_dir, mode="sto"):
    df = pd.read_csv(os.path.join(run_dir, "curve.csv"))
    x = df.steps / 1e6
    panels = [("training heuristics", list(TRAIN_HEURISTICS)),
              ("held-out heuristics", list(HELDOUT_HEURISTICS)),
              ("Stage-1 BR & random", ["stage1", "random"])]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, (title, names) in zip(axes, panels):
        for i, n in enumerate(names):
            if f"{n}_{mode}" not in df:
                continue
            y, se = df[f"{n}_{mode}"], df[f"{n}_{mode}_se"]
            ax.plot(x, y, color=f"C{i}", label=n)
            ax.fill_between(x, y - 2 * se, y + 2 * se, color=f"C{i}", alpha=0.15, lw=0)
            if f"{n}_det" in df and mode == "sto":
                ax.plot(x, df[f"{n}_det"], color=f"C{i}", ls=":", lw=1)
        ax.axhline(0, color="k", lw=0.6); ax.grid(alpha=0.3)
        ax.set_title(title); ax.set_xlabel("steps (M)"); ax.legend(fontsize=8)
    axes[0].set_ylabel("payoff (solid: stochastic ±2se, dotted: deterministic)")
    ax = axes[3]
    for c, lab in (("train_r_vs_fixed", "vs training heuristics"),
                   ("train_r_vs_snap", "vs snapshot pool")):
        if c in df:
            ax.plot(x, df[c], label=lab)
    ax.axhline(0, color="k", lw=0.6); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title("training reward by opponent group"); ax.set_xlabel("steps (M)")
    fig.suptitle(os.path.basename(run_dir.rstrip("/")))
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "benchmarks.png"), dpi=130)


if __name__ == "__main__":
    main(sys.argv[1])
