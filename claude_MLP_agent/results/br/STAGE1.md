# Stage 1 – best response to HeuristicPolicy(8, 3, 5)

All numbers: payoff = P(win) − P(loss) vs the heuristic, play_match, seat-swapped,
5000 deals (10,000 games), eval seed 20000; ± = 1 stderr over deals. Stochastic policy
unless marked "det". Per-run configs: results/br/<run>/config.json, curves: curve.csv/png.

## Reference
- heuristic vs random: +0.48 ; heuristic vs itself: 0 by symmetry.

## Sweep 1 (base: lr 3e-4, n_steps 256×16 envs, batch 256, 10 epochs, net 256,256, ent 0.01, γ=1, λ=0.95), 4M steps
see sweep1.csv / sweep1.png. Base over 3 seeds: +0.118, +0.079, +0.100 (seed spread ≈ 2 se).
Best: batch1024 +0.213, lr1e-4 +0.199, net64 +0.198. Worst: batch64 −0.069, lr1e-3 −0.044,
ent0.03 −0.033, net512 +0.021. Smaller/rarer updates help; aggressive updates plateau
then degrade.

## Sweep 2 (base B = sweep-1 base + batch 1024), 4M steps
see sweep2.csv / sweep2.png. B: +0.213/+0.196 (2 seeds). All variants in +0.18..+0.23,
i.e. within seed noise: epochs4 +0.232 (and 1.6× faster), lr1e-4 +0.231, lam0.8 +0.215,
net64 +0.209, vf512 +0.200, vflr3 +0.206, ent0.005 +0.197, lam1.0 +0.184.

## Critic (claude_MLP_agent/rl/critic_baseline.py, 20k held-out games of the trained agent vs heuristic,
EV vs Monte-Carlo outcome)
| model | PPO critic | logreg(belief) | gboost(belief) | offline MLP(full obs) |
|---|---|---|---|---|
| base_s0 (batch 256) | 0.002 | 0.079 | 0.107 | 0.116 |
| B_s0 (batch 1024) | 0.133 | 0.086 | 0.114 | 0.133 |
| B_lr1e-4 | 0.144 | 0.083 | 0.115 | 0.125 |
| B_epochs4 | 0.137 | 0.080 | 0.107 | 0.123 |
| B_vflr3_vf512 | 0.086 | 0.086 | 0.114 | 0.132 |
| B_lam1.0 | 0.114 | 0.086 | 0.116 | 0.124 |
| B_lam0.8 | 0.135 | 0.081 | 0.104 | 0.121 |
EV by turn (B_lr1e-4 critic): 0.02 (turns 0-1), 0.09 (2-5), 0.20 (6-11), 0.28 (12+).

## MLP vs permutation-equivariant policy (batch 1024, 4 epochs), 4M steps
| run | vs heuristic sto | det | vs random | train time (5 parallel) |
|---|---|---|---|---|
| E_mlp_s0 | +0.232 ± 0.009 | +0.248 | +0.334 | 328 s |
| E_mlp_s1 | +0.232 ± 0.009 | +0.236 | +0.317 | 326 s |
| E_eq_s0 | +0.260 ± 0.009 | +0.275 | +0.315 | 846 s |
| E_eq_s1 | +0.287 ± 0.009 | +0.297 | +0.315 | 850 s |
| E_eq_small (32/64) | +0.253 ± 0.009 | +0.266 | +0.319 | 602 s |
See equiv_vs_mlp.png.

## Final 16M-step runs (batch 1024, 4 epochs, seed 0) — Stage 1 benchmark model
| run | vs heuristic sto | det | vs random sto | det | train time |
|---|---|---|---|---|---|
| final_mlp | +0.261 ± 0.009 | +0.284 ± 0.009 | +0.310 ± 0.009 | +0.312 | 851 s |
| final_equiv | **+0.337 ± 0.009** | +0.343 ± 0.009 | +0.417 ± 0.008 | +0.416 | 2030 s |
Stage 1 model for later benchmarks: models/br/final_equiv.zip.
