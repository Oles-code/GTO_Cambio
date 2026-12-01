# Stage 2 – self-play with a snapshot pool (run sp_main)

Config: equivariant policy (d_slot 64, d_ctx 128), MaskablePPO lr 3e-4, batch 1024,
4 epochs, n_steps 256 × 16 SubprocVecEnv workers, γ=1, λ=0.95, ent_coef 0.005,
seed 0, from scratch, 12M steps (31 min train). Per-episode opponent: 20% uniform over
training heuristics {H8-3-5, H5-0-4, H11-3-6}, 20% latest snapshot, 60% uniform over
all snapshots (one every 250k steps, stochastic). Full config: sp_main/config.json.

## Final policy vs fixed benchmarks (5000 deals, ± 1 se)
| opponent | stochastic | deterministic |
|---|---|---|
| H8-3-5 (train) | +0.252 ± 0.009 | +0.260 ± 0.009 |
| H5-0-4 (train) | +0.294 ± 0.009 | +0.321 ± 0.009 |
| H11-3-6 (train) | +0.228 ± 0.009 | +0.223 ± 0.009 |
| H5-3-6 (held-out) | +0.256 ± 0.009 | +0.267 ± 0.009 |
| H11-0-4 (held-out) | +0.248 ± 0.009 | +0.261 ± 0.009 |
| H8-3-5-noab (held-out) | +0.501 ± 0.008 | +0.507 ± 0.008 |
| Stage-1 BR (final_equiv) | +0.113 ± 0.009 | +0.112 ± 0.009 |
| random | +0.387 ± 0.008 | +0.390 ± 0.008 |

Comparison: Stage-1 BR scored +0.337 vs H8-3-5 (its training opponent) but loses
−0.113 to the self-play agent: the BR is more exploitative, self-play more robust.

## Cycling / forgetting
Cross-play (crossplay.png, 1000 deals/pair, se ≈ 0.019): snapshots from 4M on are
mutually within ±0.03 of each other (none significant); all beat the 2M snapshot
by +0.04..+0.08 and the initial policy by ≈ +0.40. No cycling (no significant
intransitive triples) and no forgetting on any benchmark (curves never fall back
below their 2M level except a transient dip at 11M, ~0.1, recovered by 12M).
Training reward vs snapshot pool fell from +0.23 (1M) to +0.03 (12M): the agent is
now only marginally better than its own past mixture.
