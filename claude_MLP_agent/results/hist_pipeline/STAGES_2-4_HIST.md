# Stages 2–4 retrained with move-history observations ("hist")

**Change:** the observation gains 8 public-history features for each card slot (cambio/obs.py `encode_hist`):
- who took the card into the hand
- who sent it there (Jack/Queen swap or give)
- whether it was kept over a drawn card, the value of the card it replaced, and whether the keeper had seen the replaced card
- how many turns since it last moved

v1 observations are a prefix, so the obs dim is 523 + 192.

**Rules:** all runs use RULES_VERSION 2:
- snapping stays open after an ability
- the Cambio caller's cards are protected both ways
- own black Kings are never snapped

The old models (`sp_main`, `psro_main`) were trained under v1 rules. Every comparison below plays the *current* engine, so old-vs-new differences mix **history** and **rule mismatch**.

**Setup:**
- Hyperparameters are identical to `sp_main`, `psro_main` and Stage 4.
- Pipeline: scripts/run_hist_pipeline.sh. Logs: results/hist_pipeline/.
- Wall time was 11:41–21:54 on 2026-12-01. Stage 4 was slowed about 5× by a concurrent CPU-heavy job and by the laptop sleeping.

## Stage 2 – self-play (`sp_hist`, 12M steps, 31 min)
Final results: 5000 deals = 10,000 games, ± 1 se ≈ 0.009.

| opponent | sto | det |
|---|---|---|
| H8-3-5 | +0.265 | +0.261 |
| H5-0-4 | +0.308 | +0.312 |
| H11-3-6 | +0.227 | +0.228 |
| H5-3-6 | +0.253 | +0.258 |
| H11-0-4 | +0.258 | +0.269 |
| H8-3-5-noab | +0.500 | +0.499 |
| Stage-1 BR | +0.150 | +0.150 |
| random | +0.427 | +0.442 |

Head-to-head under current rules: **`sp_hist` vs `sp_main` +0.028 ± 0.011** (3000 deals).

## Stage 3 – PSRO (`psro_hist`, initialised from `sp_hist`, 7 iterations, 62 min)
| iter | σ | BR gain vs σ (sto) | det |
|---|---|---|---|
| 1 | H8-3-6 | +0.308 | +0.320 |
| 2 | BR1 | +0.136 | +0.137 |
| 3 | BR2 | +0.071 | +0.079 |
| 4 | BR3 | +0.034 | +0.052 |
| 5 | BR4 | +0.043 | +0.060 |
| 6 | BR3 .37 / BR4 .42 / BR5 .21 | +0.004 | +0.018 |
| 7 (final) | **BR6 1.0** | – | – |

All gains are ± 0.010. PSRO stopped after iteration 6 because the gain was within 2 se. The final σ is a single network: BR6, the best response to the iteration-6 mixture, dominates the population.

Final σ against benchmarks (1000 deals, se ≈ 0.02), with the `psro_main` σ for reference:

| benchmark | `psro_hist` | `psro_main` (v1 rules) |
|---|---|---|
| H8-3-5 | +0.237 | +0.186 |
| H5-0-4 | +0.254 | +0.241 |
| H11-3-6 | +0.225 | +0.188 |
| H5-3-6 | +0.250 | +0.209 |
| H11-0-4 | +0.256 | +0.199 |
| H8-3-5-noab | +0.450 | +0.375 |
| Stage-1 BR | +0.087 | +0.106 |
| `sp_main` | +0.014 | – |
| `sp_hist` | +0.008 | – |

Head-to-head under current rules, 3000 deals:
- **`psro_hist` vs `psro_main`: +0.052 ± 0.011**
- `psro_main` vs H8-3-6: +0.169 ± 0.012
- `psro_hist` vs H8-3-6: +0.219 ± 0.012

## Stage 4 – exploitability (fresh history-aware BRs, 16M steps each)
- Every BR is trained with `--hist true`, from scratch, using the Stage 4 setup.
- The final eval is 5000 deals (10,000 games).
- Models are saved as models/exploit/br_<target>_hist.zip. For example, the BR against the *old* psro is `br_psro_hist.zip`, and the BR against `psro_hist` is `br_psro_hist_hist.zip`.

| target | hist BR vs target (sto) | det | old (no-hist) BR, results/exploit/STAGE4.md |
|---|---|---|---|
| `psro_hist` (BR6) | **+0.020 ± 0.009** | +0.014 ± 0.009 | – |
| `sp_hist` | +0.007 ± 0.009 | +0.006 ± 0.009 | – |
| `psro_main` (old σ) | **+0.045 ± 0.009** | +0.044 ± 0.009 | +0.011 ± 0.008 |
| `sp_main` (old) | +0.019 ± 0.009 | +0.035 ± 0.009 | +0.016 ± 0.009 |

Learning curves, stochastic, ~1000-deal evals, se ≈ 0.02:

| target | 0 | 4M | 8M | 12M | 16M |
|---|---|---|---|---|---|
| `psro_hist` | −0.465 | −0.057 | −0.044 | −0.007 | +0.027 |
| `sp_hist` | −0.452 | −0.038 | −0.035 | −0.024 | +0.006 |
| `psro_main` | −0.455 | +0.024 | +0.002 | +0.075 | +0.044 |
| `sp_main` | −0.379 | −0.056 | −0.009 | +0.030 | +0.040 |

## Takeaways
- **The new models are stronger.** Under current rules:
  - `psro_hist` beats `psro_main` head-to-head by +0.052 (z ≈ 4.7).
  - `psro_hist` beats the heuristic by about 0.05 more than `psro_main` does.
  - `sp_hist` beats `sp_main` by +0.028.
- **The old PSRO mixture is now clearly exploitable** (+0.045, z ≈ 5), where the old BR found only +0.011. The history-aware BR was ahead of σ from 4M steps onward, while the old BR never was.
  - Part of this is history: the BR can track which slot holds a card it knows the opponent kept or swapped.
  - Part may be the rule change: `psro_main` never trained with post-ability snaps or black-King protection.
  - This run can't separate the two.
- **The new models are hard to exploit at this budget.** `sp_hist` is at +0.007, within noise. `psro_hist` is at +0.020, about 2.3 se, so a small, borderline edge.
- PSRO finishing on a single network suggests σ has converged at this budget. Self-play and PSRO are still close: `psro_hist` vs `sp_hist` is +0.008 ± 0.02 on the benchmark eval.

## Human games (claude_MLP_agent/rl/human_games.py, results/human/games.jsonl, as of this run)
- 39 games, all against the **old** `psro_main`. 25 of them were under v2 rules.
- Human W/L 15/24, payoff −0.231 ± 0.158 (z = −1.5).
- The agent called Cambio 30 times and won 20 of those.
- **Caveat:** until 2026-12-01 ~16:00, `rl.play` reused the same deal seeds every session. Loading an sb3 model reseeds Python's global `random`, which fixed the base seed at 906691059. Many of these games are therefore repeated deals. Fixed: seeds now come from `random.SystemRandom`.

## Actions taken
- `rl.play` now defaults to `--opponent psro_hist`. Use `--opponent psro` for the old mixture.
- The shareable game was rebuilt with `python -m claude_MLP_agent.rl.package_game --psro-run psro_hist` (agent = BR6). dist/.../games.jsonl is preserved.

## Caveats and next steps
- These are lower bounds from one seed and a fixed budget.
- To separate history from rules: train a no-hist BR against `psro_main` under v2 rules. If it also reaches about +0.04, the rule change explains the gap.
- Two to three seeds of the `psro_hist` BR would settle whether +0.020 is real.
