# Stage 3 – PSRO (run psro_main)

Population starts as the 12-heuristic grid {5,8,11} × {0,3} × {4,6} (call_threshold ×
call_margin × replace_unknown_below). Each iteration: complete M (2000 deals per new cell,
same deals as payoff_matrix), σ = solve_zero_sum(M), BR = MaskablePPO (equivariant, batch
1024, 4 epochs, ent 0.005) trained 4M steps vs MixturePolicy(σ) (one member per game),
warm-started from the Stage-2 self-play policy. Gain = BR vs σ, 4000 deals.
Stop: gain < 2 se, or 8 iterations. Total ≈ 50 min. Config: psro_main/config.json,
full state (members, M, S, log): psro_main/state.json, plot: psro_main/psro_progress.png.

| iter | pop | σ support | BR gain vs σ (sto) | det | gain via M row |
|---|---|---|---|---|---|
| 1 | 12 | H8-3-6 (pure) | +0.292 ± 0.010 | +0.306 | +0.316 |
| 2 | 13 | BR1 (pure) | +0.118 ± 0.010 | +0.137 | +0.128 |
| 3 | 14 | BR2 (pure) | +0.051 ± 0.010 | +0.067 | +0.044 |
| 4 | 15 | BR3 (pure) | +0.049 ± 0.010 | +0.025 | +0.036 |
| 5 | 16 | BR4 (pure) | +0.003 ± 0.009 | +0.014 | +0.032 |
Stopped after iteration 5 (gain within 2 se). Final σ over 17 members:
**BR3 0.400, BR4 0.144, BR5 0.456**.

Final σ vs benchmarks (1000 deals, se ≈ 0.02): H8-3-5 +0.186, H5-0-4 +0.241,
H11-3-6 +0.188, H5-3-6 +0.209, H11-0-4 +0.199, H8-3-5-noab +0.375, Stage-1 BR +0.106,
random +0.439, Stage-2 self-play +0.046 ± 0.019.

Final M among BR3..BR5 (se ≈ 0.015): BR4 beats BR3 by 0.036, BR5 beats BR4 by 0.032,
BR3 vs BR5 +0.011 — a weak, near-noise-level cycle that the LP turns into a mixture.
Every heuristic scores −0.15 to −0.24 against final σ; BR1 −0.054, BR2 −0.014.
Caveat: the gain is a lower bound on what σ concedes (4M-step BR from a fixed warm start).
