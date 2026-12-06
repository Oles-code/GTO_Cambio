# Claude MLP agent

A reinforcement-learning bot for **full heads-up Cambio** (54-card deck), built with
Claude. It learns by playing, with no hand-written strategy. Despite the folder name,
the bot you play is not a plain MLP. A plain MLP was the first architecture tried, and
a *permutation-equivariant* network beat it (Stage 1 below), so every later model uses
that network.

Play it from the repo root:

```bash
python play_cambio.py            # choose "Heads-up Cambio", then "Claude MLP agent"
```

## The approach in one paragraph

The game engine (`cambio/`, shared at the repo root) exposes Cambio as a Gymnasium
environment. Each decision (draw, call, keep in slot *i*, peek slot *j*, …) is one step
in a 29-action space with illegal actions masked out. The observation contains only what
the acting player can legally know. Agents are trained with **MaskablePPO**
(stable-baselines3) using reward +1 win / 0 draw / −1 loss. Because Cambio is a
two-player zero-sum game, beating one fixed opponent is not the goal. The goal is a
strategy that is hard to beat for **any** opponent, so training moved from "beat a
heuristic" to self-play and then to PSRO, and each stage was checked by training a fresh
attacker against the result.

## The network

The policy sees each card slot (yours and the opponent's) as its own small feature vector:
present, known to me, known to opponent, card type if known, estimated value, and
optionally 8 move-history features. The layers are:

- `phi`: a shared slot encoder, the same small MLP applied to every slot.
- Mean and max pooling over your slots and over the opponent's slots, concatenated with
  global features (drawn card, phase, discard pile, deck size, score estimates), feed a
  context MLP `ctx`.
- Per-slot heads (`psi_own`, `psi_opp`) score "act on this slot" from that slot's
  embedding plus the context. A global head scores draw, call, discard, use and skip.

The result is **permutation-equivariant**: reorder the cards and the action
probabilities reorder with them. The network doesn't have to learn separately that
slot 2 and slot 3 work the same way. The sizes are d_slot 64 and d_ctx 128. The code is
`rl/equivariant.py`.

## What was done, stage by stage

Payoff = P(win) − P(loss). Matches are seat-swapped and use common random numbers.
± is one standard error (~0.009 for 5000 deals). Full write-ups are linked.

| stage | what | key result | write-up |
|---|---|---|---|
| 0 | Speed. Faster engine, numpy inference for frozen opponents, choosing CPU/1 thread/16 envs | env 29k → 54k steps/s, about 16k training steps/s | `results/stage0_speed.md` |
| 1 | **Best response to a heuristic bot.** Hyperparameter sweeps, then MLP vs equivariant net | 16M steps: MLP +0.26, **equivariant +0.34** vs heuristic. Larger batch (1024) and gentler updates helped most | `results/br/STAGE1.md` |
| 2 | **Self-play**, against a pool of past snapshots plus heuristics | beats every heuristic by +0.23 to +0.30. No cycling or forgetting | `results/selfplay/STAGE2.md` |
| 3 | **PSRO**: a population of heuristics and best responses, solve the meta-game LP for a mixture σ, train a best response to σ, repeat | BR gains shrink +0.29 → +0.12 → +0.05 → 0. Final σ is a mix of 3 nets | `results/psro/STAGE3.md` |
| 4 | **Exploitability check**: a fresh 16M-step attacker trained from scratch against each frozen bot | heuristic +0.33, Stage-1 BR +0.23, **self-play +0.016, PSRO +0.011**: essentially unexploitable at this budget | `results/exploit/STAGE4.md` |
| 2–4 again | **Move-history features** (who put each card where, was it kept over a drawn card, …) and the v2 snap rules | new PSRO (`psro_hist`) beats old PSRO by +0.05. A history-aware attacker found a +0.045 hole in the *old* bot. New bot's exploitability +0.020 | `results/hist_pipeline/STAGES_2-4_HIST.md`, `results/exploit_hist/STAGE4_HIST.md` |

Side studies:

- **Critic quality** (`rl/critic_baseline.py`). The PPO value function was compared
  with offline regressors. Bigger batches gave the critic real predictive power.
- **Behaviour probes** (`rl/probe.py`, `results/probe/`). The agent calls Cambio about
  2.5× as often as the heuristic and much earlier (about 7.6 vs 12.4 turns per game). It
  often calls while its own estimated hand is above 8 and still wins about 71% of its
  calls. The red-King counterfactual (keep vs discard) came out roughly break-even.

## The bot you play

- **Default (`psro_hist`)** is the final PSRO solution with history features. The LP put
  all its weight on a single network, BR6. It beats the hand-written heuristic by +0.22
  and the old PSRO bot by +0.02 to +0.05.
- Other versions in the launcher: `selfplay_hist` (statistically tied with `psro_hist`
  and the lowest measured exploitability), plus `psro` and `selfplay`. Those two are
  older, have no history features and were trained under v1 rules.
- For play, the policy samples from its action probabilities (a mixed strategy). With a
  mixture, one member network is drawn per game.

**Human record** (64 logged games, `python -m claude_MLP_agent.rl.human_games`): 30–34
overall. Against `psro_hist` you are **15–10 (+0.20 ± 0.20)**, which is not yet
significant. The agent calls Cambio in most games (45 of 64) but loses 28 of those calls.
So when a human doesn't fall for the early call, it looks exploitable. That fits the
fact that the agent only ever trained against bots.

## Caveats

- The exploitability numbers are **lower bounds**: one seed, a 16M-step attacker, and
  the same network family. "≈ 0" means this attacker found no edge, not that the bot is a
  Nash equilibrium.
- The old bots were trained under v1 rules and are evaluated under v2, so old-vs-new
  comparisons mix two effects: the history features and the rule change.

## Folder layout

```
claude_MLP_agent/
  agent.py         dependency-free agent: pure-Python forward pass of the exported nets
  engine_lite.py   pure-Python engine copy for the shareable build (tests check it matches)
  rl/              training and evaluation (all run from the repo root as modules)
    train.py, train_br.py, sweep_br.py   PPO setup, Stage-1 best responses, sweeps
    equivariant.py                       the permutation-equivariant policy
    selfplay.py, train_selfplay.py       Stage 2
    psro.py, mixture.py                  Stage 3
    exploitability.py                    Stage 4
    play.py                              loads a bot for the terminal UI (used by play_cambio.py)
    package_game.py                      builds dist/cambio_vs_agent(.zip), torch-free, to share
    human_games.py                       stats on your logged games
    probe*.py, critic_baseline.py, plot_*.py, bench_*.py, fast_policy.py, eval_utils.py
  scripts/         run_hist_pipeline.sh (Stages 2-4 with history), check_maskable_ppo.py
  tests/           agent, network, mixture, packaging and engine-copy tests
  results/         all run outputs and stage write-ups; human/games.jsonl logs your games
  models/          trained model .zip files (git-ignored)
  dist/            shareable standalone game (git-ignored)
```

Commands (from the repo root):

```bash
python -m claude_MLP_agent.rl.train_br --steps 3000000 --run-name base
python -m claude_MLP_agent.rl.train_selfplay --steps 12000000 --run-name sp_main
python -m claude_MLP_agent.rl.psro --run-name psro_main
python -m claude_MLP_agent.rl.exploitability --target psro_hist --hist true
python -m claude_MLP_agent.rl.package_game --psro-run psro_hist
python -m claude_MLP_agent.rl.human_games
pytest -q claude_MLP_agent/tests
```

Model paths in `results/**/*.json` are stored relative to this folder, and `load_model`
resolves them. Models saved before the move pickle the old module path
`rl.equivariant`. `load_model` aliases that name, so they load without being re-saved.
