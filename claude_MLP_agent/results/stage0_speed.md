# Stage 0 – speed (Apple M5, 10 cores, Python 3.12, torch 2.15 CPU, SB3 2.9.2)

## Raw env (random-legal agent, 50k steps, `python -m claude_MLP_agent.rl.bench_env`)
| opponent            | before   | after    |
|---------------------|----------|----------|
| HeuristicPolicy     | 29,012/s | 53,605/s |
| RandomPolicy        | 41,201/s | –        |
| SB3Policy (torch)   | 9,413/s  | –        |
| NumpyPolicy (claude_MLP_agent/rl/fast_policy.py) | – | 30,402/s |

Changes (behaviour pinned by tests/test_regression.py golden hash):
- `CambioGame.unseen_mean`: closed form (350 - sum known)/(54 - |known|) instead of a
  54-element list + np.mean (integer sums are exact → bit-identical).
- `score`, `estimated_total`, `obs.encode`: plain-Python int lookups instead of numpy scalars;
  `encode` reuses `unseen_mean`.

## Device (MaskablePPO, 1 env, n_steps 2048, batch 64)
| device | torch threads | steps/s |
|--------|---------------|---------|
| cpu    | 1             | 4,418   |
| cpu    | 4             | 3,572   |
| mps    | 1             | 344     |
→ device="cpu", torch.set_num_threads(1).

## Vectorised envs (MaskablePPO train steps/s incl. updates; rollout 8192, batch 256)
| n_envs | Dummy (heur.) | Subproc (heur.) | Dummy (NN opp) | Subproc (NN opp) |
|--------|---------------|-----------------|----------------|------------------|
| 1      | 6,288         | –               | 5,799          | –                |
| 4      | 11,996        | 9,546           | 10,115         | 8,815            |
| 8      | 14,403        | 12,182          | 11,939         | 11,400           |
| 16     | 16,176        | 14,355          | –              | –                |
→ DummyVecEnv with 16 envs; IPC costs more than the (now cheap) env step. Use the
cores via parallel independent runs instead.
