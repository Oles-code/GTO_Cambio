#!/bin/bash
# Retrain Stages 2-4 with the per-slot public-history observation (--hist true).
# Same hyperparameters as sp_main / psro_main / Stage 4; outputs go to new names:
#   Stage 2: claude_MLP_agent/results/selfplay/sp_hist, models/selfplay/sp_hist
#   Stage 3: results/psro/psro_hist,   models/psro/psro_hist (BRs warm-started from sp_hist)
#   Stage 4: results/exploit_hist/<target>: FRESH history-aware BRs vs the new models
#            AND vs the old ones (does history expose the old models' blind spot?)
# Logs: results/hist_pipeline/*.log
set -euo pipefail
cd "$(dirname "$0")/../.."   # repo root
source .venv/bin/activate
L=claude_MLP_agent/results/hist_pipeline
mkdir -p "$L"
echo "[$(date '+%F %T')] stage 2 self-play (hist)" | tee -a "$L/pipeline.log"
python -m claude_MLP_agent.rl.train_selfplay --run-name sp_hist --steps 12000000 --seed 0 --hist true \
    > "$L/selfplay.log" 2>&1

echo "[$(date '+%F %T')] stage 3 PSRO (hist)" | tee -a "$L/pipeline.log"
python -m claude_MLP_agent.rl.psro --run-name psro_hist --init claude_MLP_agent/models/selfplay/sp_hist/final.zip --hist true \
    > "$L/psro.log" 2>&1

echo "[$(date '+%F %T')] stage 4 exploitability (hist BRs)" | tee -a "$L/pipeline.log"
for t in psro_hist selfplay_hist psro selfplay; do
    python -m claude_MLP_agent.rl.exploitability --target "$t" --hist true --tag hist \
        --out claude_MLP_agent/results/exploit_hist > "$L/exploit_$t.log" 2>&1 &
done
wait
echo "[$(date '+%F %T')] done" | tee -a "$L/pipeline.log"
