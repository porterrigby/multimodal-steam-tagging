#!/usr/bin/env bash
# Run train_fusion.ipynb headless. Survives closing the terminal / SSH session.
# Extra settings can be passed as JSON, e.g.:  FUSION_CFG='{"epochs": 3}' ./run_training.sh
# Other training notebooks (same settings/notifications):  TRAIN_NB=train_text_only.ipynb ./run_training.sh
# Uses jupyter/tensorboard from the active environment; or set VENV=/path/to/venv to use that one.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
TRAIN_NB="${TRAIN_NB:-train_fusion.ipynb}"
[ -f "$TRAIN_NB" ] || { echo "no such notebook: $TRAIN_NB"; exit 1; }
export FUSION_RUN_NAME="${FUSION_RUN_NAME:-$(date +%Y%m%d-%H%M%S)}"
BIN="${VENV:+$VENV/bin/}"
nohup setsid "${BIN}jupyter" nbconvert --to notebook --execute "$TRAIN_NB" \
    --ExecutePreprocessor.timeout=-1 --output-dir runs --output "executed_${FUSION_RUN_NAME}.ipynb" \
    > "runs/nbconvert_${FUSION_RUN_NAME}.log" 2>&1 < /dev/null &
echo "started ${TRAIN_NB} run ${FUSION_RUN_NAME} (pid $!)"

# Start TensorBoard too, unless something is already serving port 6006 (e.g. from a previous run).
# It binds to localhost only; from another machine use: ssh -L 6006:localhost:6006 <this host>
if (exec 3<>/dev/tcp/127.0.0.1/6006) 2>/dev/null; then
    echo "  tensorboard: already running at http://localhost:6006"
else
    nohup setsid "${BIN}tensorboard" --logdir runs --port 6006 \
        > runs/tensorboard.log 2>&1 < /dev/null &
    echo "  tensorboard: started at http://localhost:6006 (pid $!; log runs/tensorboard.log; stop with: kill $!)"
fi
echo "  status:      cat runs/latest/status.txt"
echo "  curves:      runs/latest/loss_curves.png"
echo "  stop:        ./stop_training.sh   (clean stop: saves last.pt, prints resume command)"
