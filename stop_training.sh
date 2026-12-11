#!/usr/bin/env bash
# Cleanly stop a training run started with ./run_training.sh.
# Sends Ctrl-C (SIGINT) to the training kernel. The notebook then saves last.pt, writes status.txt,
# sends an ntfy notification, and exits. Falls back to SIGTERM if it doesn't exit within 2 minutes.
# Usage: ./stop_training.sh [run_dir]     (default: runs/latest)
set -euo pipefail
cd "$(dirname "$0")"
RUN_DIR="${1:-runs/latest}"
PID_FILE="$RUN_DIR/kernel.pid"
[ -f "$PID_FILE" ] || { echo "no $PID_FILE (is a run active?)"; exit 1; }
PID=$(cat "$PID_FILE")
if ! kill -0 "$PID" 2>/dev/null; then echo "training process $PID is not running"; exit 0; fi
echo "interrupting training (pid $PID); saving checkpoint..."
kill -INT "$PID"
for _ in $(seq 1 120); do
    kill -0 "$PID" 2>/dev/null || { echo "stopped."; cat "$RUN_DIR/status.txt" 2>/dev/null; exit 0; }
    sleep 1
done
echo "did not exit after 2 min; sending SIGTERM"
kill -TERM "$PID" 2>/dev/null || true
