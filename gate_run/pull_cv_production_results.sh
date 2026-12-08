#!/usr/bin/env bash
# Copy the production CV results (predictions, metrics, histories, epochNN/ snapshots, logs; no checkpoints) from Bouchet
# into gate_run/cv_production/fold<k>/gate_rank_seed<s>/, the layout build_cv_production_notebook.py reads.
# Needs an open ssh connection to "bouchet" (log in first; the ControlMaster socket in ~/.ssh/config is reused).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DEST="$HERE/cv_production"
mkdir -p "$DEST"
ssh -o BatchMode=yes bouchet 'cd "$(readlink -f ~/project_pi_co54)/jas485/PPI-graph_autoencoder/gate_run/cv_production" &&
  tar czf - --ignore-failed-read --exclude="*.pt" fold*/gate_rank_seed*/logs \
    fold*/gate_rank_seed*/{*.json,*.csv,*.jsonl,*.toml} fold*/gate_rank_seed*/epoch*/{*.json,*.csv} \
    manifests 2>/dev/null' | tar xzf - -C "$DEST"
find "$DEST" -mindepth 3 -maxdepth 3 -name loss_history.csv | sort | while read -r h; do
  echo "$(echo "$h" | sed "s#$DEST/##; s#/loss_history.csv##"): $(( $(wc -l < "$h") - 1 )) epochs$( [[ -f $(dirname "$h")/test_predictions.csv ]] && echo ', final test done')"
done
