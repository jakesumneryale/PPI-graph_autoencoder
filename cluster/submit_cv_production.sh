#!/usr/bin/env bash
# Production 5-fold cross-validation of the rank recipe (configs/gate_rank.toml + rank 0.3, 2 targets x 8 decoys)
# on gate_run/full_cohort_splits_seq30 (sequence-homology splits: val/test hold only the 199 targets with no homolog
# in the cohort). Folds x seeds runs, each trained in chunks of CHUNK epochs: every chunk is its own Slurm job on
# pi_co54, so a GPU is released between chunks, Slurm mails at the end of each chunk, and a chunk that ends before the
# last epoch evaluates the best-so-far checkpoint (chosen on validation) on validation and test into epochNN/.
# See CV_PRODUCTION.md.
#
# Run from the repository on a Bouchet login node, after pulling:
#   bash cluster/submit_cv_production.sh train     # stage data + manifests, submit chunk 1 of every run
#                                                  # (CHAIN=1, the default, also queues the later chunks, afterok)
#   bash cluster/submit_cv_production.sh next      # CHAIN=0: submit the next chunk of every run that is idle
#   bash cluster/submit_cv_production.sh status    # epochs done, best validation so far, queued jobs
# Options (environment): EPOCHS=10 CHUNK=5 SEEDS="7 17 27" FOLDS="0 1 2 3 4" CHAIN=1 MAIL_USER=<address> DRY_RUN=1
#   TIME=3-00:00:00 (per chunk; ~9 h/epoch). EPOCHS fixes the cosine schedule and cannot be raised after training starts.
# Runs are submitted seed by seed (all folds of seed 7 first), so a complete 1-seed CV finishes first when GPUs are short.
set -euo pipefail
STAGE=${1:?usage: submit_cv_production.sh train|next|status}
export PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
OLD_GRAPH_DIR="${OLD_GRAPH_DIR:-$(dirname "$PROJECT_DIR")/ppi_processed_graphs}"
NEW_GRAPH_DIR="${NEW_GRAPH_DIR:-/gpfs/boyd/pi/pi_co54/jas485/ppi_expansion_graphs}"
MODEL_LISTS="${MODEL_LISTS:-$PROJECT_DIR/gate_run/cohort_size_comparison/model_lists}"   # all 563 (cohort-size audit)
SPLITS="$PROJECT_DIR/gate_run/full_cohort_splits_seq30"
EXP="${EXP:-$PROJECT_DIR/gate_run/cv_production}"
CONFIG=configs/gate_rank.toml
EPOCHS=${EPOCHS:-10}; CHUNK=${CHUNK:-5}; CHAIN=${CHAIN:-1}; TIME=${TIME:-3-00:00:00}
read -ra SEED_LIST <<< "${SEEDS:-7 17 27}"; read -ra FOLD_LIST <<< "${FOLDS:-0 1 2 3 4}"
VAL_EVERY=10000            # ~52k steps/epoch -> ~5 validations per epoch, as in the cohort-size full arm
(( CHUNK >= 1 && EPOCHS >= 1 )) || { echo "EPOCHS and CHUNK must be positive" >&2; exit 2; }
cd "$PROJECT_DIR"

run_dir() { echo "$EXP/fold$1/gate_rank_seed$2"; }
job_name() { printf 'cv_f%s_s%s_e%02d' "$1" "$2" "$3"; }
train_args() {   # fold -> train_gate.py options shared by every chunk of that fold's runs
  echo --data "$EXP/data" --model-list-dir "$MODEL_LISTS" --split-manifest "$EXP/staged/stratified_fold$1.json" \
       --epochs "$EPOCHS" --val-every-steps "$VAL_EVERY" --rank-loss-weight 0.3 --targets-per-batch 2
}
completed_epoch() {   # run dir -> epochs finished (0 if not started)
  [[ -f $1/resume_state.pt ]] || { echo 0; return; }
  python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" "$1/resume_state.pt"
}
submit_chunk() {   # fold seed stop_epoch [dependency job id] -> prints job id
  local fold=$1 seed=$2 stop=$3 dep=${4:-} out; out=$(run_dir "$fold" "$seed")
  local args=(--parsable --export=ALL --time="$TIME" --job-name="$(job_name "$fold" "$seed" "$stop")"
              --output="$out/logs/chunk_e$(printf %02d "$stop")_%j.out" --error="$out/logs/chunk_e$(printf %02d "$stop")_%j.err")
  [[ -n ${MAIL_USER:-} ]] && args+=(--mail-user="$MAIL_USER")
  [[ -n $dep ]] && args+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
  # shellcheck disable=SC2046
  local cmd=(sbatch "${args[@]}" cluster/train_gate_chunk.slurm "$CONFIG" "$out" "$seed" "$stop" $(train_args "$fold"))
  if [[ -n ${DRY_RUN:-} ]]; then echo "${cmd[*]}" >&2; echo "DRY$fold$seed$stop"; return; fi
  mkdir -p "$out/logs"; "${cmd[@]}"
}
activate() {
  module load miniconda
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate py311_env
  source "$PROJECT_DIR/venv/bin/activate"
}

case "$STAGE" in
train)
  [[ -f $SPLITS/target_assignments.csv ]] || { echo "Missing $SPLITS; sync the repository." >&2; exit 2; }
  for k in "${FOLD_LIST[@]}"; do for s in "${SEED_LIST[@]}"; do
    [[ -e $(run_dir "$k" "$s") ]] && { echo "Refusing to reuse $(run_dir "$k" "$s"); move it away first." >&2; exit 2; }
  done; done
  # One symlink data directory with all 563 graphs (every fold uses all of them) and per-fold staged manifests.
  mkdir -p "$EXP/data" "$EXP/staged"; problems=()
  while IFS=, read -r t source _; do
    [[ $t == target ]] && continue
    if [[ $source == original_146 ]]; then src="$OLD_GRAPH_DIR/$t.hdf5"; else src="$NEW_GRAPH_DIR/$t.hdf5"; fi
    [[ -s $src ]] || problems+=("$t: no graph at $src")
    [[ -s $MODEL_LISTS/$t.txt ]] || problems+=("$t: no model list in $MODEL_LISTS")
    ln -sfn "$src" "$EXP/data/$t.hdf5"
  done < "$SPLITS/target_assignments.csv"
  n=$(find "$EXP/data" -maxdepth 1 -name '*.hdf5' | wc -l)
  (( n == 563 )) || problems+=("$EXP/data holds $n graphs, expected 563")
  (( ${#problems[@]} == 0 )) || { printf '%s\n' "${problems[@]}" >&2; echo "${#problems[@]} problems; nothing submitted." >&2; exit 2; }
  activate
  for k in "${FOLD_LIST[@]}"; do
    python - "$SPLITS/stratified_fold$k.json" "$EXP/data" "$EXP/staged/stratified_fold$k.json" <<'PY'
import json, sys
src, data, path = sys.argv[1:4]
m = json.load(open(src)); m['data_path'] = data; m.pop('original_data_path', None)
for split in m['splits'].values():
    split['paths'] = [f'{data}/{t}.hdf5' for t in split['targets']]
open(path, 'w').write(json.dumps(m, indent=2) + '\n')
PY
    # shellcheck disable=SC2046
    python train_gate.py --config "$CONFIG" $(train_args "$k") --output-dir /tmp/unused --print-config > /dev/null
  done
  for s in "${SEED_LIST[@]}"; do for k in "${FOLD_LIST[@]}"; do
    stop=$(( CHUNK < EPOCHS ? CHUNK : EPOCHS )); job=$(submit_chunk "$k" "$s" "$stop"); jobs="$job"
    while (( CHAIN && stop < EPOCHS )); do
      stop=$(( stop + CHUNK < EPOCHS ? stop + CHUNK : EPOCHS )); job=$(submit_chunk "$k" "$s" "$stop" "$job"); jobs+=" $job"
    done
    echo "fold $k seed $s: $jobs -> $(run_dir "$k" "$s")"
  done; done
  ;;
next)
  activate
  for s in "${SEED_LIST[@]}"; do for k in "${FOLD_LIST[@]}"; do
    out=$(run_dir "$k" "$s"); [[ -d $out ]] || { echo "fold $k seed $s: not started (run the train stage)"; continue; }
    if squeue -h -u "$USER" -o %j | grep -q "^cv_f${k}_s${s}_"; then echo "fold $k seed $s: has a queued/running chunk"; continue; fi
    done_ep=$(completed_epoch "$out")
    (( done_ep >= EPOCHS )) && { echo "fold $k seed $s: finished ($done_ep epochs)"; continue; }
    stop=$(( done_ep + CHUNK < EPOCHS ? done_ep + CHUNK : EPOCHS ))
    echo "fold $k seed $s: epochs done $done_ep -> $(submit_chunk "$k" "$s" "$stop") (stops after $stop)"
  done; done
  ;;
status)
  activate
  queued=$(squeue -h -u "$USER" -o '%j %T' | grep '^cv_f' || true)
  for s in "${SEED_LIST[@]}"; do for k in "${FOLD_LIST[@]}"; do
    out=$(run_dir "$k" "$s"); [[ -d $out ]] || { echo "fold $k seed $s: not started"; continue; }
    best=$(python - "$out" <<'PY'
import sys, pandas as pd
from pathlib import Path
p = Path(sys.argv[1]) / 'validation_steps.csv'
if p.exists() and p.stat().st_size:
    v = pd.read_csv(p)
    if len(v):
        b = v.loc[v.val_target_mse.idxmin()]
        print(f'best val MSE {b.val_target_mse:.4f} at epoch {int(b.epoch)}')
PY
)
    jobs=$(echo "$queued" | awk -v p="cv_f${k}_s${s}_" 'index($1, p) == 1 {printf "%s(%s) ", $1, $2}')
    echo "fold $k seed $s: $(completed_epoch "$out")/$EPOCHS epochs; ${best:-no validation yet}; ${jobs:-no jobs queued}"
  done; done
  ;;
*) echo "Unknown stage: $STAGE (train|next|status)" >&2; exit 2 ;;
esac
