#!/usr/bin/env bash
# The five next-generation experiments of gate_run/NEXT_MODEL_PROPOSAL.md, each as one fold x 3 seeds x 5 epochs.
#
# Fold 0 of gate_run/full_cohort_splits_seq30 only, so an arm is 3 runs rather than 15, and 5 epochs rather
# than 10 (every production run chose its best checkpoint at epoch 2-7). A baseline arm with the production
# recipe runs alongside, so each arm is read against a baseline trained on exactly the same decoys.
#
#   bash cluster/submit_next_gen.sh sidecars   # array job building the geometry sidecars (do this first)
#   bash cluster/submit_next_gen.sh stage      # stage graphs + the fold-0 manifest against the sidecar lists
#   bash cluster/submit_next_gen.sh train      # submit every arm x seed
#   bash cluster/submit_next_gen.sh train baseline packing     # only those arms
#   bash cluster/submit_next_gen.sh status
#
# Options (environment): ARMS, SEEDS="7 17 27", EPOCHS=5, FOLD=0, TIME=2-00:00:00, MAIL_USER=..., DRY_RUN=1.
set -euo pipefail
STAGE=${1:?usage: submit_next_gen.sh sidecars|stage|train|status [arm ...]}
shift || true
export PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
GRAPH_DIR="${GRAPH_DIR:-/gpfs/boyd/pi/pi_co54/jas485/ppi_expansion_graphs}"
OLD_GRAPH_DIR="${OLD_GRAPH_DIR:-$(dirname "$PROJECT_DIR")/ppi_processed_graphs}"
SPLITS="$PROJECT_DIR/gate_run/full_cohort_splits_seq30"
EXP="${EXP:-$PROJECT_DIR/gate_run/next_gen}"
DATA="${DATA:-$EXP/data}"                       # graphs of the fold's targets, staged as in cv_production
SIDECARS="${SIDECARS:-$PROJECT_DIR/gate_run/next_gen_data/sidecars}"
MODEL_LISTS="${MODEL_LISTS:-$PROJECT_DIR/gate_run/next_gen_data/model_lists}"
CONFIG=configs/next_gen.toml
EPOCHS=${EPOCHS:-5}; FOLD=${FOLD:-0}; TIME=${TIME:-2-00:00:00}
read -ra SEED_LIST <<< "${SEEDS:-7 17 27}"
cd "$PROJECT_DIR"

# arm -> the train_gate.py flags that define it. Everything else is configs/next_gen.toml.
declare -A ARM_FLAGS=(
  [baseline]="--rank-loss-weight 0.3"
  [sampling]="--rank-loss-weight 0.3 --top-heavy-fraction 0.5 --top-heavy-warmup-epochs 2"
  [selection]="--selection-loss-weight 0.5 --selection-head --selection-objective expected_utility"
  [packing]="--rank-loss-weight 0.3 --use-packing"
  [decomposed]="--rank-loss-weight 0.3 --decomposed-weight 1.0 --composed-dockq-weight 1.0 --use-composed-dockq"
  [egnn]="--architecture egnn --rank-loss-weight 0.3 --correction-weight 1.0 --correction-score-weight 1.0"
)
DEFAULT_ARMS="baseline sampling selection packing decomposed egnn"
read -ra ARM_LIST <<< "${*:-${ARMS:-$DEFAULT_ARMS}}"
for arm in "${ARM_LIST[@]}"; do
  [[ -v ARM_FLAGS[$arm] ]] || { echo "Unknown arm '$arm' (have: $DEFAULT_ARMS)" >&2; exit 2; }
done

run_dir() { echo "$EXP/fold$FOLD/$1_seed$2"; }
shared_args() {
  echo --data "$DATA" --model-list-dir "$MODEL_LISTS" --split-manifest "$EXP/staged/stratified_fold$FOLD.json" \
       --geometry-sidecar-dir "$SIDECARS" --epochs "$EPOCHS" --targets-per-batch 2
}

case "$STAGE" in
sidecars)
  count=$(find "$GRAPH_DIR" "$OLD_GRAPH_DIR" -maxdepth 1 -name '*.hdf5' -printf '%f\n' | sort -u | wc -l)
  mkdir -p "$PROJECT_DIR/gate_run/next_gen_data/logs"
  cmd=(sbatch --array="0-$((count - 1))"
       --output="$PROJECT_DIR/gate_run/next_gen_data/logs/sidecar_%A_%a.out"
       --error="$PROJECT_DIR/gate_run/next_gen_data/logs/sidecar_%A_%a.err"
       cluster/build_geometry_sidecars.slurm)
  echo "Sidecars for $count targets (about 10 min each)."
  if [[ -n ${DRY_RUN:-} ]]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
  echo "Each task prints its own DockQ check: the recomputed DockQ against the stored label. Mean |error|"
  echo "should be under 0.01 for every target; anything larger means the model and native disagree."
  ;;

stage)
  [[ -d $SIDECARS ]] || { echo "No sidecars at $SIDECARS; run 'sidecars' first" >&2; exit 2; }
  mkdir -p "$DATA" "$EXP/staged"
  # Only targets that have a sidecar can be trained on, so the manifest is the fold's split intersected
  # with what the sidecar job produced; every arm then sees exactly the same decoys.
  python - "$SPLITS/stratified_fold$FOLD.json" "$DATA" "$EXP/staged/stratified_fold$FOLD.json" \
           "$SIDECARS" "$GRAPH_DIR" "$OLD_GRAPH_DIR" <<'PY'
import json, os, sys
from pathlib import Path
manifest, data, staged, sidecars, *graph_dirs = sys.argv[1:]
payload = json.loads(Path(manifest).read_text())
data = Path(data); have = {p.stem for p in Path(sidecars).glob('*.hdf5')}
missing = {}
for split in ('train', 'val', 'test'):
    targets = payload['splits'][split]['targets']
    kept = [t for t in targets if t in have]
    missing[split] = sorted(set(targets) - have)
    paths = []
    for target in kept:
        source = next((Path(d) / f'{target}.hdf5' for d in graph_dirs if (Path(d) / f'{target}.hdf5').exists()), None)
        if source is None:
            missing[split].append(target); continue
        link = data / f'{target}.hdf5'
        if not link.exists():
            os.symlink(source, link)
        paths.append(str(link.resolve()))
    payload['splits'][split] = {'targets': kept, 'paths': paths}
Path(staged).write_text(json.dumps(payload, indent=2))
for split, names in missing.items():
    print(f'{split}: {len(payload["splits"][split]["targets"])} targets staged'
          + (f', {len(names)} without a sidecar: {names[:5]}' if names else ''))
PY
  ;;

train)
  [[ -f $EXP/staged/stratified_fold$FOLD.json ]] || { echo "Run 'stage' first" >&2; exit 2; }
  for arm in "${ARM_LIST[@]}"; do
    # Fail fast on a bad flag combination before anything is queued.
    python train_gate.py --config "$CONFIG" $(shared_args) ${ARM_FLAGS[$arm]} \
      --output-dir /tmp/unused --print-config > /dev/null
  done
  for seed in "${SEED_LIST[@]}"; do
    for arm in "${ARM_LIST[@]}"; do
      out=$(run_dir "$arm" "$seed")
      args=(--parsable --export=ALL --time="$TIME" --job-name="ng_${arm}_s${seed}"
            --output="$out/logs/%j.out" --error="$out/logs/%j.err")
      [[ -n ${MAIL_USER:-} ]] && args+=(--mail-user="$MAIL_USER")
      cmd=(sbatch "${args[@]}" cluster/train_gate_chunk.slurm "$CONFIG" "$out" "$seed" "$EPOCHS"
           $(shared_args) ${ARM_FLAGS[$arm]})
      if [[ -n ${DRY_RUN:-} ]]; then echo "${cmd[*]}"; else mkdir -p "$out/logs"; "${cmd[@]}"; fi
    done
  done
  ;;

status)
  printf '%-12s %-6s %-8s %s\n' arm seed epochs best_val
  for arm in "${ARM_LIST[@]}"; do
    for seed in "${SEED_LIST[@]}"; do
      out=$(run_dir "$arm" "$seed"); history="$out/loss_history.csv"
      epochs=0; best=-
      [[ -f $history ]] && epochs=$(( $(wc -l < "$history") - 1 ))
      [[ -f $out/prediction_metrics.json ]] && best=done
      printf '%-12s %-6s %-8s %s\n' "$arm" "$seed" "$epochs" "$best"
    done
  done
  squeue -u "$USER" -n "$(IFS=,; echo "${ARM_LIST[*]/#/ng_}")" 2>/dev/null || squeue -u "$USER"
  ;;
*) echo "usage: submit_next_gen.sh sidecars|stage|train|status [arm ...]" >&2; exit 2 ;;
esac
