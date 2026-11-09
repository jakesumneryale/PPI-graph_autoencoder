#!/usr/bin/env bash
# Cohort-size comparison: the rank recipe (configs/gate_rank.toml + rank 0.3, 2 targets x 8 decoys, 10 epochs) x seeds
# 7/17/27 on full-cohort stratified fold 2 (strict homolog policy), two arms with identical val (51) and test (76):
#   batch1_cohort  train = the original-146 + batch-1 targets of the fold's train split (285)
#   full_cohort    train = the whole train split, + batch 2 and batch 3 (436)
# 6 GPU runs. See COHORT_SIZE_COMPARISON.md.
#
# Run from the repository on a Bouchet login node, after pulling:
#   bash cluster/submit_cohort_size_comparison.sh audit    # 1-CPU array: model lists for the 213 batch-2/3 graphs
#   bash cluster/submit_cohort_size_comparison.sh train    # check + stage data dirs, submit 2 x 3 GPU runs
#   DRY_RUN=1 bash cluster/submit_cohort_size_comparison.sh audit|train
#   AUDIT_DEPEND=<audit job> bash cluster/submit_cohort_size_comparison.sh train   # submit now, start after the audit
#       (afterok; the per-target audit/list checks are then skipped and train_gate.py fails on a missing list)
# RUNS="full_cohort" submits one arm; an existing run directory is refused.
set -euo pipefail
STAGE=${1:?usage: submit_cohort_size_comparison.sh audit|train}
export PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
OLD_GRAPH_DIR="${OLD_GRAPH_DIR:-$(dirname "$PROJECT_DIR")/ppi_processed_graphs}"
NEW_GRAPH_DIR="${NEW_GRAPH_DIR:-/gpfs/boyd/pi/pi_co54/jas485/ppi_expansion_graphs}"
OLD_MODEL_LISTS="${OLD_MODEL_LISTS:-$PROJECT_DIR/gate_run/full_pooling_repaired/model_lists}"
B1_MODEL_LISTS="${B1_MODEL_LISTS:-$PROJECT_DIR/gate_run/dataset_size_comparison/model_lists}"
EXP="$PROJECT_DIR/gate_run/cohort_size_comparison"
CONFIG=configs/gate_rank.toml
ARMS=(batch1_cohort full_cohort)
cd "$PROJECT_DIR"
for arm in "${ARMS[@]}"; do
  [[ -f $EXP/target_splits_$arm.json && -f $EXP/targets_$arm.txt ]] || { echo "Missing $EXP/target_splits_$arm.json; sync the repository." >&2; exit 2; }
done
ALL_TARGETS=$(sort -u "$EXP"/targets_*.txt)
is_original() { [[ -f $OLD_MODEL_LISTS/$1.txt ]]; }
# Batch-1 lists came from the same audit in the dataset-size comparison; there the originals are symlinks, so a
# regular file there means batch 1.
is_batch1() { [[ -f $B1_MODEL_LISTS/$1.txt && ! -L $B1_MODEL_LISTS/$1.txt ]]; }

case "$STAGE" in
audit)
  mkdir -p "$EXP/logs" "$EXP/tasks"
  tasks="$EXP/tasks/audit_$(date +%Y%m%d_%H%M%S)_$$.txt"; : > "$tasks"; missing=()
  for t in $ALL_TARGETS; do
    is_original "$t" && continue; is_batch1 "$t" && continue
    [[ -f $EXP/audit/$t.json ]] && continue
    if [[ -s $NEW_GRAPH_DIR/$t.hdf5 ]]; then echo "$NEW_GRAPH_DIR/$t.hdf5" >> "$tasks"; else missing+=("$t"); fi
  done
  (( ${#missing[@]} == 0 )) || { echo "Missing graph files in $NEW_GRAPH_DIR: ${missing[*]}" >&2; exit 2; }
  [[ -s $tasks ]] || { echo "Every batch-2/3 target is already audited."; exit 0; }
  n=$(grep -c . "$tasks")
  args=(--parsable --export=ALL --array="1-$n" --output="$EXP/logs/audit_%A_%a.out" --error="$EXP/logs/audit_%A_%a.err")
  if [[ -n ${DRY_RUN:-} ]]; then echo "sbatch ${args[*]} cluster/audit_expansion_graphs.slurm $tasks $EXP"; exit 0; fi
  echo "Submitted audit of $n batch-2/3 graphs: $(sbatch "${args[@]}" cluster/audit_expansion_graphs.slurm "$tasks" "$EXP")"
  echo "Model lists: $EXP/model_lists; reports: $EXP/audit. Next: bash cluster/submit_cohort_size_comparison.sh train"
  ;;
train)
  # One model-list directory for both arms: links to the original and batch-1 lists, the audit's own lists for batch 2/3.
  mkdir -p "$EXP/model_lists"; problems=()
  for t in $ALL_TARGETS; do
    if is_original "$t"; then
      [[ -s $OLD_GRAPH_DIR/$t.hdf5 ]] || problems+=("$t: no graph in $OLD_GRAPH_DIR")
      ln -sfn "$OLD_MODEL_LISTS/$t.txt" "$EXP/model_lists/$t.txt"
    elif is_batch1 "$t"; then
      [[ -s $NEW_GRAPH_DIR/$t.hdf5 ]] || problems+=("$t: no graph in $NEW_GRAPH_DIR")
      ln -sfn "$B1_MODEL_LISTS/$t.txt" "$EXP/model_lists/$t.txt"
    else
      [[ -s $NEW_GRAPH_DIR/$t.hdf5 ]] || problems+=("$t: no graph in $NEW_GRAPH_DIR")
      [[ -n ${AUDIT_DEPEND:-} ]] && continue
      [[ -f $EXP/audit/$t.json ]] || problems+=("$t: not audited (run the audit stage)")
    fi
    [[ -s $EXP/model_lists/$t.txt ]] || problems+=("$t: empty or missing model list")
  done
  (( ${#problems[@]} == 0 )) || { printf '%s\n' "${problems[@]}" >&2; echo "${#problems[@]} problems; nothing submitted." >&2; exit 2; }

  module load miniconda
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate py311_env
  source "$PROJECT_DIR/venv/bin/activate"
  # The committed manifests list targets only; staged/ (git-ignored) gets copies with paths into each arm's data dir.
  mkdir -p "$EXP/staged"
  for arm in "${ARMS[@]}"; do
    data="$EXP/data_$arm"; mkdir -p "$data"
    while read -r t; do
      if is_original "$t"; then src="$OLD_GRAPH_DIR/$t.hdf5"; else src="$NEW_GRAPH_DIR/$t.hdf5"; fi
      ln -sfn "$src" "$data/$t.hdf5"
    done < "$EXP/targets_$arm.txt"
    extra=$(comm -13 <(sort "$EXP/targets_$arm.txt") <(ls "$data" | sed 's/\.hdf5$//' | sort))
    [[ -z $extra ]] || { echo "$data has files outside the manifest: $extra" >&2; exit 2; }
    python - "$EXP/target_splits_$arm.json" "$data" "$EXP/staged/target_splits_$arm.json" <<'PY'
import json, sys
src, data, path = sys.argv[1:4]
m = json.load(open(src)); m['data_path'] = data
for split in m['splits'].values():
    split['paths'] = [f'{data}/{t}.hdf5' for t in split['targets']]
open(path, 'w').write(json.dumps(m, indent=2) + '\n')
PY
  done

  # The full-cohort arm has ~1.6x the training graphs per epoch (~745k vs ~460k). Validating every 10,000 steps there
  # and 6,000 in the batch-1 arm keeps both at ~5 validations per epoch. Estimated ~6.5 h/epoch for the full arm
  # (homolog-free fold 4: 205 min for ~421k graphs), so ~65 h for 10 epochs: the walltime is 7 days, not 3.
  declare -A VAL_EVERY=([batch1_cohort]=6000 [full_cohort]=10000)
  dep=(); [[ -n ${AUDIT_DEPEND:-} ]] && dep=(--dependency="afterok:$AUDIT_DEPEND" --kill-on-invalid-dep=yes)
  for arm in ${RUNS:-${ARMS[*]}}; do
    [[ -n ${VAL_EVERY[$arm]:-} ]] || { echo "Unknown run: $arm" >&2; exit 2; }
    out="$EXP/$arm"
    [[ -e $out ]] && { echo "Refusing to reuse $out; move it away first." >&2; exit 2; }
    targs=("$CONFIG" "$out" --data "$EXP/data_$arm" --model-list-dir "$EXP/model_lists"
           --split-manifest "$EXP/staged/target_splits_$arm.json" --epochs 10 --val-every-steps "${VAL_EVERY[$arm]}"
           --rank-loss-weight 0.3 --targets-per-batch 2)
    python train_gate.py --config "$CONFIG" "${targs[@]:2}" --output-dir /tmp/unused --print-config > /dev/null
    args=(--parsable --export=ALL --array=1-3 --time=6-23:00:00 --job-name="gate_cohort_$arm" "${dep[@]}"
          --output="$out/logs/train_%A_%a.out" --error="$out/logs/train_%A_%a.err")
    if [[ -n ${DRY_RUN:-} ]]; then echo "sbatch ${args[*]} cluster/train_gate_config.slurm ${targs[*]}"; continue; fi
    mkdir -p "$out/logs"
    echo "$arm: $(sbatch "${args[@]}" cluster/train_gate_config.slurm "${targs[@]}") -> $out/gate_rank_seed{7,17,27}"
  done
  ;;
*) echo "Unknown stage: $STAGE (audit|train)" >&2; exit 2 ;;
esac
