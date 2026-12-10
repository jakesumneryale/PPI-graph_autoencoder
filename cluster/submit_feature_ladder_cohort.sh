#!/usr/bin/env bash
# Feature ladder on the full 563-target cohort, under the production rank recipe.
#
# Five cumulative rungs -- core -> +interface degree -> +rSASA_i -> +Voronoi contact area -> +electrostatics --
# x seeds 7/17/27, on ONE fold of gate_run/full_cohort_splits_seq30 so every rung is scored on the same
# homolog-free test targets and the comparison is paired per target.
#
# The top rung IS the production recipe, so it is not retrained: gate_run/cv_production/fold$FOLD/gate_rank_seed*
# are reused as the `electrostatics` rung. That leaves 4 rungs x 3 seeds = 12 GPU runs, and anchors the ladder to
# the number the paper already reports.
#
# Everything except the feature set matches cv_production exactly (configs/gate_rank.toml, EPOCHS=10,
# rank weight 0.3, 2 targets x 8 decoys, --val-every-steps 10000). EPOCHS fixes the cosine schedule, so it must
# stay 10 or the reused top rung is no longer comparable; the train stage refuses anything else.
#
# Run from the repository on a Bouchet login node, after pulling:
#   bash cluster/submit_feature_ladder_cohort.sh train     # stage data + manifest, submit chunk 1 of every run
#                                                          # (CHAIN=1, the default, queues the later chunks afterok)
#   bash cluster/submit_feature_ladder_cohort.sh next      # CHAIN=0: submit the next chunk of every idle run
#   bash cluster/submit_feature_ladder_cohort.sh status    # epochs done, best validation so far, queued jobs
# Options (environment): FOLD=1 EPOCHS=10 CHUNK=5 SEEDS="7 17 27" RUNGS="core degree rsasa voronoi"
#   CHAIN=1 TIME=3-00:00:00 MAIL_USER=<address> DRY_RUN=1
set -euo pipefail
STAGE=${1:?usage: submit_feature_ladder_cohort.sh train|next|status}
export PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
OLD_GRAPH_DIR="${OLD_GRAPH_DIR:-$(dirname "$PROJECT_DIR")/ppi_processed_graphs}"
NEW_GRAPH_DIR="${NEW_GRAPH_DIR:-/gpfs/boyd/pi/pi_co54/jas485/ppi_expansion_graphs}"
MODEL_LISTS="${MODEL_LISTS:-$PROJECT_DIR/gate_run/cohort_size_comparison/model_lists}"   # all 563
SPLITS="$PROJECT_DIR/gate_run/full_cohort_splits_seq30"
EXP="${EXP:-$PROJECT_DIR/gate_run/feature_ladder_cohort}"
CV="${CV:-$PROJECT_DIR/gate_run/cv_production}"        # supplies the reused top rung
CONFIG=configs/gate_rank.toml
FOLD=${FOLD:-1}
EPOCHS=${EPOCHS:-10}; CHUNK=${CHUNK:-5}; CHAIN=${CHAIN:-1}; TIME=${TIME:-3-00:00:00}
read -ra SEED_LIST <<< "${SEEDS:-7 17 27}"
read -ra RUNG_LIST <<< "${RUNGS:-core degree rsasa voronoi}"
VAL_EVERY=10000
(( CHUNK >= 1 && EPOCHS >= 1 )) || { echo "EPOCHS and CHUNK must be positive" >&2; exit 2; }
cd "$PROJECT_DIR"

run_dir() { echo "$EXP/${1}_seed${2}"; }
job_name() { printf 'fl_%s_s%s_e%02d' "$1" "$2" "$3"; }

# Per-rung features, written into RUNG_ARGS. edge_recon_features is held fixed at the core edge features on
# every rung, so the reconstruction half of the loss is identical and only the inputs change.
#
# Every rung states both normalisation options, and the lower ones state them EMPTY. configs/gate_rank.toml sets
# edge_feature_transforms and standardize_edge_features for the full feature set; the config becomes argparse's
# defaults, so dropping voronoi_contact_area from --edge-features without clearing them leaves a transform naming
# a feature the rung does not use, which ProteinGraphHDF5Dataset rejects with a KeyError seconds into the job.
# RUNG_ARGS is an array because an empty word does not survive the unquoted command substitution that a
# string-returning function requires.
RUNG_ARGS=()
set_rung_args() {
  local node edge extra=(--edge-feature-transforms "" --standardize-edge-features "")
  case "$1" in
    core)
      node="aa_type,chain,interface_nodes"
      edge="interface_edges,ca_dist" ;;
    degree)
      node="aa_type,chain,interface_nodes,interface_node_degree"
      edge="interface_edges,ca_dist" ;;
    rsasa)
      node="aa_type,chain,interface_nodes,interface_node_degree,rsasa_i_node"
      edge="interface_edges,ca_dist" ;;
    voronoi)
      node="aa_type,chain,interface_nodes,interface_node_degree,rsasa_i_node"
      edge="interface_edges,ca_dist,voronoi_contact_area,voronoi_contact_missing"
      extra=(--edge-feature-transforms "voronoi_contact_area=log1p"
             --standardize-edge-features "voronoi_contact_area") ;;
    electrostatics)
      # the production recipe; normally reused from cv_production rather than retrained
      node="aa_type,chain,interface_nodes,interface_node_degree,rsasa_i_node"
      edge="interface_edges,ca_dist,voronoi_contact_area,voronoi_contact_missing,v_es"
      extra=(--edge-feature-transforms "voronoi_contact_area=log1p"
             --standardize-edge-features "voronoi_contact_area,v_es") ;;
    *) echo "Unknown rung: $1" >&2; return 2 ;;
  esac
  # v_es is signed, so it is z-scored but never log1p'd.
  RUNG_ARGS=(--node-features "$node" --edge-features "$edge"
             --edge-recon-features "interface_edges,ca_dist" "${extra[@]}")
}

train_args() {   # options shared by every chunk of every rung
  echo --data "$EXP/data" --model-list-dir "$MODEL_LISTS" --split-manifest "$EXP/staged/stratified_fold$FOLD.json" \
       --epochs "$EPOCHS" --val-every-steps "$VAL_EVERY" --rank-loss-weight 0.3 --targets-per-batch 2
}

completed_epoch() {   # run dir -> epochs finished (0 if not started)
  [[ -f $1/resume_state.pt ]] || { echo 0; return; }
  python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['epoch'])" "$1/resume_state.pt"
}

submit_chunk() {   # rung seed stop_epoch [dependency] -> prints job id
  local rung=$1 seed=$2 stop=$3 dep=${4:-} out; out=$(run_dir "$rung" "$seed")
  local args=(--parsable --export=ALL --time="$TIME" --job-name="$(job_name "$rung" "$seed" "$stop")"
              --output="$out/logs/chunk_e$(printf %02d "$stop")_%j.out"
              --error="$out/logs/chunk_e$(printf %02d "$stop")_%j.err")
  [[ -n ${MAIL_USER:-} ]] && args+=(--mail-user="$MAIL_USER")
  [[ -n $dep ]] && args+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
  # shellcheck disable=SC2046
  set_rung_args "$rung"
  local cmd=(sbatch "${args[@]}" cluster/train_gate_chunk.slurm "$CONFIG" "$out" "$seed" "$stop" \
             $(train_args) "${RUNG_ARGS[@]}")
  if [[ -n ${DRY_RUN:-} ]]; then echo "${cmd[*]}" >&2; echo "DRY${rung}${seed}${stop}"; return; fi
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
  (( EPOCHS == 10 )) || { echo "EPOCHS must stay 10 to match the reused cv_production top rung (got $EPOCHS)." >&2; exit 2; }
  [[ -f $SPLITS/target_assignments.csv ]] || { echo "Missing $SPLITS; sync the repository." >&2; exit 2; }
  # The reused top rung has to be there, finished, and trained on this fold with this recipe.
  for s in "${SEED_LIST[@]}"; do
    ref="$CV/fold$FOLD/gate_rank_seed$s"
    [[ -f $ref/run_config.toml ]] || { echo "Top rung missing: $ref (need the finished cv_production run)" >&2; exit 2; }
    grep -qx 'epochs = 10' "$ref/run_config.toml" || { echo "$ref was not a 10-epoch run" >&2; exit 2; }
    grep -qx 'rank_loss_weight = 0.3' "$ref/run_config.toml" || { echo "$ref was not the rank-0.3 recipe" >&2; exit 2; }
  done
  for r in "${RUNG_LIST[@]}"; do for s in "${SEED_LIST[@]}"; do
    [[ -e $(run_dir "$r" "$s") ]] && { echo "Refusing to reuse $(run_dir "$r" "$s"); move it away first." >&2; exit 2; }
    set_rung_args "$r"
  done; done

  # One symlink data directory with all 563 graphs and the staged manifest for this fold.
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
  python - "$SPLITS/stratified_fold$FOLD.json" "$EXP/data" "$EXP/staged/stratified_fold$FOLD.json" <<'PY'
import json, sys
src, data, path = sys.argv[1:4]
m = json.load(open(src)); m['data_path'] = data; m.pop('original_data_path', None)
for split in m['splits'].values():
    split['paths'] = [f'{data}/{t}.hdf5' for t in split['targets']]
open(path, 'w').write(json.dumps(m, indent=2) + '\n')
PY
  # Cheap login-node check that every rung's options resolve; no data is read. --print-config returns before the
  # dataset is built, so it cannot reach the check that ProteinGraphHDF5Dataset makes on its arguments: repeat it
  # here, against the resolved configuration, so an option inherited from $CONFIG cannot kill the job on the node.
  for r in "${RUNG_LIST[@]}"; do
    set_rung_args "$r"
    # shellcheck disable=SC2046
    python train_gate.py --config "$CONFIG" $(train_args) "${RUNG_ARGS[@]}" \
      --output-dir /tmp/unused --print-config > "$EXP/staged/resolved_$r.toml" \
      || { echo "Rung $r did not resolve; nothing submitted." >&2; exit 2; }
    python - "$r" "$EXP/staged/resolved_$r.toml" <<'PY' || exit 2
import re, sys
rung, path = sys.argv[1:3]
cfg = dict(re.findall(r'^(\w+) = "(.*)"$', open(path).read(), re.M))
names = lambda key: {s.strip() for s in cfg.get(key, "").split(",") if s.strip()}
edges = names("edge_features")
normalized = names("standardize_edge_features") | {p.split("=")[0].strip() for p in names("edge_feature_transforms")}
missing = sorted(normalized - edges)
if missing:
    sys.exit(f"Rung {rung}: {missing} transformed or standardized but absent from edge_features "
             f"{sorted(edges)}; nothing submitted.")
PY
  done

  echo "Fold $FOLD, $EPOCHS epochs, chunks of $CHUNK. Top rung reused from $CV/fold$FOLD."
  for s in "${SEED_LIST[@]}"; do for r in "${RUNG_LIST[@]}"; do
    stop=$(( CHUNK < EPOCHS ? CHUNK : EPOCHS )); job=$(submit_chunk "$r" "$s" "$stop"); jobs="$job"
    while (( CHAIN && stop < EPOCHS )); do
      stop=$(( stop + CHUNK < EPOCHS ? stop + CHUNK : EPOCHS )); job=$(submit_chunk "$r" "$s" "$stop" "$job"); jobs+=" $job"
    done
    echo "rung $r seed $s: $jobs -> $(run_dir "$r" "$s")"
  done; done
  ;;
next)
  activate
  for s in "${SEED_LIST[@]}"; do for r in "${RUNG_LIST[@]}"; do
    out=$(run_dir "$r" "$s"); [[ -d $out ]] || { echo "rung $r seed $s: not started (run the train stage)"; continue; }
    if squeue -h -u "$USER" -o %j | grep -q "^$(printf 'fl_%s_s%s_' "$r" "$s")"; then
      echo "rung $r seed $s: has a queued/running chunk"; continue; fi
    done_ep=$(completed_epoch "$out")
    (( done_ep >= EPOCHS )) && { echo "rung $r seed $s: finished ($done_ep epochs)"; continue; }
    stop=$(( done_ep + CHUNK < EPOCHS ? done_ep + CHUNK : EPOCHS ))
    echo "rung $r seed $s: epochs done $done_ep -> $(submit_chunk "$r" "$s" "$stop") (stops after $stop)"
  done; done
  ;;
status)
  activate
  queued=$(squeue -h -u "$USER" -o '%j %T' | grep '^fl_' || true)
  for s in "${SEED_LIST[@]}"; do for r in "${RUNG_LIST[@]}"; do
    out=$(run_dir "$r" "$s"); [[ -d $out ]] || { echo "rung $r seed $s: not started"; continue; }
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
    jobs=$(echo "$queued" | awk -v p="$(printf 'fl_%s_s%s_' "$r" "$s")" 'index($1, p) == 1 {printf "%s(%s) ", $1, $2}')
    echo "rung $r seed $s: $(completed_epoch "$out")/$EPOCHS epochs; ${best:-no validation yet}; ${jobs:-no jobs queued}"
  done; done
  for s in "${SEED_LIST[@]}"; do
    echo "rung electrostatics seed $s: reused from $CV/fold$FOLD/gate_rank_seed$s"
  done
  ;;
*) echo "Unknown stage: $STAGE (train|next|status)" >&2; exit 2 ;;
esac
