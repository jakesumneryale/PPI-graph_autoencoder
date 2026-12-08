#!/usr/bin/env bash
#SBATCH --job-name=geom_sidecars
#SBATCH --partition=pi_co54
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00

# One array task per target: build the geometry/packing/native sidecar the next-generation experiments read
# (gate_run/next_gen/build_geometry_sidecars.py). Serial, so one CPU per task per AGENTS.md; the work is a
# per-decoy loop of solvent-accessibility and neighbour-geometry calculations, about 0.2 s per decoy, so a
# 1,900-decoy target takes roughly 10 minutes.
#
#   sbatch --array=0-562 cluster/build_geometry_sidecars.slurm
#
# Environment: TARGET_LIST (default: every graph in GRAPH_DIR), GRAPH_DIR, MODELS_DIR (the extra-scoring model
# HDF5s), NATIVE_DIRS, OUT_DIR. Every task writes <OUT_DIR>/sidecars/<target>.hdf5 and the matching model list
# <OUT_DIR>/model_lists/<target>.txt, which the training run uses to skip decoys with no sidecar.
#
# Re-running is safe: a target whose sidecar already exists is skipped unless FORCE=1.

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-/nfs/roberts/project/pi_co54/jas485/PPI-graph_autoencoder}"
# The cohort's graphs live in two places: the 417 expansion targets and the 146 originals.
GRAPH_DIR="${GRAPH_DIR:-/gpfs/boyd/pi/pi_co54/jas485/ppi_expansion_graphs}"
OLD_GRAPH_DIR="${OLD_GRAPH_DIR:-$(dirname "${PROJECT_DIR:-/nfs/roberts/project/pi_co54/jas485/PPI-graph_autoencoder}")/ppi_processed_graphs}"
GRAPH_DIRS="${GRAPH_DIRS:-$GRAPH_DIR $OLD_GRAPH_DIR}"
EXTRA="${EXTRA:-/gpfs/boyd/pi/pi_co54/jas485/extra_scoring}"
MODELS_DIR="${MODELS_DIR:-$EXTRA}"
NATIVE_DIRS="${NATIVE_DIRS:-$EXTRA/natives_H $EXTRA/natives_H_original}"
OUT_DIR="${OUT_DIR:-$PROJECT_DIR/gate_run/next_gen_data}"
cd "$PROJECT_DIR"

mapfile -t TARGETS < <(if [[ -n ${TARGET_LIST:-} ]]; then cat "$TARGET_LIST"; else
  find $GRAPH_DIRS -maxdepth 1 -name '*.hdf5' -printf '%f\n' | sed 's/\.hdf5$//' | sort -u; fi)
TARGET=${TARGETS[${SLURM_ARRAY_TASK_ID:?set --array}]:?array index past the end of the target list}
graph=""
for directory in $GRAPH_DIRS; do [[ -f $directory/$TARGET.hdf5 ]] && graph="$directory/$TARGET.hdf5" && break; done
[[ -n $graph ]] || { echo "$TARGET: no graph in $GRAPH_DIRS" >&2; exit 2; }
OUT="$OUT_DIR/sidecars/$TARGET.hdf5"
if [[ -s $OUT && -z ${FORCE:-} ]]; then echo "$TARGET: sidecar exists, skipping"; exit 0; fi

native=""
for directory in $NATIVE_DIRS; do
  for name in "$TARGET" "${TARGET}_complex_H"; do
    [[ -f $directory/$name.pdb ]] && native="$directory/$name.pdb" && break 2
  done
done
[[ -n $native ]] || { echo "$TARGET: no native structure in $NATIVE_DIRS" >&2; exit 2; }

models=()
for set_name in models_original models_batch1 models_batch2 models_batch3; do
  [[ -f $MODELS_DIR/$set_name/$TARGET.h5 ]] && models+=(--models-h5 "$MODELS_DIR/$set_name/$TARGET.h5")
done
(( ${#models[@]} )) || { echo "$TARGET: no model HDF5 under $MODELS_DIR" >&2; exit 2; }

module load miniconda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate py311_env
source "$PROJECT_DIR/venv/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE
mkdir -p "$OUT_DIR/sidecars" "$OUT_DIR/model_lists" "$OUT_DIR/logs"

python gate_run/next_gen/build_geometry_sidecars.py \
  --graph "$graph" --native "$native" "${models[@]}" \
  --out "$OUT.partial" --model-list-out "$OUT_DIR/model_lists/$TARGET.txt" --check --quiet
mv "$OUT.partial" "$OUT"
echo "$TARGET: done"
