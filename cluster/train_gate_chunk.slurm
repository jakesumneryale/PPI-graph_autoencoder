#!/usr/bin/env bash
#SBATCH --job-name=gate_chunk
#SBATCH --partition=pi_co54
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=10G
#SBATCH --time=3-00:00:00
#SBATCH --mail-type=END,FAIL

# One chunk of a chunked GATE run: train until epoch STOP_EPOCH, then stop (train_gate.py --stop-after-epoch).
# The first chunk starts the run; later chunks continue it with --resume from <output_dir>/resume_state.pt, which
# train_gate.py writes at every epoch end. So a chunk that died part-way through can simply be submitted again.
#
#   sbatch cluster/train_gate_chunk.slurm <config.toml> <output_dir> <seed> <stop_epoch> [train_gate.py args]
#
# Submitted by cluster/submit_cv_production.sh. Slurm mails at the end of each chunk (to --mail-user, or to the
# address on file for your account); a chunk that ends before the last epoch leaves <output_dir>/epochNN/ with the
# best-so-far checkpoint evaluated on validation and test.
#
# CPU: main process (one PyTorch/BLAS thread) + (cpus-per-task - 1) spawn loader workers; --num-workers and
# --cpu-threads below always match the allocation.

set -euo pipefail
usage="usage: sbatch cluster/train_gate_chunk.slurm <config.toml> <output_dir> <seed> <stop_epoch> [train_gate.py args]"
CONFIG=${1:?$usage}; OUTPUT_DIR=${2:?$usage}; SEED=${3:?$usage}; STOP_EPOCH=${4:?$usage}
shift 4
PROJECT_DIR="${PROJECT_DIR:-/nfs/roberts/project/pi_co54/jas485/PPI-graph_autoencoder}"
LOADER_WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} - 1 ))
(( LOADER_WORKERS >= 1 )) || { echo "Need at least 2 CPUs per task." >&2; exit 2; }

cd "$PROJECT_DIR"
[[ -f "$CONFIG" ]] || { echo "Config not found: $CONFIG" >&2; exit 2; }
resume=()
if [[ -f "$OUTPUT_DIR/resume_state.pt" ]]; then
  resume=(--resume)
elif [[ -e "$OUTPUT_DIR/gate_model.pt" ]]; then
  echo "Refusing to overwrite $OUTPUT_DIR: it has a checkpoint but no resume_state.pt" >&2; exit 2
fi

module load miniconda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate py311_env
source "$PROJECT_DIR/venv/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
mkdir -p "$OUTPUT_DIR"
nvidia-smi || true
echo "Chunk: ${resume[*]:-new run}, stop after epoch $STOP_EPOCH, seed $SEED -> $OUTPUT_DIR"

python train_gate.py --config "$CONFIG" --seed "$SEED" --output-dir "$OUTPUT_DIR" \
  --num-workers "$LOADER_WORKERS" --cpu-threads 1 --stop-after-epoch "$STOP_EPOCH" "${resume[@]}" "$@"
