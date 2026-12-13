#!/bin/bash
# Scores logged turns with steering vectors in place of messages (scripts/steer_score.py):
# sbatch steer_score.sbatch <model> <grid folders...> [options]
#
#SBATCH --job-name=steer_score
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=giacomo.antonelli4@studio.unibo.it
#SBATCH --partition=l40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
set -euo pipefail

MODEL="${1:?usage: sbatch scripts/slurm/steer_score.sbatch <model> <grid folder>... [options]}"
shift

cd "${SLURM_SUBMIT_DIR}"
source scripts/slurm/env.sh
source "${MAS_VENV}/bin/activate"
source scripts/slurm/keep_files.sh
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "node=$(hostname) job=${SLURM_JOB_ID} model=${MODEL} args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/steer_score.py "${MODEL}" "$@"
