#!/usr/bin/env bash
#SBATCH --job-name=speed-demo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=28G
#SBATCH --time=00:15:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
bash scripts/paper.sh demo "${1:-k24-bos}" --max-new-tokens 24
