#!/bin/bash
#SBATCH --job-name=mew_cnn
#SBATCH --partition=gpu
#SBATCH --account=bioe610
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --output=results/slurm_%j.out

set -euo pipefail

module purge
module load cuda/12.4
module load miniconda3/20240410
conda activate MEW_CNN

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"

for v in 3.5 3.7 3.8 3.9 4.0 4.1 4.2 4.5 5.0; do
    python -u scripts/train_cnn.py --holdout $v --epochs 3
done

echo "Finished at $(date)"
