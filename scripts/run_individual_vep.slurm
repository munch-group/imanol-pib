#!/bin/bash
#SBATCH --job-name=gpn_vep_chr22
#SBATCH --account=imanol-pib
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:55:00
#SBATCH --output=/faststorage/project/imanol-pib/people/imanolhpc/gpn/logs/vep_chr22_%j.out
#SBATCH --error=/faststorage/project/imanol-pib/people/imanolhpc/gpn/logs/vep_chr22_%j.err

set -euo pipefail

# 1. Activate Conda environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gpn-gpu

# 2. Prevent Hugging Face / Transformers from attempting external network calls on compute nodes
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SCRIPT_DIR="/faststorage/project/imanol-pib/people/imanolhpc/imanol-pib/scripts"

echo "=== Step 2: Building individual H1/H2 FASTAs and running GPN VEP ==="
python "${SCRIPT_DIR}/run_individual_vep.py"

echo "=== Job completed successfully ==="
