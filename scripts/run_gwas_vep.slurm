#!/bin/bash
#SBATCH --job-name=gpn_gwas
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:55:00
#SBATCH --output=/faststorage/project/imanol-pib/people/imanolhpc/data/gwas/gwas_vep_%j.log

set -euo pipefail

source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpn-gpu

BASE="/faststorage/project/imanol-pib/people/imanolhpc"
GWAS_DIR="${BASE}/data/gwas"
FASTA="${BASE}/data/human_ref/Homo_sapiens.GRCh38.dna.primary_assembly.fa"
MODEL_PATH="${BASE}/gpn/outputs/gpn_human_sm_4gpu"

gpn ss vep \
    --input-path "${GWAS_DIR}/chr22_gwas_snps.parquet" \
    --genome-path "${FASTA}" \
    --window-size 512 \
    --model-path "${MODEL_PATH}" \
    --output-path "${GWAS_DIR}/chr22_gwas_vep_scores.parquet" \
    --per-device-eval-batch-size 512
