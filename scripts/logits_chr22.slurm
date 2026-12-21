#!/bin/bash
#SBATCH --job-name=gpn_chr22_logits
#SBATCH --account=imanol-pib
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/faststorage/project/imanol-pib/people/imanolhpc/data/chr22_logits/chr22_logits_%j.log

source ~/miniforge3/etc/profile.d/conda.sh
conda activate gpn-gpu

WORK_DIR="/faststorage/project/imanol-pib/people/imanolhpc/data/chr22_logits"
HG38_FASTA="/faststorage/project/imanol-pib/people/imanolhpc/data/human_ref/Homo_sapiens.GRCh38.dna_sm.primary_assembly.fa"
MODEL_PATH="/faststorage/project/imanol-pib/people/imanolhpc/gpn/outputs/gpn_human_sm_4gpu"

mkdir -p "$WORK_DIR"
cd "$WORK_DIR"


# 2. Compute strand-averaged masked-nucleotide logits on GPU (~1-2 min for ~70k sites)
gpn ss logits \
    --input-path chr22_functional_positions.parquet \
    --genome-path "$HG38_FASTA" \
    --window-size 512 \
    --model-path "$MODEL_PATH" \
    --output-path chr22_functional_logits.parquet \
    --per-device-eval-batch-size 512 \
    --dataloader-num-workers 4
