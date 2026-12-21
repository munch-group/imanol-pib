#!/bin/bash
#SBATCH --job-name=gpn_chr22_emb
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --account=imanol-pib
#SBATCH --output=/faststorage/project/imanol-pib/people/imanolhpc/data/chr22_embeddings/embed_%j.log
#SBATCH --error=/faststorage/project/imanol-pib/people/imanolhpc/data/chr22_embeddings/embed_%j.err

source ~/.bashrc
conda activate gpn-gpu

DATA_DIR="/faststorage/project/imanol-pib/people/imanolhpc/data/chr22_embeddings"
GENOME_FASTA="/faststorage/project/imanol-pib/people/imanolhpc/data/human_ref/Homo_sapiens.GRCh38.dna_sm.primary_assembly.fa"
MODEL_CKPT="/faststorage/project/imanol-pib/people/imanolhpc/gpn/outputs/gpn_4gpu_human_sm/checkpoint-95000"

cd /faststorage/project/imanol-pib/people/imanolhpc/gpn
mkdir -p "/tmp/gpn_emb_${SLURM_JOB_ID}"

python -m gpn.cli ss embeddings \
    --input-path "$DATA_DIR/chr22_annotated_intervals.parquet" \
    --genome-path "$GENOME_FASTA" \
    --center-window-size 100 \
    --model-path "$MODEL_CKPT" \
    --output-path "$DATA_DIR/chr22_gpn_embeddings.parquet" \
    --output-dir "/tmp/gpn_emb_${SLURM_JOB_ID}" \
    --per-device-eval-batch-size 128 \
    --bf16-full-eval \
    --dataloader-num-workers 4

rm -rf "/tmp/gpn_emb_${SLURM_JOB_ID}"
