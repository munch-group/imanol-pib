#!/bin/bash
#SBATCH --job-name=gpn_brass_emb
#SBATCH --partition=gpu-short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --account=imanol-pib
#SBATCH --output=/faststorage/project/imanol-pib/people/imanolhpc/data/genomes-brassicales-balanced-v1/embeddings/embed_%j.log
#SBATCH --error=/faststorage/project/imanol-pib/people/imanolhpc/data/genomes-brassicales-balanced-v1/embeddings/embed_%j.err

source ~/.bashrc
conda activate gpn-gpu

DATA_DIR="/faststorage/project/imanol-pib/people/imanolhpc/data/genomes-brassicales-balanced-v1/embeddings"
GENOME_FASTA="/faststorage/project/imanol-pib/people/imanolhpc/data/arabidopsis_ref/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa"
MODEL_CKPT="/faststorage/project/imanol-pib/people/imanolhpc/gpn/outputs/gpn_4gpu_scratch/checkpoint-120000"

cd /faststorage/project/imanol-pib/people/imanolhpc/gpn
mkdir -p "/tmp/gpn_emb_${SLURM_JOB_ID}"

python -m gpn.cli ss embedding \
    --input-path "$DATA_DIR/chr5_annotated_intervals.parquet" \
    --genome-path "$GENOME_FASTA" \
    --center-window-size 100 \
    --model-path "$MODEL_CKPT" \
    --output-path "$DATA_DIR/chr5_gpn_embeddings.parquet" \
    --output-dir "/tmp/gpn_emb_${SLURM_JOB_ID}" \
    --per-device-eval-batch-size 128 \
    --dataloader-num-workers 4

rm -rf "/tmp/gpn_emb_${SLURM_JOB_ID}"
