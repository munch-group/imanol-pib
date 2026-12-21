#!/bin/bash
#SBATCH --job-name=gpn_human_sm_test
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:l40s:4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --account=imanol-pib
#SBATCH --output=/faststorage/project/imanol-pib/people/imanolhpc/gpn/logs/human_sm_train_test%j.log
#SBATCH --error=/faststorage/project/imanol-pib/people/imanolhpc/gpn/logs/uman_sm_train_test%j.err

# Conda
source ~/.bashrc
conda activate gpn-gpu

# Working Directory
cd /faststorage/project/imanol-pib/people/imanolhpc/gpn

# Diagnostics
echo "Host: $(hostname) | CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "Visible GPUs: $NUM_GPUS"

# Dual-socket (S:0-1) single-node NCCL config
export NCCL_DEBUG=WARN
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export PYTHONUNBUFFERED=1

export MASTER_PORT=$(shuf -i 29500-32000 -n 1)

# Launch
torchrun --standalone --nnodes=1 --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
    -m gpn.cli ss train recipes/gpn_training/human_sm.yaml
