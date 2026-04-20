#!/bin/bash
#SBATCH --job-name=cora_embed
#SBATCH --output=logs/embed_%j.out
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

cd /local/scratch/oskim2/cora-agents

source ~/.bashrc
conda activate /local/scratch/oskim2/anaconda3/envs/cora-agents

export XDG_CACHE_HOME=/local/scratch/oskim2/.cache
export HF_HOME=/local/scratch/oskim2/.cache/huggingface
export TRANSFORMERS_CACHE=/local/scratch/oskim2/.cache/huggingface

python -m src.embed
