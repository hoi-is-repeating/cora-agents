#!/bin/bash
#SBATCH --job-name=cora_llm
#SBATCH --output=logs/llm_%j.out
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

cd /local/scratch/oskim2/cora-agents

source ~/.bashrc
conda activate /local/scratch/oskim2/anaconda3/envs/cora-agents

export XDG_CACHE_HOME=/local/scratch/oskim2/.cache
export HF_HOME=/local/scratch/oskim2/.cache/huggingface
export TRANSFORMERS_CACHE=/local/scratch/oskim2/.cache/huggingface

# Pick a free port, write host:port for run_agents.sbatch to read
PORT=$((RANDOM % 10000 + 20000))
HOST=$(hostname)
echo "${HOST}:${PORT}" > data/llm_endpoint.txt
echo "vLLM endpoint: ${HOST}:${PORT}"

python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.2-3B-Instruct \
  --host 0.0.0.0 \
  --port $PORT \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
  --guided-decoding-backend lm-format-enforcer \
