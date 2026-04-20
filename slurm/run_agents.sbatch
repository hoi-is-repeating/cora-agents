#!/bin/bash
#SBATCH --job-name=cora_agents
#SBATCH --output=logs/agents_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

cd /local/scratch/oskim2/cora-agents

source ~/.bashrc
conda activate /local/scratch/oskim2/anaconda3/envs/cora-agents

export XDG_CACHE_HOME=/local/scratch/oskim2/.cache
export HF_HOME=/local/scratch/oskim2/.cache/huggingface

# wait until endpoint file exists and server is responsive
while [ ! -s data/llm_endpoint.txt ]; do
  echo "waiting for data/llm_endpoint.txt..."
  sleep 5
done
ENDPOINT=$(cat data/llm_endpoint.txt)
echo "using LLM endpoint: ${ENDPOINT}"

# poll health
for i in $(seq 1 60); do
  if curl -s "http://${ENDPOINT}/v1/models" > /dev/null; then
    echo "server up"
    break
  fi
  sleep 5
done

python -m src.agents
python -m src.build_edges
