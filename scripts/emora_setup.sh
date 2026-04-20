#!/bin/bash
# One-shot Emora setup. Run this once on emora after unzipping the project.
#
# Usage:
#   cd /local/scratch/<netid>/cora-agents
#   bash scripts/emora_setup.sh <netid>
#
# What it does:
#   1. Verifies you are in /local/scratch/<netid>
#   2. Creates the scratch cache directory and exports XDG_CACHE_HOME / HF_HOME
#   3. Rewrites all slurm/*.sbatch to substitute NETID -> your netid
#   4. Rewrites configs/default.yaml paths if needed
#   5. Creates the conda env under /local/scratch/<netid>/anaconda3/envs/cora-agents

set -e

if [ -z "$1" ]; then
  echo "usage: bash scripts/emora_setup.sh <netid>"
  exit 1
fi
NETID=$1
SCRATCH=/local/scratch/${NETID}

if [[ "$PWD" != "${SCRATCH}"* ]]; then
  echo "ERROR: run this from inside ${SCRATCH}/cora-agents, not $PWD"
  exit 1
fi

echo "== setting up cache dirs =="
mkdir -p "${SCRATCH}/.cache/huggingface" "${SCRATCH}/.cache/pip"

echo "== substituting NETID in slurm scripts =="
for f in slurm/*.sbatch; do
  sed -i "s|/local/scratch/NETID|/local/scratch/${NETID}|g" "$f"
  echo "  updated $f"
done

echo "== creating conda env =="
if [ ! -d "${SCRATCH}/anaconda3/envs/cora-agents" ]; then
  source ~/.bashrc
  # use the anaconda3 in scratch
  export PATH="${SCRATCH}/anaconda3/bin:$PATH"
  conda env create -f environment.yml -p "${SCRATCH}/anaconda3/envs/cora-agents"
else
  echo "  env already exists at ${SCRATCH}/anaconda3/envs/cora-agents"
fi

echo "== patching env activate script to redirect cache =="
ACT="${SCRATCH}/anaconda3/envs/cora-agents/bin/activate"
if [ -f "$ACT" ] && ! grep -q "XDG_CACHE_HOME" "$ACT"; then
  cat >> "$ACT" <<EOF

# --- redirect caches to scratch ---
export XDG_CACHE_HOME=${SCRATCH}/.cache
export HF_HOME=${SCRATCH}/.cache/huggingface
export TRANSFORMERS_CACHE=${SCRATCH}/.cache/huggingface
export PIP_CACHE_DIR=${SCRATCH}/.cache/pip
EOF
  echo "  patched $ACT"
else
  echo "  activate script already patched or not found"
fi

echo ""
echo "== done =="
echo ""
echo "next steps:"
echo "  1. conda activate ${SCRATCH}/anaconda3/envs/cora-agents"
echo "  2. huggingface-cli login   # to access Llama-3.1-8B-Instruct"
echo "  3. bash scripts/download_cora_text.sh"
echo "  4. sbatch slurm/embed.sbatch"
