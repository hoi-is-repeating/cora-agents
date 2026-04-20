# Multi-Agent Graph Construction on Cora

CS 570 final project. Role-specialized LLM agents construct multi-view graphs
from the Cora abstract corpus; we analyze the resulting graphs with classical
graph mining (motifs, Louvain communities, Apriori association rules) and
validate with a GAT.

## Emora setup (one time)

Emora convention: everything related to experiments — anaconda, conda envs,
caches, data — lives under `/local/scratch/<netid>/`, **not** your home
directory. Home has a small quota and is shared across servers; scratch is
local and has space.

Replace `<netid>` with your actual netid (e.g. `oskim2`) throughout.

```bash
# 1. land in scratch
cd /local/scratch/<netid>

# 2. unzip project here (or git clone)
unzip ~/cora-agents.zip
cd cora-agents

# 3. run the one-shot setup
bash scripts/emora_setup.sh <netid>
```

The setup script:
- creates `/local/scratch/<netid>/.cache/{huggingface,pip}`
- substitutes `NETID` -> your netid in all `slurm/*.sbatch`
- creates the conda env at `/local/scratch/<netid>/anaconda3/envs/cora-agents`
- appends cache redirection (`XDG_CACHE_HOME`, `HF_HOME`, `TRANSFORMERS_CACHE`,
  `PIP_CACHE_DIR`) to the env's `bin/activate`

Assumes you already followed Emora's anaconda install instructions in
`/usr/local/SLURM/conda-instructions.txt` (anaconda installed at
`/local/scratch/<netid>/anaconda3/`).

## Llama-3.1-8B access

Llama-3.1-8B-Instruct is gated. One-time:

1. Request access at https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct
2. Create a token at https://huggingface.co/settings/tokens (read scope)
3. On emora:

```bash
conda activate /local/scratch/<netid>/anaconda3/envs/cora-agents
huggingface-cli login
```

Ungated alternative if you don't want to wait: change `llm_model` in
`configs/default.yaml` to `Qwen/Qwen2.5-7B-Instruct`.

## Cora abstracts

```bash
bash scripts/download_cora_text.sh
```

## Run order

```bash
# embedding + candidate retrieval (~5 min)
sbatch slurm/embed.sbatch

# generate hand-label CSVs, then label manually (2-3 hours of human work)
python -m src.sample_validation

# vLLM server
sbatch slurm/serve_llm.sbatch

# once server is up, run agents
sbatch slurm/run_agents.sbatch

# cancel server when agents finish
scancel <llm_job_id>

# graph mining (CPU; login node OK)
python -m src.mining.motifs
python -m src.mining.communities
python -m src.mining.rules

# GAT
sbatch slurm/train_gnn.sbatch

# ablation
sbatch slurm/ablation.sbatch
```

## Paper tables

| Table | Produced by |
|---|---|
| 1. Agent validation (P/R/F1) | notebooks/02_agent_validation.ipynb |
| 2. Graph stats per edge set | src/mining/motifs.py |
| 3. Motif counts | src/mining/motifs.py |
| 4. Louvain NMI/ARI vs labels | src/mining/communities.py |
| 5. Apriori rules over agent votes | src/mining/rules.py |
| 6. GAT accuracy across edge sets | src/gnn/train.py |
| 7. LLM vs cosine null | src/ablation.py |

## Notes on Emora

- Scratch is local to each server. Do everything on one server.
- torch installs its own CUDA, so no module load cuda needed.
- No --partition, --mem, or --time in SLURM scripts per Emora conventions.
