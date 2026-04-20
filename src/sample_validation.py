"""Sample candidate pairs for manual validation labeling.

Produces data/validation/{agent}.csv with 100 pairs per agent, sampled across
the similarity distribution so labeling covers easy and hard cases.
Partner labels the `label` column manually (1=related per this agent's criterion, 0=not).

Then notebooks/02_agent_validation.ipynb joins these labels against the agent
vote parquets to compute precision, recall, and F1 per agent, and sweeps the
confidence threshold.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
import yaml

from src.agents import dedupe_undirected
from src.data import load_cora_with_text


def stratified_sample(pairs: list[tuple[int, int]], sims: np.ndarray, n: int, seed: int = 0) -> list[int]:
    """Sample n indices into `pairs` stratified by similarity quintile."""
    rng = np.random.default_rng(seed)
    per_bin = n // 5
    idx = np.argsort(sims)
    bins = np.array_split(idx, 5)
    chosen = []
    for b in bins:
        chosen.extend(rng.choice(b, size=per_bin, replace=False).tolist())
    return chosen


def main(config_path: str = "configs/default.yaml", per_agent: int = 100):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cw = load_cora_with_text(cfg["cora_dir"])
    emb = torch.load(cfg["embeddings_path"])
    candidates = torch.load(cfg["candidates_path"])
    pairs = dedupe_undirected(candidates)

    sims = np.array([float(emb[i] @ emb[j]) for i, j in pairs])

    out_dir = Path(cfg["data_dir"]) / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    for a_idx, agent in enumerate(cfg["agents"]):
        chosen = stratified_sample(pairs, sims, per_agent, seed=a_idx)
        path = out_dir / f"{agent}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["i", "j", "cos_sim", "title_i", "abstract_i",
                        "title_j", "abstract_j", "label"])
            for k in chosen:
                i, j = pairs[k]
                w.writerow([i, j, f"{sims[k]:.4f}",
                            cw.titles[i], cw.abstracts[i][:500],
                            cw.titles[j], cw.abstracts[j][:500], ""])
        print(f"{agent}: wrote {per_agent} pairs to {path}")


if __name__ == "__main__":
    main()
