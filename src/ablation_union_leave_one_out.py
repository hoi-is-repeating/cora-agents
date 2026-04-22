"""Leave-one-agent-out ablation for the union graph.

Measures whether the full union graph depends heavily on any single agent by
training the same GAT on union_all and on unions with one agent removed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data import load_cora_with_text
from src.gnn.train import train_one


def union_edge_sets(edge_sets: list[torch.Tensor]) -> torch.Tensor:
    """Build an edge-index union using the same logic as src.build_edges."""
    union = torch.cat(edge_sets, dim=1)
    return torch.unique(union.T, dim=0).T


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cw = load_cora_with_text(cfg["cora_dir"])
    data = cw.data

    emb = torch.load(cfg["embeddings_path"])
    assert emb.shape[0] == data.num_nodes, (
        f"embeddings ({emb.shape[0]}) do not match num_nodes ({data.num_nodes})"
    )
    data.x = emb.float()
    print(f"loaded node features from {cfg['embeddings_path']}: shape={tuple(data.x.shape)}")

    edge_dir = Path(cfg["edge_sets_dir"])
    agent_edges = {
        agent: torch.load(edge_dir / f"{agent}.pt")
        for agent in cfg["agents"]
    }

    union_all = union_edge_sets(list(agent_edges.values()))
    conditions = {"union_all": union_all}
    for held_out in cfg["agents"]:
        kept = [edge for agent, edge in agent_edges.items() if agent != held_out]
        conditions[f"minus_{held_out}"] = union_edge_sets(kept)

    rows = []
    union_mean = None
    for condition, edge_index in conditions.items():
        accs = [train_one(data, edge_index, cfg, seed, device) for seed in cfg["gnn"]["seeds"]]
        mean_acc = float(np.mean(accs))
        if condition == "union_all":
            union_mean = mean_acc

        rows.append(dict(
            condition=condition,
            n_edges=edge_index.shape[1] // 2,
            mean_acc=mean_acc,
            std_acc=float(np.std(accs)),
            delta_vs_union_all=0.0 if union_mean is None else mean_acc - union_mean,
        ))
        print(f"{condition}: {rows[-1]}")

    df = pd.DataFrame(rows)
    out_dir = Path(cfg["data_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "table_union_leave_one_out.csv"
    df.to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
