"""Louvain community detection per edge set, scored against ground-truth labels."""

from __future__ import annotations

from pathlib import Path

import community as community_louvain    # python-louvain
import pandas as pd
import torch
import yaml
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.data import load_cora_with_text
from src.mining.motifs import edge_index_to_graph


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cw = load_cora_with_text(cfg["cora_dir"])
    labels = cw.data.y.tolist()
    n = cw.data.num_nodes

    conditions = {
        "cora_original": cw.data.edge_index,
        **{a: torch.load(Path(cfg["edge_sets_dir"]) / f"{a}.pt") for a in cfg["agents"]},
        "union": torch.load(Path(cfg["edge_sets_dir"]) / "union.pt"),
    }

    rows = []
    for name, ei in conditions.items():
        g = edge_index_to_graph(ei, n)
        # Isolates get assigned to their own singleton community
        partition = community_louvain.best_partition(
            g, resolution=cfg["louvain_resolution"], random_state=0,
        )
        preds = [partition[i] for i in range(n)]
        nmi = normalized_mutual_info_score(labels, preds)
        ari = adjusted_rand_score(labels, preds)
        rows.append(dict(edge_set=name, num_communities=len(set(preds)),
                         nmi=nmi, ari=ari))
        print(f"{name}: {rows[-1]}")

    df = pd.DataFrame(rows).set_index("edge_set")
    out = Path(cfg["data_dir"]) / "table_communities.csv"
    df.to_csv(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
