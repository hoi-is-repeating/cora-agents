"""Ablation: for each LLM agent's edge set, build a "null" edge set with the same
number of edges but selected purely by cosine similarity (no LLM). Compare
graph statistics and downstream GNN accuracy.

If the null matches or beats the LLM agent, the agent's reasoning is not
contributing beyond embedding geometry. If the LLM beats the null by a clear
margin across metrics, the agent is adding signal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from src.data import load_cora_with_text
from src.gnn.train import train_one
from src.mining.motifs import edge_index_to_graph, graph_stats


def topk_edges_by_similarity(emb: torch.Tensor, num_edges: int) -> torch.Tensor:
    """Return edge_index with `num_edges` undirected edges of highest cosine similarity."""
    n = emb.size(0)
    sim = emb @ emb.T
    sim.fill_diagonal_(float("-inf"))
    # take upper triangular only to avoid duplicates
    iu = torch.triu_indices(n, n, offset=1)
    sims = sim[iu[0], iu[1]]
    topk = torch.topk(sims, k=num_edges).indices
    src = iu[0][topk]
    dst = iu[1][topk]
    ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
    return ei


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cw = load_cora_with_text(cfg["cora_dir"])
    emb = torch.load(cfg["embeddings_path"])
    cw.data.x = emb.float()
    print(f"loaded node features: shape={tuple(cw.data.x.shape)}")

    rows = []
    for agent in cfg["agents"]:
        llm_ei = torch.load(Path(cfg["edge_sets_dir"]) / f"{agent}.pt")
        num_edges = llm_ei.shape[1] // 2
        null_ei = topk_edges_by_similarity(emb, num_edges)
        torch.save(null_ei, Path(cfg["edge_sets_dir"]) / f"{agent}_null.pt")

        g_llm = edge_index_to_graph(llm_ei, cw.data.num_nodes)
        g_null = edge_index_to_graph(null_ei, cw.data.num_nodes)

        accs_llm = [train_one(cw.data, llm_ei, cfg, s, device) for s in cfg["gnn"]["seeds"]]
        accs_null = [train_one(cw.data, null_ei, cfg, s, device) for s in cfg["gnn"]["seeds"]]

        rows.append(dict(
            agent=agent,
            n_edges=num_edges,
            llm_mean_acc=float(np.mean(accs_llm)),
            llm_std_acc=float(np.std(accs_llm)),
            null_mean_acc=float(np.mean(accs_null)),
            null_std_acc=float(np.std(accs_null)),
            llm_triangles=graph_stats(g_llm)["triangles"],
            null_triangles=graph_stats(g_null)["triangles"],
            llm_clustering=graph_stats(g_llm)["avg_clustering"],
            null_clustering=graph_stats(g_null)["avg_clustering"],
        ))
        print(rows[-1])

    df = pd.DataFrame(rows).set_index("agent")
    out = Path(cfg["data_dir"]) / "table_ablation.csv"
    df.to_csv(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
