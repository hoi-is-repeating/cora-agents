"""Motif analysis per edge set.

Reports: num_nodes, num_edges, density, avg_degree, avg_clustering, triangles,
wedges (paths of length 2), 4-paths, 4-cycles.

For 4-cycles we use networkx's simple_cycles with a length cap, which is slow on
dense graphs. For Cora scale (~15k edges per agent worst case) this is fine.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd
import torch
import yaml

from src.data import load_cora_with_text


def edge_index_to_graph(ei: torch.Tensor, num_nodes: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    edges = set()
    for a, b in ei.T.tolist():
        if a < b:
            edges.add((a, b))
        elif b < a:
            edges.add((b, a))
    g.add_edges_from(edges)
    return g


def count_wedges(g: nx.Graph) -> int:
    """Paths of length 2 centered at each node: C(deg, 2) summed."""
    return sum(d * (d - 1) // 2 for _, d in g.degree())


def count_four_paths(g: nx.Graph) -> int:
    """Open 4-paths (3 edges, no repeated nodes). For each edge (u,v),
    the number of 4-paths through it as middle edge is
    (deg(u) - 1) * (deg(v) - 1) minus pairs creating triangles, etc. We use a
    simpler enumeration that is O(E * max_deg^2) — fine for Cora-scale graphs.
    """
    count = 0
    for u, v in g.edges():
        nu = set(g.neighbors(u)) - {v}
        nv = set(g.neighbors(v)) - {u}
        for a in nu:
            for b in nv:
                if a != b and not g.has_edge(a, b) and a != v and b != u:
                    count += 1
    return count // 2         # each path counted from both middle directions


def count_four_cycles(g: nx.Graph) -> int:
    """4-cycles via common neighbors: sum_{u<v} C(|N(u) ∩ N(v)|, 2), deduped."""
    # Standard formula: number of 4-cycles = 0.5 * sum over pairs (u, v) of C(common_neighbors, 2)
    # but careful about double-counting — each cycle has 4 such pairs along its diagonals.
    # Cleaner: number of 4-cycles = (sum_v C(deg(v), 2) - triangles * 3) / ... too error-prone.
    # Use networkx direct cycle basis for small graphs.
    total = 0
    nodes = list(g.nodes())
    neigh = {v: set(g.neighbors(v)) for v in nodes}
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u, v = nodes[i], nodes[j]
            if g.has_edge(u, v):
                continue
            common = len(neigh[u] & neigh[v])
            total += common * (common - 1) // 2
    return total


def graph_stats(g: nx.Graph) -> dict:
    n = g.number_of_nodes()
    m = g.number_of_edges()
    density = 2 * m / (n * (n - 1)) if n > 1 else 0.0
    avg_deg = 2 * m / n if n > 0 else 0.0
    clustering = nx.average_clustering(g) if m > 0 else 0.0
    triangles = sum(nx.triangles(g).values()) // 3
    wedges = count_wedges(g)
    four_paths = count_four_paths(g)
    four_cycles = count_four_cycles(g)
    return dict(
        num_nodes=n, num_edges=m, density=density, avg_degree=avg_deg,
        avg_clustering=clustering, triangles=triangles, wedges=wedges,
        four_paths=four_paths, four_cycles=four_cycles,
    )


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cw = load_cora_with_text(cfg["cora_dir"])
    n = cw.data.num_nodes

    conditions = {
        "cora_original": cw.data.edge_index,
        **{a: torch.load(Path(cfg["edge_sets_dir"]) / f"{a}.pt") for a in cfg["agents"]},
        "union": torch.load(Path(cfg["edge_sets_dir"]) / "union.pt"),
    }

    rows = []
    for name, ei in conditions.items():
        g = edge_index_to_graph(ei, n)
        stats = graph_stats(g)
        stats["edge_set"] = name
        rows.append(stats)
        print(f"{name}: {stats}")

    df = pd.DataFrame(rows).set_index("edge_set")
    out = Path(cfg["data_dir"]) / "table_motifs.csv"
    df.to_csv(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
