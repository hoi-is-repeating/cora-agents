"""Load an OGBN-Arxiv subset with raw titles + abstracts.

We sample a connected, dense subgraph via BFS from high-degree seed nodes so
the induced subgraph has enough edges for meaningful graph mining.
"""

from __future__ import annotations

import csv
import gzip
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.data import Data


TITLEABS_URL = "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz"


@dataclass
class ArxivWithText:
    data: Data
    titles: list[str]
    abstracts: list[str]
    class_names: list[str]
    node_ids: list[int]


def _fetch_titleabs(cache_path: Path) -> dict[int, tuple[str, str]]:
    if not cache_path.exists():
        print(f"downloading titleabs.tsv.gz -> {cache_path}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TITLEABS_URL, cache_path)

    mag_to_text: dict[int, tuple[str, str]] = {}
    with gzip.open(cache_path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 3:
                continue
            try:
                mag_id = int(row[0])
            except ValueError:
                continue
            mag_to_text[mag_id] = (row[1], row[2])
    return mag_to_text


def _load_class_names(dataset_root: Path) -> list[str]:
    path = dataset_root / "ogbn_arxiv" / "mapping" / "labelidx2arxivcategeory.csv.gz"
    names = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            names[int(row[0])] = row[1]
    return [names[i] for i in range(len(names))]


def _load_node_mag_ids(dataset_root: Path) -> list[int]:
    path = dataset_root / "ogbn_arxiv" / "mapping" / "nodeidx2paperid.csv.gz"
    ids = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            ids[int(row[0])] = int(row[1])
    return [ids[i] for i in range(len(ids))]


def _build_adj(edge_index: torch.Tensor, num_nodes: int) -> list[set[int]]:
    adj: list[set[int]] = [set() for _ in range(num_nodes)]
    ei = edge_index.cpu().numpy()
    for s, d in ei.T:
        s, d = int(s), int(d)
        adj[s].add(d)
        adj[d].add(s)
    return adj


def _bfs_subsample(adj: list[set[int]], n: int, seed: int = 0) -> np.ndarray:
    """BFS from a high-degree seed until we have n nodes. Guarantees connectivity
    and dense local structure."""
    rng = np.random.default_rng(seed)
    degs = np.array([len(a) for a in adj])

    # pick seed from the top 1% by degree
    top_k = max(1, len(degs) // 100)
    top_nodes = np.argpartition(-degs, top_k)[:top_k]
    seed_node = int(rng.choice(top_nodes))

    kept: list[int] = []
    visited = {seed_node}
    queue = deque([seed_node])

    while queue and len(kept) < n:
        u = queue.popleft()
        kept.append(u)
        # visit neighbors in random order to avoid depth bias
        neighbors = list(adj[u])
        rng.shuffle(neighbors)
        for v in neighbors:
            if v not in visited:
                visited.add(v)
                queue.append(v)

    return np.array(sorted(kept[:n]))


def load_cora_with_text(cora_dir: str | Path, n_subsample: int = 3000) -> ArxivWithText:
    """Name kept for pipeline compatibility; actually loads an OGBN-Arxiv subset."""
    root = Path(cora_dir)
    root.mkdir(parents=True, exist_ok=True)

    print("loading OGBN-Arxiv via OGB...")
    dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=str(root))
    data = dataset[0]

    mag_ids = _load_node_mag_ids(root)
    class_names = _load_class_names(root)
    mag_to_text = _fetch_titleabs(root / "titleabs.tsv.gz")

    print("building adjacency for BFS subsampling...")
    adj = _build_adj(data.edge_index, data.num_nodes)
    keep_idx = _bfs_subsample(adj, n_subsample, seed=0)
    keep_set = set(keep_idx.tolist())
    print(f"kept {len(keep_idx)} nodes out of {data.num_nodes}")

    old_to_new = {old: new for new, old in enumerate(keep_idx.tolist())}
    ei = data.edge_index.cpu().numpy()
    mask = np.array([(s in keep_set and d in keep_set) for s, d in ei.T])
    ei_sub = ei[:, mask]
    ei_relabeled = np.vectorize(old_to_new.get)(ei_sub)
    ei_sym = np.concatenate([ei_relabeled, ei_relabeled[[1, 0]]], axis=1)
    ei_sym = np.unique(ei_sym.T, axis=0).T

    titles, abstracts = [], []
    missing = 0
    for old in keep_idx.tolist():
        mag = mag_ids[old]
        if mag in mag_to_text:
            t, a = mag_to_text[mag]
        else:
            t, a = "", ""
            missing += 1
        titles.append(t)
        abstracts.append(a)
    if missing:
        print(f"warning: {missing} nodes had no title/abstract")

    y_sub = data.y[keep_idx].view(-1).long()

    # report class coverage (BFS will skew toward some classes)
    classes_present = len(set(y_sub.tolist()))
    print(f"classes present in subgraph: {classes_present}/{len(class_names)}")

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(keep_idx))
    n = len(keep_idx)
    n_tr, n_va = int(0.6 * n), int(0.2 * n)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[perm[:n_tr]] = True
    val_mask[perm[n_tr:n_tr + n_va]] = True
    test_mask[perm[n_tr + n_va:]] = True

    out = Data(
        x=torch.zeros((n, 1), dtype=torch.float),
        edge_index=torch.from_numpy(ei_sym).long(),
        y=y_sub,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    out.num_nodes = n

    return ArxivWithText(
        data=out, titles=titles, abstracts=abstracts,
        class_names=class_names, node_ids=keep_idx.tolist(),
    )


if __name__ == "__main__":
    cw = load_cora_with_text("data/cora")
    print(f"nodes={cw.data.num_nodes} edges={cw.data.num_edges} classes={len(cw.class_names)}")
    print(f"avg degree: {cw.data.num_edges / cw.data.num_nodes:.2f}")
    print(f"train/val/test: {cw.data.train_mask.sum()}/{cw.data.val_mask.sum()}/{cw.data.test_mask.sum()}")
    print(f"sample title: {cw.titles[0][:80]}")
    print(f"sample abstract: {cw.abstracts[0][:200]}")
