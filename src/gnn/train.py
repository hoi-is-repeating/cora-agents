"""Train GAT on each edge-set condition across 10 seeds, report mean +/- std test acc."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from src.data import load_cora_with_text
from src.gnn.model import GAT


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one(data, edge_index: torch.Tensor, cfg: dict, seed: int, device: str) -> float:
    set_seed(seed)
    model = GAT(
        in_dim=data.x.size(1),
        hidden_dim=cfg["gnn"]["hidden_dim"],
        num_classes=int(data.y.max().item()) + 1,
        heads=cfg["gnn"]["heads"],
        dropout=cfg["gnn"]["dropout"],
    ).to(device)

    x = data.x.to(device)
    y = data.y.to(device)
    ei = edge_index.to(device)
    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)
    test_mask = data.test_mask.to(device)

    opt = torch.optim.Adam(
        model.parameters(), lr=cfg["gnn"]["lr"], weight_decay=cfg["gnn"]["weight_decay"],
    )

    best_val = -1.0
    best_test = 0.0
    bad = 0
    for epoch in range(cfg["gnn"]["epochs"]):
        model.train()
        opt.zero_grad()
        out = model(x, ei)
        loss = F.cross_entropy(out[train_mask], y[train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            out = model(x, ei)
            pred = out.argmax(dim=1)
            val_acc = (pred[val_mask] == y[val_mask]).float().mean().item()
            test_acc = (pred[test_mask] == y[test_mask]).float().mean().item()

        if val_acc > best_val:
            best_val = val_acc
            best_test = test_acc
            bad = 0
        else:
            bad += 1
            if bad >= cfg["gnn"]["patience"]:
                break

    return best_test


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cw = load_cora_with_text(cfg["cora_dir"])
    data = cw.data

    # Load sentence-BERT embeddings as node features (data.x was a placeholder)
    emb = torch.load(cfg["embeddings_path"])
    assert emb.shape[0] == data.num_nodes, (
        f"embeddings ({emb.shape[0]}) do not match num_nodes ({data.num_nodes})"
    )
    data.x = emb.float()
    print(f"loaded node features from {cfg['embeddings_path']}: shape={tuple(data.x.shape)}")


    conditions = {
        "cora_original": data.edge_index,
        **{a: torch.load(Path(cfg["edge_sets_dir"]) / f"{a}.pt") for a in cfg["agents"]},
        "union": torch.load(Path(cfg["edge_sets_dir"]) / "union.pt"),
    }

    rows = []
    for name, ei in conditions.items():
        accs = [train_one(data, ei, cfg, s, device) for s in cfg["gnn"]["seeds"]]
        rows.append(dict(
            edge_set=name,
            mean_acc=float(np.mean(accs)),
            std_acc=float(np.std(accs)),
            n_edges=ei.shape[1] // 2,
        ))
        print(f"{name}: {rows[-1]}")

    df = pd.DataFrame(rows).set_index("edge_set")
    out = Path(cfg["data_dir"]) / "table_gnn.csv"
    df.to_csv(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
