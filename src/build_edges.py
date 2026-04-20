"""Turn agent vote parquets into edge_index tensors at the configured confidence threshold."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import yaml


def votes_to_edge_index(df: pd.DataFrame, threshold: float) -> torch.Tensor:
    kept = df[(df["related"] == True) & (df["confidence"] >= threshold)]    # noqa: E712
    src = kept["i"].to_numpy()
    dst = kept["j"].to_numpy()
    ei = torch.tensor([list(src) + list(dst), list(dst) + list(src)], dtype=torch.long)
    return ei


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["edge_sets_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    thr = cfg["confidence_threshold"]

    for agent in cfg["agents"]:
        df = pd.read_parquet(Path(cfg["votes_dir"]) / f"{agent}.parquet")
        ei = votes_to_edge_index(df, thr)
        torch.save(ei, out_dir / f"{agent}.pt")
        print(f"{agent}: {ei.shape[1] // 2} undirected edges (thr={thr})")

    # union
    eis = [torch.load(out_dir / f"{a}.pt") for a in cfg["agents"]]
    union = torch.cat(eis, dim=1)
    union = torch.unique(union.T, dim=0).T
    torch.save(union, out_dir / "union.pt")
    print(f"union: {union.shape[1] // 2} undirected edges")


if __name__ == "__main__":
    main()
