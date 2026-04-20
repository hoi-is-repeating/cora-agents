"""Compute sentence-BERT embeddings of title+abstract and top-k cosine neighbors."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from sentence_transformers import SentenceTransformer

from src.data import load_cora_with_text


def compute_embeddings(texts: list[str], model_name: str, device: str = "cuda") -> torch.Tensor:
    model = SentenceTransformer(model_name, device=device)
    emb = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    emb = F.normalize(emb, p=2, dim=1)
    return emb.cpu()


def topk_candidates(emb: torch.Tensor, k: int) -> torch.Tensor:
    """Returns LongTensor of shape [N, k] with top-k most similar node indices per node
    (excluding self). emb should already be L2-normalized.
    """
    sim = emb @ emb.T                                # [N, N]
    sim.fill_diagonal_(float("-inf"))
    _, idx = sim.topk(k=k, dim=1)
    return idx


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cw = load_cora_with_text(cfg["cora_dir"])
    texts = [f"{t}\n\n{a}" for t, a in zip(cw.titles, cw.abstracts)]

    print(f"embedding {len(texts)} documents with {cfg['sbert_model']}")
    emb = compute_embeddings(texts, cfg["sbert_model"])
    Path(cfg["embeddings_path"]).parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, cfg["embeddings_path"])
    print(f"saved embeddings: {tuple(emb.shape)} -> {cfg['embeddings_path']}")

    k = cfg["top_k_candidates"]
    cands = topk_candidates(emb, k)
    torch.save(cands, cfg["candidates_path"])
    print(f"saved candidates: {tuple(cands.shape)} -> {cfg['candidates_path']}")


if __name__ == "__main__":
    main()
