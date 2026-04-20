"""Build a stratified spot-check CSV for human review of GPT labels.

For each agent, picks:
  - 20 pairs GPT labeled 1 (check for false positives)
  - 20 pairs GPT labeled 0 (check for false negatives)
  - 10 pairs with cos_sim in [0.4, 0.6] (borderline, hardest calls)

Total 50 per agent, 200 across all four. Human fills `human_label` column
with 0 or 1. If `human_label` != `gpt_label`, that's a flagged miss.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_for_agent(agent: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    df = pd.read_csv(f"data/validation/{agent}_gpt.csv")
    df = df[df["gpt_label"].notna()].copy()

    pos = df[df["gpt_label"] == 1]
    neg = df[df["gpt_label"] == 0]
    border = df[(df["cos_sim"] >= 0.4) & (df["cos_sim"] <= 0.6)]

    pos_s = pos.sample(n=min(20, len(pos)), random_state=seed)
    neg_s = neg.sample(n=min(20, len(neg)), random_state=seed + 1)
    border_s = border.sample(n=min(10, len(border)), random_state=seed + 2)

    combined = pd.concat([pos_s, neg_s, border_s]).drop_duplicates(subset=["i", "j"])
    combined["human_label"] = ""      # empty for user to fill
    combined["human_note"] = ""       # optional reasoning

    cols = ["i", "j", "cos_sim", "title_i", "abstract_i", "title_j", "abstract_j",
            "gpt_label", "gpt_reason", "human_label", "human_note"]
    combined = combined[cols].sample(frac=1.0, random_state=seed + 3)  # shuffle

    out = Path(f"data/validation/{agent}_spotcheck.csv")
    combined.to_csv(out, index=False)
    print(f"{agent}: wrote {len(combined)} pairs to {out}")


def main():
    for agent in ["topical", "methodological", "problem_domain", "citation_plausibility"]:
        build_for_agent(agent)


if __name__ == "__main__":
    main()
