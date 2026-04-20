"""Apriori over agent-vote transactions.

Each candidate pair is a transaction; items are the names of the agents that
voted YES (related=True, confidence >= threshold). We then mine frequent
itemsets and association rules.

Rules of the form {agent_a} => {agent_b} answer: when agent_a says yes, how
often does agent_b also say yes? High confidence + lift >> 1 means agents are
complementary; lift ≈ 1 means independent; high support on {all_agents} means
agents are largely redundant.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def build_transactions(votes_dir: Path, agents: list[str], threshold: float) -> list[list[str]]:
    """Each transaction = list of agent names that voted YES for a given pair."""
    per_agent = {}
    for a in agents:
        df = pd.read_parquet(votes_dir / f"{a}.parquet")
        df["pair"] = list(zip(df["i"], df["j"]))
        yes = df[(df["related"] == True) & (df["confidence"] >= threshold)]    # noqa: E712
        per_agent[a] = set(yes["pair"])

    all_pairs = set().union(*per_agent.values())
    transactions = []
    for p in all_pairs:
        t = [a for a in agents if p in per_agent[a]]
        if t:
            transactions.append(t)
    return transactions


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    transactions = build_transactions(
        Path(cfg["votes_dir"]), cfg["agents"], cfg["confidence_threshold"],
    )
    print(f"total transactions (edges with at least one yes vote): {len(transactions)}")

    te = TransactionEncoder()
    X = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(X, columns=te.columns_)

    frequent = apriori(df, min_support=cfg["apriori"]["min_support"], use_colnames=True)
    print(f"frequent itemsets: {len(frequent)}")

    rules = association_rules(
        frequent, metric="confidence", min_threshold=cfg["apriori"]["min_confidence"],
    )
    rules = rules.sort_values("lift", ascending=False)

    out_itemsets = Path(cfg["data_dir"]) / "table_itemsets.csv"
    out_rules = Path(cfg["data_dir"]) / "table_rules.csv"
    frequent.to_csv(out_itemsets, index=False)
    rules.to_csv(out_rules, index=False)
    print(f"saved {out_itemsets}, {out_rules}")
    print(rules.head(20)[["antecedents", "consequents", "support", "confidence", "lift"]])


if __name__ == "__main__":
    main()
