"""
Generate Figure 2 (per-class accuracy difference bars) and Figure 4
(inter-agent agreement heatmap) for the multi-agent graph construction
paper.

Usage:
    python make_figures.py

Outputs:
    fig2_perclass.pdf  - grouped bar chart of per-class LLM - null accuracy
    fig4_agreement.pdf - 4x4 heatmap of inter-agent agreement

Dependencies:
    numpy, matplotlib, pandas (pandas only if reading parquet for Fig 4)
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---- paths — adjust as needed ----
REPO_ROOT = Path(__file__).parent
PER_CLASS_JSON = REPO_ROOT.parent / "data" / "per_class_results.json"
# Fig 4 needs the raw per-pair agent votes. Expected shape: 47114 rows
# with four boolean columns {topical, methodological, problem_domain,
# citation_plausibility} reflecting YES at tau=0.7. The file path below
# is a guess — change it to wherever your agent vote output actually lives.
AGENT_VOTES_PARQUET = REPO_ROOT.parent / "data" / "agent_votes.parquet"

OUT_DIR = REPO_ROOT
FIG2_OUT = OUT_DIR / "fig2_perclass.pdf"
FIG4_OUT = OUT_DIR / "fig4_agreement.pdf"

# ---- shared style ----
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # embed fonts as TrueType for arXiv compatibility
    "ps.fonttype": 42,
})

AGENT_NAMES = ["topical", "methodological", "problem_domain", "citation_plausibility"]
AGENT_LABELS = ["Topical", "Methodological", "Problem domain", "Citation plausibility"]
AGENT_COLORS = ["#4C72B0", "#DD8452", "#55A467", "#C44E52"]


# =============================================================
# FIGURE 2 — Per-class accuracy difference bars
# =============================================================

def make_fig2():
    """Grouped bar chart of per-class LLM - null accuracy difference,
    with propagated standard deviation error bars."""

    with open(PER_CLASS_JSON) as f:
        data = json.load(f)

    # per_class_results.json schema:
    # {agent_name: [[class_id, llm_mean, llm_std, null_mean, null_std], ...]}
    # We restrict to classes with at least 30 nodes. Class id -> label
    # mapping below matches the paper's Table 8.
    CLASS_LABEL = {
        10: "cs.AI", 16: "cs.CV", 24: "cs.LG", 27: "cs.RO", 30: "cs.CL",
    }
    # Display order: reliable classes only, ordered by subgraph size
    # so the eye groups the big stable class (cs.CV) next to the small
    # interesting ones.
    CLASS_ORDER = [16, 24, 30, 10, 27]  # cs.CV, cs.LG, cs.CL, cs.AI, cs.RO

    # Build delta table: rows = agents, cols = classes
    deltas = np.zeros((len(AGENT_NAMES), len(CLASS_ORDER)))
    errors = np.zeros((len(AGENT_NAMES), len(CLASS_ORDER)))
    for ai, agent in enumerate(AGENT_NAMES):
        rows = {row[0]: row for row in data[agent]}
        for ci, cid in enumerate(CLASS_ORDER):
            _, llm_mean, llm_std, null_mean, null_std = rows[cid]
            deltas[ai, ci] = llm_mean - null_mean
            errors[ai, ci] = np.sqrt(llm_std ** 2 + null_std ** 2)

    # ---- plot ----
    fig, ax = plt.subplots(figsize=(7.0, 3.2))

    n_classes = len(CLASS_ORDER)
    n_agents = len(AGENT_NAMES)
    bar_width = 0.18
    x = np.arange(n_classes)

    for ai, (label, color) in enumerate(zip(AGENT_LABELS, AGENT_COLORS)):
        offset = (ai - (n_agents - 1) / 2) * bar_width
        bars = ax.bar(
            x + offset, deltas[ai], bar_width,
            yerr=errors[ai],
            color=color, edgecolor="black", linewidth=0.4,
            error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.5, "ecolor": "black"},
            label=label,
        )
        # Asterisk for effects > 2 sigma
        for ci, (d, e) in enumerate(zip(deltas[ai], errors[ai])):
            if abs(d) >= 2 * e and e > 0:
                y = d + np.sign(d) * (e + 0.01)
                ax.text(
                    x[ci] + offset, y, "*",
                    ha="center", va="bottom" if d > 0 else "top",
                    fontsize=10, fontweight="bold",
                )

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{CLASS_LABEL[cid]}\n($n={_n_for(cid)}$)" for cid in CLASS_ORDER])
    ax.set_ylabel(r"$\Delta_c = \mathrm{acc}_{\mathrm{LLM}}(c) - \mathrm{acc}_{\mathrm{null}}(c)$")
    ax.set_ylim(-0.35, 0.35)
    ax.grid(axis="y", linewidth=0.3, alpha=0.5)
    ax.set_axisbelow(True)

    # remove top/right spines
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # legend above plot (doesn't conflict with x labels)
    ax.legend(
        loc="upper center", ncol=4,
        bbox_to_anchor=(0.5, 1.18),
        handlelength=1.2, columnspacing=1.2,
    )

    # note about asterisk, placed in plot area top-right corner
    ax.text(
        0.98, 0.96,
        r"$^*|\Delta_c| \geq 2\sigma_{\Delta_c}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=7,
    )

    fig.tight_layout()
    fig.savefig(FIG2_OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG2_OUT}")


def _n_for(cid):
    """Hardcoded class size mapping for x-axis labels."""
    return {10: 127, 16: 2089, 24: 419, 27: 92, 30: 143}[cid]


# =============================================================
# FIGURE 4 — Inter-agent agreement heatmap
# =============================================================

def make_fig4():
    """4x4 heatmap of conditional P(agent_j = YES | agent_i = YES).
    Diagonal is 1 by definition. Off-diagonal entries show how strongly
    each agent's YES set predicts each other agent's YES set."""

    # ---- load agent votes ----
    # Expected: a DataFrame or ndarray of shape (47114, 4) with boolean
    # entries. Columns in order matching AGENT_NAMES.
    try:
        import pandas as pd
        df = pd.read_parquet(AGENT_VOTES_PARQUET)
        # guess likely column names in your repo
        cols = AGENT_NAMES if all(c in df.columns for c in AGENT_NAMES) else None
        if cols is None:
            # fall back: any column ending in _yes or _vote at tau=0.7
            raise KeyError(
                f"Could not find columns {AGENT_NAMES} in {AGENT_VOTES_PARQUET}. "
                f"Actual columns: {list(df.columns)}. "
                f"Edit the agent column names in this script to match."
            )
        votes = df[cols].to_numpy().astype(bool)
    except (FileNotFoundError, ImportError) as e:
        # Fallback: compute expected agreement from positive rates and
        # Apriori table in the paper. This is a CHECK plot — replace with
        # real data when available.
        print(f"WARNING: could not load {AGENT_VOTES_PARQUET} ({type(e).__name__}: {e}). "
              f"Generating synthetic placeholder heatmap from the paper's "
              f"reported positive rates. REPLACE WITH REAL DATA before submission.")
        votes = _synthetic_votes_for_check()

    # ---- compute conditional agreement P(j | i) ----
    n_agents = votes.shape[1]
    cond = np.zeros((n_agents, n_agents))
    for i in range(n_agents):
        yes_i = votes[:, i]
        if yes_i.sum() == 0:
            continue
        for j in range(n_agents):
            cond[i, j] = votes[yes_i, j].mean()

    # Also compute Jaccard for reference (not plotted but printed)
    jacc = np.zeros((n_agents, n_agents))
    for i in range(n_agents):
        for j in range(n_agents):
            a, b = votes[:, i], votes[:, j]
            union = (a | b).sum()
            jacc[i, j] = ((a & b).sum() / union) if union > 0 else 0
    print("\nJaccard similarity matrix (reference):")
    for i, name in enumerate(AGENT_LABELS):
        print(f"  {name:25s} " + " ".join(f"{jacc[i,j]:.3f}" for j in range(n_agents)))

    # ---- plot ----
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(cond, cmap="Blues", vmin=0, vmax=1, aspect="equal")

    # cell annotations
    for i in range(n_agents):
        for j in range(n_agents):
            val = cond[i, j]
            # choose text color for contrast
            txt_color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=txt_color)

    # ticks
    short_labels = ["Top", "Meth", "PD", "Cit"]
    ax.set_xticks(range(n_agents))
    ax.set_yticks(range(n_agents))
    ax.set_xticklabels(short_labels)
    ax.set_yticklabels(short_labels)
    ax.set_xlabel(r"Agent $j$")
    ax.set_ylabel(r"Agent $i$")
    ax.set_title(r"$P(\mathrm{agent}_j = \mathrm{YES} \mid \mathrm{agent}_i = \mathrm{YES})$", fontsize=9)

    # move xlabel to top
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()

    # colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout()
    fig.savefig(FIG4_OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG4_OUT}")


def _synthetic_votes_for_check():
    """Generate rough synthetic votes consistent with reported positive
    rates and the Apriori co-occurrence support (~0.12 four-way).
    FOR CHECK ONLY — does not replace real data."""
    rng = np.random.default_rng(0)
    n = 47114
    # positive rates from paper: 25.3, 7.8, 7.8, 10.9
    # Apriori shows 4-way support ~0.12. Simulate with a shared latent.
    latent = rng.uniform(size=n)
    # Stronger latent -> more likely YES across all four
    rates = [0.253, 0.078, 0.078, 0.109]
    votes = np.zeros((n, 4), dtype=bool)
    for j, p in enumerate(rates):
        # Pick threshold so marginal is p. Use latent with noise.
        noise = rng.uniform(size=n)
        score = 0.5 * latent + 0.5 * noise
        thresh = np.quantile(score, 1 - p)
        votes[:, j] = score >= thresh
    return votes


# =============================================================
# main
# =============================================================

if __name__ == "__main__":
    make_fig2()
    make_fig4()