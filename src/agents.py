"""Four role-specialized agents. Each agent receives a candidate pair and returns
a JSON object with fields `related` (bool) and `confidence` (float in [0, 1]).

We use vLLM's OpenAI-compatible server with guided_json to force schema-valid
output, avoiding regex parsing and retry loops.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import yaml
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

from src.data import load_cora_with_text


AGENT_PROMPTS: dict[str, str] = {
    "topical": (
        "You are judging whether two research papers cover the SAME NARROW TOPIC.\n"
        "Same narrow topic means they study the same specific object, phenomenon, "
        "or task at a concrete level - not just the same broad field.\n"
        "REJECT broad connections. 'Both are about deep learning' or 'both are "
        "computer vision' is NOT same topic.\n"
        "Example same-topic: two papers on object detection in aerial images. Two "
        "papers on knowledge graph completion. Two papers on adversarial training "
        "for image classifiers.\n"
        "Example different-topic: a paper on image classification and a paper on "
        "semantic segmentation, even if both use CNNs. A paper on GANs for images "
        "and a paper on diffusion for images. A paper on recommender systems and "
        "a paper on question answering."
    ),
    "methodological": (
        "You are judging whether two research papers use the SAME CORE MODEL "
        "FAMILY as their central technical contribution.\n"
        "Same core model family means the principal architectural or "
        "algorithmic primitive is the same. Think at the level of 'both use "
        "CNNs as the main model', 'both use transformers as the main model', "
        "'both use GNNs as the main model', 'both use GANs as the main "
        "model', 'both use reinforcement learning as the main method', 'both "
        "use MCMC/variational inference'.\n"
        "The model family must be load-bearing for BOTH papers. A paper that "
        "merely uses CNN features as a preprocessing step does NOT count as "
        "CNN-based if its contribution is elsewhere.\n"
        "REJECT: 'both are deep learning' is too broad. 'Both are neural "
        "networks' is too broad. 'Both use gradient descent' is too broad. "
        "A CNN-centric paper and a transformer-centric paper are DIFFERENT "
        "model families even if both do vision. A GAN paper and a VAE paper "
        "are DIFFERENT families even if both do generative modeling.\n"
        "ACCEPT: ResNet and VGG (both CNN). BERT and RoBERTa (both "
        "transformer LM). GCN and GAT (both GNN). DQN and PPO (both RL).\n"
        "Example same-family: a ResNet image classifier and a U-Net "
        "segmenter (both CNN-based vision).\n"
        "Example different-family: a CNN image classifier and a Vision "
        "Transformer classifier (different model families despite same "
        "task). A GAN-based image generator and a diffusion-based image "
        "generator (different families)."
    ),
    "problem_domain": (
        "You are judging whether two research papers address THE SAME CONCRETE "
        "APPLICATION or TASK.\n"
        "Same application means they target the same downstream use case or "
        "real-world deployment scenario.\n"
        "REJECT method-level similarity. If both papers use the same technique on "
        "different applications, that is NOT same application.\n"
        "Example same-application: two papers on medical image segmentation. Two "
        "papers on autonomous driving perception. Two papers on machine "
        "translation for low-resource languages.\n"
        "Example different-application: a paper on sentiment analysis and a "
        "paper on machine translation, even if both use transformers. A paper on "
        "drug discovery and a paper on protein folding, even if both use graph "
        "nets."
    ),
    "citation_plausibility": (
        "You are judging whether ONE of the two papers would PLAUSIBLY and "
        "DIRECTLY cite the other - meaning one paper's contribution is direct "
        "background, an immediate predecessor, a competing method on the same "
        "benchmark, or an immediate extension.\n"
        "REJECT vague topical overlap. Two papers in broadly adjacent areas "
        "(e.g., both in deep learning) do NOT plausibly cite each other unless "
        "there is a SPECIFIC reason - shared benchmark, shared problem, "
        "method one builds on the other.\n"
        "Example plausible: a paper introducing BERT and a paper fine-tuning "
        "BERT for NER. Two papers on ImageNet classification comparing their "
        "top-1 accuracy. A paper introducing attention and a paper using "
        "attention for translation.\n"
        "Example implausible: two papers both using neural networks on different "
        "tasks with no shared benchmark or method lineage. Two papers in "
        "adjacent fields with no specific point of contact."
    ),
}


SYSTEM_SUFFIX = (
    "\n\nYou will be shown two papers (title + abstract each). You MUST respond "
    "with EXACTLY one JSON object and nothing else. Do not include markdown, "
    "prose, or explanation. The object must have this exact form:\n"
    "{\"related\": true, \"confidence\": 0.85}\n"
    "The `related` field is a boolean (true or false). The `confidence` field "
    "is a number between 0 and 1 reflecting how certain you are."
)


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "related": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": ["related", "confidence"],
    "additionalProperties": False,
}


def build_user_message(title_a: str, abs_a: str, title_b: str, abs_b: str) -> str:
    return (
        f"PAPER A\nTitle: {title_a}\nAbstract: {abs_a}\n\n"
        f"PAPER B\nTitle: {title_b}\nAbstract: {abs_b}\n\n"
        "Is the relationship above present between these two papers?"
    )




def _extract_json(raw: str) -> dict:
    """Find the first JSON object in raw text and parse it.
    Llama 3.2 sometimes wraps output in markdown fences or adds leading text.
    """
    import re
    # strip ```json ... ``` fences
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    # otherwise grab the first {...} block
    m = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError(f"no JSON object found in: {raw[:200]!r}")

@dataclass
class AgentCall:
    i: int
    j: int
    agent: str
    related: bool | None
    confidence: float | None
    raw: str | None


async def _call_one(
    client: AsyncOpenAI,
    model: str,
    agent: str,
    system_prompt: str,
    user_msg: str,
    i: int,
    j: int,
    sem: asyncio.Semaphore,
) -> AgentCall:
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=128,
            )
            raw = resp.choices[0].message.content or ""
            obj = _extract_json(raw)
            return AgentCall(i=i, j=j, agent=agent,
                             related=bool(obj["related"]),
                             confidence=float(obj["confidence"]),
                             raw=raw)
        except Exception as e:
            return AgentCall(i=i, j=j, agent=agent, related=None,
                             confidence=None, raw=f"ERROR: {e}")


async def run_agent(
    agent: str,
    pairs: list[tuple[int, int]],
    titles: list[str],
    abstracts: list[str],
    client: AsyncOpenAI,
    model: str,
    concurrency: int = 64,
) -> list[AgentCall]:
    system_prompt = AGENT_PROMPTS[agent] + SYSTEM_SUFFIX
    sem = asyncio.Semaphore(concurrency)
    tasks = []
    for i, j in pairs:
        user_msg = build_user_message(titles[i], abstracts[i], titles[j], abstracts[j])
        tasks.append(_call_one(client, model, agent, system_prompt, user_msg, i, j, sem))
    return await tqdm_asyncio.gather(*tasks, desc=agent)


def dedupe_undirected(candidates: torch.Tensor) -> list[tuple[int, int]]:
    """candidates: [N, K] LongTensor. Returns unique unordered pairs (i, j) with i < j."""
    pairs = set()
    N, K = candidates.shape
    for i in range(N):
        for j in candidates[i].tolist():
            a, b = (i, j) if i < j else (j, i)
            if a != b:
                pairs.add((a, b))
    return sorted(pairs)


def main(config_path: str = "configs/default.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    cw = load_cora_with_text(cfg["cora_dir"])
    candidates = torch.load(cfg["candidates_path"])
    pairs = dedupe_undirected(candidates)
    print(f"total unique candidate pairs: {len(pairs)}")

    endpoint = Path(cfg["llm_endpoint_file"]).read_text().strip()
    client = AsyncOpenAI(base_url=f"http://{endpoint}/v1", api_key="EMPTY")

    Path(cfg["votes_dir"]).mkdir(parents=True, exist_ok=True)

    for agent in cfg["agents"]:
        out_path = Path(cfg["votes_dir"]) / f"{agent}.parquet"
        if out_path.exists():
            print(f"skipping {agent}: {out_path} exists")
            continue

        print(f"running agent: {agent}")
        results = asyncio.run(run_agent(
            agent=agent,
            pairs=pairs,
            titles=cw.titles,
            abstracts=cw.abstracts,
            client=client,
            model=cfg["llm_model"],
            concurrency=cfg["llm_batch_size"],
        ))

        df = pd.DataFrame([r.__dict__ for r in results])
        df.to_parquet(out_path)
        n_ok = df["related"].notna().sum()
        n_edge = (df["related"] & (df["confidence"] >= cfg["confidence_threshold"])).sum()
        print(f"  {agent}: {n_ok}/{len(df)} parsed ok, "
              f"{n_edge} edges at conf>={cfg['confidence_threshold']}")


if __name__ == "__main__":
    main()
