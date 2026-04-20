"""Draft validation labels using GPT-5-mini.

Reads data/validation/{agent}.csv, calls GPT with the agent's criterion for
each pair, writes data/validation/{agent}_gpt.csv with added columns:
`gpt_label` (0/1) and `gpt_reason` (short justification).

Human spot-checks a stratified sample, corrects misses, and produces the
final data/validation/{agent}.csv used by the validation notebook.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

from src.agents import AGENT_PROMPTS


MODEL = "gpt-5-mini"

LABEL_INSTRUCTION = (
    "\n\nYou will be shown two papers (title + abstract each). Respond with ONLY a "
    "JSON object of the form "
    "{\"label\": 0 or 1, \"reason\": \"one sentence justification\"}. "
    "label=1 means the relationship above IS present between the two papers; "
    "label=0 means it is NOT. Be strict: only label 1 when the relationship "
    "clearly holds."
)

RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "pair_label",
        "schema": {
            "type": "object",
            "properties": {
                "label": {"type": "integer", "enum": [0, 1]},
                "reason": {"type": "string"},
            },
            "required": ["label", "reason"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}


def build_user_message(row: dict) -> str:
    return (
        f"PAPER A\nTitle: {row['title_i']}\nAbstract: {row['abstract_i']}\n\n"
        f"PAPER B\nTitle: {row['title_j']}\nAbstract: {row['abstract_j']}\n\n"
        "Is the relationship present between these two papers?"
    )


async def label_one(client: AsyncOpenAI, agent: str, row: dict,
                    sem: asyncio.Semaphore) -> tuple[int | None, str]:
    system_prompt = AGENT_PROMPTS[agent] + LABEL_INSTRUCTION
    user_msg = build_user_message(row)
    async with sem:
        try:
            resp = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                max_completion_tokens=2000,
                response_format=RESPONSE_SCHEMA,
            )
            content = resp.choices[0].message.content
            if not content:
                return None, "EMPTY_RESPONSE"
            obj = json.loads(content)
            return int(obj["label"]), str(obj["reason"])
        except Exception as e:
            return None, f"ERROR: {e}"


async def label_agent_csv(agent: str, client: AsyncOpenAI, concurrency: int = 10):
    in_path = Path(f"data/validation/{agent}.csv")
    out_path = Path(f"data/validation/{agent}_gpt.csv")

    df = pd.read_csv(in_path)
    rows = df.to_dict("records")
    sem = asyncio.Semaphore(concurrency)

    tasks = [label_one(client, agent, r, sem) for r in rows]
    results = await tqdm_asyncio.gather(*tasks, desc=agent)

    df["gpt_label"] = [r[0] for r in results]
    df["gpt_reason"] = [r[1] for r in results]
    df.to_csv(out_path, index=False)

    n_ok = df["gpt_label"].notna().sum()
    n_pos = (df["gpt_label"] == 1).sum()
    print(f"  {agent}: {n_ok}/{len(df)} labeled, {n_pos} positive ({n_pos/max(n_ok,1):.0%})")


async def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("set OPENAI_API_KEY in the environment first")
    client = AsyncOpenAI(api_key=api_key)

    agents = ["topical", "methodological", "problem_domain", "citation_plausibility"]
    for a in agents:
        print(f"labeling {a}...")
        await label_agent_csv(a, client)


if __name__ == "__main__":
    asyncio.run(main())
