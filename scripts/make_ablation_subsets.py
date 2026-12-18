#!/usr/bin/env python3
"""Build nested ablation subsets of the anchor-A training episodes.

Protocol (docs/PROTOCOL.md §5): demos in {10, 25, 44} sampled from the 44
`libero_object` task-0 episodes with seed 0, nested: 10 ⊂ 25 ⊂ 44.

Usage:
    python scripts/make_ablation_subsets.py
Writes results/raw/episodes_obj0_n10.json and episodes_obj0_n25.json
(the n=44 case is the full results/raw/episodes_obj0.json).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 0
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "raw" / "episodes_obj0.json"


def main() -> None:
    payload = json.loads(SRC.read_text(encoding="utf-8"))
    episodes = list(payload["episodes"])
    n = len(episodes)
    order = list(range(n))
    random.Random(SEED).shuffle(order)
    for size in (10, 25):
        chosen = sorted(episodes[i] for i in order[:size])
        out = {
            "repo_id": payload["repo_id"],
            "task_ids": payload["task_ids"],
            "tasks": payload["tasks"],
            "ablation": {"source": SRC.name, "seed": SEED, "n_episodes": size, "nested_in": n},
            "n_episodes": size,
            "episodes": chosen,
        }
        dst = ROOT / "results" / "raw" / f"episodes_obj0_n{size}.json"
        dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {dst.relative_to(ROOT)}  n={size}  episodes={chosen}")


if __name__ == "__main__":
    main()
