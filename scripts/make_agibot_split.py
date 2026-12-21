#!/usr/bin/env python3
"""Deterministic train/val split for AgiBot World Beta task_327 (209 episodes).

Usage: python scripts/make_agibot_split.py [--n-episodes 209] [--n-val 30] [--seed 0] [--out results/raw/agibot_task327_split.json]
"""
import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-episodes", type=int, default=209)
    ap.add_argument("--n-val", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/raw/agibot_task327_split.json")
    args = ap.parse_args()

    eps = list(range(args.n_episodes))
    rng = random.Random(args.seed)
    rng.shuffle(eps)
    val = sorted(eps[: args.n_val])
    train = sorted(eps[args.n_val :])
    out = {"seed": args.seed, "n_episodes": args.n_episodes, "val": val, "train": train}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"train {len(train)} eps, val {len(val)} eps -> {args.out}")
    print("val =", val)
    print("TRAIN_EPISODES =", json.dumps(train))


if __name__ == "__main__":
    main()
