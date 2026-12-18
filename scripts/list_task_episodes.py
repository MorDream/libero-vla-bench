#!/usr/bin/env python3
"""List episode indices of one task in a LeRobot v3 dataset (e.g. lerobot/libero).

Why this exists
---------------
`lerobot-edit-dataset` cannot slice `lerobot/libero` into a single-task dataset
(it raises `KeyError: 'meta/episodes/chunk_index'` on LeRobot 0.7.x), so the
training scripts pass `--dataset.episodes='[...]'` explicitly. This script
builds that list from metadata + the tiny `data/*.parquet` tables — videos are
never downloaded.

Schema note (verified on lerobot/libero, revision a1aaacb7, 2026-12-18)
------------------------------------------------------------------------
* `meta/tasks.parquet`: the task string is the pandas INDEX; the only column is
  `task_index`.
* `meta/episodes/*.parquet`: one row per episode with offsets/timestamps, but
  NO task column. The episode -> task mapping lives in `data/*.parquet`
  (`episode_index`, `task_index` per frame; one task per episode).
This script handles both layouts (task columns in meta/episodes when present,
otherwise derives the mapping from data parquet files).

IMPORTANT: dataset-global task_index != lerobot-eval suite-local task_ids
-----------------------------------------------------------------------
`meta/tasks.parquet` numbers tasks globally in blocks of 10:
0-9 libero_10, 10-19 libero_goal, 20-29 libero_object, 30-39 libero_spatial.
E.g. the alphabet-soup object task is global task_index 24, while its suite id
for `lerobot-eval --env.task_ids` is [0]. Prefer `--task "<text>"` here; only
pass `--task-id` with a global task_index from `--list-tasks`.

Usage
-----
    python scripts/list_task_episodes.py --list-tasks
    python scripts/list_task_episodes.py \
        --task "pick up the alphabet soup and place it in the basket" \
        --out results/raw/episodes_obj0.json
    python scripts/list_task_episodes.py \
        --task "put both the alphabet soup and the tomato sauce in the basket" \
        --out results/raw/episodes_long0.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def download_meta(repo_id: str) -> str:
    """Fetch meta/ and the small data parquet tables (no videos) and return the snapshot path."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["meta/*", "data/*"],
    )


def task_mapping(meta_dir: str) -> dict[int, str]:
    """task_index -> task string, from meta/tasks.parquet or meta/info.json."""
    import pandas as pd

    pq = os.path.join(meta_dir, "meta", "tasks.parquet")
    if os.path.exists(pq):
        tdf = pd.read_parquet(pq)
        if "task" in tdf.columns and "task_index" in tdf.columns:
            return {int(v): str(t) for t, v in zip(tdf["task"], tdf["task_index"])}
        if "task_index" in tdf.columns:
            # lerobot/libero layout: task string is the index, task_index is the only column.
            return {int(v): str(t) for t, v in zip(tdf.index, tdf["task_index"])}
        col = tdf.columns[0]
        return {int(i): str(v) for i, v in zip(tdf.index, tdf[col])}
    with open(os.path.join(meta_dir, "meta", "info.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    tasks = info.get("tasks", {})
    return {int(k): str(v) for k, v in tasks.items()}


def episodes_table(meta_dir: str):
    import pandas as pd

    files = sorted(
        glob.glob(os.path.join(meta_dir, "meta", "episodes", "**", "*.parquet"), recursive=True)
    )
    if not files:
        sys.exit(
            f"[error] no meta/episodes parquet under {meta_dir!r}. "
            "Is this a LeRobot v3 dataset? (lerobot/libero is v3.0)"
        )
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def episode_task_table(meta_dir: str):
    """(episode_index, task_index) pairs derived from the data parquet tables."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(meta_dir, "data", "**", "*.parquet"), recursive=True))
    if not files:
        sys.exit(
            f"[error] no data parquet under {meta_dir!r}; needed to map episodes to tasks. "
            "Re-run without --meta-dir so meta/ + data/ are fetched (videos are not needed)."
        )
    table = pq.read_table(files, columns=["episode_index", "task_index"])
    return table.to_pandas().drop_duplicates(subset=["episode_index"]).reset_index(drop=True)


def select_episodes(df, meta_dir: str, task: str | None, task_id: int | None) -> tuple[list[int], list[int]]:
    """Return (task_ids, episode_indices) for the requested task."""
    mapping = task_mapping(meta_dir)

    if task_id is not None:
        matched_ids = [task_id]
    else:
        if not task:
            sys.exit("[error] pass --task and/or --task-id (or --list-tasks).")
        matched_ids = [ti for ti, name in mapping.items() if task in name]

    if not matched_ids:
        print("[error] no task matched. Available tasks:", file=sys.stderr)
        for ti, name in sorted(mapping.items()):
            print(f"  {ti:>4}  {name}", file=sys.stderr)
        sys.exit(2)

    if "task_index" in df.columns:
        ep_task = df[["episode_index", "task_index"]]
    elif "tasks" in df.columns:
        wanted = {mapping[i] for i in matched_ids}

        def _hits(v) -> bool:
            vals = list(v) if isinstance(v, (list, tuple)) else [v]
            return any(str(x) in wanted for x in vals)

        ep_task = df.loc[df["tasks"].map(_hits), ["episode_index"]]
    else:
        # lerobot/libero: meta/episodes has no task column -> derive from data parquet.
        ep_task = episode_task_table(meta_dir)

    mask = ep_task["task_index"].astype(int).isin(matched_ids) if "task_index" in ep_task.columns else slice(None)
    eps = sorted(ep_task.loc[mask, "episode_index"].astype(int).tolist())
    if not eps:
        sys.exit(
            f"[error] task ids {matched_ids} matched but no episode rows found. "
            f"Columns: {list(df.columns)}"
        )
    return matched_ids, eps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default="lerobot/libero", help="HuggingFace dataset repo (default: lerobot/libero)")
    ap.add_argument("--task", default=None, help="substring of the task string, e.g. 'alphabet soup'")
    ap.add_argument("--task-id", type=int, default=None, help="exact DATASET-GLOBAL task index from --list-tasks (not the suite-local id used by lerobot-eval --env.task_ids)")
    ap.add_argument("--list-tasks", action="store_true", help="print all tasks in the dataset and exit")
    ap.add_argument("--out", default=None, help="write a JSON summary here (e.g. results/raw/episodes_obj0.json)")
    ap.add_argument("--meta-dir", default=None, help="use an already-downloaded snapshot dir (skip Hub download)")
    args = ap.parse_args()

    meta_dir = args.meta_dir or download_meta(args.repo_id)

    if args.list_tasks:
        for ti, name in sorted(task_mapping(meta_dir).items()):
            print(f"{ti:>4}  {name}")
        return

    df = episodes_table(meta_dir)
    task_ids, eps = select_episodes(df, meta_dir, args.task, args.task_id)
    mapping = task_mapping(meta_dir)
    names = [mapping.get(i, "?") for i in task_ids]

    print(f"repo      : {args.repo_id}")
    print(f"task_ids  : {task_ids}")
    print(f"tasks     : {names}")
    print(f"episodes  : {len(eps)}")
    print(f"list      : {eps}")

    payload = {
        "repo_id": args.repo_id,
        "task_ids": task_ids,
        "tasks": names,
        "n_episodes": len(eps),
        "episodes": eps,
    }
    print(f"EPISODES='{json.dumps(eps)}'")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(f"wrote     : {args.out}")


if __name__ == "__main__":
    main()
