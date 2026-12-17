#!/usr/bin/env python3
"""Aggregate LIBERO eval outputs (JSON written by lerobot-eval) into one flat CSV.

Usage
-----
    python scripts/aggregate.py --eval-root outputs/eval --out results/raw/summary.csv
    python scripts/aggregate.py --eval-root outputs/eval --print-keys   # inspect schema first

Design
------
lerobot-eval writes machine-readable metrics next to the logs; the exact key names
(e.g. ``pc_success`` / ``pc_success_ci95``) depend on the LeRobot version. Rather
than hard-coding them, this script walks every ``*.json`` under --eval-root, flattens
nested dicts, and keeps numeric leaves whose key mentions ``success`` or contains
``step`` / ``time`` / ``latency``. Run with --print-keys after the first real eval
to confirm the mapping, then tighten the filters if needed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

KEEP_TERMS = ("success", "step", "latency", "time")


def flatten(obj, prefix: str = ""):
    """Yield (dotted_key, value) for nested dicts/lists."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def iter_eval_jsons(root: Path):
    for p in sorted(root.rglob("*.json")):
        # skip large per-episode dumps if any; keep small metric files
        if p.stat().st_size > 2_000_000:
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                yield p, json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", default="outputs/eval", help="directory containing lerobot-eval outputs")
    ap.add_argument("--out", default="results/raw/summary.csv", help="output CSV path")
    ap.add_argument("--print-keys", action="store_true", help="print discovered metric keys and exit")
    args = ap.parse_args()

    root = Path(args.eval_root)
    if not root.exists():
        sys.exit(f"[error] eval root not found: {root}  (run an eval first, see docs/PLAN.md)")

    rows: list[dict] = []
    for path, payload in iter_eval_jsons(root):
        run = path.relative_to(root).parts[0]
        for key, value in flatten(payload):
            lk = key.lower()
            if not any(t in lk for t in KEEP_TERMS):
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            rows.append({"run": run, "file": str(path), "key": key, "value": value})

    if not rows:
        sys.exit(f"[error] no numeric metric keys found under {root}. Check the eval outputs / --print-keys.")

    if args.print_keys:
        for k in sorted({r["key"] for r in rows}):
            print(k)
        return

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["run", "file", "key", "value"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows from {len({r['file'] for r in rows})} json files -> {out}")


if __name__ == "__main__":
    main()
