#!/usr/bin/env bash
# Build the LeRobot v3.0 dataset for AgiBot World Beta task_327 (as used by ACT runs).
#   1) scripts/prepare_agibot_task327.py : raw v2.1 -> clean v2.1 (state 20D, action 22D, 3 cams)
#   2) lerobot convert_dataset_v21_to_v30 : v2.1 -> v3.0
#   3) rename to task_327_v30
set -euo pipefail

PY="${PY:-/root/gpufree-data/envs/libero/bin/python}"
BASE="${BASE:-/root/gpufree-data/datasets/agibot}"
RAW="${RAW:-$BASE/task_327_raw/task_327}"
V21="${V21:-$BASE/task_327_v21}"
V30="${V30:-$BASE/task_327_v30}"
REPO_ID="${REPO_ID:-agibot/task_327}"

echo "[$(date '+%F %T')] prepare v2.1"
rm -rf "$V21"
"$PY" scripts/prepare_agibot_task327.py "$RAW" "$V21"

echo "[$(date '+%F %T')] convert v2.1 -> v3.0"
"$PY" -m lerobot.scripts.convert_dataset_v21_to_v30 \
  --repo-id="$REPO_ID" \
  --root="$V21" \
  --push-to-hub=false

echo "[$(date '+%F %T')] move -> $V30"
rm -rf "$V30" "$BASE/task_327_v21_old"
mv "$V21" "$V30"
du -sh "$V30" "$V30"/*

echo "[$(date '+%F %T')] done"
