#!/usr/bin/env bash
# ACT baseline on the anchor task (LIBERO-Object task 0 by default).
# Docs: docs/PLAN.md  Phase 1.
#
#   EPISODES='[813,818,...]' bash scripts/train_act.sh
#   STEPS=200 SMOKE=1 EPISODES='[...]' bash scripts/train_act.sh   # smoke run first
set -euo pipefail

EPISODES="${EPISODES:?set EPISODES='[...]' (generate it with scripts/list_task_episodes.py)}"
STEPS="${STEPS:-260000}"
BS="${BS:-16}"
SEED="${SEED:-1000}"
SAVE_FREQ="${SAVE_FREQ:-25000}"
OUT="${OUT:-outputs/train/act_obj0}"

EXTRA_ARGS=()
if [ -n "${DATASET_ROOT:-}" ]; then
  EXTRA_ARGS+=(--dataset.root="${DATASET_ROOT}")
fi

lerobot-train \
  --dataset.repo_id="${DATASET_REPO:-lerobot/libero}" \
  --dataset.episodes="${EPISODES}" \
  --policy.type=act \
  --policy.chunk_size="${CHUNK_SIZE:-20}" \
  --policy.n_action_steps="${N_ACTION_STEPS:-20}" \
  --batch_size="${BS}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --seed="${SEED}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir="${OUT}" \
  "${EXTRA_ARGS[@]}"
