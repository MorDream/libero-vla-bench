#!/usr/bin/env bash
# Diffusion Policy baseline on the anchor task (same episodes / seed as ACT).
# Docs: docs/PLAN.md  Phase 2.
#
#   EPISODES='[813,818,...]' bash scripts/train_dp.sh
set -euo pipefail

EPISODES="${EPISODES:?set EPISODES='[...]' (generate it with scripts/list_task_episodes.py)}"
STEPS="${STEPS:-150000}"
BS="${BS:-16}"
SEED="${SEED:-1000}"
SAVE_FREQ="${SAVE_FREQ:-25000}"
OUT="${OUT:-outputs/train/dp_obj0}"

EXTRA_ARGS=()
if [ -n "${DATASET_ROOT:-}" ]; then
  EXTRA_ARGS+=(--dataset.root="${DATASET_ROOT}")
fi

lerobot-train \
  --dataset.repo_id="${DATASET_REPO:-lerobot/libero}" \
  --dataset.episodes="${EPISODES}" \
  --policy.type=diffusion \
  --policy.horizon="${HORIZON:-16}" \
  --policy.n_action_steps="${N_ACTION_STEPS:-8}" \
  --policy.crop_shape='[224,224]' \
  --batch_size="${BS}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --seed="${SEED}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir="${OUT}" \
  "${EXTRA_ARGS[@]}"
