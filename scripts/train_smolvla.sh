#!/usr/bin/env bash
# SmolVLA fine-tune on LIBERO — shrunk-batch recipe for a single RTX 4090 (24GB).
# Official recipe: batch 64 x 100k steps. Here: batch 8-16 x 20k -> 40-60k steps.
# Docs: docs/PLAN.md  Phase 3.
#
#   bash scripts/train_smolvla.sh                      # stage 1: 20k steps, full dataset
#   STEPS=60000 SAVE_FREQ=5000 bash scripts/train_smolvla.sh
#   FREEZE_VISION=1 bash scripts/train_smolvla.sh      # if VRAM is tight
#   # anchor task A (libero_object task 0, 44 episodes) on a local dataset copy:
#   DATASET_ROOT=/path/to/datasets/lerobot_libero \
#   EPISODES='[813,818,...]' OUT=outputs/train/smolvla_obj0 bash scripts/train_smolvla.sh
set -euo pipefail

STEPS="${STEPS:-20000}"
BS="${BS:-8}"
SEED="${SEED:-1000}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
OUT="${OUT:-outputs/train/smolvla_libero}"
FREEZE_VISION="${FREEZE_VISION:-0}"
DATASET_ROOT="${DATASET_ROOT:-}"
EPISODES="${EPISODES:-}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-10}"   # community LIBERO result: 10 > 30/50

EXTRA_ARGS=()
if [ "${FREEZE_VISION}" = "1" ]; then
  EXTRA_ARGS+=(--policy.freeze_vision_encoder=true)
fi
if [ -n "${DATASET_ROOT}" ]; then
  EXTRA_ARGS+=(--dataset.root="${DATASET_ROOT}")
fi
if [ -n "${EPISODES}" ]; then
  EXTRA_ARGS+=(--dataset.episodes="${EPISODES}")
fi

lerobot-train \
  --policy.type=smolvla \
  --policy.load_vlm_weights=true \
  --policy.push_to_hub=false \
  --policy.chunk_size="${CHUNK_SIZE}" \
  --policy.n_action_steps="${N_ACTION_STEPS}" \
  --dataset.repo_id="${DATASET_REPO:-lerobot/libero}" \
  --dataset.video_backend=torchcodec \
  --batch_size="${BS}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --seed="${SEED}" \
  --policy.device=cuda \
  --output_dir="${OUT}" \
  "${EXTRA_ARGS[@]}"
