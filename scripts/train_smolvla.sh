#!/usr/bin/env bash
# SmolVLA fine-tune on LIBERO — shrunk-batch recipe for a single RTX 4090 (24GB).
# Official recipe: batch 64 x 100k steps. Here: batch 8-16 x 20k -> 40-60k steps.
# Docs: docs/PLAN.md  Phase 3.
#
#   bash scripts/train_smolvla.sh                      # stage 1: 20k steps
#   STEPS=60000 SAVE_FREQ=5000 bash scripts/train_smolvla.sh
#   FREEZE_VISION=1 bash scripts/train_smolvla.sh      # if VRAM is tight
set -euo pipefail

STEPS="${STEPS:-20000}"
BS="${BS:-8}"
SEED="${SEED:-1000}"
SAVE_FREQ="${SAVE_FREQ:-5000}"
OUT="${OUT:-outputs/train/smolvla_libero}"
FREEZE_VISION="${FREEZE_VISION:-0}"

EXTRA_ARGS=()
if [ "${FREEZE_VISION}" = "1" ]; then
  EXTRA_ARGS+=(--policy.freeze_vision_encoder=true)
fi

lerobot-train \
  --policy.type=smolvla \
  --policy.load_vlm_weights=true \
  --policy.push_to_hub=false \
  --dataset.repo_id="${DATASET_REPO:-lerobot/libero}" \
  --dataset.video_backend=torchcodec \
  --batch_size="${BS}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --seed="${SEED}" \
  --policy.device=cuda \
  --output_dir="${OUT}" \
  "${EXTRA_ARGS[@]}"
