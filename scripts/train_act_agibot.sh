#!/usr/bin/env bash
# ACT on AgiBot World Beta task_327 (209 episodes, 30 fps, 3x 224x224 cameras, state 20D, action 22D).
#   EPISODES='[0,1,...]' bash scripts/train_act_agibot.sh
#   STEPS=100000 OUT=outputs/train/act_agibot_task327 bash scripts/train_act_agibot.sh
set -euo pipefail

EPISODES="${EPISODES:?set EPISODES='[...]' (train split from scripts/make_agibot_split.py)}"
STEPS="${STEPS:-100000}"
BS="${BS:-16}"
SEED="${SEED:-1000}"
SAVE_FREQ="${SAVE_FREQ:-25000}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-25}"
NUM_WORKERS="${NUM_WORKERS:-16}"
PREFETCH="${PREFETCH:-4}"
OUT="${OUT:-outputs/train/act_agibot_task327}"
DATASET_REPO="${DATASET_REPO:-agibot/task_327}"
DATASET_ROOT="${DATASET_ROOT:-/root/gpufree-data/datasets/agibot/task_327_v30}"

lerobot-train \
  --dataset.repo_id="${DATASET_REPO}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.episodes="${EPISODES}" \
  --policy.type=act \
  --policy.chunk_size="${CHUNK_SIZE}" \
  --policy.n_action_steps="${N_ACTION_STEPS}" \
  --batch_size="${BS}" \
  --steps="${STEPS}" \
  --save_freq="${SAVE_FREQ}" \
  --seed="${SEED}" \
  --num_workers="${NUM_WORKERS}" \
  --prefetch_factor="${PREFETCH}" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir="${OUT}"
