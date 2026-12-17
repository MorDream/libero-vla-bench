#!/usr/bin/env bash
# Evaluate ACT on one anchor task with the protocol in docs/PROTOCOL.md.
#
#   POLICY_PATH=outputs/train/act_obj0/checkpoints/last/pretrained_model bash scripts/eval_act.sh
#   TASK=libero_10 TASK_IDS='[0]' N_EPISODES=50 EVAL_BS=5 \
#     POLICY_PATH=... OUT=outputs/eval/act_long0 bash scripts/eval_act.sh
set -euo pipefail

POLICY_PATH="${POLICY_PATH:?set POLICY_PATH to .../pretrained_model}"
TASK="${TASK:-libero_object}"
TASK_IDS="${TASK_IDS:-[0]}"
N_EPISODES="${N_EPISODES:-50}"
EVAL_BS="${EVAL_BS:-5}"
SEED="${SEED:-1000}"
OUT="${OUT:-outputs/eval/act_obj0}"

lerobot-eval \
  --policy.path="${POLICY_PATH}" \
  --env.type=libero \
  --env.task="${TASK}" \
  --env.task_ids="${TASK_IDS}" \
  --env.init_states=true \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --eval.n_episodes="${N_EPISODES}" \
  --eval.batch_size="${EVAL_BS}" \
  --seed="${SEED}" \
  --output_dir="${OUT}"
