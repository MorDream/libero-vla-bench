#!/usr/bin/env bash
# Evaluate Diffusion Policy on one anchor task (same initial states as ACT).
#
#   POLICY_PATH=outputs/train/dp_obj0/checkpoints/last/pretrained_model bash scripts/eval_dp.sh
#   NUM_INFERENCE_STEPS=10 POLICY_PATH=... bash scripts/eval_dp.sh   # fast-sampling variant
set -euo pipefail

POLICY_PATH="${POLICY_PATH:?set POLICY_PATH to .../pretrained_model}"
TASK="${TASK:-libero_object}"
TASK_IDS="${TASK_IDS:-[0]}"
N_EPISODES="${N_EPISODES:-50}"
EVAL_BS="${EVAL_BS:-5}"
SEED="${SEED:-1000}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-100}"
OUT="${OUT:-outputs/eval/dp_obj0}"

lerobot-eval \
  --policy.path="${POLICY_PATH}" \
  --env.type=libero \
  --env.task="${TASK}" \
  --env.task_ids="${TASK_IDS}" \
  --env.init_states=true \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --policy.num_inference_steps="${NUM_INFERENCE_STEPS}" \
  --eval.n_episodes="${N_EPISODES}" \
  --eval.batch_size="${EVAL_BS}" \
  --seed="${SEED}" \
  --output_dir="${OUT}"
