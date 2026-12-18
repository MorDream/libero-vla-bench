#!/usr/bin/env bash
# Evaluate SmolVLA across the four LIBERO suites (official LeRobot protocol),
# or on a single anchor task when TASK_IDS is set.
# Quick pass:  N_EPISODES=2  bash scripts/eval_smolvla.sh   (~80 episodes)
# Final pass:  N_EPISODES=10 bash scripts/eval_smolvla.sh   (~400 episodes)
# Anchor A:    POLICY_PATH=... TASKS=libero_object TASK_IDS='[0]' N_EPISODES=50 \
#              OUT=outputs/eval/smolvla_obj0 bash scripts/eval_smolvla.sh
set -euo pipefail

POLICY_PATH="${POLICY_PATH:?set POLICY_PATH to .../pretrained_model}"
TASKS="${TASKS:-libero_spatial,libero_object,libero_goal,libero_10}"
TASK_IDS="${TASK_IDS:-}"
N_EPISODES="${N_EPISODES:-10}"
EVAL_BS="${EVAL_BS:-1}"
SEED="${SEED:-1000}"
OUT="${OUT:-outputs/eval/smolvla_libero}"

EXTRA_ARGS=()
if [ -n "${TASK_IDS}" ]; then
  EXTRA_ARGS+=(--env.task_ids="${TASK_IDS}")
fi

lerobot-eval \
  --policy.path="${POLICY_PATH}" \
  --env.type=libero \
  --env.task="${TASKS}" \
  --env.init_states=true \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --eval.batch_size="${EVAL_BS}" \
  --eval.n_episodes="${N_EPISODES}" \
  --env.max_parallel_tasks=1 \
  --seed="${SEED}" \
  --output_dir="${OUT}" \
  "${EXTRA_ARGS[@]}"
