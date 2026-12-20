#!/usr/bin/env bash
# Phase 4 — data-efficiency ablation queue for anchor task A (libero_object task 0).
#
# Runs 4 jobs in priority order so that a partial finish is still useful:
#   act_n10 -> dp_n10 -> act_n25 -> dp_n25
# Training budget is identical to the main obj0 runs (docs/PROTOCOL.md §5):
#   ACT: 260k steps, bs 16, chunk 20 / n_action 20, seed 1000
#   DP : 150k steps, bs 16, horizon 16 / n_action 8 / crop 224, seed 1000
#   SAVE_FREQ=50000 (fewer, larger interval checkpoints on the 98G data disk)
#
# Each job: train -> prune intermediate checkpoints -> 50-episode eval(s) -> JSON/CSV.
#   ACT is evaluated once (default); DP twice (100 denoise steps, and 10 = fast variant).
#
# Restartable / idempotent. Stage markers live in $ABLOG:
#   <job>.train_done            training finished (0 exit)
#   <name>.eval_act_done        eval finished for ACT run <job>
#   <name>.eval_dp_done         eval finished for DP run <name> (dp_n10 / dp_n10_inf10)
#   ALL_DONE                    queue finished
# Re-running this script after a crash/reboot skips finished stages and resumes an
# unfinished training run from checkpoints/last via `lerobot-train --resume=true`.
#
#   source /opt/conda/etc/profile.d/conda.sh && conda activate <env>
#   DATASET_ROOT=/root/gpufree-data/datasets/lerobot_libero \
#   ABLOG=/root/gpufree-data/logs/ablation bash scripts/run_ablation.sh
#
# Status files: $ABLOG/status.log (append-only human log), $ABLOG/status.tsv
#               (one row per stage), plus per-run train_*.log / eval_*.log.

set -uo pipefail

export DATASET_ROOT="${DATASET_ROOT:-}"
ABLOG="${ABLOG:-logs/ablation}"
mkdir -p "$ABLOG"
STATUS_LOG="$ABLOG/status.log"
STATUS_TSV="$ABLOG/status.tsv"
[ -f "$STATUS_TSV" ] || printf 'time\tjob\tstage\tresult\n' > "$STATUS_TSV"
ts() { date '+%F %T'; }
log() { printf '%s [ablation] %s\n' "$(ts)" "$*" | tee -a "$STATUS_LOG"; }
mark() { printf '%s\t%s\t%s\t%s\n' "$(ts)" "$1" "$2" "$3" >> "$STATUS_TSV"; }

# job name | policy | subset json
JOBS=(
  "act_n10|act|results/raw/episodes_obj0_n10.json"
  "dp_n10|diffusion|results/raw/episodes_obj0_n10.json"
  "act_n25|act|results/raw/episodes_obj0_n25.json"
  "dp_n25|diffusion|results/raw/episodes_obj0_n25.json"
)

# keep only the highest numbered checkpoint (+ the 'last' symlink pointing at it)
prune_checkpoints() {
  local out="$1/checkpoints" keep
  [ -d "$out" ] || return 0
  keep=$(ls -d "$out"/[0-9]* 2>/dev/null | sort | tail -1)
  [ -n "$keep" ] || return 0
  for d in "$out"/[0-9]*; do
    [ "$d" = "$keep" ] && continue
    rm -rf "$d"
  done
  log "$(basename "$1"): pruned intermediate ckpts, kept $(basename "$keep")"
}

report() {  # print one summary line for an eval_info.json
  [ -f "$1" ] || { log "no eval_info at $1"; return 0; }
  python - "$1" <<'PY' 2>/dev/null | tee -a "$STATUS_LOG"
import json, sys
d = json.load(open(sys.argv[1]))
o = d["overall"]
lo, hi = o["pc_success_ci95"]
print(f"   => {sys.argv[1]}: {o['n_success']}/{o['n_episodes']} = {o['pc_success']:.1f}% CI95 [{lo:.1f}, {hi:.1f}] eval_s={o.get('eval_s', 0):.1f}")
PY
}

run_train() {  # job policy subset
  local job="$1" policy="$2" subset="$3"
  local out="outputs/train/$job" tlog="$ABLOG/train_$job.log" done_marker="$ABLOG/$job.train_done"
  if [ -f "$done_marker" ]; then log "$job: train already done, skip"; return 0; fi
  local ep attempt rc
  ep=$(python -c "import json;print(json.load(open('$subset'))['episodes'])") || { mark "$job" train bad_subset; return 1; }
  for attempt in 1 2 3; do
    log "$job: train attempt $attempt (policy=$policy, n_episodes=$(python -c "import json;print(len(json.load(open('$subset'))['episodes']))"))"
    if [ -f "$out/checkpoints/last/pretrained_model/train_config.json" ]; then
      log "$job: resuming from $out/checkpoints/last"
      lerobot-train --resume=true \
        --config_path="$out/checkpoints/last/pretrained_model/train_config.json" >> "$tlog" 2>&1
    elif [ "$policy" = "act" ]; then
      STEPS=260000 BS=16 SEED=1000 SAVE_FREQ=50000 OUT="$out" EPISODES="$ep" \
        DATASET_ROOT="$DATASET_ROOT" bash scripts/train_act.sh >> "$tlog" 2>&1
    else
      STEPS=150000 BS=16 SEED=1000 SAVE_FREQ=50000 HORIZON=16 N_ACTION_STEPS=8 OUT="$out" EPISODES="$ep" \
        DATASET_ROOT="$DATASET_ROOT" bash scripts/train_dp.sh >> "$tlog" 2>&1
    fi
    rc=$?
    if [ "$rc" -eq 0 ]; then
      touch "$done_marker"; mark "$job" train ok
      prune_checkpoints "$out"
      log "$job: TRAIN DONE"
      return 0
    fi
    mark "$job" train "rc=$rc attempt=$attempt"
    log "$job: train attempt $attempt failed rc=$rc (see $tlog)"
    sleep 15
  done
  return 1
}

run_eval_act() {  # job
  local job="$1" out="outputs/eval/$job" info="results/raw/${job}_eval_info.json" elog="$ABLOG/eval_$job.log"
  if [ -f "$ABLOG/$job.eval_act_done" ]; then log "$job: ACT eval already done, skip"; return 0; fi
  local attempt rc
  for attempt in 1 2; do
    rm -rf "$out"
    log "$job: ACT eval 50 eps (attempt $attempt)"
    POLICY_PATH="outputs/train/$job/checkpoints/last/pretrained_model" \
      TASK=libero_object TASK_IDS='[0]' N_EPISODES=50 EVAL_BS=5 SEED=1000 OUT="$out" \
      bash scripts/eval_act.sh >> "$elog" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ] && [ -f "$out/eval_info.json" ]; then
      cp "$out/eval_info.json" "$info"
      python scripts/aggregate.py --eval-root "$out" --out "results/raw/${job}_metrics.csv" >> "$elog" 2>&1 || true
      touch "$ABLOG/$job.eval_act_done"; mark "$job" eval_act ok
      log "$job: EVAL DONE"; report "$info"
      return 0
    fi
    mark "$job" eval_act "rc=$rc attempt=$attempt"; log "$job: ACT eval failed rc=$rc (see $elog)"
    sleep 10
  done
  return 1
}

run_eval_dp() {  # job  -> two variants: 100 denoise steps (name=$job), 10 steps (name=${job}_inf10)
  local job="$1" spec step name out info elog attempt rc
  local pdir="outputs/train/$job/checkpoints/last/pretrained_model"
  for spec in "100:$job" "10:${job}_inf10"; do
    step="${spec%%:*}"; name="${spec##*:}"
    out="outputs/eval/$name"; info="results/raw/${name}_eval_info.json"; elog="$ABLOG/eval_$name.log"
    if [ -f "$ABLOG/$name.eval_dp_done" ]; then log "$name: DP eval already done, skip"; continue; fi
    for attempt in 1 2; do
      rm -rf "$out"
      log "$name: DP eval 50 eps, ${step} denoise steps (attempt $attempt)"
      POLICY_PATH="$pdir" NUM_INFERENCE_STEPS="$step" \
        TASK=libero_object TASK_IDS='[0]' N_EPISODES=50 EVAL_BS=5 SEED=1000 OUT="$out" \
        bash scripts/eval_dp.sh >> "$elog" 2>&1
      rc=$?
      if [ "$rc" -eq 0 ] && [ -f "$out/eval_info.json" ]; then
        cp "$out/eval_info.json" "$info"
        python scripts/aggregate.py --eval-root "$out" --out "results/raw/${name}_metrics.csv" >> "$elog" 2>&1 || true
        touch "$ABLOG/$name.eval_dp_done"; mark "$name" eval_dp ok
        log "$name: EVAL DONE"; report "$info"
        break
      fi
      mark "$name" eval_dp "rc=$rc attempt=$attempt"; log "$name: DP eval failed rc=$rc (see $elog)"
      sleep 10
    done
    [ -f "$ABLOG/$name.eval_dp_done" ] || return 1
  done
  return 0
}

job_is_done() {  # job policy -> 0 if train + all evals marked done
  local job="$1" policy="$2"
  [ -f "$ABLOG/$job.train_done" ] || return 1
  if [ "$policy" = "act" ]; then
    [ -f "$ABLOG/$job.eval_act_done" ]
  else
    [ -f "$ABLOG/$job.eval_dp_done" ] && [ -f "$ABLOG/${job}_inf10.eval_dp_done" ]
  fi
}

main() {
  log "queue start (DATASET_ROOT=$DATASET_ROOT, ABLOG=$ABLOG)"
  local spec job policy subset
  for spec in "${JOBS[@]}"; do
    IFS='|' read -r job policy subset <<< "$spec"
    if job_is_done "$job" "$policy"; then
      log "$job: fully done, skip"; continue
    fi
    run_train "$job" "$policy" "$subset" || { log "$job: GIVING UP after retries; queue stopped"; mark "$job" queue stopped; exit 1; }
    if [ "$policy" = "act" ]; then
      run_eval_act "$job" || { log "$job: eval failed; queue stopped"; mark "$job" queue stopped; exit 1; }
    else
      run_eval_dp "$job" || { log "$job: eval failed; queue stopped"; mark "$job" queue stopped; exit 1; }
    fi
    log "$job: COMPLETE"
  done
  touch "$ABLOG/ALL_DONE"
  log "ALL DONE"
}

main "$@"
