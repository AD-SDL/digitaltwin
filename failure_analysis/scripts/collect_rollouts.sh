#!/usr/bin/env bash
# Collect pi05 rollouts with per-inference action-expert features for SAFE.
#
# Runs one evaluation/scripts/run_eval.sh shard per GPU (policy server + sim on
# the same GPU), each with RECORD_FEATURES=1 and a disjoint seed block, then
# leaves <collect_dir>/shard_<gpu>/{episodes.jsonl,features/*.npz}.
#
# If a shard's simulator crashes (Kit/RTX segfaults do happen), the shard
# resumes with the next unused seeds in shard_<gpu>_r<k>/, so finished episodes
# are kept. It gives up after MAX_ZERO_RESTARTS consecutive attempts that finish
# no episode.
#
# Re-running with the same COLLECT_DIR resumes: episodes already in
# shard_<gpu>*/ are counted and the shard continues at its next unused seed in a
# new shard_<gpu>_r<k>/ (eval_rollouts.py would otherwise wipe episodes.jsonl).
#
# Usage:
#   CHECKPOINT=<pretrained_model_dir> COLLECT_DIR=<collect_dir> \
#     failure_analysis/scripts/collect_rollouts.sh
#
# Overrides (env vars):
#   GPUS                "1 2 3 4 5 6 7"   one shard per listed GPU
#   EPISODES_PER_SHARD  40
#   EPISODE_LENGTH_S    100               the measured success knee (docs/07)
#   BASE_SEED           20000             shard k uses BASE_SEED + 1000*k (disjoint from the 10000 eval block)
#   VIDEO_EPISODES      3                 per shard; SAFE can overlay scores on these
#   PORT_BASE           5600              shard k listens on PORT_BASE + k
#   THREADS_PER_PROC    8                 OMP/MKL threads per process; torch otherwise starts
#                                         one thread per core in every policy server, and 7
#                                         servers oversubscribe the CPU (~7x slower steps)
#   MAX_ZERO_RESTARTS   3
#   RECORD_FEATURES     1                 0 skips feature files (e.g. for intervention runs)
#   plus anything run_eval.sh reads (LEROBOT_DIR, ISAACLAB_DIR, N_ACTION_STEPS,
#   SAFE_DETECTOR, REPLAN_ON, REPLAN_STEPS, REPLAN_PROB, ...)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_EVAL="$SCRIPT_DIR/../../evaluation/scripts/run_eval.sh"

: "${CHECKPOINT:?set CHECKPOINT to a pretrained_model/ dir}"
: "${COLLECT_DIR:?set COLLECT_DIR to the output root}"
GPUS="${GPUS:-1 2 3 4 5 6 7}"
EPISODES_PER_SHARD="${EPISODES_PER_SHARD:-40}"
EPISODE_LENGTH_S="${EPISODE_LENGTH_S:-100}"
BASE_SEED="${BASE_SEED:-20000}"
VIDEO_EPISODES="${VIDEO_EPISODES:-3}"
PORT_BASE="${PORT_BASE:-5600}"
MAX_ZERO_RESTARTS="${MAX_ZERO_RESTARTS:-3}"
export OMP_NUM_THREADS="${THREADS_PER_PROC:-8}" MKL_NUM_THREADS="${THREADS_PER_PROC:-8}"

# run_shard <shard_index> <gpu>: run until EPISODES_PER_SHARD episodes are done.
run_shard() {
  local k=$1 gpu=$2 done_eps=0 attempt=0 zero_runs=0 out n rc d
  local seed0=$((BASE_SEED + 1000 * k))
  for d in "$COLLECT_DIR/shard_$gpu" "$COLLECT_DIR/shard_${gpu}"_r*; do
    if [[ -f "$d/episodes.jsonl" ]]; then done_eps=$((done_eps + $(wc -l <"$d/episodes.jsonl"))); fi
  done
  while [[ -e "$COLLECT_DIR/shard_$gpu" && ( $attempt -eq 0 || -e "$COLLECT_DIR/shard_${gpu}_r$attempt" ) ]]; do
    attempt=$((attempt + 1))
  done
  if (( done_eps > 0 )); then echo "[collect] shard $k (GPU $gpu): resuming after $done_eps finished episodes"; fi
  while (( done_eps < EPISODES_PER_SHARD )); do
    out="$COLLECT_DIR/shard_$gpu"; (( attempt > 0 )) && out+="_r$attempt"
    echo "[collect] shard $k (GPU $gpu) attempt $attempt: seeds $((seed0 + done_eps))+, $((EPISODES_PER_SHARD - done_eps)) episodes -> $out"
    set +e
    CHECKPOINT="$CHECKPOINT" OUT_DIR="$out" RUN_NAME="$(basename "$out")" \
    POLICY_GPU="$gpu" SIM_GPU="$gpu" PORT="$((PORT_BASE + k))" \
    SEED="$((seed0 + done_eps))" NUM_EPISODES="$((EPISODES_PER_SHARD - done_eps))" \
    EPISODE_LENGTH_S="$EPISODE_LENGTH_S" VIDEO_EPISODES="$VIDEO_EPISODES" \
    RECORD_FEATURES="${RECORD_FEATURES:-1}" \
      "$RUN_EVAL" >"$out.log" 2>&1
    rc=$?
    set -e
    n=$(wc -l <"$out/episodes.jsonl" 2>/dev/null || echo 0)
    done_eps=$((done_eps + n))
    echo "[collect] shard $k (GPU $gpu) attempt $attempt exited $rc after $n episodes ($done_eps/$EPISODES_PER_SHARD total)"
    (( rc == 0 )) && return 0
    if (( n == 0 )); then zero_runs=$((zero_runs + 1)); else zero_runs=0; fi
    if (( zero_runs >= MAX_ZERO_RESTARTS )); then
      echo "[collect] shard $k (GPU $gpu): $zero_runs restarts in a row finished no episode; giving up"
      return 1
    fi
    attempt=$((attempt + 1))
    sleep 10
  done
}

mkdir -p "$COLLECT_DIR"
pids=()
k=0
for gpu in $GPUS; do
  run_shard "$k" "$gpu" &
  pids+=($!)
  k=$((k + 1))
  sleep 20   # stagger the 9 GB checkpoint loads
done

rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
echo "[collect] done (rc=$rc). Episodes per shard dir:"
for d in "$COLLECT_DIR"/shard_*/; do
  printf '  %s: %s episodes, %s feature files\n' "$(basename "$d")" \
    "$(wc -l <"$d/episodes.jsonl" 2>/dev/null || echo 0)" "$(ls "$d/features" 2>/dev/null | wc -l)"
done
exit $rc
