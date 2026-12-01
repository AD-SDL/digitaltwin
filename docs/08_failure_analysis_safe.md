# 8) Find where the task is decided with SAFE

Train a [SAFE](https://github.com/vla-safe/SAFE) failure detector on a pi05
policy's internal features from sim rollouts. Then compute a **critical index** for every
chunk inference to see which part of the cabinet-door task decides success.
Steps 5 and 6 test two ways to use it online: replan on an alarm, and skip plans to save compute.

Scripts live in [`failure_analysis/scripts/`](../failure_analysis/scripts/).

## What SAFE trains

SAFE does **not** fine-tune pi05. It trains a small probe, an MLP or an LSTM, on
the policy's hidden features. The probe predicts, after each inference, how likely
the rollout is to fail. For pi0/pi05 the feature is `pre_velocity`: the action
expert's last hidden state, i.e. the input to `action_out_proj`. One chunk
inference produces a `(num_inference_steps=10, chunk_size=50, width=1024)` tensor.
`policy_server.py` captures it with a forward hook, so lerobot is not patched.

With `n_action_steps=50` at 20 Hz, pi05 runs one inference every 2.5 s, which gives
up to 40 inferences in a 100 s episode. That is the time resolution of every
result below. Lowering `N_ACTION_STEPS` gives finer resolution, but it also
changes the policy's behavior and its success rate.

## Definitions

| term | meaning |
| --- | --- |
| score `s_k` | SAFE failure score after inference `k` (higher = more likely to fail) |
| **critical index** `c_k = s_k - s_{k-1}` | failure evidence added by inference `k`; for SAFE-MLP this is exactly the per-inference MLP output |
| onset | first `k` with `c_k` above the 95th percentile of `c` on successful rollouts |
| critical window | the 5 s window where AUROC(failure vs success) of `s` rises fastest |
| phase | from cabinet progress at each inference: `reach`, `turn_lever` (lever ≥ 15°), `pull` (door 5–80°, still gaining), `stall` (door 5–80°, < 2° gain in 10 s), `open` (door ≥ 80°) |

## Prerequisites

- Everything from [doc 7](07_evaluate_policy_rollouts.md): an IsaacLab venv with
  `rpl_cabinet` installed, a lerobot venv, and a checkpoint's `pretrained_model/`.
- **Vulkan must work** for Isaac's camera rendering. If `eval_rollouts.py` logs
  `[omni.rtx] No device could be created`, check that the NVIDIA ICD loads:
  `VK_LOADER_DEBUG=driver vulkaninfo --summary`. Also drop any GPU that
  `nvidia-smi -q -d ECC` reports with uncorrectable errors.
- A SAFE checkout with its own venv:

```bash
cd <safe_root>
uv venv .venv --python 3.10
VIRTUAL_ENV=$PWD/.venv uv pip install torch --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=$PWD/.venv uv pip install pandas scipy pyyaml tqdm "imageio[ffmpeg]" hydra-core omegaconf \
  scikit-learn opencv_python einops "wandb<0.20" plotly matplotlib natsort flask ml_dtypes
VIRTUAL_ENV=$PWD/.venv uv pip install -e .
```

Pin `wandb<0.20`: SAFE calls `wandb.finish(quiet=True)`, and newer wandb removed that argument.

## Steps

All commands run from `<guide_repo_root>`.

```bash
export CHECKPOINT=<guide_repo_root>/training/artifacts/train/<job_name>/checkpoints/254000/pretrained_model
export FA=<guide_repo_root>/failure_analysis/artifacts/pi05_254000
export SAFE_ROOT=<safe_root>
```

### 1. Collect rollouts with features

One policy server and one sim per GPU, with disjoint seed blocks. Seven GPUs × 40
episodes ≈ 280 rollouts. At ~3 min per episode, that takes about 2 h. Features
take ~1 MB per inference, ~40 MB per episode.

```bash
CHECKPOINT=$CHECKPOINT COLLECT_DIR=$FA/collect GPUS="1 2 3 4 5 6 7" EPISODES_PER_SHARD=40 \
  failure_analysis/scripts/collect_rollouts.sh
```

SAFE needs both outcomes. At the ~32% success rate of 254000, 280 rollouts give
~90 successes.

### 2. Convert to SAFE's rollout layout

```bash
$SAFE_ROOT/.venv/bin/python -I failure_analysis/scripts/to_safe_format.py $FA/collect $FA/safe_data
```

The output matches SAFE's pi0 loader (`dataset=pizero`), so SAFE runs unmodified.
All rollouts are from the same task. They are spread over 10 pseudo task ids,
because SAFE's `train.py` crashes (`KeyError: 'val_unseen'`) without a held-out task split.

### 3. Train SAFE and compute critical indices

```bash
CUDA_VISIBLE_DEVICES=1 $SAFE_ROOT/.venv/bin/python failure_analysis/scripts/critical_index.py \
  --data-dir $FA/safe_data --out-dir $FA/analysis --model indep
```

This uses SAFE's own config, loader, model, and training loop. It sweeps `--lr` × `--lambda-reg`,
then scores every rollout out-of-fold (5-fold × 3 seeds). Read `$FA/analysis/summary.md` first. The other outputs:

| file | content |
| --- | --- |
| `per_inference.csv` | one row per (rollout, inference): time, door/lever angle, phase, score, critical index |
| `per_rollout.csv` | outcome, onset and peak critical inference with their phase and door/lever angle |
| `auroc_over_time.csv`, `score_over_time.png` | when failures become predictable; the critical window |
| `phase_summary.csv`, `criticality_by_phase.png` | which phase separates outcomes, and where failures start |
| `criticality_vs_door_angle.png` | critical index against door angle (task coordinates, not time) |
| `safe_detector.pt` + `.json` | final detector trained on all rollouts, for step 4 |

Use `--model lstm` for SAFE-LSTM. Pass SAFE overrides with `--set`, for example
`--set dataset.horizon_idx_rel=0.0 model.n_epochs=500`.

SAFE's stock sweep, with its ROC/PRC and conformal metrics logged to wandb:

```bash
SAFE_ROOT=$SAFE_ROOT SAFE_DATA=$FA/safe_data LOGS_DIR=$FA/safe_logs failure_analysis/scripts/train_safe.sh
```

### 4. Score every inference online

```bash
CHECKPOINT=$CHECKPOINT RECORD_FEATURES=1 SAFE_DETECTOR=$FA/analysis/safe_detector.pt \
  NUM_EPISODES=20 EPISODE_LENGTH_S=100 SEED=30000 evaluation/scripts/run_eval.sh
```

Each replan response from the server then carries `safe_score`,
`safe_critical_index`, and `safe_alarm` (onset threshold crossed).
`episodes.jsonl` records them per inference under `replan_trace`. Use a fresh
seed block: the detector was trained on the collected rollouts.

Detectors exported before the CPU-tracing fix in `critical_index.py` fail in the
server with `Input and hidden tensors are not at the same device` (SAFE-LSTM).
Re-run step 3, or re-trace the saved weights on CPU.

On 140 unseen seeds (30000 block), the SAFE-LSTM detector from `analysis_lstm/`
reaches an online AUROC of 0.66 at 20 s and 0.67 at 30 s (out-of-fold: 0.71). It
alarms before 35 s in 63% of episodes: 19% of those succeed, against 33% of the rest.

### 5. Replan early on a SAFE alarm

Normally pi05 makes a new plan (chunk inference) every 2.5 s. With
`REPLAN_ON=alarm`, when SAFE raises an alarm, pi05 makes a new plan every
`REPLAN_STEPS` steps instead (default 10 = 0.5 s) until the next regular
inference. SAFE only scores the regular inferences, every 2.5 s, as in training.

Run a baseline arm (SAFE only logs) and an alarm arm on the same seeds. Both can
share the GPUs if their `PORT_BASE` differs:

```bash
export SAFE_DETECTOR=$FA/analysis_lstm/safe_detector.pt   # step 3 with --model lstm --out-dir $FA/analysis_lstm
export BASE_SEED=30000 EPISODES_PER_SHARD=20 RECORD_FEATURES=0 THREADS_PER_PROC=4

CHECKPOINT=$CHECKPOINT COLLECT_DIR=$FA/replan/baseline PORT_BASE=5600 \
  failure_analysis/scripts/collect_rollouts.sh &
CHECKPOINT=$CHECKPOINT COLLECT_DIR=$FA/replan/alarm PORT_BASE=5700 REPLAN_ON=alarm REPLAN_STEPS=10 \
  failure_analysis/scripts/collect_rollouts.sh &
wait

python3 -I failure_analysis/scripts/compare_replan.py $FA/replan
```

If a run stops, run the same command again: each shard continues at its next
unused seed. `compare_replan.py` pairs episodes by seed and writes
`$FA/replan/summary.md`.

**Result (checkpoint 254000, 140 seeds per arm): it did not help.**

| arm | opened | 95% CI | got stuck | never pulled | extra plans per episode |
| --- | --- | --- | --- | --- | --- |
| baseline | 34 (24.3%) | 17.9–32.0% | 67 | 39 | 0 |
| replan on alarm | 39 (27.9%) | 21.1–35.8% | 69 | 32 | 10 (+29%) |

- The gap is small enough to be luck (McNemar p = 0.53). With 140 seeds, only a
  gain of about 13 points or more would have stood out.
- Never-pulled went from 39 to 32. That could also be luck (p = 0.36).
- In the 8 pairs that ran exactly the same until the alarm, no failure became a success.

Why: a new plan from the same policy is mostly the same plan, so the slow pull
repeats. The alarm also fires in most episodes. To save a failing attempt, the
robot has to do something different, not just plan again.

### 6. Skip plans while SAFE sees no new risk

The idea: save compute by skipping a plan when the critical index is low. This
only pays off if planning more often helps, so compare three setups:

| setup | how |
| --- | --- |
| every 2.5 s (today) | default; reuse the baseline arm from step 5 |
| every 1.25 s | `REPLAN_ON=always REPLAN_STEPS=25` |
| every 1.25 s, with skipping | `REPLAN_ON=index_above REPLAN_THRESHOLD=0.01 REPLAN_STEPS=25`: run the full 2.5 s plan when the critical index is ≤ 0.01 |

```bash
export SAFE_DETECTOR=$FA/analysis_lstm/safe_detector.pt
export BASE_SEED=30000 EPISODES_PER_SHARD=10 RECORD_FEATURES=0 THREADS_PER_PROC=6 REPLAN_STEPS=25

CHECKPOINT=$CHECKPOINT COLLECT_DIR=$FA/replan/fixed25 PORT_BASE=5900 REPLAN_ON=always \
  failure_analysis/scripts/collect_rollouts.sh &
CHECKPOINT=$CHECKPOINT COLLECT_DIR=$FA/replan/skip PORT_BASE=6000 REPLAN_ON=index_above REPLAN_THRESHOLD=0.01 \
  failure_analysis/scripts/collect_rollouts.sh &
wait

python3 -I failure_analysis/scripts/compare_replan.py $FA/replan --arms fixed25 skip baseline \
  --out-name skip_summary --title "Skip plans while the critical index is low"
```

**Result (checkpoint 254000, 70 seeds per setup): skipping works, but there is
nothing to save.**

| setup | opened | 95% CI | plans per minute | GPU s per minute: image prep | GPU s per minute: plans |
| --- | --- | --- | --- | --- | --- |
| every 2.5 s (today) | 19 (27.1%) | 18.1–38.5% | 24 | 13.9 | 6.5 |
| every 1.25 s | 20 (28.6%) | 19.3–40.1% | 48 | 10.4 | 10.9 |
| every 1.25 s, with skipping | 25 (35.7%) | 25.5–47.4% | 32 | 10.3 | 7.9 |

- Skipping removed 65% of the mid-window plans: a third fewer plans than
  "every 1.25 s", with no loss in success.
- But planning every 1.25 s is no better than every 2.5 s (p = 1.0), and every
  2.5 s already makes the fewest plans. Keep today's setup.
- The skipping setup scored highest, but the gap can be luck (p = 0.47 vs every 1.25 s).
- Most policy GPU time is **image prep, not planning**. The server runs the
  preprocessor on all 20 steps per second, even when it only pops a cached
  action. Running it only before a new plan would save more than any skipping.
  (Measured on shared GPUs, split by the median step time, so treat it as rough.)

## Caveats

- The grid is selected on the same out-of-fold scores it reports, so the
  AUROC in `summary.md` is optimistic. The **location** of the critical window
  and phase is what the analysis is for.
- After ~50 s, successful rollouts begin to terminate. AUROC(t) keeps their
  last score, so late-episode separability partly reflects which rollouts are still running.
- Rollouts are reproducible from the seed only for the **first episode of each
  sim process**. Later episodes already differ at step 0 between runs with the
  same seed, so some state carries over across `env.reset`. Paired arms therefore
  share the cabinet pose but not the rollout. Do not split them by the
  intervention arm's own alarms: alarms predict failure, so that biases against the arm.
- The sim has no latch, so the door can open without the lever being turned.
  `turn_lever` measures what the policy does to the lever, not a gate on opening.
