# Failure analysis (SAFE)

Trains a [SAFE](https://github.com/vla-safe/SAFE) failure detector on pi05's
action-expert features from cabinet rollouts. It computes a per-inference
**critical index** to locate where the door task is decided.

Walkthrough: [`docs/08_failure_analysis_safe.md`](../docs/08_failure_analysis_safe.md).

| File | Venv | Role |
| --- | --- | --- |
| `scripts/collect_rollouts.sh` | bash | One `run_eval.sh` shard per GPU with `RECORD_FEATURES=1`. |
| `scripts/to_safe_format.py` | SAFE (numpy) | Shards → SAFE pi0 layout (`env_records/`, `policy_records/`). |
| `scripts/critical_index.py` | SAFE | K-fold SAFE training, critical index, phase analysis, plots, detector export. |
| `scripts/train_safe.sh` | SAFE | SAFE's stock `failure_prob.train` sweep (wandb metrics). |
| `scripts/compare_replan.py` | stdlib | Compare replanning setups against a baseline, paired by seed (doc 8, steps 5 and 6). |
| `scripts/make_report_html.py` | stdlib | Non-technical HTML report in `report/` (includes the replan result if `artifacts/<run>/replan/summary.json` exists). |
| `artifacts/<run>/` | — | `collect/`, `safe_data/`, `analysis/` (git-ignored). |

Feature capture and online scoring live in
[`evaluation/scripts/policy_server.py`](../evaluation/scripts/policy_server.py)
(`--record-features`, `--safe-detector`, `--replan-on`).
