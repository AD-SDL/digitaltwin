"""Train SAFE on cabinet rollouts and locate where the task is decided.

Runs in the SAFE venv (needs ``failure_prob`` importable). Uses SAFE's own
config, loader (dataset=pizero), models and training loop; adds K-fold
out-of-fold scoring so *every* rollout gets an unbiased per-inference failure
score, then turns those scores into a per-inference **critical index**.

Definitions (k = chunk-inference index, one every n_action_steps control steps):

  score s_k        SAFE failure score after inference k (higher = more likely to fail).
  critical index   c_k = s_k - s_{k-1}: how much failure evidence inference k added.
                   For the cumulative MLP (model=indep, cumsum) c_k is exactly the
                   per-inference MLP output. s_{-1} = 0 for cumulative models, and
                   the across-rollout median of s_0 otherwise.
  critical step    argmax_k c_k of a rollout: its single most failure-indicative inference.
  onset step       first k with c_k above the 95th percentile of c over all successful
                   rollouts: where a rollout first starts to look like a failure.
  AUROC(t)         how well s at time t separates failures from successes
                   (rollouts that already succeeded keep their last score).
  critical window  the 5 s window where AUROC(t) rises fastest, i.e. where outcomes
                   become distinguishable.

Task phases are derived from cabinet progress at each inference (max-so-far):
  reach        lever < 15 deg, door < 5 deg
  turn_lever   lever >= 15 deg, door < 5 deg
  pull         5 <= door < 80 deg, door gained >= 2 deg over the last 10 s
  stall        5 <= door < 80 deg, door gained <  2 deg over the last 10 s
  open         door >= 80 deg

Outputs in --out-dir: per_inference.csv, per_rollout.csv, auroc_over_time.csv,
phase_summary.csv, grid.csv, *.png, summary.md, and safe_detector.pt (+ .json)
for online scoring in evaluation/scripts/policy_server.py --safe-detector.

Usage:
  <safe_root>/.venv/bin/python failure_analysis/scripts/critical_index.py \
      --data-dir <safe_data_dir> --out-dir <analysis_dir> [--model indep|lstm]
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
from pathlib import Path

import natsort
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

PHASES = ["reach", "turn_lever", "pull", "stall", "open"]
LEVER_ENGAGED_DEG, DOOR_MOVING_DEG, DOOR_OPEN_DEG = 15.0, 5.0, 80.0
STALL_WINDOW_S, STALL_GAIN_DEG = 10.0, 2.0
# Reference palette slots 1 and 2 (dataviz skill, references/palette.md).
COLOR = {"success": "#2a78d6", "failure": "#eb6834"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# --------------------------------------------------------------------------- SAFE glue
def make_cfg(data_dir: str, model: str, overrides: list[str]):
    from hydra import compose, initialize_config_module
    from failure_prob.conf import process_cfg

    with initialize_config_module(config_module="failure_prob.conf", version_base=None):
        cfg = compose(config_name="config", overrides=[
            "dataset=pizero", f"dataset.data_path={data_dir}", f"model={model}",
            "train.exp_suffix=critical_index", *overrides,
        ])
    return process_cfg(cfg)


def load(cfg):
    from failure_prob.data import load_rollouts
    from failure_prob.data.utils import normalize_rollouts_hidden_states

    rollouts = load_rollouts(cfg)
    norm = None
    if cfg.dataset.normalize_hidden_states:
        allh = torch.cat([r.hidden_states for r in rollouts])
        norm = {"mean": allh.mean(0), "std": allh.std(0)}
        rollouts = normalize_rollouts_hidden_states(rollouts)
    env = {}
    for p in natsort.natsorted(glob.glob(str(Path(cfg.dataset.data_path) / "env_records" / "*.pkl"))):
        rec = pickle.load(open(p, "rb"))
        env[rec["episode_idx"]] = rec
    return rollouts, env, norm


def train_model(cfg, train_rollouts, seed: int):
    from torch.utils.data import DataLoader
    from failure_prob.data.utils import RolloutDataset
    from failure_prob.model import get_model
    from failure_prob.utils.random import seed_everything

    seed_everything(seed)
    ds = RolloutDataset(cfg, train_rollouts, device="cuda")
    dl = DataLoader(ds, batch_size=cfg.model.batch_size, shuffle=True, num_workers=0)
    model = get_model(cfg, train_rollouts[0].hidden_states.shape[-1]).to("cuda")
    opt, sched = model.get_optimizer()
    for _ in range(cfg.model.n_epochs):
        model.train()
        model.train_epoch(opt, dl)
        if sched is not None:
            sched.step()
    return model.eval()


@torch.no_grad()
def score(model, rollouts) -> list[np.ndarray]:
    from failure_prob.data.utils import pad_rollout_batch

    feats, masks, labels, _ = pad_rollout_batch(rollouts, "cuda")
    s = model({"features": feats, "valid_masks": masks, "success_labels": labels}).squeeze(-1).cpu().numpy()
    return [s[i, : len(r.hidden_states)] for i, r in enumerate(rollouts)]


def oof_scores(cfg, rollouts, folds: int, seeds: list[int]) -> list[np.ndarray]:
    """Out-of-fold scores, averaged over seeds (each seed = a different fold split)."""
    y = np.array([r.episode_success for r in rollouts])
    acc = [np.zeros(len(r.hidden_states)) for r in rollouts]
    for seed in seeds:
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(y, y):
            model = train_model(cfg, [rollouts[i] for i in tr], seed)
            for i, s in zip(te, score(model, [rollouts[i] for i in te])):
                acc[i] += s / len(seeds)
    return acc


def auroc(fail_scores, succ_scores) -> float:
    if len(fail_scores) == 0 or len(succ_scores) == 0:
        return float("nan")
    y = np.r_[np.ones(len(fail_scores)), np.zeros(len(succ_scores))]
    return float(roc_auc_score(y, np.r_[fail_scores, succ_scores]))


def auroc_at_min_len(rollouts, scores) -> float:
    """SAFE's tq1.0 metric: score at the shortest rollout's last inference."""
    k = min(len(s) for s in scores) - 1
    f = [s[k] for s, r in zip(scores, rollouts) if not r.episode_success]
    g = [s[k] for s, r in zip(scores, rollouts) if r.episode_success]
    return auroc(f, g)


# --------------------------------------------------------------------------- analysis
def phases_for(env_rec, n: int) -> list[str]:
    hz, steps = env_rec["control_hz"], env_rec["infer_step"][:n]
    door = np.maximum.accumulate(env_rec["infer_door_deg"][:n])
    lever = np.maximum.accumulate(env_rec["infer_lever_deg"][:n])
    out = []
    for k in range(n):
        if door[k] >= DOOR_OPEN_DEG:
            out.append("open")
        elif door[k] >= DOOR_MOVING_DEG:
            t0 = steps[k] / hz - STALL_WINDOW_S
            j = np.searchsorted(steps / hz, t0)  # first inference inside the window
            gained = door[k] - (door[j - 1] if j > 0 else 0.0)
            out.append("pull" if (t0 < 0 or gained >= STALL_GAIN_DEG) else "stall")
        elif lever[k] >= LEVER_ENGAGED_DEG:
            out.append("turn_lever")
        else:
            out.append("reach")
    return out


def build_tables(rollouts, env, scores, cumulative: bool):
    s0_ref = 0.0 if cumulative else float(np.median([s[0] for s in scores]))
    deltas = [np.diff(np.r_[s0_ref, s]) for s in scores]
    onset_thr = float(np.quantile(np.concatenate([d for d, r in zip(deltas, rollouts) if r.episode_success]), 0.95))
    rows, per_roll = [], []
    for r, s, delta in zip(rollouts, scores, deltas):
        e = env[r.episode_idx]
        n = len(s)
        above = np.flatnonzero(delta > onset_thr)
        k_on = int(above[0]) if len(above) else -1
        t = e["infer_step"][:n] / e["control_hz"]
        ph = phases_for(e, n)
        k_star = int(np.argmax(delta))
        outcome = "success" if r.episode_success else "failure"
        for k in range(n):
            rows.append({
                "episode_idx": r.episode_idx, "outcome": outcome, "k": k, "ctrl_step": int(e["infer_step"][k]),
                "time_s": float(t[k]), "door_deg": float(e["infer_door_deg"][k]),
                "lever_deg": float(e["infer_lever_deg"][k]), "phase": ph[k],
                "score": float(s[k]), "critical_index": float(delta[k]), "is_critical_step": k == k_star,
            })
        per_roll.append({
            "episode_idx": r.episode_idx, **e["source"], "outcome": outcome, "n_infer": n,
            "max_door_deg": e["max_door_angle_deg"], "max_lever_deg": e["max_lever_angle_deg"],
            "final_phase": ph[-1], "final_score": float(s[-1]),
            "critical_k": k_star, "critical_time_s": float(t[k_star]), "critical_phase": ph[k_star],
            "critical_value": float(delta[k_star]),
            "critical_door_deg": float(e["infer_door_deg"][k_star]),
            "critical_lever_deg": float(e["infer_lever_deg"][k_star]),
            "onset_k": k_on,
            "onset_time_s": float(t[k_on]) if k_on >= 0 else np.nan,
            "onset_phase": ph[k_on] if k_on >= 0 else "none",
            "onset_door_deg": float(e["infer_door_deg"][k_on]) if k_on >= 0 else np.nan,
            "onset_lever_deg": float(e["infer_lever_deg"][k_on]) if k_on >= 0 else np.nan,
        })
    return pd.DataFrame(rows), pd.DataFrame(per_roll), onset_thr


def auroc_over_time(df: pd.DataFrame) -> pd.DataFrame:
    """AUROC of s_k (succeeded rollouts carry their last score) and of c_k (active rollouts only)."""
    K = df.k.max() + 1
    piv = df.pivot(index="episode_idx", columns="k", values="score").ffill(axis=1)
    outcome = df.groupby("episode_idx").outcome.first().reindex(piv.index)
    fail = (outcome == "failure").values
    dt = df.groupby("k").time_s.median()
    out = []
    for k in range(K):
        col = piv[k].values
        act = df[df.k == k]
        out.append({
            "k": k, "time_s": float(dt.get(k, np.nan)),
            "auroc_score": auroc(col[fail], col[~fail]),
            "auroc_critical_index": auroc(act[act.outcome == "failure"].critical_index.values,
                                          act[act.outcome == "success"].critical_index.values),
            "n_active_success": int((act.outcome == "success").sum()),
            "n_active_failure": int((act.outcome == "failure").sum()),
        })
    return pd.DataFrame(out)


def critical_window(at: pd.DataFrame, width_s: float = 5.0) -> dict:
    a = at.dropna(subset=["auroc_score"]).reset_index(drop=True)
    step_s = float(np.median(np.diff(a.time_s))) if len(a) > 1 else width_s
    w = max(1, int(round(width_s / step_s)))
    rise = a.auroc_score.diff(w)
    j = int(rise.idxmax()) if rise.notna().any() else 0
    first_75 = a[a.auroc_score >= 0.75].time_s
    return {
        "start_s": float(a.time_s[max(0, j - w)]), "end_s": float(a.time_s[j]),
        "auroc_before": float(a.auroc_score[max(0, j - w)]), "auroc_after": float(a.auroc_score[j]),
        "first_time_auroc_ge_0.75_s": float(first_75.iloc[0]) if len(first_75) else None,
    }


def phase_summary(df: pd.DataFrame, per_roll: pd.DataFrame) -> pd.DataFrame:
    fails = per_roll[per_roll.outcome == "failure"]
    out = []
    for ph in PHASES:
        sub = df[df.phase == ph]
        m = sub.groupby(["episode_idx", "outcome"]).critical_index.mean().reset_index()
        f, g = m[m.outcome == "failure"].critical_index, m[m.outcome == "success"].critical_index
        n_inf = sub.groupby(["episode_idx", "outcome"]).size().reset_index(name="n")
        out.append({
            "phase": ph,
            "rollouts_reaching_success": len(g), "rollouts_reaching_failure": len(f),
            "mean_critical_index_success": float(g.mean()) if len(g) else np.nan,
            "mean_critical_index_failure": float(f.mean()) if len(f) else np.nan,
            "auroc_phase_mean_critical_index": auroc(f.values, g.values),
            "share_of_failure_onsets": float((fails.onset_phase == ph).mean()) if len(fails) else np.nan,
            "share_of_failure_critical_steps": float((fails.critical_phase == ph).mean()) if len(fails) else np.nan,
            "share_of_failures_ending_here": float((fails.final_phase == ph).mean()) if len(fails) else np.nan,
            "median_time_in_phase_s_success": float(n_inf[n_inf.outcome == "success"].n.median() * df.time_s.diff().median())
                if (n_inf.outcome == "success").any() else np.nan,
            "median_time_in_phase_s_failure": float(n_inf[n_inf.outcome == "failure"].n.median() * df.time_s.diff().median())
                if (n_inf.outcome == "failure").any() else np.nan,
        })
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- plots
def _style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)


def plots(df, at, per_roll, ps, win, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1) score and separability over time
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for oc in ("success", "failure"):
        g = df[df.outcome == oc].groupby("k")
        t, med = g.time_s.median(), g.score.median()
        q1, q3 = g.score.quantile(0.25), g.score.quantile(0.75)
        a1.fill_between(t, q1, q3, color=COLOR[oc], alpha=0.18, linewidth=0)
        a1.plot(t, med, color=COLOR[oc], linewidth=2, label=f"{oc} (median, IQR)")
        a1.annotate(oc, (t.iloc[-1], med.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    color=INK2, fontsize=9, va="center")
    a1.set_ylabel("SAFE failure score", color=INK)
    a1.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in (a1, a2):
        ax.axvspan(win["start_s"], win["end_s"], color="#d9d8d3", alpha=0.6, linewidth=0)
        _style(ax)
    a2.plot(at.time_s, at.auroc_score, color=INK, linewidth=2, label="score so far (cumulative evidence)")
    a2.plot(at.time_s, at.auroc_critical_index, color=INK2, linewidth=2, linestyle="--",
            label="critical index at this inference")
    a2.axhline(0.5, color=INK2, linewidth=0.8, linestyle=":")
    a2.set_ylim(0.3, 1.0)
    a2.set_ylabel("AUROC, failure vs success", color=INK)
    a2.set_xlabel("time in episode (s)", color=INK)
    a2.legend(frameon=False, fontsize=9, loc="lower right")
    a2.annotate(f"critical window\n{win['start_s']:.0f}-{win['end_s']:.0f} s",
                ((win["start_s"] + win["end_s"]) / 2, 0.32), ha="center", va="bottom", fontsize=9, color=INK2)
    fig.suptitle("When do failures become predictable?", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "score_over_time.png", dpi=150)
    plt.close(fig)

    # 2) criticality by task phase
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(11, 4))
    x, w = np.arange(len(PHASES)), 0.38
    for i, oc in enumerate(("success", "failure")):
        vals = ps[f"mean_critical_index_{oc}"].values
        b1.bar(x + (i - 0.5) * w, vals, width=w - 0.02, color=COLOR[oc], label=oc)
    b1.axhline(0, color=INK2, linewidth=0.8)
    b1.set_xticks(x, PHASES)
    b1.set_ylabel("mean critical index per inference", color=INK)
    b1.set_title("Failure evidence added per inference, by phase", loc="left", fontsize=10, color=INK)
    b1.legend(frameon=False, fontsize=9)
    share = ps.share_of_failure_onsets.fillna(0).values
    b2.bar(x, share, width=0.6, color=COLOR["failure"])
    for xi, v in zip(x, share):
        b2.annotate(f"{100 * v:.0f}%", (xi, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=9, color=INK2)
    b2.set_xticks(x, PHASES)
    b2.set_ylabel("share of failed rollouts", color=INK)
    b2.set_title("Phase where each failure first looked like one (onset)", loc="left", fontsize=10, color=INK)
    for ax in (b1, b2):
        _style(ax)
    fig.tight_layout()
    fig.savefig(out / "criticality_by_phase.png", dpi=150)
    plt.close(fig)

    # 3) criticality vs door progress (task coordinates instead of time)
    bins = np.array([0, 2, 5, 15, 30, 45, 60, 70, 80, 120])
    lab = [f"{a}-{b}" for a, b in zip(bins[:-1], bins[1:])]
    d = df.assign(door_bin=pd.cut(df.door_deg, bins, labels=lab, right=False))
    fig, ax = plt.subplots(figsize=(9, 4))
    for oc in ("success", "failure"):
        m = d[d.outcome == oc].groupby("door_bin", observed=False).critical_index.mean()
        ax.plot(range(len(lab)), m.values, color=COLOR[oc], linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=oc)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(range(len(lab)), lab)
    ax.set_xlabel("door angle when the policy replanned (deg)", color=INK)
    ax.set_ylabel("mean critical index", color=INK)
    ax.set_title("Where in the door swing failure evidence accumulates", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "criticality_vs_door_angle.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- export
def export_detector(cfg, model, norm, out: Path, extra: dict):
    """TorchScript the final detector + a JSON sidecar describing its input reduction."""

    class Wrapped(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):  # (1, T, D) -> (1, T)
            return self.m({"features": x}).squeeze(-1)

    # Trace on CPU, where the policy server runs it: tracing on CUDA bakes the
    # LSTM's zero initial state in as a cuda:0 constant, which then fails on CPU input.
    w = Wrapped(model).eval().cpu()
    D = model.input_dim
    ex = torch.randn(1, 7, D)
    traced = torch.jit.trace(w, ex, check_trace=False)
    chk = torch.randn(1, 23, D)
    assert torch.allclose(traced(chk), w(chk), atol=1e-5), "traced detector disagrees with eager at a new length"
    traced.save(str(out / "safe_detector.pt"))
    meta = {
        "feat_name": cfg.dataset.feat_name,
        "horizon_idx_rel": cfg.dataset.horizon_idx_rel,
        "diff_idx_rel": cfg.dataset.diff_idx_rel,
        "input_dim": D,
        "cumulative": bool(cfg.model.cumsum),
        "model": cfg.model.name, "lr": cfg.model.lr, "lambda_reg": cfg.model.lambda_reg,
        "norm_mean": norm["mean"].tolist() if norm else None,
        "norm_std": norm["std"].tolist() if norm else None,
        **extra,
    }
    (out / "safe_detector.json").write_text(json.dumps(meta))


def md_table(d: pd.DataFrame) -> str:
    rows = [list(map(str, d.columns))] + [[str(v) for v in r] for r in d.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
                     + ["| " + " | ".join(r) + " |" for r in rows[1:]])


# --------------------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Output of to_safe_format.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="indep", choices=["indep", "lstm"],
                   help="indep = SAFE-MLP (cumulative), lstm = SAFE-LSTM")
    p.add_argument("--lr", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3])
    p.add_argument("--lambda-reg", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL",
                   help="Extra SAFE hydra overrides, e.g. dataset.horizon_idx_rel=0.0 model.n_epochs=500")
    args = p.parse_args()

    import wandb
    wandb.init(mode="disabled")  # SAFE's train_epoch calls wandb.log

    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    cfg = make_cfg(str(Path(args.data_dir).expanduser().resolve()), args.model, args.set)
    rollouts, env, norm = load(cfg)
    n_s = sum(r.episode_success for r in rollouts)
    print(f"[critical] {len(rollouts)} rollouts ({n_s} success / {len(rollouts) - n_s} fail), "
          f"feature dim {rollouts[0].hidden_states.shape[-1]}")
    if min(n_s, len(rollouts) - n_s) < args.folds:
        raise SystemExit(f"need >= {args.folds} rollouts of each outcome for {args.folds}-fold CV")

    # Hyperparameter grid, scored by SAFE's own tq1.0 AUROC on out-of-fold scores.
    grid, best = [], None
    for lr in args.lr:
        for reg in args.lambda_reg:
            c = make_cfg(cfg.dataset.data_path, args.model, [*args.set, f"model.lr={lr}", f"model.lambda_reg={reg}"])
            sc = oof_scores(c, rollouts, args.folds, args.seeds)
            a = auroc_at_min_len(rollouts, sc)
            grid.append({"lr": lr, "lambda_reg": reg, "oof_auroc_tq1.0": a})
            print(f"[critical] lr={lr:g} reg={reg:g}: OOF AUROC {a:.3f}", flush=True)
            if best is None or a > best[0]:
                best = (a, c, sc)
    pd.DataFrame(grid).to_csv(out / "grid.csv", index=False)
    best_auc, best_cfg, scores = best

    df, per_roll, onset_thr = build_tables(rollouts, env, scores, bool(best_cfg.model.cumsum))
    at = auroc_over_time(df)
    win = critical_window(at)
    ps = phase_summary(df, per_roll)
    df.to_csv(out / "per_inference.csv", index=False)
    per_roll.to_csv(out / "per_rollout.csv", index=False)
    at.to_csv(out / "auroc_over_time.csv", index=False)
    ps.to_csv(out / "phase_summary.csv", index=False)
    plots(df, at, per_roll, ps, win, out)

    # Final detector on all rollouts, for online use in the policy server.
    final = train_model(best_cfg, rollouts, args.seeds[0])
    s0_ref = 0.0 if best_cfg.model.cumsum else float(np.median([s[0] for s in scores]))
    export_detector(best_cfg, final, norm, out, {"s0_ref": s0_ref, "onset_threshold": onset_thr})

    fails = per_roll[per_roll.outcome == "failure"]
    top = ps.sort_values("auroc_phase_mean_critical_index", ascending=False).iloc[0]
    win_phase = (df[(df.outcome == "failure") & df.time_s.between(win["start_s"], win["end_s"])]
                 .phase.value_counts(normalize=True))
    md = [
        "# SAFE critical-index analysis",
        "",
        f"- Data: `{cfg.dataset.data_path}`: {len(rollouts)} rollouts, {n_s} success / {len(rollouts) - n_s} failure.",
        f"- Detector: SAFE `{args.model}` (lr={best_cfg.model.lr:g}, lambda_reg={best_cfg.model.lambda_reg:g}, "
        f"horizon_idx_rel={best_cfg.dataset.horizon_idx_rel}, diff_idx_rel={best_cfg.dataset.diff_idx_rel}), "
        f"{args.folds}-fold out-of-fold scores averaged over seeds {args.seeds}.",
        f"- Out-of-fold AUROC at the shortest rollout's end (SAFE tq1.0): **{best_auc:.3f}**. "
        "The grid was selected on these same OOF scores, so this number is optimistic.",
        "",
        "## Where the task is decided",
        "",
        f"- **Critical window: {win['start_s']:.0f}-{win['end_s']:.0f} s.** AUROC rises "
        f"{win['auroc_before']:.2f} -> {win['auroc_after']:.2f}. During this window the failed rollouts were in: "
        + ", ".join(f"{k} {100 * v:.0f}%" for k, v in win_phase.items()) + ".",
        f"- AUROC first reaches 0.75 at: {win['first_time_auroc_ge_0.75_s']} s.",
        f"- **Most discriminative phase: `{top.phase}`** (AUROC of per-rollout mean critical index "
        f"{top.auroc_phase_mean_critical_index:.2f}).",
        f"- **Onset** (first inference with critical index > {onset_thr:.3g}, the 95th percentile over successful "
        f"rollouts), phase share among failures: "
        + ", ".join(f"{k} {100 * v:.0f}%" for k, v in fails.onset_phase.value_counts(normalize=True).items())
        + f"; median onset time {fails.onset_time_s.median():.1f} s, "
        f"median door/lever at onset {fails.onset_door_deg.median():.0f} / {fails.onset_lever_deg.median():.0f} deg.",
        f"- Peak (single largest critical index), phase share among failures: "
        + ", ".join(f"{k} {100 * v:.0f}%" for k, v in fails.critical_phase.value_counts(normalize=True).items()) + ".",
        "",
        "## Phase table",
        "",
        md_table(ps.round(3)),
        "",
        "Figures: `score_over_time.png`, `criticality_by_phase.png`, `criticality_vs_door_angle.png`.",
    ]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[8:16]))
    print(f"[critical] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
