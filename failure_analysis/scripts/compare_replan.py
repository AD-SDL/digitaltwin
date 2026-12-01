"""Compare reactive-replanning arms against a baseline on the same seeds.

Each arm is a collect_rollouts.sh output dir (shard_*/episodes.jsonl), run with
SAFE_DETECTOR set so every grid inference carries safe_* fields:

  baseline  no intervention (the detector only logs)
  alarm     REPLAN_ON=alarm:  replan every REPLAN_STEPS after a SAFE alarm
  random    REPLAN_ON=random: same, after a coin flip at a matched rate (control)

All arms use the same seeds and the policy server seeds flow-matching noise per
episode, so an arm's episode is the baseline episode until its first trigger.
Episodes are paired by seed.

Writes <replan_dir>/summary.md and summary.json (read by make_report_html.py).

Usage (stdlib only):
  python3 -I failure_analysis/scripts/compare_replan.py <replan_dir> [--arms baseline alarm [random]]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics as st
from pathlib import Path

DT = 0.05  # 20 Hz control


def wilson(s, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = s / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def group_of(e):
    if e["success"]:
        return "success"
    return "stalled" if e["max_door_angle_deg"] >= 20 else "never"


def load_arm(d: Path) -> dict[int, dict]:
    eps = {}
    for f in sorted(glob.glob(str(d / "shard_*" / "episodes.jsonl"))):
        for line in open(f):
            e = json.loads(line)
            eps[e["seed"]] = e  # a resumed shard (shard_N_rK) never repeats a seed
    return eps


def triggers(e) -> list[float]:
    """Times (s) of grid inferences that started a reactive window."""
    t = e["replan_trace"]
    return [s * DT for s, g, r in zip(t["step"], t.get("on_grid", []), t.get("reactive", [])) if g and r]


def alarms(e) -> list[float]:
    t = e["replan_trace"]
    return [s * DT for s, a in zip(t["step"], t.get("safe_alarm", [])) if a]


def n_infer(e) -> tuple[int, int]:
    t = e["replan_trace"]
    grid = sum(1 for g in t.get("on_grid", [True] * len(t["step"])) if g)
    return grid, len(t["step"]) - grid


def auroc(pos, neg):
    """P(score_pos > score_neg), ties count half."""
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def online_detection(eps: dict[int, dict]) -> dict:
    """How well the online detector separates outcomes on these (unseen) seeds:
    AUROC(failure vs success) of the last grid score at or before t, and how
    often it alarms before 35 s."""
    out = {}
    for t in (20, 30):
        fail, succ = [], []
        for e in eps.values():
            tr = e["replan_trace"]
            v = [x for st, x in zip(tr["step"], tr.get("safe_score", [])) if x is not None and st * DT <= t]
            if v:
                (succ if e["success"] else fail).append(v[-1])
        out[f"auroc_{t}s"] = auroc(fail, succ)
    early = [bool(alarms(e)) and alarms(e)[0] < 35 for e in eps.values()]
    sr = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
    out["alarm_before_35s"] = sum(early)
    out["sr_if_alarm_before_35s"] = sr([e["success"] for e, a in zip(eps.values(), early) if a])
    out["sr_if_no_alarm_before_35s"] = sr([e["success"] for e, a in zip(eps.values(), early) if not a])
    return out


def replays_baseline(b, a, tol=1e-4) -> bool:
    tb, ta = b["replan_trace"], a["replan_trace"]
    t_end = (triggers(a) or [float("inf")])[0] / DT
    sb = {s: v for s, v in zip(tb["step"], tb.get("safe_score", [])) if v is not None}
    sa = {s: v for s, v in zip(ta["step"], ta.get("safe_score", [])) if v is not None}
    common = [s for s in sb if s in sa and s <= t_end]
    return bool(common) and all(abs(sb[s] - sa[s]) < tol for s in common)


def gpu_split(v: list[dict]) -> dict:
    sim = sum(e["sim_s"] for e in v)
    tot = per_step = 0.0
    for e in v:
        g, n = e["latency"]["gpu_ms"], e["latency"]["n_replans"]
        if g["n"]:
            t = g["mean"] * g["n"]
            tot += t
            per_step += min(t, g["p50"] * (g["n"] - n))
    return {"per_step_gpu_s_per_sim_min": 60 * per_step / 1e3 / sim if sim else 0.0,
            "inference_gpu_s_per_sim_min": 60 * (tot - per_step) / 1e3 / sim if sim else 0.0}


def arm_stats(eps: dict[int, dict]) -> dict:
    v = list(eps.values())
    n = len(v)
    s = sum(e["success"] for e in v)
    lo, hi = wilson(s, n)
    trig = [triggers(e) for e in v]
    grid_extra = [n_infer(e) for e in v]
    n_grid = sum(g for g, _ in grid_extra)
    succ_t = [e["success_sim_s"] for e in v if e["success"]]
    groups = {g: sum(group_of(e) == g for e in v) for g in ("success", "stalled", "never")}
    return {
        "n": n, "n_success": s, "sr": s / n if n else float("nan"), "sr_ci": [lo, hi],
        "groups": groups,
        "episodes_triggered": sum(1 for t in trig if t),
        "triggers_per_grid_inference": sum(map(len, trig)) / n_grid if n_grid else 0.0,
        "alarms_per_grid_inference": sum(len(alarms(e)) for e in v) / n_grid if n_grid else 0.0,
        "extra_inferences_per_episode": st.mean(x for _, x in grid_extra) if n else 0.0,
        "inferences_per_episode": st.mean(g + x for g, x in grid_extra) if n else 0.0,
        # Compute, normalized per simulated minute (successes end early, so
        # per-episode counts would favor the arm that succeeds more).
        "inferences_per_sim_min": 60 * sum(g + x for g, x in grid_extra) / sum(e["sim_s"] for e in v) if n else 0.0,
        "policy_gpu_s_per_sim_min": 60 * sum(e["latency"]["gpu_ms"]["mean"] * e["latency"]["gpu_ms"]["n"] / 1e3
                                             for e in v if e["latency"]["gpu_ms"]["n"]) / sum(e["sim_s"] for e in v) if n else 0.0,
        # Split of policy GPU time: steps that only pop a cached action (estimated
        # as the median step time, since ~96% of steps are cached) vs chunk inferences.
        **gpu_split(v),
        "median_first_trigger_s": st.median(t[0] for t in trig if t) if any(trig) else None,
        "median_success_s": st.median(succ_t) if succ_t else None,
        "median_max_door_deg": st.median(e["max_door_angle_deg"] for e in v) if n else None,
    }


def paired(base: dict[int, dict], arm: dict[int, dict], arm_name: str) -> dict:
    seeds = sorted(set(base) & set(arm))
    both = sum(base[s]["success"] and arm[s]["success"] for s in seeds)
    only_arm = sum(arm[s]["success"] and not base[s]["success"] for s in seeds)
    only_base = sum(base[s]["success"] and not arm[s]["success"] for s in seeds)
    # Replay check: does the arm episode reproduce the baseline (same grid SAFE
    # scores) up to its first trigger? Only then is the pair "same rollout until
    # the intervention"; otherwise it is matched on cabinet pose only.
    replay = [s for s in seeds if replays_baseline(base[s], arm[s])]
    out = {
        "arm": arm_name, "n_pairs": len(seeds), "both_success": both,
        "only_arm_success": only_arm, "only_baseline_success": only_base,
        "delta_sr": (only_arm - only_base) / len(seeds) if seeds else float("nan"),
        "mcnemar_p": mcnemar_exact(only_arm, only_base),
        "replays_baseline_until_trigger": len(replay),
        # The only pairs where "same rollout, with vs without the intervention"
        # holds exactly. Subgroups split on the arm's own trigger are NOT shown:
        # rollouts are not reproducible past a process's first episode, and
        # alarms predict failure, so conditioning on them biases against the arm.
        "replay_pairs": [{
            "seed": s, "first_trigger_s": (triggers(arm[s]) or [None])[0],
            "baseline": group_of(base[s]), "baseline_max_door_deg": round(base[s]["max_door_angle_deg"], 1),
            "arm": group_of(arm[s]), "arm_max_door_deg": round(arm[s]["max_door_angle_deg"], 1),
        } for s in replay],
    }
    # Exploratory (hypothesis from the first half of the run): does replanning
    # turn "never pulled" attempts into pulls? Sign test over all pairs.
    to_pull = sum(group_of(base[s]) == "never" and group_of(arm[s]) != "never" for s in seeds)
    to_never = sum(group_of(base[s]) != "never" and group_of(arm[s]) == "never" for s in seeds)
    out["never_pulled"] = {"baseline": sum(group_of(base[s]) == "never" for s in seeds),
                           "arm": sum(group_of(arm[s]) == "never" for s in seeds),
                           "never_to_pulled": to_pull, "pulled_to_never": to_never,
                           "sign_test_p": mcnemar_exact(to_pull, to_never)}
    return out


def fmt_pct(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("replan_dir")
    p.add_argument("--out-name", default="summary", help="Writes <replan_dir>/<out-name>.{md,json}.")
    p.add_argument("--title", default="Reactive replanning on SAFE alarm")
    p.add_argument("--arms", nargs="+", default=["baseline", "alarm"],
                   help="First arm is the baseline. Add \"random\" for the matched random-trigger control.")
    args = p.parse_args()
    root = Path(args.replan_dir).expanduser()

    data = {a: load_arm(root / a) for a in args.arms if (root / a).is_dir()}
    base_name = args.arms[0]
    if base_name not in data:
        raise SystemExit(f"no baseline arm dir {root / base_name}")
    # Compare on the seeds every arm finished, so arms are like for like.
    common = set.intersection(*(set(v) for v in data.values()))
    data = {a: {s: e for s, e in v.items() if s in common} for a, v in data.items()}

    srv = {}
    for a in data:
        m = next(iter(sorted((root / a).glob("shard_*/manifest.json"))), None)
        srv[a] = json.loads(m.read_text()).get("server", {}) if m else {}

    summary = {
        "arms": {a: arm_stats(v) for a, v in data.items()},
        "paired": {a: paired(data[base_name], data[a], a) for a in data if a != base_name},
        "online_detection_baseline": online_detection(data[base_name]),
        "n_common_seeds": len(common),
        "baseline": base_name,
        "server": srv,
    }
    (root / f"{args.out_name}.json").write_text(json.dumps(summary, indent=1))

    A, P = summary["arms"], summary["paired"]
    md = [f"# {args.title}", "",
          f"Paired by seed: {len(common)} seeds finished in every arm ({', '.join(data)}).", "",
          "| arm | success | 95% CI | opened / got stuck / never pulled | episodes triggered | triggers per grid inference | extra inferences per episode | inferences per sim min | policy GPU s per sim min | median success time |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a, s in A.items():
        g = s["groups"]
        t_succ = "-" if s["median_success_s"] is None else f"{s['median_success_s']:.1f} s"
        md.append(f"| {a} | {s['n_success']}/{s['n']} = {fmt_pct(s['sr'])} | {fmt_pct(s['sr_ci'][0])}-{fmt_pct(s['sr_ci'][1])} "
                  f"| {g['success']} / {g['stalled']} / {g['never']} | {s['episodes_triggered']} "
                  f"| {s['triggers_per_grid_inference']:.3f} | {s['extra_inferences_per_episode']:.1f} "
                  f"| {s['inferences_per_sim_min']:.1f} | {s['policy_gpu_s_per_sim_min']:.2f} | {t_succ} |")
    od = summary["online_detection_baseline"]
    md += ["", f"Baseline alarm rate (logged, not acted on): {A[base_name]['alarms_per_grid_inference']:.3f} per grid inference.",
           f"Online detector on these unseen seeds (baseline arm): AUROC {od['auroc_20s']:.3f} at 20 s, {od['auroc_30s']:.3f} at 30 s; "
           f"alarm before 35 s in {od['alarm_before_35s']}/{A[base_name]['n']} episodes "
           f"(success {fmt_pct(od['sr_if_alarm_before_35s'])} with vs {fmt_pct(od['sr_if_no_alarm_before_35s'])} without).", "",
           "## Paired against baseline", "",
           "| arm | pairs | both succeed | only arm succeeds | only baseline succeeds | change in success | McNemar p | pairs replaying baseline until first trigger |",
           "|---|---|---|---|---|---|---|---|"]
    for a, q in P.items():
        md.append(f"| {a} | {q['n_pairs']} | {q['both_success']} | {q['only_arm_success']} | {q['only_baseline_success']} "
                  f"| {100 * q['delta_sr']:+.1f} pts | {q['mcnemar_p']:.3f} | {q['replays_baseline_until_trigger']}/{q['n_pairs']} |")
    md += ["", "Rollouts reproduce from the seed only for the first episode of each sim process, so most pairs",
           "share the cabinet pose but not the rollout. Splitting by the arm's own trigger would condition on",
           "an outcome-correlated event (alarms predict failure), so no such subgroup is reported."]
    md += ["", "## Never-pulled attempts (exploratory)", "",
           "| arm | never pulled: baseline -> arm | never -> pulled | pulled -> never | sign test p |", "|---|---|---|---|---|"]
    for a, q in P.items():
        v = q["never_pulled"]
        md.append(f"| {a} | {v['baseline']} -> {v['arm']} | {v['never_to_pulled']} | {v['pulled_to_never']} | {v['sign_test_p']:.3f} |")
    md += ["", "## Pairs that replay the baseline exactly until the first trigger", "",
           "| arm | seed | first trigger | baseline | arm |", "|---|---|---|---|---|"]
    for a, q in P.items():
        for r in q["replay_pairs"]:
            t = "-" if r["first_trigger_s"] is None else f"{r['first_trigger_s']:.1f} s"
            md.append(f"| {a} | {r['seed']} | {t} | {r['baseline']} ({r['baseline_max_door_deg']:.0f} deg) "
                      f"| {r['arm']} ({r['arm_max_door_deg']:.0f} deg) |")
    (root / f"{args.out_name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
