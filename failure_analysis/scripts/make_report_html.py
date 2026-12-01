"""Build a self-contained, non-technical HTML report of the SAFE cabinet analysis.

Reads the rollout logs (collect/) and the SAFE-LSTM analysis (analysis_lstm/),
plus the SAFE-MLP grid (analysis/) for the technical appendix, and writes one
HTML file with inline data, CSS and JS (no network access needed to view it).

Usage (stdlib only):
  python3 -I failure_analysis/scripts/make_report_html.py \
      --fa-dir failure_analysis/artifacts/pi05_254000 \
      --out failure_analysis/report/safe_cabinet_pi05_254000.html
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path


def median(xs):
    return st.median(xs) if xs else None


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def auroc(pos, neg):
    """P(score_pos > score_neg), ties count half (Mann-Whitney)."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2  # average 1-based rank
        rank_sum += r * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def wilson(s, n, z=1.96):
    p = s / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def read_csv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def build_data(fa: Path) -> dict:
    eps = [json.loads(l) for f in sorted(glob.glob(str(fa / "collect" / "shard_*" / "episodes.jsonl"))) for l in open(f)]
    manifest = json.loads(next(iter(sorted((fa / "collect").glob("shard_*/manifest.json")))).read_text())
    n = len(eps)
    n_succ = sum(e["success"] for e in eps)
    lo, hi = wilson(n_succ, n)

    def group_of_ep(e):
        if e["success"]:
            return "success"
        return "stalled" if e["max_door_angle_deg"] >= 20 else "never"

    groups = defaultdict(list)
    for e in eps:
        groups[group_of_ep(e)].append(e)

    def lever_t(es):
        return [e["lever_first_step"]["45"] / manifest["control_hz"] for e in es if e["lever_first_step"]["45"] > 0]

    def door_start_t(es):
        out = []
        for e in es:
            tr, hz = e["door_angle_trace_deg"], e.get("door_trace_hz") or 1.0
            k = next((i for i, v in enumerate(tr) if v >= 5), None)
            if k is not None:
                out.append(k / hz)
        return out

    steps = {}
    for g, es in groups.items():
        lt, dt = lever_t(es), door_start_t(es)
        steps[g] = {
            "n": len(es),
            "lever_turned": len(lt), "lever_t": median(lt),
            "door_moved": len(dt), "door_t": median(dt),
            "max_door_median": median([e["max_door_angle_deg"] for e in es]),
            "stuck_t": median([e["max_door_angle_step"] / manifest["control_hz"] for e in es]) if g == "stalled" else None,
            "success_t": median([e["success_step"] / manifest["control_hz"] for e in es]) if g == "success" else None,
        }

    # ---- SAFE-LSTM per-inference results
    la = fa / "analysis_lstm"
    inf = read_csv(la / "per_inference.csv")
    roll = {r["episode_idx"]: r for r in read_csv(la / "per_rollout.csv")}
    grp = {k: ("success" if r["outcome"] == "success" else "stalled" if float(r["max_door_deg"]) >= 20 else "never")
           for k, r in roll.items()}
    by = defaultdict(lambda: defaultdict(list))   # by[k][group] -> list of (score, door)
    per_ep = defaultdict(dict)                    # per_ep[ep][k] = (score, door, time)
    times = {}
    for r in inf:
        k = int(r["k"])
        g = grp[r["episode_idx"]]
        by[k][g].append((float(r["score"]), float(r["door_deg"])))
        per_ep[r["episode_idx"]][k] = (float(r["score"]), float(r["door_deg"]))
        times.setdefault(k, float(r["time_s"]))
    K = max(times) + 1
    dt = times[1] - times[0]
    group_sizes = {g: sum(1 for v in grp.values() if v == g) for g in ("success", "stalled", "never")}

    min_active = 10
    curves = {"door": {}, "warning": {}}
    for g in ("success", "stalled", "never"):
        door_pts, warn_pts = [], []
        for k in range(K):
            vals = by[k][g]
            if len(vals) < min_active:
                break
            sc = [v[0] for v in vals]
            dd = [v[1] for v in vals]
            door_pts.append([round(times[k], 1), round(median(dd), 1), len(vals)])
            warn_pts.append([round(times[k], 1), round(median(sc), 3), round(quantile(sc, .25), 3), round(quantile(sc, .75), 3), len(vals)])
        curves["door"][g] = door_pts
        curves["warning"][g] = warn_pts

    # Tell-apart (AUROC) over time, carrying finished runs' last score forward,
    # only while >= 90% of successful runs are still active (fair comparison).
    def carried(ep, k):
        ks = [j for j in per_ep[ep] if j <= k]
        return per_ep[ep][max(ks)][0]

    succ_eps = [e for e, g in grp.items() if g == "success"]
    tell = {"stalled": [], "never": []}
    door_tell = []
    for k in range(K):
        active_s = sum(1 for e in succ_eps if k in per_ep[e])
        if active_s < 0.9 * len(succ_eps):
            break
        s_sc = [carried(e, k) for e in succ_eps]
        for g in ("stalled", "never"):
            f_sc = [carried(e, k) for e, gg in grp.items() if gg == g]
            tell[g].append([round(times[k], 1), round(auroc(f_sc, s_sc), 3)])
        sd = [per_ep[e][k][1] for e in succ_eps if k in per_ep[e]]
        fd = [per_ep[e][k][1] for e, gg in grp.items() if gg == "stalled" and k in per_ep[e]]
        door_tell.append([round(times[k], 1), round(auroc(sd, fd), 3)])
    fair_until = tell["stalled"][-1][0]

    # pull speed: deg/s over the first 10 s after the door first passes 5 deg
    def pull_speed(g):
        out = []
        for e, gg in grp.items():
            if gg != g:
                continue
            ks = sorted(per_ep[e])
            ts = [times[k] for k in ks]
            door = []
            m = -1e9
            for k in ks:
                m = max(m, per_ep[e][k][1])
                door.append(m)
            start = next((i for i, v in enumerate(door) if v >= 5), None)
            if start is None or ts[start] + 10 > ts[-1]:
                continue
            t1 = ts[start] + 10
            j = next(i for i, t in enumerate(ts) if t >= t1)
            d1 = door[j - 1] + (door[j] - door[j - 1]) * (t1 - ts[j - 1]) / (ts[j] - ts[j - 1]) if ts[j] != t1 else door[j]
            out.append((d1 - door[start]) / 10)
        return median(out), len(out)

    sp_s, n_sp_s = pull_speed("success")
    sp_f, n_sp_f = pull_speed("stalled")

    # ---- example attempts: 2 per group, chosen automatically as the attempts of
    # typical length (middle 50% of the group) whose warning curve is closest to
    # the group's median curve. No hand-picking.
    rows_by_ep = defaultdict(list)
    for r in inf:
        rows_by_ep[r["episode_idx"]].append(r)
    examples = []
    for g in ("success", "stalled", "never"):
        med = {p[0]: p[1] for p in curves["warning"][g]}          # time -> median warning
        eps_g = [e for e, gg in grp.items() if gg == g]
        lens = sorted(len(rows_by_ep[e]) for e in eps_g)
        lo_n, hi_n = quantile(lens, .25), quantile(lens, .75)
        cand = [e for e in eps_g if lo_n <= len(rows_by_ep[e]) <= hi_n]

        def dist(e):
            dd = [abs(float(r["score"]) - med[round(float(r["time_s"]), 1)])
                  for r in rows_by_ep[e] if round(float(r["time_s"]), 1) in med]
            return sum(dd) / len(dd) if dd else 1e9

        for e in sorted(cand, key=lambda e: (dist(e), int(e)))[:2]:
            ro = roll[e]
            rows = sorted(rows_by_ep[e], key=lambda r: int(r["k"]))
            examples.append({
                "group": g, "shard": ro["shard"].replace("shard_", ""), "episode": int(ro["episode"]), "seed": int(ro["seed"]),
                "max_door": round(float(ro["max_door_deg"])), "end_s": round(float(rows[-1]["time_s"]) + dt, 1),
                "pts": [[round(float(r["time_s"]), 1), round(float(r["critical_index"]), 3), round(float(r["score"]), 3),
                         round(float(r["door_deg"]), 1), round(float(r["lever_deg"]), 1), r["phase"]] for r in rows],
            })

    phases = {r["phase"]: r for r in read_csv(la / "phase_summary.csv")}
    # mean critical index over the first 4 decisions (10 s) of the pull, per outcome
    early_pull = {"success": [], "failure": []}
    for e, rows in rows_by_ep.items():
        pull = [r for r in sorted(rows, key=lambda r: int(r["k"])) if r["phase"] == "pull"][:4]
        early_pull[roll[e]["outcome"]] += [float(r["critical_index"]) for r in pull]
    early_pull = {k: sum(v) / len(v) for k, v in early_pull.items()}
    phase_rows = []
    for key, label in (("reach", "Reaching the handle"), ("turn_lever", "Turning the handle"), ("pull", "Pulling the door")):
        a = float(phases[key]["auroc_phase_mean_critical_index"])
        phase_rows.append({"key": key, "label": label, "auroc": round(a, 3),
                           "n_s": int(phases[key]["rollouts_reaching_success"]),
                           "n_f": int(phases[key]["rollouts_reaching_failure"])})

    grid_lstm = read_csv(la / "grid.csv")
    best_lstm = max(grid_lstm, key=lambda r: float(r["oof_auroc_tq1.0"]))
    grid_mlp = read_csv(fa / "analysis" / "grid.csv")
    best_mlp = max(grid_mlp, key=lambda r: float(r["oof_auroc_tq1.0"]))
    det = json.loads((la / "safe_detector.json").read_text())

    fail_rolls = [r for r in roll.values() if r["outcome"] == "failure"]
    onset = [float(r["onset_time_s"]) for r in fail_rolls if r["onset_time_s"] not in ("", "nan")]
    tell_at = lambda g, t: next((v for x, v in tell[g] if abs(x - t) < 1e-6), None)  # noqa: E731

    # Optional: reactive-replanning experiment (failure_analysis/scripts/compare_replan.py).
    rp = fa / "replan" / "summary.json"
    replan = json.loads(rp.read_text()) if rp.is_file() else None
    sp = fa / "replan" / "skip_summary.json"
    skip = json.loads(sp.read_text()) if sp.is_file() else None

    return {
        "replan": replan, "skip": skip,
        "n": n, "n_success": n_succ, "sr": n_succ / n, "sr_ci": [lo, hi],
        "groups": {g: len(v) for g, v in groups.items()},
        "group_sizes_safe": group_sizes,
        "steps": steps,
        "never_no_lever": sum(1 for e in groups["never"] if e["lever_first_step"]["45"] < 0),
        "curves": curves, "tell": tell, "door_tell": door_tell, "fair_until": fair_until,
        "tell_never_20": tell_at("never", 20.0), "tell_never_30": tell_at("never", 30.0),
        "tell_stalled_20": tell_at("stalled", 20.0), "tell_stalled_30": tell_at("stalled", 30.0),
        "door_tell_25": next((v for x, v in door_tell if abs(x - 25.0) < 1e-6), None),
        "pull_speed": {"success": sp_s, "stalled": sp_f, "n_success": n_sp_s, "n_stalled": n_sp_f},
        "phases": phase_rows,
        "examples": examples,
        "early_pull": early_pull,
        "decision_every_s": dt,
        "onset_median_s": median(onset),
        "setup": {
            "task": manifest["task"], "prompt": manifest["task_prompt"],
            "checkpoint": manifest["server"]["checkpoint"].split("/checkpoints/")[-1].split("/")[0],
            "run": manifest["server"]["checkpoint"].split("/train/")[-1].split("/")[0],
            "horizon_s": manifest["episode_length_s"], "hz": manifest["control_hz"],
            "n_action_steps": manifest["server"]["n_action_steps"],
            "denoise_steps": manifest["server"]["num_inference_steps"],
            "jitter": manifest["cabinet_jitter"],
            "lstm_lr": best_lstm["lr"], "lstm_reg": best_lstm["lambda_reg"],
            "lstm_auroc": float(best_lstm["oof_auroc_tq1.0"]),
            "mlp_auroc": float(best_mlp["oof_auroc_tq1.0"]),
            "feat": f"{det['feat_name']} (horizon={det['horizon_idx_rel']}, denoise={det['diff_idx_rel']}, dim {det['input_dim']})",
        },
    }


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Where the robot wins or loses the cabinet door - SAFE analysis</title>
<style>
:root{
  color-scheme: light;
  --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --ring:rgba(11,11,11,.10); --wash:#f1f0ec;
  --s-success:#2a78d6; --s-stalled:#eb6834; --s-never:#1baf7a;
  --emph:#0b0b0b; --deemph:#c3c2b7;
}
@media (prefers-color-scheme: dark){
  :root:where(:not([data-theme="light"])){
    color-scheme: dark;
    --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781;
    --grid:#2c2c2a; --axis:#383835; --ring:rgba(255,255,255,.10); --wash:#232322;
    --s-success:#3987e5; --s-stalled:#d95926; --s-never:#199e70;
    --emph:#f0efec; --deemph:#4a4a47;
  }
}
:root[data-theme="dark"]{
  color-scheme: dark;
  --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --ring:rgba(255,255,255,.10); --wash:#232322;
  --s-success:#3987e5; --s-stalled:#d95926; --s-never:#199e70;
  --emph:#f0efec; --deemph:#4a4a47;
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
main{max-width:880px;margin:0 auto;padding:40px 20px 80px}
header .kicker{color:var(--ink2);font-size:13px;letter-spacing:.02em;margin:0 0 8px}
h1{font-size:34px;line-height:1.2;margin:0 0 14px;font-weight:650}
h2{font-size:22px;margin:0 0 6px;font-weight:650}
h3{font-size:16px;margin:18px 0 6px}
p{margin:0 0 12px}
.lead{font-size:18px;color:var(--ink2);max-width:760px}
.ink2{color:var(--ink2)}
section{position:relative;background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:24px;margin:20px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:22px 0 4px}
.tile{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:16px}
.tile .label{font-size:13px;color:var(--ink2)}
.tile .value{font-size:34px;font-weight:650;line-height:1.15;margin:4px 0}
.tile .sub{font-size:13px;color:var(--muted)}
.message{border-left:3px solid var(--emph);padding:4px 0 4px 14px;margin:18px 0 0;font-size:17px}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:14px 0 8px;padding:0;list-style:none}
.steps li{background:var(--wash);border-radius:10px;padding:12px}
.steps .num{font-size:12px;color:var(--muted)}
.steps .name{font-weight:600;margin:2px 0}
.steps .when{font-size:13px;color:var(--ink2)}
@media (max-width:640px){.steps{grid-template-columns:1fr 1fr}h1{font-size:28px}}
.ex-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px;margin:12px 0 4px}
@media (max-width:640px){.ex-grid{grid-template-columns:1fr}}
.ex{border:1px solid var(--ring);border-radius:10px;padding:10px 10px 4px}
.ex .ex-title{display:flex;align-items:center;gap:8px;font-size:14px;font-weight:600}
.ex .ex-sub{font-size:12px;color:var(--muted);margin:2px 0 4px}
.ex .key-line{flex:none}
.chart{position:relative;margin:8px 0 4px}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart text{fill:var(--muted);font-size:12px}
.chart .lbl{fill:var(--ink2);font-size:12px}
.chart .title-in{fill:var(--ink2)}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--ink2);margin:6px 0 2px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.key-line{width:16px;height:0;border-top:2px solid}
.key-rect{width:12px;height:12px;border-radius:3px}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--ring);border-radius:8px;
  padding:8px 10px;font-size:13px;box-shadow:0 4px 14px rgba(0,0,0,.12);opacity:0;transition:opacity .08s;min-width:150px;z-index:5}
.tip .t-head{color:var(--ink2);font-size:12px;margin-bottom:4px}
.tip .row{display:flex;align-items:center;gap:8px;white-space:nowrap}
.tip .row b{font-weight:650;min-width:44px;display:inline-block}
.tip .row .k{width:14px;border-top:2px solid}
details.data{margin-top:8px;font-size:14px}
details.data summary{cursor:pointer;color:var(--ink2)}
details.data{overflow-x:auto}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.seg{display:flex;gap:2px;height:28px;margin:14px 0 8px}
.seg div{border-radius:4px;color:#fff;font-size:13px;font-weight:600;display:flex;align-items:center;padding-left:8px;white-space:nowrap;overflow:visible;cursor:default}
.seg div:focus{outline:2px solid var(--ink);outline-offset:1px}
.callout{background:var(--wash);border-radius:10px;padding:14px 16px;margin:14px 0}
.callout b{font-weight:650}
ol.recs{padding-left:20px}ol.recs li{margin:0 0 10px}
.toggle{position:fixed;top:12px;right:12px;background:var(--surface);color:var(--ink2);border:1px solid var(--ring);border-radius:8px;padding:6px 10px;font:13px system-ui;cursor:pointer}
footer{color:var(--muted);font-size:13px;margin-top:30px}
code{font-size:13px;background:var(--wash);padding:1px 5px;border-radius:4px}
details.tech > summary{cursor:pointer;font-weight:600;font-size:17px}
</style>
</head>
<body>
<button class="toggle" id="themeToggle" type="button" aria-label="Switch light/dark theme">Theme</button>
<main>
<header>
  <p class="kicker">OpenArm cabinet-door task &middot; pi05 robot controller &middot; SAFE failure analysis &middot; __DATE__</p>
  <h1>The cabinet door is won or lost in the first seconds of pulling</h1>
  <p class="lead">We ran our robot's AI controller <b>__N__ times</b> in simulation and used <b>SAFE</b>, an AI "warning light"
  that reads the controller's internal signals, to find the moment each attempt is decided.</p>
  <p class="message"><b>Turning the handle is not the problem.</b> Attempts fail because the robot either never starts pulling the door,
  or starts pulling too slowly and gets stuck partway.</p>
  <div class="tiles">
    <div class="tile"><div class="label">Simulated attempts</div><div class="value">__N__</div><div class="sub">same controller, different cabinet positions</div></div>
    <div class="tile"><div class="label">Opened the door</div><div class="value">__SR__%</div><div class="sub">__NS__ of __N__ attempts</div></div>
    <div class="tile"><div class="label">When the attempt is decided</div><div class="value">15&ndash;30 s</div><div class="sub">the first seconds of pulling the door</div></div>
  </div>
</header>

<section>
  <h2>What we tested</h2>
  <p>A two-armed robot (OpenArm) must open a cabinet door. Its AI controller (called <b>pi05</b>) looks through three cameras
  and makes a new short plan every __DT__ seconds, so each attempt contains up to __DECISIONS__ decisions. Every attempt starts with the
  cabinet in a slightly different position and has __HORIZON__ seconds.</p>
  <ol class="steps">
    <li><div class="num">Step 1</div><div class="name">Reach the handle</div><div class="when">first ~10 s</div></li>
    <li><div class="num">Step 2</div><div class="name">Turn the handle</div><div class="when">around __LEVER_T__ s</div></li>
    <li><div class="num">Step 3</div><div class="name">Pull the door</div><div class="when">from about __DOOR_T__ s</div></li>
    <li><div class="num">Step 4</div><div class="name">Hold it open</div><div class="when">success, typically by __SUCC_T__ s</div></li>
  </ol>
</section>

<section>
  <h2>How the __N__ attempts ended</h2>
  <p class="ink2">Only about one in four attempts opened the door. Most failures got the door partway open and then got stuck.</p>
  <div class="seg" id="segbar" role="img"></div>
  <div class="legend" id="segLegend"></div>
  <details class="data"><summary>Show the numbers</summary><table id="segTable"></table>
    <p class="ink2">Success rate __SR__% (95% range __SRLO__&ndash;__SRHI__%). An earlier 50-attempt test of the same controller measured 32%;
    the difference is within normal run-to-run variation.</p></details>
</section>

<section>
  <h2>Turning the handle is not the problem</h2>
  <p>Every successful attempt and every attempt that got stuck turned the handle, at about the same time (around __LEVER_T__ s),
  and both started moving the door at about the same time. The difference is <b>how the pull goes</b>.</p>
  <div class="legend" id="doorLegend"></div>
  <div class="chart" id="doorChart"></div>
  <p class="ink2" style="font-size:13px">Each line is the typical (median) attempt. Successful attempts end as soon as the door is held open,
  so toward the end of the blue line only the slower successes are still running; lines stop when fewer than 10 attempts remain.</p>
  <div class="callout">In the first 10 seconds of pulling, successful attempts swing the door about
  <b>__SPEEDUP__% faster</b> (__SP_S__&deg; vs __SP_F__&deg; per second). Attempts that get stuck stop gaining at around
  <b>__STUCK_T__ s</b>, with the door only about __STUCK_DEG__&deg; open. Of the __NEVER__ attempts that never really pulled, __NEVER_NOLEVER__ never turned the handle at all.</div>
  <details class="data"><summary>Show the numbers</summary><table id="stepTable"></table><table id="doorTable"></table></details>
</section>

<section>
  <h2>What the warning light saw</h2>
  <p><b>SAFE</b> is a small add-on model. Each time the robot makes a new plan, SAFE reads the controller's internal signals
  and gives a <b>warning level</b> from 0 (looks like a success) to 1 (looks like a failure). We trained it on some attempts and checked it
  only on attempts it had never seen.</p>
  <div class="legend" id="warnLegend"></div>
  <div class="chart" id="warnChart"></div>
  <p class="ink2">All attempts look alike for the first ~10 seconds. Then warnings climb fastest for attempts that will never pull,
  more slowly for attempts that will get stuck, and stay low for successes while the door is being pulled. Late in an attempt
  (after ~35 s) the warning rises for everyone, so it should not be trusted there.</p>
  <details class="data"><summary>Show the numbers</summary><table id="warnTable"></table></details>
</section>

<section>
  <h2>How early can we tell?</h2>
  <p>The <b>tell-apart score</b> is the chance that SAFE gives a failing attempt a higher warning than a successful one:
  50% is a coin flip, 100% is perfect.</p>
  <div class="legend" id="tellLegend"></div>
  <div class="chart" id="tellChart"></div>
  <div class="callout"><b>Attempts that will never pull</b> are easy to spot: __T_N20__% by 20 s and __T_N30__% by 30 s.<br>
  <b>Attempts that will get stuck</b> are harder: about __T_S20__&ndash;__T_S30__%, better than a coin flip but no better than simply
  watching how fast the door moves (__DOOR_T25__% at 25 s).</div>
  <details class="data"><summary>Show the numbers</summary><table id="tellTable"></table></details>
</section>

<section>
  <h2>Decision by decision: six example attempts</h2>
  <p>The <b>critical index</b> shows how much each decision changed the warning level: a column <b>above</b> the line means that
  decision made the attempt look more likely to fail, a column <b>below</b> means less likely. The shaded bands show which step
  the robot was in. The tallest upward column in each attempt is drawn darker and labelled.</p>
  <div class="ex-grid" id="exGrid"></div>
  <p class="ink2" style="font-size:13px">Examples were picked automatically, not by hand: in each group, the two attempts of
  typical length whose warning level was closest to the group's typical attempt. "Attempt 4-28" means GPU 4, attempt 28.
  Charts stop at 60 s: after that the warning barely moves (only 7% of later decisions change it by more than 0.02).
  Step labels: reach, turn (the handle), pull, stuck (door stopped gaining for 10 s), open.</p>
  <div class="callout"><b>What the examples show.</b> In all six, the warning dips while the robot reaches for and turns the handle.
  Once the pull starts, failed attempts add warning at almost every decision: across all __NFAIL__ failed attempts, the first 10 seconds
  of the pull add <b>__EP_F__ per decision</b> on average, versus <b>__EP_S__</b> for successful attempts (about __EP_RATIO__&times; more).
  Stuck attempts keep rising until the door stops, then go flat because the warning is already near its maximum. Never-pulled
  attempts start rising at about 10&ndash;15 s, while the robot is still at the handle.<br><span class="ink2">Individual attempts vary:
  the successful examples here also rise during their pull, mostly in the last ~10 seconds before the door is held open, which is the
  late-attempt rise noted above.</span></div>
  <details class="data"><summary>Show the numbers</summary><div id="exTables"></div></details>
</section>

<section>
  <h2>Which step matters most?</h2>
  <p>SAFE's signals during the <b>pull</b> separate successful from failed attempts more than twice as well as its signals while
  reaching or turning the handle.</p>
  <div class="chart" id="phaseChart"></div>
  <details class="data"><summary>Show the numbers</summary><table id="phaseTable"></table></details>
</section>

__REPLAN_SECTION__
<section>
  <h2>What we recommend</h2>
  <ol class="recs">
    <li><b>Improve the start of the pull.</b> Focus training on the hand-off from turning the handle to pulling, and on
    the first ~30&deg; of the door swing, for example with more demonstrations of a firm, quick initial pull.</li>
    <li><b>Look into the attempts that never pull</b> (one in three failures). __NEVER_NOLEVER__ of them never turned the handle,
    so the robot is missing the handle in some cabinet positions.</li>
    <li><b>Use SAFE as an early alert for "never pulled" attempts.</b> It can run live during every attempt. Do not rely on it to
    predict which pulls will stall, or late in an attempt. Re-planning when it warns did not help: the robot has to
    do something different, not just plan again.</li>
    __REC_COMPUTE__
  </ol>
</section>

<section>
  <h2>How much to trust this</h2>
  <ul>
    <li>One controller version, tested only in simulation, on __N__ attempts with __NS__ successes. Broad patterns are solid; fine detail is noisy.</li>
    <li>SAFE's settings were chosen on the same attempts we report, so its scores are slightly optimistic.</li>
    <li>A second SAFE variant that adds warnings up over time did not work here (it learned to warn on everything), so all
    results above use the variant that gives a fresh warning at each step.</li>
  </ul>
</section>

<section>
<details class="tech">
  <summary>Technical details</summary>
  <table id="techTable"></table>
  <h3>Definitions</h3>
  <ul>
    <li><b>Warning level</b>: SAFE-LSTM failure score after each chunk inference (one every __DT__ s), scored out-of-fold
      (5-fold stratified, averaged over 3 seeds), so every attempt is scored by a model that never trained on it.</li>
    <li><b>Tell-apart score</b>: AUROC (failure vs success) of the warning level at each time. Finished attempts keep their
      last score; shown only while &ge;90% of successful attempts are still running (up to __FAIR__ s), so attempt length cannot leak the outcome.</li>
    <li><b>Critical index</b>: change in the warning level from one decision to the next. The step chart uses each attempt's mean
      critical index within the step, compared failure vs success (AUROC), shown as points above a coin flip.</li>
    <li><b>Outcome groups</b>: success = door held past 80&deg; for 1 s; got stuck = failed with peak door angle 20&deg; or more
      (includes 1 attempt that briefly passed 80&deg; without holding); never pulled = peak door angle below 20&deg;.</li>
    <li><b>Steps</b> are derived from the cabinet at each decision: reaching (handle &lt; 15&deg;, door &lt; 5&deg;), turning the
      handle (handle &ge; 15&deg;, door &lt; 5&deg;), pulling (door 5&ndash;80&deg; and still gaining).</li>
  </ul>
  <p class="ink2">Generated by <code>failure_analysis/scripts/make_report_html.py</code> from <code>failure_analysis/artifacts/pi05_254000/</code>.
  Method and commands: <code>docs/08_failure_analysis_safe.md</code>.</p>
</details>
</section>
<footer>Argonne RPL digital-twin project &middot; generated __DATE__</footer>
</main>

<script id="data" type="application/json">__DATA__</script>
<script>
(function(){
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const GROUPS = [
  {key:"success", name:"Opened the door", short:"Opened", color:"--s-success"},
  {key:"stalled", name:"Got stuck partway", short:"Got stuck", color:"--s-stalled"},
  {key:"never",   name:"Never really pulled", short:"Never pulled", color:"--s-never"},
];
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent){ const e=document.createElementNS(NS,tag); for(const k in attrs) e.setAttribute(k,attrs[k]); if(parent) parent.appendChild(e); return e; }
function txt(tag, attrs, s, parent){ const e=el(tag, attrs, parent); e.textContent=s; return e; }
function h(tag, s, cls){ const e=document.createElement(tag); if(s!==undefined) e.textContent=s; if(cls) e.className=cls; return e; }
const pct = v => Math.round(v*100);

/* ---------- theme toggle ---------- */
const root = document.documentElement;
document.getElementById("themeToggle").addEventListener("click", () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark"; renderAll();
});

/* ---------- legend + table helpers ---------- */
function legend(id, items, shape){
  const L=document.getElementById(id); L.replaceChildren();
  items.forEach(it => { const s=h("span"); const k=h("i"); k.className = shape==="rect"?"key-rect":"key-line";
    if(shape==="rect") k.style.background=css(it.color); else k.style.borderTopColor=css(it.color);
    s.appendChild(k); s.appendChild(document.createTextNode(it.name)); L.appendChild(s); });
}
function table(id, head, rows, numCols){
  const T=document.getElementById(id); T.replaceChildren();
  const tr=h("tr"); head.forEach((c,i)=>{ const th=h("th",c); if(numCols&&numCols.includes(i)) th.className="num"; tr.appendChild(th); }); T.appendChild(tr);
  rows.forEach(r=>{ const tr=h("tr"); r.forEach((c,i)=>{ const td=h("td", c===null||c===undefined?"-":String(c)); if(numCols&&numCols.includes(i)) td.className="num"; tr.appendChild(td); }); T.appendChild(tr); });
}

/* ---------- tooltip ---------- */
function makeTip(container){ let t=container.querySelector(".tip"); if(!t){ t=h("div",undefined,"tip"); container.appendChild(t);} return t; }
function showTip(tip, container, x, y, head, rows){
  tip.replaceChildren(); tip.appendChild(h("div", head, "t-head"));
  rows.forEach(r=>{ const row=h("div",undefined,"row"); if(r.color){ const k=h("i",undefined,"k"); k.style.borderTopColor=css(r.color); row.appendChild(k);}
    row.appendChild(h("b", r.value)); row.appendChild(h("span", r.label)); tip.appendChild(row); });
  const cw=container.clientWidth; tip.style.opacity=1;
  const tw=tip.offsetWidth; tip.style.left=Math.min(Math.max(0,x+14), cw-tw)+"px"; tip.style.top=Math.max(0,y-10)+"px";
}

/* ---------- line chart ---------- */
function lineChart(id, o){
  const C=document.getElementById(id); C.replaceChildren();
  // right margin fits the longest end label (~7px per character at 12px)
  const endChars=Math.max(o.endLabels===false?0:Math.max(...o.series.map(s=>s.short.length)), (o.refLabel||"").length);
  const W=Math.max(300, C.clientWidth), H=o.height||300, m={l:44,r:Math.max(24,16+7*endChars),t:30,b:44};
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`, role:"img", "aria-label":o.aria}, C);
  const x=v=>m.l+(v-o.x0)/(o.x1-o.x0)*(W-m.l-m.r), y=v=>H-m.b-(v-o.y0)/(o.y1-o.y0)*(H-m.t-m.b);
  if(o.shade){ el("rect",{x:x(o.shade[0]),y:m.t,width:x(o.shade[1])-x(o.shade[0]),height:H-m.t-m.b,fill:css("--wash")},svg);
    txt("text",{x:(x(o.shade[0])+x(o.shade[1]))/2,y:m.t+14,"text-anchor":"middle",class:"lbl"},o.shadeLabel,svg); }
  o.yTicks.forEach(v=>{ el("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v),stroke:css("--grid"),"stroke-width":1},svg);
    txt("text",{x:m.l-8,y:y(v)+4,"text-anchor":"end"},o.yFmt(v),svg); });
  // thin x ticks so labels stay >= ~46px apart on narrow screens
  const tickGap=(x(o.xTicks[1])-x(o.xTicks[0]))||1, every=Math.ceil(46/tickGap);
  o.xTicks.filter((v,i)=>i%every===0).forEach(v=>{ txt("text",{x:x(v),y:H-m.b+18,"text-anchor":"middle"},v+" s",svg); });
  el("line",{x1:m.l,x2:W-m.r,y1:H-m.b,y2:H-m.b,stroke:css("--axis"),"stroke-width":1},svg);
  txt("text",{x:m.l+(W-m.l-m.r)/2,y:H-6,"text-anchor":"middle"},o.xLabel,svg);
  txt("text",{x:0,y:12,class:"lbl"},o.yLabel,svg);  // y-axis title above the plot, horizontal
  if(o.ref!==undefined){ el("line",{x1:m.l,x2:W-m.r,y1:y(o.ref),y2:y(o.ref),stroke:css("--axis"),"stroke-width":1},svg);
    txt("text",{x:W-m.r+6,y:y(o.ref)+4},o.refLabel,svg); }
  o.series.forEach(s=>{
    if(s.band){ const up=s.pts.map(p=>[x(p[0]),y(p[s.band[1]])]), lo=s.pts.map(p=>[x(p[0]),y(p[s.band[0]])]).reverse();
      el("path",{d:"M"+up.concat(lo).map(p=>p.join(",")).join("L")+"Z",fill:css(s.color),opacity:.10},svg); }
    el("path",{d:"M"+s.pts.map(p=>x(p[0])+","+y(p[1])).join("L"),fill:"none",stroke:css(s.color),"stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round"},svg);
    const last=s.pts[s.pts.length-1];
    el("circle",{cx:x(last[0]),cy:y(last[1]),r:4,fill:css(s.color),stroke:css("--surface"),"stroke-width":2},svg);
    s._end=[x(last[0]),y(last[1])];
  });
  // end labels with simple collision avoidance via leader offsets
  const ends=o.series.map(s=>({s,y:s._end[1]})).sort((a,b)=>a.y-b.y);
  for(let i=1;i<ends.length;i++) if(ends[i].y-ends[i-1].y<15) ends[i].y=ends[i-1].y+15;
  if(o.endLabels!==false) ends.forEach(e=>{ const lx=W-m.r+10; if(Math.abs(e.y-e.s._end[1])>2) el("line",{x1:e.s._end[0]+5,y1:e.s._end[1],x2:lx-2,y2:e.y-4,stroke:css("--axis"),"stroke-width":1},svg);
    txt("text",{x:lx,y:e.y,class:"lbl"},e.s.short,svg); });
  // crosshair + tooltip
  const tip=makeTip(C), cross=el("line",{y1:m.t,y2:H-m.b,stroke:css("--axis"),"stroke-width":1,opacity:0},svg);
  const hit=el("rect",{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:"transparent",tabindex:0},svg);
  const xs=[...new Set(o.series.flatMap(s=>s.pts.map(p=>p[0])))].sort((a,b)=>a-b);
  let fi=0;
  function at(xv, px, py){ const xi=xs.reduce((b,v)=>Math.abs(v-xv)<Math.abs(b-xv)?v:b, xs[0]);
    cross.setAttribute("x1",x(xi)); cross.setAttribute("x2",x(xi)); cross.setAttribute("opacity",1);
    const rows=o.series.map(s=>{ const p=s.pts.find(q=>q[0]===xi); return {color:s.color,value:p?o.tipFmt(p):"-",label:s.short}; });
    showTip(tip,C,px!==undefined?px:x(xi),py!==undefined?py:m.t,o.tipHead(xi),rows); }
  hit.addEventListener("pointermove",ev=>{ const r=svg.getBoundingClientRect(), sx=(ev.clientX-r.left)*W/r.width;
    at(o.x0+(sx-m.l)/(W-m.l-m.r)*(o.x1-o.x0), ev.clientX-r.left, ev.clientY-r.top); });
  hit.addEventListener("pointerleave",()=>{ tip.style.opacity=0; cross.setAttribute("opacity",0); });
  hit.addEventListener("focus",()=>at(xs[fi]));
  hit.addEventListener("keydown",ev=>{ if(ev.key==="ArrowRight"){fi=Math.min(xs.length-1,fi+1);at(xs[fi]);} if(ev.key==="ArrowLeft"){fi=Math.max(0,fi-1);at(xs[fi]);} });
  hit.addEventListener("blur",()=>{ tip.style.opacity=0; cross.setAttribute("opacity",0); });
}

/* ---------- horizontal bar chart from a 50% baseline ---------- */
function phaseChart(){
  const C=document.getElementById("phaseChart"); C.replaceChildren();
  const rows=D.phases, W=Math.max(320,C.clientWidth), bh=22, gap=26, m={l:160,r:150,t:8,b:40};
  const H=m.t+rows.length*(bh+gap)+m.b, max=30;
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":"Points above a coin flip by task step"},C);
  const x=v=>m.l+v/max*(W-m.l-m.r);
  [0,10,20,30].forEach(v=>{ el("line",{x1:x(v),x2:x(v),y1:m.t,y2:H-m.b,stroke:css("--grid"),"stroke-width":1},svg);
    txt("text",{x:x(v),y:H-m.b+16,"text-anchor":"middle"},v===0?"coin flip":"+"+v,svg); });
  txt("text",{x:m.l+(W-m.l-m.r)/2,y:H-6,"text-anchor":"middle"},"tell-apart score, points above a coin flip (50%)",svg);
  const tip=makeTip(C), best=Math.max(...rows.map(r=>r.auroc));
  rows.forEach((r,i)=>{ const yy=m.t+i*(bh+gap)+gap/2, v=(r.auroc-.5)*100, w=Math.max(0,x(v)-x(0));
    txt("text",{x:m.l-12,y:yy+bh/2+4,"text-anchor":"end",class:"lbl"},r.label,svg);
    const fill=r.auroc===best?css("--emph"):css("--deemph");
    const p=el("path",{d:`M${x(0)},${yy}h${Math.max(0,w-4)}a4,4 0 0 1 4,4v${bh-8}a4,4 0 0 1 -4,4h${-Math.max(0,w-4)}Z`,fill,tabindex:0},svg);
    txt("text",{x:x(0)+w+8,y:yy+bh/2+4,class:"lbl"},`+${Math.round(v)} (${pct(r.auroc)}%)`,svg);
    const show=(px,py)=>showTip(tip,C,px,py,r.label,[{value:pct(r.auroc)+"%",label:"tell-apart score"},{value:String(r.n_s),label:"successful attempts in this step"},{value:String(r.n_f),label:"failed attempts in this step"}]);
    p.addEventListener("pointermove",ev=>{const b=svg.getBoundingClientRect(); show(ev.clientX-b.left,ev.clientY-b.top);});
    p.addEventListener("pointerleave",()=>tip.style.opacity=0); p.addEventListener("focus",()=>show(x(0)+w,yy)); p.addEventListener("blur",()=>tip.style.opacity=0);
  });
}

/* ---------- per-attempt critical index (small multiples) ---------- */
const STEP_NAME={reach:"reach",turn_lever:"turn",pull:"pull",stall:"stuck",open:"open"};
const STEP_LONG={reach:"reaching",turn_lever:"turning the handle",pull:"pulling",stall:"stuck",open:"door open"};
function exampleCharts(){
  const G=document.getElementById("exGrid"); G.replaceChildren();
  const ex=D.examples, gi=Object.fromEntries(GROUPS.map(g=>[g.key,g])), X1=60;
  const amax=Math.max(...ex.flatMap(e=>e.pts.filter(p=>p[0]<X1).map(p=>Math.abs(p[1])))), ymax=Math.ceil(amax/0.05)*0.05;
  const ordered=GROUPS.flatMap(g=>ex.filter(e=>e.group===g.key));   // one row per group, two attempts side by side
  ordered.forEach(e=>{
    const g=gi[e.group], box=h("div",undefined,"ex"); G.appendChild(box);
    const t=h("div",undefined,"ex-title"); const k=h("i",undefined,"key-line"); k.style.borderTopColor=css(g.color);
    t.appendChild(k); t.appendChild(document.createTextNode(`${g.name} · attempt ${e.shard}-${e.episode}`)); box.appendChild(t);
    box.appendChild(h("div", e.group==="success"?`door held open at ${e.end_s} s`:`door peaked at ${e.max_door}°`,"ex-sub"));
    const C=h("div",undefined,"chart"); box.appendChild(C);
    const pts=e.pts.filter(p=>p[0]<X1);
    const W=Math.max(260,C.clientWidth||box.clientWidth-20), H=200, m={l:42,r:10,t:44,b:28};
    const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":`Critical index per decision for ${g.name}, attempt ${e.shard}-${e.episode}`},C);
    const x=v=>m.l+Math.min(v,X1)/X1*(W-m.l-m.r), y=v=>m.t+(ymax-v)/(2*ymax)*(H-m.t-m.b), dtw=x(D.decision_every_s)-x(0);
    // step bands (contiguous runs), alternating wash; labels on two staggered rows so neighbours never collide
    let runs=[], cur=null;
    pts.forEach(p=>{ if(!cur||cur.step!==p[5]){ cur={step:p[5],t0:p[0],t1:p[0]+D.decision_every_s}; runs.push(cur);} else cur.t1=p[0]+D.decision_every_s; });
    runs.forEach((r,i)=>{ if(i%2===0) el("rect",{x:x(r.t0),y:m.t-6,width:x(r.t1)-x(r.t0),height:H-m.b-m.t+6,fill:css("--wash")},svg);
      el("line",{x1:x(r.t0),x2:x(r.t0),y1:i%2?14:28,y2:m.t-6,stroke:css("--axis"),"stroke-width":1},svg);
      txt("text",{x:x(r.t0)+3,y:i%2?12:26,class:"lbl"},STEP_NAME[r.step]||r.step,svg); });
    if(e.end_s<X1) txt("text",{x:x(e.end_s)+4,y:y(0)+14},"attempt over",svg);
    [-ymax,0,ymax].forEach(v=>{ el("line",{x1:m.l,x2:W-m.r,y1:y(v),y2:y(v),stroke:css(v===0?"--axis":"--grid"),"stroke-width":1},svg);
      txt("text",{x:m.l-6,y:y(v)+4,"text-anchor":"end"},(v>0?"+":"")+v.toFixed(2),svg); });
    [0,20,40,60].forEach(v=>txt("text",{x:x(v),y:H-m.b+16,"text-anchor":"middle"},v+" s",svg));
    const iMax=pts.reduce((b,p,i)=>p[1]>pts[b][1]?i:b,0), bw=Math.max(2,Math.min(24,dtw-2));
    const tip=makeTip(C);
    pts.forEach((p,i)=>{
      const cx=x(p[0])+dtw/2, y0=y(0), y1=y(p[1]), top=Math.min(y0,y1), hgt=Math.max(1,Math.abs(y1-y0));
      el("rect",{x:cx-bw/2,y:top,width:bw,height:hgt,rx:Math.min(1.5,bw/2),fill:css(i===iMax?"--emph":"--deemph")},svg);
      const hit=el("rect",{x:cx-dtw/2,y:m.t-6,width:dtw,height:H-m.t-m.b+6,fill:"transparent",tabindex:0},svg);
      const show=(px,py)=>showTip(tip,C,px,py,`At ${p[0]} s · ${STEP_LONG[p[5]]||p[5]}`,[
        {value:(p[1]>0?"+":"")+p[1].toFixed(3),label:"critical index"},{value:p[2].toFixed(2),label:"warning level"},
        {value:p[3].toFixed(0)+"°",label:"door"},{value:p[4].toFixed(0)+"°",label:"handle"}]);
      hit.addEventListener("pointermove",ev=>{const b=svg.getBoundingClientRect(); show(ev.clientX-b.left,ev.clientY-b.top);});
      hit.addEventListener("pointerleave",()=>tip.style.opacity=0); hit.addEventListener("focus",()=>show(cx,m.t)); hit.addEventListener("blur",()=>tip.style.opacity=0);
    });
    // label the tallest upward column beside its top; flip left if it would overflow
    const pm=pts[iMax], cx=x(pm[0])+dtw/2, lab=`+${pm[1].toFixed(2)} at ${pm[0]} s`, lw=6.6*lab.length;
    const right=cx+bw/2+4+lw<=W-m.r, ly=Math.max(y(pm[1])+10, m.t+4);
    txt("text",{x:right?cx+bw/2+4:cx-bw/2-4,y:ly,"text-anchor":right?"start":"end",class:"lbl"},lab,svg);
  });
  const T=document.getElementById("exTables"); T.replaceChildren();
  ordered.forEach((e,j)=>{ const id="exT"+j; T.appendChild(h("h3",`${gi[e.group].name}, attempt ${e.shard}-${e.episode} (seed ${e.seed})`));
    const tb=document.createElement("table"); tb.id=id; T.appendChild(tb);
    table(id,["Time","Step","Critical index","Warning level","Door","Handle"],e.pts.map(p=>[p[0]+" s",STEP_LONG[p[5]]||p[5],(p[1]>0?"+":"")+p[1].toFixed(3),p[2].toFixed(2),p[3].toFixed(0)+"°",p[4].toFixed(0)+"°"]),[2,3,4,5]); });
}

/* ---------- plain horizontal bars (one per setup), optional 95% whisker ---------- */
// rows: [{label, value, lo, hi, emph, valueLabel, tip:[{value,label}]}]; o: {max, step, fmt, axis, axisNarrow, aria}
function barChart(id, rows, o){
  const C=document.getElementById(id); if(!C) return; C.replaceChildren();
  const W=Math.max(300,C.clientWidth), narrow=W<560, bh=22, gap=narrow?44:30;
  const m={l:narrow?8:230,r:narrow?60:90,t:narrow?14:8,b:40}, H=m.t+rows.length*(bh+gap)+m.b;
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img","aria-label":o.aria},C);
  const x=v=>m.l+v/o.max*(W-m.l-m.r), every=narrow?2*o.step:o.step;
  for(let v=0;v<=o.max+1e-9;v+=o.step){ el("line",{x1:x(v),x2:x(v),y1:m.t,y2:H-m.b,stroke:css(v===0?"--axis":"--grid"),"stroke-width":1},svg);
    if(Math.abs(v/every-Math.round(v/every))<1e-9) txt("text",{x:x(v),y:H-m.b+16,"text-anchor":"middle"},o.fmt(v),svg); }
  txt("text",{x:m.l+(W-m.l-m.r)/2,y:H-6,"text-anchor":"middle"},narrow?o.axisNarrow:o.axis,svg);
  const tip=makeTip(C);
  rows.forEach((r,i)=>{ const yy=m.t+i*(bh+gap)+gap/2, w=Math.max(0,x(r.value)-x(0)), cy=yy+bh/2;
    if(narrow) txt("text",{x:m.l,y:yy-8,class:"lbl"},r.label,svg);
    else txt("text",{x:m.l-12,y:cy+4,"text-anchor":"end",class:"lbl"},r.label,svg);
    const p=el("path",{d:`M${x(0)},${yy}h${Math.max(0,w-4)}a4,4 0 0 1 4,4v${bh-8}a4,4 0 0 1 -4,4h${-Math.max(0,w-4)}Z`,fill:css(r.emph?"--emph":"--deemph"),tabindex:0},svg);
    let end=x(r.value);
    if(r.lo!==undefined){ const lo=x(r.lo), hi=x(r.hi); end=hi;
      el("line",{x1:lo,x2:hi,y1:cy,y2:cy,stroke:css("--ink2"),"stroke-width":1.5},svg);
      [lo,hi].forEach(xx=>el("line",{x1:xx,x2:xx,y1:cy-5,y2:cy+5,stroke:css("--ink2"),"stroke-width":1.5},svg)); }
    txt("text",{x:end+8,y:cy+4,class:"lbl"},r.valueLabel,svg);
    const show=(px,py)=>showTip(tip,C,px,py,r.label,r.tip);
    p.addEventListener("pointermove",ev=>{const b=svg.getBoundingClientRect(); show(ev.clientX-b.left,ev.clientY-b.top);});
    p.addEventListener("pointerleave",()=>tip.style.opacity=0); p.addEventListener("focus",()=>show(x(0)+w,yy)); p.addEventListener("blur",()=>tip.style.opacity=0);
  });
}
const SETUP={baseline:"New plan every 2.5 s (today)",alarm:"Re-plan when the warning is on",random:"Re-plan at random moments",
  fixed25:"New plan every 1.25 s",skip:"Every 1.25 s, skip when no new risk"};
const lab=(k,ctx)=>ctx==="t1"&&k==="baseline"?"No change (today)":(SETUP[k]||k);
function successRows(A, keys, emphKey, ctx){
  const top=Math.max(...keys.map(k=>A[k].sr_ci[1]));
  return {max:Math.min(100,Math.ceil(100*top/10)*10+10), rows:keys.map(k=>{const r=A[k]; return {label:lab(k,ctx),value:100*r.sr,lo:100*r.sr_ci[0],hi:100*r.sr_ci[1],
    emph:k===emphKey,valueLabel:`${pct(r.sr)}%`,tip:[{value:`${r.n_success} of ${r.n}`,label:"attempts opened the door"},
    {value:`${pct(r.sr_ci[0])}–${pct(r.sr_ci[1])}%`,label:"likely range"}]};})};
}

/* ---------- segmented outcome bar ---------- */
function segBar(){
  const B=document.getElementById("segbar"); B.replaceChildren();
  const tip=makeTip(B.parentElement); B.setAttribute("aria-label", GROUPS.map(g=>`${g.name}: ${D.groups[g.key]} of ${D.n}`).join("; "));
  GROUPS.forEach(g=>{ const n=D.groups[g.key], d=h("div"); d.style.flex=String(n); d.style.background=css(g.color); d.tabIndex=0;
    const share=Math.round(100*n/D.n)+"%"; d.textContent=share;
    const show=()=>{ const r=d.getBoundingClientRect(), pr=B.parentElement.getBoundingClientRect();
      showTip(tip,B.parentElement,r.left-pr.left+8,r.bottom-pr.top+6,g.name,[{color:g.color,value:String(n),label:`attempts (${share})`}]); };
    d.addEventListener("pointerenter",show); d.addEventListener("focus",show);
    d.addEventListener("pointerleave",()=>tip.style.opacity=0); d.addEventListener("blur",()=>tip.style.opacity=0);
    B.appendChild(d); });
  legend("segLegend", GROUPS, "rect");
}

/* ---------- render ---------- */
function renderAll(){
  segBar();
  table("segTable",["Outcome","Attempts","Share"],GROUPS.map(g=>[g.name,D.groups[g.key],Math.round(100*D.groups[g.key]/D.n)+"%"]),[1,2]);

  legend("doorLegend",GROUPS,"line");
  const XMAX=60, crop=pts=>pts.filter(p=>p[0]<=XMAX);  // the story is in the first minute
  lineChart("doorChart",{aria:"Median door angle over time for each outcome group",
    x0:0,x1:XMAX,y0:0,y1:90,xTicks:[0,10,20,30,40,50,60],yTicks:[0,30,60,90],
    yFmt:v=>v+"°",xLabel:"time since the attempt started",yLabel:"door opening (median)",
    series:GROUPS.map(g=>({short:g.short,color:g.color,pts:crop(D.curves.door[g.key])})),
    tipHead:t=>`At ${t} s`,tipFmt:p=>p[1].toFixed(0)+"°"});
  const S=D.steps, f=v=>v===null||v===undefined?"-":(+v).toFixed(1);
  table("stepTable",["Outcome","Attempts","Turned the handle","...at (median)","Door started moving","...at (median)"],
    GROUPS.map(g=>[g.name,S[g.key].n,`${S[g.key].lever_turned} of ${S[g.key].n}`,f(S[g.key].lever_t)+" s",`${S[g.key].door_moved} of ${S[g.key].n}`,f(S[g.key].door_t)+" s"]),[1]);
  const kAll=D.curves.door.stalled.map(p=>p[0]);
  table("doorTable",["Time","Opened: door","Got stuck: door","Never pulled: door"],
    kAll.filter((t,i)=>i%2===0).map(t=>[t+" s",...GROUPS.map(g=>{const p=D.curves.door[g.key].find(q=>q[0]===t);return p?p[1].toFixed(0)+"°":"-";})]),[1,2,3]);

  legend("warnLegend",GROUPS,"line");
  lineChart("warnChart",{aria:"Median SAFE warning level over time for each outcome group",
    x0:0,x1:XMAX,y0:0,y1:1,xTicks:[0,10,20,30,40,50,60],yTicks:[0,.25,.5,.75,1],
    yFmt:v=>v.toFixed(2),xLabel:"time since the attempt started",yLabel:"warning level (median)",
    shade:[12.5,20],shadeLabel:"warnings start to split",
    endLabels:false,  // lines converge at the right edge: legend + tooltip carry identity
    series:GROUPS.map(g=>({short:g.short,color:g.color,pts:crop(D.curves.warning[g.key])})),
    tipHead:t=>`At ${t} s`,tipFmt:p=>p[1].toFixed(2)});
  table("warnTable",["Time","Opened","Got stuck","Never pulled"],
    D.curves.warning.stalled.filter((p,i)=>i%2===0).map(p=>[p[0]+" s",...GROUPS.map(g=>{const q=D.curves.warning[g.key].find(r=>r[0]===p[0]);return q?q[1].toFixed(2):"-";})]),[1,2,3]);

  const TG=[{key:"never",short:"Never pulled",name:"Never pulled vs opened",color:"--s-never"},{key:"stalled",short:"Got stuck",name:"Got stuck vs opened",color:"--s-stalled"}];
  legend("tellLegend",TG,"line");
  lineChart("tellChart",{aria:"Tell-apart score over time",x0:0,x1:D.fair_until,y0:.4,y1:1,
    xTicks:[0,5,10,15,20,25,30].filter(v=>v<=D.fair_until),yTicks:[.4,.5,.6,.7,.8,.9,1],yFmt:v=>pct(v)+"%",
    xLabel:"time since the attempt started",yLabel:"tell-apart score",ref:.5,refLabel:"coin flip",
    shade:[12.5,20],shadeLabel:"warnings start to split",
    series:TG.map(g=>({short:g.short,color:g.color,pts:D.tell[g.key]})),
    tipHead:t=>`At ${t} s`,tipFmt:p=>pct(p[1])+"%"});
  table("tellTable",["Time","Never pulled vs opened","Got stuck vs opened","Door angle alone: got stuck vs opened"],
    D.tell.never.map((p,i)=>[p[0]+" s",pct(p[1])+"%",pct(D.tell.stalled[i][1])+"%",pct(D.door_tell[i][1])+"%"]),[1,2,3]);

  exampleCharts();
  phaseChart();
  if(D.replan){
    const A=D.replan.arms, P=D.replan.paired, keys=Object.keys(A), sr=successRows(A,keys,"alarm","t1");
    barChart("replanChart",sr.rows,{max:sr.max,step:10,fmt:v=>v+"%",aria:"Share of attempts that opened the door, with and without re-planning",
      axis:"attempts that opened the door (whisker: likely range)",axisNarrow:"opened the door"});
    table("replanTable",["Setup","Opened the door","Likely range","Got stuck","Never pulled","Extra plans per attempt"],
      keys.map(k=>{const r=A[k]; return [lab(k,"t1"),`${r.n_success} of ${r.n} (${pct(r.sr)}%)`,`${pct(r.sr_ci[0])}–${pct(r.sr_ci[1])}%`,
        r.groups.stalled,r.groups.never,r.extra_inferences_per_episode.toFixed(0)];}),[1,3,4,5]);
    table("replanPairTable",["Same cabinet position, both setups","Both opened","Only with re-planning","Only without","Chance it is luck (McNemar p)"],
      Object.keys(P).map(k=>{const q=P[k]; return [lab(k,"t1"),q.both_success,q.only_arm_success,q.only_baseline_success,q.mcnemar_p.toFixed(2)];}),[1,2,3,4]);
  }
  if(D.skip){
    const A=D.skip.arms, keys=["baseline","fixed25","skip"].filter(k=>A[k]), sr=successRows(A,keys,"skip","t2");
    barChart("skipChart",sr.rows,{max:sr.max,step:10,fmt:v=>v+"%",aria:"Share of attempts that opened the door for three planning setups",
      axis:"attempts that opened the door (whisker: likely range)",axisNarrow:"opened the door"});
    const pmax=Math.ceil(Math.max(...keys.map(k=>A[k].inferences_per_sim_min))/10)*10+10;
    barChart("skipCostChart",keys.map(k=>({label:lab(k,"t2"),value:A[k].inferences_per_sim_min,emph:k==="skip",
      valueLabel:`${Math.round(A[k].inferences_per_sim_min)}`,tip:[{value:A[k].inferences_per_sim_min.toFixed(1),label:"plans per minute"}]})),
      {max:pmax,step:10,fmt:v=>String(v),aria:"Plans made per minute for three planning setups",axis:"plans made per minute (fewer = cheaper)",axisNarrow:"plans per minute"});
    table("skipTable",["Setup","Opened the door","Likely range","Plans per minute","Time preparing images, per minute","Time making plans, per minute"],
      keys.map(k=>{const r=A[k]; return [lab(k,"t2"),`${r.n_success} of ${r.n} (${pct(r.sr)}%)`,`${pct(r.sr_ci[0])}–${pct(r.sr_ci[1])}%`,
        r.inferences_per_sim_min.toFixed(0),r.per_step_gpu_s_per_sim_min.toFixed(1)+" s",r.inference_gpu_s_per_sim_min.toFixed(1)+" s"];}),[1,3,4,5]);
  }
  table("phaseTable",["Step","Tell-apart score","Successful attempts","Failed attempts"],D.phases.map(r=>[r.label,pct(r.auroc)+"%",r.n_s,r.n_f]),[1,2,3]);

  const s=D.setup;
  table("techTable",["Item","Value"],[
    ["Policy",`pi05, run ${s.run}, checkpoint ${s.checkpoint}`],
    ["Task",`${s.task} ("${s.prompt}")`],
    ["Simulator","IsaacLab release/3.0.0 @ 8b67eb208, Isaac Sim 6.1.0.0, headless RTX cameras"],
    ["Attempts",`${D.n} (7 GPUs x 40), ${s.horizon_s} s horizon at ${s.hz} Hz, cabinet jitter ${s.jitter}`],
    ["Decisions",`one action chunk per ${s.n_action_steps} control steps (${D.decision_every_s} s), ${s.denoise_steps} flow-matching steps`],
    ["SAFE input",s.feat],
    ["SAFE-LSTM (used)",`lr ${s.lstm_lr}, lambda_reg ${s.lstm_reg}; out-of-fold AUROC ${s.lstm_auroc.toFixed(3)} at the shortest attempt's end`],
    ["SAFE-MLP (not used)",`best out-of-fold AUROC ${s.mlp_auroc.toFixed(3)}; collapsed to near-constant per-step output (always-fail)`],
    ["Success rate",`${D.n_success}/${D.n} = ${(100*D.sr).toFixed(1)}% (95% Wilson ${(100*D.sr_ci[0]).toFixed(1)}-${(100*D.sr_ci[1]).toFixed(1)}%)`],
    ...(D.replan?[["Re-plan-on-warning test",`${D.replan.n_common_seeds} seeds per group (30000 block), paired by seed; on a SAFE alarm the chunk is cut to 10 steps (0.5 s) until the next regular decision. Online detector AUROC on these unseen seeds: ${D.replan.online_detection_baseline.auroc_20s.toFixed(2)} at 20 s, ${D.replan.online_detection_baseline.auroc_30s.toFixed(2)} at 30 s. McNemar p ${D.replan.paired.alarm.mcnemar_p.toFixed(2)}`]]:[]),
    ...(D.skip?[["Skip-a-plan test",`${D.skip.n_common_seeds} seeds per setup (30000 block). "Every 1.25 s" = chunk cut to 25 steps; skipping = run the full 50-step chunk when the critical index at the 2.5 s grid inference is <= 0.01 (skipped ${pct(1-D.skip.arms.skip.triggers_per_grid_inference)}% of windows). McNemar p vs every 1.25 s: ${D.skip.paired.skip.mcnemar_p.toFixed(2)}; every 2.5 s vs every 1.25 s: ${D.skip.paired.baseline.mcnemar_p.toFixed(2)}. Image-prep time estimated from the median step.`]]:[]),
    ["Pull speed",`median ${D.pull_speed.success.toFixed(2)} vs ${D.pull_speed.stalled.toFixed(2)} deg/s over the first 10 s after the door passes 5 deg (n=${D.pull_speed.n_success} / ${D.pull_speed.n_stalled})`],
  ]);
}
renderAll();
let rt; addEventListener("resize",()=>{clearTimeout(rt); rt=setTimeout(renderAll,150);});
})();
</script>
</body>
</html>
"""


def replan_section(r: dict) -> str:
    """Test 1: re-plan more often when the warning comes on (baseline vs alarm)."""
    b, a = r["arms"][r["baseline"]], r["arms"]["alarm"]
    q, od = r["paired"]["alarm"], r["online_detection_baseline"]
    nv = q["never_pulled"]
    return f"""<section>
  <h2>Test 1: Re-plan when the warning light comes on</h2>
  <p>Normally the robot makes a new plan every 2.5 seconds. In this test, when SAFE's warning goes up,
  the robot makes a new plan every half second instead. We tried {a['n']} cabinet positions with this change,
  and the same {b['n']} without it.</p>
  <div class="chart" id="replanChart"></div>
  <div class="callout"><b>It did not help.</b> With the change, {a['n_success']} of {a['n']} attempts opened the door ({pct(a['sr'])}%).
  Without it, {b['n_success']} of {b['n']} did ({pct(b['sr'])}%). A gap this small can happen by luck.</div>
  <p><b>Why not?</b> The robot asks the same controller the same question, so it gets about the same answer.
  The warning also comes on too often: in {od['alarm_before_35s']} of {b['n']} attempts, including many that would have worked.</p>
  <p>To save a failing attempt, the robot has to <b>do something different</b>, such as grab the handle again or let a person
  take over. Thinking again is not enough.</p>
  <details class="data"><summary>Show the numbers</summary><table id="replanTable"></table><table id="replanPairTable"></table>
    <p class="ink2">Attempts that never pulled went from {nv['baseline']} to {nv['arm']}. That could also be luck.
    In the {q['replays_baseline_until_trigger']} attempts that ran exactly the same until the warning, none went from failing to working.
    With {q['n_pairs']} attempts per setup, only a gain of about 13 points or more would have stood out from luck.</p></details>
</section>
"""


def skip_section(r: dict) -> str:
    """Test 2: skip plans while SAFE sees no new risk (every 1.25 s, with skipping, every 2.5 s)."""
    A = r["arms"]
    t, f, k = A["baseline"], A["fixed25"], A["skip"]
    saved = 1 - k["inferences_per_sim_min"] / f["inferences_per_sim_min"]
    img = t["per_step_gpu_s_per_sim_min"] / (t["per_step_gpu_s_per_sim_min"] + t["inference_gpu_s_per_sim_min"])
    return f"""<section>
  <h2>Test 2: Skip plans when nothing is going wrong</h2>
  <p>Making a plan is the controller's most expensive job. The idea: if SAFE sees no new risk, keep the current plan
  a little longer and skip the next one. This can only save something if planning more often helps.
  So we compared three setups on the same {r['n_common_seeds']} cabinet positions:</p>
  <ul>
    <li><b>Every 2.5 s</b>: today's setup.</li>
    <li><b>Every 1.25 s</b>: twice as many plans.</li>
    <li><b>Every 1.25 s, with skipping</b>: skip a plan when SAFE sees no new risk.</li>
  </ul>
  <h3>How often the door opened</h3>
  <div class="chart" id="skipChart"></div>
  <h3>How many plans the controller made</h3>
  <div class="chart" id="skipCostChart"></div>
  <div class="callout"><b>Skipping worked, but there was nothing to save.</b>
  Skipping cut {pct(saved)}% of the plans ({k['inferences_per_sim_min']:.0f} instead of {f['inferences_per_sim_min']:.0f} per minute)
  and opened the door at least as often. But planning every 1.25 s was no better than today's every 2.5 s
  ({pct(f['sr'])}% vs {pct(t['sr'])}%). Today's setup already makes the fewest plans ({t['inferences_per_sim_min']:.0f} per minute).
  So the cheapest choice is to keep today's setup.</div>
  <p><b>Where the computer time really goes.</b> Making plans is only about {pct(1 - img)}% of the controller's computer time.
  The other {pct(img)}% goes to preparing camera images 20 times a second, even when no new plan is needed.
  Preparing images only when a new plan is made would save more than any skipping.</p>
  <details class="data"><summary>Show the numbers</summary><table id="skipTable"></table>
    <p class="ink2">The skipping setup opened the door most often ({pct(k['sr'])}%), but with {k['n']} attempts per setup that gap can be luck.
    SAFE skipped the extra plan {pct(1 - k['triggers_per_grid_inference'])}% of the time.
    Computer time was measured on shared GPUs, so treat it as a rough split.</p></details>
</section>
"""


def pct(x: float) -> int:
    return round(100 * x)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fa-dir", required=True, help="Artifact root with collect/, analysis/, analysis_lstm/")
    p.add_argument("--out", required=True)
    p.add_argument("--date", default=None, help="Date shown on the page (default: today)")
    args = p.parse_args()

    import datetime
    d = build_data(Path(args.fa_dir).expanduser())
    date = args.date or datetime.date.today().strftime("%B %Y")
    S = d["steps"]
    sp_s, sp_f = d["pull_speed"]["success"], d["pull_speed"]["stalled"]
    subs = {
        "__DATE__": date,
        "__N__": str(d["n"]), "__NS__": str(d["n_success"]),
        "__SR__": str(round(100 * d["sr"])),
        "__SRLO__": f"{100 * d['sr_ci'][0]:.0f}", "__SRHI__": f"{100 * d['sr_ci'][1]:.0f}",
        "__DT__": f"{d['decision_every_s']:g}",
        "__DECISIONS__": str(int(d["setup"]["horizon_s"] / d["decision_every_s"])),
        "__HORIZON__": f"{d['setup']['horizon_s']:g}",
        "__LEVER_T__": f"{S['success']['lever_t']:.0f}",
        "__DOOR_T__": f"{S['success']['door_t']:.0f}",
        "__SUCC_T__": f"{S['success']['success_t']:.0f}",
        "__SPEEDUP__": f"{100 * (sp_s / sp_f - 1):.0f}",
        "__SP_S__": f"{sp_s:.1f}", "__SP_F__": f"{sp_f:.1f}",
        "__STUCK_T__": f"{S['stalled']['stuck_t']:.0f}",
        "__STUCK_DEG__": f"{S['stalled']['max_door_median']:.0f}",
        "__NEVER__": str(d["groups"]["never"]), "__NEVER_NOLEVER__": str(d["never_no_lever"]),
        "__T_N20__": f"{100 * d['tell_never_20']:.0f}", "__T_N30__": f"{100 * d['tell_never_30']:.0f}",
        "__T_S20__": f"{100 * d['tell_stalled_20']:.0f}", "__T_S30__": f"{100 * d['tell_stalled_30']:.0f}",
        "__DOOR_T25__": f"{100 * d['door_tell_25']:.0f}",
        "__FAIR__": f"{d['fair_until']:g}",
        "__NFAIL__": str(d["n"] - d["n_success"]),
        "__EP_F__": f"{d['early_pull']['failure']:+.3f}", "__EP_S__": f"{d['early_pull']['success']:+.3f}",
        "__EP_RATIO__": f"{d['early_pull']['failure'] / d['early_pull']['success']:.0f}" if d['early_pull']['success'] > 0 else "many",
    }
    subs["__REC_COMPUTE__"] = ("""<li><b>Cut wasted computer time.</b> Prepare camera images only when the controller makes a new plan.
    That would save most of its computer time. Skipping plans with SAFE saves nothing today.</li>""" if d["skip"] else "")
    subs["__REPLAN_SECTION__"] = (replan_section(d["replan"]) if d["replan"] else "") + (skip_section(d["skip"]) if d["skip"] else "")
    html = PAGE
    for k, v in subs.items():
        html = html.replace(k, v)
    html = html.replace("__DATA__", json.dumps(d, separators=(",", ":")).replace("</", "<\\/"))
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f"[report] wrote {out} ({len(html) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
