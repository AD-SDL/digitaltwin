"""Convert collected cabinet rollouts into SAFE's pi0 rollout layout.

SAFE's ``failure_prob/data/pizero.py`` loader (dataset=pizero) reads:

  <out>/env_records/<ep>.pkl          one per episode, natsorted
  <out>/env_records/<ep>.mp4          optional, used only for score-overlay videos
  <out>/policy_records/<i>_meta.pkl   one per chunk inference, natsorted, consumed
                                      in order, model_infer_times per episode

so writing exactly that lets SAFE train with no code changes. Extra keys
(door/lever progress at each inference, seed, shard) ride along in the env
records for critical_index.py.

Usage (any python with numpy, e.g. the SAFE venv):
  python -I failure_analysis/scripts/to_safe_format.py <collect_dir> <safe_data_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

TASK_SUITE = "openarm_cabinet"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("collect_dir", help="Root holding shard_*/ dirs from collect_rollouts.sh (or one run dir).")
    p.add_argument("out_dir", help="SAFE data dir to create (env_records/ + policy_records/).")
    p.add_argument("--pseudo-tasks", type=int, default=10,
                   help="Spread rollouts over this many task_ids (episode %% N). There is only one task, "
                        "but SAFE's train.py evaluates on a held-out 'val_unseen' task split and crashes "
                        "without one; with N=10 it holds out 3 groups (~30%%) of rollouts. 1 = single task.")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    collect = Path(args.collect_dir).expanduser()
    shards = sorted(d for d in collect.glob("shard_*") if d.is_dir()) or [collect]
    out = Path(args.out_dir).expanduser()
    env_dir, pol_dir = out / "env_records", out / "policy_records"
    if env_dir.exists() and any(env_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"{env_dir} is not empty; pass --overwrite")
    for d in (env_dir, pol_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.iterdir():
            f.unlink()

    g_ep, g_inf, n_succ, skipped = 0, 0, 0, 0
    for shard in shards:
        manifest = json.loads((shard / "manifest.json").read_text())
        for line in (shard / "episodes.jsonl").read_text().splitlines():
            rec = json.loads(line)
            feat_path = shard / "features" / f"episode_{rec['episode']:03d}.npz"
            if not feat_path.exists():
                print(f"[skip] {shard.name} ep {rec['episode']}: no {feat_path.name}")
                skipped += 1
                continue
            feats = np.load(feat_path)
            pv, actions, ctrl_step = feats["pre_velocity"], feats["actions"], feats["ctrl_step"]
            trace = rec.get("replan_trace") or {}
            if list(ctrl_step) != list(trace.get("step", ctrl_step)):
                raise SystemExit(f"{feat_path}: ctrl_step does not match replan_trace in episodes.jsonl")

            for i in range(len(pv)):
                with open(pol_dir / f"{g_inf:07d}_meta.pkl", "wb") as fh:
                    pickle.dump({"pre_velocity": pv[i], "actions": actions[i]}, fh, protocol=4)
                g_inf += 1

            env_rec = {
                # keys SAFE's pizero loader requires
                "model_infer_times": int(len(pv)),
                "task_suite_name": TASK_SUITE,
                "task_id": g_ep % args.pseudo_tasks,
                "task_description": manifest.get("task_prompt", ""),
                "episode_idx": g_ep,
                "episode_success": bool(rec["success"]),
                "replan_steps": int(manifest["server"]["n_action_steps"]),
                # extras for critical_index.py
                "source": {"shard": shard.name, "episode": rec["episode"], "seed": rec["seed"]},
                "control_hz": manifest["control_hz"],
                "steps": rec["steps"],
                "success_step": rec["success_step"],
                "max_door_angle_deg": rec["max_door_angle_deg"],
                "max_lever_angle_deg": rec.get("max_lever_angle_deg"),
                "infer_step": np.asarray(ctrl_step, dtype=np.int32),
                "infer_door_deg": np.asarray(trace.get("door_deg", []), dtype=np.float32),
                "infer_lever_deg": np.asarray(trace.get("lever_deg", []), dtype=np.float32),
                "infer_grasped": np.asarray(trace.get("grasped", []), dtype=bool),
            }
            stem = env_dir / f"ep_{g_ep:05d}"
            with open(f"{stem}.pkl", "wb") as fh:
                pickle.dump(env_rec, fh, protocol=4)
            video = shard / "videos" / f"episode_{rec['episode']:03d}.mp4"
            if video.exists():
                os.symlink(video.resolve(), f"{stem}.mp4")
            g_ep += 1
            n_succ += int(rec["success"])

    print(f"[to_safe] {g_ep} episodes ({n_succ} success, {g_ep - n_succ} fail), "
          f"{g_inf} inferences, {skipped} skipped -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
