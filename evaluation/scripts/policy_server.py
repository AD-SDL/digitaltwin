# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Serve a trained LeRobot policy (pi05 / smolvla / groot) over a loopback socket.

Runs in the **lerobot venv** -- it needs transformers, which the IsaacLab venv
cannot import (see ``eval_wire`` for the why). The sim-side client is
``eval_rollouts.py``.

The server owns all policy-side timing. It reports, per request:

``forward_ms``     wall time of ``policy.select_action`` alone
``pre_ms``         observation -> tensors -> preprocessor pipeline
``post_ms``        postprocessor pipeline (unnormalize etc.)
``gpu_ms``         device time for the whole inference, via CUDA events
``replan``         True when this step ran a fresh action-chunk inference
                   rather than popping a cached step from the chunk queue

That ``replan`` flag matters for action-chunking policies: pi05 with
``n_action_steps=50`` pays a ~160 ms chunk inference once every 50 control
steps and ~5 ms on the other 49, so a single mean latency would describe
neither. Reporting the two populations separately is the whole point.

Example::

    ~/repo/lerobot/.venv/bin/python -I \
      evaluation/scripts/policy_server.py \
      --checkpoint /data1/yongho/models/242000/pretrained_model \
      --device cuda:1 --port 5557
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_wire import DEFAULT_PORT, recv_msg, send_msg  # noqa: E402

# Matches the LeRobot feature names written by convert_to_lerobot_parallel.py.
STATE_KEY = "observation.state"
IMAGE_KEYS = (
    "observation.images.chest",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)


def _reduce_idx_rel(a: np.ndarray, cmd) -> np.ndarray:
    """SAFE's ``process_tensor_idx_rel``: collapse axis -2 by a relative index, mean, or concat."""
    if isinstance(cmd, (int, float)) and not isinstance(cmd, bool):
        return a[..., round((a.shape[-2] - 1) * float(cmd)), :]
    if cmd == "mean":
        return a.mean(axis=-2)
    if cmd == "concat":
        return a.reshape(*a.shape[:-2], -1)
    if isinstance(cmd, str) and cmd.startswith("concat-") and cmd[7:].isdigit():
        idx = np.round(np.linspace(0, a.shape[-2] - 1, int(cmd[7:]))).astype(int)
        return a[..., idx, :].reshape(*a.shape[:-2], -1)
    raise ValueError(f"unsupported SAFE index spec {cmd!r}")


class SafeDetector:
    """Online SAFE failure score from a detector exported by
    failure_analysis/scripts/critical_index.py (safe_detector.pt + .json)."""

    def __init__(self, path: Path):
        path = Path(path).expanduser()
        self.model = torch.jit.load(str(path), map_location="cpu").eval()
        self.meta = json.loads(path.with_suffix(".json").read_text())
        m = self.meta
        self.mean = None if m.get("norm_mean") is None else torch.tensor(m["norm_mean"])
        self.std = None if m.get("norm_std") is None else torch.tensor(m["norm_std"])
        self.reset()

    def reset(self) -> None:
        self.history: list[torch.Tensor] = []
        self.prev = float(self.meta.get("s0_ref", 0.0))

    @torch.no_grad()
    def update(self, pre_velocity: np.ndarray) -> dict:
        """pre_velocity: (n_denoise, chunk, width) float16 for one chunk inference."""
        x = _reduce_idx_rel(pre_velocity, self.meta["horizon_idx_rel"])  # (n_denoise, width)
        x = torch.from_numpy(_reduce_idx_rel(x, self.meta["diff_idx_rel"]).astype(np.float32))
        if self.mean is not None:
            x = (x - self.mean) / self.std
        self.history.append(x)
        score = float(self.model(torch.stack(self.history)[None])[0, -1])
        crit = score - self.prev
        self.prev = score
        return {"safe_k": len(self.history) - 1, "safe_score": score, "safe_critical_index": crit,
                "safe_alarm": bool(crit > self.meta.get("onset_threshold", float("inf")))}


class FeatureRecorder:
    """Capture pi05's action-expert hidden state at every denoise step.

    The tensor fed into ``action_out_proj`` is the last hidden state of the
    Gemma-300M action expert over the action-chunk tokens, shape
    ``(B, chunk_size, width)``. It is called once per flow-matching step, so one
    chunk inference yields ``(num_inference_steps, chunk_size, width)`` -- the
    same ``pre_velocity`` feature SAFE (vla-safe/SAFE, ``failure_prob/data/pizero.py``)
    reads from openpi pi0 rollouts. Captured via hooks; lerobot is not patched.

    With ``out_dir``, one ``episode_NNN.npz`` per episode is written on the
    client's ``flush``:
      pre_velocity  (n_infer, n_denoise, chunk, width) float16
      actions       (n_infer, chunk, action_dim)        float32, normalized model output
      ctrl_step     (n_infer,)                           control step that triggered the inference
      safe_score, safe_critical_index (n_infer,)         only with a detector
    With ``detector``, every chunk inference is also scored online (``self.last``).

    Only inferences on the regular replan grid (``ctrl_step % n_action_steps == 0``)
    are scored and recorded, so the detector sees the cadence it was trained on.
    Extra inferences from ``--replan-on`` (reactive replanning) are counted in
    ``n_extra`` but skipped.
    """

    def __init__(self, policy, out_dir: Path | None = None, detector: SafeDetector | None = None):
        model = getattr(policy, "model", None)
        if model is None or not hasattr(model, "action_out_proj"):
            raise RuntimeError(f"feature capture supports pi0/pi05 only (no model.action_out_proj on {type(policy)})")
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.detector = detector
        self.grid = int(policy.config.n_action_steps)
        self._denoise: list[torch.Tensor] = []
        self.clear()
        model.action_out_proj.register_forward_pre_hook(self._hook)

        orig = policy.predict_action_chunk  # select_action calls self.predict_action_chunk

        def predict_action_chunk(batch, **kwargs):
            self._denoise = []
            actions = orig(batch, **kwargs)
            self._commit(actions)
            return actions

        policy.predict_action_chunk = predict_action_chunk

    def clear(self) -> None:
        self.ctrl_step = 0
        self.n_extra = 0
        self.last: dict = {}
        self._feats, self._actions, self._steps, self._scores, self._crit = [], [], [], [], []
        if self.detector:
            self.detector.reset()

    def _hook(self, _module, args) -> None:
        self._denoise.append(args[0][0].detach().to(torch.float16))  # (chunk, width), stays on GPU

    def _commit(self, actions: torch.Tensor) -> None:
        if self.ctrl_step % self.grid:  # off-grid reactive replan: not scored, not recorded
            self._denoise = []
            self.last = {}
            self.n_extra += 1
            return
        pv = torch.stack(self._denoise).cpu().numpy()
        self._denoise = []
        if self.detector:
            self.last = self.detector.update(pv)
            self._scores.append(self.last["safe_score"])
            self._crit.append(self.last["safe_critical_index"])
        if self.out_dir:
            self._feats.append(pv)
            self._actions.append(actions[0].detach().to("cpu", torch.float32).numpy())
        self._steps.append(self.ctrl_step)

    def flush(self, episode: int, seed) -> dict:
        n = len(self._steps)
        path = None
        if self.out_dir and n:
            path = self.out_dir / f"episode_{int(episode):03d}.npz"
            extra = {"safe_score": np.asarray(self._scores, np.float32),
                     "safe_critical_index": np.asarray(self._crit, np.float32)} if self.detector else {}
            np.savez(path, pre_velocity=np.stack(self._feats), actions=np.stack(self._actions),
                     ctrl_step=np.asarray(self._steps, dtype=np.int32),
                     seed=np.int64(-1 if seed is None else seed), **extra)
        n_extra = self.n_extra
        self.clear()
        return {"kind": "flush_ok", "path": str(path) if path else None, "n_infer": n, "n_extra": n_extra}


def _build_policy(args):
    """Load the checkpoint plus its pre/post-processor pipelines."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    ckpt = str(Path(args.checkpoint).expanduser())

    cfg = PreTrainedConfig.from_pretrained(ckpt)
    cfg.device = args.device
    # Replan horizon and flow-matching denoise steps are the two knobs worth
    # sweeping at eval time; both change latency AND behaviour, so they are
    # recorded into the run manifest by the client.
    if args.n_action_steps is not None:
        cfg.n_action_steps = args.n_action_steps
    if args.num_inference_steps is not None and hasattr(cfg, "num_inference_steps"):
        cfg.num_inference_steps = args.num_inference_steps

    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(ckpt, config=cfg)
    policy.eval()
    policy.to(args.device)

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": args.device}},
    )
    return cfg, policy, preprocessor, postprocessor


def _reactive_replan(state: dict, args, policy, step: int) -> dict:
    """Replan early after a trigger (``--replan-on``).

    Called right after a chunk inference at control step ``step``. On a grid
    inference (``step % n_action_steps == 0``) decide whether to trigger:

      alarm        SAFE alarm (critical index > the detector's onset threshold)
      random       coin flip with ``--replan-prob`` (control arm)
      always       every window (= a fixed ``--replan-steps`` horizon, SAFE still
                   scored on the n_action_steps grid)
      index_above  critical index > ``--replan-threshold``; otherwise the whole
                   chunk runs and the window's extra inferences are skipped

    While triggered, every chunk is cut to ``--replan-steps`` actions, so pi05
    replans every ``--replan-steps`` until the next grid step. The grid itself
    never moves.
    """
    if not args.replan_on:
        return {}
    grid = int(policy.config.n_action_steps)
    rec = state["recorder"]
    if step % grid == 0:
        if args.replan_on == "alarm":
            trigger = bool(rec.last.get("safe_alarm", False))
        elif args.replan_on == "always":
            trigger = True
        elif args.replan_on == "index_above":
            trigger = bool(rec.last.get("safe_critical_index", float("inf")) > args.replan_threshold)
        else:
            trigger = bool(state["trigger_rng"].random() < args.replan_prob)
        state["reactive_until"] = step + grid if trigger else -1
    if step >= state.get("reactive_until", -1):
        return {"reactive": False}
    keep = min(args.replan_steps, state["reactive_until"] - step) - 1  # one action already popped
    queue = policy._action_queue
    while len(queue) > keep:
        queue.pop()
    return {"reactive": True}


def _handle_conn(conn: socket.socket, state: dict, args) -> None:
    from lerobot.policies.utils import prepare_observation_for_inference

    cfg = state["cfg"]
    policy = state["policy"]
    pre = state["pre"]
    post = state["post"]
    device = torch.device(args.device)
    is_cuda = device.type == "cuda"

    while True:
        try:
            meta, arrays = recv_msg(conn)
        except (ConnectionError, OSError):
            return

        kind = meta.get("kind")

        if kind == "ping":
            send_msg(conn, {"kind": "pong", "policy_type": cfg.type,
                            "checkpoint": str(args.checkpoint),
                            "n_action_steps": int(cfg.n_action_steps),
                            "chunk_size": int(getattr(cfg, "chunk_size", cfg.n_action_steps)),
                            "num_inference_steps": int(getattr(cfg, "num_inference_steps", -1)),
                            "device": str(args.device)})
            continue

        if kind == "flush":
            rec = state.get("recorder")
            send_msg(conn, rec.flush(meta.get("episode", 0), meta.get("seed")) if rec
                     else {"kind": "flush_ok", "path": None, "n_infer": 0})
            continue

        if kind == "reset":
            # Drop the cached action chunk so no episode inherits the previous
            # episode's plan. Without this the first ~50 steps of every episode
            # after the first replay a stale chunk.
            policy.reset()
            if state.get("recorder"):
                state["recorder"].clear()
            state["reactive_until"] = -1

            # Seed the global torch RNG per episode. Flow matching draws its
            # x_1 sample through `torch.normal` with no explicit generator
            # (lerobot/policies/common/flow_matching.py::sample_noise), so
            # without this two runs over identical scene seeds still diverge --
            # observed as the same episode reaching 42.6 deg on one run and
            # 51.6 deg on the next. Seeding here makes episode i reproducible
            # while still giving each episode a different noise draw.
            seed = meta.get("seed")
            # Random-trigger control arm: its own RNG, so the torch RNG (and
            # with it the flow-matching noise) is untouched by the coin flips.
            state["trigger_rng"] = np.random.default_rng(None if seed is None else int(seed) + 7_777_777)
            if seed is not None and not args.no_policy_seed:
                torch.manual_seed(int(seed))
                if is_cuda:
                    torch.cuda.manual_seed_all(int(seed))

            if is_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            send_msg(conn, {"kind": "reset_ok", "seeded": seed if not args.no_policy_seed else None})
            continue

        if kind == "shutdown":
            send_msg(conn, {"kind": "bye"})
            state["stop"].set()
            return

        if kind != "observe":
            send_msg(conn, {"kind": "error", "error": f"unknown kind {kind!r}"})
            continue

        # ---- inference -------------------------------------------------
        obs = {STATE_KEY: arrays[STATE_KEY].astype(np.float32)}
        for key in IMAGE_KEYS:
            if key in arrays:
                obs[key] = arrays[key]

        # A fresh chunk is computed exactly when the queue is empty.
        queue = getattr(policy, "_action_queue", None)
        replan = queue is None or len(queue) == 0

        if is_cuda:
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        t_start = time.perf_counter()
        with torch.inference_mode():
            if is_cuda:
                ev0.record()
            tensor_obs = prepare_observation_for_inference(
                obs, device, meta.get("task", ""), meta.get("robot_type", "")
            )
            tensor_obs = pre(tensor_obs)
            t_pre = time.perf_counter()

            rec = state.get("recorder")
            step = rec.ctrl_step if rec is not None else -1
            action = policy.select_action(tensor_obs)
            t_fwd = time.perf_counter()
            reactive = _reactive_replan(state, args, policy, step) if replan and rec is not None else {}
            if rec is not None:
                rec.ctrl_step += 1

            action = post(action)
            if is_cuda:
                ev1.record()
        action_np = action.detach().to("cpu", torch.float32).numpy()
        t_end = time.perf_counter()

        gpu_ms = -1.0
        if is_cuda:
            torch.cuda.synchronize(device)
            gpu_ms = ev0.elapsed_time(ev1)

        timings = {
            "kind": "action",
            "replan": bool(replan),
            "pre_ms": 1e3 * (t_pre - t_start),
            "forward_ms": 1e3 * (t_fwd - t_pre),
            "post_ms": 1e3 * (t_end - t_fwd),
            "server_ms": 1e3 * (t_end - t_start),
            "gpu_ms": gpu_ms,
        }
        if replan and rec is not None:
            timings["on_grid"] = step % rec.grid == 0
            timings.update(rec.last)
            timings.update(reactive)
        if is_cuda:
            timings["vram_alloc_gib"] = torch.cuda.memory_allocated(device) / 2**30
            timings["vram_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30

        send_msg(conn, timings, {"action": action_np})


def main() -> int:
    p = argparse.ArgumentParser(description="Serve a LeRobot policy over loopback TCP.")
    p.add_argument("--checkpoint", required=True,
                   help="Path to the checkpoint's pretrained_model/ directory.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--n-action-steps", type=int, default=None,
                   help="Override the replan horizon (chunk steps consumed before re-inferring).")
    p.add_argument("--num-inference-steps", type=int, default=None,
                   help="Override flow-matching denoise steps (pi0/pi05 only).")
    p.add_argument("--no-policy-seed", action="store_true",
                   help="Do not seed the torch RNG per episode. Flow-matching noise then "
                        "varies run to run, so rollouts stop being reproducible.")
    p.add_argument("--record-features", default=None, metavar="DIR",
                   help="Save pi0/pi05 action-expert hidden states per chunk inference to "
                        "DIR/episode_NNN.npz (SAFE failure-detector input). The client must "
                        "send a 'flush' at each episode end (eval_rollouts.py --record-features).")
    p.add_argument("--safe-detector", default=None, metavar="PT",
                   help="Score every chunk inference online with a SAFE detector exported by "
                        "failure_analysis/scripts/critical_index.py (safe_detector.pt, .json alongside). "
                        "Adds safe_score / safe_critical_index / safe_alarm to replan responses.")
    p.add_argument("--replan-on", choices=("alarm", "random", "always", "index_above"), default=None,
                   help="Reactive replanning: when a grid inference triggers, replan every --replan-steps "
                        "until the next grid inference instead of running the whole chunk. Trigger on a SAFE "
                        "alarm, a coin flip (--replan-prob), always (fixed short horizon), or a critical index "
                        "above --replan-threshold (skip inferences while it is low). Needs --safe-detector.")
    p.add_argument("--replan-steps", type=int, default=10,
                   help="Actions executed per chunk while triggered (default 10 = 0.5 s at 20 Hz).")
    p.add_argument("--replan-prob", type=float, default=0.06,
                   help="Per-grid-inference trigger probability for --replan-on random.")
    p.add_argument("--replan-threshold", type=float, default=0.01,
                   help="Critical-index threshold for --replan-on index_above.")
    p.add_argument("--ready-file", default=None,
                   help="Touch this path once the model is loaded and the socket is listening.")
    args = p.parse_args()
    if args.replan_on and not args.safe_detector:
        p.error("--replan-on needs --safe-detector (the grid inferences are still scored)")
    if args.replan_on and args.replan_steps < 1:
        p.error("--replan-steps must be >= 1")

    print(f"[server] loading {args.checkpoint} onto {args.device} ...", flush=True)
    t0 = time.time()
    cfg, policy, pre, post = _build_policy(args)
    load_s = time.time() - t0
    print(f"[server] loaded {cfg.type} in {load_s:.1f}s "
          f"(n_action_steps={cfg.n_action_steps}, "
          f"num_inference_steps={getattr(cfg, 'num_inference_steps', 'n/a')})", flush=True)

    state = {"cfg": cfg, "policy": policy, "pre": pre, "post": post, "stop": threading.Event()}
    if args.record_features or args.safe_detector:
        detector = SafeDetector(Path(args.safe_detector)) if args.safe_detector else None
        out = Path(args.record_features).expanduser() if args.record_features else None
        state["recorder"] = FeatureRecorder(policy, out, detector)
        print(f"[server] action-expert features: record -> {out}, SAFE detector -> {args.safe_detector}", flush=True)
    if args.replan_on:
        print(f"[server] reactive replanning: on {args.replan_on} -> every {args.replan_steps} steps "
              f"until the next grid inference"
              + (f" (p={args.replan_prob})" if args.replan_on == "random" else "")
              + (f" (threshold={args.replan_threshold})" if args.replan_on == "index_above" else ""),
              flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    srv.settimeout(1.0)
    print(f"[server] listening on {args.host}:{args.port}", flush=True)

    if args.ready_file:
        ready = Path(args.ready_file)
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.write_text(json.dumps({
            "policy_type": cfg.type,
            "device": args.device,
            "checkpoint": str(args.checkpoint),
            "load_s": load_s,
            "n_action_steps": int(cfg.n_action_steps),
            "num_inference_steps": int(getattr(cfg, "num_inference_steps", -1)),
        }))

    try:
        while not state["stop"].is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[server] client {addr} connected", flush=True)
            _handle_conn(conn, state, args)
            conn.close()
            print("[server] client disconnected", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        if args.ready_file:
            Path(args.ready_file).unlink(missing_ok=True)
    print("[server] exit", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
