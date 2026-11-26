"""Scripted, model-free policy: a generic time-based routine driven only by proprio joint_pos.

No weights are loaded (anything mounted at /weights is ignored). The routine is task-agnostic:
  phase 1 (steps 0..READY_STEPS-1): P-controller toward a fixed "ready" joint pose, gripper open;
  phase 2: hold the ready pose and cycle the gripper slowly open/closed.

Episode handling: the contract has no reset hook (no /episode_start); act() must be a pure
function of the request envelope. The script clock is therefore the envelope's own `step`
field, which restarts at 0 every episode, so a new episode automatically restarts the
script. A new `episode_id` is also tracked for logging only; it never changes the output.
"""
from __future__ import annotations

import math
from typing import Any

from rc_sdk.policy import Policy

MAX_JOINT_DELTA = 0.05
READY_POSE = [0.0, -1.2, 1.2, -1.57, -1.57, 0.0]  # generic arm "ready" posture (rad)
GAIN = 0.2
READY_STEPS = 60
GRIPPER_PERIOD = 80  # steps per full open/close cycle


def _finite(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if v == v and abs(v) != float("inf") else 0.0


def _joint_pos(obs: dict[str, Any]) -> list[float]:
    proprio = obs.get("proprio") if isinstance(obs.get("proprio"), dict) else {}
    raw = proprio.get("joint_pos")
    values = [_finite(v) for v in (raw if isinstance(raw, (list, tuple)) else [])[:6]]
    return values + [0.0] * (6 - len(values))


def _step(obs: dict[str, Any]) -> int:
    try:
        return max(0, int(obs.get("step", 0)))
    except (TypeError, ValueError):
        return 0


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


class ScriptedPolicy(Policy):
    def load(self) -> None:
        self._episode_id = None  # logging only; weights at /weights are intentionally ignored
        print("[scripted] no model to load; /weights ignored", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id = obs.get("episode_id")
        if episode_id != getattr(self, "_episode_id", None):
            self._episode_id = episode_id  # new episode: script clock is obs['step'], already at 0
        t = _step(obs)
        q = _joint_pos(obs)
        values = [_clip(GAIN * (target - cur), -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
                  for target, cur in zip(READY_POSE, q)]
        if t < READY_STEPS:
            gripper = 1.0
        else:
            phase = (t - READY_STEPS) % GRIPPER_PERIOD / GRIPPER_PERIOD
            gripper = 0.5 + 0.5 * math.cos(2 * math.pi * phase)  # starts open, slowly closes, reopens
        return {"type": "joint_delta", "values": values, "gripper": _clip(gripper, 0.0, 1.0)}
