# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic headset, controller and Manus glove tracking for a MOCK session.

One fixed, deterministic operator sequence, a pure function of elapsed time: head, both controllers (buttons
released) and both 26-joint hands. :class:`SyntheticTracking` fills only the devices a session names, at the tick
the real adapter samples on, and reports status for only those devices; nothing here starts an SDK session.
Output is physically plausible (constant bone lengths, min-jerk motion between keyframes), not captured from
hardware. Poses are [x, y, z, qx, qy, qz, qw] in a Y-up, -Z-forward, +X-right frame, origin on the floor under
the operator, head about 1.65 m up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from capture_server import protocol as p
from capture_server.acquisition.sdk_shape import HAND_JOINT_RADII, MANUS_PLUGIN_NAME, OptionalTensorGroup
from capture_server.acquisition.tensor_indices import (
    ControllerInputIndex,
    HandInputIndex,
    HandJointIndex,
    HeadInputIndex,
)

HEAD_HEIGHT_M = 1.65


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    t = float(np.trace(m))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.asarray(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def _pose7(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    return np.concatenate([pos, _mat_to_quat(rot)])


def _min_jerk(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x**3 * (10 - 15 * x + 6 * x * x)


def _kf(lp, rp, lc=0.05, rc=0.05, trig=(0.0, 0.0), grip=(0.0, 0.0), spread=0.0, tilt=0.5):
    def five(c):
        return np.full(5, c, dtype=np.float64) if np.isscalar(c) else np.asarray(c, dtype=np.float64)

    return {
        "pos": (np.asarray(lp, dtype=np.float64), np.asarray(rp, dtype=np.float64)),
        "curl": (five(lc), five(rc)),
        "trig": np.asarray(trig, dtype=np.float64),
        "grip": np.asarray(grip, dtype=np.float64),
        "spread": spread,
        "tilt": tilt,
    }


_KF = {
    "rest": _kf((-0.20, 1.05, -0.35), (0.20, 1.05, -0.35)),
    "reach": _kf((-0.15, 1.25, -0.62), (0.15, 1.25, -0.62), 0.1, 0.1, spread=0.2, tilt=0.2),
    "grasp": _kf((-0.10, 1.15, -0.45), (0.10, 1.15, -0.45), 0.85, 0.85, (1.0, 1.0), (1.0, 1.0), tilt=0.8),
    "point": _kf((-0.20, 1.05, -0.35), (0.12, 1.30, -0.55), 0.05, [0.7, 0.0, 0.9, 0.9, 0.9], (0.0, 0.0), tilt=0.3),
    "wave": _kf((-0.20, 1.05, -0.35), (0.25, 1.62, -0.30), 0.05, 0.0, spread=0.6, tilt=0.0),
    "calibrate": _kf((-0.14, 1.45, -0.42), (0.14, 1.45, -0.42), 0.0, 0.0, spread=0.5, tilt=-0.2),
}
_PLAN = [("rest", 3.0), ("reach", 3.0), ("grasp", 3.0), ("point", 3.0), ("wave", 4.0), ("calibrate", 3.0)]
_TRANSITION_S = 0.9


def _blend(a, b, u):
    return {
        "pos": tuple(a["pos"][i] * (1 - u) + b["pos"][i] * u for i in range(2)),
        "curl": tuple(a["curl"][i] * (1 - u) + b["curl"][i] * u for i in range(2)),
        "trig": a["trig"] * (1 - u) + b["trig"] * u,
        "grip": a["grip"] * (1 - u) + b["grip"] * u,
        "spread": a["spread"] * (1 - u) + b["spread"] * u,
        "tilt": a["tilt"] * (1 - u) + b["tilt"] * u,
    }


_FINGER_LEN = {
    "index": (0.055, 0.045, 0.026, 0.020, 0.016),
    "middle": (0.052, 0.050, 0.029, 0.021, 0.017),
    "ring": (0.048, 0.046, 0.027, 0.020, 0.016),
    "little": (0.044, 0.036, 0.020, 0.018, 0.015),
}
_FINGER_S = {"index": -0.030, "middle": -0.010, "ring": 0.010, "little": 0.030}
_FINGER_MAX = (math.radians(85), math.radians(100), math.radians(70))


#: The fingertip rows of a 26-joint hand, thumb to little finger.
_TIP_JOINTS = [joint for joint in HandJointIndex if joint.name.endswith("_TIP")]


@dataclass(frozen=True)
class _HandPose:
    wrist: np.ndarray  # (7,)
    controller: np.ndarray  # (7,)
    joints: np.ndarray  # (26, 7)
    curl: np.ndarray  # (5,)
    spread: float
    trigger: float
    grip: float


def _hand(side: int, wrist: np.ndarray, r_hand: np.ndarray, curl: np.ndarray, spread: float) -> np.ndarray:
    joints = np.zeros((26, 7), dtype=np.float64)

    def put(i, local, rot_local=np.eye(3)):
        joints[i] = _pose7(wrist + r_hand @ local, r_hand @ rot_local)

    put(1, np.zeros(3))
    put(0, np.array([0.0, 0.0, -0.045]))
    t_dir = np.array([-0.55 * side, -0.15, -0.8])
    t_dir /= np.linalg.norm(t_dir)
    base = np.array([-0.030 * side, -0.010, -0.025])
    lens = (0.045, 0.038, 0.030, 0.020)
    ang = curl[0] * math.radians(60)
    pos, d = base, t_dir
    for k in range(4):
        put(2 + k, pos, _rot_x(-ang * min(k, 2) / 2))
        bend = _rot_x(-ang / 2 * (1 if k else 0.3)) @ d
        pos = pos + d * lens[k]
        d = bend / np.linalg.norm(bend)
    for fi, name in enumerate(("index", "middle", "ring", "little")):
        lm, lp, li, ld, lt = _FINGER_LEN[name]
        s = _FINGER_S[name] * (1 + 0.8 * spread) * side
        c = float(curl[1 + fi])
        yaw = _rot_y(-math.radians(10) * spread * (fi - 1.5) * side)
        a1, a2, a3 = (c * m for m in _FINGER_MAX)
        base_i = 6 + 5 * fi
        pos = np.array([s, 0.0, -0.012])
        put(base_i, pos, yaw)
        pos = pos + yaw @ np.array([0.0, 0.0, -lm])
        cum = 0.0
        for j, (ln, da) in enumerate(((lp, a1), (li, a2), (ld, a3)), start=1):
            cum += da
            rot = yaw @ _rot_x(-cum + da)
            put(base_i + j, pos, rot)
            seg = yaw @ _rot_x(-cum) @ np.array([0.0, 0.0, -ln])
            pos = pos + seg
        put(base_i + 4, pos, yaw @ _rot_x(-cum))
    return joints


class Operator:
    """Time-driven synthetic operator: one fixed, deterministic sequence, a pure function of elapsed time."""

    def __init__(self) -> None:
        self._plan = _PLAN
        self._period = sum(d for _, d in _PLAN)

    def _segment(self, t: float) -> tuple[str, str, float, float]:
        lt = t % self._period
        acc = 0.0
        for i, (name, dwell) in enumerate(self._plan):
            if lt < acc + dwell:
                prev = self._plan[i - 1][0]
                return prev, name, lt - acc, lt
            acc += dwell
        return self._plan[-1][0], self._plan[-1][0], 0.0, lt

    def _keyframe(self, t: float):
        prev, cur, ts, lt = self._segment(t)
        u = _min_jerk(ts / _TRANSITION_S)
        return _blend(_KF[prev], _KF[cur], u), cur, ts, lt

    def _hand_pose(self, side: int, t: float) -> _HandPose:
        kf, cur, ts, _ = self._keyframe(t)
        i = 0 if side < 0 else 1
        pos = kf["pos"][i].copy()
        if cur == "wave" and side > 0:
            pos[0] += 0.10 * math.sin(2 * math.pi * 1.6 * ts) * _min_jerk(ts / 1.2)
        head_yaw = self._head_yaw(t)
        r_hand = _rot_y(head_yaw) @ _rot_x(-kf["tilt"] * 0.4)
        pos = np.array([0.0, 0.0, 0.0]) + _rot_y(head_yaw) @ pos
        curl = np.clip(kf["curl"][i], 0, 1)
        joints = _hand(side, pos, r_hand, curl, float(kf["spread"]))
        ctrl = _pose7(pos + r_hand @ np.array([0.0, -0.02, 0.05]), r_hand @ _rot_x(-0.6))
        return _HandPose(
            joints[1].copy(), ctrl, joints, curl, float(kf["spread"]), float(kf["trig"][i]),
            float(kf["grip"][i]),
        )  # fmt: skip

    def _head_yaw(self, t: float) -> float:
        return math.radians(7.0) * math.sin(2 * math.pi * 0.07 * t)

    def head(self, t: float) -> np.ndarray:
        yaw = self._head_yaw(t)
        pitch = math.radians(4.0) * math.sin(2 * math.pi * 0.11 * t)
        head_pos = np.array([0.0, HEAD_HEIGHT_M + 0.01 * math.sin(2 * math.pi * 0.23 * t), 0.0])
        return _pose7(head_pos, _rot_y(yaw) @ _rot_x(pitch))

    def core(self, t: float):
        """Head pose and both hands at elapsed time ``t``."""
        return self.head(t), self._hand_pose(-1, t), self._hand_pose(+1, t)

    @staticmethod
    def inputs(left: _HandPose, right: _HandPose) -> dict:
        """Trigger and grip values; every button is released and the thumbsticks rest."""
        released = dict.fromkeys(
            ("A", "B", "X", "Y", "left_menu", "right_menu", "left_click", "right_click"), False
        )
        return {
            "left_trigger": left.trigger, "right_trigger": right.trigger,
            "left_grip": left.grip, "right_grip": right.grip,
            "left_axis": (0.0, 0.0), "right_axis": (0.0, 0.0), **released,
        }  # fmt: skip


def head_group(head_pose: np.ndarray) -> OptionalTensorGroup:
    group = OptionalTensorGroup(len(HeadInputIndex))
    group[HeadInputIndex.POSITION] = head_pose[:3].astype(np.float32)
    group[HeadInputIndex.ORIENTATION] = head_pose[3:].astype(np.float32)
    group[HeadInputIndex.IS_VALID] = True
    group[HeadInputIndex.IS_TRACKED] = True
    return group


def controller_group(
    hand: _HandPose, inputs: dict[str, Any], side: str, *, valid: bool = True
) -> OptionalTensorGroup:
    prefix = "left" if side == "left" else "right"
    primary, secondary = (inputs["X"], inputs["Y"]) if side == "left" else (inputs["A"], inputs["B"])
    menu, click, axis = inputs[f"{prefix}_menu"], inputs[f"{prefix}_click"], inputs[f"{prefix}_axis"]
    grip, aim = hand.wrist, hand.controller
    group = OptionalTensorGroup(len(ControllerInputIndex))
    group[ControllerInputIndex.GRIP_POSITION] = grip[:3].astype(np.float32)
    group[ControllerInputIndex.GRIP_ORIENTATION] = grip[3:].astype(np.float32)
    group[ControllerInputIndex.GRIP_IS_VALID] = valid
    group[ControllerInputIndex.AIM_POSITION] = aim[:3].astype(np.float32)
    group[ControllerInputIndex.AIM_ORIENTATION] = aim[3:].astype(np.float32)
    group[ControllerInputIndex.AIM_IS_VALID] = valid
    group[ControllerInputIndex.PRIMARY_CLICK] = float(primary)
    group[ControllerInputIndex.SECONDARY_CLICK] = float(secondary)
    group[ControllerInputIndex.THUMBSTICK_X] = float(axis[0])
    group[ControllerInputIndex.THUMBSTICK_Y] = float(axis[1])
    group[ControllerInputIndex.THUMBSTICK_CLICK] = float(click)
    group[ControllerInputIndex.MENU_CLICK] = float(menu)
    group[ControllerInputIndex.SQUEEZE_VALUE] = float(hand.grip)
    group[ControllerInputIndex.TRIGGER_VALUE] = float(hand.trigger)
    return group


def hand_group(hand: _HandPose, *, joint_valid: np.ndarray) -> OptionalTensorGroup:
    group = OptionalTensorGroup(len(HandInputIndex))
    group[HandInputIndex.JOINT_POSITIONS] = hand.joints[:, :3].astype(np.float32)
    group[HandInputIndex.JOINT_ORIENTATIONS] = hand.joints[:, 3:].astype(np.float32)
    group[HandInputIndex.JOINT_RADII] = np.asarray(HAND_JOINT_RADII, dtype=np.float32)
    group[HandInputIndex.JOINT_VALID] = joint_valid
    return group


_OPENXR_PROVIDER_ID = "provider-openxr"
_MANUS_PROVIDER_ID = "provider-manus"


def _device(id: str, path: str, kind: str, description: str, provider_id: str) -> p.DeviceStatus:
    return p.DeviceStatus(
        id=id, path=path, type=kind, description=description, provider_id=provider_id,
        status=p.DeviceState.CONNECTED, reason=p.StatusReason.NONE, error="",
    )  # fmt: skip


class SyntheticTracking:
    """The synthetic devices of one session, sampled at the tick the adapter chooses.

    ``devices`` is a subset of ``{"pico", "manus"}``: Pico is the headset and both controllers, Manus both gloves.
    ``selection`` is the session's selection already cut to these devices: only its groups are sampled.
    """

    def __init__(self, devices: frozenset[str], selection: Any) -> None:
        self.devices = devices
        self.selection = selection
        self._operator = Operator()
        self._t0: float | None = None
        self._hands: tuple[_HandPose, _HandPose] | None = None

    def start(self, now_s: float) -> None:
        """Set the motion's time zero, on the adapter's clock."""
        self._t0 = now_s

    def sample(self, time_ns: int) -> dict[str, OptionalTensorGroup]:
        """The selected groups at the adapter's sample time, so real and synthetic share one tick."""
        selection = self.selection
        assert self._t0 is not None, "sample() called before start()"
        t = time_ns * 1e-9 - self._t0
        groups: dict[str, OptionalTensorGroup] = {}
        if selection.head:
            groups["head"] = head_group(self._operator.head(t))
        if not (
            selection.controller_left
            or selection.controller_right
            or selection.hand_left
            or selection.hand_right
            or selection.manus_sensors
        ):
            return groups
        _, left, right = self._operator.core(t)
        self._hands = (left, right)
        inputs = self._operator.inputs(left, right)
        for side, hand, wanted in (
            ("left", left, selection.controller_left),
            ("right", right, selection.controller_right),
        ):
            if wanted:
                groups[f"controller_{side}"] = controller_group(hand, inputs, side)
        for side, hand, wanted in (("left", left, selection.hand_left), ("right", right, selection.hand_right)):
            if wanted:
                groups[f"hand_{side}"] = hand_group(hand, joint_valid=np.ones(26, dtype=np.uint8))
        return groups

    def sensor_fields(self, prefix: str) -> dict[str, Any]:
        """One glove's fingertip sensors from the hand of the last step, in the adapter's field shape."""
        assert self._hands is not None, "sensor_fields() called before sample()"
        hand = self._hands[0] if prefix.endswith("left") else self._hands[1]
        tips = hand.joints[_TIP_JOINTS]
        return {
            f"{prefix}.sensor_present": np.uint8(1),
            f"{prefix}.sensor_positions": [tuple(float(v) for v in row[:3]) for row in tips],
            f"{prefix}.sensor_orientations": [tuple(float(v) for v in row[3:]) for row in tips],
        }

    def status(self) -> tuple[tuple[p.ProviderStatus, ...], tuple[p.DeviceStatus, ...]]:
        """Providers and devices of the synthetic devices only; a real device reports for itself."""
        selection = self.selection
        providers: list[p.ProviderStatus] = []
        devices: list[p.DeviceStatus] = []
        pico_owns_hands = not selection.manus_enabled and (selection.hand_left or selection.hand_right)
        if "pico" in self.devices and (
            selection.head or selection.controller_left or selection.controller_right or pico_owns_hands
        ):
            providers.append(
                p.ProviderStatus(
                    id=_OPENXR_PROVIDER_ID, type=p.ProviderType.OPENXR_RUNTIME, plugin=None, name="OpenXR Runtime",
                    status=p.ProviderState.AVAILABLE, reason=p.StatusReason.NONE, error="",
                )
            )  # fmt: skip
            devices.append(
                _device("device-headset", "/head/headset", "headset", "Pico headset", _OPENXR_PROVIDER_ID)
            )
            if selection.controller_left:
                devices.append(
                    _device(
                        "device-controller-left",
                        "/controller/left",
                        "controller",
                        "Left controller",
                        _OPENXR_PROVIDER_ID,
                    )
                )
            if selection.controller_right:
                devices.append(
                    _device(
                        "device-controller-right",
                        "/controller/right",
                        "controller",
                        "Right controller",
                        _OPENXR_PROVIDER_ID,
                    )
                )
        if "manus" in self.devices and selection.manus_enabled:
            providers.append(
                p.ProviderStatus(
                    id=_MANUS_PROVIDER_ID,
                    type=p.ProviderType.PLUGIN,
                    plugin=p.PluginType.MANUS,
                    name=MANUS_PLUGIN_NAME,
                    status=p.ProviderState.AVAILABLE, reason=p.StatusReason.NONE, error="",
                )
            )  # fmt: skip
            devices.append(_device("device-hand-left", "/hand/left", "hand", "Left hand", _MANUS_PROVIDER_ID))
            devices.append(_device("device-hand-right", "/hand/right", "hand", "Right hand", _MANUS_PROVIDER_ID))
        return tuple(providers), tuple(devices)
