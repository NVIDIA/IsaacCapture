# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The versioned delivery file: identity, camera and tracker roles, transforms, calibration and overrides.

Nothing missing is guessed. A required measurement that the file and the take's session files both lack is
reported as missing evidence and blocks that take before any video is encoded."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .native import Take, load_yaml

VERSION = 1
SIDES = ("left", "right")
REQUIRED_METADATA = (
    "rig_id",
    "collector_id",
    "scene_id",
    "scene",
    "environment",
    "country",
    "capture_privacy",
    "task_diversity_id",
)
ROLE_VIEWS = {"ego": "main", "wrist_left": "wrist_left", "wrist_right": "wrist_right"}
ROLE_INTRINSICS = {
    "ego": "head_camera_intrinsics.json",
    "wrist_left": "left_wrist_camera_intrinsics.json",
    "wrist_right": "right_wrist_camera_intrinsics.json",
}


@dataclass
class Delivery:
    """The parsed delivery file, with the defaults it documents."""

    raw: dict[str, Any]
    identity: str = ""
    episode_metadata: dict[str, Any] = field(default_factory=dict)
    reference: str | None = None
    views: dict[str, str] = field(default_factory=dict)
    pico: str = "pico_controller"
    glove: str = "manus_glove"
    head_T_camera: Any = None
    controller_T_glove: dict[str, Any] = field(default_factory=dict)
    joint_basis: Any = None
    confidence_when_tracked: float | None = None
    calibration: Any = "from_session"
    offsets: dict[str, float] = field(default_factory=dict)
    fps: int | None = None
    max_episodes_per_shard: int | None = None
    max_bracket_s: float = 0.25

    def policy(self) -> dict[str, Any]:
        """What was decided by the delivery file, recorded in every report."""
        return {
            "metadata_version": VERSION,
            "delivery_identity": self.identity,
            "reference": self.reference,
            "views": self.views,
            "tracking_sources": {"pico": self.pico, "glove": self.glove},
            "confidence_when_tracked": self.confidence_when_tracked,
            "clock_offsets_s": self.offsets,
            "fps_override": self.fps,
            "max_bracket_s": self.max_bracket_s,
            "calibration": "explicit" if isinstance(self.calibration, Mapping) else self.calibration,
        }


def load(path: str | Path | Mapping[str, Any] | None) -> Delivery:
    """Parse ``path`` (a YAML file or an already parsed mapping); ``None`` gives an empty, inspect-only file."""
    if path is None:
        return Delivery(raw={})
    raw = dict(path) if isinstance(path, Mapping) else load_yaml(Path(path))
    if raw.get("version") != VERSION:
        raise ValueError(f"delivery metadata version must be {VERSION}, not {raw.get('version')!r}")
    cameras, tracking = raw.get("cameras") or {}, raw.get("tracking") or {}
    transforms, hands = raw.get("transforms") or {}, raw.get("hands") or {}
    clock, shard = raw.get("clock") or {}, raw.get("shard") or {}
    delivery = Delivery(
        raw=raw,
        identity=str(raw.get("delivery", {}).get("id", "")) if isinstance(raw.get("delivery"), Mapping) else "",
        episode_metadata=dict(raw.get("episode_metadata") or {}),
        reference=cameras.get("reference"),
        views=dict(cameras.get("views") or {}),
        pico=tracking.get("pico", "pico_controller"),
        glove=tracking.get("glove", "manus_glove"),
        head_T_camera=transforms.get("head_T_camera", "from_session"),
        controller_T_glove=dict(transforms.get("controller_T_glove") or {}),
        joint_basis=transforms.get("joint_basis"),
        confidence_when_tracked=hands.get("confidence_when_tracked"),
        calibration=raw.get("calibration", "from_session"),
        offsets={str(k): float(v) for k, v in (clock.get("offsets") or {}).items()},
        fps=raw.get("overrides", {}).get("fps") if isinstance(raw.get("overrides"), Mapping) else None,
        max_episodes_per_shard=shard.get("max_episodes"),
    )
    if "max_bracket_s" in clock:
        delivery.max_bracket_s = float(clock["max_bracket_s"])
    return delivery


def _matrix(value: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return array if array.shape == shape and np.isfinite(array).all() else None


def resolve_views(delivery: Delivery, take: Take) -> tuple[str | None, dict[str, str], list[str]]:
    """The reference camera, ``{camera: full video ID}`` and any reasons they cannot be established."""
    problems: list[str] = []
    roles = (take.session_json("camera_roles.json") or {}).get("camera_roles") or {}
    by_camera = {camera: role for role, camera in roles.items() if isinstance(camera, str)}
    reference = delivery.reference or roles.get("ego") or (take.cameras[0] if len(take.cameras) == 1 else None)
    if reference is None:
        problems.append("reference_camera")
    elif reference not in take.cameras:
        problems.append(f"reference_camera: {reference!r} is not a recorded camera")
    views: dict[str, str] = {}
    for camera in take.cameras:
        suffix = delivery.views.get(camera)
        if suffix is None:
            suffix = "main" if camera == reference else ROLE_VIEWS.get(by_camera.get(camera, ""), camera)
        views[camera] = suffix if suffix.startswith("observation.images.") else f"observation.images.{suffix}"
    if len(set(views.values())) != len(views):
        problems.append("view_ids: two cameras map to the same video ID")
    return reference, views, problems


def head_T_camera(delivery: Delivery, take: Take) -> tuple[np.ndarray | None, str]:
    """The camera pose in the headset frame, from the file or the session's head-camera extrinsics."""
    value = delivery.head_T_camera
    if isinstance(value, str) or value is None:
        data = take.session_json("head_camera_extrinsics.json") or {}
        matrix = _matrix(data.get("T_headset_camera_openxr"), (4, 4))
        return matrix, "session:head_camera_extrinsics.json"
    return _matrix(value, (4, 4)), "delivery"


def controller_T_glove(delivery: Delivery) -> dict[str, np.ndarray] | None:
    out = {s: _matrix(delivery.controller_T_glove.get(s), (4, 4)) for s in SIDES}
    return None if any(m is None for m in out.values()) else out  # type: ignore[return-value]


def joint_basis(delivery: Delivery) -> np.ndarray | None:
    value = delivery.joint_basis
    if value == "identity":
        return np.broadcast_to(np.eye(4), (21, 4, 4)).copy()
    return None if value is None else _matrix(value, (21, 4, 4))


def calibration(delivery: Delivery, take: Take, views: Mapping[str, str]) -> tuple[dict[str, Any], list[str]]:
    """The writer's per-view calibration for the delivered pictures, and what could not be established."""
    explicit = delivery.calibration if isinstance(delivery.calibration, Mapping) else None
    roles = (take.session_json("camera_roles.json") or {}).get("camera_roles") or {}
    role_of = {camera: role for role, camera in roles.items() if isinstance(camera, str)}
    out: dict[str, Any] = {}
    problems: list[str] = []
    for camera, video_id in views.items():
        suffix = video_id.removeprefix("observation.images.")
        if explicit is not None:
            entry = explicit.get(suffix)
            out[video_id] = dict(entry) if isinstance(entry, Mapping) else None
            continue
        data = take.session_json(ROLE_INTRINSICS.get(role_of.get(camera, ""), "")) if camera in role_of else None
        k = _matrix((data or {}).get("K"), (3, 3))
        size = (data or {}).get("image_size_wh")
        if data is None or k is None or data.get("model") != "pinhole":
            problems.append(video_id)
            out[video_id] = None
            continue
        entry = {
            "model": "pinhole",
            "parameter_names": ["fx", "fy", "cx", "cy"],
            "intrinsics": [float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])],
        }
        if isinstance(size, (list, tuple)) and len(size) == 2:
            entry["frame"] = {"width": int(size[0]), "height": int(size[1])}
        out[video_id] = entry
    return out, problems
