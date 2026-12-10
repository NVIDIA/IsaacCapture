# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ingest a delivered LeRobot (v2.1) episode by feature name.

Joint columns are resolved through a versioned embodiment mapping, never by position. Every state and action
channel is retained; the arm and hand channels the gate scores are identified, and the neck channels and
provenance are kept alongside. A name that is missing or appears twice makes the affected assessment
unavailable, and units come only from the mapping, because the delivered metadata does not declare them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..discovery import INFO_PATH, lerobot_data_files
from ..errors import EvidenceUnavailable, ValidationError
from .evaluation import Commands, _pyarrow_parquet
from .robot import ARM_DOF, HAND_DOF, SIDES

STATE, ACTION = "observation.state", "action"
_FINGERS = (
    ("index", ("MCP_FE", "MCP_AA", "PIP", "DIP")),
    ("middle", ("MCP_FE", "MCP_AA", "PIP", "DIP")),
    ("pinky", ("CMC", "MCP_FE", "MCP_AA", "PIP", "DIP")),
    ("ring", ("MCP_FE", "MCP_AA", "PIP", "DIP")),
    ("thumb", ("CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP")),
)


@dataclass(frozen=True)
class Embodiment:
    """The named channels of a robot export and what the mapping declares about them.

    ``velocity_limit_rad_s`` and ``acceleration_limit_rad_s2`` are the declared motion budget (``None`` when the
    caller has not pinned one), and ``model`` is a robot profile whose joint names match, used for limits.
    """

    id: str
    angle_unit: str
    arm_joints: dict[str, tuple[str, ...]]
    hand_joints: dict[str, tuple[str, ...]]
    neck_joints: tuple[str, ...] = ()
    velocity_limit_rad_s: float | None = None
    acceleration_limit_rad_s2: float | None = None
    model: Any = None

    def joint_names(self) -> list[str]:
        """The scored channels in order: left arm, hand, right arm, hand."""
        return [
            *self.arm_joints["left"],
            *self.hand_joints["left"],
            *self.arm_joints["right"],
            *self.hand_joints["right"],
        ]

    @property
    def digest(self) -> str:
        """A fingerprint of the mapping, the declared budget and the model."""
        payload = [self.id, self.angle_unit, self.joint_names(), self.neck_joints]
        payload += [self.velocity_limit_rad_s, self.acceleration_limit_rad_s2, getattr(self.model, "digest", "")]
        return hashlib.sha256(json.dumps(payload, default=str).encode()).hexdigest()[:12]

    def limits(self) -> dict[str, tuple[float | None, float | None]]:
        """Joint limits from a model that matches every scored channel, in the mapping's declared units."""
        if self.model is None:
            raise EvidenceUnavailable("no robot model was supplied, so joint limits are unknown")
        if self.angle_unit != "rad":
            raise EvidenceUnavailable(
                f"angle unit {self.angle_unit!r} is not radians, so model limits do not apply"
            )
        try:
            names = set(self.model.joint_names())
        except AttributeError as exc:
            raise EvidenceUnavailable("the supplied model does not name its joints") from exc
        unmatched = [n for n in self.joint_names() if n not in names]
        if unmatched:
            raise EvidenceUnavailable(
                f"the model {self.model.profile_id!r} does not match {len(unmatched)} exported joints "
                f"(first: {unmatched[0]}), so it cannot grade this export's limits"
            )
        return self.model.limits()


def _hand_names(side: str) -> tuple[str, ...]:
    return tuple(f"{side}_{finger}_{joint}" for finger, joints in _FINGERS for joint in joints)


#: Dual seven-joint arms, two 22-joint hands and a three-joint neck, named as the 61-channel export names them.
DUAL_ARM_HAND_NECK_V1 = Embodiment(
    id="dual_arm_hand_neck/v1",
    angle_unit="rad",
    arm_joints={
        "left": tuple(f"Joint{i}_L" for i in range(1, 8)),
        "right": tuple(f"Joint{i}_R" for i in range(1, 8)),
    },
    hand_joints={side: _hand_names(side) for side in SIDES},
    neck_joints=("neck_yaw_joint", "neck_roll_joint", "neck_pitch_joint"),
)
EMBODIMENTS = {DUAL_ARM_HAND_NECK_V1.id: DUAL_ARM_HAND_NECK_V1}


def embodiment_from_json(data: dict[str, Any], **declared: Any) -> Embodiment:
    """An embodiment from a mapping with ``id``, ``angle_unit``, arm, hand and neck joint names."""
    try:
        arm = {s: tuple(data["arm_joints"][s]) for s in SIDES}
        hand = {s: tuple(data["hand_joints"][s]) for s in SIDES}
        built = Embodiment(
            str(data["id"]), str(data["angle_unit"]), arm, hand, tuple(data.get("neck_joints", ())), **declared
        )
    except (KeyError, TypeError) as exc:
        raise ValidationError(f"embodiment mapping is malformed: {exc!r}") from exc
    if any(len(arm[s]) != ARM_DOF or len(hand[s]) != HAND_DOF for s in SIDES):
        raise ValidationError(f"an embodiment needs {ARM_DOF} arm and {HAND_DOF} hand joints per side")
    if len(set(built.joint_names())) != len(built.joint_names()):
        raise ValidationError("embodiment joint names must be unique")
    return built


@dataclass
class Delivered:
    """One delivered episode: every state and action channel, by name, with the timing and provenance rows."""

    root: Path
    fps: float
    robot_type: str | None
    names: dict[str, tuple[str, ...]]
    times: np.ndarray
    frame_index: np.ndarray
    state: np.ndarray
    action: np.ndarray
    task: str | None = None
    videos: dict[str, dict[str, Any]] = field(default_factory=dict)

    def resolve(self, feature: str, wanted: list[str]) -> tuple[dict[str, int], dict[str, list[str]]]:
        """Column index of each wanted name in ``feature``, and the names that are missing or duplicated."""
        names = self.names[feature]
        found, problems = {}, {"missing": [], "ambiguous": []}
        for name in wanted:
            hits = [i for i, n in enumerate(names) if n == name]
            if len(hits) == 1:
                found[name] = hits[0]
            else:
                problems["ambiguous" if hits else "missing"].append(name)
        return found, problems

    def commands(self, embodiment: Embodiment, feature: str = ACTION) -> Commands:
        """The scored channels as commands, resolved by name; unavailable if any is missing or ambiguous."""
        wanted = embodiment.joint_names()
        found, problems = self.resolve(feature, wanted)
        if problems["missing"] or problems["ambiguous"]:
            detail = "; ".join(f"{k}: {', '.join(v[:3])}" for k, v in problems.items() if v)
            raise EvidenceUnavailable(f"{feature} channels do not resolve for {embodiment.id} ({detail})")
        data = self.action if feature == ACTION else self.state
        return Commands(tuple(wanted), self.times, data[:, [found[n] for n in wanted]].astype(np.float64))

    def channel_report(self, embodiment: Embodiment) -> dict[str, Any]:
        """What was retained and what is scored, for the evidence of a result."""
        scored = set(embodiment.joint_names())
        report: dict[str, Any] = {"rows": int(self.times.size), "fps": self.fps, "robot_type": self.robot_type}
        for feature in (STATE, ACTION):
            names = self.names[feature]
            report[feature] = {
                "channels": len(names),
                "scored": sum(n in scored for n in names),
                "neck": [n for n in names if n in embodiment.neck_joints],
                "other": [n for n in names if n not in scored and n not in embodiment.neck_joints],
            }
        return report


def read_delivered(root: str | Path, videos: bool = False) -> Delivered:
    """Read a delivered single-episode LeRobot dataset; ``EvidenceUnavailable`` when it cannot be read.

    ``videos`` also hashes the delivered videos, which is slow for long episodes and only needed for provenance.
    """
    root = Path(root)
    try:
        info = json.loads((root / INFO_PATH).read_text())
        features = info["features"]
        names = {k: tuple(features[k]["names"]) for k in (STATE, ACTION)}
        fps = float(info["fps"])
        pq = _pyarrow_parquet()
        files = lerobot_data_files(root, info)
        if not files:
            raise EvidenceUnavailable(f"no episode data found at data_path {info.get('data_path')!r}")
        if len(files) != 1:
            raise EvidenceUnavailable(
                f"delivered dataset holds {len(files)} episodes; only a single-episode root is supported"
            )
        path = files[0]
        table = pq.read_table(path)
        times = table.column("timestamp").to_numpy().astype(np.float64)
        frame_index = table.column("frame_index").to_numpy().astype(np.int64)
        state = np.stack(table.column(STATE).to_numpy(zero_copy_only=False)).astype(np.float32)
        action = np.stack(table.column(ACTION).to_numpy(zero_copy_only=False)).astype(np.float32)
    except EvidenceUnavailable:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EvidenceUnavailable(f"delivered dataset cannot be read: {exc!r}") from exc
    for feature, array in ((STATE, state), (ACTION, action)):
        if array.ndim != 2 or array.shape[1] != len(names[feature]):
            raise EvidenceUnavailable(
                f"{feature} rows have shape {array.shape} but the metadata names {len(names[feature])} channels"
            )
    if not (times.size == frame_index.size == state.shape[0] == action.shape[0]):
        raise EvidenceUnavailable("timestamp, frame_index, state and action rows differ in length")
    return Delivered(
        root,
        fps,
        info.get("robot_type"),
        names,
        times,
        frame_index,
        state,
        action,
        _task(root),
        video_identities(root, path.stem) if videos else {},
    )


def _task(root: Path) -> str | None:
    try:
        first = (root / "meta" / "tasks.jsonl").read_text().splitlines()[0]
        return str(json.loads(first).get("task"))
    except (OSError, IndexError, ValueError, AttributeError):
        return None


def video_identities(root: Path, episode: str | None = None) -> dict[str, dict[str, Any]]:
    """Size and SHA-256 of each delivered video, by camera key; ``episode`` is the data file stem to match."""
    out: dict[str, dict[str, Any]] = {}
    for video in sorted((root / "videos").glob(f"chunk-*/*/{episode or 'episode_*'}.mp4")):
        digest = hashlib.sha256()
        with video.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        out[video.parent.name] = {"bytes": video.stat().st_size, "sha256": digest.hexdigest()}
    return out
