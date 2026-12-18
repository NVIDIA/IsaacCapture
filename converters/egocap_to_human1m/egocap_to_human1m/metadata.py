# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The versioned delivery file: identity, camera and tracker roles, transforms, calibration and overrides.

Nothing missing is guessed. A transform, joint basis or head extrinsics that neither the file nor the session
supplies is reported as ``evidence.unavailable`` and the fields that depend on it are delivered as nulls; supplied
evidence that is unusable blocks the take before any video is encoded."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .native import Take, load_yaml

VERSION = 1
SIDES = ("left", "right")
IMAGE_PREFIX = "observation.images."
#: The frame convention of every transform the converter composes: OpenXR world and headset axes, optical camera.
CONVENTION = "openxr"
#: The historical recording chain: raw OpenXR head and controller poses are conjugated by ``R_HEADSET_TO_WORLD``
#: into X-forward, Y-left, Z-up axes; the session's extrinsics and wrist offsets are expressed in those axes.
LEGACY_CONVENTION = "legacy_umi"
CONVENTIONS = (CONVENTION, LEGACY_CONVENTION)
R_HEADSET_TO_WORLD = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
#: Tracking validity the recording did not store: ``legacy_zero_matrix`` reads a sensor that wrote a non-rotation
#: (all-zero) matrix as a known failure and everything else as unknown quality, never as proof of tracking.
LEGACY_VALIDITY = "legacy_zero_matrix"
UNAVAILABLE = "unavailable"
#: Glove stream that replaces an absent default one; its keypoint layout is not verified, so no geometry is derived.
AVATAR_GLOVE = "avatar_glove"
DEFAULT_GLOVE = "manus_glove"
#: Per-side pose array of each glove stream that does not call it ``{side}_hand_pose``.
POSE_ARRAYS = {AVATAR_GLOVE: "{side}_hand_keypoints"}
#: Extra per-side 22-value joint channels the Avatar stream records beside its keypoints.
AVATAR_CHANNELS = ("raw", "robot")
CHANNEL_JOINTS = 22


def pose_array(glove: str, side: str) -> str:
    """The recorded array holding ``side``'s 25 x 4 x 4 pose samples in stream ``glove``."""
    return POSE_ARRAYS.get(glove, "{side}_hand_pose").format(side=side)


LATENCY_CLICK_REFERENCE = "click_reference"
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
# Stream names the capture stack gives each role; used only when neither the session nor the delivery names the role.
FALLBACK_CAMERAS = {
    "ego": "head_human_camera",
    "wrist_left": "wrist_human_camera_left",
    "wrist_right": "wrist_human_camera_right",
}
ROLE_INTRINSICS = {
    "ego": "head_camera_intrinsics.json",
    "wrist_left": "left_wrist_camera_intrinsics.json",
    "wrist_right": "right_wrist_camera_intrinsics.json",
}
#: OpenCV distortion coefficient names by model and vector length, after ``fx fy cx cy``.
_RADIAL_TANGENTIAL = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "tau_x", "tau_y")
DISTORTION = {
    "pinhole": {n: _RADIAL_TANGENTIAL[:n] for n in (5, 8, 12, 14)},
    "fisheye": {4: ("k1", "k2", "k3", "k4")},
}


def full_id(view: str) -> str:
    """A video ID with its ``observation.images.`` prefix, so every comparison uses one form."""
    return view if view.startswith(IMAGE_PREFIX) else IMAGE_PREFIX + view


@dataclass
class Delivery:
    """The parsed delivery file, with the defaults it documents."""

    raw: dict[str, Any]
    identity: str = ""
    episode_metadata: dict[str, Any] = field(default_factory=dict)
    reference: str | None = None
    views: dict[str, str] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    pico: str = "pico_controller"
    glove: str = "manus_glove"
    #: True when the delivery names ``tracking.glove``; only an unnamed glove stream may fall back to Avatar.
    glove_explicit: bool = False
    head_T_camera: Any = None
    controller_T_glove: dict[str, Any] = field(default_factory=dict)
    joint_basis: Any = None
    convention: str | None = None
    hand_evidence: str | None = None
    validity: str | None = None
    calibration: Any = "from_session"
    extrinsics: dict[str, Any] = field(default_factory=dict)
    subtasks: dict[str, Any] = field(default_factory=dict)
    #: Episode IDs for takes that record none, keyed by take path (relative to the delivery file, or a trailing part
    #: of it that names one take).
    episode_ids: dict[str, str] = field(default_factory=dict)
    offsets: dict[str, float] = field(default_factory=dict)
    accept_unqualified: list[str] = field(default_factory=list)
    accept_missing_continuity: list[str] = field(default_factory=list)
    fps: int | None = None
    max_episodes_per_shard: int | None = None
    #: The writer's validation level for the delivered shards: ``integrity``, ``capture`` or ``audit``.
    validation_level: str = "audit"
    #: ``strict`` blocks a take on every writer error; ``warn`` reports the writer's recoverable quality findings.
    validation_policy: str = "strict"
    max_bracket_s: float = 0.25
    #: ``None`` (strict): an exposure inside the recording without a one-to-one match in every view blocks the
    #: take. ``omit``: only matched exposures are retained, gaps preserved in the timestamps and accounted.
    missing_view: str | None = None
    #: ``None``: ``capture_time`` is used as recorded (plus ``offsets``). ``click_reference``: the historical
    #: calibration timebase, ``receive_time - latency`` applied once (see :func:`source_latency`).
    latency: str | None = None
    #: ``clock.latency_overrides``: when the session streams a source of type ``when_session_streams``, each source
    #: whose type is a key of ``latency_by_type`` uses that latency (s) in place of any recorded one.
    latency_when: str | None = None
    latency_by_type: dict[str, float] = field(default_factory=dict)
    base: Path | None = None

    def policy(self) -> dict[str, Any]:
        """What was decided by the delivery file, recorded in every report."""
        return {
            "metadata_version": VERSION,
            "delivery_identity": self.identity,
            "reference": self.reference,
            "views": self.views,
            "tracking_sources": {"pico": self.pico, "glove": self.glove},
            "hand_evidence": self.hand_evidence,
            "tracking_validity": self.validity,
            "clock_offsets_s": self.offsets,
            "accepted_unqualified_timing": self.accept_unqualified,
            "accepted_missing_continuity": self.accept_missing_continuity,
            "fps_override": self.fps,
            "writer_validation": self.validation_level,
            "writer_validation_policy": self.validation_policy,
            "max_bracket_s": self.max_bracket_s,
            "alignment_missing_view": self.missing_view,
            "clock_latency": self.latency,
            "clock_latency_overrides": (
                {"when_session_streams": self.latency_when, "latency_s": self.latency_by_type}
                if self.latency_by_type
                else None
            ),
            "supplied_episode_ids": len(self.episode_ids),
            "calibration": "explicit" if isinstance(self.calibration, Mapping) else self.calibration,
            "convention": self.convention,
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
    overrides = raw.get("overrides") if isinstance(raw.get("overrides"), Mapping) else {}
    delivery = Delivery(
        raw=raw,
        identity=str(raw["delivery"].get("id", "")) if isinstance(raw.get("delivery"), Mapping) else "",
        episode_metadata=dict(raw.get("episode_metadata") or {}),
        reference=cameras.get("reference"),
        views=dict(cameras.get("views") or {}),
        roles=dict(cameras.get("roles") or {}),
        pico=tracking.get("pico", "pico_controller"),
        glove=tracking.get("glove", "manus_glove"),
        glove_explicit="glove" in tracking,
        head_T_camera=transforms.get("head_T_camera", "from_session"),
        controller_T_glove=dict(ctg) if isinstance(ctg := transforms.get("controller_T_glove"), Mapping) else {},
        joint_basis=transforms.get("joint_basis"),
        convention=transforms.get("convention"),
        hand_evidence=hands.get("evidence"),
        validity=tracking.get("validity"),
        calibration=raw.get("calibration", "from_session"),
        extrinsics=dict(raw.get("extrinsics") or {}),
        subtasks=dict(raw.get("subtasks") or {}),
        episode_ids=_episode_ids(raw.get("episode_ids")),
        offsets={str(k): float(v) for k, v in (clock.get("offsets") or {}).items()},
        accept_unqualified=list(clock.get("accept_unqualified") or []),
        accept_missing_continuity=list(clock.get("accept_missing_continuity") or []),
        fps=overrides.get("fps"),
        max_episodes_per_shard=shard.get("max_episodes"),
        validation_level=shard.get("validation", "audit"),
        validation_policy=shard.get("validation_policy", "strict"),
        base=None if isinstance(path, Mapping) else Path(path).resolve().parent,
    )
    if delivery.validation_level == "none":
        raise ValueError("shard.validation: none is not supported; use a level with shard.validation_policy: warn")
    if delivery.validation_level not in ("integrity", "capture", "audit"):
        raise ValueError("shard.validation must be one of integrity, capture, audit")
    if delivery.validation_policy not in ("strict", "warn"):
        raise ValueError("shard.validation_policy must be strict or warn")
    alignment = raw.get("alignment") if isinstance(raw.get("alignment"), Mapping) else {}
    if alignment.get("missing_view") not in (None, "omit"):
        raise ValueError("alignment.missing_view must be omitted or 'omit'")
    delivery.missing_view = alignment.get("missing_view")
    if clock.get("latency") not in (None, LATENCY_CLICK_REFERENCE):
        raise ValueError(f"clock.latency must be omitted or {LATENCY_CLICK_REFERENCE!r}")
    delivery.latency = clock.get("latency")
    _load_latency_overrides(delivery, clock.get("latency_overrides"))
    if "max_bracket_s" in clock:
        delivery.max_bracket_s = float(clock["max_bracket_s"])
    return delivery


def _episode_ids(spec: Any) -> dict[str, str]:
    """``episode_ids``: a mapping of take path to a nonempty episode ID."""
    if spec is None:
        return {}
    if not isinstance(spec, Mapping):
        raise ValueError("episode_ids must be a mapping of take path to episode ID")  # noqa: TRY004
    for key, value in spec.items():
        if not isinstance(key, str) or not key or not isinstance(value, str) or not value:
            raise ValueError(f"episode_ids[{key!r}] must map a nonempty take path to a nonempty episode ID")
    return {str(k): str(v) for k, v in spec.items()}


def _load_latency_overrides(delivery: Delivery, spec: Any) -> None:
    """Parse ``clock.latency_overrides`` (``when_session_streams`` type, ``latency_s`` of type -> seconds)."""
    if spec is None:
        return
    if not isinstance(spec, Mapping):
        raise ValueError("clock.latency_overrides must be a mapping")  # noqa: TRY004
    when, table = spec.get("when_session_streams"), spec.get("latency_s")
    if not isinstance(when, str) or not when:
        raise ValueError("clock.latency_overrides.when_session_streams must be a nonempty string")
    if not isinstance(table, Mapping) or not table:
        raise ValueError("clock.latency_overrides.latency_s must be a nonempty mapping of source type to seconds")
    for key, value in table.items():
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
        if not isinstance(key, str) or not key or not ok:
            raise ValueError(f"clock.latency_overrides.latency_s[{key!r}] must be a finite nonnegative number")
    delivery.latency_when = when
    delivery.latency_by_type = {k: float(v) for k, v in table.items()}


def rigid(value: Any, shape: tuple[int, ...] = (4, 4)) -> np.ndarray | None:
    """``value`` as a finite array of ``shape`` that is a proper rigid transform, else None."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if array.shape != shape or not np.isfinite(array).all():
        return None
    mats = array.reshape(-1, 4, 4)
    if not np.allclose(mats[:, 3], [0, 0, 0, 1], atol=1e-9):
        return None
    rot = mats[:, :3, :3]
    if not (
        np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=1e-6)
        and np.allclose(np.linalg.det(rot), 1.0, atol=1e-6)
    ):
        return None
    return array


def camera_roles(
    delivery: Delivery, take: Take, *, fallback: bool = True
) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """``({role: camera}, {camera: role}, problems)``.

    The session's recorded roles are authoritative. The delivery's ``cameras.roles`` (camera -> role) may only
    name a role the session does not record for a camera it does not record; anything that contradicts the
    record, names an unsupported role or binds one role to two cameras is a problem and is not applied."""
    recorded = (take.session_json("camera_roles.json") or {}).get("camera_roles") or {}
    roles = {r: c for r, c in recorded.items() if isinstance(r, str) and isinstance(c, str)}
    problems: list[str] = []
    for camera, role in delivery.roles.items():
        if role not in ROLE_VIEWS:
            problems.append(
                f"cameras.roles: {camera!r} names unsupported role {role!r}; supported: {sorted(ROLE_VIEWS)}"
            )
        elif camera in roles.values() and roles.get(role) != camera:
            problems.append(f"cameras.roles: {camera!r} is recorded as another role, not {role!r}")
        elif role in roles and roles[role] != camera:
            problems.append(f"cameras.roles: {role!r} is recorded on {roles[role]!r}, not {camera!r}")
        elif role in roles:
            continue
        else:
            roles[role] = camera
    if fallback:
        roles.update(role_fallbacks(delivery, take, roles))
    by_camera = {c: r for r, c in roles.items()}
    if len(by_camera) != len(roles):
        problems.append("cameras.roles: one camera is bound to two roles")
    return roles, by_camera, problems


def role_fallbacks(delivery: Delivery, take: Take, roles: dict[str, str]) -> dict[str, str]:
    """``{role: camera}`` inferred from the stream names for roles ``roles`` leaves unbound.

    Only an unambiguous name is used: the stream must exist in the take, not already serve another role, and
    not contradict the delivery (a declared view other than the role's view, or a declared reference other than
    this ego camera, or a camera that ``cameras.views`` leaves out). Anything stated explicitly wins, and a role
    with no such stream stays unknown."""
    taken = set(roles.values())
    out: dict[str, str] = {}
    for role, camera in FALLBACK_CAMERAS.items():
        if role in roles or camera not in take.cameras or camera in taken:
            continue
        view = delivery.views.get(camera)
        if delivery.views and view is None:
            continue
        if view is not None and full_id(view) != full_id(ROLE_VIEWS[role]):
            continue
        if role == "ego" and delivery.reference and delivery.reference != camera:
            continue
        out[role] = camera
    return out


def expected_cameras(delivery: Delivery, take: Take) -> tuple[list[str], str | None, list[str]]:
    """The cameras the delivery requires, resolved before looking at the files: ``(cameras, reference, problems)``.

    Expected cameras come from ``cameras.views`` when given, else from the take's ``camera_roles.json``. The
    files the take happens to contain never decide it. A camera whose role the session records must be delivered
    as that role's view, and the session's ego camera is the reference."""
    roles, by_camera, problems = camera_roles(delivery, take)
    if delivery.views:
        cameras = list(delivery.views)
        for camera in cameras:
            role = by_camera.get(camera)
            if role in ROLE_VIEWS and full_id(delivery.views[camera]) != full_id(ROLE_VIEWS[role]):
                problems.append(
                    f"binding: {camera!r} is recorded as {role} and must be delivered as {ROLE_VIEWS[role]!r}, "
                    f"not {delivery.views[camera]!r}"
                )
    else:
        cameras = [roles[r] for r in ROLE_VIEWS if isinstance(roles.get(r), str)]
        if not cameras:
            problems.append("camera_roles: the session names no camera roles and the delivery file declares no views")
    ego = roles.get("ego") if isinstance(roles.get("ego"), str) else None
    reference = delivery.reference or ego or (cameras[0] if len(cameras) == 1 else None)
    if reference is None:
        problems.append("reference_camera: not declared and not named by the session")
    elif reference not in cameras:
        problems.append(f"reference_camera: {reference!r} is not among the expected cameras {cameras}")
    elif ego is not None and reference != ego:
        problems.append(f"reference_camera: {reference!r} is not the session's ego camera {ego!r}")
    return cameras, reference, problems


def view_ids(
    delivery: Delivery, cameras: list[str], reference: str | None, take: Take
) -> tuple[dict[str, str], list[str]]:
    _roles, by_camera, _ = camera_roles(delivery, take)
    views: dict[str, str] = {}
    for camera in cameras:
        suffix = delivery.views.get(camera) or (
            "main" if camera == reference else ROLE_VIEWS.get(by_camera.get(camera, ""), camera)
        )
        views[camera] = full_id(suffix)
    problems = ["view_ids: two cameras map to the same video ID"] if len(set(views.values())) != len(views) else []
    return views, problems


def head_T_camera(delivery: Delivery, take: Take) -> tuple[np.ndarray | None, str, str | None]:
    """The camera pose in the headset frame, its source, and why it is unusable (None when usable)."""
    value = delivery.head_T_camera
    if isinstance(value, str) and value != "from_session":
        return None, "delivery", f"head_T_camera must be from_session or a rigid 4x4 transform, not {value!r}"
    if isinstance(value, str) or value is None:
        name = "head_camera_extrinsics.json"
        data = take.session_json(name)
        source = f"session:{name}"
        if data is None:
            return None, source, ("unreadable or not a JSON object" if take.session_has(name) else Absent("absent"))
        legacy = delivery.convention == LEGACY_CONVENTION
        key = "T_headset_camera" if legacy else "T_headset_camera_openxr"
        matrix = rigid(data.get(key))
        return matrix, source, None if matrix is not None else f"{key} is missing or not a rigid 4x4 transform"
    matrix = rigid(value)
    why = None
    if matrix is None:
        why = "not a rigid 4x4 transform"
    elif delivery.convention not in CONVENTIONS:
        why = f"explicit transforms must declare transforms.convention: one of {CONVENTIONS}"
        matrix = None
    return matrix, "delivery", why


class Absent(str):
    """A reason that evidence was never supplied, as opposed to supplied and unusable: the first leaves the
    outputs that need it unavailable, the second blocks the take."""


def geometry_fields(sides: Iterable[str]) -> frozenset[str]:
    """The delivered hand geometry fields of ``sides``."""
    return frozenset(f"observation.state.hand_{side}_cam{tail}" for side in sides for tail in ("", "_rotation"))


#: The camera pose fields; they need the head pose and the head-to-camera transform.
CAMERA_FIELDS = frozenset(["observation.state.camera_position", "observation.state.camera_rotation"])

OMITTABLE_FIELDS = frozenset(
    sorted(CAMERA_FIELDS)
    + [f"{side}_hand_{kind}" for side in ("left", "right") for kind in ("mask", "confidence")]
    + sorted(geometry_fields(("left", "right")))
)


def source_latency(take: Take, source: str, delivery: Delivery | None = None) -> tuple[float | None, str]:
    """The latency (s) of ``source`` under the historical calibration timebase, and where it came from.

    When the delivery's ``clock.latency_overrides`` applies (the session streams a source of type
    ``when_session_streams``) and ``source``'s own type is a key of ``latency_s``, that latency wins. Otherwise
    the episode's recorded ``latency`` mapping, then the session ``config.yaml`` entry. Returns
    ``(None, reason)`` when none is recorded."""
    config = take.session_yaml("config.yaml") or {}
    sources = [*(config.get("video_sources") or []), *(config.get("numeric_sources") or [])]
    entry = next((s for s in sources if isinstance(s, dict) and s.get("name") == source), {})
    streams = delivery is not None and any(
        isinstance(s, dict) and s.get("type") == delivery.latency_when for s in sources
    )
    if streams and entry.get("type") in delivery.latency_by_type:
        return delivery.latency_by_type[entry["type"]], "delivery_override"
    recorded = take.attrs.get("latency")
    if isinstance(recorded, dict) and isinstance(recorded.get(source), (int, float)):
        return float(recorded[source]), "episode"
    if isinstance(entry.get("latency"), (int, float)):
        return float(entry["latency"]), "config"
    return None, f"no latency recorded for {source}"


def timing_qualified(take: Take, source: str, delivery: Delivery) -> bool:
    """Whether the times this delivery uses for ``source`` are qualified event times.

    Without ``click_reference`` that is the recorded capture clock. Under it the times are ``receive_time -
    latency``, which the capture clock's qualification says nothing about: only a latency the episode itself
    recorded qualifies them, a configured or overridden one does not."""
    if delivery.latency != LATENCY_CLICK_REFERENCE:
        return take.qualified(source)
    return source_latency(take, source, delivery)[1] == "episode"


def unavailable_fields(delivery: Delivery) -> frozenset[str]:
    """The output fields the delivery declares unavailable: the four hand label fields when ``hands.evidence``
    is ``unavailable``."""
    if delivery.hand_evidence != UNAVAILABLE:
        return frozenset()
    return frozenset(f"{side}_hand_{kind}" for side in SIDES for kind in ("mask", "confidence"))


def controller_T_glove(delivery: Delivery, take: Take | None = None) -> tuple[dict[str, np.ndarray] | None, str | None]:
    """Controller-to-glove-wrist transforms: explicit per side, or ``from_session`` in the legacy convention."""
    if delivery.raw.get("transforms", {}).get("controller_T_glove") == "from_session":
        if delivery.convention != LEGACY_CONVENTION or take is None:
            return None, "controller_T_glove: from_session is defined only for transforms.convention: legacy_umi"
        return _legacy_wrist_offsets(take, delivery)
    supplied = delivery.raw.get("transforms", {}).get("controller_T_glove")
    if supplied is not None and not isinstance(supplied, Mapping):
        return None, "controller_T_glove must map left and right to rigid 4x4 transforms"
    if all(delivery.controller_T_glove.get(s) is None for s in SIDES):
        if delivery.controller_T_glove:
            return None, "controller_T_glove needs a rigid 4x4 for left and right"
        return None, Absent("controller_T_glove is not supplied")
    out = {s: rigid(delivery.controller_T_glove.get(s)) for s in SIDES}
    if any(m is None for m in out.values()):
        return None, "controller_T_glove needs a rigid 4x4 for left and right"
    if delivery.convention not in CONVENTIONS:
        return None, f"explicit transforms must declare transforms.convention: one of {CONVENTIONS}"
    return out, None  # type: ignore[return-value]


def _legacy_wrist_offsets(take: Take, delivery: Delivery) -> tuple[dict[str, np.ndarray] | None, str | None]:
    """The skeleton's frame in the controller frame per side, as the historical click calibration drew it:
    ``inverse([R|t]) @ R_corr @ Rz(joint_z_side) @ Ry(flip)``.

    ``R`` and ``t`` are the file's ``hand_<side>_pico_rotation`` and ``_translation`` (the export stores
    ``inverse([R|t])`` as the wrist frame times ``R_corr`` transposed, so the wrist frame is recovered with
    ``R_corr`` itself); ``R_corr`` is the fixed-axis xyz Euler turn ``corr_<side>_deg``. The skeleton is attached
    at the wrist turned by the side's joint-frame rotation, which also rotates joint positions, so it is part of
    this transform and the delivery's ``joint_basis`` stays identity. The joint-frame angles are not stored in the
    session and must be stated by the delivery under ``transforms.legacy_joint_frame``."""
    from scipy.spatial.transform import Rotation

    name = "wrist_calibration_offsets.json"
    data = take.session_json(name)
    if not isinstance(data, dict):
        if take.session_has(name):
            return None, f"{name} is unreadable or not a JSON object"
        return None, Absent(f"{name} is absent")
    frame = delivery.raw.get("transforms", {}).get("legacy_joint_frame")
    if frame is None:
        return None, Absent("transforms.legacy_joint_frame is not stated")
    try:
        z_deg = {s: float(frame["z_deg"][s]) for s in SIDES}
        flip = np.asarray(frame["flip_deg"], dtype=np.float64)
        if flip.shape != (3,) or not np.isfinite(flip).all() or not np.isfinite(list(z_deg.values())).all():
            raise ValueError
    except (TypeError, KeyError, ValueError):
        return None, "transforms.legacy_joint_frame needs z_deg for left and right and a 3-element flip_deg"
    out: dict[str, np.ndarray] = {}
    for side in SIDES:
        entry = data.get(side) if isinstance(data.get(side), dict) else {}
        try:
            rot = np.asarray(entry.get(f"hand_{side}_pico_rotation"), dtype=np.float64)
            trans = np.asarray(entry.get(f"hand_{side}_pico_translation"), dtype=np.float64)
            corr = np.asarray(data.get(f"corr_{side}_deg"), dtype=np.float64)
        except (TypeError, ValueError):
            return None, f"{side} wrist offsets are not numbers"
        if rot.shape != (3, 3) or trans.shape != (3,) or corr.shape != (3,) or not np.isfinite(corr).all():
            return None, f"{side} wrist offsets need a 3x3 rotation, a 3-vector translation and corr_{side}_deg"
        base = np.eye(4)
        base[:3, :3], base[:3, 3] = rot, trans
        if rigid(base) is None:
            return None, f"{side} wrist offset rotation is not a rotation"
        correction, joint = np.eye(4), np.eye(4)
        correction[:3, :3] = Rotation.from_euler("xyz", corr, degrees=True).as_matrix()
        joint[:3, :3] = (
            Rotation.from_euler("xyz", [0.0, 0.0, z_deg[side]], degrees=True).as_matrix()
            @ Rotation.from_euler("xyz", flip, degrees=True).as_matrix()
        )
        out[side] = np.linalg.inv(base) @ correction @ joint
    return out, None


def joint_basis(delivery: Delivery) -> tuple[np.ndarray | None, str | None]:
    value = delivery.joint_basis
    if value == "identity":
        return np.broadcast_to(np.eye(4), (21, 4, 4)).copy(), None
    if value is None:
        return None, Absent("joint_basis is not set")
    matrix = rigid(value, (21, 4, 4))
    return matrix, None if matrix is not None else "joint_basis must be 21 rigid 4x4 transforms"


def calibration(
    delivery: Delivery, take: Take, views: Mapping[str, str], sizes: Mapping[str, tuple[int, int]]
) -> tuple[dict[str, Any], dict[str, Any], list[str], list[str]]:
    """Per-view calibration for the delivered pixels.

    Returns ``(views, features, unavailable, errors)``: the writer's ``calibration["views"]``, the
    ``calibration_features`` that bind each intrinsics vector to its decoded frame size, the video IDs whose
    calibration is unavailable (delivered as explicit nulls) and the reasons a calibration is unusable."""
    explicit = delivery.calibration if isinstance(delivery.calibration, Mapping) else None
    _, role_of, _ = camera_roles(delivery, take)
    out: dict[str, Any] = {}
    features: dict[str, Any] = {}
    unavailable: list[str] = []
    errors: list[str] = []
    for camera, video_id in views.items():
        suffix = video_id.removeprefix(IMAGE_PREFIX)
        width, height = sizes[camera]
        if explicit is not None:
            entry = explicit.get(suffix)
            frame = (entry or {}).get("frame") if isinstance(entry, Mapping) else None
            out[video_id] = (
                {k: entry[k] for k in ("model", "parameter_names", "intrinsics") if k in entry}
                if isinstance(entry, Mapping)
                else None
            )
        else:
            data = (
                take.session_json(ROLE_INTRINSICS[role_of[camera]]) if role_of.get(camera) in ROLE_INTRINSICS else None
            )
            entry, frame, why = _session_entry(data)
            out[video_id] = entry
            if why:
                errors.append(f"{video_id}: the session intrinsics are unusable: {why}")
        if out[video_id] is None:
            unavailable.append(video_id)
            continue
        size = None if frame is None else (frame.get("width"), frame.get("height"))
        if size is None or None in size:
            errors.append(f"{video_id}: calibration does not state the pixel size it describes")
        elif tuple(size) != (width, height):
            errors.append(
                f"{video_id}: calibration describes {size[0]}x{size[1]} pixels but the video is {width}x{height}"
            )
        features[f"camera_intrinsics/{suffix}"] = {
            "shape": [len(out[video_id]["parameter_names"])],
            "frame": {"width": width, "height": height},
        }
    return out, features, unavailable, errors


def _session_entry(data: dict[str, Any] | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """``(entry, frame, error)`` from a session intrinsics file; every supported distortion term is kept."""
    if data is None:
        return None, None, None
    k = rigid_free(data.get("K"), (3, 3))
    model = data.get("model")
    if k is None or not isinstance(model, str) or model not in DISTORTION:
        return None, None, "needs a 3x3 K and a pinhole or fisheye model"
    try:
        coeffs = np.asarray(data.get("dist_coeffs") or [], dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None, None, "dist_coeffs are not numbers"
    if coeffs.size and (coeffs.size not in DISTORTION[model] or not np.isfinite(coeffs).all()):
        return None, None, f"{model} distortion has {coeffs.size} coefficients; supported: {sorted(DISTORTION[model])}"
    names = DISTORTION[model][coeffs.size] if coeffs.size else ()
    entry = {
        "model": model,
        "parameter_names": ["fx", "fy", "cx", "cy", *names],
        "intrinsics": [float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]), *map(float, coeffs)],
    }
    size = data.get("image_size_wh")
    frame = None
    if isinstance(size, (list, tuple)) and len(size) == 2:
        if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size):
            return None, None, "image_size_wh must be two positive integers"
        frame = {"width": int(size[0]), "height": int(size[1])}
    return entry, frame, None


def rigid_free(value: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return array if array.shape == shape and np.isfinite(array).all() else None


def fixed_extrinsics(delivery: Delivery, views: Mapping[str, str]) -> tuple[dict[str, Any], list[str]]:
    """Fixed camera-to-camera transforms ``T_<i>_<j>`` from the delivery file, checked against the delivered views."""
    out: dict[str, Any] = {}
    errors: list[str] = []
    suffixes = {v.removeprefix(IMAGE_PREFIX) for v in views.values()}
    for name, value in delivery.extrinsics.items():
        parts = name.split("_", 2)
        matrix = rigid(value)
        if len(parts) != 3 or parts[0] != "T" or matrix is None:
            errors.append(f"extrinsics {name!r} must be T_<i>_<j> with a rigid 4x4 transform")
        elif not any(name == f"T_{a}_{b}" for a in suffixes for b in suffixes if a != b):
            errors.append(f"extrinsics {name!r} does not name two delivered views")
        else:
            out[name] = matrix
    return out, errors
