# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inventory, evidence and alignment of one native take: everything decided before any video is encoded."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import hands, rows, subtasks, video
from . import metadata as meta
from .native import Take, UnsupportedFormat, fingerprint
from .reports import TakeReport

#: Fixed namespace of the episode IDs the converter derives for takes that record none.
EPISODE_ID_NAMESPACE = uuid.UUID("4a00b104-62c4-4092-b331-6aad3ab7934d")


def _supplied_id(delivery: meta.Delivery, path: Path) -> tuple[str | None, str | None]:
    """The ID the delivery file supplies for the take at ``path``, and a problem when the key is ambiguous."""
    resolved = path.resolve()
    relative = None
    if delivery.base is not None:
        try:
            relative = resolved.relative_to(delivery.base).as_posix()
        except ValueError:
            relative = None
    posix = resolved.as_posix()
    hits = [
        key for key in delivery.episode_ids if key == relative or posix == key or posix.endswith("/" + key.strip("/"))
    ]
    if len(hits) > 1:
        return None, f"episode_ids keys {sorted(hits)} all name this take"
    return (delivery.episode_ids[hits[0]] if hits else None), None


def resolve_episode_id(take: Take, tree: str, delivery: meta.Delivery, path: Path, report: TakeReport) -> str:
    """The take's episode ID and, in the report, where it came from.

    The recorded ID wins, then one the delivery file supplies, then a stable UUID derived from the take's content
    digest. The derived ID uses no path, so it survives moving the take; a copy with the same content gets the same ID
    and is reported as a duplicate by the caller, never overwritten.
    """
    recorded = take.episode_id()
    supplied, problem = _supplied_id(delivery, path)
    if problem is not None:
        report.add("episode_id.ambiguous", problem)
    if recorded is not None:
        report.episode_id_origin = "recorded"
        if supplied is not None and supplied != recorded:
            report.add(
                "episode_id.conflict",
                f"the delivery file supplies {supplied!r} for a take that records {recorded!r}; the recorded ID is kept",
                "warning",
            )
        return recorded
    if supplied is not None:
        report.episode_id_origin = "supplied"
        report.add("episode_id.supplied", "the take records no episode ID; the delivery file supplies one", "info")
        return supplied
    report.episode_id_origin = "derived"
    report.add(
        "episode_id.derived",
        "the take records no episode ID; a stable one is derived from the take's content digest",
        "info",
        basis="tree_sha256",
    )
    return str(uuid.uuid5(EPISODE_ID_NAMESPACE, tree))


@dataclass
class Prepared:
    """A take that passed inventory, evidence and alignment, ready for writing."""

    take: Take
    report: TakeReport
    episode_id: str
    reference: str
    cameras: list[str]
    views: dict[str, str]
    plan: rows.Plan
    inputs: rows.Inputs
    metadata: dict[str, Any]
    calibration: dict[str, Any]
    features: dict[str, Any]
    extrinsics: dict[str, Any]
    frame_sizes: dict[str, tuple[int, int]]
    occurrences: list[subtasks.Occurrence] = field(default_factory=list)
    subtask_columns: dict[str, str] = field(default_factory=dict)
    geometry: tuple[Any, ...] = ()
    unavailable: frozenset[str] = frozenset()
    #: The glove stream this take was prepared with, which may differ from the delivery's default.
    glove: str = meta.DEFAULT_GLOVE

    @property
    def video_ids(self) -> list[str]:
        return [self.views[c] for c in self.cameras]


def _shape_ok(take: Take, source: str, array: str, tail: tuple[int, ...]) -> bool:
    return take.shape(source, array) == (take.rows(source), *tail)


def _hand_sides(
    delivery: meta.Delivery,
    take: Take,
    have_offsets: bool,
    offsets_why: str | None,
    have_basis: bool,
    basis_why: str | None,
) -> tuple[tuple[str, ...], dict[str, str], dict[str, str]]:
    """The hands whose geometry this take can deliver, and why each missing input leaves the others unavailable.

    Missing evidence is never replaced by a default: a hand lacking the controller-to-glove transform, the joint
    basis or recorded per-joint validity delivers no geometry."""
    why: dict[str, str] = {}
    unusable: dict[str, str] = {}
    for have, what, reason in (
        (have_offsets, "controller_to_glove_offsets", offsets_why),
        (have_basis, "joint_basis", basis_why),
    ):
        if not have:
            (why if isinstance(reason, meta.Absent) or reason is None else unusable)[what] = reason or "absent"
    sides = [] if why or unusable else list(meta.SIDES)
    if delivery.glove not in take.numeric:
        why, sides = {delivery.glove: "the take has no such stream"}, []
    elif delivery.glove == meta.AVATAR_GLOVE:
        why[f"{meta.AVATAR_GLOVE}_keypoint_layout"] = (
            "the Avatar keypoint joint order, units and frame are not verified against the recorder"
        )
        sides = []
    elif delivery.glove in take.groups and delivery.validity != meta.LEGACY_VALIDITY:
        for side in meta.SIDES:
            if not take.has(delivery.glove, f"{side}_hand_joint_valid"):
                if side in sides:
                    sides.remove(side)
                why[f"{side}_hand_joint_valid"] = "per-joint validity was not recorded"
    return tuple(sides), why, unusable


def prepare_take(
    path: Path,
    delivery: meta.Delivery,
    labels: Mapping[str, hands.Labels] | None,
    *,
    fields: bool,
) -> tuple[TakeReport, Prepared | None]:
    """Inventory, evidence and alignment of one take; with ``fields`` also a full pass over the row math."""
    report = TakeReport(source=str(path))
    try:
        take = Take(path)
    except UnsupportedFormat as error:
        report.add("source.unsupported_format", str(error))
        return report, None
    except Exception as error:  # noqa: BLE001 - an unreadable take is reported, not raised
        report.add("source.unreadable", f"{type(error).__name__}: {error}")
        return report, None
    if not delivery.glove_explicit and delivery.glove not in take.numeric and meta.AVATAR_GLOVE in take.numeric:
        delivery = replace(delivery, glove=meta.AVATAR_GLOVE)
        report.add(
            "glove.source_selected",
            f"the take has no {meta.DEFAULT_GLOVE} stream; {meta.AVATAR_GLOVE} is used as the glove stream",
            "info",
            glove=meta.AVATAR_GLOVE,
        )
    report.streams = {
        "cameras": {c: take.rows(c) for c in take.cameras},
        "tracking": {n: take.rows(n) for n in take.numeric},
    }
    try:
        report.source_hashes, tree = fingerprint(path)
    except OSError as error:
        report.add("source.unreadable", f"{type(error).__name__}: {error}")
        return report, None
    report.source_hashes["tree"] = tree
    episode_id = resolve_episode_id(take, tree, delivery, path, report)
    report.episode_id = episode_id
    if take.aligned:
        report.add("source.aligned", "an aligned copy is not a raw take; convert the raw recording")
    if take.quarantined:
        report.add("source.quarantined", "the take was marked bad or quarantined by capture checks")
    if take.mock:
        report.add("source.mock_data", "the take was recorded with mock data; its shard is marked as such", "warning")
    if not take.groups:
        report.add(
            "source.no_streams",
            "the take records no stream arrays and so no sample times; nothing can be aligned or delivered",
        )
        return report, None
    cameras, reference, problems = meta.expected_cameras(delivery, take)
    for problem in problems:
        report.add("evidence.missing", problem)
    stated, _, _ = meta.camera_roles(delivery, take, fallback=False)
    for role, camera in meta.role_fallbacks(delivery, take, stated).items():
        report.add(
            "camera_roles.fallback",
            f"the session does not record a {role} camera; stream {camera!r} is taken as {role} by name",
            "info",
            camera=camera,
            role=role,
        )
    for camera in cameras:
        if camera not in take.groups:
            report.add("source.camera_missing", f"expected camera {camera!r} has no recorded stream", camera=camera)
        elif camera not in take.mp4:
            report.add("source.camera_missing", f"expected camera {camera!r} has no MP4 file", camera=camera)
    unexpected = [c for c in take.cameras if c not in cameras]
    if unexpected:
        report.add("source.camera_unexpected", f"recorded cameras {unexpected} are not delivered", "warning")
    pose_why: dict[str, str] = {}
    if delivery.pico not in take.numeric:
        pose_why[delivery.pico] = "the take has no such stream"
    others = [n for n in take.numeric if n not in (delivery.pico, delivery.glove)]
    if others:
        report.add("source.not_delivered", f"recorded streams {others} are not delivered", "warning", sources=others)
    glove, glove_why = meta.controller_T_glove(delivery, take)
    basis, basis_why = meta.joint_basis(delivery)
    head, head_source, why = meta.head_T_camera(delivery, take)
    if head is None and isinstance(why, meta.Absent):
        pose_why["head_camera_extrinsics"] = why
    pose = not pose_why
    sides, unavailable_why, unusable_why = _hand_sides(
        delivery, take, glove is not None, glove_why, basis is not None, basis_why
    )
    if not pose:
        sides = ()
    # One definition of the arrays each source must hold and the per-row shape of each.
    required: dict[tuple[str, str], tuple[int, ...]] = {(c, "capture_time"): () for c in cameras if c in take.cameras}
    if pose:
        required[(delivery.pico, "capture_time")] = ()
        required.update({(delivery.pico, f"{n}_pose"): (4, 4) for n in ("head", *sides)})
    required[(delivery.glove, "capture_time")] = ()
    required.update({(delivery.glove, meta.pose_array(delivery.glove, s)): (25, 4, 4) for s in meta.SIDES})
    # Validity may be absent (legacy takes, reported below) but must be well formed when present.
    optional = {(delivery.glove, f"{s}_hand_joint_valid"): (25,) for s in meta.SIDES}
    if delivery.glove == meta.AVATAR_GLOVE:
        optional.update(
            {
                (delivery.glove, f"{s}_hand_joints_{c}"): (meta.CHANNEL_JOINTS,)
                for s in meta.SIDES
                for c in meta.AVATAR_CHANNELS
            }
        )
    for (source, array), tail in {**required, **optional}.items():
        if source not in take.groups:
            continue
        if not take.has(source, array):
            if (source, array) in required:
                report.add("source.array_missing", f"{source} has no {array} array", source=source, array=array)
        elif not _shape_ok(take, source, array, tail):
            report.add(
                "source.array_shape",
                f"{source}.{array} has shape {take.shape(source, array)}, expected (rows, {', '.join(map(str, tail))})",
                source=source,
                array=array,
            )
    # Under click_reference the clock comes from receive_time, so its length must match capture_time.
    for source in take.groups:
        if take.has(source, "capture_time") and take.has(source, "receive_time"):
            captured, received = take.shape(source, "capture_time"), take.shape(source, "receive_time")
            if captured[:1] != received[:1]:
                report.add(
                    "source.array_length",
                    f"{source}.capture_time has {captured[0] if captured else 0} rows but receive_time has "
                    f"{received[0] if received else 0}",
                    source=source,
                )
    views, problems = meta.view_ids(delivery, cameras, reference, take)
    for problem in problems:
        report.add("evidence.missing", problem)
    sizes: dict[str, tuple[int, int]] = {}
    for camera in (c for c in cameras if c in take.cameras):
        width, height, count = video.size_and_count(take.video_path(camera))
        sizes[camera] = (width, height)
        if width <= 0 or height <= 0:
            report.add("source.video", f"{camera}.mp4 cannot be read", camera=camera)
        elif count and count != take.rows(camera):
            report.add(
                "source.frame_count",
                f"{camera}.mp4 has {count} frames but {take.rows(camera)} recorded rows",
                camera=camera,
            )
    if head is None and not isinstance(why, meta.Absent):
        report.add(
            "evidence.missing",
            f"required evidence is missing or invalid: head_camera_extrinsics: {why}",
            evidence="head_camera_extrinsics",
        )
    for what, reason in unusable_why.items():
        report.add(
            "evidence.missing", f"required evidence is invalid: {what}: {reason}", evidence=what
        )  # supplied but unusable: never treated as absent
    for what, reason in pose_why.items():
        report.add(
            "evidence.unavailable",
            f"{what} is unavailable for this take ({reason}); the camera pose and every hand pose expressed in the "
            "camera frame are delivered as unavailable and every other check runs normally",
            "warning",
            evidence=what,
        )
    for what, reason in unavailable_why.items():
        report.add(
            "evidence.unavailable",
            f"{what} is unavailable for this take ({reason}); the hand geometry it feeds is delivered as unavailable "
            "and every other check runs normally",
            "warning",
            evidence=what,
        )
    if not report.ok or reference is None:
        return report, None
    calibration, features, unavailable, errors = meta.calibration(delivery, take, views, sizes)
    for video_id in unavailable:
        report.add("backfill.calibration", f"{video_id} calibration unavailable; delivered as null", "warning")
    for error in errors:
        report.add("calibration.invalid", error)
    extrinsics, errors = meta.fixed_extrinsics(delivery, views)
    for error in errors:
        report.add("calibration.invalid", error)
    metadata = {key: None for key in meta.REQUIRED_METADATA}
    metadata.update({"task": take.attrs.get("task_description")}, **delivery.episode_metadata)
    metadata["episode_id"] = episode_id
    for key in meta.REQUIRED_METADATA:
        if metadata.get(key) is None:
            report.add("backfill.metadata", f"{key} is not supplied; delivered as null", "warning", key=key)
    if not report.ok:
        return report, None
    plan = rows.plan_take(take, delivery, reference, cameras, sides, pose)
    for code, message, detail in plan.problems:
        report.add(code, message, **detail)
    for code, message, detail in plan.warnings:
        report.add(code, message, "warning", **detail)
    if delivery.convention == meta.LEGACY_CONVENTION:
        report.add(
            "hand.geometry_unverified",
            "hand geometry comes from the historical legacy_umi chain, which has been seen to place hands well "
            "away from their position in the image and whose cause is unresolved; the delivery does not verify it",
            "warning",
        )
    report.frames, report.omissions = plan.frames, plan.omissions
    if plan.frames > 1:
        measured = (plan.frames - 1) / float(plan.times[-1] - plan.times[0])
        if abs(measured - plan.fps) > 0.01 * plan.fps:
            report.add(
                "capture.irregular_rate",
                f"the delivered exposures average {measured:.3g} fps against the nominal {plan.fps}; gaps are kept "
                "in the presentation times and not filled",
                "warning",
                measured_fps=measured,
                nominal_fps=plan.fps,
            )
    report.streams["ledger"] = plan.ledger
    if not report.ok:
        return report, None
    report.streams["correspondence"] = {
        camera: {
            "native_rows": [int(plan.index[camera][0]), int(plan.index[camera][-1])],
            "timing": "qualified" if meta.timing_qualified(take, camera, delivery) else "accepted_unqualified",
            "verified_by_content": False,
        }
        for camera in cameras
    }
    labels_for = (
        (None, [])
        if delivery.hand_evidence == meta.UNAVAILABLE
        else hands.per_row(
            (labels or {}).get(episode_id),
            plan.index[reference],
            take.array(reference, "capture_time")[plan.index[reference]],
        )
        if delivery.hand_evidence
        else (None, ["the delivery file names no hand evidence (hands.evidence)"])
    )
    label_arrays, label_problems = labels_for
    for problem in label_problems:
        report.add(
            "evidence.missing", f"hand visibility and confidence: {problem}", evidence="hand_visibility_and_confidence"
        )
    occurrences, columns, problems = subtasks.build(
        delivery.subtasks.get(episode_id), plan.times, plan.origin, plan.fps
    )
    for problem in problems:
        report.add("subtask.invalid", problem)
    if not report.ok:
        return report, None
    report.streams["head_camera_extrinsics"] = head_source if head is not None else "unavailable"
    report.streams["subtasks"] = {"tier": "T1_T2" if occurrences else "T1", "occurrences": len(occurrences)}
    inputs = rows.Inputs(head, glove, basis, label_arrays, sides, pose)  # type: ignore[arg-type]
    prepared = Prepared(
        take, report, episode_id, reference, cameras, views, plan, inputs, metadata, calibration, features, extrinsics, sizes,
        occurrences, columns, glove=delivery.glove,
    )  # fmt: skip
    prepared.unavailable = (
        meta.unavailable_fields(delivery)
        | meta.geometry_fields(side for side in meta.SIDES if side not in sides)
        | (frozenset() if pose else meta.CAMERA_FIELDS)
    )
    labels_unavailable = prepared.unavailable & meta.unavailable_fields(delivery)
    if labels_unavailable:
        report.add(
            "hand.tracking_quality_unknown",
            "hand visibility and confidence are not recorded and are delivered as unavailable; the glove's "
            "tracking quality is unknown for every row",
            "warning",
            unavailable=sorted(labels_unavailable),
        )
    prepared.geometry = (
        plan.fps,
        tuple(sorted(prepared.unavailable)),
        tuple(sorted((views[c], *sizes[c]) for c in cameras)),
        tuple(sorted(columns.items())),
        tuple(
            sorted(
                (
                    v,
                    tuple(e["parameter_names"]) if e else None,
                    tuple(
                        sorted(
                            features.get(f"camera_intrinsics/{v.removeprefix(meta.IMAGE_PREFIX)}", {})
                            .get("frame", {})
                            .items()
                        )
                    ),
                )
                for v, e in calibration.items()
            )
        ),
    )
    if fields:
        stats: dict[str, int] = {}
        try:
            for _ in rows.iter_fields(take, delivery, plan, inputs, stats=stats):
                pass
        except rows.MissingEvidence as error:
            report.add("evidence.missing", str(error), evidence=error.what)
            return report, None
        for key, count in stats.items():
            report.add(
                "hand.tracking_failed",
                f"{key}: {count} rows delivered with zero confidence",
                "warning",
                rows=count,
                side=key,
            )
        report.streams["row_stats"] = stats
    report.source_hashes.update({f"session:{Path(p).name}": h for p, h in sorted(take.session_reads.items())})
    return report, prepared
