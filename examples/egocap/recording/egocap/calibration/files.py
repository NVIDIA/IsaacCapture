# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station's calibration files: their names, and reading the two that other calibrations are solved from.

A station keeps one flat directory of calibration JSONs (``egocap.core.data_root.calibration_dir``). The
recorder copies them into every session under the same names, so the names are a contract with whatever reads
a recording later. The recorder's list is its own, in the backend, in an order a take's configuration digest
depends on; ``test_calibration_station_store`` holds it to the names the station store installs. Errors here
name a file, never a directory: they are shown to an operator in a browser.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from egocap.recording.episode_layout import fsync_dir

from .provenance import layout_problem

HEAD_INTRINSICS = "head_camera_intrinsics.json"
HEAD_EXTRINSICS = "head_camera_extrinsics.json"
LEFT_WRIST_INTRINSICS = "left_wrist_camera_intrinsics.json"
RIGHT_WRIST_INTRINSICS = "right_wrist_camera_intrinsics.json"
WRIST_OFFSETS = "wrist_calibration_offsets.json"

#: The intrinsics file of the camera filling each station role.
ROLE_INTRINSICS = {
    "ego": HEAD_INTRINSICS,
    "wrist_left": LEFT_WRIST_INTRINSICS,
    "wrist_right": RIGHT_WRIST_INTRINSICS,
}

#: In a session whose video was corrected when it was recorded, the lens calibration each role's correction
#: was built from. The role's own intrinsics file then describes the corrected picture, which is what a reader
#: of a session's video expects that file to describe.
HEAD_LENS_INTRINSICS = "head_camera_lens_intrinsics.json"
LEFT_WRIST_LENS_INTRINSICS = "left_wrist_camera_lens_intrinsics.json"
RIGHT_WRIST_LENS_INTRINSICS = "right_wrist_camera_lens_intrinsics.json"
ROLE_LENS_INTRINSICS = {
    "ego": HEAD_LENS_INTRINSICS,
    "wrist_left": LEFT_WRIST_LENS_INTRINSICS,
    "wrist_right": RIGHT_WRIST_LENS_INTRINSICS,
}

#: How far each camera's recorded frame times lag a time code it filmed, by camera role, as the camera latency
#: measurement installs it (``camera_latency.py``).
CAMERA_LATENCY = "camera_latency.json"

#: The record a session carries of which camera filled each camera role when it was opened. It is no
#: calibration: it says whose the role-named files beside it are, which they cannot all say themselves.
SESSION_CAMERA_ROLES = "camera_roles.json"

#: Which tracking the poses behind a head-camera position or a pair of wrist offsets came from, as those two
#: kinds of file state it. This project's head and controller poses are the OpenXR ones. A file made from
#: another source's poses carries the same keys and holds transforms for other poses.
POSE_SOURCE_KEY = "pose_source"
OPENXR_POSES = "openxr"

#: OpenCV's radial-tangential lens model, and its fisheye model. A file says which its coefficients belong to.
PINHOLE = "pinhole"
FISHEYE = "fisheye"
#: What each model's ``distortion_model`` key says, for a reader that wants the coefficients' names.
DISTORTION_NAMES = {PINHOLE: "k1_k2_p1_p2_k3", FISHEYE: "k1_k2_k3_k4"}
#: How many coefficients each model's distortion vector may hold.
_MODEL_LENGTHS = {PINHOLE: (5, 8, 12, 14), FISHEYE: (4,)}


class CalibrationFileError(ValueError):
    """A calibration file that is missing, unreadable or not of the expected shape."""


@dataclass(frozen=True)
class Intrinsics:
    """A camera's solved intrinsics: its matrix, its distortion, and the image size they were solved at."""

    K: np.ndarray
    dist: np.ndarray
    image_size_wh: tuple[int, int]
    #: The whole file, for the provenance fields (solve quality, board) a consumer may check.
    record: dict[str, Any]
    #: Which lens model ``dist`` belongs to: ``PINHOLE`` or ``FISHEYE``. The two project differently, so
    #: nothing may read the coefficients without it.
    model: str = PINHOLE


def absent(path: Path | str) -> bool:
    """Whether nothing stands at ``path``. Out of reach is not absent: a read of it fails and says so.

    For a caller to whom "there is none" and "it cannot be looked at" mean different things: only the first
    lets it go on without the file. A link that leads nowhere is something that stands there.
    """
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        # Not ours to look at, or reached through a link that only leads back to itself.
        return False
    return False


def write_json(path: Path, record: Mapping[str, Any]) -> None:
    """Write a JSON file whole: beside its destination, flushed, and renamed over it.

    The name of the file written first is ours to choose, not a private temporary file's, so the result has
    the permissions of any new file. A station's calibration files, its plan and a run's streams state pass
    between the page and the launcher, which may run under different accounts; made owner-only, neither could
    read what the other wrote.
    """
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "x", encoding="utf-8") as file:
            json.dump(record, file, indent=2, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        # Renamed away by now, or left by a failure or an interrupt: it never stays beside the file it was for.
        # Where it could not even be made there is none to remove, and the failure itself is what is raised.
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
    fsync_dir(path.parent)


def _file_bytes(path: Path) -> bytes:
    """A calibration file's bytes; one that cannot be read is a ``CalibrationFileError`` naming the file."""
    try:
        return path.read_bytes()
    except OSError:
        # Absent, a directory, or not ours to read: an operator is told which file, never where it is.
        raise CalibrationFileError(f"{path.name} could not be read") from None


def _json_object(data: bytes, name: str) -> dict[str, Any]:
    """The JSON object a calibration file's bytes hold; ``name`` is the file named in an error."""
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        # ValueError, not JSONDecodeError: bytes that are not UTF-8 raise UnicodeDecodeError, which is one
        # too. Brackets nested too deep to parse are no more a calibration than a syntax error is.
        raise CalibrationFileError(f"{name} is not valid JSON") from None
    # Every reader looks fields up by name; a list or a number would fail there, far from the file's name.
    if not isinstance(value, dict):
        raise CalibrationFileError(f"{name} does not hold a JSON object")
    return value


def read_json_object(path: Path) -> dict[str, Any]:
    """The JSON object in a calibration file; anything else is a ``CalibrationFileError`` naming the file."""
    return _json_object(_file_bytes(path), path.name)


def read_json_object_with_sha256(path: Path) -> tuple[dict[str, Any], str]:
    """The JSON object in a calibration file and the SHA-256 of the bytes that hold it, from one read: read
    twice, a file replaced in between would be described by the hash of other content."""
    data = _file_bytes(path)
    return _json_object(data, path.name), hashlib.sha256(data).hexdigest()


def _matrix(record: dict[str, Any], key: str, shape: tuple[int, int], name: str) -> np.ndarray:
    """A finite matrix of the given shape from a file's record."""
    try:
        matrix = np.asarray(record.get(key), dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        # A file edited by hand can hold any of these: text or rows of unequal length (ValueError), an
        # object (TypeError), a whole number too large for a float (OverflowError).
        raise CalibrationFileError(f"{name}: {key} is not numeric") from None
    # Refused here, where the file can be named: OpenCV fails on a NaN or a wrong shape far from it.
    if matrix.shape != shape or not np.all(np.isfinite(matrix)):
        raise CalibrationFileError(f"{name}: {key} must be a finite {shape[0]}x{shape[1]} matrix")
    return matrix


def refuse_newer_layout(record: Mapping[str, Any], name: str) -> None:
    """Refuse a calibration file written in a layout newer than this build reads, before any of its keys is
    taken for what it means here. A file that states no layout is read as it always was."""
    problem = layout_problem(record, name)
    if problem is not None:
        raise CalibrationFileError(problem)


def intrinsics_from_record(record: dict[str, Any], name: str) -> Intrinsics:
    """The intrinsics an intrinsics file's record describes; ``name`` is the file named in an error."""
    refuse_newer_layout(record, name)
    K = _matrix(record, "K", (3, 3), name)
    # OpenCV's lens models read four numbers of this matrix. One that states a skew or another last row (from
    # another solver, or a hand edit) would be used as if it did not, and recorded as if it had been.
    if K[0, 1] != 0 or K[1, 0] != 0 or K[2].tolist() != [0.0, 0.0, 1.0]:
        raise CalibrationFileError(f"{name}: K must be [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]")
    try:
        # Flattened, so a vector saved as one row and one saved as one column read the same.
        dist = np.asarray(record.get("dist_coeffs"), dtype=np.float64).ravel()
    except (TypeError, ValueError, OverflowError):
        # The same errors as for a matrix, answered the same way: by naming the file.
        raise CalibrationFileError(f"{name}: dist_coeffs is not numeric") from None
    if dist.size == 0 or not np.all(np.isfinite(dist)):
        raise CalibrationFileError(f"{name}: dist_coeffs must hold finite numbers")
    model = _model_of(record, dist.size, name)
    size = record.get("image_size_wh")
    # A bool is an int to Python, and no image is True pixels wide.
    sized = isinstance(size, list) and len(size) == 2 and all(type(n) is int and n > 0 for n in size)
    if not sized:
        raise CalibrationFileError(f"{name}: image_size_wh must be two positive whole numbers")
    return Intrinsics(K=K, dist=dist, image_size_wh=(size[0], size[1]), record=record, model=model)


def _model_of(record: dict[str, Any], coefficients: int, name: str) -> str:
    """The lens model a record's coefficients belong to, from its ``model`` key and their number."""
    model = record.get("model")
    if model is None:
        # A file from before the key existed is the radial-tangential model, the only one solved then. Four
        # numbers are never taken for fisheye by their count: four radial-tangential numbers look the same
        # and mean another lens.
        if coefficients not in _MODEL_LENGTHS[PINHOLE]:
            raise CalibrationFileError(
                f"{name}: {coefficients} distortion coefficients and no model; a file must say "
                f'"model": "{PINHOLE}" or "{FISHEYE}"'
            )
        return PINHOLE
    # A list or an object cannot even be looked up among the models' names: no lens model is anything but text.
    if not isinstance(model, str) or model not in _MODEL_LENGTHS:
        raise CalibrationFileError(f'{name}: model must be "{PINHOLE}" or "{FISHEYE}"')
    if coefficients not in _MODEL_LENGTHS[model]:
        wanted = " or ".join(str(n) for n in _MODEL_LENGTHS[model])
        raise CalibrationFileError(
            f"{name}: a {model} model has {wanted} distortion coefficients, not {coefficients}"
        )
    return model


def _showable(value: Any) -> bool:
    """Whether a value read from a file is text that can be shown. A file written by hand can hold half of a
    surrogate pair, which neither a terminal nor a reply to a page can encode."""
    if not isinstance(value, str):
        return False
    # Asked by encoding it, as whatever shows it would.
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def camera_stamp(camera: str) -> dict[str, str]:
    """What a calibration record states to name the camera it was made for: the stamp
    ``other_camera_problem`` holds a file against."""
    return {"camera": camera}


def other_camera_problem(record: Mapping[str, Any], camera: str | None, name: str) -> str | None:
    """Why the calibration file ``name``, whose content is ``record``, must not be used for ``camera``; None
    when it may.

    A solve stamps the camera it was made for, and a role can change hands afterwards: used for another
    camera, a lens model corrects and poses pictures that lens never took. None when the stamp names this
    camera, when there is no camera to hold it against, and when the file names none (one placed by hand).
    The sentence is written for an operator.
    """
    solved_for = record.get("camera")
    # No camera to hold it against, no stamp that names one, or the same camera: nothing to refuse.
    if camera is None or not _showable(solved_for) or solved_for == camera:
        return None
    # A stream that was only renamed trips this too, so the sentence says what clears it.
    return (
        f"{name} was solved for camera {solved_for!r}, and {camera!r} fills the role now; calibrate this camera "
        "to replace it"
    )


def camera_stamp_note(record: Mapping[str, Any], name: str) -> str | None:
    """What an operator should know of the lens file ``name`` when its record names no camera; None when it
    names one.

    The stamp is what ``other_camera_problem`` holds a file against. A file without it, from another tool or
    placed by hand, passes for any camera, one of the same picture size and another lens included.
    """
    if _showable(record.get("camera")):
        return None
    return f"{name} is not stamped for a camera, so it cannot be checked against the camera in this role"


def picture_size_note(
    installed: Intrinsics, picture_wh: tuple[int, int], name: str, *, lens_solved: bool
) -> str | None:
    """What an operator should know before a take of a camera whose picture is not the size the installed
    lens file ``name`` was solved at; None when it is that size.

    ``picture_wh`` is the size the camera's picture has now. ``lens_solved`` says what the take is for: a
    take that solves the lens replaces the file with one for the new size, and a take that solves the
    position alone builds on the file, which cannot be done across sizes. A changed size is most often a
    camera started in another picture mode, so both sentences say to look at that first.
    """
    had, has = tuple(installed.image_size_wh), tuple(picture_wh)
    if had == has:
        return None
    sizes = f"a {had[0]}x{had[1]} picture, and this camera now sends {has[0]}x{has[1]}"
    if lens_solved:
        return (
            f"{name} was solved on {sizes}. A solve from this take replaces it with one for the new size: "
            "if the size changed by mistake, set the camera's picture mode back before recording"
        )
    return (
        f"{name} is for {sizes}, so the camera's position cannot be solved against it. Solve the lens as "
        "well, or set the camera's picture mode back before recording"
    )


def states_pose_source(record: Mapping[str, Any]) -> bool:
    """Whether a head-camera position record says which poses it was made with, whatever it names.

    False for a file from before the stamp existed, the usual case on a station calibrated earlier, so a
    caller can say that more quietly than a file that names another source.
    """
    return record.get(POSE_SOURCE_KEY) is not None


def pose_source_problem(record: Mapping[str, Any], name: str) -> str | None:
    """Why the head-camera position or the wrist offsets in the file ``name`` must not be built on; None when
    they may.

    Both are transforms between tracked poses, right only for the poses they were made with. A record this
    project's tools write says its poses are the OpenXR ones. One that states another source reads without
    complaint and is wrong here by a fixed transform nothing shows. One that states none cannot be told
    apart from it, and its sentence says only what is known: the stamp is missing. A lens file is not
    asked: a lens is the same whatever tracks the headset.
    """
    if record.get(POSE_SOURCE_KEY) == OPENXR_POSES:
        return None
    if not states_pose_source(record):
        return f"{name} does not state its pose source: calibrate again to stamp it"
    return f"{name} was made with another tracking source or another tool: calibrate again"


def intrinsics_identity(intrinsics: Intrinsics) -> str:
    """A hash that is the same for the same camera model however its file was written out.

    Taken over the model, the image size, K and the coefficients as exact IEEE numbers, so two files that
    differ only in key order, spacing or provenance name the same calibration.
    """
    digest = hashlib.sha256()
    digest.update(intrinsics.model.encode())
    digest.update(np.asarray(intrinsics.image_size_wh, dtype="<i8").tobytes())
    digest.update(np.asarray(intrinsics.K, dtype="<f8").tobytes())
    digest.update(np.asarray(intrinsics.dist, dtype="<f8").tobytes())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    """The SHA-256 of a file's bytes, as the recorder stores for the calibration files it copies."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_intrinsics(path: Path) -> Intrinsics:
    """Read a camera intrinsics file."""
    return intrinsics_from_record(read_json_object(path), path.name)


def load_intrinsics_with_sha256(path: Path) -> tuple[Intrinsics, str]:
    """Read a camera intrinsics file once: what it describes, and the SHA-256 of the bytes that say so.

    For a caller that records the hash beside what it made of the file: read twice, a file replaced between
    the two reads would be recorded under the hash of a calibration that was never used.
    """
    data = _file_bytes(path)
    return intrinsics_from_record(_json_object(data, path.name), path.name), hashlib.sha256(data).hexdigest()


def load_headset_extrinsics(path: Path) -> np.ndarray:
    """Read ``T_headset_camera`` from a head-camera extrinsics file: the camera's optical frame expressed in
    the headset frame whose axes are X forward, Y left, Z up, in meters."""
    return load_headset_extrinsics_with_record(path)[0]


def load_headset_extrinsics_with_record(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """``T_headset_camera`` and the record it is part of, from one read: read twice, a file replaced in
    between would have its stamps and its lag held against another file's pose."""
    record = read_json_object(path)
    refuse_newer_layout(record, path.name)
    return _matrix(record, "T_headset_camera", (4, 4), path.name), record
