# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import os
import stat

import numpy as np
import pytest

from egocap.calibration import files as calibration_files
from egocap.calibration.files import (
    DISTORTION_NAMES,
    FISHEYE,
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    OPENXR_POSES,
    PINHOLE,
    POSE_SOURCE_KEY,
    ROLE_INTRINSICS,
    WRIST_OFFSETS,
    CalibrationFileError,
    absent,
    camera_stamp_note,
    file_sha256,
    intrinsics_identity,
    load_headset_extrinsics,
    load_headset_extrinsics_with_record,
    load_intrinsics,
    load_intrinsics_with_sha256,
    other_camera_problem,
    picture_size_note,
    pose_source_problem,
    read_json_object,
    states_pose_source,
    write_json,
)

K = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
GOOD = {
    "K": K,
    "dist_coeffs": [-0.3, 0.1, 0.0, 0.0, -0.02],
    "image_size_wh": [640, 480],
    "rms_calibrate_camera": 0.2,
}
#: A whole number too large for a float.
HUGE = 10**400


def _write(tmp_path, record, name=HEAD_INTRINSICS):
    path = tmp_path / name
    if isinstance(record, bytes):
        path.write_bytes(record)
    else:
        path.write_text(record if isinstance(record, str) else json.dumps(record))
    return path


def test_every_camera_role_has_its_own_intrinsics_file():
    assert set(ROLE_INTRINSICS) == {"ego", "wrist_left", "wrist_right"}
    assert len(set(ROLE_INTRINSICS.values())) == 3 and ROLE_INTRINSICS["ego"] == HEAD_INTRINSICS


def test_intrinsics_are_read_with_the_whole_record_kept(tmp_path):
    loaded = load_intrinsics(_write(tmp_path, GOOD))
    assert loaded.K.shape == (3, 3) and loaded.K[0, 2] == 320.0
    assert loaded.dist.tolist() == GOOD["dist_coeffs"] and loaded.image_size_wh == (640, 480)
    assert loaded.record["rms_calibrate_camera"] == 0.2


PLAIN_K = "K must be [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]"


@pytest.mark.parametrize(
    "content, reason",
    [
        ("{not json", "is not valid JSON"),
        pytest.param(b"\xff\xfe{}", "is not valid JSON", id="bytes that are not UTF-8"),
        pytest.param("[" * 100_000, "is not valid JSON", id="nested deeper than a reader follows"),
        pytest.param('{"K": ' + "9" * 5000 + "}", "is not valid JSON", id="a number too long to convert"),
        ("[1, 2]", "does not hold a JSON object"),
        ({**GOOD, "K": [[1, 2], [3, 4]]}, "K must be a finite 3x3 matrix"),
        ({**GOOD, "K": [[1, 2, "x"], [3, 4, 5], [6, 7, 8]]}, "K is not numeric"),
        ({**GOOD, "K": [[float("nan"), 0, 0], [0, 1, 0], [0, 0, 1]]}, "K must be a finite 3x3 matrix"),
        # A skew, a lower-left entry or another last row: numbers OpenCV's lens models would silently ignore.
        ({**GOOD, "K": [[500, 40, 320], [0, 500, 240], [0, 0, 1]]}, PLAIN_K),
        ({**GOOD, "K": [[500, 0, 320], [25, 500, 240], [0, 0, 1]]}, PLAIN_K),
        ({**GOOD, "K": [[500, 0, 320], [0, 500, 240], [0, 0, 2]]}, PLAIN_K),
        ({**GOOD, "K": [[500, 0, 320], [0, 500, 240], [0.001, 0, 1]]}, PLAIN_K),
        pytest.param({**GOOD, "K": [[HUGE, 0, 0], [0, 1, 0], [0, 0, 1]]}, "K is not numeric", id="a huge K"),
        ({**GOOD, "K": [[1, 2, 3], [4, 5], [6, 7, 8]]}, "K is not numeric"),
        ({**GOOD, "K": [[1, 2, {}], [3, 4, 5], [6, 7, 8]]}, "K is not numeric"),
        ({**GOOD, "dist_coeffs": [0.1, 0.2]}, "2 distortion coefficients and no model"),
        ({**GOOD, "dist_coeffs": []}, "dist_coeffs must hold finite numbers"),
        ({**GOOD, "dist_coeffs": [0.1, 0.2, 0.0, 0.0, float("inf")]}, "dist_coeffs must hold finite numbers"),
        # Four numbers are never taken for a fisheye lens by their count alone.
        ({**GOOD, "dist_coeffs": [0.1, 0.2, 0.0, 0.0]}, "4 distortion coefficients and no model"),
        ({**GOOD, "model": "equidistant"}, 'model must be "pinhole" or "fisheye"'),
        # Not text at all: a list or an object cannot even be looked up among the models' names.
        ({**GOOD, "model": ["pinhole"]}, 'model must be "pinhole" or "fisheye"'),
        ({**GOOD, "model": {"name": "fisheye"}}, 'model must be "pinhole" or "fisheye"'),
        ({**GOOD, "model": 4}, 'model must be "pinhole" or "fisheye"'),
        ({**GOOD, "model": True}, 'model must be "pinhole" or "fisheye"'),
        ({**GOOD, "model": "fisheye"}, "a fisheye model has 4 distortion coefficients, not 5"),
        (
            {**GOOD, "model": "pinhole", "dist_coeffs": [0.1, 0.2, 0.0, 0.0]},
            "a pinhole model has 5 or 8 or 12 or 14 distortion coefficients, not 4",
        ),
        ({**GOOD, "dist_coeffs": ["a", "b", "c", "d"]}, "dist_coeffs is not numeric"),
        pytest.param({**GOOD, "dist_coeffs": [0.1, 0.2, 0.0, HUGE]}, "dist_coeffs is not numeric", id="huge dist"),
        ({**GOOD, "dist_coeffs": [[0.1, 0.2], [0.0]]}, "dist_coeffs is not numeric"),
        ({**GOOD, "dist_coeffs": [0.1, 0.2, 0.0, {}]}, "dist_coeffs is not numeric"),
        ({**GOOD, "dist_coeffs": None}, "dist_coeffs must hold"),
        ({**GOOD, "image_size_wh": [640]}, "image_size_wh must be two positive whole numbers"),
        ({**GOOD, "image_size_wh": [640, 0]}, "image_size_wh must be two positive whole numbers"),
        ({**GOOD, "image_size_wh": [True, 480]}, "image_size_wh must be two positive whole numbers"),
        ({**GOOD, "image_size_wh": "640x480"}, "image_size_wh must be two positive whole numbers"),
    ],
)
def test_a_malformed_intrinsics_file_is_refused_naming_the_file_and_never_its_directory(tmp_path, content, reason):
    path = _write(tmp_path, content)
    with pytest.raises(CalibrationFileError) as refused:
        load_intrinsics(path)
    message = str(refused.value)
    assert HEAD_INTRINSICS in message and reason in message and str(tmp_path) not in message


def test_a_file_that_cannot_be_read_says_so_without_its_directory(tmp_path):
    with pytest.raises(CalibrationFileError) as refused:
        read_json_object(tmp_path / "absent.json")
    assert str(refused.value) == "absent.json could not be read"


def test_headset_extrinsics_are_the_camera_pose_in_the_headset_frame(tmp_path):
    pose = np.eye(4)
    pose[:3, 3] = [0.08, 0.0, -0.02]
    path = _write(tmp_path, {"T_headset_camera": pose.tolist()}, HEAD_EXTRINSICS)
    assert np.array_equal(load_headset_extrinsics(path), pose)
    # With the record it is part of, for whoever holds the pose to what the same file states beside it.
    read, record = load_headset_extrinsics_with_record(path)
    assert np.array_equal(read, pose) and record == {"T_headset_camera": pose.tolist()}
    with pytest.raises(CalibrationFileError, match="T_headset_camera must be a finite 4x4 matrix"):
        load_headset_extrinsics(_write(tmp_path, {"T_headset_camera": K}, HEAD_EXTRINSICS))
    pose = pose.tolist()
    pose[0][3] = HUGE
    with pytest.raises(CalibrationFileError, match="T_headset_camera is not numeric"):
        load_headset_extrinsics(_write(tmp_path, {"T_headset_camera": pose}, HEAD_EXTRINSICS))


def test_a_file_written_in_a_newer_layout_is_refused_by_name_and_an_older_or_unstated_one_reads_as_before(
    tmp_path,
):
    pose = {"T_headset_camera": np.eye(4).tolist()}
    newer = (
        "{name} is written in layout 2, and this software reads up to layout 1: "
        "update the software, or calibrate again with this one"
    )
    with pytest.raises(CalibrationFileError) as lens:
        load_intrinsics(_write(tmp_path, {**GOOD, "schema_version": 2}))
    assert str(lens.value) == newer.format(name=HEAD_INTRINSICS)
    # Refused before any key is taken for what it means here: also a file that would otherwise be malformed.
    with pytest.raises(CalibrationFileError) as lens:
        load_intrinsics_with_sha256(_write(tmp_path, {"schema_version": 7, "K": "not a matrix"}))
    assert "layout 7" in str(lens.value)
    with pytest.raises(CalibrationFileError) as position:
        load_headset_extrinsics(_write(tmp_path, {**pose, "schema_version": 2}, HEAD_EXTRINSICS))
    assert str(position.value) == newer.format(name=HEAD_EXTRINSICS)
    # A newer layout is one however the number was written: as text, or as a float with a whole value.
    for written in ("2", 2.0, " 3 "):
        with pytest.raises(CalibrationFileError, match="is written in layout [23], and this software reads up to"):
            load_intrinsics(_write(tmp_path, {**GOOD, "schema_version": written}))
        with pytest.raises(CalibrationFileError, match="is written in layout [23], and this software reads up to"):
            load_headset_extrinsics(_write(tmp_path, {**pose, "schema_version": written}, HEAD_EXTRINSICS))
    # Also as text with a fraction part of zero, and a number of any length: refused in the sentence, never raised.
    with pytest.raises(CalibrationFileError, match="is written in layout 2, and this software reads up to"):
        load_intrinsics(_write(tmp_path, {**GOOD, "schema_version": "2.0"}))
    for reader, record, name in (
        (load_intrinsics, GOOD, HEAD_INTRINSICS),
        (load_intrinsics_with_sha256, GOOD, HEAD_INTRINSICS),
        (load_headset_extrinsics, pose, HEAD_EXTRINSICS),
    ):
        with pytest.raises(CalibrationFileError) as endless:
            reader(_write(tmp_path, {**record, "schema_version": "9" * 5000}, name))
        assert str(endless.value) == (
            f"{name} is written in a layout far newer than any this software knows, and this software reads up "
            "to layout 1: update the software, or calibrate again with this one"
        )
    # The layout this build writes, an older one, none, and anything a hand edit left that is no layout number.
    for stated in (1, 0, None, "1", 1.0, "two", 2.5, True, [2]):
        assert load_intrinsics(_write(tmp_path, {**GOOD, "schema_version": stated})).image_size_wh == (640, 480)
        extrinsics = _write(tmp_path, {**pose, "schema_version": stated}, HEAD_EXTRINSICS)
        assert load_headset_extrinsics(extrinsics).shape == (4, 4)
    # What a file states of how it came to be changes nothing a reader of the calibration takes from it.
    stated = {
        **GOOD,
        "schema_version": 1,
        "provenance": {"producer": {"software": "egocap"}, "grade": "excellent"},
    }
    assert intrinsics_identity(load_intrinsics(_write(tmp_path, stated))) == intrinsics_identity(
        load_intrinsics(_write(tmp_path, GOOD))
    )


def test_a_distortion_vector_saved_as_one_row_or_as_one_column_reads_the_same(tmp_path):
    flat = GOOD["dist_coeffs"]
    for saved in ([flat], [[value] for value in flat]):
        assert load_intrinsics(_write(tmp_path, {**GOOD, "dist_coeffs": saved})).dist.tolist() == flat


def test_a_file_says_which_lens_model_its_coefficients_belong_to(tmp_path):
    # A file from before the key existed is the radial-tangential model.
    assert load_intrinsics(_write(tmp_path, GOOD)).model == PINHOLE
    assert load_intrinsics(_write(tmp_path, {**GOOD, "model": "pinhole"})).model == PINHOLE
    fisheye = {**GOOD, "model": "fisheye", "dist_coeffs": [0.02, -0.01, 0.003, -0.001]}
    loaded = load_intrinsics(_write(tmp_path, fisheye))
    assert loaded.model == FISHEYE and loaded.dist.tolist() == fisheye["dist_coeffs"]
    assert set(DISTORTION_NAMES) == {PINHOLE, FISHEYE}


def test_a_calibrations_identity_ignores_how_its_file_was_written_and_follows_its_numbers(tmp_path):
    first = load_intrinsics(_write(tmp_path, GOOD))
    reordered = dict(reversed(list(GOOD.items())))
    same = load_intrinsics(_write(tmp_path, {**reordered, "calibrated_at": "another day", "model": "pinhole"}))
    assert intrinsics_identity(first) == intrinsics_identity(same) and len(intrinsics_identity(first)) == 64
    moved = load_intrinsics(_write(tmp_path, {**GOOD, "K": [[500.0, 0.0, 320.5], K[1], K[2]]}))
    resized = load_intrinsics(_write(tmp_path, {**GOOD, "image_size_wh": [1280, 960]}))
    four = [0.02, -0.01, 0.003, -0.001]
    fisheye = load_intrinsics(_write(tmp_path, {**GOOD, "model": "fisheye", "dist_coeffs": four}))
    identities = {intrinsics_identity(each) for each in (first, moved, resized, fisheye)}
    assert len(identities) == 4


def test_a_files_hash_is_of_its_bytes(tmp_path):
    path = tmp_path / "any.json"
    path.write_bytes(b"abc")
    assert file_sha256(path) == hashlib.sha256(b"abc").hexdigest() and len(file_sha256(path)) == 64
    path.write_bytes(b"abd")
    assert file_sha256(path) == hashlib.sha256(b"abd").hexdigest()


def test_intrinsics_read_with_their_hash_are_what_the_file_describes_and_the_hash_of_the_bytes_that_say_so(
    tmp_path,
):
    path = _write(tmp_path, GOOD)
    intrinsics, digest = load_intrinsics_with_sha256(path)
    assert digest == file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    alone = load_intrinsics(path)
    assert intrinsics_identity(intrinsics) == intrinsics_identity(alone) and intrinsics.record == alone.record


def test_intrinsics_and_their_hash_come_from_one_read_of_the_file(tmp_path, monkeypatch):
    path = _write(tmp_path, GOOD)
    first = path.read_bytes()
    reads = []

    def read_then_replace(self):
        # A calibration installed between two reads would be hashed as one file and parsed as the other.
        reads.append(self)
        self.write_text(json.dumps({**GOOD, "image_size_wh": [1280, 960]}))
        return first

    monkeypatch.setattr(type(path), "read_bytes", read_then_replace)
    intrinsics, digest = load_intrinsics_with_sha256(path)
    assert reads == [path]
    assert intrinsics.image_size_wh == (640, 480) and digest == hashlib.sha256(first).hexdigest()


@pytest.mark.parametrize(
    "content, reason",
    [(None, "could not be read"), ("{not json", "is not valid JSON"), ({**GOOD, "K": "?"}, "K is not numeric")],
)
def test_intrinsics_read_with_their_hash_are_refused_as_they_are_when_read_alone(tmp_path, content, reason):
    path = tmp_path / HEAD_INTRINSICS if content is None else _write(tmp_path, content)
    with pytest.raises(CalibrationFileError) as refused:
        load_intrinsics_with_sha256(path)
    with pytest.raises(CalibrationFileError) as alone:
        load_intrinsics(path)
    assert str(refused.value) == str(alone.value) and reason in str(refused.value)


def test_only_a_place_where_nothing_stands_is_absent(tmp_path):
    (tmp_path / "file").write_text("")
    (tmp_path / "leads nowhere").symlink_to(tmp_path / "gone")
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    assert absent(tmp_path / "nothing") and absent(str(tmp_path / "nothing"))
    # A name under something that is no directory is not there either.
    assert absent(tmp_path / "file" / "inside")
    # A file, a directory and a link are something, wherever the link leads.
    assert not absent(tmp_path / "file") and not absent(tmp_path) and not absent(tmp_path / "leads nowhere")
    # Out of reach is not absent: looking up a name through a link that leads back to itself fails, and not
    # because nothing is there.
    assert not absent(tmp_path / "loop" / "inside")


SOLVED_FOR_ANOTHER = (
    "head_camera_intrinsics.json was solved for camera 'wrist1', and 'head' fills the role now; calibrate this "
    "camera to replace it"
)


def test_a_calibration_solved_for_another_camera_is_not_for_the_one_that_fills_the_role_now():
    assert other_camera_problem({**GOOD, "camera": "wrist1"}, "head", HEAD_INTRINSICS) == SOLVED_FOR_ANOTHER
    # The sentence names the file as it was given and holds no directory.
    assert other_camera_problem({"camera": "a"}, "b", "x.json").startswith("x.json was solved for camera 'a'")


@pytest.mark.parametrize(
    "record, camera",
    [
        pytest.param({**GOOD, "camera": "head"}, "head", id="solved for this camera"),
        pytest.param(GOOD, "head", id="a file placed by hand, which names no camera"),
        pytest.param({**GOOD, "camera": "wrist1"}, None, id="no camera to hold it against"),
        pytest.param({**GOOD, "camera": None}, "head", id="a stamp of null"),
        pytest.param({**GOOD, "camera": 7}, "head", id="a stamp that is a number"),
        pytest.param({**GOOD, "camera": ["wrist1"]}, "head", id="a stamp that is a list"),
        pytest.param({**GOOD, "camera": "wrist\ud800"}, "head", id="a stamp no terminal or page can show"),
    ],
)
def test_a_calibration_that_names_this_camera_or_none_that_can_be_shown_may_be_used_for_it(record, camera):
    assert other_camera_problem(record, camera, HEAD_INTRINSICS) is None


def test_a_camera_whose_picture_is_not_the_size_its_lens_file_was_solved_at_is_said_before_a_take(tmp_path):
    installed = load_intrinsics(_write(tmp_path, GOOD))
    # The size the file was solved at needs no word, whatever the take is for.
    assert picture_size_note(installed, (640, 480), HEAD_INTRINSICS, lens_solved=True) is None
    assert picture_size_note(installed, [640, 480], HEAD_INTRINSICS, lens_solved=False) is None
    # A take that solves the lens would replace a calibration made at another size.
    assert picture_size_note(installed, (1280, 960), HEAD_INTRINSICS, lens_solved=True) == (
        "head_camera_intrinsics.json was solved on a 640x480 picture, and this camera now sends 1280x960. "
        "A solve from this take replaces it with one for the new size: if the size changed by mistake, set "
        "the camera's picture mode back before recording"
    )
    # A take that solves the position alone builds on the file, which another size contradicts.
    assert picture_size_note(installed, (640, 360), HEAD_INTRINSICS, lens_solved=False) == (
        "head_camera_intrinsics.json is for a 640x480 picture, and this camera now sends 640x360, so the "
        "camera's position cannot be solved against it. Solve the lens as well, or set the camera's picture "
        "mode back before recording"
    )


def test_every_camera_role_has_a_lens_file_name_of_its_own_for_a_session_of_corrected_video():
    lens, picture = calibration_files.ROLE_LENS_INTRINSICS, calibration_files.ROLE_INTRINSICS
    assert set(lens) == set(picture)
    # Never the name of the file that describes the recorded picture, nor shared between two roles.
    assert not set(lens.values()) & set(picture.values()) and len(set(lens.values())) == len(lens)
    assert all(name.endswith("_lens_intrinsics.json") for name in lens.values())


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(GOOD, id="a file from another tool or placed by hand"),
        pytest.param({**GOOD, "camera": None}, id="a stamp of null"),
        pytest.param({**GOOD, "camera": 7}, id="a stamp that is a number"),
        pytest.param({**GOOD, "camera": ["head"]}, id="a stamp that is a list"),
        pytest.param({**GOOD, "camera": "head\ud800"}, id="a stamp no terminal or page can show"),
    ],
)
def test_a_lens_file_that_names_no_camera_is_said_to_be_unchecked_against_the_camera_in_its_role(record):
    # Such a file passes the check against the role's camera, having nothing to be held against.
    assert other_camera_problem(record, "head", HEAD_INTRINSICS) is None
    assert camera_stamp_note(record, HEAD_INTRINSICS) == (
        "head_camera_intrinsics.json is not stamped for a camera, so it cannot be checked against the camera in "
        "this role"
    )
    assert camera_stamp_note(record, "x.json").startswith("x.json is not stamped")


def test_a_lens_file_that_names_a_camera_needs_no_note_whichever_camera_it_names():
    assert camera_stamp_note({**GOOD, "camera": "head"}, HEAD_INTRINSICS) is None
    # Whether it is the right camera is the other check's to say.
    assert camera_stamp_note({**GOOD, "camera": "wrist1"}, HEAD_INTRINSICS) is None


@pytest.mark.parametrize("name", [HEAD_EXTRINSICS, WRIST_OFFSETS])
def test_a_position_or_offsets_file_that_says_its_poses_are_the_openxr_ones_may_be_built_on(name):
    assert (POSE_SOURCE_KEY, OPENXR_POSES) == ("pose_source", "openxr")
    assert pose_source_problem({"pose_source": "openxr", "T_headset_camera": []}, name) is None


@pytest.mark.parametrize("name", [HEAD_EXTRINSICS, WRIST_OFFSETS])
@pytest.mark.parametrize(
    "stamp",
    [
        pytest.param({"pose_source": "another tracker"}, id="another tracking source"),
        pytest.param({"pose_source": "OpenXR"}, id="the name in another case"),
        pytest.param({"pose_source": ""}, id="an empty name"),
        pytest.param({"pose_source": False}, id="false"),
        pytest.param({"pose_source": True}, id="true"),
        pytest.param({"pose_source": ["openxr"]}, id="a list"),
        pytest.param({"pose_source": {"openxr": True}}, id="an object"),
    ],
)
def test_a_position_or_offsets_file_that_states_another_pose_source_was_made_with_another_source_or_tool(
    name, stamp
):
    record = {"T_headset_camera": [], **stamp}
    assert states_pose_source(record)
    assert pose_source_problem(record, name) == (
        f"{name} was made with another tracking source or another tool: calibrate again"
    )


@pytest.mark.parametrize("name", [HEAD_EXTRINSICS, WRIST_OFFSETS])
@pytest.mark.parametrize(
    "stamp",
    [
        pytest.param({}, id="no stamp, as a file from before the stamp has"),
        pytest.param({"pose_source": None}, id="null"),
    ],
)
def test_a_position_or_offsets_file_that_states_no_pose_source_is_said_to_state_none(name, stamp):
    """Nothing is known of such a file but that the stamp is missing, so the sentence claims no more."""
    record = {"T_headset_camera": [], **stamp}
    assert not states_pose_source(record)
    assert pose_source_problem(record, name) == (
        f"{name} does not state its pose source: calibrate again to stamp it"
    )


def _ordinary_mode(directory) -> int:
    """The permissions this process gives a file it creates the ordinary way."""
    probe = directory / "probe"
    probe.write_text("")
    mode = stat.S_IMODE(probe.stat().st_mode)
    probe.unlink()
    return mode


def test_a_json_file_is_written_whole_with_the_permissions_of_any_new_file_and_nothing_is_left_beside_it(tmp_path):
    path = tmp_path / "record.json"
    previous = os.umask(0o022)
    try:
        write_json(path, {"b": [1, 2.5], "a": {"z": None, "y": "text"}})
        ordinary = _ordinary_mode(tmp_path)
        # An earlier file gives way, and the one in its place is an ordinary file again.
        path.chmod(0o600)
        write_json(path, {"b": 1, "a": 2})
        replaced = stat.S_IMODE(path.stat().st_mode)
    finally:
        os.umask(previous)
    assert ordinary == replaced == 0o644
    assert path.read_text() == '{\n  "a": 2,\n  "b": 1\n}'
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"]


class _Stopped(BaseException):
    """What reaches a writer when the program is stopped in the middle of a write."""


@pytest.mark.parametrize("failure", [OSError("the disk is full"), _Stopped()])
def test_a_json_write_that_fails_at_the_rename_keeps_the_earlier_file_and_leaves_nothing_beside_it(
    tmp_path, monkeypatch, failure
):
    path = tmp_path / "record.json"
    write_json(path, {"kept": True})

    def fail(source, destination):
        # Written first under a name of its own, beside the destination and hidden.
        assert os.path.dirname(source) == str(tmp_path) and os.path.basename(source).startswith(".record.json.")
        assert json.loads(open(source, encoding="utf-8").read()) == {"kept": False}
        raise failure

    monkeypatch.setattr(calibration_files.os, "replace", fail)
    with pytest.raises(type(failure)):
        write_json(path, {"kept": False})
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"] and read_json_object(path) == {
        "kept": True
    }


def test_a_json_record_that_cannot_be_written_out_leaves_no_half_file_and_no_earlier_file_changed(tmp_path):
    path = tmp_path / "record.json"
    write_json(path, {"kept": True})
    with pytest.raises(TypeError):
        write_json(path, {"a set": {1, 2}})
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"] and read_json_object(path) == {
        "kept": True
    }


def test_a_json_file_for_a_directory_that_is_not_there_fails_as_the_operating_system_says(tmp_path):
    with pytest.raises(FileNotFoundError):
        write_json(tmp_path / "absent" / "record.json", {})
    assert list(tmp_path.iterdir()) == []
