# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""With no station in use, a camera setup that assigns a camera holds a take while a calibration file of an
assigned role names another camera, as a station in use does; a calibration take is not held. A file that names
no camera only warns, with a station in use or with none."""

from __future__ import annotations

import json
from pathlib import Path

from egocap.calibration.files import HEAD_EXTRINSICS, ROLE_INTRINSICS
from egocap_web.calibration_service import CALIBRATION_ITEMS
from egocap_web.setup_checks import FAIL, SKIP, WARN, CaptureFacts, checklist
from egocap_web.setup_service import CHECKS_PENDING, SetupService
from egocap_web.station_service import StationService
from tests.backend.test_role_changes import THREE, UNCONFIRMED_LEFT, Rig

HEAD, LEFT, RIGHT = (ROLE_INTRINSICS[role] for role in ("ego", "wrist_left", "wrist_right"))
TWO = {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None}
ONE = {"ego": "cam_a", "wrist_left": None, "wrist_right": None}
ANOTHER_LEFT = (
    "left_wrist_camera_intrinsics.json was solved for camera 'cam_z', and 'cam_b' fills the role now; calibrate "
    "this camera to replace it"
)
HELD = f"Camera calibration: {ANOTHER_LEFT}"


class _Station:
    """A station's files with no station in use, the camera setup's roles saved, and the gate over them."""

    def __init__(self, tmp_path: Path, roles: dict | None, **rig) -> None:
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.rig = Rig(tmp_path, **rig)
        if roles is not None:
            self.rig.settings.update({"camera_roles": roles}, None, None)
        self.facts = CaptureFacts(running=True)
        self.now = 1_000.0
        self.stations: StationService = self.rig.service()
        self.setup = SetupService(
            facts=lambda: self.facts,
            stations=self.stations,
            calibration_dir=lambda: self.rig.calibration,
            output_root=tmp_path / "recordings",
            free_bytes=lambda path: 10**12,
            monotonic=lambda: self.now,
        )


async def test_a_lens_of_another_camera_under_the_camera_setups_role_holds_a_take_and_not_a_calibration_take(
    tmp_path,
):
    station = _Station(tmp_path, TWO)
    station.rig.lens(LEFT, "cam_z")
    # Held rather than guessed until the files have been looked at once, in the checklist's worker thread.
    assert station.setup.block_reason() == CHECKS_PENDING
    await station.setup.refresh()
    assert station.setup.block_reason() == HELD
    # The take that replaces the file is what the calibration tools record: it is not held, also not as pending.
    assert station.setup.block_reason(ignore=CALIBRATION_ITEMS) is None
    assert _Station(tmp_path / "other", TWO).setup.block_reason(ignore=CALIBRATION_ITEMS) is None
    # The page is told why, and that the checklist as a whole still only advises.
    status = station.setup.status(
        took_today=False, saved_count=0, report_saved=False, headset_address_changed=False
    )
    assert (status["blocked_reason"], status["enforced"]) == (HELD, False)
    calibration = next(item for item in status["checks"] if item["id"] == "calibration")
    assert (calibration["status"], calibration["detail"]) == (FAIL, ANOTHER_LEFT)
    # Nothing else of the checklist holds a take with no station in use, as before.
    station.facts = CaptureFacts(running=False, error="connection refused")
    await station.setup.refresh()
    assert station.setup.block_reason() == HELD
    station.rig.lens(LEFT, "cam_b")
    await station.setup.refresh()
    assert station.setup.block_reason() is None


async def test_a_file_that_names_no_camera_warns_and_holds_no_take_with_no_station_in_use(tmp_path):
    for place, roles in (("two", TWO), ("one", {**ONE, "ego": None, "wrist_left": "cam_b"})):
        station = _Station(tmp_path / place, roles)
        station.rig.lens(LEFT, None)
        await station.setup.refresh()
        assert station.setup.block_reason() is None
        status = station.setup.status(
            took_today=False, saved_count=0, report_saved=False, headset_address_changed=False
        )
        calibration = next(item for item in status["checks"] if item["id"] == "calibration")
        assert (calibration["status"], calibration["detail"]) == (WARN, UNCONFIRMED_LEFT)
        assert status["blocked_reason"] is None
        # The devices step names the warning and says what it does not do.
        devices = next(step for step in status["steps"] if step["id"] == "devices")
        assert devices["detail"] == f"Camera calibration: {UNCONFIRMED_LEFT}; recording is not blocked"
        # Confirmed, nothing is said of it any more.
        await station.stations.confirm_lenses([{"file": LEFT, "camera": "cam_b"}])
        await station.setup.refresh()
        assert station.setup.block_reason() is None and station.rig.stamp(LEFT) == "cam_b"
        status = station.setup.status(
            took_today=False, saved_count=0, report_saved=False, headset_address_changed=False
        )
        assert next(item for item in status["checks"] if item["id"] == "calibration")["status"] == SKIP


async def test_a_file_of_another_camera_holds_a_take_and_so_does_the_head_position_of_another_camera(tmp_path):
    station = _Station(tmp_path, TWO)
    station.rig.lens(LEFT, "cam_z")
    station.rig.lens(HEAD_EXTRINSICS, "cam_y", pose_source="openxr")
    await station.setup.refresh()
    assert station.setup.block_reason() == (
        "Camera calibration: head_camera_extrinsics.json stays: it is where camera 'cam_y' sits on the headset. "
        "Run the headset calibration again for 'cam_a' before recording; takes are held until then; "
        "left_wrist_camera_intrinsics.json was solved for camera 'cam_z', and 'cam_b' fills the role now; "
        "calibrate this camera to replace it"
    )
    assert station.setup.block_reason(ignore=CALIBRATION_ITEMS) is None


async def test_a_camera_setup_of_one_camera_is_held_for_another_cameras_file_and_one_of_none_for_nothing(
    tmp_path,
):
    # One camera assigned: its position on the headset names another camera, which a change of hands leaves.
    one = _Station(tmp_path / "one", ONE)
    one.rig.lens(HEAD, None)
    one.rig.lens(HEAD_EXTRINSICS, "cam_z", pose_source="openxr")
    # One camera waits for no look at the files, as it never did: nothing is held on what is not known yet.
    assert one.setup.block_reason() is None
    await one.setup.refresh()
    held = (
        "Camera calibration: head_camera_extrinsics.json stays: it is where camera 'cam_z' sits on the headset. "
        "Run the headset calibration again for 'cam_a' before recording; takes are held until then; "
        "head_camera_intrinsics.json names no camera; confirm on Settings, Station that it is the lens of the "
        "camera in this role, or calibrate that camera's lens"
    )
    assert one.setup.block_reason() == held
    assert one.setup.block_reason(ignore=CALIBRATION_ITEMS) is None
    # What that look found still holds when no later look could be made, and nothing else of the checklist
    # holds a take there: not a look that is old, and not one that failed.
    one.now += 60
    assert one.setup.block_reason() == held
    one.facts = None
    await one.setup.refresh()
    assert one.setup.block_reason() is None
    # The headset calibration run again for the camera in the role lifts it at the next look.
    one.facts = CaptureFacts(running=True)
    one.rig.lens(HEAD_EXTRINSICS, "cam_a", pose_source="openxr")
    await one.setup.refresh()
    assert one.setup.block_reason() is None
    # No camera assigned: the configuration-free default, of which nothing is asked.
    for place, roles in (("none", None), ("cleared", {"ego": None})):
        station = _Station(tmp_path / place, roles)
        station.rig.lens(HEAD, None)
        station.rig.lens(HEAD_EXTRINSICS, "cam_z", pose_source="openxr")
        # Before any look at the files, and after one: nothing is asked of them.
        assert station.setup.block_reason() is None
        await station.setup.refresh()
        assert station.setup.block_reason() is None
        status = station.setup.status(
            took_today=False, saved_count=0, report_saved=False, headset_address_changed=False
        )
        calibration = next(item for item in status["checks"] if item["id"] == "calibration")
        assert (calibration["status"], calibration["detail"]) == (SKIP, "no station in use")


async def test_a_change_of_the_camera_setup_is_judged_afresh_and_a_look_that_cannot_be_made_holds(tmp_path):
    station = _Station(tmp_path, ONE)
    await station.setup.refresh()
    assert station.setup.block_reason() is None
    # A second camera is assigned: the look made for one camera does not speak for two.
    await station.stations.save_camera_setup(station.rig.settings, {"camera_roles": TWO}, None, None)
    assert station.setup.block_reason() == CHECKS_PENDING
    station.rig.lens(LEFT, "cam_z")
    await station.setup.refresh()
    assert station.setup.block_reason() == HELD
    # Back to one camera: the left wrist's file is no assigned role's, and nothing is held, at once.
    await station.stations.save_camera_setup(station.rig.settings, {"camera_roles": ONE}, None, None)
    assert station.setup.block_reason() is None
    await station.setup.refresh()
    assert station.setup.block_reason() is None
    # No camera at all: nothing is asked, at once.
    await station.stations.save_camera_setup(station.rig.settings, {"camera_roles": {"ego": None}}, None, None)
    assert station.setup.block_reason() is None
    await station.stations.save_camera_setup(station.rig.settings, {"camera_roles": TWO}, None, None)
    # A look older than the checklist allows no longer speaks for the files.
    await station.setup.refresh()
    station.now += 60
    assert station.setup.block_reason() == CHECKS_PENDING
    # One that cannot be made at all holds with the checklist's own sentence.
    station.facts = None
    await station.setup.refresh()
    assert station.setup.block_reason() == "Station checks: could not be evaluated; see backend logs"


async def test_mock_capture_and_a_station_in_use_are_judged_as_they_were(tmp_path):
    station = _Station(tmp_path, TWO)
    station.rig.lens(LEFT, "cam_z")
    station.facts = CaptureFacts(running=True, mock=True)
    await station.setup.refresh()
    # Mock capture has nothing to calibrate, with or without a station.
    assert station.setup.block_reason() is None
    # With a station in use the camera setup's roles are nobody's: the station's own are judged, as before.
    in_use = _Station(tmp_path / "bench", TWO)
    in_use.rig.lens(LEFT, "cam_z")
    added = await in_use.stations.add({"name": "Bench A", "camera_roles": ONE})
    await in_use.stations.select(added.station_id)
    await in_use.setup.refresh()
    assert in_use.setup.block_reason() != HELD and "was solved for" not in str(in_use.setup.block_reason())


def test_the_checklist_judges_the_camera_setups_files_only_with_no_station_and_no_mock_capture(tmp_path):
    rig = Rig(tmp_path)
    rig.lens(LEFT, None)

    def item(roles, setup_roles, mock=False):
        items = checklist(
            CaptureFacts(running=True, mock=mock),
            roles,
            calibration_dir=rig.calibration,
            output_root=tmp_path,
            free_bytes=lambda path: 10**12,
            setup_roles=setup_roles,
        )
        found = next(entry for entry in items if entry.id == "calibration")
        return found.status, found.detail

    # A file that names no camera warns; one that names another fails; both are said, the failure first.
    assert item(None, THREE) == (WARN, UNCONFIRMED_LEFT)
    rig.lens(RIGHT, "cam_z")
    assert item(None, THREE) == (
        FAIL,
        "right_wrist_camera_intrinsics.json was solved for camera 'cam_z', and 'cam_c' fills the role now; "
        f"calibrate this camera to replace it; {UNCONFIRMED_LEFT}",
    )
    assert item(None, None) == (SKIP, "no station in use")
    assert item(None, THREE, mock=True) == (SKIP, "mock capture has nothing to calibrate")
    # Stamped for the camera in each role, there is nothing to say and the item is skipped as before.
    rig.lens(LEFT, "cam_b")
    rig.lens(RIGHT, "cam_c")
    assert item(None, THREE) == (SKIP, "no station in use")
    assert json.loads((rig.calibration / LEFT).read_text())["camera"] == "cam_b"
