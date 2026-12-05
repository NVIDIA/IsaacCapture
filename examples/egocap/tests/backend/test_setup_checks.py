# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station checklist: what passes, what fails or only warns and with which reason, what is skipped."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from egocap_web.setup_checks import (
    FAIL,
    GLOVE_ITEM,
    HELD_AT_THE_TAKE,
    PASS,
    SKIP,
    WARN,
    CameraFact,
    CaptureFacts,
    CheckItem,
    DeviceFact,
    GloveFact,
    checklist,
    first_failure,
    first_warning,
    free_bytes_under,
    tracking_device_kind,
)

HEADSET = DeviceFact("Headset", True, headset=True, kind="headset")
LEFT = DeviceFact("Left controller", True, kind="controller_left")
RIGHT = DeviceFact("Right controller", True, kind="controller_right")
ROLES = {"ego": "cam_head", "wrist_left": "cam_left", "wrist_right": None}
CALIBRATED = (
    "head_camera_intrinsics.json",
    "head_camera_extrinsics.json",
    "left_wrist_camera_intrinsics.json",
    "wrist_calibration_offsets.json",
)


def _facts(**overrides) -> CaptureFacts:
    base = dict(
        running=True,
        tracking_fresh=True,
        devices=(HEADSET, LEFT, RIGHT),
        cameras={"cam_head": CameraFact(True, True), "cam_left": CameraFact(True, True)},
    )
    return CaptureFacts(**{**base, **overrides})


def _items(
    tmp_path,
    facts=None,
    roles=ROLES,
    free=50 * 1024**3,
    require_calibration=False,
    required_devices=(),
    gloves=None,
) -> list[CheckItem]:
    def free_bytes(path):
        if isinstance(free, OSError):
            raise free
        return free

    return checklist(
        facts or _facts(),
        roles,
        calibration_dir=tmp_path / "calibration",
        output_root=tmp_path / "recordings",
        free_bytes=free_bytes,
        require_calibration=require_calibration,
        required_devices=required_devices,
        gloves=gloves,
    )


def _by_id(items: list[CheckItem]) -> dict[str, tuple[str, str | None]]:
    return {item.id: (item.status, item.detail) for item in items}


#: What a head-camera position and wrist offsets say of the tracking they were made with, as this project's
#: tools write them, the sentence for one that names another, and the sentence for one that names none.
OPENXR = '{"pose_source": "openxr"}'
ANOTHER_TRACKING = "{name} was made with another tracking source or another tool: calibrate again"
NO_POSE_SOURCE = "{name} does not state its pose source: calibrate again to stamp it"


#: The camera each file of a camera names, as a solve stamps it: the one in the file's role at this station.
#: A file that names none warns, which is its own subject (test_lens_confirmation.py).
STAMPED_FOR = {
    "head_camera_intrinsics.json": "cam_head",
    "head_camera_extrinsics.json": "cam_head",
    "left_wrist_camera_intrinsics.json": "cam_left",
}


def _calibrate(tmp_path, *names: str, content: str = OPENXR) -> None:
    (tmp_path / "calibration").mkdir(exist_ok=True)
    for name in names:
        text = content
        if name in STAMPED_FOR and content.startswith("{") and content.endswith("}"):
            text = json.dumps({**json.loads(content), "camera": STAMPED_FOR[name]})
        (tmp_path / "calibration" / name).write_text(text)


def test_every_device_the_station_needs_passes_and_an_unused_wrist_is_skipped(tmp_path):
    _calibrate(tmp_path, *CALIBRATED)
    items = _items(tmp_path)
    assert [(item.group, item.label, item.status) for item in items] == [
        ("tracking", "Headset", PASS),
        ("tracking", "Left controller", PASS),
        ("tracking", "Right controller", PASS),
        ("cameras", "Ego (head): cam_head", PASS),
        ("cameras", "Left wrist: cam_left", PASS),
        ("cameras", "Right wrist", SKIP),
        ("system", "Camera calibration", PASS),
        ("system", "Free disk space", PASS),
    ]
    assert _by_id(items)["camera:wrist_right"] == (SKIP, "not used by this station")
    assert first_failure(items) is None


def test_a_stopped_capture_session_is_one_failure_and_the_system_checks_still_show(tmp_path):
    stopped = _by_id(_items(tmp_path, _facts(running=False, error="connection refused", mock=True)))
    assert stopped == {
        "capture": (FAIL, "connection refused"),
        "calibration": (SKIP, "mock capture has nothing to calibrate"),
        "disk": (PASS, "50.0 GB free"),
    }
    assert _by_id(_items(tmp_path, CaptureFacts(), None))["capture"] == (FAIL, "capture is not running")


def test_a_device_that_is_not_connected_warns_with_its_own_reason_and_holds_nothing(tmp_path):
    # Recording readiness judges the tracking data, not each device's state; the checklist is no stricter.
    devices = (HEADSET, DeviceFact("Left controller", False, "degraded"), DeviceFact("Left glove", False))
    items = _items(tmp_path, _facts(devices=devices, mock=True))
    assert _by_id(items)["device:1"] == (WARN, "degraded")
    assert _by_id(items)["device:2"] == (WARN, "not connected")
    assert first_failure(items) is None
    assert first_warning(items) == "Left controller: degraded"


def test_a_device_the_station_requires_fails_when_it_is_not_connected_and_the_others_still_warn(tmp_path):
    devices = (
        DeviceFact("Headset", False, "initializing", headset=True, kind="headset"),
        DeviceFact("Left controller", False, kind="controller_left"),
        DeviceFact("Left hand", False, "unavailable", kind="glove_left"),
        DeviceFact("Right hand", True, kind="glove_right"),
    )
    items = _items(
        tmp_path, _facts(devices=devices, mock=True), required_devices=("headset", "glove_left", "glove_right")
    )
    assert _by_id(items) | {"calibration": None, "disk": None} == {
        "device:0": (FAIL, "initializing; this station requires it"),
        # Not required here: the same state as at a station that says nothing.
        "device:1": (WARN, "not connected"),
        "device:2": (FAIL, "unavailable; this station requires it"),
        # Required and connected: a plain pass.
        "device:3": (PASS, None),
        "camera:ego": (PASS, None),
        "camera:wrist_left": (PASS, None),
        "camera:wrist_right": (SKIP, "not used by this station"),
        "calibration": None,
        "disk": None,
    }
    assert first_failure(items) == "Headset: initializing; this station requires it"
    assert first_warning(items) == "Left controller: not connected"


def test_a_device_a_station_can_require_has_the_station_tabs_name_whether_or_not_this_station_requires_it(
    tmp_path,
):
    # The capture session describes its devices in its own words; a glove is a "hand" to it.
    devices = (
        DeviceFact("Pico headset", True, headset=True, kind="headset"),
        DeviceFact("Left hand", False, "unavailable", kind="glove_left"),
        DeviceFact("Right hand", False, "unavailable", kind="glove_right"),
        DeviceFact("Waist tracker", False, "degraded"),
    )

    def rows(required: tuple[str, ...]) -> list[tuple[str, str | None, str]]:
        items = _items(tmp_path, _facts(devices=devices, mock=True), required_devices=required)
        return [(item.label, item.reported_as, item.status) for item in items if item.group == "tracking"]

    # One name for a device in every row, the Station tab's, with the session's own name beside it. A device no
    # station can require has only the session's name, which then stands as its label.
    assert rows(()) == [
        ("Headset", "Pico headset", PASS),
        ("Left glove", "Left hand", WARN),
        ("Right glove", "Right hand", WARN),
        ("Waist tracker", None, WARN),
    ]
    # Requiring a device changes whether it holds a take, never what it is called.
    assert rows(("glove_left",)) == [
        ("Headset", "Pico headset", PASS),
        ("Left glove", "Left hand", FAIL),
        ("Right glove", "Right hand", WARN),
        ("Waist tracker", None, WARN),
    ]
    items = _items(tmp_path, _facts(devices=devices, mock=True), required_devices=("glove_left",))
    assert first_failure(items) == "Left glove: unavailable; this station requires it"
    assert first_warning(items) == "Right glove: unavailable"


def test_the_sessions_name_of_a_device_is_not_repeated_where_it_is_the_stations_and_is_sent_with_the_item(
    tmp_path,
):
    devices = (HEADSET, DeviceFact("Left Manus glove", True, kind="glove_left"))
    items = _items(tmp_path, _facts(devices=devices, mock=True), required_devices=("glove_right",))
    sent = [item.to_json() for item in items if item.group == "tracking"]
    assert [(row["label"], row["reported_as"]) for row in sent] == [
        ("Headset", None),
        ("Left glove", "Left Manus glove"),
        # No device answers this requirement, so the session has no name for it.
        ("Right glove", None),
    ]
    # Every item carries the field; only a tracking device's ever holds a name.
    assert all(item.to_json()["reported_as"] is None for item in items if item.group != "tracking")


def test_a_required_device_that_is_degraded_meets_its_requirement_only_while_it_still_delivers(tmp_path):
    def glove(detail: str, reason: str | None) -> DeviceFact:
        return DeviceFact("Left hand", False, detail, kind="glove_left", degraded=True, reason=reason)

    def tracking(device: DeviceFact) -> tuple[list[tuple[str, str, str | None]], str | None]:
        items = _items(tmp_path, _facts(devices=(HEADSET, device), mock=True), required_devices=("glove_left",))
        return [(item.label, item.status, item.detail) for item in items if item.group == "tracking"], (
            first_failure(items)
        )

    # A glove streaming with a calibration file it rejected is there and delivering: its own warning stays,
    # with the device's reason, and it is not said to hold anything.
    assert tracking(glove("glove calibration failed", "CALIBRATION_FAILED")) == (
        [("Headset", PASS, None), ("Left glove", WARN, "glove calibration failed")],
        None,
    )
    # Degraded for any other reason, the session says it has nothing to send: Record is held.
    for detail, reason in [
        ("glove present but has no current usable skeleton data", "NO_CURRENT_DATA"),
        ("device error", "DEVICE_ERROR"),
        # A reason nobody has read for what it means for the data, and a fact that carries none.
        ("degraded", "SOMETHING_NEWER"),
        ("degraded", None),
    ]:
        rows, held = tracking(glove(detail, reason))
        assert rows[1] == ("Left glove", FAIL, f"{detail}; this station requires it")
        assert held == f"Left glove: {detail}; this station requires it"
    # A station that does not require the glove only warns of it, in every one of those states, under the name
    # the row has when it is required.
    unrequired = _items(tmp_path, _facts(devices=(HEADSET, glove("device error", "DEVICE_ERROR")), mock=True))
    assert first_failure(unrequired) is None
    assert ("Left glove", WARN, "device error") in [(item.label, item.status, item.detail) for item in unrequired]
    # Any other state than connected is not there to record with: each holds the take.
    for state in ("unavailable", "unknown", "initializing", "disconnected", "failed"):
        gone = (HEADSET, DeviceFact("Left hand", False, state, kind="glove_left"))
        held = _items(tmp_path, _facts(devices=gone, mock=True), required_devices=("glove_left",))
        assert first_failure(held) == f"Left glove: {state}; this station requires it"


def test_a_required_device_switched_off_in_the_capture_configuration_holds_a_take_in_its_own_sentence(tmp_path):
    facts = _facts(devices=(HEADSET, LEFT), disabled=("glove_right", "controller_right"), mock=True)
    # A device that is switched off is no part of a station that does not require it: no row, as before.
    assert [item.id for item in _items(tmp_path, facts) if item.group == "tracking"] == ["device:0", "device:1"]
    items = _items(tmp_path, facts, required_devices=("glove_right", "glove_left"))
    tracking = [(item.id, item.label, item.status, item.detail) for item in items if item.group == "tracking"]
    assert tracking == [
        ("device:0", "Headset", PASS, None),
        ("device:1", "Left controller", PASS, None),
        (
            "device:required:glove_left",
            "Left glove",
            FAIL,
            "not reported by the capture session; this station requires it",
        ),
        (
            "device:required:glove_right",
            "Right glove",
            FAIL,
            "switched off in the capture configuration; this station requires it",
        ),
    ]


def test_a_requirement_this_software_does_not_know_can_never_be_met_and_is_shown_as_a_failing_row(tmp_path):
    # Read from a stations file a newer build or a hand wrote: kept, never dropped, and never met here.
    required = ("headset", "tracker_waist", "Headset")
    items = _items(tmp_path, _facts(devices=(HEADSET,), mock=True), required_devices=required)
    unknown = "not a tracking device this software knows; this station requires it"
    assert [(item.id, item.label, item.status, item.detail) for item in items if item.group == "tracking"] == [
        ("device:0", "Headset", PASS, None),
        ("device:required:tracker_waist", "tracker_waist", FAIL, unknown),
        ("device:required:Headset", "Headset", FAIL, unknown),
    ]
    assert first_failure(items) == f"tracker_waist: {unknown}"


def test_a_required_device_the_session_does_not_report_fails_under_the_name_the_operator_knows(tmp_path):
    # A glove whose software never started has no entry in the session's report at all.
    items = _items(
        tmp_path,
        _facts(devices=(HEADSET, LEFT), mock=True),
        required_devices=("glove_right", "controller_left", "controller_right", "glove_left"),
    )
    tracking = [(item.id, item.label, item.status, item.detail) for item in items if item.group == "tracking"]
    unreported = "not reported by the capture session; this station requires it"
    assert tracking == [
        ("device:0", "Headset", PASS, None),
        ("device:1", "Left controller", PASS, None),
        # In the order the devices are listed to the operator, whatever order the station named them in.
        ("device:required:controller_right", "Right controller", FAIL, unreported),
        ("device:required:glove_left", "Left glove", FAIL, unreported),
        ("device:required:glove_right", "Right glove", FAIL, unreported),
    ]
    assert first_failure(items) == f"Right controller: {unreported}"
    # With no device reported at all there is no tracking data to be late, only the device to be missing.
    alone = _items(tmp_path, _facts(devices=(), tracking_fresh=False, mock=True), required_devices=("headset",))
    assert [(item.id, item.status) for item in alone if item.group == "tracking"] == [
        ("device:required:headset", FAIL)
    ]


@pytest.mark.parametrize(
    ("device_type", "path", "kind"),
    [
        ("headset", "/headset", "headset"),
        ("headset", "/head/headset", "headset"),
        ("controller", "/controller/left", "controller_left"),
        ("controller", "/controller/right", "controller_right"),
        # Every provider of hand tracking reports at the hand's path, under its own type and description.
        ("hand_tracker", "/hand/left", "glove_left"),
        ("hand", "/hand/right", "glove_right"),
        ("hand_tracker", "/hand/both", None),
        ("gamepad", "/gamepad", None),
        ("se3_tracker", "/tracker/left", None),
        ("controller", "", None),
    ],
)
def test_a_reported_device_is_recognised_by_its_path_whatever_its_provider_calls_it(device_type, path, kind):
    assert tracking_device_kind(device_type, path) == kind


def test_only_devices_the_session_reports_are_judged(tmp_path):
    # No glove is reported, so there is no glove item to fail, whatever the deployment asked for.
    items = _by_id(_items(tmp_path, _facts(devices=(HEADSET,), mock=True)))
    assert [key for key in items if key.startswith("device:")] == ["device:0"]


def test_connected_devices_that_deliver_nothing_fail(tmp_path):
    assert _by_id(_items(tmp_path, _facts(tracking_fresh=False)))["tracking:samples"] == (FAIL, "no recent sample")
    # A cameras-only deployment has no tracking to be late.
    assert "tracking:samples" not in _by_id(_items(tmp_path, _facts(tracking_fresh=False, devices=())))


@pytest.mark.parametrize(
    ("camera", "detail"),
    [
        (None, "camera 'cam_left' is not offered by the capture session"),
        (CameraFact(False, False, "unplugged"), "unplugged"),
        (CameraFact(False, False), "not connected"),
        (CameraFact(True, False), "no recent frame"),
    ],
)
def test_a_station_camera_fails_with_the_specific_reason(tmp_path, camera, detail):
    cameras = {"cam_head": CameraFact(True, True)}
    if camera is not None:
        cameras["cam_left"] = camera
    assert _by_id(_items(tmp_path, _facts(cameras=cameras)))["camera:wrist_left"] == (FAIL, detail)


def test_a_camera_that_delivers_frames_in_another_state_than_connected_only_warns(tmp_path):
    cameras = {"cam_head": CameraFact(True, True), "cam_left": CameraFact(False, True, "degraded")}
    items = _items(tmp_path, _facts(cameras=cameras, mock=True))
    assert _by_id(items)["camera:wrist_left"] == (WARN, "degraded")
    assert first_failure(items) is None
    cameras["cam_left"] = CameraFact(False, True)
    assert _by_id(_items(tmp_path, _facts(cameras=cameras)))["camera:wrist_left"] == (WARN, "not connected")


def test_a_livekit_camera_passes_only_while_a_page_sees_its_frames_arriving(tmp_path):
    offered = frozenset({"cam_head", "cam_left"})

    def camera(role: str, seen: dict[str, str] | None) -> tuple[str, str | None]:
        facts = _facts(cameras={}, livekit_cameras=offered, livekit_seen=seen)
        return _by_id(_items(tmp_path, facts))[f"camera:{role}"]

    # Offered and recordable is not received: with nothing seen of it the camera warns, and never fails.
    unseen = (
        "not checked here: keep this page in view with the control token entered; "
        "the recorder checks this camera itself when a take starts"
    )
    assert camera("ego", None) == camera("ego", {}) == (WARN, unseen)
    seen = {"cam_head": "receiving", "cam_left": "silent"}
    assert camera("ego", seen) == (PASS, "frames are arriving in the preview")
    assert camera("wrist_left", seen) == (
        WARN,
        "no frames in the preview: check the camera and its sender; "
        "the recorder checks this camera itself when a take starts",
    )
    assert camera("ego", {"cam_head": "no_track"}) == (
        WARN,
        "its sender is not publishing it: start the camera sender; "
        "the recorder checks this camera itself when a take starts",
    )
    assert camera("ego", {"cam_head": "not_connected"}) == (
        WARN,
        "the preview cannot join the video room; the recorder checks this camera itself when a take starts",
    )
    # What a page sees of another camera says nothing of this one.
    assert camera("ego", {"cam_left": "receiving"}) == (WARN, unseen)
    # A page's word never holds a take: the recorder joins the room itself and refuses the take then.
    silent = _items(
        tmp_path, _facts(cameras={}, livekit_cameras=offered, livekit_seen={"cam_left": "silent"}, mock=True)
    )
    assert first_failure(silent) is None and first_warning(silent).startswith(
        "Ego (head): cam_head: not checked here"
    )


def test_a_livekit_camera_that_cannot_be_recorded_fails_whatever_a_page_sees_of_it(tmp_path):
    blocked = _facts(
        cameras=None,
        livekit_cameras=frozenset({"cam_head", "cam_left"}),
        livekit_blocked="no capture time",
        livekit_seen={"cam_head": "receiving"},
    )
    assert _by_id(_items(tmp_path, blocked))["camera:ego"] == (FAIL, "no capture time")


def test_without_a_station_every_offered_camera_is_checked_by_name(tmp_path):
    seen = {"lk_cam": "receiving"}
    items = _items(tmp_path, _facts(livekit_cameras=frozenset({"lk_cam"}), livekit_seen=seen), roles=None)
    assert [(item.id, item.status) for item in items if item.group == "cameras"] == [
        ("camera:cam_head", PASS),
        ("camera:cam_left", PASS),
        ("camera:lk_cam", PASS),
    ]
    assert _by_id(items)["calibration"] == (SKIP, "no station in use")


def test_a_bridged_camera_no_role_names_has_an_item_of_its_own_and_is_not_taken_for_a_role(tmp_path):
    """A fourth stream beside the three roles, and one that is called as a role is and fills none."""
    roles = {"ego": "head_left", "wrist_left": "left", "wrist_right": None}
    bridged = frozenset({"head_left", "head_right", "left", "wrist_right"})
    seen = {"head_left": "receiving", "head_right": "receiving", "left": "receiving", "wrist_right": "silent"}
    items = _items(tmp_path, _facts(cameras={}, livekit_cameras=bridged, livekit_seen=seen), roles=roles)
    cameras = [(item.id, item.label, item.status) for item in items if item.group == "cameras"]
    assert cameras == [
        ("camera:ego", "Ego (head): head_left", PASS),
        ("camera:wrist_left", "Left wrist: left", PASS),
        ("camera:wrist_right", "Right wrist", SKIP),
        ("camera:stream:head_right", "No role: head_right", PASS),
        ("camera:stream:wrist_right", "No role: wrist_right", WARN),
    ]
    # No lens file is asked for a camera without a role.
    for name in CALIBRATED:
        path = tmp_path / "calibration" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    assert _by_id(_items(tmp_path, _facts(cameras={}, livekit_cameras=bridged, livekit_seen=seen), roles=roles))[
        "calibration"
    ][0] in (PASS, WARN)
    # Unable to be recorded at all, it holds a take as a role's camera does.
    blocked = _facts(cameras={}, livekit_cameras=bridged, livekit_blocked="no capture time")
    assert _by_id(_items(tmp_path, blocked, roles=roles))["camera:stream:head_right"] == (FAIL, "no capture time")


def test_with_a_station_a_capture_server_camera_no_role_names_still_has_no_item(tmp_path):
    facts = _facts(cameras={"cam_head": CameraFact(True, True), "spare": CameraFact(True, True)})
    items = _items(tmp_path, facts, roles={"ego": "cam_head", "wrist_left": None, "wrist_right": None})
    assert [item.id for item in items if item.group == "cameras"] == [
        "camera:ego",
        "camera:wrist_left",
        "camera:wrist_right",
    ]


def test_calibration_needs_the_files_of_the_roles_in_use(tmp_path):
    def required(**kwargs):
        return _by_id(_items(tmp_path, require_calibration=True, **kwargs))["calibration"]

    assert required() == (FAIL, "missing: " + ", ".join(CALIBRATED))
    _calibrate(tmp_path, *CALIBRATED[:3])
    assert required() == (FAIL, "missing: wrist_calibration_offsets.json")
    _calibrate(tmp_path, CALIBRATED[3])
    assert required() == (PASS, None)
    # A station with only the right wrist needs that wrist's file, not the left's.
    right_only = {"ego": None, "wrist_left": None, "wrist_right": "cam_right"}
    assert required(roles=right_only) == (FAIL, "missing: right_wrist_camera_intrinsics.json")
    # A station without wrist cameras needs no wrist calibration.
    assert _by_id(_items(tmp_path, roles={"ego": "cam_head", "wrist_left": None, "wrist_right": None}))[
        "calibration"
    ] == (PASS, None)


def test_a_calibration_file_of_a_newer_layout_than_this_software_reads_is_said_at_the_start_of_the_day(tmp_path):
    def calibration(**kwargs):
        return _by_id(_items(tmp_path, **kwargs))["calibration"]

    def newer(name: str, layout: object = 2) -> str:
        return (
            f"{name} is written in layout {layout}, and this software reads up to layout 1: update the "
            "software, or calibrate again with this one"
        )

    lens, position = "head_camera_intrinsics.json", "head_camera_extrinsics.json"
    _calibrate(tmp_path, *CALIBRATED)
    assert calibration() == (PASS, None)
    # A station rolled back to this build after a newer one calibrated it: no reader here takes such a file,
    # and nothing else at the start of the day would say so.
    _calibrate(tmp_path, position, content='{"pose_source": "openxr", "schema_version": 2}')
    assert calibration() == (WARN, newer(position))
    assert calibration(require_calibration=True) == (FAIL, newer(position))
    # A lens file is asked too, however the number was written, each file in the order the station needs them.
    _calibrate(tmp_path, lens, content='{"schema_version": "3"}')
    assert calibration() == (WARN, f"{newer(lens, 3)}; {newer(position)}")
    # A lens file that cannot be read at all is not this item's to say, as before; its own row lists it.
    _calibrate(tmp_path, lens, content="not json")
    assert calibration() == (WARN, newer(position))
    # The layout this build writes says nothing, and neither does a lens file that states none.
    _calibrate(tmp_path, lens, content='{"schema_version": 1}')
    _calibrate(tmp_path, position, content='{"pose_source": "openxr", "schema_version": 1}')
    assert calibration() == (PASS, None)


def test_a_position_or_offsets_made_with_another_tracking_source_are_no_calibration_of_this_station(tmp_path):
    def calibration(**kwargs):
        return _by_id(_items(tmp_path, **kwargs))["calibration"]

    position, offsets = "head_camera_extrinsics.json", "wrist_calibration_offsets.json"
    _calibrate(tmp_path, *CALIBRATED)
    assert calibration() == (PASS, None)
    # Written by this project's tools for another tracking source: the same keys, and a transform for other
    # poses. Advisory like a missing file, unless the deployment requires calibration.
    _calibrate(tmp_path, position, content='{"T_headset_camera": [], "pose_source": "another"}')
    said = ANOTHER_TRACKING.format(name=position)
    assert (
        said
        == "head_camera_extrinsics.json was made with another tracking source or another tool: calibrate again"
    )
    assert calibration() == (WARN, said)
    assert calibration(require_calibration=True) == (FAIL, said)
    # Each such file is said, in the order the station needs them, after what is missing altogether.
    _calibrate(tmp_path, offsets, content='{"pose_source": "lighthouse"}')
    assert calibration() == (WARN, f"{said}; {ANOTHER_TRACKING.format(name=offsets)}")
    (tmp_path / "calibration" / "left_wrist_camera_intrinsics.json").unlink()
    assert calibration() == (
        WARN,
        f"missing: left_wrist_camera_intrinsics.json; {said}; {ANOTHER_TRACKING.format(name=offsets)}",
    )
    # A file that cannot be read cannot say what it was made with, and is named with what is wrong with it.
    _calibrate(tmp_path, "left_wrist_camera_intrinsics.json", position)
    _calibrate(tmp_path, offsets, content="{not json")
    assert calibration() == (WARN, "wrist_calibration_offsets.json is not valid JSON")
    _calibrate(tmp_path, offsets, content="[]")
    assert calibration() == (WARN, "wrist_calibration_offsets.json does not hold a JSON object")
    # A lens is the same lens whatever tracks the headset: its file is never asked.
    _calibrate(tmp_path, offsets)
    _calibrate(tmp_path, "head_camera_intrinsics.json", "left_wrist_camera_intrinsics.json", content="{}")
    assert calibration() == (PASS, None)
    # A station without wrist cameras needs no offsets, so theirs are not asked about either.
    _calibrate(tmp_path, offsets, content="{}")
    head_only = {"ego": "cam_head", "wrist_left": None, "wrist_right": None}
    assert calibration(roles=head_only) == (PASS, None)


def test_a_position_that_states_no_tracking_source_warns_and_never_holds_a_take(tmp_path):
    def items(**kwargs):
        return _items(tmp_path, **kwargs)

    position = "head_camera_extrinsics.json"
    said = NO_POSE_SOURCE.format(name=position)
    _calibrate(tmp_path, *CALIBRATED)
    # Made before the stamp existed or by another tool, and with a stamp that is null: neither names a tracking.
    for content in ('{"T_headset_camera": []}', '{"T_headset_camera": [], "pose_source": null}'):
        _calibrate(tmp_path, position, content=content)
        for required in (False, True):
            listed = items(require_calibration=required)
            assert _by_id(listed)["calibration"] == (WARN, said)
            assert first_failure(listed) is None and first_warning(listed) == f"Camera calibration: {said}"
    # Beside a file that is missing it is still said, and what is missing decides whether a take is held.
    (tmp_path / "calibration" / "left_wrist_camera_intrinsics.json").unlink()
    both = f"missing: left_wrist_camera_intrinsics.json; {said}"
    assert _by_id(items())["calibration"] == (WARN, both)
    assert _by_id(items(require_calibration=True))["calibration"] == (FAIL, both)
    # A stamp that names another tracking is known to be wrong, and holds a take where files are required.
    _calibrate(tmp_path, "left_wrist_camera_intrinsics.json")
    _calibrate(tmp_path, position, content='{"T_headset_camera": [], "pose_source": "another"}')
    assert _by_id(items(require_calibration=True))["calibration"] == (FAIL, ANOTHER_TRACKING.format(name=position))


def test_missing_calibration_only_warns_unless_the_deployment_requires_it(tmp_path):
    missing = "missing: " + ", ".join(CALIBRATED)
    advisory = _items(tmp_path)
    assert _by_id(advisory)["calibration"] == (WARN, missing)
    assert first_failure(advisory) is None and first_warning(advisory) == f"Camera calibration: {missing}"
    required = _items(tmp_path, require_calibration=True)
    assert _by_id(required)["calibration"] == (FAIL, missing)
    assert first_failure(required) == f"Camera calibration: {missing}"
    # The item itself is the same either way, so the page lists it under one id and label.
    assert [(item.id, item.label) for item in advisory] == [(item.id, item.label) for item in required]


@pytest.mark.parametrize(
    ("facts", "roles", "detail"),
    [
        (_facts(mock=True), ROLES, "mock capture has nothing to calibrate"),
        (_facts(), None, "no station in use"),
        (_facts(), {"ego": None, "wrist_left": None, "wrist_right": None}, "the station has no cameras assigned"),
    ],
)
def test_calibration_is_skipped_where_it_does_not_apply(tmp_path, facts, roles, detail):
    assert _by_id(_items(tmp_path, facts=facts, roles=roles))["calibration"] == (SKIP, detail)


@pytest.mark.parametrize(("required", "status"), [(True, FAIL), (False, WARN)])
def test_a_calibration_directory_that_cannot_be_searched_is_reported_instead_of_raising(
    tmp_path, monkeypatch, required, status
):
    from pathlib import Path

    def denied(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "is_file", denied)
    assert _by_id(_items(tmp_path, require_calibration=required))["calibration"] == (
        status,
        "cannot read the calibration directory: Permission denied",
    )


def test_the_glove_calibration_item_goes_by_the_calibration_rule_and_is_there_only_at_a_station_with_gloves(
    tmp_path,
):
    def glove(fact, required=False, **facts):
        items = _items(tmp_path, facts=_facts(mock=True, **facts), require_calibration=required, gloves=fact)
        return _by_id(items).get(GLOVE_ITEM)

    # A station without gloves has no such item, whatever the deployment requires.
    assert glove(None) is None and glove(None, required=True) is None
    loaded = GloveFact(None, "the operator's glove calibration is loaded")
    assert glove(loaded) == (PASS, loaded.detail) == glove(loaded, required=True)
    # A pair that is missing or was refused warns, and fails only where calibration is required.
    missing = GloveFact("the operator in use has no glove calibration that can be used")
    assert glove(missing) == (WARN, missing.problem)
    assert glove(missing, required=True) == (FAIL, missing.problem)
    # It is shown without a running session too, beside the cameras' calibration and before the disk.
    assert glove(missing, required=True, running=False) == (FAIL, missing.problem)
    required = _items(tmp_path, facts=_facts(mock=True), require_calibration=True, gloves=missing)
    assert [(item.id, item.label) for item in required][-3:] == [
        ("calibration", "Camera calibration"),
        (GLOVE_ITEM, "Glove calibration"),
        ("disk", "Free disk space"),
    ]
    assert first_failure(required) == f"Glove calibration: {missing.problem}"
    advisory = _items(tmp_path, facts=_facts(mock=True), gloves=missing)
    assert first_failure(advisory) is None and first_warning(advisory) == f"Glove calibration: {missing.problem}"
    # Its failure holds a take through the take's own gate: the service leaves it out of the checklist's hold.
    assert HELD_AT_THE_TAKE == {GLOVE_ITEM}


def test_disk_space_must_leave_room_for_takes(tmp_path):
    assert _by_id(_items(tmp_path))["disk"] == (PASS, "50.0 GB free")
    assert _by_id(_items(tmp_path, free=3 * 1024**3))["disk"] == (FAIL, "3.0 GB free; 10 GB needed")
    assert _by_id(_items(tmp_path, free=OSError(5, "Input/output error")))["disk"] == (
        FAIL,
        "cannot read the recording output: Input/output error",
    )


def test_free_space_is_measured_on_the_nearest_existing_directory(tmp_path):
    asked = []

    def disk_usage(path):
        asked.append(path)
        return SimpleNamespace(free=123)

    # A fresh install has no recording output yet; its parent is on the same disk.
    assert free_bytes_under(tmp_path / "recordings" / "nested", disk_usage) == 123
    assert asked == [tmp_path.resolve()]
    assert free_bytes_under(tmp_path, disk_usage) == 123 and asked[-1] == tmp_path.resolve()


def test_whether_a_headset_is_connected_is_read_from_the_devices():
    assert _facts().headset_connected is True
    assert _facts(devices=(DeviceFact("Headset", False, headset=True), LEFT)).headset_connected is False
    assert _facts(devices=(LEFT, RIGHT)).headset_connected is False


def test_the_first_failure_reads_as_one_phrase():
    items = [
        CheckItem("a", "system", "Disk", PASS),
        CheckItem("b", "system", "Gloves", FAIL),
        CheckItem("c", "system", "Cam", FAIL, "x"),
    ]
    assert first_failure(items) == "Gloves" and first_warning(items) is None
    assert first_warning([CheckItem("d", "tracking", "Glove", WARN, "degraded")]) == "Glove: degraded"
    assert items[2].to_json() == {
        "id": "c",
        "group": "system",
        "label": "Cam",
        "status": "fail",
        "detail": "x",
        "reported_as": None,
    }
