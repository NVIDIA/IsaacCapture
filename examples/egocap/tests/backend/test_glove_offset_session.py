# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The glove offset labelling session, built from a small synthetic take written through the recorder's store.

The take's motion comes from the calibration library's own test helpers: two gloved hands in a head camera's
view, with the controllers placed where a known offset puts them. The helpers that write the take and say
where its fingertips truly are serve the route tests too.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import re
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from egocap.calibration import station_store, wrist_offset
from egocap.calibration.files import HEAD_EXTRINSICS, HEAD_INTRINSICS, WRIST_OFFSETS, Intrinsics
from egocap.calibration.frames import euler_pose, invert_pose, openxr_poses_to_flu
from egocap.calibration.hand_view import JOINT_ORDER_PROBLEM, overlay, scale_K
from egocap.calibration.station_store import HISTORY_DIR, LEDGER_NAME
from egocap.calibration.wrist_offset import (
    BONES,
    SIDES,
    TIP_SLOTS,
    FitResult,
    HandSample,
    WristOffset,
    joints_px,
    nominal_start,
    offset_from_wrist_in_controller,
    offsets_from_record,
    offsets_record,
    wrist_in_controller,
)
from egocap.recording.episode_layout import write_episode_attributes
from egocap.recording.episode_store import EpisodeStore, VideoSourceSpec
from egocap_web import glove_offset_session
from egocap_web.calibration_common import CalibrationRefusal
from egocap_web.glove_offset_session import (
    GloveOffsetSession,
    InstalledUnlogged,
    build_session,
    parse_clicks,
    sample_count,
)
from egocap_web.livekit_recording import tracking_event_time
from egocap_web.recording_command import normalize_operator


def _library_test_helpers(name: str):
    """A helper module of the calibration library's tests, which is not importable from here by name."""
    path = Path(__file__).resolve().parents[1] / "recording" / "unit" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"glove_offset_tests_{name}", path)
    module = importlib.util.module_from_spec(spec)
    # Registered before it runs: a dataclass looks its own module up while it is being defined.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


wrist = _library_test_helpers("calibration_wrist_helpers")
synthetic = _library_test_helpers("calibration_synthetic")

CAMERA = "head_cam"
#: A quarter of the size the intrinsics are solved at, so the session has to scale them to the video.
VIDEO_WH = (320, 200)
FRAMES = 60
FPS = 30.0
START_TIME = 100.0
TAKE = "session_a/episode_0"
TRUTH = wrist.TRUTH
ZERO = {side: WristOffset() for side in SIDES}
MOTION = wrist.make_take(FRAMES)
#: The ten frames sampled by default from a take of ``FRAMES``: spread evenly from its first frame to its last.
SPREAD = [0, 7, 13, 20, 26, 33, 39, 46, 52, 59]
KEYS_OF_THE_SAVED_FILE = [
    "calibrated_at",
    "pose_source",
    "note",
    "n_samples",
    "corr_left_deg",
    "corr_right_deg",
    "left",
    "right",
    # Added beside the keys readers outside this repository use, which are the ones above.
    "schema_version",
    "provenance",
]
#: What a head-camera position and wrist offsets say of the tracking their poses came from, as this project's
#: tools write it, and the sentence for a file that does not.
OPENXR = {"pose_source": "openxr"}
ANOTHER_TRACKING = "{name} was made with another tracking source or another tool: calibrate again"
NO_POSE_SOURCE = "{name} does not state its pose source: calibrate again to stamp it"
#: Why a session that started from the installed offsets installs nothing before it has fitted a hand.
NOTHING_FITTED = {"allowed": False, "reason": "Fit a hand first"}
TOO_FEW_FRAMES = (
    "Only 4 head-camera frames show a gloved hand and the fit needs at least 5. "
    "Record a take with both hands held where the head camera can see them."
)
NO_TRACKING = (
    "The take's headset and controller tracking covers none of the head camera's frames. "
    "Record it again with the headset and both controllers tracked."
)
NO_GLOVES = (
    "The take holds no glove joints at the head camera's frames. "
    "Put both gloves on, check their connection and record it again."
)
HEADSET_CHANGED = "The headset calibration changed since this session was prepared. Prepare the frames again."
OFFSETS_CHANGED = "The installed wrist offsets changed since this session was prepared. Prepare the frames again."
TAKE_CHANGED = (
    "The take this session was prepared from has changed or is gone. Prepare the frames of a take again."
)
LATENCY_UNKNOWN = (
    "The take does not say which tracking latency it was recorded under, so the camera lag stored with the "
    "headset calibration cannot be applied to it. Record the take again."
)
UNKEPT_OPERATOR = (
    "The operator name is longer than 128 characters or holds a character the calibration log cannot keep. "
    "Enter the name again."
)
DIRECTORY_CHANGED = "The calibration directory changed since this session was prepared. Prepare the frames again."
BUILD_STOOD_ASIDE = "A take is starting, so the frames were not prepared. Prepare them again once it has ended."
FIT_STOOD_ASIDE = "A take is starting, so nothing was fitted. Fit again once it has ended."
#: Clicks of ``some_clicks`` that reach a fifth frame, and the frames they lie on: the fewest a pass needs.
PINNING = 21
PINNED_FRAMES = 5
#: Clicks of ``some_clicks`` that reach a third frame: the fewest a search from every way round settles a hand on.
SEARCHABLE = 11


def grey_of(frame: int) -> int:
    return 40 + 3 * frame


def write_take(
    path: Path,
    *,
    frames: int = FRAMES,
    gloves: bool = True,
    tracking: bool = True,
    untracked: range = range(0),
    ungloved: range = range(0),
    wrist_lost: dict[str, range] | None = None,
    camera_lag_s: float = 0.0,
    tracking_latency_s: float = 0.0,
    timing: dict | None = None,
) -> None:
    """A take in the recorder's layout: frame ``i`` of the head camera is a flat grey of its own, and the
    tracking of the synthetic motion is recorded at the time every frame was exposed.

    ``untracked`` and ``ungloved`` are the frames at whose times the recorder wrote no tracking row and no
    glove row, as it does while a device is lost. ``wrist_lost`` names, by hand, the frames at whose times
    that hand's wrist was not tracked: the glove row is written, as for a glove that still reports its raw
    sensors, and holds no pose for that hand. ``camera_lag_s`` is how long after its exposure the camera
    stamps each frame. ``tracking_latency_s`` is what the recorder takes off the times of both tracking
    sources, and ``timing`` the timing evidence it writes into the take, which a take from elsewhere lacks.
    """
    motion = wrist.make_take(frames)
    video = VideoSourceSpec(CAMERA, VIDEO_WH[0], VIDEO_WH[1], FPS, "opencv_mp4v", intrinsics=False)
    store = EpisodeStore(Path(path), (synthetic.TRACKING, synthetic.GLOVES), (video,))
    store.start_encoders()
    for frame in range(frames):
        time = START_TIME + frame / FPS
        picture = np.full((VIDEO_WH[1], VIDEO_WH[0], 3), grey_of(frame), dtype=np.uint8)
        store.append_video(CAMERA, picture, time + camera_lag_s, time + camera_lag_s + 0.01)
        if tracking and frame not in untracked:
            poses = {
                "head_pose": motion.head[frame],
                "left_pose": motion.controllers["left"][frame],
                "right_pose": motion.controllers["right"][frame],
            }
            store.append_numeric("pico_controller", time - tracking_latency_s, time + 0.01, poses)
        if gloves and frame not in ungloved:
            joints = {f"{side}_hand_pose": motion.hands[side][frame] for side in SIDES}
            for side, lost in (wrist_lost or {}).items():
                if frame in lost:
                    joints[f"{side}_hand_pose"] = np.zeros_like(joints[f"{side}_hand_pose"])
            store.append_numeric("manus_glove", time - tracking_latency_s, time + 0.01, joints)
    if timing is not None:
        store.write_attributes({"timing": timing})
    store.seal()


def timing_of(latency_s: float | None) -> dict:
    """The timing evidence the recorder writes into a take whose tracking sources both had ``latency_s``
    taken off their times; None is a station with no tracking latency configured."""
    configured = {} if latency_s is None else {"pico_controller": latency_s, "manus_glove": latency_s}
    return {"event_time": tracking_event_time(configured)}


def install_headset_calibration(directory: Path, **extrinsics) -> None:
    """The head camera's intrinsics, solved at the full size, and its pose on the headset; ``extrinsics``
    are further entries of the extrinsics file."""
    directory.mkdir(parents=True, exist_ok=True)
    intrinsics = {
        "K": wrist.INTRINSICS.K.tolist(),
        "dist_coeffs": wrist.INTRINSICS.dist.tolist(),
        "image_size_wh": list(wrist.FRAME_WH),
    }
    (directory / HEAD_INTRINSICS).write_text(json.dumps(intrinsics))
    pose = {**OPENXR, "T_headset_camera": wrist.T_HEADSET_CAMERA.tolist(), **extrinsics}
    (directory / HEAD_EXTRINSICS).write_text(json.dumps(pose))


def near_truth() -> dict[str, WristOffset]:
    """Offsets a few degrees and a centimeter from the true ones: what a station re-fitted later starts from."""
    moved = {}
    for side in SIDES:
        turned = offset_from_wrist_in_controller(wrist_in_controller(TRUTH[side]) @ euler_pose(6.0, -5.0, 4.0))
        moved[side] = WristOffset(turned.rot_deg, tuple(np.add(TRUTH[side].trans_m, (0.01, -0.01, 0.005))))
    return moved


def install_wrist_offsets(directory: Path, offsets: dict[str, WristOffset]) -> None:
    (directory / WRIST_OFFSETS).write_text(json.dumps(offsets_record(offsets, n_samples=12)))


def true_sample(frame: int) -> HandSample:
    """One frame of the synthetic motion at the video's size, from the motion itself and not from the disk."""
    world_camera = openxr_poses_to_flu(MOTION.head[frame]) @ wrist.T_HEADSET_CAMERA
    lens = wrist.INTRINSICS
    return HandSample(
        frame_index=frame,
        intrinsics=Intrinsics(scale_K(lens.K, wrist.FRAME_WH, VIDEO_WH), lens.dist, VIDEO_WH, {}, lens.model),
        T_camera_world=invert_pose(world_camera),
        controller_world={side: openxr_poses_to_flu(MOTION.controllers[side][frame]) for side in SIDES},
        hand_local={side: MOTION.hands[side][frame] for side in SIDES},
        hand_valid={side: True for side in SIDES},
    )


def true_clicks(frame_indices: list[int], sides: tuple[str, ...] = SIDES) -> list[dict]:
    """A click, as the page sends it, on every true fingertip inside the picture of each sampled frame."""
    clicks = []
    for index, frame in enumerate(frame_indices):
        for side in sides:
            tips = joints_px(true_sample(frame), side, TRUTH[side])[list(TIP_SLOTS)]
            for finger, (u, v) in enumerate(tips):
                if 0 <= u < VIDEO_WH[0] and 0 <= v < VIDEO_WH[1]:
                    clicks.append({"sample": index, "side": side, "finger": finger, "u": float(u), "v": float(v)})
    return clicks


#: The offsets a session with nothing installed starts from: the nominal mounting of a controller on a glove,
#: the same for both hands and for every take.
NOMINAL = {side: nominal_start() for side in SIDES}
NOMINAL_SHOWN = {side: {"rot_deg": [0.0, 180.0, 0.0], "trans_m": [0.0, 0.0, 0.0]} for side in SIDES}


def offset_of(summary: dict, side: str) -> WristOffset:
    entry = summary["offsets"][side]
    return WristOffset(tuple(entry["rot_deg"]), tuple(entry["trans_m"]))


def refusal_of(action) -> tuple[int, str]:
    with pytest.raises(CalibrationRefusal) as refused:
        action()
    return refused.value.status, refused.value.detail


class FakeFits:
    """Stands in for the library's fit: records what each call was given and answers at once.

    A hand given at least ``enough`` clicks gets an offset numbered by the call; any other is declined.
    ``rms_px``, ``at_limit``, ``ambiguous`` and ``sigma_m`` (how loosely the clicks hold the fingertips) are
    what the fits report, for a test to change between requests; a fit from one start never reports a second
    answer, as the library's does not.
    """

    def __init__(self, enough: int = 3) -> None:
        self.enough = enough
        self.calls: list[dict] = []
        self.rms_px = 2.5
        self.at_limit = False
        self.ambiguous = False
        self.sigma_m = 0.002
        #: How differently the frames show the hand, and how far off frames left out are predicted: what a
        #: pass needs of a take beyond its clicks, sound unless a test says otherwise.
        self.turn_deg = 40.0
        self.held_out_px = 3.0

    def __call__(
        self, samples, clicks, side, start, *, earlier=frozenset(), multi_start=False, click_error_px=0.0
    ):
        mine = [click for click in clicks if click[1] == side]
        self.calls.append(
            {
                "side": side,
                "start": start,
                "earlier": set(earlier),
                "multi_start": multi_start,
                "clicks": mine,
                "click_error_px": click_error_px,
            }
        )
        if len(mine) < self.enough:
            return None
        offset = WristOffset(rot_deg=(float(len(self.calls)), 0.0, 0.0))
        return FitResult(
            offset,
            rms_px=self.rms_px,
            n_clicks=len(mine),
            n_frames=len({click[0] for click in mine if samples[click[0]].hand_valid[side]}),
            at_translation_limit=self.at_limit,
            ambiguous=self.ambiguous and multi_start,
            fingertip_sigma_m=self.sigma_m,
            view_turn_deg=self.turn_deg,
            view_distance_ratio=1.5,
            held_out_px=self.held_out_px,
            held_out_frame=mine[-1][0],
        )

    def last(self, side: str) -> dict:
        return [call for call in self.calls if call["side"] == side][-1]

    def starts(self, side: str) -> list[bool]:
        """Whether each fit of a hand so far was a search from many starts, oldest first."""
        return [call["multi_start"] for call in self.calls if call["side"] == side]


#: Why a fit is shown as REVIEW, as the session words each reason.
REVIEW_AT_LIMIT = (
    "The fit of this hand stopped at the furthest offset this tool fits: strap the controller nearer the wrist "
    "and record again."
)
REVIEW_AMBIGUOUS = (
    "Click this hand on frames where it is turned differently: these clicks fit it turned another way as well."
)
REVIEW_UNTESTED = "Fit this hand again: whether these clicks fit it turned another way as well was not tested."
REVIEW_TURN = "Click this hand on frames where it is turned differently."
REVIEW_LOOSE = "Click this hand on more frames where it is held differently (turned, tilted, nearer, farther)."
REVIEW_THIN = "Click more fingertips of this hand on the frames already clicked."
REVIEW_POOR = (
    "Check for a click on the wrong fingertip of this hand, and that the controller axes follow the controllers."
)


def more_frames(count: int, hand: str = "this hand") -> str:
    """The sentence for a hand clicked on ``count`` frames fewer than a pass needs."""
    return f"Click {hand} on {count} more {'frame' if count == 1 else 'frames'}."


def turned_frames(count: int, hand: str = "this hand") -> str:
    """The sentence for a hand whose clicks have a second answer and that is clicked on ``count`` frames fewer
    than a pass needs: the count, and that the frames must show it turned differently."""
    return (
        f"Click {hand} on {count} more {'frame' if count == 1 else 'frames'} where it is turned differently: "
        "so far these clicks fit it turned another way as well."
    )


def held_by_of(review: str | None) -> str | None:
    """The requirement a review sentence is about, as the summary names it, where the sentence alone says which."""
    if review is None:
        return None
    if re.fullmatch(r"Click this hand on \d more frames?\.", review):
        return "frames"
    # A second answer over too few frames: still held by the second answer, said with the count.
    if re.fullmatch(r"Click this hand on \d more frames? where it is turned differently: so far .*", review):
        return "ambiguous"
    if re.fullmatch(r"Click \d more fingertips? of this hand\.", review):
        return "clicks"
    if review.startswith("Check the clicks on this hand, starting with frame "):
        return "held_out_px"
    return {
        REVIEW_AT_LIMIT: "at_translation_limit",
        REVIEW_AMBIGUOUS: "ambiguous",
        REVIEW_UNTESTED: "ambiguous",
        REVIEW_TURN: "view_turn_deg",
        REVIEW_LOOSE: "fingertip_sigma_mm",
        REVIEW_POOR: "rms_px",
    }[review]


def fit_entry(
    clicks: int,
    frames: int,
    rms_px: float = 2.5,
    at_limit: bool = False,
    review: str | None = None,
    ambiguous: bool = False,
    sigma_mm: float = 2.0,
    turn_deg: float = 40.0,
    held_out_px: float | None = 3.0,
    held_out_frame: int | None = None,
    held_by: str | None = None,
) -> dict:
    """One hand's fit as the summary shows it: PASS unless ``review`` gives the sentence on what it still needs.
    ``held_out_frame`` is the frame of the hand's last click unless given, as ``FakeFits`` names it, and
    ``held_by`` the requirement the sentence is about unless given."""
    return {
        "rms_px": rms_px,
        "clicks": clicks,
        "frames": frames,
        "at_translation_limit": at_limit,
        "ambiguous": ambiguous,
        "fingertip_sigma_mm": sigma_mm,
        "view_turn_deg": turn_deg,
        "view_distance_ratio": 1.5,
        "held_out_px": held_out_px,
        "held_out_frame": (clicks - 1) // 5 if held_out_frame is None else held_out_frame,
        "grade": "pass" if review is None else "review",
        "review": review,
        "held_by": held_by or held_by_of(review),
    }


def some_clicks(side: str, count: int, sample: int = 0) -> list[dict]:
    """Well-formed clicks on one hand, a fingertip each, spilling onto the following samples."""
    return [
        {"sample": sample + n // 5, "side": side, "finger": n % 5, "u": 10.0 + n, "v": 20.0 + n}
        for n in range(count)
    ]


def fit_a_hand(session) -> dict:
    """Fit the left hand on enough clicks to pass, with the stand-in fit, and return the summary: a session
    that started from the installed offsets installs only once it has fitted a hand."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(glove_offset_session, "optimize", FakeFits())
        return session.fit(some_clicks("left", PINNING))


def spread_clicks(side: str, per_frame: list[int]) -> list[dict]:
    """Well-formed clicks on one hand: ``per_frame[i]`` fingertips of sample ``i``."""
    return [
        {"sample": sample, "side": side, "finger": finger, "u": 10.0 + finger, "v": 20.0 + sample}
        for sample, count in enumerate(per_frame)
        for finger in range(count)
    ]


def keys_of(clicks: list[dict]) -> set[tuple[int, str, int]]:
    return {(click["sample"], click["side"], click["finger"]) for click in clicks}


def page_clicks(clicks: list[tuple]) -> list[dict]:
    """The library's clicks as the page sends them."""
    return [
        {"sample": sample, "side": side, "finger": finger, "u": u, "v": v} for sample, side, finger, u, v in clicks
    ]


def memory_session(samples, directory: Path, start: str = "nominal", offsets=None) -> GloveOffsetSession:
    """A session over samples that never were on a disk, at the size the library's helpers render them."""
    return GloveOffsetSession(
        take="memory",
        samples=samples,
        frames=[b""] * len(samples),
        image_size_wh=wrist.FRAME_WH,
        start=start,
        start_offsets=offsets or ZERO,
        # No calibration file and no take to compare with: nothing such a session was built from can change.
        sources=glove_offset_session._Sources(directory, {}, directory, CAMERA, None),
        camera_lag_s=0.0,
    )


def turned(offset: WristOffset, angles_deg: tuple[float, float, float]) -> WristOffset:
    """An offset whose wrist is turned in place, as a controller strapped on another way round would have it."""
    moved = offset_from_wrist_in_controller(wrist_in_controller(offset) @ euler_pose(*angles_deg))
    return WristOffset(moved.rot_deg, offset.trans_m)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory) -> Path:
    """The recording output with one glove take in it. Shared: a session only ever reads a take."""
    output = tmp_path_factory.mktemp("recordings")
    write_take(output / TAKE)
    return output


@pytest.fixture
def station(tmp_path) -> Path:
    directory = tmp_path / "calibration"
    install_headset_calibration(directory)
    return directory


def _build(recorded: Path, station: Path, **options):
    return build_session(
        recorded / TAKE, **{"take": TAKE, "camera": CAMERA, "calibration_dir": station, "n_samples": 10, **options}
    )


def test_a_session_built_from_a_take_starts_from_the_nominal_mounting_with_nothing_fitted_or_installable(
    recorded, station
):
    session = _build(recorded, station)
    summary = session.summary()
    assert summary == {
        "id": session.id,
        "take": TAKE,
        "samples": 10,
        "image_size_wh": [320, 200],
        "fingers": ["thumb", "index", "middle", "ring", "little"],
        "bones": [list(bone) for bone in BONES],
        # Nothing is installed: each hand starts as a controller is usually worn on a glove.
        "start": "nominal",
        # Neither hand is fitted, so either may still be turned by hand, a quarter turn of either kind.
        "turnable": ["left", "right"],
        "turns": ["roll", "swing"],
        "camera_lag_ms": 0.0,
        # The take was recorded as received, so the hands are projected with the installed lens.
        "camera": {"rectified": False, "model": "pinhole"},
        # Nothing about the take or the station's files gives reason to doubt.
        "warnings": [],
        "offsets": NOMINAL_SHOWN,
        "fits": {"left": None, "right": None},
        # One hundredth of the picture's longer side, here 320 px.
        "review_above_rms_px": 3.2,
        # How loosely a fit's clicks may hold a hand's fingertips and still be installed.
        "install_within_fingertip_mm": 3.0,
        # Everything a pass needs, for the page to show beside a fit's own figures.
        "pass_needs": {
            "frames": 5,
            "clicks": 8,
            "view_turn_deg": 15.0,
            "fingertip_sigma_mm": 3.0,
            "held_out_px": 3.2,
        },
        "install": {"allowed": False, "reason": "Fit both hands first"},
        "installed": False,
        "stale": None,
    }
    assert summary == json.loads(json.dumps(summary, allow_nan=False))


def test_the_nominal_start_is_the_same_whatever_the_take_shows(station, tmp_path):
    # Another take, of other frames and with a glove silent for a stretch: the hands start where they always do.
    write_take(tmp_path / TAKE, frames=40, ungloved=range(10, 16))
    summary = _build(tmp_path, station).summary()
    assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN


def test_installed_offsets_are_started_from_as_they_are_and_not_from_the_nominal_mounting(recorded, station):
    install_wrist_offsets(station, near_truth())
    summary = _build(recorded, station).summary()
    for side in SIDES:
        assert summary["start"] == "installed"
        assert np.allclose(offset_of(summary, side).rot_deg, near_truth()[side].rot_deg)
        assert wrist.rotation_apart_deg(offset_of(summary, side), NOMINAL[side]) > 10.0


def test_every_session_has_an_id_of_its_own_that_stays_with_it(recorded, station, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    first, second = _build(recorded, station), _build(recorded, station)
    assert re.fullmatch(r"[0-9a-f]{16}", first.id) and re.fullmatch(r"[0-9a-f]{16}", second.id)
    assert first.id != second.id
    # Nothing done to a session changes which session it is.
    assert first.fit(some_clicks("left", 5))["id"] == first.reset()["id"] == first.summary()["id"] == first.id


def test_by_default_forty_frames_are_sampled_and_a_shorter_take_gives_what_it_has(recorded, station, tmp_path):
    default = build_session(recorded / TAKE, take=TAKE, camera=CAMERA, calibration_dir=station)
    assert default.summary()["samples"] == 40
    # Half as many frames as were asked for is the least the library samples from.
    write_take(tmp_path / "short", frames=25)
    short = build_session(tmp_path / "short", take="short", camera=CAMERA, calibration_dir=station)
    assert short.summary()["samples"] == 25 and short.sample(24)["frame_index"] == 24


def test_samples_are_spread_over_the_take_and_each_frame_is_the_recorded_picture(recorded, station):
    session = _build(recorded, station)
    frames = [session.sample(index)["frame_index"] for index in range(10)]
    assert frames == SPREAD
    assert [session.sample(index)["index"] for index in range(10)] == list(range(10))
    video = cv2.VideoCapture(str(recorded / TAKE / f"{CAMERA}.mp4"))
    recorded_frames = [video.read()[1] for _ in range(FRAMES)]
    video.release()
    for index, frame in enumerate(frames):
        data = session.frame(index)
        assert isinstance(data, bytes) and data[:2] == b"\xff\xd8"
        picture = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert picture.shape == (VIDEO_WH[1], VIDEO_WH[0], 3)
        # Neighbouring frames are three grey levels apart, so this is that frame and no other.
        assert abs(float(picture.mean()) - float(recorded_frames[frame].mean())) < 1.0
        assert abs(float(picture.mean()) - grey_of(frame)) < 4.0


def test_the_overlay_is_drawn_from_the_tracking_at_each_frames_time_under_the_current_offsets(recorded, station):
    session = _build(recorded, station)
    for index in (0, 4, 9):
        sample = session.sample(index)
        drawn, expected = sample["overlay"], overlay(true_sample(sample["frame_index"]), NOMINAL)
        assert drawn == json.loads(json.dumps(drawn, allow_nan=False)) and set(drawn) == set(SIDES)
        for side in SIDES:
            assert drawn[side]["valid"] is True and len(drawn[side]["joints_px"]) == 25
            assert np.allclose(drawn[side]["joints_px"], expected[side]["joints_px"], atol=1e-6)
            assert drawn[side]["tips_px"] == [drawn[side]["joints_px"][slot] for slot in TIP_SLOTS]
            for axes in ("wrist_axes_px", "controller_axes_px"):
                assert list(drawn[side][axes]) == ["origin", "x", "y", "z"]
                assert np.allclose(
                    list(drawn[side][axes].values()), list(expected[side][axes].values()), atol=1e-6
                )


def test_a_session_keeps_arrays_of_its_own_and_pictures_only_as_jpeg(recorded, station):
    session = _build(recorded, station)
    for sample in session._samples:
        for side in SIDES:
            # A view would keep the tracking of every frame of the take alive behind it.
            assert sample.hand_local[side].base is None and sample.controller_world[side].base is None
            assert sample.hand_local[side].shape == (25, 4, 4) and sample.hand_valid[side] is True
    assert all(isinstance(frame, bytes) for frame in session._frames)
    assert not any(isinstance(value, (np.ndarray, cv2.VideoCapture)) for value in vars(session).values())


def test_a_sample_outside_the_session_is_not_found(recorded, station):
    session = _build(recorded, station)
    for index in (-1, 10, 400):
        assert refusal_of(lambda: session.sample(index)) == (404, "there is no such sample in this session")
        assert refusal_of(lambda: session.frame(index)) == (404, "there is no such sample in this session")


def test_a_station_with_installed_offsets_starts_from_them_and_samples_where_they_put_the_hands(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    given = {}
    real = glove_offset_session.build_samples

    def sampling(*arguments, **options):
        given.update(options)
        return real(*arguments, **options)

    monkeypatch.setattr(glove_offset_session, "build_samples", sampling)
    summary = _build(recorded, station).summary()
    assert summary["start"] == "installed" and summary["fits"] == {"left": None, "right": None}
    # Nothing is fitted yet, so there is nothing to install: the offsets are the file's own.
    assert summary["install"] == NOTHING_FITTED and summary["installed"] is False
    for side in SIDES:
        assert np.allclose(wrist_in_controller(offset_of(summary, side)), wrist_in_controller(near_truth()[side]))
        assert given["start_offsets"][side] == offset_of(summary, side)
    assert given["n_samples"] == 10


def _offsets_with_a_number_no_float_holds() -> str:
    """A wrist-offset file, written by hand, whose translation holds a whole number of four hundred digits."""
    record = offsets_record(near_truth(), n_samples=12)
    record["left"]["hand_left_pico_translation"] = [10**400, 0.0, 0.0]
    return json.dumps(record)


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", json.dumps({"left": {}, "right": {}}), _offsets_with_a_number_no_float_holds()],
    ids=["not JSON", "a list", "no offsets in it", "a number no float holds"],
)
def test_installed_offsets_that_cannot_be_read_are_no_start_and_the_fit_begins_at_the_nominal_mounting(
    recorded, station, content
):
    (station / WRIST_OFFSETS).write_text(content)
    summary = _build(recorded, station).summary()
    assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN
    assert summary["install"]["allowed"] is False


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda d: (d / HEAD_INTRINSICS).unlink(), f"{HEAD_INTRINSICS} is not installed"),
        (lambda d: (d / HEAD_EXTRINSICS).unlink(), f"{HEAD_EXTRINSICS} is not installed"),
        (lambda d: (d / HEAD_INTRINSICS).write_text("{"), f"{HEAD_INTRINSICS} is not valid JSON"),
        (
            lambda d: (d / HEAD_INTRINSICS).write_text(json.dumps({"K": [[1.0]]})),
            f"{HEAD_INTRINSICS}: K must be a finite 3x3 matrix",
        ),
        (
            lambda d: (d / HEAD_EXTRINSICS).write_text(json.dumps({"T_headset_camera": "x"})),
            f"{HEAD_EXTRINSICS}: T_headset_camera is not numeric",
        ),
    ],
)
def test_without_a_usable_head_camera_calibration_the_operator_is_sent_to_calibrate_the_headset(
    recorded, station, damage, reason
):
    damage(station)
    assert refusal_of(lambda: _build(recorded, station)) == (409, f"{reason}; calibrate the headset first")


def test_a_station_with_no_calibration_directory_at_all_is_sent_to_calibrate_the_headset(recorded, tmp_path):
    status, detail = refusal_of(lambda: _build(recorded, tmp_path / "never_made"))
    assert (status, detail) == (409, f"{HEAD_INTRINSICS} is not installed; calibrate the headset first")
    assert not (tmp_path / "never_made").exists()


def test_a_take_without_the_head_cameras_video_is_refused_by_the_cameras_name(recorded, station):
    assert refusal_of(lambda: _build(recorded, station, camera="chest_cam")) == (
        409,
        "The take holds no video of the head camera (chest_cam). Record it again with the head camera running.",
    )


def test_a_take_showing_too_few_frames_of_the_hands_is_refused_in_the_librarys_words(station, tmp_path):
    write_take(tmp_path / "brief", frames=4)
    refused = refusal_of(
        lambda: build_session(tmp_path / "brief", take="b", camera=CAMERA, calibration_dir=station, n_samples=10)
    )
    assert refused == (409, TOO_FEW_FRAMES)


def test_a_take_recorded_without_gloves_or_without_tracking_says_which_is_missing(station, tmp_path):
    write_take(tmp_path / "bare_hands", frames=12, gloves=False)
    write_take(tmp_path / "untracked", frames=12, tracking=False)
    for name, reason in (("bare_hands", NO_GLOVES), ("untracked", NO_TRACKING)):
        refused = refusal_of(
            lambda: build_session(tmp_path / name, take=name, camera=CAMERA, calibration_dir=station)
        )
        assert refused == (409, reason)


def test_frames_inside_a_long_hole_in_the_tracking_or_the_glove_rows_are_not_offered(station, tmp_path):
    kept = [*range(20), *range(40, 60)]
    for name, lost in (
        ("lost_headset", {"untracked": range(20, 40)}),
        ("lost_gloves", {"ungloved": range(20, 40)}),
    ):
        write_take(tmp_path / name, **lost)
        session = build_session(tmp_path / name, take=name, camera=CAMERA, calibration_dir=station)
        # Rows on both sides of the hole could be interpolated across it; a pose two thirds of a second
        # from any measurement is a guess, and its frames are left out.
        assert [session.sample(index)["frame_index"] for index in range(session.summary()["samples"])] == kept
    # A hole shorter than the library's bound is bridged, and its frames are offered like any other.
    write_take(tmp_path / "blink", untracked=range(20, 26), ungloved=range(30, 36))
    bridged = build_session(tmp_path / "blink", take="blink", camera=CAMERA, calibration_dir=station, n_samples=80)
    assert [bridged.sample(index)["frame_index"] for index in range(60)] == list(range(60))
    assert bridged.sample(22)["overlay"]["left"]["valid"] is True


def test_a_hand_whose_wrist_was_not_tracked_is_not_known_in_those_frames_and_none_of_it_is_fitted(
    station, tmp_path
):
    lost = range(20, 40)
    write_take(tmp_path / "one_wrist", wrist_lost={"right": lost})
    session = build_session(
        tmp_path / "one_wrist", take="one_wrist", camera=CAMERA, calibration_dir=station, n_samples=80
    )
    # The left hand is in view throughout, so every frame is still offered.
    frames = [session.sample(index)["frame_index"] for index in range(session.summary()["samples"])]
    assert frames == list(range(60))
    for index, frame in enumerate(frames):
        shown = session.sample(index)["overlay"]
        assert shown["left"]["valid"] is True and shown["right"]["valid"] is (frame not in lost)
    # A click on the right hand in a frame without its pose is not one the fit can use; the left hand's is.
    clicks = parse_clicks(true_clicks(frames), len(frames), VIDEO_WH)
    used = {
        side: {click[0] for click in wrist_offset._usable_clicks(session._samples, clicks, side, None)}
        for side in SIDES
    }
    assert used["right"] == set(frames) - set(lost) and used["left"] == set(frames)
    # No pose of the tracked rows either side is blended with the rows that hold none.
    for index in (19, 40):
        assert np.allclose(session._samples[index].hand_local["right"], MOTION.hands["right"][index])


def test_frames_where_neither_wrist_was_tracked_are_not_offered(station, tmp_path):
    lost = range(20, 40)
    write_take(tmp_path / "no_wrist", wrist_lost={"left": lost, "right": lost})
    session = build_session(tmp_path / "no_wrist", take="no_wrist", camera=CAMERA, calibration_dir=station)
    offered = [session.sample(index)["frame_index"] for index in range(session.summary()["samples"])]
    assert offered == [*range(20), *range(40, 60)]
    # A take whose glove rows hold no pose at all is the take without glove joints.
    write_take(tmp_path / "never", wrist_lost={"left": range(60), "right": range(60)})
    refused = refusal_of(
        lambda: build_session(tmp_path / "never", take="never", camera=CAMERA, calibration_dir=station)
    )
    assert refused == (409, NO_GLOVES)


def _bare_take(path: Path, joints: int = 25, **options) -> Path:
    """A take written by hand, for shapes the recorder's store would not write."""
    times = synthetic.START_TIME + np.arange(8) / synthetic.FPS
    still = np.tile(np.eye(4), (8, 1, 1))
    hand = np.tile(np.eye(4), (8, joints, 1, 1))
    sources = {
        "pico_controller": {"capture_time": times, "head_pose": still, "left_pose": still, "right_pose": still},
        "manus_glove": {"capture_time": times, "left_hand_pose": hand, "right_hand_pose": hand},
    }
    return synthetic.write_bare_episode(path, camera=CAMERA, video_frames=8, sources=sources, **options)


def test_glove_rows_that_are_not_the_twenty_five_joint_hand_are_refused(station, tmp_path):
    _bare_take(tmp_path / "other_glove", joints=21)
    refused = refusal_of(
        lambda: build_session(tmp_path / "other_glove", take="o", camera=CAMERA, calibration_dir=station)
    )
    assert refused == (409, "The take's glove rows are not the 25-joint hand this tool fits.")


def test_a_take_the_library_cannot_read_is_refused_in_its_words_without_naming_where_it_is(station, tmp_path):
    (tmp_path / "empty").mkdir()
    _bare_take(tmp_path / "damaged", video_bytes=b"not a video")
    for name, reason in (
        ("empty", "the take could not be opened: it is not a recorded episode"),
        ("damaged", f"{CAMERA}.mp4 could not be opened"),
    ):
        status, detail = refusal_of(
            lambda: build_session(tmp_path / name, take=name, camera=CAMERA, calibration_dir=station)
        )
        assert (status, detail) == (409, reason) and str(tmp_path) not in detail


def test_only_one_session_is_built_at_a_time_and_a_finished_build_lets_the_next_one_start(
    recorded, station, monkeypatch
):
    real = glove_offset_session.build_samples
    second: list[tuple[int, str]] = []

    def sampling(*arguments, **options):
        # What a second request finds while the first is reading its take.
        second.append(refusal_of(lambda: _build(recorded, station)))
        return real(*arguments, **options)

    monkeypatch.setattr(glove_offset_session, "build_samples", sampling)
    assert _build(recorded, station).summary()["samples"] == 10
    assert second == [(409, "a session is already being prepared")]
    monkeypatch.setattr(glove_offset_session, "build_samples", real)
    assert _build(recorded, station).summary()["samples"] == 10


def test_a_build_that_breaks_raises_what_broke_and_still_lets_the_next_one_start(recorded, station, monkeypatch):
    monkeypatch.setattr(glove_offset_session.cv2, "imencode", lambda *arguments: (False, None))
    with pytest.raises(RuntimeError, match="could not be encoded"):
        _build(recorded, station)
    monkeypatch.undo()
    assert _build(recorded, station).summary()["samples"] == 10
    # A refused build lets go as well.
    assert refusal_of(lambda: _build(recorded, station, camera="chest_cam"))[0] == 409
    assert _build(recorded, station).summary()["samples"] == 10


def test_building_a_session_writes_nothing_into_the_take_or_beside_it(recorded, station):
    before = synthetic.tree_snapshot(recorded)
    calibration = synthetic.tree_snapshot(station)
    session = _build(recorded, station)
    session.sample(3), session.frame(3), session.summary()
    assert synthetic.tree_snapshot(recorded) == before and synthetic.tree_snapshot(station) == calibration


def test_a_fit_from_installed_offsets_near_the_true_ones_recovers_them(recorded, station):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    frames = [session.sample(index)["frame_index"] for index in range(10)]
    clicks = true_clicks(frames)
    before = session.sample(4)["overlay"]
    summary = session.fit(clicks)
    for side in SIDES:
        fitted = offset_of(summary, side)
        assert wrist.rotation_apart_deg(fitted, TRUTH[side]) < 1.0
        assert wrist.translation_apart_m(fitted, TRUTH[side]) < 0.003
        assert summary["fits"][side]["rms_px"] < 1.5
        assert summary["fits"][side]["clicks"] == sum(click["side"] == side for click in clicks) >= 20
    # The overlay follows the fit: the fingertips now sit on the clicks.
    after = session.sample(4)["overlay"]
    assert after != before
    for click in (click for click in clicks if click["sample"] == 4):
        tip = after[click["side"]]["tips_px"][click["finger"]]
        assert np.hypot(tip[0] - click["u"], tip[1] - click["v"]) < 1.5


#: An eighth of a second goes onto a recorded time and comes off it again without rounding, so a frame's
#: exposure time is its tracking row's time to the last bit.
LAG_S = 0.125


@pytest.mark.parametrize("lag_s", [LAG_S, -LAG_S])
def test_a_lag_stored_with_the_headset_calibration_pairs_each_frame_with_the_tracking_of_its_exposure(
    tmp_path, lag_s
):
    write_take(tmp_path / "lagging", camera_lag_s=lag_s)
    station = tmp_path / "calibration"
    install_headset_calibration(station, camera_latency_s=lag_s)
    install_wrist_offsets(station, near_truth())
    session = build_session(
        tmp_path / "lagging", take="lagging", camera=CAMERA, calibration_dir=station, n_samples=10
    )
    assert session.summary()["camera_lag_ms"] == 1000.0 * lag_s
    # Every frame has the tracking of the moment it shows, so the whole take is offered as before.
    frames = [session.sample(index)["frame_index"] for index in range(10)]
    assert frames == SPREAD
    drawn, expected = session.sample(4)["overlay"], overlay(true_sample(26), near_truth())
    assert np.allclose(drawn["left"]["joints_px"], expected["left"]["joints_px"], atol=1e-6)
    summary = session.fit(true_clicks(frames))
    for side in SIDES:
        assert wrist.rotation_apart_deg(offset_of(summary, side), TRUTH[side]) < 1.0
        assert wrist.translation_apart_m(offset_of(summary, side), TRUTH[side]) < 0.003
        assert summary["fits"][side]["rms_px"] < 1.5


def test_without_the_stored_lag_the_same_take_is_paired_late_and_no_offset_explains_the_clicks(tmp_path):
    write_take(tmp_path / "lagging", camera_lag_s=LAG_S)
    station = tmp_path / "calibration"
    install_headset_calibration(station)
    install_wrist_offsets(station, near_truth())
    session = build_session(
        tmp_path / "lagging", take="lagging", camera=CAMERA, calibration_dir=station, n_samples=10
    )
    assert session.summary()["camera_lag_ms"] == 0.0
    frames = [session.sample(index)["frame_index"] for index in range(10)]
    # The frames stamped after the last tracking row have no pose at all and are not offered.
    assert frames[0] == 0 and frames[-1] == 55
    drawn, shown = session.sample(4)["overlay"], overlay(true_sample(frames[4]), near_truth())
    assert not np.allclose(drawn["left"]["joints_px"], shown["left"]["joints_px"], atol=1.0)
    # The clicks are where the fingertips were; the poses are where the hands went an eighth of a second
    # later. The fit bends the offset to that and still leaves the clicks unexplained.
    summary = session.fit(true_clicks(frames))
    for side in SIDES:
        assert summary["fits"][side]["rms_px"] > 10.0
        assert wrist.rotation_apart_deg(offset_of(summary, side), TRUTH[side]) > 5.0


@pytest.mark.parametrize(
    ("stored", "lag_ms", "offered"),
    [
        (0, 0.0, range(60)),
        (0.0333, 33.3, range(60)),
        (-0.02, -20.0, range(60)),
        # A second either way moves half of this two-second take's frames off the end of its tracking.
        (1, 1000.0, range(30, 60)),
        (-1.0, -1000.0, range(30)),
    ],
)
def test_a_stored_lag_of_up_to_a_second_either_way_is_used_and_reported_in_milliseconds(
    recorded, tmp_path, stored, lag_ms, offered, caplog
):
    install_headset_calibration(tmp_path, camera_latency_s=stored)
    session = _build(recorded, tmp_path)
    assert session.summary()["camera_lag_ms"] == lag_ms and type(session.summary()["camera_lag_ms"]) is float
    frames = [session.sample(index)["frame_index"] for index in range(session.summary()["samples"])]
    assert len(frames) == 10 and set(frames) <= set(offered)
    assert "camera_latency_s" not in caplog.text


@pytest.mark.parametrize(
    "stored", ["0.05", True, float("nan"), float("inf"), -float("inf"), 1.001, -1.5, 10**400, [0.05], {"s": 0.05}]
)
def test_a_stored_lag_that_is_no_plausible_lag_is_not_believed_and_frames_are_paired_unshifted(
    recorded, tmp_path, stored, caplog
):
    install_headset_calibration(tmp_path, camera_latency_s=stored)
    session = _build(recorded, tmp_path)
    assert session.summary()["camera_lag_ms"] == 0.0
    assert [session.sample(index)["frame_index"] for index in range(10)] == SPREAD
    drawn, expected = session.sample(4)["overlay"], overlay(true_sample(SPREAD[4]), NOMINAL)
    assert np.allclose(drawn["left"]["joints_px"], expected["left"]["joints_px"], atol=1e-6)
    assert (
        f"{HEAD_EXTRINSICS} states no usable camera_latency_s; pictures are paired with tracking unshifted"
        in caplog.text
    )
    assert {record.name for record in caplog.records} == {"isaaccapture.egocap.camera_lag"}


def test_an_extrinsics_file_that_states_no_lag_or_a_null_one_means_none_and_is_nothing_to_warn_about(
    recorded, station, tmp_path, caplog
):
    # A file made before the headset calibration measured the lag has no such entry; this one states a null.
    install_headset_calibration(tmp_path, camera_latency_s=None)
    assert "camera_latency_s" not in (station / HEAD_EXTRINSICS).read_text()
    assert json.loads((tmp_path / HEAD_EXTRINSICS).read_text())["camera_latency_s"] is None
    for directory in (station, tmp_path):
        assert _build(recorded, directory).summary()["camera_lag_ms"] == 0.0
    assert "camera_latency_s" not in caplog.text


#: A tracking latency that goes onto a recorded time and comes off it without rounding, as the lag above does.
LATENCY_S = 0.0625


@pytest.fixture(scope="module")
def recorded_under_a_latency(tmp_path_factory) -> Path:
    """A take whose camera stamps every frame ``LAG_S`` late, recorded with ``LATENCY_S`` taken off its
    tracking times. Shared: a session only ever reads a take."""
    take = tmp_path_factory.mktemp("latency") / "take"
    write_take(take, camera_lag_s=LAG_S, tracking_latency_s=LATENCY_S, timing=timing_of(LATENCY_S))
    return take


@pytest.mark.parametrize(
    ("solved_under_s", "recorded_under_s"),
    [
        # No latency was configured when the headset was calibrated, and the station was given one afterwards.
        (None, LATENCY_S),
        # The other way round: the latency the headset was calibrated under was taken out of the station.
        (LATENCY_S, None),
        (LATENCY_S / 2, LATENCY_S),
        (LATENCY_S, LATENCY_S),
        (None, None),
    ],
)
def test_a_stored_lag_is_moved_by_what_the_tracking_latency_has_changed_by_since_the_headset_was_calibrated(
    tmp_path, solved_under_s, recorded_under_s
):
    solved, recorded = solved_under_s or 0.0, recorded_under_s or 0.0
    write_take(
        tmp_path / "take", camera_lag_s=LAG_S, tracking_latency_s=recorded, timing=timing_of(recorded_under_s)
    )
    station = tmp_path / "calibration"
    # The headset calibration found the camera's lag against tracking times its recorder had moved earlier
    # by the latency of that day, and stored the lag with that latency.
    install_headset_calibration(station, camera_latency_s=LAG_S + solved, tracking_latency_s=solved)
    install_wrist_offsets(station, near_truth())
    session = build_session(tmp_path / "take", take="take", camera=CAMERA, calibration_dir=station, n_samples=10)
    assert session.summary()["camera_lag_ms"] == 1000.0 * (LAG_S + recorded)
    # Every frame has the tracking of the moment it shows, to the last bit, so the whole take is offered.
    frames = [session.sample(index)["frame_index"] for index in range(10)]
    assert frames == SPREAD
    drawn, expected = session.sample(4)["overlay"], overlay(true_sample(26), near_truth())
    for side in SIDES:
        assert np.allclose(drawn[side]["joints_px"], expected[side]["joints_px"], atol=1e-6)
    summary = session.fit(true_clicks(frames))
    for side in SIDES:
        assert wrist.rotation_apart_deg(offset_of(summary, side), TRUTH[side]) < 1.0
        assert wrist.translation_apart_m(offset_of(summary, side), TRUTH[side]) < 0.003
        assert summary["fits"][side]["rms_px"] < 1.5


@pytest.mark.parametrize(
    "stated",
    [
        {},
        {"tracking_latency_s": None},
        {"tracking_latency_s": "0.0625"},
        {"tracking_latency_s": True},
        {"tracking_latency_s": float("nan")},
        {"tracking_latency_s": -0.01},
        {"tracking_latency_s": 1.5},
        {"tracking_latency_s": 10**400},
        {"tracking_latency_s": [0.0]},
    ],
)
def test_a_lag_whose_file_does_not_say_which_tracking_latency_it_was_measured_under_is_used_as_stored(
    recorded_under_a_latency, tmp_path, stated, caplog
):
    # The rule is the library's, and so is what it says of a file in the log.
    caplog.set_level(logging.INFO, logger="isaaccapture.egocap.camera_lag")
    install_headset_calibration(tmp_path, camera_latency_s=LAG_S, **stated)
    session = build_session(recorded_under_a_latency, take="take", camera=CAMERA, calibration_dir=tmp_path)
    # Nothing to hold the take's latency against: the lag is neither moved nor refused, and the log says so.
    assert session.summary()["camera_lag_ms"] == 1000.0 * LAG_S
    assert f"{HEAD_EXTRINSICS} does not state the tracking_latency_s its camera lag was measured under" in (
        caplog.text
    )


def test_a_take_that_does_not_say_its_tracking_latency_is_refused_a_lag_stored_for_a_stated_one(tmp_path, caplog):
    # The rule's own logger: listening anywhere else, the line that must not be said would never be heard.
    caplog.set_level(logging.INFO, logger="isaaccapture.egocap.camera_lag")
    take, station = tmp_path / "elsewhere", tmp_path / "calibration"
    # Written by the recorder's store alone, as a take brought from another recorder is: no timing evidence.
    write_take(take, frames=30)
    install_headset_calibration(station, camera_latency_s=0.05, tracking_latency_s=0.0)

    def build():
        return build_session(take, take="elsewhere", camera=CAMERA, calibration_dir=station, n_samples=10)

    assert refusal_of(build) == (409, LATENCY_UNKNOWN)
    # Evidence a hand has edited says no more than none, at whichever level it stops making sense.
    for timing in (
        "host_poll_time",
        {"event_time": ["pico_controller"]},
        {"event_time": {"manus_glove": {"latency_s": 0.02}}},
        {"event_time": {"pico_controller": "host_poll_time"}},
        {"event_time": {"pico_controller": {"latency_s": None}}},
        {"event_time": {"pico_controller": {"latency_s": "0.02"}}},
        {"event_time": {"pico_controller": {"latency_s": True}}},
        {"event_time": {"pico_controller": {"latency_s": -0.02}}},
        {"event_time": {"pico_controller": {"latency_s": 1.5}}},
    ):
        write_episode_attributes(take, {"timing": timing})
        assert refusal_of(build) == (409, LATENCY_UNKNOWN), timing
    assert "does not state" not in caplog.text
    # What the recorder writes is believed: a latency taken off the times, or none configured at all.
    write_episode_attributes(take, {"timing": timing_of(0.02)})
    assert build().summary()["camera_lag_ms"] == 70.0
    write_episode_attributes(take, {"timing": timing_of(None)})
    assert build().summary()["camera_lag_ms"] == 50.0
    # A calibration that states no lag has nothing to move, so what the take says does not come into it.
    write_episode_attributes(take, {"timing": "host_poll_time"})
    install_headset_calibration(station, tracking_latency_s=0.0)
    assert build().summary()["camera_lag_ms"] == 0.0


def test_a_hand_at_the_nominal_is_searched_for_from_many_starts_at_every_fit_until_enough_clicks_settle_it(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    first = some_clicks("left", 6) + some_clicks("right", 2)
    summary = session.fit(first)
    assert [(call["side"], call["multi_start"], call["earlier"]) for call in fits.calls] == [
        ("left", True, set()),
        ("right", True, set()),
    ]
    assert all(call["start"] == NOMINAL[call["side"]] for call in fits.calls)
    assert len(fits.last("left")["clicks"]) == 6 and fits.last("left")["clicks"][0] == (0, "left", 0, 10.0, 20.0)
    # The right hand had too few clicks: it keeps its offset and has no fit, so nothing can be installed.
    assert summary["fits"] == {"left": fit_entry(clicks=6, frames=2, review=more_frames(3)), "right": None}
    assert offset_of(summary, "left") == WristOffset(rot_deg=(1.0, 0.0, 0.0))
    assert offset_of(summary, "right") == fits.last("right")["start"]
    assert summary["install"] == {"allowed": False, "reason": "Fit the right hand first"}

    second = some_clicks("left", PINNING) + some_clicks("right", 4)
    summary = session.fit(second)
    # Six clicks on two frames pinned nothing down: the left hand is searched for again, from where that fit
    # left it, weighing the clicks that fit was given as earlier ones. The right hand's two unused clicks
    # were not used by any fit, and its first fit is a search too.
    assert fits.last("left")["start"] == WristOffset(rot_deg=(1.0, 0.0, 0.0))
    assert fits.starts("left") == [True, True] and fits.starts("right") == [True, True]
    assert fits.last("left")["earlier"] == fits.last("right")["earlier"] == keys_of(some_clicks("left", 6))
    assert summary["fits"] == {
        "left": fit_entry(clicks=PINNING, frames=PINNED_FRAMES),
        "right": fit_entry(clicks=4, frames=1, review=more_frames(4)),
    }

    session.fit(second + some_clicks("right", 1, sample=5))
    # That search rested on enough clicks, so the left hand is settled and fitted from one start; its clicks
    # all weigh as earlier ones now, which that search did not try, so it is searched once more. The right
    # hand's four clicks on one frame settled nothing.
    assert fits.starts("left") == [True, True, False, True] and fits.starts("right") == [True, True, True]
    assert fits.last("left")["start"] == offset_of(summary, "left")
    assert fits.last("right")["start"] == offset_of(summary, "right")
    assert fits.last("right")["earlier"] == keys_of(second)


def test_a_hand_the_library_declines_keeps_its_offset_its_fit_and_its_remembered_clicks(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    fitted = session.fit(some_clicks("left", 5) + some_clicks("right", 5))
    # The page sends the whole list each time; this one has lost most of the right hand's clicks.
    later = session.fit(some_clicks("left", 6) + some_clicks("right", 2))
    assert (
        later["offsets"]["right"] == fitted["offsets"]["right"]
        and later["fits"]["right"] == fitted["fits"]["right"]
    )
    assert later["offsets"]["left"] != fitted["offsets"]["left"] and later["fits"]["left"]["clicks"] == 6
    session.fit(some_clicks("left", 6) + some_clicks("right", 5))
    assert fits.last("right")["earlier"] == keys_of(some_clicks("left", 6) + some_clicks("right", 5))
    # An empty list fits nothing and changes nothing.
    assert session.fit([])["offsets"] == session.summary()["offsets"]


def test_a_hand_with_installed_offsets_is_fitted_from_them_and_searched_for_once_its_clicks_pin_it_down(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    start = {side: offset_of(session.summary(), side) for side in SIDES}
    few = session.fit(some_clicks("left", 5))
    # A search over five clicks on one frame could turn a good offset to a wrong one that suits them.
    assert [(call["side"], call["multi_start"]) for call in fits.calls] == [("left", False), ("right", False)]
    assert {call["side"]: call["start"] for call in fits.calls} == start

    fitted = session.fit(some_clicks("left", PINNING))
    # Enough clicks to tell a wrong mounting by: the offset is tried, then searched for from the same place.
    assert fits.starts("left") == [False, False, True]
    tried, searched = [call for call in fits.calls if call["side"] == "left"][1:]
    assert tried["start"] == searched["start"] == offset_of(few, "left")
    assert tried["earlier"] == searched["earlier"] == keys_of(some_clicks("left", 5))
    assert tried["clicks"] == searched["clicks"] and len(searched["clicks"]) == PINNING
    # The search's answer is the one kept.
    assert offset_of(fitted, "left") == WristOffset(rot_deg=(float(len(fits.calls) - 1), 0.0, 0.0))

    # The same clicks weigh as earlier ones now, which the search did not try: searched once more, and from
    # then on the fit is the one the search vouches for.
    session.fit(some_clicks("left", PINNING))
    assert fits.starts("left") == [False, False, True, False, True]
    assert fits.last("left")["earlier"] == keys_of(some_clicks("left", PINNING))
    session.fit(some_clicks("left", PINNING))
    assert fits.starts("left") == [False, False, True, False, True, False]
    assert fits.starts("right") == [False, False, False, False]


def test_a_settled_hand_is_searched_for_again_only_when_it_cannot_explain_clicks_that_pin_it_down(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    session.fit(some_clicks("left", PINNING))
    session.fit(some_clicks("left", PINNING))
    assert fits.starts("left") == [True, False, True]
    # The picture is 320 px wide, and an RMS above a hundredth of that is taken not to explain the clicks.
    fits.rms_px = 3.1
    session.fit(some_clicks("left", PINNING))
    assert fits.starts("left") == [True, False, True, False]
    fits.rms_px = 3.3
    summary = session.fit(some_clicks("left", PINNING))
    assert fits.starts("left") == [True, False, True, False, False, True]
    assert offset_of(summary, "left") == WristOffset(rot_deg=(float(len(fits.calls) - 1), 0.0, 0.0))
    # Above the limit of this picture (3.2 px), the fit is also the one to review.
    assert summary["fits"]["left"] == fit_entry(
        clicks=PINNING, frames=PINNED_FRAMES, rms_px=3.3, review=REVIEW_POOR
    )
    # Too few clicks to say anything of the orientation, however badly they fit.
    session.fit(some_clicks("left", 5))
    assert fits.starts("left")[6:] == [False]


def test_a_search_the_library_declines_leaves_the_fit_from_one_start_standing_and_not_installed(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    fits = FakeFits()

    def no_search(*arguments, multi_start=False, **options):
        return None if multi_start else fits(*arguments, multi_start=multi_start, **options)

    monkeypatch.setattr(glove_offset_session, "optimize", no_search)
    session = _build(recorded, station)
    summary = session.fit(some_clicks("left", PINNING))
    assert offset_of(summary, "left") == WristOffset(rot_deg=(1.0, 0.0, 0.0))
    # One start compares its answer with itself: every figure is sound, and nothing says it is the only answer.
    assert summary["fits"]["left"] == fit_entry(clicks=PINNING, frames=PINNED_FRAMES, review=REVIEW_UNTESTED)
    untested = REVIEW_UNTESTED.replace("this hand", "the left hand")
    assert summary["install"] == {"allowed": False, "reason": untested}
    assert refusal_of(lambda: session.install("alex", station)) == (409, untested)
    # The next fit searches again, and a search that answers lets the hand pass.
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    assert session.fit(some_clicks("left", PINNING))["install"] == {"allowed": True, "reason": None}
    assert fits.starts("left")[-2:] == [False, True]


def test_a_settled_hand_is_searched_for_again_when_its_clicks_are_not_the_ones_that_settled_it(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    assert session.fit(some_clicks("left", PINNING))["install"] == {"allowed": True, "reason": None}
    assert fits.starts("left") == [False, True]
    # The same clicks, all weighed as earlier ones now: the search did not try those weights.
    session.fit(some_clicks("left", PINNING))
    assert fits.starts("left") == [False, True, False, True]
    # The very fit a search found one answer to: one start, whose answer still counts as the only one.
    assert session.fit(some_clicks("left", PINNING))["fits"]["left"]["grade"] == "pass"
    assert fits.starts("left") == [False, True, False, True, False]
    # Other clicks, which fit the hand turned another way as well. One start would not say so, and its low
    # error would let an orientation these clicks never tested be installed.
    fits.ambiguous = True
    others = some_clicks("left", PINNING, sample=1)
    summary = session.fit(others)
    assert fits.starts("left")[5:] == [False, True]
    assert (summary["fits"]["left"]["ambiguous"], summary["fits"]["left"]["review"]) == (True, REVIEW_AMBIGUOUS)
    held = REVIEW_AMBIGUOUS.replace("this hand", "the left hand")
    assert summary["install"] == {"allowed": False, "reason": held}
    assert refusal_of(lambda: session.install("alex", station)) == (409, held)
    assert not (station / LEDGER_NAME).exists()
    # Clicks with a second answer settle nothing, so they are searched again, and settle the hand once they
    # have one answer; a click placed again elsewhere makes them other clicks.
    fits.ambiguous = False
    assert session.fit(others)["install"] == {"allowed": True, "reason": None}
    session.fit(others)
    moved = [{**others[0], "u": others[0]["u"] + 1.0}, *others[1:]]
    session.fit(moved)
    assert fits.starts("left")[7:] == [False, True, False, False, True]


def test_a_settled_search_does_not_vouch_for_its_clicks_fitted_from_where_other_clicks_left_the_hand(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    fits = FakeFits()

    def no_search(*arguments, multi_start=False, **options):
        return None if multi_start else fits(*arguments, multi_start=multi_start, **options)

    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    settled = some_clicks("left", PINNING)
    session.fit(settled)
    assert session.fit(settled)["install"] == {"allowed": True, "reason": None}
    # Other clicks with a second answer move the hand and settle nothing.
    fits.ambiguous = True
    assert session.fit(some_clicks("left", PINNING, sample=1))["install"]["allowed"] is False
    # Back to the settled clicks, from where the other clicks left the hand: the search that settled them
    # started elsewhere, so one start is as untested as any, and a search that cannot be made holds the install.
    monkeypatch.setattr(glove_offset_session, "optimize", no_search)
    untested = REVIEW_UNTESTED.replace("this hand", "the left hand")
    assert session.fit(settled)["install"] == {"allowed": False, "reason": untested}
    assert refusal_of(lambda: session.install("alex", station)) == (409, untested)
    # A search that answers is made, and lets the hand pass.
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    fits.ambiguous = False
    assert session.fit(settled)["install"] == {"allowed": True, "reason": None}
    assert fits.starts("left")[-2:] == [False, True]


#: A mounting whose thumb, middle and little fingertips in the first frame are matched exactly by an offset
#: most of a half turn from the true one.
TRAP = {"left": WristOffset((-26.3, -10.9, 160.1), (0.019, 0.054, -0.060)), "right": TRUTH["right"]}


def test_three_clicks_matched_exactly_by_a_wrong_orientation_do_not_keep_the_later_fits_there(tmp_path):
    samples = wrist.make_take(60, TRAP).samples(n_samples=8, start_offsets=TRAP)
    clicks = [click for click in wrist.true_clicks(samples, TRAP, noise_px=2.0, seed=4) if click[1] == "left"]
    session = memory_session(samples, tmp_path)
    first = session.fit(page_clicks([click for click in clicks if click[0] == 0 and click[2] in (0, 2, 4)]))
    # The trap is set: no error at all on those clicks, with the wrist most of a half turn wrong. The fit
    # says that the clicks have a second answer, which is the true one.
    assert first["fits"]["left"] == {
        **fit_entry(
            clicks=3,
            frames=1,
            rms_px=first["fits"]["left"]["rms_px"],
            ambiguous=True,
            # One frame of the five a pass needs: the sentence counts the four to come.
            review=turned_frames(4),
            sigma_mm=first["fits"]["left"]["fingertip_sigma_mm"],
            turn_deg=0.0,
            held_out_px=None,
        ),
        # One frame differs from nothing and leaves no other to predict it from.
        "view_distance_ratio": 1.0,
        "held_out_frame": None,
    }
    # Three clicks on one frame hold the fingertips to no better than a centimeter, which the fit says too.
    assert first["fits"]["left"]["fingertip_sigma_mm"] > 8.0
    assert first["fits"]["left"]["rms_px"] < 0.1
    assert wrist.rotation_apart_deg(offset_of(first, "left"), TRAP["left"]) > 120.0
    assert first["install"]["allowed"] is False

    second = session.fit(page_clicks(clicks))
    assert second["fits"]["left"]["clicks"] == len(clicks) >= 30 and second["fits"]["left"]["frames"] == 8
    assert wrist.rotation_apart_deg(offset_of(second, "left"), TRAP["left"]) < 3.0
    assert wrist.translation_apart_m(offset_of(second, "left"), TRAP["left"]) < 0.01
    assert second["fits"]["left"]["rms_px"] < 6.0


def test_installed_offsets_for_a_controller_strapped_on_the_other_way_round_are_left_once_clicks_show_it(
    tmp_path,
):
    samples = wrist.make_take(60).samples(n_samples=8, start_offsets=TRUTH)
    clicks = wrist.true_clicks(samples)
    # The left controller was turned half way round since the offsets were installed; the right was not.
    installed = {"left": turned(TRUTH["left"], (180.0, 0.0, 0.0)), "right": near_truth()["right"]}
    session = memory_session(samples, tmp_path, start="installed", offsets=installed)
    summary = session.fit(page_clicks(clicks))
    for side in SIDES:
        assert wrist.rotation_apart_deg(offset_of(summary, side), TRUTH[side]) < 1.0
        assert wrist.translation_apart_m(offset_of(summary, side), TRUTH[side]) < 0.003
        assert summary["fits"][side]["rms_px"] < 1.0


def test_a_click_placed_again_elsewhere_weighs_as_a_new_one_in_the_next_fit(recorded, station, monkeypatch):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    first = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    session.fit(first)
    corrected = [dict(click) for click in first]
    corrected[3]["u"] += 15.0
    session.fit(corrected)
    # Every click but the corrected one was given to the last fit as it is now.
    assert fits.last("left")["earlier"] == fits.last("right")["earlier"] == keys_of(first) - {(0, "left", 3)}
    assert fits.last("left")["clicks"][3] == (0, "left", 3, 28.0, 23.0)
    # Sent once more unchanged, the corrected click has been used like the rest.
    session.fit(corrected)
    assert fits.last("left")["earlier"] == keys_of(first)


def test_clicks_placed_after_the_pages_list_was_emptied_are_new_even_on_a_fingertip_clicked_before(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    session.fit(some_clicks("left", PINNING))
    # A reopened tool starts with no clicks. One of the new ones lands on a fingertip of the first frame
    # again, somewhere else: it is not the click the earlier fit was given.
    fresh = some_clicks("left", 5, sample=6) + [{"sample": 0, "side": "left", "finger": 0, "u": 42.0, "v": 52.0}]
    session.fit(fresh)
    assert fits.last("left")["earlier"] == set() and len(fits.last("left")["clicks"]) == 6
    # The session now remembers these clicks and not the first list's.
    session.fit(fresh + some_clicks("left", 1, sample=1))
    assert fits.last("left")["earlier"] == keys_of(fresh)


def test_a_reset_goes_back_to_the_start_and_forgets_the_fits_and_their_clicks(recorded, station, monkeypatch):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    start = session.summary()
    session.fit(some_clicks("left", PINNING) + some_clicks("right", PINNING))
    assert session.summary() != start
    assert session.reset() == start == session.summary()
    session.fit(some_clicks("left", PINNING))
    # The hand that was settled is back where it started, and searched for like one never fitted.
    assert fits.starts("left") == [True, True] and fits.last("left")["earlier"] == set()
    assert fits.last("left")["start"] == NOMINAL["left"] and start["offsets"] == NOMINAL_SHOWN


def test_fit_reset_and_install_are_refused_while_a_fit_is_running_and_allowed_after_it(
    recorded, station, monkeypatch
):
    session = _build(recorded, station)
    during: list[tuple[int, str]] = []
    answer = FakeFits()

    def fitting(*arguments, **options):
        # What a second request finds while this fit is in the solver.
        during.append(refusal_of(lambda: session.fit(some_clicks("left", 3))))
        during.append(refusal_of(session.reset))
        during.append(refusal_of(lambda: session.install("alex", station)))
        during.append(refusal_of(lambda: session.turn("right", "roll")))
        return answer(*arguments, **options)

    monkeypatch.setattr(glove_offset_session, "optimize", fitting)
    session.fit(some_clicks("left", 5) + some_clicks("right", 5))
    busy = (409, "a fit or an install of this session is still running; try again in a moment")
    assert during == [busy] * 8 and not (station / WRIST_OFFSETS).exists()
    monkeypatch.setattr(glove_offset_session, "optimize", answer)
    assert session.fit(some_clicks("left", 5) + some_clicks("right", 5))["fits"]["left"]["clicks"] == 5
    # A fit that breaks lets go of the session too.
    monkeypatch.setattr(glove_offset_session, "optimize", lambda *arguments, **options: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        session.fit(some_clicks("left", 5))
    assert session.reset()["fits"] == {"left": None, "right": None}


NOT_TURNED_FITTED = "This hand has been fitted. Reset to turn it by hand."
NOT_TURNED_INSTALLED = (
    "This hand starts from the offsets installed on this station, which are not turned by hand. Fit it to move it."
)


def test_a_hand_drawn_the_wrong_way_round_is_turned_a_quarter_turn_in_place_before_it_is_fitted(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    start, drawn = session.summary(), session.sample(4)["overlay"]
    rolled = session.turn("left", "roll")
    assert np.isclose(wrist.rotation_apart_deg(offset_of(rolled, "left"), offset_of(start, "left")), 90.0)
    assert offset_of(rolled, "left").trans_m == (0.0, 0.0, 0.0) and offset_of(rolled, "right") == offset_of(
        start, "right"
    )
    assert rolled == {**start, "offsets": rolled["offsets"]} == session.summary()
    # The hand is drawn where the turn put it: its wrist where it was, its fingertips elsewhere.
    after = session.sample(4)["overlay"]
    assert after["left"]["joints_px"][0] == drawn["left"]["joints_px"][0]
    assert not np.allclose(after["left"]["tips_px"], drawn["left"]["tips_px"], atol=1.0)
    assert after["right"] == drawn["right"]
    # A swing tips the fingers over, and the two kinds add up.
    swung = session.turn("left", "swing")
    turned_twice = wrist_in_controller(offset_of(start, "left")) @ euler_pose(0, 0, 90) @ euler_pose(90, 0, 0)
    assert np.allclose(wrist_in_controller(offset_of(swung, "left")), turned_twice)

    # A fit starts from where the operator put the hand, and searches every way round as before.
    session.fit(some_clicks("left", PINNING))
    assert fits.last("left")["start"] == offset_of(swung, "left") and fits.last("left")["multi_start"] is True
    # Fitted, the hand is where clicks put it, and is not turned by hand; the other still may be.
    assert session.summary()["turnable"] == ["right"]
    assert refusal_of(lambda: session.turn("left", "roll")) == (409, NOT_TURNED_FITTED)
    assert session.turn("right", "swing")["turnable"] == ["right"]
    # A reset goes back to the start as the operator turned it, where both hands may be turned again.
    reset = session.reset()
    assert reset["turnable"] == ["left", "right"] and reset["fits"] == {"left": None, "right": None}
    assert offset_of(reset, "left") == offset_of(swung, "left") != offset_of(start, "left")
    assert np.isclose(wrist.rotation_apart_deg(offset_of(reset, "right"), offset_of(start, "right")), 90.0)


def test_a_hand_that_starts_from_installed_offsets_is_not_turned_by_hand(recorded, station):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    start = session.summary()
    assert start["turnable"] == [] and start["turns"] == ["roll", "swing"]
    for side in SIDES:
        assert refusal_of(lambda: session.turn(side, "roll")) == (409, NOT_TURNED_INSTALLED)
    assert session.summary() == start


@pytest.mark.parametrize(
    ("side", "about", "reason"),
    [
        ("both", "roll", "side must be left or right"),
        (None, "roll", "side must be left or right"),
        (["left"], "roll", "side must be left or right"),
        ("left", "flip", "about must be one of: roll, swing"),
        ("left", None, "about must be one of: roll, swing"),
        ("left", {"roll": 1}, "about must be one of: roll, swing"),
    ],
)
def test_a_turn_of_no_hand_or_of_no_kind_is_refused_as_malformed(recorded, station, side, about, reason):
    session = _build(recorded, station)
    start = session.summary()
    assert refusal_of(lambda: session.turn(side, about)) == (400, reason)
    assert session.summary() == start


def test_installing_writes_the_offsets_file_archives_it_and_stamps_the_ledger(recorded, station, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    assert refusal_of(lambda: session.install("alex", station)) == (409, "Fit both hands first")
    session.fit(some_clicks("left", 5))
    assert refusal_of(lambda: session.install("alex", station)) == (409, "Fit the right hand first")
    assert not (station / WRIST_OFFSETS).exists() and not (station / LEDGER_NAME).exists()
    # Twenty-one clicks on each hand span the first five sampled frames.
    fitted = session.fit(some_clicks("left", PINNING) + some_clicks("right", PINNING))
    assert fitted["install"] == {"allowed": True, "reason": None}
    summary = session.install("  alex  ", station)
    assert summary == {**fitted, "installed": True} == session.summary()
    record = json.loads((station / WRIST_OFFSETS).read_text())
    assert sorted(record) == sorted(KEYS_OF_THE_SAVED_FILE) and record["n_samples"] == PINNED_FRAMES
    read_back = offsets_from_record(record)
    for side in SIDES:
        assert np.allclose(wrist_in_controller(read_back[side]), wrist_in_controller(offset_of(summary, side)))
        assert record[side]["rot_about_origin_deg"] == summary["offsets"][side]["rot_deg"]
    archived = list((station / HISTORY_DIR).glob(f"*/*_{WRIST_OFFSETS}"))
    assert len(archived) == 1 and json.loads(archived[0].read_text()) == record
    entry = json.loads((station / LEDGER_NAME).read_text())["wrist"]
    assert entry["operator"] == "alex" and entry["files"] == [WRIST_OFFSETS]
    assert entry["at"].startswith(entry["date"]) and archived[0].parent.name == entry["date"]
    # The file states what made it, the rule its install was held to and what each hand's fit rested on, and
    # from when it is the station's. The operator is in the ledger, not in the file.
    stated = record["provenance"]
    assert record["schema_version"] == 1 and stated["producer"]["tool"] == "wrist_offset_fit"
    assert stated["grade"] is None
    assert stated["install_rule"] == (
        "Wrist offsets install once each fitted hand has 8+ clicks on 5+ frames showing it turned 15+ degrees "
        "apart (RMS), one answer only, no stop at the translation limit, fingertips held within 3 mm (1 sigma), "
        "and left-out frames predicted and its clicks matched within 1% of the picture's longer side."
    )
    # Whole: the file keeps a rule's first 300 characters and no more.
    assert stated["install_rule"] == glove_offset_session.INSTALL_RULE and len(stated["install_rule"]) <= 300
    for side in SIDES:
        assert stated["evidence"][side] == {
            "rms_px": summary["fits"][side]["rms_px"],
            "clicks": PINNING,
            "frames": PINNED_FRAMES,
            "at_translation_limit": False,
            # What the new requirements were held against, beside the counts.
            "fingertip_sigma_mm": 2.0,
            "view_turn_deg": 40.0,
            "held_out_px": 3.0,
        }
    assert stated["validity"] == {"valid_from": entry["at"], "supersedes": None}
    assert "alex" not in json.dumps(record)


def test_the_installed_file_states_its_errors_to_a_hundredth_of_a_pixel(recorded, station, monkeypatch):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    # As a solver leaves them: an error with a long tail, and frames left out predicted to nearly nothing.
    fits.rms_px, fits.held_out_px = 2.123456789, 7.805826588933034e-10
    session.fit(some_clicks("left", PINNING))
    fits.rms_px, fits.held_out_px = 0.004999, 3.14159
    session.fit(some_clicks("right", PINNING))
    session.install("alex", station)
    evidence = json.loads((station / WRIST_OFFSETS).read_text())["provenance"]["evidence"]
    assert (evidence["left"]["rms_px"], evidence["left"]["held_out_px"]) == (2.12, 0.0)
    assert (evidence["right"]["rms_px"], evidence["right"]["held_out_px"]) == (0.0, 3.14)
    # A hand that kept the installed offset states nothing, as before.
    again = _build(recorded, station)
    again.fit(some_clicks("left", PINNING))
    again.install("alex", station)
    assert json.loads((station / WRIST_OFFSETS).read_text())["provenance"]["evidence"]["right"] is None


@pytest.mark.parametrize(
    ("per_frame", "needs"),
    [
        ([2, 2, 2, 1, 1], None),
        ([5, 5, 5, 5, 5], None),
        # Three clicks are matched exactly by several offsets, and one frame shows one pose.
        ([3], "Click {hand} on 4 more frames."),
        ([5, 5, 5], "Click {hand} on 2 more frames."),
        # Four frames of every fingertip were plenty for the rule this one replaced.
        ([5, 5, 5, 5], "Click {hand} on 1 more frame."),
        ([2, 2, 1, 1, 1], "Click 1 more fingertip of {hand}."),
        ([1, 1, 1, 1, 1], "Click 3 more fingertips of {hand}."),
    ],
)
def test_a_hand_passes_once_its_fit_rests_on_eight_clicks_over_five_frames(
    recorded, station, monkeypatch, per_frame, needs
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    summary = session.fit(spread_clicks("left", per_frame) + some_clicks("right", PINNING))
    # The word under the hand and the install go by the same rule: a fit that cannot be installed never passes.
    review = None if needs is None else needs.format(hand="this hand")
    assert summary["fits"]["left"] == fit_entry(
        clicks=sum(per_frame), frames=len(per_frame), review=review, held_out_frame=len(per_frame) - 1
    )
    reason = None if needs is None else needs.format(hand="the left hand")
    assert summary["install"] == {"allowed": needs is None, "reason": reason}
    if needs is None:
        assert session.install("alex", station)["installed"] is True
    else:
        assert refusal_of(lambda: session.install("alex", station)) == (409, reason)
        assert not (station / WRIST_OFFSETS).exists()


def test_each_requirement_of_a_pass_holds_the_hand_alone_with_its_own_sentence(recorded, station, monkeypatch):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    needs = session.summary()["pass_needs"]
    assert needs["held_out_px"] == 0.01 * max(VIDEO_WH)
    both = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    sound = {"at_limit": False, "ambiguous": False, "turn_deg": 40.0, "sigma_m": 0.002, "held_out_px": 3.0}
    sound["rms_px"] = 2.5

    def fitted_with(**unmet) -> dict:
        """Both hands fitted with every figure sound but the ones given."""
        for name, value in {**sound, **unmet}.items():
            setattr(fits, name, value)
        return session.fit(both)

    # Every requirement met: both hands pass and the offsets may be installed.
    passing = fitted_with()
    assert [passing["fits"][side]["grade"] for side in SIDES] == ["pass", "pass"]
    assert passing["install"] == {"allowed": True, "reason": None}
    # Each requirement at its limit still passes; a hair past it, alone, holds the hand with its own sentence.
    # The frame named is the one the page shows: the session's sample, counted from one.
    predicted = "Check the clicks on {hand}, starting with frame 5: the other frames put its fingertips elsewhere."
    cases = [
        (
            {"turn_deg": needs["view_turn_deg"]},
            {"turn_deg": 14.9},
            "Click {hand} on frames where it is turned differently.",
        ),
        (
            {"sigma_m": needs["fingertip_sigma_mm"] / 1000.0},
            {"sigma_m": 0.00306},
            "Click {hand} on more frames where it is held differently (turned, tilted, nearer, farther).",
        ),
        ({"held_out_px": needs["held_out_px"]}, {"held_out_px": needs["held_out_px"] + 0.01}, predicted),
        (
            {"rms_px": passing["review_above_rms_px"]},
            {"rms_px": passing["review_above_rms_px"] + 0.01},
            REVIEW_POOR.replace("this hand", "{hand}"),
        ),
    ]
    for at_limit, past, sentence in cases:
        assert fitted_with(**at_limit)["install"] == {"allowed": True, "reason": None}, at_limit
        held = fitted_with(**past)
        for side in SIDES:
            assert held["fits"][side]["grade"] == "review"
            assert held["fits"][side]["review"] == sentence.format(hand="this hand")
        # Beside Install each hand is named with the sentence that stands under it.
        reason = " ".join(sentence.format(hand=f"the {side} hand") for side in SIDES)
        assert held["install"] == {"allowed": False, "reason": reason}
        assert refusal_of(lambda: session.install("alex", station)) == (409, reason)
    assert not (station / WRIST_OFFSETS).exists()
    # The first requirement that is not met is the one named, in the order they are looked at.
    several = fitted_with(turn_deg=3.0, sigma_m=0.02, held_out_px=50.0, rms_px=50.0)
    assert several["fits"]["left"]["review"] == REVIEW_TURN
    assert fitted_with(sigma_m=0.02, held_out_px=50.0, rms_px=50.0)["fits"]["left"]["review"] == REVIEW_LOOSE
    assert fitted_with(held_out_px=50.0, rms_px=50.0)["fits"]["left"]["review"] == predicted.format(
        hand="this hand"
    )
    assert fitted_with()["install"] == {"allowed": True, "reason": None}
    assert session.install("alex", station)["installed"] is True


#: Every figure a pass is held to with every value that is no number, but for frames left out predicted
#: endlessly far off: that is how a fit says no frame could be left out, and has its own test.
NOT_NUMBERS = [
    (figure, value)
    for figure in ("rms_px", "sigma_m", "turn_deg", "held_out_px")
    for value in (float("nan"), float("inf"), -float("inf"))
    if (figure, value) != ("held_out_px", float("inf"))
]


@pytest.mark.parametrize(("figure", "value"), NOT_NUMBERS)
def test_a_fit_with_a_figure_that_is_not_a_number_is_held_and_not_installed(
    recorded, station, monkeypatch, figure, value
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    both = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    assert session.fit(both)["install"] == {"allowed": True, "reason": None}
    # Not a number exceeds no limit, and an endless turn is past the least one: neither says the hand is placed.
    setattr(fits, figure, value)
    held = session.fit(both)
    assert [held["fits"][side]["grade"] for side in SIDES] == ["review", "review"]
    assert [held["fits"][side]["review"] for side in SIDES] == [REVIEW_POOR, REVIEW_POOR]
    reason = " ".join(REVIEW_POOR.replace("this hand", f"the {side} hand") for side in SIDES)
    assert held["install"] == {"allowed": False, "reason": reason}
    assert refusal_of(lambda: session.install("alex", station)) == (409, reason)
    assert not (station / WRIST_OFFSETS).exists()


def test_a_held_hand_names_the_requirement_that_holds_it_for_the_page_to_show_its_figure(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    sound = {"at_limit": False, "ambiguous": False, "turn_deg": 40.0, "sigma_m": 0.002, "held_out_px": 3.0}
    sound["rms_px"] = 2.5

    def held_by(clicks: list[dict], **unmet) -> str | None:
        """What holds the left hand, fitted first on ``clicks`` with every figure sound but the ones given."""
        for name, value in {**sound, **unmet}.items():
            setattr(fits, name, value)
        session.reset()
        fit = session.fit(clicks)["fits"]["left"]
        assert (fit["held_by"] is None) == (fit["grade"] == "pass") == (fit["review"] is None)
        return fit["held_by"]

    enough = some_clicks("left", PINNING)
    assert held_by(enough) is None
    # The independent review's case: the fingertips held to the 3 mm a pass needs, the frames 14.7 degrees apart.
    assert held_by(enough, sigma_m=0.003, turn_deg=14.7) == "view_turn_deg"
    # Each requirement alone, by the name of the fit's figure it is held against.
    assert held_by(enough, at_limit=True) == "at_translation_limit"
    assert held_by(enough, ambiguous=True) == "ambiguous"
    assert held_by(some_clicks("left", 15)) == "frames"
    assert held_by([click for n in range(5) for click in some_clicks("left", 1, sample=n)]) == "clicks"
    assert held_by(enough, sigma_m=0.0031) == "fingertip_sigma_mm"
    assert held_by(enough, held_out_px=50.0) == "held_out_px"
    assert held_by(enough, rms_px=50.0) == "rms_px"
    # The first that is not met, in the order the sentences are said in.
    assert held_by(enough, at_limit=True, ambiguous=True, turn_deg=3.0) == "at_translation_limit"
    assert held_by(some_clicks("left", 15), ambiguous=True, turn_deg=3.0, sigma_m=0.02) == "ambiguous"
    assert held_by(enough, turn_deg=3.0, sigma_m=0.02, held_out_px=50.0, rms_px=50.0) == "view_turn_deg"
    assert held_by(enough, sigma_m=0.02, held_out_px=50.0, rms_px=50.0) == "fingertip_sigma_mm"
    assert held_by(enough, held_out_px=50.0, rms_px=50.0) == "held_out_px"
    # One fingertip a frame on frames that differ: the sentence changes, the requirement it is about does not.
    thin = [click for n in range(9) for click in some_clicks("left", 1, sample=n)]
    assert held_by(thin, sigma_m=0.02) == "fingertip_sigma_mm" and held_by(thin, ambiguous=True) == "ambiguous"
    # A figure that is not a number is no figure to show.
    assert held_by(enough, turn_deg=float("nan")) == "figures"
    assert set(session.summary()["fits"]["left"]) >= {"held_by", "rms_px", "frames", "clicks", "view_turn_deg"}


def test_a_fit_no_frame_could_be_left_out_of_is_held_in_the_words_of_one_that_does_not_match(
    recorded, station, monkeypatch
):
    def never_held_out(samples, clicks, side, start, **options):
        """The library's fit of a hand with every figure sound and no hold-out made."""
        mine = [click for click in clicks if click[1] == side]
        return FitResult(
            WristOffset(),
            rms_px=1.0,
            n_clicks=len(mine),
            n_frames=PINNED_FRAMES,
            fingertip_sigma_m=0.001,
            view_turn_deg=40.0,
            held_out_px=float("inf"),
        )

    monkeypatch.setattr(glove_offset_session, "optimize", never_held_out)
    session = _build(recorded, station)
    summary = session.fit(some_clicks("left", PINNING) + some_clicks("right", PINNING))
    # No figure a JSON reader would refuse: a hold-out that was not made is a null.
    assert summary["fits"]["left"]["held_out_px"] is None and summary["fits"]["left"]["held_out_frame"] is None
    assert summary == json.loads(json.dumps(summary, allow_nan=False))
    assert summary["fits"]["left"]["review"] == REVIEW_POOR
    # The doubt is the hold-out's, though it has no figure to show.
    assert summary["fits"]["left"]["held_by"] == "held_out_px"
    assert summary["install"]["allowed"] is False


def test_hands_that_need_different_things_are_each_named_with_what_they_need(recorded, station, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    # Six clicks on the left hand span two sampled frames, four on the right one of those.
    summary = session.fit(some_clicks("left", 6) + some_clicks("right", 4))
    reason = "Click the left hand on 3 more frames. Click the right hand on 4 more frames."
    assert summary["install"] == {"allowed": False, "reason": reason}
    assert summary["fits"]["left"]["review"] == more_frames(3)
    assert summary["fits"]["right"]["review"] == more_frames(4)


def test_frames_where_the_glove_gave_no_pose_do_not_count_towards_a_hands_fit(recorded, station, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    # The left glove gave no pose in the first sampled frame, so a click on that hand there fits nothing.
    lost = dataclasses.replace(session._samples[0], hand_valid={"left": False, "right": True})
    session._samples = (lost, *session._samples[1:])
    summary = session.fit(some_clicks("left", PINNING) + some_clicks("right", PINNING))
    assert summary["fits"]["left"]["frames"] == 4 and summary["fits"]["right"]["frames"] == PINNED_FRAMES
    assert summary["install"] == {"allowed": False, "reason": more_frames(1, "the left hand")}


def test_a_hand_refitted_on_too_little_holds_the_install_on_a_station_with_offsets_too(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    assert session.summary()["install"] == NOTHING_FITTED
    reason = more_frames(4, "the left hand")
    assert session.fit(some_clicks("left", 3))["install"] == {"allowed": False, "reason": reason}
    assert refusal_of(lambda: session.install("alex", station)) == (409, reason)
    # Back at the installed offsets nothing is in doubt, and nothing is fitted either.
    assert session.reset()["install"] == NOTHING_FITTED
    # One hand fitted on enough and the other still as installed: that may be installed.
    assert session.fit(some_clicks("left", PINNING))["install"] == {"allowed": True, "reason": None}
    assert session.install("alex", station)["installed"] is True


def test_the_frames_a_fit_rests_on_are_the_ones_the_fit_says_its_clicks_were_on(recorded, station, monkeypatch):
    def one_frame_used(samples, clicks, side, start, **options):
        """The library's fit having left out the clicks of all frames but one."""
        mine = [click for click in clicks if click[1] == side]
        return FitResult(WristOffset(), rms_px=1.0, n_clicks=len(mine), n_frames=1) if len(mine) >= 3 else None

    monkeypatch.setattr(glove_offset_session, "optimize", one_frame_used)
    session = _build(recorded, station)
    summary = session.fit(some_clicks("left", PINNING) + some_clicks("right", PINNING))
    # Twenty-one clicks sent over five frames, and the fit used one frame's: that is what a pass is held to.
    assert summary["fits"]["left"]["frames"] == 1 and summary["fits"]["left"]["review"] == more_frames(4)
    reason = f"{more_frames(4, 'the left hand')} {more_frames(4, 'the right hand')}"
    assert summary["install"] == {"allowed": False, "reason": reason}


def test_a_fit_the_translation_limit_stopped_is_shown_and_is_not_installed(recorded, station, monkeypatch):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    session.fit(some_clicks("right", PINNING))
    fits.at_limit = True
    summary = session.fit(some_clicks("left", PINNING))
    assert summary["fits"]["left"] == fit_entry(
        clicks=PINNING, frames=PINNED_FRAMES, at_limit=True, review=REVIEW_AT_LIMIT
    )
    assert summary["fits"]["right"]["at_translation_limit"] is False
    reason = (
        "The fit of the left hand stopped at the furthest offset this tool fits: strap the controller nearer the "
        "wrist and record again."
    )
    assert summary["install"] == {"allowed": False, "reason": reason}
    assert refusal_of(lambda: session.install("alex", station)) == (409, reason)
    fits.at_limit = False
    assert session.fit(some_clicks("left", PINNING))["install"] == {"allowed": True, "reason": None}


def test_a_fit_whose_clicks_have_a_second_answer_says_so_is_not_installed_and_is_searched_for_again(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    session.fit(some_clicks("right", PINNING))
    fits.ambiguous = True
    summary = session.fit(some_clicks("left", PINNING))
    # Enough clicks over enough frames, and still not to be believed: the frames can all show one pose.
    assert summary["fits"]["left"] == fit_entry(
        clicks=PINNING, frames=PINNED_FRAMES, ambiguous=True, review=REVIEW_AMBIGUOUS
    )
    assert summary["fits"]["right"]["ambiguous"] is False
    reason = (
        "Click the left hand on frames where it is turned differently: these clicks fit it turned another way "
        "as well."
    )
    assert summary["install"] == {"allowed": False, "reason": reason}
    assert refusal_of(lambda: session.install("alex", station)) == (409, reason)
    assert not (station / WRIST_OFFSETS).exists()
    # What a second answer is held against is what careful clicks are off by: 0.4 percent of the picture's
    # longer side, well under the 1 percent above which a fit is to be reviewed.
    assert fits.last("left")["click_error_px"] == 0.004 * max(VIDEO_WH) < summary["review_above_rms_px"]
    # The search did not settle the hand, so the next fit searches again; the right hand's did.
    fits.ambiguous = False
    cleared = session.fit(some_clicks("left", PINNING) + some_clicks("right", PINNING))
    # Each fit asks for both hands: the left was declined once for want of clicks, then searched for twice.
    # The right hand's clicks weigh as earlier ones now, so its one start is followed by a search.
    assert fits.starts("left") == [True, True, True] and fits.starts("right") == [True, False, False, True]
    assert cleared["fits"]["left"] == fit_entry(clicks=PINNING, frames=PINNED_FRAMES)
    assert cleared["install"] == {"allowed": True, "reason": None}
    assert session.fit(some_clicks("left", PINNING))["install"]["allowed"] is True
    assert fits.starts("left") == [True, True, True, False]


@pytest.mark.parametrize(("clicks", "frames", "count"), [(5, 1, 4), (15, 3, 2), (20, 4, 1)])
def test_a_second_answer_over_too_few_frames_is_said_with_the_frames_still_to_click(
    recorded, station, monkeypatch, clicks, frames, count
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    session.fit(some_clicks("right", PINNING))
    fits.ambiguous = True
    summary = session.fit(some_clicks("left", clicks))
    fit = summary["fits"]["left"]
    # Still held by the second answer, which is looked at before the counts; the sentence carries the count
    # too, one frame or several, so that it does not hide that more frames are needed anyway.
    assert (fit["frames"], fit["grade"], fit["held_by"]) == (frames, "review", "ambiguous")
    assert fit["review"] == turned_frames(count)
    assert ("1 more frame " in fit["review"]) == (count == 1)
    # Beside Install the same sentence names the hand.
    reason = turned_frames(count, "the left hand")
    assert summary["install"] == {"allowed": False, "reason": reason}
    assert refusal_of(lambda: session.install("alex", station)) == (409, reason)
    assert not (station / WRIST_OFFSETS).exists()
    # The same frames without a second answer: the plain count, held by the frames.
    fits.ambiguous = False
    session.reset()
    plain = session.fit(some_clicks("left", clicks))["fits"]["left"]
    assert (plain["review"], plain["held_by"]) == (more_frames(count), "frames")


def test_a_second_answer_over_few_frames_with_one_fingertip_a_frame_still_asks_for_fingertips(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    session.fit(some_clicks("right", PINNING))
    # Three frames that differ enough, a fingertip on each: more frames like these would not hold the hand.
    fits.ambiguous, fits.turn_deg = True, 40.0
    thin = [click for n in range(3) for click in some_clicks("left", 1, sample=n)]
    fit = session.fit(thin)["fits"]["left"]
    assert (fit["frames"], fit["review"], fit["held_by"]) == (3, REVIEW_THIN, "ambiguous")


def test_clicks_on_one_frame_are_said_to_fit_the_hand_another_way_and_clicks_over_the_take_are_not(
    recorded, station
):
    session = _build(recorded, station)
    frames = [session.sample(index)["frame_index"] for index in range(10)]
    clicks = true_clicks(frames)
    for sample, side in ((2, "left"), (0, "right")):
        session.reset()
        one_frame = session.fit([click for click in clicks if click["sample"] == sample])
        fit = one_frame["fits"][side]
        # Nothing wrong with the error: it is what makes this the fit to distrust.
        assert fit["rms_px"] < 1.0 and fit["ambiguous"] is True
        # One frame: the second answer is said with the four frames still to click.
        assert (fit["grade"], fit["review"], fit["held_by"]) == ("review", turned_frames(4), "ambiguous")
        assert one_frame["install"]["allowed"] is False
        assert turned_frames(4, f"the {side} hand") in one_frame["install"]["reason"]
    # Clicks on another single frame have no second answer within what clicks are off by. They are still one
    # frame's clicks: the count of clicks and frames holds the install, in its own words.
    session.reset()
    elsewhere = session.fit([click for click in clicks if click["sample"] == 7])
    for side in SIDES:
        alone = elsewhere["fits"][side]
        assert alone["ambiguous"] is False and alone["review"] == more_frames(4)
        # One frame leaves no other to predict it from.
        assert alone["held_out_px"] is None and alone["held_out_frame"] is None
    reason = f"{more_frames(4, 'the left hand')} {more_frames(4, 'the right hand')}"
    assert elsewhere["install"] == {"allowed": False, "reason": reason}
    whole_take = session.fit(clicks)
    for side in SIDES:
        assert whole_take["fits"][side]["ambiguous"] is False and whole_take["fits"][side]["grade"] == "pass"
        assert wrist.rotation_apart_deg(offset_of(whole_take, side), TRUTH[side]) < 1.0
    assert whole_take["install"] == {"allowed": True, "reason": None}


def test_a_fit_whose_clicks_do_not_pin_the_hand_down_is_shown_for_review_and_is_not_installed(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    assert session.summary()["install_within_fingertip_mm"] == 3.0
    session.fit(some_clicks("right", PINNING))
    # Enough clicks on enough frames, an error to be pleased with, and fingertips free to lie 2 cm away.
    fits.sigma_m = 0.0212
    summary = session.fit(some_clicks("left", PINNING))
    assert summary["fits"]["left"] == fit_entry(
        clicks=PINNING, frames=PINNED_FRAMES, review=REVIEW_LOOSE, sigma_mm=21.2
    )
    assert summary["fits"]["right"] == fit_entry(clicks=PINNING, frames=PINNED_FRAMES)
    reason = "Click the left hand on more frames where it is held differently (turned, tilted, nearer, farther)."
    assert summary["install"] == {"allowed": False, "reason": reason}
    assert refusal_of(lambda: session.install("alex", station)) == (409, reason)
    assert not (station / WRIST_OFFSETS).exists()
    # At the bar a fit is still installed; a hair over it is not.
    for sigma_m, allowed in ((0.003, True), (0.00306, False)):
        fits.sigma_m = sigma_m
        assert session.fit(some_clicks("left", PINNING))["install"]["allowed"] is allowed
    # Clicks that leave a direction free have no figure worth reading: the page says so in place of one.
    fits.sigma_m = 1.0
    free = session.fit(some_clicks("left", PINNING))["fits"]["left"]
    assert free["review"] == REVIEW_LOOSE and free["fingertip_sigma_mm"] == 1000.0
    # Too few frames is said first: it is the simpler thing to put right.
    assert session.fit(some_clicks("left", 5))["fits"]["left"]["review"] == more_frames(4)
    fits.sigma_m = 0.002
    assert session.fit(some_clicks("left", PINNING))["install"] == {"allowed": True, "reason": None}
    assert session.install("alex", station)["installed"] is True


def test_frames_turned_enough_with_one_fingertip_each_are_asked_for_more_fingertips_not_more_frames(
    recorded, station, monkeypatch, tmp_path
):
    # The independent review's case: frames far apart in how they show the hand, one fingertip clicked on each.
    samples = wrist.worn_take().samples(n_samples=40)
    frames = [int(round(index)) for index in np.linspace(2, 37, 8)]
    every = [click for click in wrist.true_clicks(samples, noise_px=2.0, seed=0) if click[0] in frames]

    def a_frame(count: int) -> list[dict]:
        """The left hand's clicks on those frames, ``count`` fingertips on each, another finger first each time."""
        kept = [click for click in every if (click[2] - frames.index(click[0])) % 5 < count]
        return page_clicks([click for click in kept if click[1] == "left"])

    real = memory_session(samples, tmp_path)
    one = real.fit(a_frame(1))
    fit = one["fits"]["left"]
    # Both counts are met and the frames differ far more than a pass needs: the clicks just do not hold the hand.
    assert (fit["frames"], fit["clicks"]) == (8, 8) and fit["view_turn_deg"] > 60.0
    assert fit["fingertip_sigma_mm"] > 3.0 and fit["ambiguous"] is False
    assert (fit["grade"], fit["review"]) == ("review", REVIEW_THIN)
    assert one["install"]["reason"] == "Fit the right hand first"
    # What the sentence asks for clears the hand: a second fingertip on the same frames.
    assert real.fit(a_frame(2))["fits"]["left"]["grade"] == "pass"

    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    # A fingertip on each of nine frames, and then two on each: under two a frame and exactly two.
    thin = [click for n in range(9) for click in some_clicks("left", 1, sample=n)]
    full = [click for n in range(9) for click in some_clicks("left", 2, sample=n)]
    named = "Click more fingertips of the left hand on the frames already clicked."

    def left_fitted(clicks: list[dict], **figures) -> dict:
        """A session begun again: the right hand fitted soundly, then the left on ``clicks`` with ``figures``.
        Begun again because a search from every way round, a hand's first fit, is what finds a second answer."""
        fits.sigma_m, fits.ambiguous, fits.turn_deg = 0.002, False, 40.0
        session.reset()
        session.fit(some_clicks("right", PINNING))
        for name, value in figures.items():
            setattr(fits, name, value)
        return session.fit(clicks)

    for unmet, other in (({"sigma_m": 0.02}, REVIEW_LOOSE), ({"ambiguous": True}, REVIEW_AMBIGUOUS)):
        held = left_fitted(thin, **unmet)
        assert held["fits"]["left"]["review"] == REVIEW_THIN, unmet
        assert held["install"] == {"allowed": False, "reason": named}
        assert refusal_of(lambda: session.install("alex", station)) == (409, named)
        # At the least turn a pass needs the frames differ enough, and the same is said.
        assert left_fitted(thin, turn_deg=15.0, **unmet)["fits"]["left"]["review"] == REVIEW_THIN, unmet
        # Two fingertips a frame already: more of them is not what is missing, and other frames are asked for.
        assert left_fitted(full, **unmet)["fits"]["left"]["review"] == other, unmet
    # Frames that do not differ enough are asked for whatever the clicks on them: a second answer says so first.
    assert left_fitted(thin, turn_deg=14.9, ambiguous=True)["fits"]["left"]["review"] == REVIEW_AMBIGUOUS
    assert left_fitted(thin, turn_deg=14.9, sigma_m=0.02)["fits"]["left"]["review"] == REVIEW_TURN
    assert not (station / WRIST_OFFSETS).exists()


def fingertips_off_mm(summary: dict, side: str) -> float:
    """How far the fitted offset puts an open hand's fingertips from where the true one does, on average."""
    tips = wrist_offset._OPEN_HAND_TIPS_M
    fitted, true = (wrist_in_controller(offset) for offset in (offset_of(summary, side), TRUTH[side]))
    moved = (tips @ fitted[:3, :3].T + fitted[:3, 3]) - (tips @ true[:3, :3].T + true[:3, 3])
    return float(1000.0 * np.linalg.norm(moved, axis=1).mean())


def passed_before(fit: dict) -> bool:
    """Whether a hand's fit met the rule this one replaced: 8 clicks over 3 frames, no stop at the limit, no
    second answer, fingertips held to 8 mm."""
    counted = fit["clicks"] >= 8 and fit["frames"] >= 3
    return (
        counted and not fit["at_translation_limit"] and not fit["ambiguous"] and fit["fingertip_sigma_mm"] <= 8.0
    )


def test_a_take_of_one_pose_that_used_to_pass_centimeters_off_is_held_by_how_little_its_frames_differ(tmp_path):
    # The independent review's case: a hand held one way through the take, wandering 3 degrees, clicks 3 px off.
    samples = wrist.worn_take(poses=wrist.WORN_POSES[:1], wander_deg=3.0).samples(n_samples=40)
    frames = (0, 10, 20, 30, 39)
    clicks = [click for click in wrist.true_clicks(samples, noise_px=3.0, seed=4) if click[0] in frames]
    session = memory_session(samples, tmp_path, offsets=dict(TRUTH))
    summary = session.fit(page_clicks([click for click in clicks if click[1] == "left"]))
    fit = summary["fits"]["left"]
    # Twenty-five clicks on five frames, matched to 5 px, and the fingertips more than a centimeter off.
    assert (fit["clicks"], fit["frames"]) == (25, 5) and fit["rms_px"] < 5.0
    assert fingertips_off_mm(summary, "left") > 10.0
    assert passed_before(fit)
    # The frames left out are frames of the same pose: the fit predicts them as well as it matches its own, so
    # the hold-out does not see this. What does is that the frames show the hand turned 4 degrees apart.
    assert fit["held_out_px"] < 7.0 < summary["pass_needs"]["held_out_px"]
    assert fit["view_turn_deg"] < 5.0 and fit["view_distance_ratio"] < 1.2
    assert (fit["grade"], fit["review"]) == ("review", REVIEW_TURN)
    assert summary["install"]["allowed"] is False
    # However many frames of that take are clicked: all forty leave it where it was.
    every = session.fit(page_clicks([click for click in wrist.true_clicks(samples, noise_px=3.0, seed=4)]))
    assert every["fits"]["left"]["frames"] == 40 and every["fits"]["left"]["review"] == REVIEW_TURN


def test_a_frame_of_misplaced_clicks_that_used_to_pass_is_caught_by_the_frames_left_out_and_named(tmp_path):
    samples = wrist.worn_take().samples(n_samples=40)
    frames = [int(round(index)) for index in np.linspace(0, 39, 14)]
    placed = [click for click in wrist.true_clicks(samples, noise_px=2.0, seed=0) if click[0] in frames]
    # Every click of one frame lands 60 px to the side, as on the wrong hand or a frame clicked in a hurry.
    astray = [(*click[:3], click[3] + 60.0, click[4]) if click[0] == 21 else click for click in placed]
    session = memory_session(samples, tmp_path, offsets=dict(TRUTH))
    summary = session.fit(page_clicks([click for click in astray if click[1] == "left"]))
    fit = summary["fits"]["left"]
    # Enough frames, turned differently enough, and held firmly: all that a model of the clicks' error can say.
    assert fit["frames"] == 14 and fit["view_turn_deg"] > 40.0 and fit["fingertip_sigma_mm"] <= 3.0
    assert passed_before(fit)
    # The fits that leave frames out do not predict them, whatever the clicks' error is taken to be.
    assert fit["held_out_px"] > summary["pass_needs"]["held_out_px"] == 12.8
    assert fit["held_out_frame"] == 21
    assert fit["review"] == (
        "Check the clicks on this hand, starting with frame 22: the other frames put its fingertips elsewhere."
    )
    assert summary["install"]["allowed"] is False
    # With that frame's clicks where the fingertips are, the same session passes.
    mended = session.fit(page_clicks([click for click in placed if click[1] == "left"]))
    assert mended["fits"]["left"]["grade"] == "pass" and mended["fits"]["left"]["held_out_px"] < 5.0
    assert fingertips_off_mm(mended, "left") < 3.0


def test_a_fit_request_with_the_frames_left_out_stays_quick_however_many_frames_are_clicked(tmp_path):
    samples = wrist.worn_take().samples(n_samples=40)
    clicks = page_clicks(wrist.true_clicks(samples, noise_px=2.0, seed=1))
    assert len(clicks) > 300
    session = memory_session(samples, tmp_path, offsets=dict(TRUTH))
    session.fit(clicks)
    started = time.perf_counter()
    summary = session.fit(clicks)
    took = time.perf_counter() - started
    assert [summary["fits"][side]["frames"] for side in SIDES] == [40, 40]
    # Both hands on all forty frames: a quarter of a second on a laptop, 0.16 s of it the frames left out,
    # which are left out twelve fits a hand however many are clicked. The bound allows for a busy machine.
    assert took < 5.0


def test_the_spread_of_the_fingertips_falls_as_clicks_are_added_on_more_frames(recorded, station):
    session = _build(recorded, station)
    frames = [session.sample(index)["frame_index"] for index in range(10)]
    clicks = true_clicks(frames)
    spreads = []
    for upto in (3, 5, 10):
        fitted = session.fit([click for click in clicks if click["sample"] < upto])
        spreads.append([fitted["fits"][side]["fingertip_sigma_mm"] for side in SIDES])
    # Each hand's figure falls with every frame added, which is what the operator watches it for.
    for side in range(len(SIDES)):
        assert spreads[0][side] > spreads[1][side] > spreads[2][side] > 0.0
    assert max(spreads[2]) < 8.0


def test_offsets_stay_installed_until_a_fit_moves_them_or_a_reset_takes_them_back(recorded, station, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    both = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    session.fit(both)
    assert session.install("alex", station)["installed"] is True
    # A fit request that fits neither hand leaves the installed offsets as they are.
    assert session.fit(some_clicks("left", 2))["installed"] is True
    assert session.fit(both)["installed"] is False
    assert session.install("alex", station)["installed"] is True
    assert session.reset()["installed"] is False


def test_installed_offsets_are_not_installed_again_before_a_hand_is_fitted(recorded, station, monkeypatch):
    install_wrist_offsets(station, near_truth())
    before = (station / WRIST_OFFSETS).read_bytes()
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    # The offsets are the station's file as it stands: installing them would write the same file again and
    # log a calibration nobody made. Said where the page reads why Install is held, and refused by the install.
    assert session.summary()["install"] == NOTHING_FITTED
    assert refusal_of(lambda: session.install("alex", station)) == (409, "Fit a hand first")
    assert (station / WRIST_OFFSETS).read_bytes() == before and not (station / LEDGER_NAME).exists()
    assert session.summary()["installed"] is False
    # A hand fitted on too little is held for what it needs, in its own sentence.
    reason = more_frames(4, "the left hand")
    assert session.fit(some_clicks("left", 3))["install"] == {"allowed": False, "reason": reason}
    # One hand fitted so that it passes is enough: the other is installed as the file had it.
    assert session.fit(some_clicks("left", PINNING))["install"] == {"allowed": True, "reason": None}
    summary = session.install("alex", station)
    assert summary["installed"] is True and summary["fits"]["right"] is None
    record = json.loads((station / WRIST_OFFSETS).read_text())
    assert (station / WRIST_OFFSETS).read_bytes() != before and (station / LEDGER_NAME).is_file()
    assert np.allclose(
        wrist_in_controller(offsets_from_record(record)["right"]), wrist_in_controller(near_truth()["right"])
    )
    # Taken back to the installed offsets, the session has fitted nothing again.
    assert session.reset()["install"] == NOTHING_FITTED


def test_a_session_that_starts_from_the_nominal_keeps_naming_the_hands_it_needs(recorded, station, monkeypatch):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    assert session.summary()["start"] == "nominal"
    assert session.summary()["install"] == {"allowed": False, "reason": "Fit both hands first"}
    assert session.fit(some_clicks("left", PINNING))["install"] == {
        "allowed": False,
        "reason": "Fit the right hand first",
    }


@pytest.mark.parametrize("operator", [None, "", "   ", "\t\n", 7, ["alex"]])
def test_installing_needs_an_operators_name(recorded, station, operator):
    install_wrist_offsets(station, near_truth())
    before = (station / WRIST_OFFSETS).read_text()
    session = _build(recorded, station)
    assert refusal_of(lambda: session.install(operator, station)) == (
        400,
        "Enter an operator name before installing",
    )
    assert (station / WRIST_OFFSETS).read_text() == before and not (station / LEDGER_NAME).exists()


@pytest.mark.parametrize("operator", ["al\x00ex", "al\x7fex", "\x1balex", "al\x9bex", "al\ud800ex", "\x00\x01"])
def test_a_name_the_ledger_would_not_keep_as_it_is_spelled_is_refused_and_nothing_is_installed(
    recorded, station, tmp_path, operator
):
    install_wrist_offsets(station, near_truth())
    before = (station / WRIST_OFFSETS).read_text()
    session = _build(recorded, station)
    # The recording controls let such a name through as it is, so the takes carry it as it is.
    assert normalize_operator(operator) == operator
    # The station store's one rule refuses it for every install, the headset tool's included.
    assert station_store.operator_name(operator) is None
    assert refusal_of(lambda: session.install(operator, station)) == (400, UNKEPT_OPERATOR)
    assert (station / WRIST_OFFSETS).read_text() == before and not (station / LEDGER_NAME).exists()
    assert session.summary()["installed"] is False
    # What the refusal is for: handed the name, the store records the install under another one.
    entry = station_store.install(tmp_path / "unguarded", WRIST_OFFSETS, {}, kind="wrist", operator=operator)
    assert entry["operator"] != operator


@pytest.mark.parametrize(
    ("typed", "stored"),
    [
        (" Alex  Kim ", "Alex_Kim"),
        ("a\tb", "a_b"),
        ("alex", "alex"),
        # A control character that is white space separates two words, as the takes have it.
        ("a\x1fb", "a_b"),
        ("late\nshift", "late_shift"),
        # Letters of any script and the marks that join them are kept as they are spelled.
        ("d\u00eda uno", "d\u00eda_uno"),
        ("op\u200cname", "op\u200cname"),
    ],
)
def test_the_ledger_names_the_operator_as_the_takes_and_the_headset_install_do(recorded, station, typed, stored):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    fit_a_hand(session)
    session.install(typed, station)
    entry = json.loads((station / LEDGER_NAME).read_text())["wrist"]
    # The station store's rule, which spells a name as the recording controls spell it on the takes.
    assert entry["operator"] == stored == normalize_operator(typed) == station_store.operator_name(typed)


@pytest.mark.parametrize("length", [81, 100, 128])
def test_a_name_as_long_as_the_takes_may_carry_is_recorded_whole_and_a_longer_one_is_refused(
    recorded, station, length
):
    install_wrist_offsets(station, near_truth())
    name = "x" * length
    session = _build(recorded, station)
    fit_a_hand(session)
    session.install(name, station)
    assert json.loads((station / LEDGER_NAME).read_text())["wrist"]["operator"] == name
    longer = "x" * (station_store.MAX_OPERATOR_LENGTH + 1)
    session = _build(recorded, station)
    assert refusal_of(lambda: session.install(longer, station)) == (400, UNKEPT_OPERATOR)


def test_offsets_are_not_installed_into_another_directory_than_the_session_was_built_from(
    recorded, station, tmp_path
):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    other = tmp_path / "another_directory"
    assert refusal_of(lambda: session.install("alex", other)) == (409, DIRECTORY_CHANGED)
    assert not other.exists() and session.summary()["installed"] is False
    # It is said where the page reads that a session is over, so the page offers to prepare the frames again.
    summary = session.summary()
    assert summary["stale"] == DIRECTORY_CHANGED
    assert summary["install"] == {"allowed": False, "reason": DIRECTORY_CHANGED}
    # A look that names no directory leaves the last one named standing, and a fit is refused like the install.
    assert session.stale_reason() == DIRECTORY_CHANGED
    assert refusal_of(lambda: session.fit(some_clicks("left", PINNING), other)) == (409, DIRECTORY_CHANGED)
    assert refusal_of(lambda: session.fit(some_clicks("left", PINNING))) == (409, DIRECTORY_CHANGED)
    # Back in the directory it was built from, the session is as good as it was.
    assert session.stale_reason(station) is None and session.summary()["stale"] is None
    assert fit_a_hand(session)["install"] == {"allowed": True, "reason": None}
    assert session.install("alex", station)["installed"] is True


def _replace_extrinsics(directory: Path) -> None:
    """A headset calibration installed again: the camera found a little elsewhere, with a lag of 80 ms."""
    moved = wrist.T_HEADSET_CAMERA.copy()
    moved[0, 3] += 0.05
    record = {**OPENXR, "T_headset_camera": moved.tolist(), "camera_latency_s": 0.08}
    (directory / HEAD_EXTRINSICS).write_text(json.dumps(record))


def _replace_intrinsics(directory: Path) -> None:
    record = json.loads((directory / HEAD_INTRINSICS).read_text())
    record["K"][0][0] += 25.0
    (directory / HEAD_INTRINSICS).write_text(json.dumps(record))


@pytest.mark.parametrize(
    "replace",
    [
        _replace_extrinsics,
        _replace_intrinsics,
        lambda directory: (directory / HEAD_EXTRINSICS).unlink(),
        lambda directory: (directory / HEAD_INTRINSICS).unlink(),
    ],
)
def test_a_session_is_not_fitted_or_installed_once_the_headset_calibration_it_was_built_from_is_replaced(
    recorded, station, monkeypatch, replace
):
    install_wrist_offsets(station, near_truth())
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    assert session.stale_reason() is None and session.summary()["stale"] is None
    kept = {name: (station / name).read_bytes() for name in (HEAD_INTRINSICS, HEAD_EXTRINSICS, WRIST_OFFSETS)}
    replace(station)
    # A summary answers from memory, so it still says what was last looked at.
    assert session.summary()["stale"] is None
    assert refusal_of(lambda: session.fit(some_clicks("left", PINNING))) == (409, HEADSET_CHANGED)
    assert refusal_of(lambda: session.install("alex", station)) == (409, HEADSET_CHANGED)
    assert fits.calls == [] and not (station / LEDGER_NAME).exists()
    assert (station / WRIST_OFFSETS).read_bytes() == kept[WRIST_OFFSETS]
    summary = session.summary()
    assert summary["stale"] == HEADSET_CHANGED and summary["fits"] == {"left": None, "right": None}
    # The page shows an install's reason beside its button, so the reason is there too.
    assert summary["install"] == {"allowed": False, "reason": HEADSET_CHANGED}
    # What it holds can still be looked at and taken back; only fitting and installing are over.
    assert session.sample(0)["frame_index"] == 0 and session.reset()["stale"] == HEADSET_CHANGED
    # The very files it was built from, put back, are what it was built from.
    for name in (HEAD_INTRINSICS, HEAD_EXTRINSICS):
        (station / name).write_bytes(kept[name])
    assert session.stale_reason() is None and session.summary()["install"] == NOTHING_FITTED
    fitted = session.fit(some_clicks("left", PINNING))
    assert fitted["stale"] is None and fitted["install"] == {"allowed": True, "reason": None}
    assert session.install("alex", station)["installed"] is True


def test_a_session_started_from_installed_offsets_is_over_once_other_offsets_are_installed_under_it(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    # Put back from the history, or installed by another tool: the hand this session does not fit again
    # would be installed as the replaced file had it.
    install_wrist_offsets(station, TRUTH)
    replaced = (station / WRIST_OFFSETS).read_bytes()
    assert refusal_of(lambda: session.fit(some_clicks("left", PINNING))) == (409, OFFSETS_CHANGED)
    assert refusal_of(lambda: session.install("alex", station)) == (409, OFFSETS_CHANGED)
    assert fits.calls == [] and (station / WRIST_OFFSETS).read_bytes() == replaced
    assert session.summary()["stale"] == OFFSETS_CHANGED


def test_a_wrist_offset_file_installed_meanwhile_is_noticed_by_a_session_that_started_from_the_nominal(
    recorded, station, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    both = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    # No wrist-offset file at all: the fit starts from the nominal mounting.
    session = _build(recorded, station)
    assert session.summary()["start"] == "nominal"
    assert session.fit(both)["install"] == {"allowed": True, "reason": None}
    # Another tool installs offsets while the operator labels: this install would replace them unasked.
    install_wrist_offsets(station, near_truth())
    theirs = (station / WRIST_OFFSETS).read_bytes()
    assert refusal_of(lambda: session.install("alex", station)) == (409, OFFSETS_CHANGED)
    assert refusal_of(lambda: session.fit(both)) == (409, OFFSETS_CHANGED)
    assert (station / WRIST_OFFSETS).read_bytes() == theirs and not (station / LEDGER_NAME).exists()
    assert session.summary()["install"] == {"allowed": False, "reason": OFFSETS_CHANGED}
    # A file still absent, as it was when the frames were prepared, holds nothing up.
    (station / WRIST_OFFSETS).unlink()
    assert session.stale_reason() is None
    assert session.install("alex", station)["installed"] is True
    # The session's own file is no change under it, and another's put in its place is one again.
    assert session.stale_reason() is None and session.install("alex", station)["installed"] is True
    install_wrist_offsets(station, near_truth())
    assert session.stale_reason() == OFFSETS_CHANGED


def test_a_file_a_nominal_start_could_not_build_on_is_replaced_while_it_is_the_file_the_operator_was_told_of(
    recorded, station, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    (station / WRIST_OFFSETS).write_text("not json")
    session = _build(recorded, station)
    assert session.summary()["start"] == "nominal" and len(session.summary()["warnings"]) == 1
    session.fit(some_clicks("left", PINNING) + some_clicks("right", PINNING))
    # Valid offsets put in since are not the file the warning was about.
    install_wrist_offsets(station, near_truth())
    assert refusal_of(lambda: session.install("alex", station)) == (409, OFFSETS_CHANGED)
    # Unchanged, the file is replaced as the warning said it would be.
    (station / WRIST_OFFSETS).write_text("not json")
    assert session.install("alex", station)["installed"] is True
    written = offsets_from_record(json.loads((station / WRIST_OFFSETS).read_text()))
    assert written["left"] == offset_of(session.summary(), "left")


def test_a_sessions_own_install_is_not_a_change_under_it_but_a_later_install_by_another_is(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    before = (station / WRIST_OFFSETS).read_bytes()
    assert session.fit(some_clicks("left", PINNING))["stale"] is None
    assert session.install("alex", station)["installed"] is True
    assert (station / WRIST_OFFSETS).read_bytes() != before and session.stale_reason() is None
    # One hand fitted again and installed, as the guide describes, and once more for good measure.
    assert session.fit(some_clicks("left", PINNING))["stale"] is None
    assert session.install("alex", station)["installed"] is True
    assert session.install("alex", station)["installed"] is True
    install_wrist_offsets(station, TRUTH)
    assert refusal_of(lambda: session.install("alex", station)) == (409, OFFSETS_CHANGED)


def failing_once_written(real, failure: Exception | None = None):
    """An install that replaces the file as ``real`` does and fails where the store writes its ledger, which
    stays as it was: new offsets under a ledger that does not know of them."""

    def unwritten(*arguments, **options):
        raise failure or OSError("the ledger could not be written")

    def install(*arguments, **options):
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(glove_offset_session.station_store, "_note", unwritten)
            return real(*arguments, **options)

    return install


@pytest.mark.parametrize("failure", [OSError("the ledger could not be written"), RuntimeError("the store broke")])
def test_offsets_that_went_in_before_the_install_failed_are_installed_and_the_refusal_says_so(
    recorded, station, monkeypatch, caplog, failure
):
    install_wrist_offsets(station, near_truth())
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    session = _build(recorded, station)
    before = (station / WRIST_OFFSETS).read_bytes()
    session.fit(some_clicks("left", PINNING))
    with monkeypatch.context() as patched:
        store = glove_offset_session.station_store
        patched.setattr(store, "install", failing_once_written(store.install, failure))
        with pytest.raises(InstalledUnlogged) as caught:
            session.install("alex", station)
    # The file holds the session's offsets, so they are installed, whatever the request came to: said as
    # that, with the cause in the log.
    assert (caught.value.status, caught.value.detail) == (
        503,
        "wrist_calibration_offsets.json is installed, but the calibration log was not updated",
    )
    assert str(failure) in str(caplog.records[-1].exc_info[1])
    written = (station / WRIST_OFFSETS).read_bytes()
    assert written != before and session.summary()["installed"] is True
    # The state the recovery is for: the station's offsets are the new ones, and the ledger has no word of it.
    installed = offsets_from_record(json.loads(written))["left"]
    assert np.allclose(installed.rot_deg, offset_of(session.summary(), "left").rot_deg)
    assert not (station / LEDGER_NAME).exists()
    # That file is the session's own doing: it goes on being fitted, and can be installed again.
    assert session.stale_reason() is None and session.summary()["stale"] is None
    # Installed again as it is, the file stays and the ledger is brought up to date.
    assert session.install("alex", station)["installed"] is True
    assert (station / WRIST_OFFSETS).read_bytes() == written
    assert json.loads((station / LEDGER_NAME).read_text())["wrist"]["files"] == [WRIST_OFFSETS]
    assert session.fit(some_clicks("left", PINNING))["stale"] is None
    assert session.install("alex", station)["installed"] is True
    assert (station / WRIST_OFFSETS).read_bytes() != written
    # A file somebody else replaces afterwards is still a change under it.
    install_wrist_offsets(station, TRUTH)
    assert refusal_of(lambda: session.install("alex", station)) == (409, OFFSETS_CHANGED)


def test_an_install_that_fails_before_it_wrote_anything_leaves_another_ones_change_to_be_found(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    fit_a_hand(session)

    def failing_unwritten(*arguments, **options):
        raise OSError("the directory could not be written")

    with monkeypatch.context() as patched:
        patched.setattr(glove_offset_session.station_store, "install", failing_unwritten)
        with pytest.raises(OSError):
            session.install("alex", station)
    # Nothing was replaced, so the session still holds the file as it read it.
    assert session.stale_reason() is None and session.summary()["installed"] is False
    install_wrist_offsets(station, TRUTH)
    assert refusal_of(lambda: session.install("alex", station)) == (409, OFFSETS_CHANGED)


def test_an_install_the_store_refuses_while_a_role_change_is_not_finished_says_the_stores_sentence(
    recorded, station
):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    fit_a_hand(session)
    before = (station / WRIST_OFFSETS).read_bytes()
    store = glove_offset_session.station_store
    # The note a change of the camera roles leaves while it is not whole: the store installs nothing over it.
    (station / store.ROLE_CHANGE_JOURNAL).write_text("{}")
    # Said as the headset tool's install says it, with what to do, and not as an install that broke.
    assert refusal_of(lambda: session.install("alex", station)) == (409, store.INSTALL_HELD)
    assert (station / WRIST_OFFSETS).read_bytes() == before and session.summary()["installed"] is False
    # Nothing was written, so nothing changed under the session: once the change is ended it installs.
    (station / store.ROLE_CHANGE_JOURNAL).unlink()
    assert session.install("alex", station)["installed"] is True
    assert (station / WRIST_OFFSETS).read_bytes() != before


def test_a_file_another_program_put_in_just_before_a_failed_install_stays_a_change_to_be_found(
    recorded, station, monkeypatch
):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    fit_a_hand(session)

    def replaced_by_another_then_failing(*arguments, **options):
        # Between the session's look at its sources and its own write: another program installs its offsets,
        # and this install then fails before it writes anything.
        install_wrist_offsets(station, TRUTH)
        raise OSError("the history directory could not be made")

    with monkeypatch.context() as patched:
        patched.setattr(glove_offset_session.station_store, "install", replaced_by_another_then_failing)
        with pytest.raises(OSError):
            session.install("alex", station)
    # The file is not the session's doing, so it is not taken for the session's own: a hand that was not
    # fitted again would otherwise be installed from the copy read when the frames were prepared.
    assert session.summary()["installed"] is False
    assert session.stale_reason() == OFFSETS_CHANGED
    assert refusal_of(lambda: session.install("alex", station)) == (409, OFFSETS_CHANGED)
    assert refusal_of(lambda: session.fit(some_clicks("left", PINNING))) == (409, OFFSETS_CHANGED)


def test_a_failed_install_that_left_no_readable_file_is_a_change_too(recorded, station, monkeypatch):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    fit_a_hand(session)

    def damaged_then_failing(*arguments, **options):
        (station / WRIST_OFFSETS).write_text("{half a file")
        raise OSError("the disk is full")

    with monkeypatch.context() as patched:
        patched.setattr(glove_offset_session.station_store, "install", damaged_then_failing)
        with pytest.raises(OSError):
            session.install("alex", station)
    assert session.stale_reason() == OFFSETS_CHANGED


def test_a_look_at_the_sources_waits_for_an_install_to_note_the_file_it_wrote(recorded, station, monkeypatch):
    install_wrist_offsets(station, near_truth())
    session = _build(recorded, station)
    fit_a_hand(session)
    real = glove_offset_session.station_store.install
    looks: list[str | None] = []
    look = threading.Thread(target=lambda: looks.append(session.stale_reason()))

    def installing(*arguments, **options):
        entry = real(*arguments, **options)
        # Another request reads the session now: the file is replaced and the session has not noted it yet.
        look.start()
        look.join(timeout=0.2)
        assert look.is_alive() and looks == []
        return entry

    monkeypatch.setattr(glove_offset_session.station_store, "install", installing)
    summary = session.install("alex", station)
    look.join(timeout=10.0)
    # Once the install is done, the look finds the session's own file and nothing changed under it.
    assert looks == [None] and summary["stale"] is None and session.summary()["stale"] is None


def test_a_session_is_over_once_its_take_is_gone_or_another_take_has_its_name(station, tmp_path, monkeypatch):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    install_wrist_offsets(station, near_truth())
    take = tmp_path / "session_b" / "episode_0"
    write_take(take, frames=30)
    session = build_session(take, take="session_b/episode_0", camera=CAMERA, calibration_dir=station, n_samples=10)
    assert session.stale_reason() is None
    shutil.rmtree(take)
    assert refusal_of(lambda: session.fit(some_clicks("left", PINNING))) == (409, TAKE_CHANGED)
    assert refusal_of(lambda: session.install("alex", station)) == (409, TAKE_CHANGED)
    # A take discarded and recorded again gets the same name and is not the take that was labelled.
    write_take(take, frames=31)
    assert session.stale_reason() == TAKE_CHANGED == session.summary()["stale"]
    shutil.rmtree(take)
    # Nor is the same take with its frame times damaged, or with no video of the head camera any more.
    write_take(take, frames=30)
    assert session.stale_reason() is None
    times = next((take / CAMERA / "capture_time" / "c").iterdir())
    whole = times.read_bytes()
    times.write_bytes(whole[:2])
    assert session.stale_reason() == TAKE_CHANGED
    times.write_bytes(whole)
    (take / f"{CAMERA}.mp4").unlink()
    assert session.stale_reason() == TAKE_CHANGED
    assert fits.calls == [] and not (station / LEDGER_NAME).exists()


def test_a_calibration_replaced_while_the_frames_are_being_prepared_refuses_the_session(
    recorded, station, monkeypatch
):
    real = glove_offset_session.build_samples

    def sampling(*arguments, **options):
        # Installed again after the session read it and before the take was decoded.
        _replace_extrinsics(station)
        return real(*arguments, **options)

    monkeypatch.setattr(glove_offset_session, "build_samples", sampling)
    assert refusal_of(lambda: _build(recorded, station)) == (409, HEADSET_CHANGED)
    monkeypatch.setattr(glove_offset_session, "build_samples", real)
    # Prepared again, the session is of the calibration as it now is.
    assert _build(recorded, station).summary()["camera_lag_ms"] == 80.0


def test_a_video_that_is_not_the_calibrated_picture_at_another_scale_is_refused_naming_both_sizes(
    recorded, station
):
    record = json.loads((station / HEAD_INTRINSICS).read_text())
    # The video is 320x200: a quarter of 1280x800, and a crop or a stretch of anything 1280x960.
    record["image_size_wh"] = [1280, 960]
    (station / HEAD_INTRINSICS).write_text(json.dumps(record))
    status, detail = refusal_of(lambda: _build(recorded, station))
    assert status == 409 and "1280x960" in detail and "320x200" in detail and str(station) not in detail
    # A pixel lost to rounding in the resize is still the same picture.
    record["image_size_wh"] = [1283, 800]
    (station / HEAD_INTRINSICS).write_text(json.dumps(record))
    assert _build(recorded, station).summary()["image_size_wh"] == [320, 200]


@pytest.mark.parametrize("name", [HEAD_INTRINSICS, HEAD_EXTRINSICS])
def test_a_head_camera_calibration_solved_for_another_camera_than_the_roles_is_refused(recorded, station, name):
    record = json.loads((station / name).read_text())
    (station / name).write_text(json.dumps({**record, "camera": "earlier_cam"}))
    status, detail = refusal_of(lambda: _build(recorded, station))
    assert status == 409 and name in detail and "earlier_cam" in detail and CAMERA in detail
    # A file that names this camera, like one that names none, is the role's own.
    (station / name).write_text(json.dumps({**record, "camera": CAMERA}))
    assert _build(recorded, station).summary()["samples"] == 10


def test_a_well_formed_click_list_becomes_the_librarys_clicks():
    raw = [
        {"sample": 3, "side": "left", "finger": 1, "u": 301.5, "v": 212.0},
        {"sample": 0, "side": "right", "finger": 4, "u": 7, "v": 0, "note": "ignored"},
        # A click may land a little outside the picture: the page's rounding, or a fingertip at the border.
        {"sample": 9, "side": "left", "finger": 0, "u": -320, "v": 400},
    ]
    clicks = parse_clicks(raw, 10, VIDEO_WH)
    assert clicks == [(3, "left", 1, 301.5, 212.0), (0, "right", 4, 7.0, 0.0), (9, "left", 0, -320.0, 400.0)]
    assert all(type(value) is float for click in clicks for value in click[3:])
    assert parse_clicks([], 10, VIDEO_WH) == []


def _click(**changes) -> dict:
    return {"sample": 0, "side": "left", "finger": 0, "u": 10.0, "v": 20.0, **changes}


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        (None, "clicks must be a list"),
        ({"0": _click()}, "clicks must be a list"),
        (["left"], "clicks[0] must be an object"),
        ([_click(), None], "clicks[1] must be an object"),
        ([_click(sample=10)], "clicks[0]: sample must be a whole number from 0 to 9"),
        ([_click(sample=-1)], "clicks[0]: sample must be a whole number from 0 to 9"),
        ([_click(sample=1.0)], "clicks[0]: sample must be a whole number from 0 to 9"),
        ([_click(sample=True)], "clicks[0]: sample must be a whole number from 0 to 9"),
        ([_click(sample="1")], "clicks[0]: sample must be a whole number from 0 to 9"),
        ([_click(side="both")], "clicks[0]: side must be left or right"),
        ([_click(side=0)], "clicks[0]: side must be left or right"),
        ([_click(side=["left"])], "clicks[0]: side must be left or right"),
        ([_click(finger=5)], "clicks[0]: finger must be a whole number from 0 to 4"),
        ([_click(finger="thumb")], "clicks[0]: finger must be a whole number from 0 to 4"),
        ([_click(finger=False)], "clicks[0]: finger must be a whole number from 0 to 4"),
        ([_click(u=None)], "clicks[0]: u and v must be a pixel in or near the picture"),
        ([_click(v="20")], "clicks[0]: u and v must be a pixel in or near the picture"),
        ([_click(u=True)], "clicks[0]: u and v must be a pixel in or near the picture"),
        ([_click(u=float("nan"))], "clicks[0]: u and v must be a pixel in or near the picture"),
        ([_click(v=float("inf"))], "clicks[0]: u and v must be a pixel in or near the picture"),
        ([_click(u=10**400)], "clicks[0]: u and v must be a pixel in or near the picture"),
        ([_click(u=641.0)], "clicks[0]: u and v must be a pixel in or near the picture"),
        ([_click(v=-200.5)], "clicks[0]: u and v must be a pixel in or near the picture"),
        ([_click(), _click(finger=1), _click(u=11.0)], "clicks[2] repeats an earlier click on the same fingertip"),
        ([_click()] * 101, "clicks may hold at most 100 entries, one per fingertip"),
    ],
)
def test_a_malformed_click_list_is_refused_with_what_is_wrong_with_it(raw, reason):
    assert refusal_of(lambda: parse_clicks(raw, 10, VIDEO_WH)) == (400, reason)


def test_a_malformed_click_list_is_refused_before_anything_is_fitted(recorded, station, monkeypatch):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    assert refusal_of(lambda: session.fit([_click(sample=10)]))[0] == 400
    assert refusal_of(lambda: session.fit(None)) == (400, "clicks must be a list")
    assert fits.calls == [] and session.summary()["fits"] == {"left": None, "right": None}


def test_the_number_of_frames_to_sample_is_a_whole_number_in_range_and_forty_when_not_given():
    assert (sample_count(None), sample_count(10), sample_count(80), sample_count(40)) == (40, 10, 80, 40)
    for raw in (9, 81, 0, -40, True, 12.0, "40", [40]):
        assert refusal_of(lambda: sample_count(raw)) == (400, "samples must be a whole number from 10 to 80")


# --- which tracking the station's files were made with, and the skeleton's joint order --------------------------


@pytest.mark.parametrize("stamp", [None, "lighthouse", ["openxr"]], ids=["unstamped", "another-source", "no-name"])
def test_a_camera_position_made_with_another_tracking_source_is_not_built_on(recorded, tmp_path, stamp):
    install_headset_calibration(tmp_path, pose_source=stamp)
    # The same keys, and a pose that is right for other head poses: hands projected through it would be fitted
    # to that error. A file that states no source cannot be told apart from one, and says only that.
    said = NO_POSE_SOURCE if stamp is None else ANOTHER_TRACKING
    assert refusal_of(lambda: _build(recorded, tmp_path)) == (409, said.format(name=HEAD_EXTRINSICS))


def test_offsets_made_with_another_tracking_source_are_not_started_from_and_the_session_says_so(
    recorded, station, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    foreign = {
        key: value for key, value in offsets_record(near_truth(), n_samples=12).items() if key != "pose_source"
    }
    (station / WRIST_OFFSETS).write_text(json.dumps(foreign))
    # They read without complaint, which is the trouble: another tracking source's offsets have this very shape.
    assert offsets_from_record(foreign)
    session = _build(recorded, station)
    summary = session.summary()
    assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN
    assert summary["warnings"] == [
        "wrist_calibration_offsets.json does not state its pose source: calibrate again to stamp it. "
        "The fit does not start from that file, and installing replaces it."
    ]
    # A hand left unfitted is therefore never installed from that file.
    assert summary["install"] == {"allowed": False, "reason": "Fit both hands first"}
    # The session took nothing from the file and its install replaces it: one put in its place meanwhile
    # is a change, and the file the warning was about is none.
    install_wrist_offsets(station, TRUTH)
    assert session.stale_reason() == OFFSETS_CHANGED
    (station / WRIST_OFFSETS).write_text(json.dumps(foreign))
    assert session.stale_reason() is None
    session.fit([*some_clicks("left", PINNING), *some_clicks("right", PINNING)])
    assert session.install("alex", station)["installed"] is True
    # What this tool installs says which tracking it was fitted to, and the next session starts from it.
    assert json.loads((station / WRIST_OFFSETS).read_text())["pose_source"] == "openxr"
    again = _build(recorded, station).summary()
    assert (again["start"], again["warnings"]) == ("installed", [])


def test_installed_offsets_made_with_another_correction_are_not_started_from_and_the_session_says_so(
    recorded, station, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    other = {**offsets_record(near_truth(), n_samples=12), "corr_left_deg": [0.0, 0.0, 0.0]}
    (station / WRIST_OFFSETS).write_text(json.dumps(other))
    session = _build(recorded, station)
    summary = session.summary()
    # A sound file this software would read as other wrists: nothing of it is taken, and the operator is told
    # so, and what an install will do to it, before any click.
    assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN
    assert summary["warnings"] == [
        "wrist_calibration_offsets.json was made with another correction between the controller and the wrist "
        "than this software uses, so the fit starts from the nominal mounting and not from that file. Installing "
        "replaces it, and the file it replaces is kept in the archive."
    ]
    assert summary["install"] == {"allowed": False, "reason": "Fit both hands first"}
    session.fit([*some_clicks("left", PINNING), *some_clicks("right", PINNING)])
    assert session.install("alex", station)["installed"] is True
    # As said: the station's file is this session's, and the one it replaced is in the archive beside it.
    archived = [json.loads(path.read_text()) for path in (station / HISTORY_DIR).glob(f"*/*_{WRIST_OFFSETS}")]
    assert len(archived) == 2 and sum(record["corr_left_deg"] == [0.0, 0.0, 0.0] for record in archived) == 1
    assert json.loads((station / WRIST_OFFSETS).read_text())["corr_left_deg"] == [0.0, -90.0, 0.0]


@pytest.mark.parametrize("stated", [[0.0, -89.99999, 0.0], [180.0, -90.0, 180.0]])
def test_installed_offsets_whose_correction_differs_by_rounding_alone_are_started_from(recorded, station, stated):
    rounded = {**offsets_record(near_truth(), n_samples=12), "corr_left_deg": stated, "corr_right_deg": stated}
    (station / WRIST_OFFSETS).write_text(json.dumps(rounded))
    summary = _build(recorded, station).summary()
    assert (summary["start"], summary["warnings"]) == ("installed", [])


def test_a_damaged_offsets_file_is_no_start_and_is_not_said_to_be_another_tools(recorded, station):
    damaged = {**offsets_record(near_truth(), n_samples=12), "corr_left_deg": "quarter turn"}
    (station / WRIST_OFFSETS).write_text(json.dumps(damaged))
    summary = _build(recorded, station).summary()
    # Told before any click, and in its own words: the install puts new offsets in the damaged ones' place.
    assert (summary["start"], summary["warnings"]) == (
        "nominal",
        [
            "wrist_calibration_offsets.json: corr_left_deg is not numeric. The fit does not start from that "
            "file's offsets, and installing replaces them; what else the file holds is kept."
        ],
    )


def test_an_offsets_file_that_cannot_be_read_is_said_on_the_page_to_be_replaced_before_any_install(
    recorded, station, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    # A station with no file was never fitted: there is nothing to replace and nothing to say.
    assert not (station / WRIST_OFFSETS).exists() and _build(recorded, station).summary()["warnings"] == []
    for content, problem in (("{", "is not valid JSON"), ("[1, 2]", "does not hold a JSON object")):
        (station / WRIST_OFFSETS).write_text(content)
        summary = _build(recorded, station).summary()
        assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN
        assert summary["warnings"] == [
            f"wrist_calibration_offsets.json {problem}. The fit does not start from that file, and installing "
            "replaces it."
        ]
    session = _build(recorded, station)
    session.fit([*some_clicks("left", PINNING), *some_clicks("right", PINNING)])
    assert session.install("alex", station)["installed"] is True
    # As said: the station's file is this session's alone, and the one it replaced is in the archive.
    assert set(json.loads((station / WRIST_OFFSETS).read_text())) == set(offsets_record(TRUTH, n_samples=1))
    assert [path.read_text() for path in (station / HISTORY_DIR).glob(f"*/*_{WRIST_OFFSETS}")].count("[1, 2]") == 1


#: What another tool keeps in the station's wrist-offset file: its own keys at the top level and, for each
#: hand, two 4x4 matrices under names this tool does not know. Numbers JSON writes in more than one way.
_OTHER_TOP = {"other_tool": {"version": "3.1", "made": [2026, 1, 9]}, "other_scale": 1e-09, "other_count": 2**60}


def _other_hand(side: str) -> dict:
    turn = [[0.1 * (row + column) if row != column else -0.0 for column in range(4)] for row in range(4)]
    return {f"{side}_wrist_T_tracker": turn, f"{side}_tracker_T_palm": [[1.5e300, 0, 0, 1 / 3]] * 4}


def _other_tools_file() -> dict:
    return {**_OTHER_TOP, **{side: _other_hand(side) for side in SIDES}}


def _as_written(value) -> str:
    return json.dumps(value, sort_keys=True)


def test_a_file_that_holds_another_tools_keys_alone_is_no_offset_of_this_tool_yet_and_an_install_keeps_them(
    recorded, station, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    (station / WRIST_OFFSETS).write_text(json.dumps(_other_tools_file()))
    session = _build(recorded, station)
    summary = session.summary()
    # Not a damaged file, and not one to replace: only nothing to start from.
    assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN
    assert summary["warnings"] == [
        "wrist_calibration_offsets.json holds no offsets of this tool yet, so the fit starts from the nominal "
        "mounting. Installing adds them and keeps what else the file holds."
    ]
    assert summary["install"] == {"allowed": False, "reason": "Fit both hands first"}
    session.fit([*some_clicks("left", PINNING), *some_clicks("right", PINNING)])
    assert session.install("alex", station)["installed"] is True

    written = json.loads((station / WRIST_OFFSETS).read_text())
    # Every key of the other tool is there with the value it had, at the top level and inside each hand.
    for key, value in _OTHER_TOP.items():
        assert _as_written(written[key]) == _as_written(value)
    for side in SIDES:
        for key, value in _other_hand(side).items():
            assert _as_written(written[side][key]) == _as_written(value)
        # Beside this tool's own, which the next session reads.
        assert {f"hand_{side}_pico_rotation", f"hand_{side}_pico_translation"} <= set(written[side])
    assert written["pose_source"] == "openxr"
    again = _build(recorded, station)
    assert (again.summary()["start"], again.summary()["warnings"]) == ("installed", [])
    # A second install, from offsets that were started from, carries the other tool's keys on as well.
    again.fit([*some_clicks("left", PINNING), *some_clicks("right", PINNING)])
    assert again.install("alex", station)["installed"] is True
    twice = json.loads((station / WRIST_OFFSETS).read_text())
    assert _as_written({key: twice[key] for key in _OTHER_TOP}) == _as_written(_OTHER_TOP)
    assert all(
        _as_written(twice[side][key]) == _as_written(value)
        for side in SIDES
        for key, value in _other_hand(side).items()
    )


def test_one_hand_of_this_tools_beside_another_tools_keys_is_no_start_for_either_hand(recorded, station):
    ours = offsets_record(near_truth(), n_samples=12)
    (station / WRIST_OFFSETS).write_text(json.dumps({**_other_tools_file(), "right": ours["right"]}))
    summary = _build(recorded, station).summary()
    assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN
    assert summary["warnings"] == [
        "wrist_calibration_offsets.json holds this tool's offset for the right hand only, so the fit starts from "
        "the nominal mounting for both hands. Installing replaces that offset and keeps what else the file holds."
    ]
    # The hand the file holds is not installed from it unfitted.
    assert summary["install"] == {"allowed": False, "reason": "Fit both hands first"}


@pytest.mark.parametrize(
    ("damage", "said"),
    [
        (
            lambda entry: entry.update(hand_left_pico_rotation="a quarter turn"),
            "hand_left_pico_rotation is not numeric",
        ),
        (
            lambda entry: entry.pop("hand_left_pico_translation"),
            "hand_left_pico_translation must hold 3 finite numbers",
        ),
        (
            lambda entry: entry.update(hand_left_pico_rotation=[[2.0, 0, 0], [0, 1, 0], [0, 0, 1]]),
            "hand_left_pico_rotation is not a rotation matrix",
        ),
    ],
    ids=["text", "half-there", "no-rotation"],
)
def test_an_offset_of_this_tool_that_is_there_and_malformed_is_flagged_though_the_file_holds_other_keys(
    recorded, station, monkeypatch, damage, said
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    ours = offsets_record(near_truth(), n_samples=12)
    shared = {**_OTHER_TOP, **ours, **{side: {**_other_hand(side), **ours[side]} for side in SIDES}}
    damage(shared["left"])
    (station / WRIST_OFFSETS).write_text(json.dumps(shared))
    session = _build(recorded, station)
    summary = session.summary()
    assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN
    assert summary["warnings"] == [
        f"wrist_calibration_offsets.json: {said}. The fit does not start from that file's offsets, and installing "
        "replaces them; what else the file holds is kept."
    ]
    assert summary["install"] == {"allowed": False, "reason": "Fit both hands first"}
    session.fit([*some_clicks("left", PINNING), *some_clicks("right", PINNING)])
    assert session.install("alex", station)["installed"] is True
    written = json.loads((station / WRIST_OFFSETS).read_text())
    # As said: this tool's offsets are new and sound, and the other tool's keys are as they were.
    assert offsets_from_record(written)
    assert all(
        _as_written(written[side][key]) == _as_written(value)
        for side in SIDES
        for key, value in _other_hand(side).items()
    )
    assert _as_written({key: written[key] for key in _OTHER_TOP}) == _as_written(_OTHER_TOP)


def test_installed_offsets_of_a_newer_layout_are_not_started_from_and_the_session_says_so_before_any_click(
    recorded, station, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    newer = {**offsets_record(near_truth(), n_samples=12), "schema_version": 2}
    (station / WRIST_OFFSETS).write_text(json.dumps(newer))
    summary = _build(recorded, station).summary()
    # Nothing of the file is taken, and the operator is told what an install will then replace.
    assert summary["start"] == "nominal" and summary["offsets"] == NOMINAL_SHOWN
    assert summary["warnings"] == [
        "wrist_calibration_offsets.json is written in layout 2, and this software reads up to layout 1: update "
        "the software, or calibrate again with this one. The fit does not start from that file, and installing "
        "replaces it."
    ]
    assert summary["install"] == {"allowed": False, "reason": "Fit both hands first"}


def test_a_skeleton_whose_joints_are_not_in_the_expected_order_is_said_before_any_click(
    recorded, station, monkeypatch
):
    judged = []

    def problems(samples):
        judged.append(len(samples))
        return {"left": JOINT_ORDER_PROBLEM.format(side="left")}

    monkeypatch.setattr(glove_offset_session, "joint_order_problems", problems)
    foreign = {
        key: value for key, value in offsets_record(near_truth(), n_samples=12).items() if key != "pose_source"
    }
    (station / WRIST_OFFSETS).write_text(json.dumps(foreign))
    summary = _build(recorded, station).summary()
    # Asked of the frames that are offered for labelling, in the library's own sentence, which stands first.
    assert judged == [10] and len(summary["warnings"]) == 2
    assert summary["warnings"][0] == (
        "The left glove's skeleton is not in the expected joint order: in most frames its fingers' joints do not "
        "lie successively further from the wrist. Do not click on it: offsets fitted to this skeleton would be "
        "wrong."
    )
    assert summary["warnings"][1].startswith("wrist_calibration_offsets.json does not state its pose source")


def test_the_synthetic_hands_run_as_a_hand_does_and_one_with_its_joints_reversed_does_not(recorded, station):
    session = _build(recorded, station)
    assert session.summary()["warnings"] == []
    # The same take with every finger's joints in the opposite order: the library's check, on these samples.
    reversed_hands = [
        dataclasses.replace(sample, hand_local={side: joints[::-1] for side, joints in sample.hand_local.items()})
        for sample in session._samples
    ]
    said = glove_offset_session.joint_order_problems(reversed_hands)
    assert said == {side: JOINT_ORDER_PROBLEM.format(side=side) for side in SIDES}


# --- a take recorded corrected -----------------------------------------------------------------------------------


def corrected_camera(size_wh: tuple[int, int] = VIDEO_WH) -> dict:
    """What a session's record says of a head camera whose video the bridge corrected: an ideal pinhole camera
    of a picture of ``size_wh``, which is the size of the take's video unless a test says otherwise."""
    return {
        "rectified": True,
        "model": "pinhole",
        "dist_coeffs": [0.0] * 5,
        "image_size_wh": list(size_wh),
        "K": scale_K(wrist.INTRINSICS.K, wrist.FRAME_WH, size_wh).tolist(),
    }


@pytest.fixture(scope="module")
def recorded_corrected(tmp_path_factory) -> Path:
    """The recording output with one glove take whose session says the head camera was recorded corrected."""
    output = tmp_path_factory.mktemp("recordings_corrected")
    write_take(output / TAKE)
    record = {"version": 1, "cameras": {CAMERA: corrected_camera()}}
    (output / TAKE).parent.joinpath("rectification.json").write_text(json.dumps(record))
    return output


def install_fisheye_lens(directory: Path) -> None:
    """The station's head camera lens as a wide-angle station has it: a fisheye, solved at the full size."""
    lens = {
        "model": "fisheye",
        "K": wrist.FISHEYE_INTRINSICS.K.tolist(),
        "dist_coeffs": wrist.FISHEYE_INTRINSICS.dist.tolist(),
        "image_size_wh": list(wrist.FRAME_WH),
    }
    (directory / HEAD_INTRINSICS).write_text(json.dumps(lens))


def test_a_take_recorded_corrected_is_labelled_through_the_corrected_camera_and_not_the_lens(
    recorded, recorded_corrected, station
):
    install_fisheye_lens(station)
    # Recorded as received: the hands are projected through the installed fisheye lens.
    received = _build(recorded, station)
    assert received.summary()["camera"] == {"rectified": False, "model": "fisheye"}
    assert {sample.intrinsics.model for sample in received._samples} == {"fisheye"}
    # Recorded corrected: through the ideal pinhole camera the take's own session describes.
    session = _build(recorded_corrected, station)
    assert session.summary()["camera"] == {"rectified": True, "model": "pinhole"}
    assert session.summary() == json.loads(json.dumps(session.summary(), allow_nan=False))
    ideal = Intrinsics(scale_K(wrist.INTRINSICS.K, wrist.FRAME_WH, VIDEO_WH), np.zeros(5), VIDEO_WH, {}, "pinhole")
    for index in (0, 5, 9):
        sample = session.sample(index)
        seen = dataclasses.replace(true_sample(sample["frame_index"]), intrinsics=ideal)
        expected = overlay(seen, NOMINAL)
        for side in SIDES:
            assert np.allclose(sample["overlay"][side]["joints_px"], expected[side]["joints_px"], atol=1e-6)
    assert all(not sample.intrinsics.dist.any() for sample in session._samples)


def test_a_session_of_a_take_recorded_corrected_takes_nothing_from_the_lens_file(
    recorded_corrected, station, monkeypatch
):
    monkeypatch.setattr(glove_offset_session, "optimize", FakeFits())
    # The lens file need not even be there: the take's camera is in its own record.
    (station / HEAD_INTRINSICS).unlink()
    session = _build(recorded_corrected, station)
    assert session.summary()["camera"]["rectified"] is True
    # Nor is a lens installed later a change under the session, where the camera's pose still is one.
    install_fisheye_lens(station)
    assert session.stale_reason() is None
    assert session.fit(some_clicks("left", PINNING))["stale"] is None
    _replace_extrinsics(station)
    assert session.stale_reason() == HEADSET_CHANGED
    # The pose is still asked of the role's camera, and the files it needs are still named when they are missing.
    (station / HEAD_EXTRINSICS).unlink()
    status, reason = refusal_of(lambda: _build(recorded_corrected, station))
    assert (status, reason) == (409, f"{HEAD_EXTRINSICS} is not installed; calibrate the headset first")


def test_a_session_is_over_once_its_takes_record_of_the_corrected_camera_changes_under_the_same_video(
    station, tmp_path, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    install_wrist_offsets(station, near_truth())
    output = tmp_path / "recordings"
    write_take(output / TAKE)
    record_file = (output / TAKE).parent / "rectification.json"
    record = {"version": 1, "cameras": {CAMERA: corrected_camera()}}
    record_file.write_text(json.dumps(record))
    session = _build(output, station)
    assert session.fit(some_clicks("left", PINNING))["install"] == {"allowed": True, "reason": None}
    # Another corrected camera under the same frame times: the hands were projected through the first.
    other = corrected_camera()
    other["K"][0][0] += 25.0
    record_file.write_text(json.dumps({"version": 1, "cameras": {CAMERA: other}}))
    calls = len(fits.calls)
    assert refusal_of(lambda: session.fit(some_clicks("left", PINNING))) == (409, TAKE_CHANGED)
    assert refusal_of(lambda: session.install("alex", station)) == (409, TAKE_CHANGED)
    assert len(fits.calls) == calls and not (station / LEDGER_NAME).exists()
    # A record that cannot be read any more says nothing of the camera either.
    record_file.write_text("{not json")
    assert session.stale_reason() == TAKE_CHANGED
    # The same record, however its file is laid out, is what the session was prepared with; and the station's
    # lens, which a corrected take is not looked through, may change as it likes.
    record_file.write_text(json.dumps(record, indent=2, sort_keys=True))
    install_fisheye_lens(station)
    assert session.stale_reason() is None
    assert session.install("alex", station)["installed"] is True


def test_a_session_of_a_take_recorded_as_received_is_over_once_a_record_says_its_video_was_corrected(
    station, tmp_path
):
    output = tmp_path / "recordings"
    write_take(output / TAKE)
    session = _build(output, station)
    assert session.stale_reason() is None
    record = {"version": 1, "cameras": {CAMERA: corrected_camera()}}
    (output / TAKE).parent.joinpath("rectification.json").write_text(json.dumps(record))
    assert session.stale_reason() == TAKE_CHANGED


def test_a_preparation_gives_up_for_a_take_at_its_next_step_and_lets_the_next_one_start(
    recorded, station, monkeypatch
):
    encoded: list[int] = []
    real = glove_offset_session._jpeg_bytes
    monkeypatch.setattr(glove_offset_session, "_jpeg_bytes", lambda frame: encoded.append(1) or real(frame))
    # A take that is coming before anything was read.
    assert refusal_of(lambda: _build(recorded, station, take_coming=lambda: True)) == (409, BUILD_STOOD_ASIDE)
    assert encoded == []
    # One announced part of the way through the decode, which is asked about frame by frame.
    asked: list[int] = []

    def coming_once_three_frames_are_kept() -> bool:
        asked.append(len(encoded))
        return len(encoded) >= 3

    status, reason = refusal_of(lambda: _build(recorded, station, take_coming=coming_once_three_frames_are_kept))
    assert (status, reason, len(encoded)) == (409, BUILD_STOOD_ASIDE, 3)
    # Nothing is left claimed: the next preparation runs whole.
    assert _build(recorded, station).summary()["samples"] == 10


def test_a_fit_gives_up_for_a_take_between_the_hands_and_leaves_the_session_as_it_was(
    recorded, station, monkeypatch
):
    fits = FakeFits()
    monkeypatch.setattr(glove_offset_session, "optimize", fits)
    session = _build(recorded, station)
    both = some_clicks("left", PINNING) + some_clicks("right", PINNING)
    before = session.summary()
    # Announced while the left hand is fitted: the right hand is not begun, and the left one's fit is not kept.
    answers = iter([False, True])
    assert refusal_of(lambda: session.fit(both, None, lambda: next(answers))) == (409, FIT_STOOD_ASIDE)
    assert {call["side"] for call in fits.calls} == {"left"} and session.summary() == before
    # The session is not left busy, and fits both hands when it is asked again.
    assert session.fit(both)["install"] == {"allowed": True, "reason": None}


def test_a_record_of_another_picture_than_the_takes_video_is_said_of_the_record(station, tmp_path):
    output = tmp_path / "recordings"
    write_take(output / TAKE, frames=12)
    record = {"version": 1, "cameras": {CAMERA: corrected_camera(wrist.FRAME_WH)}}
    (output / TAKE).parent.joinpath("rectification.json").write_text(json.dumps(record))
    # Nothing installed is at fault: the installed lens took no part, and calibrating again would not cure it.
    assert refusal_of(lambda: _build(output, station)) == (
        409,
        "this take's rectification.json says its corrected picture is 1280x800, and its video is 320x200: the "
        "record is not of this video",
    )


def test_a_take_whose_record_of_its_rectification_cannot_be_used_is_refused(station, tmp_path):
    output = tmp_path / "recordings"
    write_take(output / TAKE, frames=12)
    record = (output / TAKE).parent / "rectification.json"
    record.write_text("{not json")
    status, reason = refusal_of(lambda: _build(output, station))
    assert (status, reason) == (
        409,
        "rectification.json of this take cannot be read, so whether its video was recorded corrected is unknown",
    )
    # Listed as corrected, with nothing that describes the corrected camera.
    record.write_text(json.dumps({"version": 1, "cameras": {CAMERA: {"rectified": True}}}))
    status, reason = refusal_of(lambda: _build(output, station))
    assert status == 409 and reason == (
        "this take's video was recorded corrected, and rectification.json: K must be a finite 3x3 matrix"
    )
    # A session that lists only another camera leaves this one to the installed lens.
    record.write_text(json.dumps({"version": 1, "cameras": {"left_wrist_cam": {"rectified": True}}}))
    assert _build(output, station).summary()["camera"] == {"rectified": False, "model": "pinhole"}
