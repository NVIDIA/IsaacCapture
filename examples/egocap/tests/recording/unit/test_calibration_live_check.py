# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The live check of an installed head-camera calibration: what it reports of a true and of a wrong one, and
each case in which it says it cannot judge. The pictures are rendered and the head track is written out."""

from __future__ import annotations

import numpy as np
import pytest
from calibration_synthetic import (
    IDEAL_CAMERA,
    SIZE,
    SPEC,
    T_HEADSET_CAMERA,
    blank_frame,
    board_pose,
    head_pose_for,
    render,
    sweep_pose,
    worn_head_track,
)
from scipy.spatial.transform import Rotation

from egocap.calibration import live_check
from egocap.calibration.board import Detection
from egocap.calibration.frames import homogeneous
from egocap.calibration.live_check import (
    ANCHOR_VIEWS,
    CHECKING,
    ENOUGH,
    FIXING,
    HEAD_LOST,
    HEAD_MOVING,
    HOLD_STILL,
    LAG_UNTESTED,
    MOVE_HEAD,
    NO_HEAD_POSE,
    NOT_FOUND,
    SECOND_AXIS,
    TILT_TOO,
    TOO_LITTLE,
    VIEWS_NEEDED,
    LiveCheck,
)

#: How fast the synthetic head goes along its sweep: a full sweep in fifty seconds.
PACE = 0.02
#: How often a picture is looked at, and how often a head pose arrives.
LOOK_S, POSE_S = 0.25, 0.01


#: How long the synthetic head holds still before it sets off, as the check asks while it fixes the board's place.
HOLD_S = 2.0


def board_at(seconds: float) -> np.ndarray:
    """The board's pose in the camera at a moment: held at the sweep's start, then along the sweep."""
    return sweep_pose(PACE * max(seconds - HOLD_S, 0.0))


def head_at(seconds: float) -> np.ndarray:
    """The head pose (world from head, OpenXR axes) at a moment of the sweep, for the true camera position."""
    return head_pose_for(board_at(seconds))


class Sweep:
    """Feeds a check the pictures and the head poses of a head that moves round a still board.

    ``path`` says where the board is in the camera at each moment (the sweep, unless another is given), and
    the head poses are the ones that put the camera there. ``late_s`` is an error in the camera's stored lag:
    each picture is handed over as taken that much later than it was.
    """

    def __init__(
        self,
        headset_camera: np.ndarray = T_HEADSET_CAMERA,
        camera=IDEAL_CAMERA,
        size=SIZE,
        path=board_at,
        late_s: float = 0.0,
    ):
        self.check = LiveCheck(SPEC, camera, headset_camera, size)
        self.path = path
        self.late_s = late_s
        self.fed = 0.0
        self.now = 0.5

    def head(self, seconds: float) -> np.ndarray:
        """The head pose that puts the camera where the path has it at a moment."""
        return head_pose_for(self.path(seconds))

    def poses_until(self, seconds: float, head=None) -> list[tuple[float, np.ndarray]]:
        """Every head pose not yet handed over, up to a little after ``seconds``, as tracking runs ahead of
        the pictures."""
        head = self.head if head is None else head
        track = [(float(t), head(t)) for t in np.arange(self.fed, seconds + 3 * POSE_S, POSE_S)]
        self.fed = track[-1][0] + POSE_S
        return track

    def look(self, frame: np.ndarray | None = None, head=None, track=None) -> dict:
        """One look: the picture of this moment, unless another is given, with the poses that arrived."""
        picture = render(self.path(self.now)) if frame is None else frame
        said = self.now + self.late_s
        record = self.check.observe(picture, said, self.poses_until(said, head) if track is None else track)
        self.now += LOOK_S
        return record

    def looks(self, count: int, **options) -> dict:
        """``count`` looks; the last one's record."""
        record = {}
        for _ in range(count):
            record = self.look(**options)
        return record

    def fix(self) -> dict:
        """Look until the board's place is fixed; the record of the look that fixed it."""
        return self.looks(ANCHOR_VIEWS)


def test_a_true_calibration_predicts_the_boards_corners_within_a_pixel_and_is_graded_excellent():
    sweep = Sweep()
    first = sweep.look()
    # The place is fixed first, from views that are each a look at the board through the installed files.
    assert (first["phase"], first["judged"], first["hints"]) == (FIXING, True, [HOLD_STILL])
    assert first["fixing"] == {"views": 1, "views_needed": ANCHOR_VIEWS}
    assert (first["error_px"], first["predicted_points"], first["verdict"], first["views"]) == (None, [], None, 0)
    assert first["board_visible"] and first["corners"] == len(first["corner_points"]) > 8
    fixed = sweep.looks(ANCHOR_VIEWS - 1)
    assert (fixed["phase"], fixed["fixing"]["views"], fixed["hints"]) == (CHECKING, 0, [MOVE_HEAD])
    # Seen again from where the place was fixed, a picture has an error to show and tests nothing yet.
    near = sweep.look()
    assert near["error_px"] < 1.0 and near["views"] == 0 and near["verdict"] is None
    assert len(near["predicted_points"]) == near["corners"]
    assert np.abs(np.asarray(near["predicted_points"]) - near["corner_points"]).max() < 2.0
    done = sweep.looks(40)
    assert done["judged"] and done["views"] >= VIEWS_NEEDED and done["head_turn_deg"] > 15.0
    assert (done["enough"], done["verdict"], done["hints"]) == (True, "excellent", [ENOUGH])
    assert done["error_px"] < 1.0 and done["rms_px"] < 1.0 and done["rms_px"] <= done["worst_px"] < 1.5
    # The solve's own two figures of a position's fit, against the solve's own limits.
    assert done["board_wander_m"] < 0.002 and done["pose_fit_px"] < 0.5
    assert done["limits"] == {
        "board_wander_m": [0.005, 0.010],
        "pose_fit_px": [1.0, 2.0],
        "camera_offset_m": [0.005, 0.010],
        "camera_lag_off_s": [0.01, 0.02],
    }
    assert (done["views_needed"], done["head_turn_needed_deg"], done["restarts"]) == (10, 15.0, 0)
    assert done["image_size_wh"] == [640, 480]


def test_a_camera_position_that_is_off_shows_as_pixels_of_error_and_is_graded_bad():
    off = T_HEADSET_CAMERA @ homogeneous(Rotation.from_euler("y", 2, degrees=True).as_matrix(), [0.03, 0.0, 0.0])
    sweep = Sweep(off)
    sweep.fix()
    done = sweep.looks(50)
    assert done["judged"] and done["enough"] and done["verdict"] == "bad"
    assert done["rms_px"] > 10.0 and done["worst_px"] >= done["error_px"] > 10.0
    assert done["board_wander_m"] > 0.010 and done["pose_fit_px"] < 0.5


def _moved_in_the_headsets_axes(offset_m) -> np.ndarray:
    """The true camera position with the camera moved by ``offset_m`` along the headset's own axes."""
    return homogeneous(np.eye(3), offset_m) @ T_HEADSET_CAMERA


@pytest.mark.parametrize(
    "offset_m",
    [(0.01, 0, 0), (0, 0.01, 0), (0, 0, 0.01), (-0.01, 0, 0), (0, -0.01, 0), (0, 0, -0.01)],
    ids=["forward", "left", "up", "back", "right", "down"],
)
def test_a_camera_position_one_centimetre_off_in_any_direction_is_never_graded_excellent(offset_m):
    sweep = Sweep(_moved_in_the_headsets_axes(offset_m))
    sweep.fix()
    done = sweep.looks(60)
    assert done["judged"] and done["enough"] and done["verdict"] in ("acceptable", "bad")
    # The board's wander is explained as the camera standing a centimetre from where the file has it, which
    # is what the grade holds against the solve's own limits for a camera's position.
    assert done["camera_offset_m"] == pytest.approx(0.010, abs=0.002)
    assert done["limits"]["camera_offset_m"] == [0.005, 0.010]
    # The pixels say so too, and were saying so all along.
    assert done["rms_px"] > 1.0 and done["no_verdict"] is None


def test_a_true_calibration_implies_no_offset_and_no_lag_worth_the_name():
    sweep = Sweep()
    sweep.fix()
    done = sweep.looks(60)
    assert (done["verdict"], done["no_verdict"], done["notes"]) == ("excellent", None, [])
    assert done["camera_offset_m"] < 0.002 and done["camera_offset_uncertainty_m"] < 0.0025
    assert abs(done["camera_lag_off_s"]) < 0.005
    assert done["limits"]["camera_lag_off_s"] == [0.01, 0.02]


def test_a_camera_lag_that_is_wrong_is_not_graded_excellent_even_with_a_head_that_moves_slowly():
    # Every picture is taken for 30 ms later than it was; the sweep turns the head some ten degrees a second.
    sweep = Sweep(late_s=0.03)
    sweep.fix()
    done = sweep.looks(60)
    assert done["judged"] and done["enough"] and done["verdict"] in ("acceptable", "bad")
    assert done["camera_lag_off_s"] == pytest.approx(0.03, abs=0.008)
    # The camera's place is not blamed for what the clock did.
    assert done["camera_offset_m"] < 0.005


def _orbit(seconds: float) -> np.ndarray:
    """The board in the camera while the head, after holding still, goes round it about one axis only, a
    turn of 20 degrees either way."""
    return board_pose(0.0, 20.0 * np.sin(0.25 * max(seconds - HOLD_S, 0.0)), 0.0, (0.0, 0.0, 0.62))


@pytest.mark.parametrize("offset_m", [(0, 0, 0), (0.02, 0, 0), (0, 0.02, 0), (0, 0, 0.02)])
def test_a_head_that_turned_about_one_axis_only_gets_no_verdict_and_is_told_what_to_do(offset_m):
    sweep = Sweep(_moved_in_the_headsets_axes(offset_m), path=_orbit)
    sweep.fix()
    done = sweep.looks(60)
    # Enough views and a far enough turn by the count, and still nothing is said of the calibration: the
    # camera's place along the axis the head turned about is not tested by any of them.
    assert done["judged"] and done["views"] >= VIEWS_NEEDED and done["head_turn_deg"] >= 15.0
    assert (done["enough"], done["verdict"]) == (False, None)
    assert done["no_verdict"] == SECOND_AXIS and done["hints"] == [TILT_TOO]
    assert done["camera_offset_m"] is None
    # What was measured is still shown.
    assert done["rms_px"] is not None and done["board_wander_m"] is not None


def _steps(seconds: float) -> np.ndarray:
    """The board in the camera while the head goes from one place of the sweep to the next and holds still
    there: a move of a quarter of a second, then a hold of three quarters."""
    whole, part = divmod(seconds, 1.0)
    # Eased, so the head starts and stops as a head does.
    eased = 0.5 - 0.5 * np.cos(np.pi * min(part / 0.25, 1.0))
    return sweep_pose(0.05 * (whole + eased))


def test_a_head_that_was_still_in_every_picture_gets_a_verdict_that_says_the_lag_was_not_tested():
    sweep = Sweep(path=_steps, late_s=0.03)
    # Looked at once a second, in the middle of each hold.
    sweep.now = 0.6
    record = {}
    for _ in range(40):
        record = sweep.look()
        sweep.now += 1.0 - LOOK_S
    assert record["judged"] and record["enough"] and record["verdict"] == "excellent"
    # A wrong lag shows only while the head moves, and none of these pictures was taken then.
    assert record["camera_lag_off_s"] is None and record["notes"] == [LAG_UNTESTED]


def test_the_boards_place_is_fixed_only_from_pictures_taken_with_the_head_still_enough():
    # A quick head: the sweep in five seconds.
    quick = Sweep(path=lambda seconds: sweep_pose(0.2 * seconds))
    moving = quick.looks(ANCHOR_VIEWS + 3)
    assert (moving["phase"], moving["judged"], moving["fixing"]["views"]) == (FIXING, False, 0)
    assert moving["cannot_judge"] == HEAD_MOVING and moving["hints"] == [HEAD_MOVING]
    # The slow sweep fixes it as before.
    assert Sweep().fix()["phase"] == CHECKING


def test_a_view_from_where_the_place_was_fixed_tests_nothing_however_many_there_are():
    sweep = Sweep()
    sweep.fix()
    still = sweep.now
    # The head holds where it was: the same picture again and again, and head poses that stand still.
    held = sweep.looks(12, frame=render(board_at(still)), head=lambda seconds: head_at(still))
    assert held["judged"] and held["error_px"] is not None
    assert (held["views"], held["verdict"], held["rms_px"], held["board_wander_m"]) == (0, None, None, None)
    assert held["hints"] == [MOVE_HEAD]


def test_a_picture_without_the_board_or_with_too_little_of_it_is_not_judged_and_says_why(monkeypatch):
    sweep = Sweep()
    unseen = sweep.look(blank_frame())
    assert (unseen["judged"], unseen["cannot_judge"], unseen["board_visible"]) == (False, NOT_FOUND, False)
    assert unseen["corner_points"] == [] and unseen["hints"] == [NOT_FOUND] and unseen["fixing"]["views"] == 0
    detect = sweep.check._detector.detect

    def a_few_corners(gray):
        found = detect(gray)
        return Detection(found.corners[:6], found.ids[:6], found.legacy)

    monkeypatch.setattr(sweep.check._detector, "detect", a_few_corners)
    few = sweep.look()
    assert (few["judged"], few["cannot_judge"], few["corners"]) == (False, TOO_LITTLE, 6)
    assert few["board_visible"] and few["fixing"]["views"] == 0

    def one_row(gray):
        found = detect(gray)
        # The board's inner corners are numbered row by row: the first row's lie on one line.
        row = np.flatnonzero(found.ids.ravel() < SPEC.squares[0] - 1)
        return Detection(found.corners[row], found.ids[row], found.legacy)

    # Corners along one line fix no pose, however many they are.
    monkeypatch.setattr(live_check, "MIN_CORNERS", 4)
    monkeypatch.setattr(sweep.check._detector, "detect", one_row)
    line = sweep.look()
    assert (line["judged"], line["cannot_judge"]) == (False, TOO_LITTLE) and line["corners"] >= 4


def test_a_picture_with_no_head_pose_at_its_time_is_not_judged():
    # A head that holds still throughout: what is asked here is only whether the track reaches the picture.
    sweep = Sweep(path=lambda seconds: board_at(0.0))
    head_at = sweep.head
    # No tracking at all.
    assert sweep.look(track=[])["cannot_judge"] == NO_HEAD_POSE
    # Poses that are none, and one that is no later than the last, place nothing.
    holes = np.full((4, 4), np.nan)
    mirrored = np.diag([1.0, 1.0, -1.0, 1.0])
    unusable = sweep.look(track=[(0.1, holes), (0.2, mirrored)])
    assert (unusable["judged"], unusable["cannot_judge"]) == (False, NO_HEAD_POSE)
    # Tracking that ends before the picture, or begins after it, does not reach the picture's time.
    sweep.now = 2.0
    early = sweep.look(track=[(1.90, head_at(1.90)), (1.95, head_at(1.95)), (1.95, head_at(1.0))])
    assert early["cannot_judge"] == NO_HEAD_POSE
    sweep.now = 1.0
    assert sweep.look(track=[(2.5, head_at(2.5))])["cannot_judge"] == NO_HEAD_POSE
    # A hole in the tracking around the picture is not bridged.
    sweep.now = 2.6
    assert sweep.look(track=[(2.9, head_at(2.9))])["cannot_judge"] == NO_HEAD_POSE
    # Samples close either side of it give its pose.
    sweep.now = 2.92
    assert sweep.look(track=[(2.95, head_at(2.95))])["judged"] is True
    # Two samples that only just bracket a picture give its pose and nothing of how the head was moving:
    # it is taken for still, and the picture is used.
    sweep.now = 3.5
    alone = sweep.look(track=[(3.495, head_at(3.495)), (3.505, head_at(3.505))])
    assert (alone["judged"], alone["fixing"]["views"]) == (True, 2)


def test_a_head_pose_is_the_one_at_the_pictures_time_not_the_newest():
    # The newest pose is later than the picture by what the camera lags: used in the picture's place, a
    # turning head would be off by the turn it made meanwhile.
    late = Sweep()
    late.fix()
    lagging = late.looks(30, head=lambda seconds: head_at(seconds + 0.3))
    true = Sweep()
    true.fix()
    exact = true.looks(30)
    assert exact["rms_px"] < 1.0 < 3.0 < lagging["rms_px"]


def test_a_headset_that_loses_its_position_is_said_and_starts_the_check_over():
    sweep = Sweep()
    sweep.fix()
    assert sweep.looks(4)["phase"] == CHECKING
    # From the last pose the tracking handed over, so that nothing leaps where the turning begins.
    began = sweep.fed
    held = head_at(began)

    def turning_in_place(seconds: float) -> np.ndarray:
        # The headset goes on reporting its turns, from where it was, and no longer where it is.
        turned = held.copy()
        turn = Rotation.from_euler("y", 10.0 * max(seconds - began, 0.0), degrees=True)
        turned[:3, :3] = turn.as_matrix() @ held[:3, :3]
        return turned

    lost = sweep.looks(12, head=turning_in_place)
    assert (lost["judged"], lost["cannot_judge"], lost["hints"]) == (False, HEAD_LOST, [HEAD_LOST])
    # What was fixed is forgotten: it was fixed in a world the headset has left.
    assert (lost["phase"], lost["restarts"], lost["views"], lost["verdict"]) == (FIXING, 1, 0, None)
    # Lost with nothing fixed yet, there is nothing to start over.
    assert sweep.looks(3, head=turning_in_place)["restarts"] == 1


def test_a_position_that_leaps_starts_the_check_over_in_the_new_frame(monkeypatch):
    # The head of this track never holds still, and one picture stands for all it sees: the stillness the
    # fixing asks for is not what is tested here.
    monkeypatch.setattr(live_check, "STILL_M_PER_S", np.inf)
    times, poses = worn_head_track(12.0, 100)
    moved = poses.copy()
    moved[times >= 6.0, :3, 3] += [0.05, 0.0, 0.0]
    check = LiveCheck(SPEC, IDEAL_CAMERA, T_HEADSET_CAMERA, SIZE)
    picture = render(board_at(0.0))
    records, fed = [], 0
    for now in np.arange(0.5, 11.5, LOOK_S):
        upto = int(np.searchsorted(times, now + 0.03))
        records.append(check.observe(picture, float(now), list(zip(times[fed:upto], moved[fed:upto]))))
        fed = upto
    before = [record for record, now in zip(records, np.arange(0.5, 11.5, LOOK_S)) if now < 5.9]
    assert before[-1]["phase"] == CHECKING and before[-1]["restarts"] == 0
    # The place is fixed again after the leap, from views in the frame the headset now reports.
    assert records[-1]["restarts"] == 1 and records[-1]["phase"] == CHECKING


def test_a_position_that_leaps_away_and_back_starts_the_check_over_where_it_came_back_to(monkeypatch):
    # As above: a head that never holds still, and one picture for all it sees.
    monkeypatch.setattr(live_check, "STILL_M_PER_S", np.inf)
    times, poses = worn_head_track(16.0, 100)
    moved = poses.copy()
    # The tracked position leaps three centimetres at five seconds and back again at nine.
    moved[(times >= 5.0) & (times < 9.0), :3, 3] += [0.03, 0.0, 0.0]
    check = LiveCheck(SPEC, IDEAL_CAMERA, T_HEADSET_CAMERA, SIZE)
    picture = render(board_at(0.0))
    records, fed = {}, 0
    for now in np.arange(0.5, 15.5, LOOK_S):
        upto = int(np.searchsorted(times, now + 0.03))
        track = list(zip(times[fed:upto], moved[fed:upto]))
        records[round(float(now), 2)] = check.observe(picture, float(now), track)
        fed = upto
    # Fixed before the leap, fixed again in the frame it leapt to, and once more on the way back: the place
    # fixed while away is not one the pictures after the return can be held against.
    assert records[4.5]["restarts"] == 0 and records[8.5]["restarts"] == 1
    assert records[8.5]["phase"] == CHECKING
    assert records[15.25]["restarts"] == 2 and records[15.25]["phase"] == CHECKING


def test_a_board_predicted_where_the_lens_cannot_show_it_has_no_pixels_and_counts_for_nothing():
    sweep = Sweep()
    sweep.fix()
    here, picture = sweep.now, render(board_at(sweep.now))
    start = head_at(here)

    def walking_round(seconds: float) -> np.ndarray:
        # A tracked head that turns right round, on an arm so that its place moves with the turn, while the
        # picture goes on showing the board: the board is then predicted behind the camera.
        if seconds <= here:
            return head_at(seconds)
        turn = Rotation.from_euler("y", 20.0 * (seconds - here), degrees=True).as_matrix()
        arm = np.array([0.0, 0.0, 0.3])
        return homogeneous(turn, turn @ arm - arm) @ start

    records = [sweep.look(picture, head=walking_round) for _ in range(40)]
    assert all(record["phase"] == CHECKING and record["judged"] for record in records)
    assert records[-1]["restarts"] == 0
    behind = [record for record in records if record["predicted_points"] == []]
    assert behind and all(record["error_px"] is None for record in behind)
    # Such a picture adds nothing to what the verdict is taken from.
    counted = [record["views"] for record in records]
    assert counted[records.index(behind[0])] == counted[records.index(behind[0]) - 1] > 0


def test_a_picture_handed_in_smaller_is_judged_in_the_full_pictures_pixels():
    sweep = Sweep()
    record = {}
    for _ in range(ANCHOR_VIEWS + 60):
        frame = render(board_at(sweep.now))
        record = sweep.look(frame[::2, ::2].copy())
    assert record["image_size_wh"] == [640, 480] and np.asarray(record["corner_points"]).max() > 330
    # Half the pixels read the corners a little less exactly; the verdict is the same.
    assert record["verdict"] == "excellent" and record["rms_px"] < 2.0


def test_poses_are_kept_only_as_long_as_a_picture_can_be_old():
    sweep = Sweep()
    sweep.looks(20)
    kept = [seconds for seconds, _ in sweep.check._track]
    assert kept[-1] - kept[0] <= 3.0 + 1e-9 and len(kept) <= 302


@pytest.mark.parametrize("share", [0.0, 0.25, 1.0])
def test_a_pose_between_two_samples_lies_on_the_line_and_the_shortest_turn_between_them(share):
    first = homogeneous(Rotation.from_euler("z", 10, degrees=True).as_matrix(), [0.0, 0.0, 1.0])
    second = homogeneous(Rotation.from_euler("z", 50, degrees=True).as_matrix(), [0.4, 0.0, 1.0])
    pose = live_check._between((2.0, first), (4.0, second), 2.0 + 2.0 * share)
    assert np.allclose(pose[:3, 3], [0.4 * share, 0.0, 1.0])
    assert np.allclose(pose[:3, :3], Rotation.from_euler("z", 10 + 40 * share, degrees=True).as_matrix())
