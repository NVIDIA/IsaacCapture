# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from datetime import datetime

import cv2
import numpy as np
import pytest
import zarr
from calibration_synthetic import (
    CAMERA,
    FISHEYE_CAMERA,
    FISHEYE_DIST,
    FISHEYE_K,
    K_TRUE,
    NO_DISTORTION,
    SIZE,
    SPEC,
    T_HEADSET_CAMERA,
    position_carried,
    position_off_from,
    position_stuck,
    rotation_error_deg,
    tree_snapshot,
    write_episode,
)

from egocap.calibration import camera_pipeline, provenance
from egocap.calibration.board import BoardDetector, BoardSpec, BoardView, CalibrationError, Detection
from egocap.calibration.camera_pipeline import (
    DEFAULT_PICKS,
    EXTRINSICS_FILE,
    INTRINSICS_FILE,
    MAX_TRACKING_GAP_S,
    PICKS_FILE,
    SUMMARY_FILE,
    pick_views,
    run_camera_calibration,
)
from egocap.calibration.files import FISHEYE, PINHOLE, Intrinsics, intrinsics_from_record
from egocap.calibration.guidance import CaptureGuide
from egocap.calibration.take import CalibrationTake

FRAMES = 60
#: What the log says of a take too short to hold a window that the head's position is set against its turning in.
NO_WINDOW = "No two seconds of the take hold enough turning to say how the head's position followed it."
INSTALLED = Intrinsics(K=K_TRUE, dist=NO_DISTORTION, image_size_wh=SIZE, record={})
CORNERS = SPEC.charuco_board().getChessboardCorners()


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    path = tmp_path_factory.mktemp("pipeline") / "session" / "episode"
    path.parent.mkdir()
    write_episode(path, frames=FRAMES)
    return path


def _run(episode_dir, mode="both", **options):
    options.setdefault("spec", SPEC)
    return run_camera_calibration(episode_dir, CAMERA, mode=mode, **options)


def _session_take(tmp_path, name="episode", **options):
    """A take written inside a session folder of its own, so that a review folder beside the session is one
    the run accepts. Returns the take's directory."""
    session = tmp_path / "session"
    session.mkdir(exist_ok=True)
    write_episode(session / name, **options)
    return session / name


def _extrinsics_error(record):
    solved = np.asarray(record["T_headset_camera"])
    millimeters = 1000 * float(np.linalg.norm(solved[:3, 3] - T_HEADSET_CAMERA[:3, 3]))
    return millimeters, rotation_error_deg(solved, T_HEADSET_CAMERA)


class ScriptedTake:
    """A take whose frames carry nothing but their own index, and which remembers what was asked of it."""

    def __init__(self, total):
        self.total = total
        self.requests = []

    def frame_count(self, camera):
        return self.total

    def frames(self, camera, indices):
        self.requests.append(list(indices))
        for index in indices:
            yield index, np.full((2, 2), index, dtype=np.int32)


class ScriptedDetector:
    """Finds in each frame the number of corners a script gives for it; unlisted frames show ``default``."""

    def __init__(self, corners=None, default=10, one_line=(), legacy=(), thin=()):
        self.corners, self.default, self.one_line, self.legacy = corners or {}, default, set(one_line), set(legacy)
        self.thin = set(thin)

    def detect(self, gray):
        frame = int(gray[0, 0])
        count = self.corners.get(frame, self.default)
        if count == 0:
            return None
        # Corners taken alternately from the board's first two rows span a plane; from one row they do not,
        # and from one row with a single corner of the next they do, barely.
        if frame in self.one_line:
            ids = np.arange(count)
        elif frame in self.thin:
            ids = np.array([*range(count - 1), 7])
        else:
            ids = np.array([i // 2 + 7 * (i % 2) for i in range(count)])
        return Detection(CORNERS[ids, :2].astype(np.float32), ids.astype(np.int32), frame in self.legacy)

    def view(self, frame, detection):
        return BoardView(frame, detection.ids, detection.corners, CORNERS[detection.ids])


def _picked_frames(picked):
    return [pick["frame"] for pick in picked.summary["picks"]]


def test_targets_are_spread_evenly_and_the_video_is_read_once_front_to_back():
    take = ScriptedTake(100)
    picked = pick_views(take, "cam", ScriptedDetector(), n_picks=10)
    summary = picked.summary
    assert summary["stride"] == 10 and summary["radius"] == 5 and summary["targets"] == summary["found"] == 10
    assert [pick["target"] for pick in summary["picks"]] == list(range(0, 100, 10))
    # Every frame shows the same number of corners, so each target keeps the frame nearest it: itself.
    assert _picked_frames(picked) == list(range(0, 100, 10)) and [
        view.frame for view in picked.views
    ] == _picked_frames(picked)
    # One pass in order, stopping where the last target's reach ends.
    assert take.requests == [list(range(96))] and summary["frames_scanned"] == 96
    assert summary["frames"] == summary["usable_frames"] == 100 and summary["legacy_layout"] is False
    assert all(pick["found"] and pick["corners"] == 10 and pick["image"] is None for pick in summary["picks"])


def test_each_target_keeps_the_frame_with_the_most_corners_and_the_nearest_on_a_tie():
    script = {
        # More corners beats being nearer the target.
        20: 10, 23: 12,
        # Equal corners at equal distance: the earlier frame.
        28: 15, 32: 15,
        # Equal corners at different distances: the nearer frame.
        39: 12, 43: 12,
        # Halfway between two targets counts for the earlier one.
        55: 20,
    }  # fmt: skip
    picked = pick_views(ScriptedTake(100), "cam", ScriptedDetector(script), n_picks=10)
    frames = _picked_frames(picked)
    assert frames[2] == 23 and frames[3] == 28 and frames[4] == 39 and frames[5] == 55 and frames[6] == 60
    assert picked.summary["picks"][5] == {"target": 50, "found": True, "frame": 55, "corners": 20, "image": None}
    # No frame serves two targets.
    assert len(set(frames)) == len(frames)


def test_frames_with_too_few_corners_or_corners_on_one_line_are_never_picked():
    script = {frame: 0 for frame in range(16, 26)} | {frame: 3 for frame in range(26, 36)}
    script |= {frame: 5 for frame in range(36, 46)} | {frame: 6 for frame in range(46, 56)}
    detector = ScriptedDetector(script, one_line=range(46, 56))
    picked = pick_views(ScriptedTake(100), "cam", detector, n_picks=10, min_corners=6)
    summary = picked.summary
    # Nothing seen, under four corners, under the asked minimum, and a single row of the board.
    for slot in (2, 3, 4, 5):
        assert summary["picks"][slot] == {
            "target": 10 * slot,
            "found": False,
            "frame": None,
            "corners": 0,
            "image": None,
        }
    assert summary["found"] == 6 and summary["min_corners"] == 6 and len(picked.views) == 6
    # With the usual minimum of four, five corners are enough.
    relaxed = pick_views(ScriptedTake(100), "cam", detector, n_picks=10)
    assert relaxed.summary["picks"][4]["found"] and relaxed.summary["picks"][3]["found"] is False


def _view_at(frame, corners, towards=None, reach=0.0):
    """A view of ``corners`` corners about the picture's middle, one of them moved ``reach`` of the way from
    there to the picture's corner in the direction ``towards`` (a sign across, a sign down)."""
    ids = np.array([i // 2 + 7 * (i % 2) for i in range(corners)])
    middle = np.array([319.5, 239.5])
    points = middle + 300.0 * (CORNERS[ids, :2] - CORNERS[ids, :2].mean(axis=0))
    if towards is not None:
        points[0] = middle + reach * middle * np.asarray(towards)
    return BoardView(frame, ids.astype(np.int32), points.astype(np.float32), CORNERS[ids].astype(np.float32))


def test_a_search_for_a_fisheye_solve_also_keeps_the_view_reaching_furthest_into_each_corner_of_the_picture():
    views = {frame: _view_at(frame, 35) for frame in range(40)}
    # The board is dipped into the top-left corner at frames 3 to 5, of which 4 goes deepest, and into the
    # bottom-right at 27 and 28, equally deep. Hanging out of frame, it shows six corners there.
    for frame, reach in ((3, 0.80), (4, 0.90), (5, 0.84)):
        views[frame] = _view_at(frame, 6, (-1, -1), reach)
    views[27], views[28] = _view_at(27, 6, (1, 1), 0.88), _view_at(28, 6, (1, 1), 0.88)
    # A whole board that a target picks reaches furthest into the top-right corner.
    views[20] = _view_at(20, 35, (1, -1), 0.70)

    def searched(**options):
        search = camera_pipeline._Search(40, 4, 1, None, **options)
        for view in views.values():
            search.offer(view, False)
        return search

    search = searched(picture_wh=SIZE)
    picked = search.picked("cam", 5)
    # Each target takes a whole board, as ever: no dip is among them.
    assert [view.frame for view in picked.views] == [0, 10, 20, 30] and all(v.corners == 35 for v in picked.views)
    # Beside them: the deepest frame of the first dip and the earlier of the second's two.
    assert [view.frame for view in search.reaching()] == [4, 27]
    # The summary names what reaches furthest into each corner, a target's pick included; the bottom-left
    # holds no corner further out than the board about the middle shows.
    reach_picks = picked.summary["reach_picks"]
    assert [(pick["corner"], pick["frame"], pick["corners"]) for pick in reach_picks] == [
        ("top_left", 4, 6),
        ("top_right", 20, 35),
        ("bottom_left", 0, 35),
        ("bottom_right", 27, 6),
    ]
    assert [round(pick["reach"], 3) for pick in reach_picks[:2]] == [0.9, 0.7] and reach_picks[2]["reach"] < 0.6
    assert all(pick["image"] is None for pick in reach_picks)
    # The views a solve is given reach nine tenths of the way; the targets' alone, seven.
    reach = camera_pipeline.corner_reach
    assert reach([*picked.views, *search.reaching()], SIZE).max() == pytest.approx(0.9, abs=1e-6)
    assert reach(picked.views, SIZE).max() == pytest.approx(0.7, abs=1e-6)
    # A search that is not told the picture's size keeps the targets' views and no other.
    plain = searched()
    assert plain.reaching() == [] and plain.picked("cam", 5).summary["reach_picks"] == []
    assert [view.frame for view in plain.picked("cam", 5).views] == [0, 10, 20, 30]


def test_a_view_with_no_corner_in_a_quarter_of_the_picture_reaches_nowhere_in_it():
    search = camera_pipeline._Search(10, 1, 1, None, picture_wh=SIZE)
    # Every corner right of the picture's middle and above it.
    view = _view_at(0, 6)
    view.image_points[:] = view.image_points * 0.1 + [400.0, 100.0]
    search.offer(view, False)
    assert [pick["corner"] for pick in search.picked("cam", 5).summary["reach_picks"]] == ["top_right"]
    # The one view is the target's own pick, so nothing is kept beside it.
    assert search.reaching() == []


def test_a_scan_for_a_lens_model_offers_only_the_views_its_solver_can_use():
    def picked(model, min_corners):
        take, search = ScriptedTake(20), camera_pipeline._Search(20, 2, 1, None)
        # Frames 0 to 9 show one row of the board and one corner of the next; frame 3 shows four corners.
        detector = ScriptedDetector({3: 4, 14: 12}, default=8, thin=range(10))
        camera_pipeline._scan(take, "cam", detector, [search], min_corners, None, model)
        return _picked_frames(search.picked("cam", min_corners))

    # A pose needs no more than corners off one line, and the radial-tangential solver no more than a pose.
    assert picked(None, 4) == [0, 14] and picked(PINHOLE, 4) == [0, 14]
    # The fisheye solver cannot use a line of corners with one beside it: the first target finds no frame.
    assert picked(FISHEYE, 5) == [None, 14]


def test_only_usable_frames_are_read_and_targets_are_spread_along_them_in_order():
    usable = np.zeros(100, dtype=bool)
    usable[[*range(40, 60), *range(80, 100)]] = True
    usable[45] = False
    take = ScriptedTake(100)
    picked = pick_views(take, "cam", ScriptedDetector(), n_picks=13, usable=usable)
    summary = picked.summary
    # Thirty-nine usable frames, three places apart: a stretch that is not usable costs no targets.
    assert summary["usable_frames"] == 39 and summary["stride"] == 3 and summary["radius"] == 1
    # The last usable frame lies beyond the last target's reach, so it is not even read.
    assert take.requests == [[int(frame) for frame in np.flatnonzero(usable)[:-1]]]
    assert [pick["target"] for pick in summary["picks"]] == [int(frame) for frame in np.flatnonzero(usable)[::3]]
    assert set(_picked_frames(picked)) <= set(np.flatnonzero(usable).tolist()) and summary["found"] == 13


def test_a_take_with_no_usable_frame_has_no_targets_and_reads_nothing():
    take = ScriptedTake(50)
    picked = pick_views(take, "cam", ScriptedDetector(), usable=np.zeros(50, dtype=bool))
    assert picked.views == [] and picked.summary["targets"] == picked.summary["found"] == 0
    assert picked.summary["picks"] == [] and take.requests == [[]] and picked.summary["usable_frames"] == 0


def test_a_take_shorter_than_the_pick_count_makes_every_frame_its_own_target():
    picked = pick_views(ScriptedTake(5), "cam", ScriptedDetector())
    assert (
        picked.summary["stride"] == 1
        and picked.summary["radius"] == 1
        and _picked_frames(picked) == [0, 1, 2, 3, 4]
    )
    assert DEFAULT_PICKS == 30


def test_a_scan_step_looks_at_every_nth_frame_only():
    take = ScriptedTake(100)
    picked = pick_views(take, "cam", ScriptedDetector(), n_picks=10, scan_step=4)
    assert take.requests == [list(range(0, 96, 4))] and picked.summary["scan_step"] == 4
    assert picked.summary["frames_scanned"] == 24 and picked.summary["found"] == 10
    assert _picked_frames(picked) == [0, 8, 20, 28, 40, 48, 60, 68, 80, 88]
    # A step wider than the windows leaves some targets without a frame.
    sparse = pick_views(ScriptedTake(100), "cam", ScriptedDetector(), n_picks=50, scan_step=7)
    assert sparse.summary["found"] < sparse.summary["targets"] == 50


def test_progress_is_reported_at_most_once_per_percent_and_ends_at_one():
    calls = []
    pick_views(
        ScriptedTake(2000),
        "cam",
        ScriptedDetector(),
        progress=lambda fraction, message: calls.append((fraction, message)),
    )
    fractions = [fraction for fraction, _ in calls]
    assert len(calls) == 101 and fractions == sorted(fractions) and fractions[-1] == 1.0
    assert calls[-1][1] == "Looking for the board: frame 2000 of 2000"


def test_a_board_found_by_the_legacy_layout_is_noted_in_the_summary():
    picked = pick_views(ScriptedTake(20), "cam", ScriptedDetector(legacy=[7]), n_picks=10)
    assert picked.summary["legacy_layout"] is False
    picked = pick_views(ScriptedTake(20), "cam", ScriptedDetector(legacy=[6]), n_picks=10)
    assert picked.summary["legacy_layout"] is True


@pytest.mark.parametrize("options", [{"n_picks": 0}, {"scan_step": 0}])
def test_a_pick_count_or_scan_step_below_one_is_refused(options):
    with pytest.raises(ValueError, match="n_picks and scan_step must be at least 1"):
        pick_views(ScriptedTake(10), "cam", ScriptedDetector(), **options)


def test_real_frames_are_picked_through_the_real_take_and_detector(episode):
    picked = pick_views(CalibrationTake(episode), CAMERA, BoardDetector(SPEC), n_picks=6, scan_step=2)
    assert picked.summary["stride"] == 10 and picked.summary["found"] == 6 and len(picked.views) == 6
    assert all(view.corners >= 30 and view.spans_plane for view in picked.views)
    assert all(abs(pick["frame"] - pick["target"]) <= 5 for pick in picked.summary["picks"])


def test_a_full_run_recovers_the_camera_and_where_it_sits_on_the_headset(episode, caplog):
    before = tree_snapshot(episode.parent)
    progress = []
    with caplog.at_level(logging.INFO, logger="isaaccapture.egocap.camera_pipeline"):
        result = _run(episode, progress=lambda fraction, message: progress.append((fraction, message)))
    # Nothing was written: not into the take, and not beside it.
    assert tree_snapshot(episode.parent) == before

    # Rendered without lens distortion, so the camera matrix is recovered and the distortion is near none.
    assert np.abs(np.asarray(result.intrinsics["K"]) - K_TRUE).max() < 1.5
    assert result.intrinsics["rms_calibrate_camera"] < 0.3 and result.intrinsics["num_views_used"] >= 28
    assert intrinsics_from_record(json.loads(json.dumps(result.intrinsics)), "x.json").image_size_wh == SIZE
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5
    assert result.extrinsics["invert_head"] is False and result.extrinsics["n_views"] >= 25
    # No lag search was asked for: the record says which lag it used and that nothing was searched.
    assert result.extrinsics["camera_latency_s"] == 0.0 and result.extrinsics["camera_latency_search"] is None
    # The headset kept its position throughout, and the record says so, and which tracking the poses are from.
    assert result.extrinsics["head_tracking"] == {
        "lost": 0,
        "first_lost_s": None,
        "tracked_s": pytest.approx(2.0, abs=0.04),
        "sound_s": pytest.approx(2.0, abs=0.04),
        "lost_s": 0.0,
        "stretches": 1,
        "lowest_mm_per_degree": None,
        "median_mm_per_degree": None,
    }
    assert result.extrinsics["pose_source"] == "openxr"
    assert not any(line.startswith("Camera lag") for line in result.log)

    assert result.camera == CAMERA and result.mode == "both"
    assert result.grade["overall"] == "excellent" and result.grade["feedback"] == []
    assert result.grade["intrinsics"]["installable"] and result.grade["extrinsics"]["installable"]
    assert result.picks["targets"] == result.picks["found"] == 30 and result.picks["usable_frames"] == FRAMES
    for record in (result.intrinsics, result.extrinsics):
        assert record["camera"] == CAMERA
        stamp = datetime.fromisoformat(record["calibrated_at"])
        assert stamp.utcoffset() is not None and abs((datetime.now().astimezone() - stamp).total_seconds()) < 120
    # The record says how far out the lens was seen, and where the picture's own corners lie under it.
    seen, corner = result.intrinsics["max_field_angle_deg"], result.intrinsics["picture_corner_angle_deg"]
    assert 20.0 < seen < corner < 45.0 and result.intrinsics["model"] == "pinhole"
    assert result.grade["intrinsics"]["field_angle_deg"] == {"seen": seen, "picture_corner": corner}

    record = result.to_record()
    assert json.loads(json.dumps(record)) == record
    assert list(record) == [
        "camera",
        "mode",
        "intrinsics",
        "extrinsics",
        "grade",
        "picks",
        "log",
        "extrinsics_problem",
    ]
    assert result.extrinsics_problem is None and record["extrinsics_problem"] is None

    assert result.log[0] == "head_camera: 60 frames of 640x480."
    assert result.log[1:3] == ["Head tracking covers 60 of the frames.", NO_WINDOW]
    del result.log[2]
    assert result.log[2] == "Board found near 30 of 30 targets."
    assert result.log[3].startswith("Intrinsics: RMS 0.") and result.log[3].endswith("graded excellent.")
    assert result.log[4] == result.grade["intrinsics"]["field_of_view"]
    assert result.log[4] == (
        f"Corners seen out to {seen:.0f} degrees from the axis; the picture's corners lie at {corner:.0f} degrees."
    )
    assert result.log[5].startswith("Extrinsics: best solver ") and "head poses as recorded" in result.log[5]
    assert result.log[6].startswith("Camera on the headset: +") and result.log[6].endswith(" mm up.")
    assert result.log[7:] == ["Overall: excellent."]
    assert [entry.getMessage() for entry in caplog.records if entry.getMessage() != NO_WINDOW] == result.log

    fractions = [fraction for fraction, _ in progress]
    assert fractions == sorted(fractions) and 0 < fractions[0] < 0.05
    assert progress[-3:] == [(0.85, "Solving the intrinsics"), (0.925, "Solving the extrinsics"), (1.0, "Done")]


def test_a_review_folder_receives_the_search_the_records_and_every_picked_frame_with_its_corners(
    episode, tmp_path
):
    before = tree_snapshot(episode)
    work = tmp_path / "review" / "run"
    result = _run(episode, work_dir=work)
    assert tree_snapshot(episode) == before
    picks = json.loads((work / PICKS_FILE).read_text())
    images = sorted(path.name for path in work.glob("*.jpg"))
    assert picks == result.picks and picks["targets"] == 30 and len(images) == picks["found"] == 30
    assert [pick["image"] for pick in picks["picks"]] == [
        f"pick_{pick['frame']:05d}.jpg" for pick in picks["picks"]
    ]
    assert sorted(path.name for path in work.iterdir()) == sorted(
        [*images, PICKS_FILE, INTRINSICS_FILE, EXTRINSICS_FILE, SUMMARY_FILE]
    )
    assert json.loads((work / INTRINSICS_FILE).read_text()) == result.intrinsics
    assert json.loads((work / EXTRINSICS_FILE).read_text()) == result.extrinsics
    assert json.loads((work / SUMMARY_FILE).read_text()) == {
        "camera": CAMERA,
        "mode": "both",
        "grade": result.grade,
        "log": result.log,
        "extrinsics_problem": None,
    }
    # A saved pick is the video's frame with green corner marks drawn over it.
    frame_index = picks["picks"][4]["frame"]
    saved = cv2.imread(str(work / picks["picks"][4]["image"]))
    ((_, raw),) = CalibrationTake(episode).frames(CAMERA, [frame_index])
    assert saved.shape == raw.shape
    greener = saved[..., 1].astype(int) - saved[..., 2].astype(int) > 80
    assert greener.sum() > 200 and not (raw[..., 1].astype(int) - raw[..., 2].astype(int) > 80).any()


AROUND_THE_TAKE = "The review folder cannot be the take itself, inside it or around it."
INSIDE_THE_SESSION = (
    "The review folder cannot be inside the recorded session the take belongs to. Name a folder outside the "
    "session."
)


def test_a_review_folder_that_is_the_take_inside_it_or_around_it_is_refused_before_anything_is_written(
    episode, tmp_path
):
    before = tree_snapshot(episode.parent)
    link = tmp_path / "link_to_take"
    link.symlink_to(episode, target_is_directory=True)
    for work in (episode, episode / "calibration", episode.parent, episode.parent.parent, link, link / "review"):
        with pytest.raises(CalibrationError) as refused:
            _run(episode, mode="intrinsic", work_dir=work)
        assert str(refused.value) == AROUND_THE_TAKE
    assert tree_snapshot(episode.parent) == before
    # A folder outside the recorded session is fine.
    _run(episode, mode="intrinsic", work_dir=tmp_path / "beside", scan_step=3)
    assert (tmp_path / "beside" / PICKS_FILE).is_file() and tree_snapshot(episode.parent) == before


def test_a_review_folder_inside_the_recorded_session_beside_the_take_is_refused_before_anything_is_written(
    tmp_path,
):
    take = _session_take(tmp_path, "episode_0", frames=5, tracking=False)
    other = _session_take(tmp_path, "episode_1", frames=5, tracking=False)
    session = take.parent
    link = tmp_path / "link_to_session"
    link.symlink_to(session, target_is_directory=True)
    before = tree_snapshot(session)
    # A new folder in the session, another take recorded in it, a folder inside that one, and the same
    # reached through a link: each would put derived files into the raw recording.
    for work in (session / "review", other, other / "review", session / "a" / "b", link / "review"):
        with pytest.raises(CalibrationError) as refused:
            _run(take, mode="intrinsic", work_dir=work)
        assert str(refused.value) == INSIDE_THE_SESSION and str(tmp_path) not in str(refused.value)
    assert tree_snapshot(session) == before and sorted(path.name for path in session.iterdir()) == [
        "episode_0",
        "episode_1",
    ]
    # The session itself is around the take, and is refused as that.
    with pytest.raises(CalibrationError, match="cannot be the take itself, inside it or around it"):
        _run(take, mode="intrinsic", work_dir=link)
    # Beside the session is outside it.
    _run(take, mode="intrinsic", work_dir=tmp_path / "session_review")
    assert (tmp_path / "session_review" / INTRINSICS_FILE).is_file() and tree_snapshot(session) == before


def test_a_review_folder_that_already_holds_files_is_refused_and_left_as_it_was(episode, tmp_path):
    work = tmp_path / "review"
    first = _run(episode, work_dir=work, scan_step=2)
    assert first.extrinsics is not None and (work / EXTRINSICS_FILE).is_file()
    kept = tree_snapshot(work)
    # A second run, of the intrinsics alone, would leave the first run's extrinsics beside its own summary.
    with pytest.raises(CalibrationError) as refused:
        _run(episode, mode="intrinsic", work_dir=work, scan_step=3)
    assert str(refused.value) == (
        "The review folder review already holds files. Name a new or an empty folder: review files are never "
        "replaced."
    )
    assert str(tmp_path) not in str(refused.value) and tree_snapshot(work) == kept
    # A folder that is there and empty is as good as a new one.
    empty = tmp_path / "empty"
    empty.mkdir()
    _run(episode, mode="intrinsic", work_dir=empty, scan_step=3)
    assert (empty / SUMMARY_FILE).is_file() and not (empty / EXTRINSICS_FILE).exists()
    # A file where the folder should be holds something too.
    occupied = tmp_path / "notes.txt"
    occupied.write_text("kept")
    with pytest.raises(CalibrationError, match="The review folder notes.txt already holds files"):
        _run(episode, mode="intrinsic", work_dir=occupied)
    assert occupied.read_text() == "kept"


def test_a_run_that_failed_after_the_search_has_used_its_review_folder(tmp_path):
    blank = _session_take(tmp_path, "blank", frames=6, show_board=False, tracking=False)
    with pytest.raises(CalibrationError, match="was not found in any frame"):
        _run(blank, mode="intrinsic", work_dir=tmp_path / "review")
    assert [path.name for path in (tmp_path / "review").iterdir()] == [PICKS_FILE]
    with pytest.raises(CalibrationError, match="The review folder review already holds files"):
        _run(blank, mode="intrinsic", work_dir=tmp_path / "review")


def test_what_is_no_recorded_take_is_refused_as_that_whatever_review_folder_is_named(tmp_path):
    (tmp_path / "empty").mkdir()
    for work in (tmp_path / "review", tmp_path / "empty" / "review", tmp_path):
        with pytest.raises(CalibrationError) as refused:
            _run(tmp_path / "empty", mode="intrinsic", work_dir=work)
        assert str(refused.value) == "the take could not be opened: it is not a recorded episode"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["empty"]


def test_an_intrinsics_only_run_needs_no_tracking_and_says_how_far_out_the_lens_was_seen(tmp_path):
    take = _session_take(tmp_path, frames=24, tracking=False)
    work = tmp_path / "review"
    result = _run(take, mode="intrinsic", work_dir=work)
    assert result.extrinsics is None and result.grade["extrinsics"] is None and result.mode == "intrinsic"
    # Extrinsics that were never asked for are not a problem.
    assert result.extrinsics_problem is None
    line = result.grade["intrinsics"]["field_of_view"]
    assert line.startswith("Corners seen out to ") and line.endswith(" degrees.")
    assert result.log == [
        "head_camera: 24 frames of 640x480.",
        "Board found near 24 of 24 targets.",
        result.log[2],
        line,
        "Overall: excellent.",
    ]
    assert result.grade["feedback"] == [] and "max_usable_alpha" not in result.intrinsics
    assert not (work / EXTRINSICS_FILE).exists() and (work / INTRINSICS_FILE).is_file()
    assert json.loads((work / INTRINSICS_FILE).read_text())["max_field_angle_deg"] == pytest.approx(
        result.intrinsics["max_field_angle_deg"]
    )


def test_an_extrinsics_only_run_solves_against_the_installed_intrinsics(episode, tmp_path):
    work = tmp_path / "review"
    result = _run(episode, mode="extrinsic", installed_intrinsics=INSTALLED, work_dir=work)
    assert result.intrinsics is None and result.grade["intrinsics"] is None
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and result.grade["overall"] == "excellent"
    assert not (work / INTRINSICS_FILE).exists() and (work / EXTRINSICS_FILE).is_file()
    # No intrinsics were solved, so nothing is said of them or of how far out their lens was seen.
    assert not any(line.startswith(("Intrinsics", "Corners seen", "Field of view")) for line in result.log)


def test_each_solved_record_states_what_made_it_its_grade_and_the_rule_it_is_installed_under(episode, tmp_path):
    work = tmp_path / "review"
    result = _run(episode, work_dir=work)
    for part, record in (("intrinsics", result.intrinsics), ("extrinsics", result.extrinsics)):
        stated = provenance.read(record)
        assert (stated["schema_version"], stated["software"], stated["tool"]) == (
            1,
            "egocap",
            "camera_calibration",
        )
        assert stated["version"] == provenance.software_version()
        # The grade and the rule are the ones the result reports, so the file and the page say the same.
        assert stated["grade"] == result.grade[part]["grade"]
        assert stated["install_rule"] == result.grade[part]["install_rule"]
        # Not yet installed, so nothing says from when it stands.
        assert stated["valid_from"] is None and "validity" not in record["provenance"]
    # The copies left for review are the records, statements included.
    assert json.loads((work / INTRINSICS_FILE).read_text())["provenance"] == result.intrinsics["provenance"]
    assert json.loads((work / EXTRINSICS_FILE).read_text())["provenance"] == result.extrinsics["provenance"]
    # A position solved alone is graded alone, and its rule names no intrinsics.
    alone = _run(episode, mode="extrinsic", installed_intrinsics=INSTALLED).extrinsics
    assert provenance.read(alone)["install_rule"] == "Extrinsics are installed unless graded bad."


def test_an_extrinsics_only_run_without_usable_installed_intrinsics_is_refused(episode):
    with pytest.raises(CalibrationError) as refused:
        _run(episode, mode="extrinsic")
    assert str(refused.value) == (
        "Solving only the extrinsics needs the camera's installed intrinsics, and there are none. "
        "Calibrate the intrinsics first."
    )
    other_size = Intrinsics(K=K_TRUE, dist=NO_DISTORTION, image_size_wh=(1280, 720), record={})
    with pytest.raises(CalibrationError) as refused:
        _run(episode, mode="extrinsic", installed_intrinsics=other_size)
    assert str(refused.value) == (
        "The installed intrinsics are for a 1280x720 image but this take is 640x480. "
        "Calibrate the intrinsics again at this size."
    )


def test_head_poses_stored_the_other_way_round_are_found_out_and_inverted(tmp_path):
    write_episode(tmp_path / "episode", frames=30, invert_head=True)
    result = _run(tmp_path / "episode")
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert result.extrinsics["invert_head"] is True and millimeters < 3.0 and degrees < 0.5
    assert "head poses inverted" in result.log[6]


def test_the_cameras_latency_is_taken_off_its_frame_times_before_head_poses_are_looked_up(tmp_path):
    write_episode(tmp_path / "episode", frames=30, camera_latency_s=0.05)
    result = _run(tmp_path / "episode", camera_latency_s=0.05)
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and result.extrinsics_problem is None
    assert result.extrinsics["camera_latency_s"] == 0.05 and result.extrinsics["camera_latency_search"] is None
    # Left in, the latency pairs every frame with the head pose of a moment later: nothing agrees any more.
    with pytest.raises(CalibrationError, match="The board seemed to move"):
        _run(tmp_path / "episode", mode="extrinsic", installed_intrinsics=INSTALLED)


@pytest.mark.parametrize("latency_search_s", [None, 0.03])
def test_the_position_says_which_tracking_latency_its_lag_was_measured_under_when_the_take_states_it(
    tmp_path, latency_search_s
):
    write_episode(tmp_path / "episode", frames=30)
    options = {"mode": "extrinsic", "installed_intrinsics": INSTALLED, "latency_search_s": latency_search_s}
    # A take from a recorder that leaves no timing evidence: the lag stands as it is, tied to nothing.
    assert "tracking_latency_s" not in _run(tmp_path / "episode", **options).extrinsics

    timing = {"event_time": {"pico_controller": {"meaning": "host_poll_minus_latency", "latency_s": 0.0625}}}
    zarr.open_group(str(tmp_path / "episode"), mode="r+").attrs.update({"timing": timing})
    stated = _run(tmp_path / "episode", **options).extrinsics
    assert stated["tracking_latency_s"] == 0.0625 and stated["camera_latency_s"] == 0.0


def test_a_run_of_both_parts_keeps_its_intrinsics_when_the_extrinsics_cannot_be_solved(tmp_path):
    take = _session_take(tmp_path, frames=30, camera_latency_s=0.05)
    progress = []
    work = tmp_path / "review"
    # The latency is left in, so the head poses do not belong to the frames and the hand-eye solve fails.
    result = _run(take, work_dir=work, progress=lambda fraction, message: progress.append(message))
    assert result.extrinsics is None and result.grade["extrinsics"] is None
    assert result.extrinsics_problem.startswith("The board seemed to move: only ")
    assert str(tmp_path) not in result.extrinsics_problem
    # The intrinsics are whole, stamped, and graded on their own.
    assert (
        np.abs(np.asarray(result.intrinsics["K"]) - K_TRUE).max() < 1.5 and result.intrinsics["camera"] == CAMERA
    )
    assert result.grade["overall"] == result.grade["intrinsics"]["grade"] == "excellent"
    assert result.grade["intrinsics"]["installable"] is True
    assert result.log[1].startswith("Head tracking covers ")
    assert result.log[-2:] == [f"Extrinsics were not solved: {result.extrinsics_problem}", "Overall: excellent."]
    assert not any(line.startswith("Extrinsics: best solver") for line in result.log)
    assert progress[-3:] == ["Solving the intrinsics", "Solving the extrinsics", "Done"]
    record = result.to_record()
    assert json.loads(json.dumps(record)) == record and record["extrinsics_problem"] == result.extrinsics_problem
    summary = json.loads((work / SUMMARY_FILE).read_text())
    assert summary["extrinsics_problem"] == result.extrinsics_problem and summary["log"] == result.log
    assert (work / INTRINSICS_FILE).is_file() and not (work / EXTRINSICS_FILE).exists()


@pytest.mark.parametrize(
    "episode_options, problem",
    [
        (
            {"tracking": False},
            "The take has no head tracking at the camera's frames. Check the headset and the controllers were on "
            "and tracked, and record again.",
        ),
        (
            {"static_head": True},
            "The headset hardly moved during the take, so the camera's place on it cannot be solved. Record again "
            "while moving and turning your head around the board. If you did move, check the headset was tracked.",
        ),
    ],
)
def test_a_run_of_both_parts_still_solves_intrinsics_when_the_head_was_not_tracked_or_did_not_move(
    tmp_path, episode_options, problem
):
    write_episode(tmp_path / "episode", frames=12, **episode_options)
    progress = []
    result = _run(tmp_path / "episode", progress=lambda fraction, message: progress.append(message))
    assert result.extrinsics is None and result.extrinsics_problem == problem
    assert result.intrinsics["num_views_used"] == 12 and result.grade["overall"] == "excellent"
    # No head pose was usable, so every frame was open to the search and the extrinsics were never attempted.
    assert result.picks["usable_frames"] == 12 and "Solving the extrinsics" not in progress
    assert result.log == [
        "head_camera: 12 frames of 640x480.",
        "Board found near 12 of 12 targets.",
        result.log[2],
        result.grade["intrinsics"]["field_of_view"],
        f"Extrinsics were not solved: {problem}",
        "Overall: excellent.",
    ]
    # Asked for the extrinsics alone, the same take has nothing to return and fails as before.
    with pytest.raises(CalibrationError) as refused:
        _run(tmp_path / "episode", mode="extrinsic", installed_intrinsics=INSTALLED)
    assert str(refused.value) == problem


def test_a_run_of_both_parts_that_cannot_solve_its_intrinsics_still_fails(tmp_path):
    write_episode(tmp_path / "episode", frames=3, tracking=False)
    with pytest.raises(CalibrationError, match="Only 3 usable views of the board were found"):
        _run(tmp_path / "episode")
    write_episode(tmp_path / "blank", frames=6, show_board=False, static_head=True)
    with pytest.raises(CalibrationError, match="The board was not found in any frame"):
        _run(tmp_path / "blank")


def test_frames_inside_a_hole_in_the_tracking_are_not_used_for_extrinsics(tmp_path):
    write_episode(tmp_path / "episode", frames=FRAMES, tracking_hole=(20, 40))
    assert 21 / 30.0 > MAX_TRACKING_GAP_S
    result = _run(tmp_path / "episode", mode="extrinsic", installed_intrinsics=INSTALLED)
    assert result.log[1] == "Head tracking covers 39 of the frames." and result.picks["usable_frames"] == 39
    picked = [pick["frame"] for pick in result.picks["picks"]]
    assert picked == [*range(0, 20), *range(41, 60)]
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and result.extrinsics["invert_head"] is False


def test_a_board_printed_in_the_legacy_layout_calibrates_and_is_noted(tmp_path):
    write_episode(tmp_path / "episode", frames=12, tracking=False, legacy=True)
    result = _run(tmp_path / "episode", mode="intrinsic")
    assert result.picks["legacy_layout"] is True and result.grade["overall"] == "excellent"
    assert result.log[1] == "Board found near 12 of 12 targets (printed in the legacy layout)."


@pytest.mark.parametrize(
    "episode_options, mode, message",
    [
        (
            {"tracking": False},
            "extrinsic",
            "The take has no head tracking at the camera's frames. Check the headset and the controllers were on "
            "and tracked, and record again.",
        ),
        (
            {"static_head": True},
            "extrinsic",
            "The headset hardly moved during the take, so the camera's place on it cannot be solved. Record again "
            "while moving and turning your head around the board. If you did move, check the headset was tracked.",
        ),
        (
            {"show_board": False},
            "intrinsic",
            "The board was not found in any frame of head_camera. Check it is the 8x6 DICT_4X4_50 board, and that "
            "it is in view, sharp and well lit.",
        ),
        (
            {"frames": 3},
            "intrinsic",
            "Only 3 usable views of the board were found and at least 4 are needed. Record again, showing the "
            "board for longer and from more angles.",
        ),
        (
            {"frames": 2},
            "extrinsic",
            "Only 2 views gave a pose of the board and at least 3 are needed. Record again, keeping the board in "
            "view for longer.",
        ),
    ],
)
def test_a_take_that_cannot_be_calibrated_fails_with_one_error_type_and_a_message_for_the_operator(
    tmp_path, episode_options, mode, message
):
    episode_options.setdefault("frames", 8)
    write_episode(tmp_path / "episode", **episode_options)
    before = tree_snapshot(tmp_path)
    with pytest.raises(CalibrationError) as refused:
        _run(tmp_path / "episode", mode=mode, installed_intrinsics=INSTALLED)
    assert str(refused.value) == message and str(tmp_path) not in str(refused.value)
    assert tree_snapshot(tmp_path) == before


def test_a_camera_or_a_take_that_is_not_there_fails_the_same_way(episode, tmp_path):
    with pytest.raises(CalibrationError) as refused:
        run_camera_calibration(episode, "wrist_camera", mode="intrinsic", spec=SPEC)
    assert str(refused.value) == "camera 'wrist_camera' is not in this take"
    with pytest.raises(CalibrationError) as refused:
        _run(tmp_path / "nowhere")
    assert str(refused.value) == "the take could not be opened: it is not a recorded episode"


def test_a_take_that_fails_after_the_search_still_leaves_the_search_for_review(tmp_path):
    blank = _session_take(tmp_path, "blank", frames=6, show_board=False, tracking=False)
    with pytest.raises(CalibrationError, match="was not found in any frame"):
        _run(blank, mode="intrinsic", work_dir=tmp_path / "review_blank")
    picks = json.loads((tmp_path / "review_blank" / PICKS_FILE).read_text())
    assert picks["found"] == 0 and picks["targets"] == 6 and all(not pick["found"] for pick in picks["picks"])
    assert [path.name for path in (tmp_path / "review_blank").iterdir()] == [PICKS_FILE]

    short = _session_take(tmp_path, "short", frames=3, tracking=False)
    with pytest.raises(CalibrationError, match="Only 3 usable views"):
        _run(short, mode="intrinsic", work_dir=tmp_path / "review_short")
    assert sorted(path.name for path in (tmp_path / "review_short").iterdir()) == [
        "pick_00000.jpg",
        "pick_00001.jpg",
        "pick_00002.jpg",
        PICKS_FILE,
    ]


def test_the_board_the_run_looks_for_is_the_one_it_is_given(episode):
    # The station's default board is not the one in this take.
    with pytest.raises(CalibrationError) as refused:
        run_camera_calibration(episode, CAMERA, mode="intrinsic", scan_step=6)
    assert "Check it is the 14x9 DICT_5X5_1000 board" in str(refused.value)
    result = _run(episode, mode="intrinsic", spec=BoardSpec.from_record(SPEC.to_record()), n_picks=8, scan_step=2)
    assert result.picks["stride"] == 7 and result.picks["scan_step"] == 2 and 4 <= result.picks["found"] <= 9
    assert result.intrinsics["charuco_squares"] == [8, 6] and result.intrinsics["aruco_dict"] == "DICT_4X4_50"


@pytest.mark.parametrize("mode", ["", "intrinsics", "all", None])
def test_an_unknown_mode_is_refused(episode, mode):
    with pytest.raises(ValueError, match="mode must be one of both, intrinsic, extrinsic"):
        _run(episode, mode=mode)


@pytest.mark.parametrize("shift_s, when", [(0.02, "20 ms before"), (-0.02, "20 ms after")])
def test_a_lag_search_recovers_a_camera_whose_frame_times_are_off_and_solves_well_where_it_solved_badly(
    tmp_path, shift_s, when
):
    # The frames are stamped two hundredths of a second away from when they were taken.
    write_episode(tmp_path / "episode", frames=FRAMES, camera_latency_s=shift_s)
    as_recorded = _run(tmp_path / "episode", mode="extrinsic", installed_intrinsics=INSTALLED)
    assert _extrinsics_error(as_recorded.extrinsics)[0] > 10.0 and as_recorded.grade["overall"] == "bad"

    progress = []
    searched = _run(
        tmp_path / "episode",
        mode="extrinsic",
        installed_intrinsics=INSTALLED,
        latency_search_s=0.05,
        progress=lambda fraction, message: progress.append((fraction, message)),
    )
    millimeters, degrees = _extrinsics_error(searched.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and searched.grade["overall"] == "excellent"
    search = searched.extrinsics["camera_latency_search"]
    assert abs(searched.extrinsics["camera_latency_s"] - shift_s) <= 0.01 + 1e-9
    assert search["adopted"] is True and search["best_s"] == searched.extrinsics["camera_latency_s"]
    assert search["given_s"] == 0.0 and search["half_range_s"] == 0.05 and search["step_s"] == 0.01
    assert search["spread_at_given_m"] > 10 * search["spread_at_best_m"]
    # After the lines on the frames, the tracking and the search for the board.
    lag_line = searched.log[4]
    assert lag_line.startswith(f"Camera lag: frames taken {when} their recorded times give the stillest board (")
    assert lag_line.endswith(f" mm against {1000 * search['spread_at_given_m']:.1f} mm).")
    assert searched.log[5].startswith("Extrinsics: best solver ")
    fractions = [fraction for fraction, _ in progress]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    messages = [message for _, message in progress]
    assert messages[-13:] == [
        "Solving the extrinsics",
        *(f"Trying camera lags: {done} of 11" for done in range(1, 12)),
        "Done",
    ]
    assert json.loads(json.dumps(searched.to_record())) == searched.to_record()


def test_a_lag_search_leaves_a_camera_whose_frame_times_are_right_as_it_was_given(episode):
    plain = _run(episode, mode="extrinsic", installed_intrinsics=INSTALLED)
    searched = _run(episode, mode="extrinsic", installed_intrinsics=INSTALLED, latency_search_s=0.05)
    search = searched.extrinsics["camera_latency_search"]
    assert searched.extrinsics["camera_latency_s"] == 0.0 and search["adopted"] is False
    assert search["best_s"] == 0.0 and search["spread_at_given_m"] == search["spread_at_best_m"]
    # The solution is the one found without searching.
    assert searched.extrinsics["T_headset_camera"] == plain.extrinsics["T_headset_camera"]
    assert searched.log[4] == "Camera lag: no clearly better lag found within 50 ms either way."


def test_a_lag_search_solves_a_take_that_cannot_be_solved_at_the_given_lag(tmp_path):
    write_episode(tmp_path / "episode", frames=30, camera_latency_s=0.05)
    assert _run(tmp_path / "episode").extrinsics_problem.startswith("The board seemed to move")
    result = _run(tmp_path / "episode", latency_search_s=0.1)
    search = result.extrinsics["camera_latency_search"]
    assert result.extrinsics_problem is None and result.extrinsics["camera_latency_s"] == 0.05
    assert search["spread_at_given_m"] is None and search["adopted"] is True and search["best_s"] == 0.05
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and result.grade["overall"] == "excellent"
    lag_line = next(line for line in result.log if line.startswith("Camera lag"))
    assert lag_line.startswith(
        "Camera lag: frames taken 50 ms before their recorded times give the stillest board"
    )
    assert lag_line.endswith(" mm; unsolvable as recorded).")
    # The search is centred on the lag that was given, and reports lags as wholes, not as offsets from it.
    centred = _run(tmp_path / "episode", camera_latency_s=0.03, latency_search_s=0.03)
    search = centred.extrinsics["camera_latency_search"]
    assert (
        search["given_s"] == 0.03 and search["best_s"] == 0.05 and centred.extrinsics["camera_latency_s"] == 0.05
    )


def test_a_lag_search_that_finds_nothing_solvable_reports_the_failure_at_the_given_lag(tmp_path):
    write_episode(tmp_path / "episode", frames=30, camera_latency_s=0.3)
    result = _run(tmp_path / "episode", latency_search_s=0.02)
    assert result.extrinsics is None and result.intrinsics is not None
    assert result.extrinsics_problem.startswith("The board seemed to move")
    with pytest.raises(CalibrationError, match="The board seemed to move"):
        _run(tmp_path / "episode", mode="extrinsic", installed_intrinsics=INSTALLED, latency_search_s=0.02)


def test_an_intrinsics_only_run_ignores_a_lag_search(episode):
    result = _run(episode, mode="intrinsic", latency_search_s=0.2, scan_step=3)
    assert result.extrinsics is None and result.extrinsics_problem is None
    assert not any(line.startswith("Camera lag") for line in result.log)


@pytest.mark.parametrize("mode", ["both", "intrinsic", "extrinsic"])
@pytest.mark.parametrize("latency_search_s", [0, 0.0, -0.05, float("nan")])
def test_a_lag_search_range_that_is_not_more_than_zero_is_refused(episode, mode, latency_search_s):
    with pytest.raises(ValueError, match="latency_search_s must be more than 0") as refused:
        _run(episode, mode=mode, installed_intrinsics=INSTALLED, latency_search_s=latency_search_s)
    assert not isinstance(refused.value, CalibrationError)


# --- head tracking that covers part of the take ----------------------------------------------------------------

NOT_SEEN_TRACKED = (
    "The board was not seen in any frame that has head tracking. Keep the headset and both controllers tracked "
    "while the board is in view, and record again."
)


def test_a_run_of_both_parts_solves_its_intrinsics_from_every_frame_when_tracking_covers_part_of_the_take(
    tmp_path,
):
    # Tracked for the first third of the take only, with the board in view throughout.
    take = _session_take(tmp_path, frames=FRAMES, tracking_hole=(20, 59))
    work = tmp_path / "review"
    result = _run(take, work_dir=work)
    assert result.log[1:3] == ["Head tracking covers 20 of the frames.", NO_WINDOW]
    assert result.log[3] == "Board found near 30 of 30 targets."
    assert (
        result.log[4]
        == "For the extrinsics, board found near 20 of 20 targets among the frames with head tracking."
    )
    # The intrinsics need no head pose: their views are spread over the whole take.
    picks = result.picks
    assert picks["usable_frames"] == FRAMES and picks["found"] == 30
    assert [pick["target"] for pick in picks["picks"]] == list(range(0, FRAMES, 2))
    assert all(abs(pick["frame"] - pick["target"]) <= 1 for pick in picks["picks"])
    assert result.intrinsics["num_views_used"] == 30 and result.grade["intrinsics"]["grade"] == "excellent"
    # The extrinsics are solved from views of their own, picked over the tracked frames alone.
    position = picks["extrinsics_search"]
    assert position["usable_frames"] == 20 and position["found"] == position["targets"] == 20
    assert result.extrinsics["used_frames"] == list(range(20)) and result.extrinsics_problem is None
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and result.grade["overall"] == "excellent"
    # Both sets are saved for review: every picked frame once, named in the summary that picked it.
    saved = json.loads((work / PICKS_FILE).read_text())
    assert saved == picks and json.loads(json.dumps(result.to_record())) == result.to_record()
    images = {pick["image"] for pick in (*saved["picks"], *saved["extrinsics_search"]["picks"])}
    assert images == {path.name for path in work.glob("*.jpg")} and len(images) == 40
    assert "pick_00001.jpg" in images and "pick_00058.jpg" in images


def test_a_run_of_both_parts_keeps_intrinsics_from_frames_that_have_no_tracking_and_says_why_no_position(tmp_path):
    # The board came into view only after the tracking had stopped.
    take = _session_take(tmp_path, frames=FRAMES, tracking_hole=(20, 59), board_frames=range(20, FRAMES))
    result = _run(take)
    assert result.extrinsics is None and result.extrinsics_problem == NOT_SEEN_TRACKED
    assert result.intrinsics["num_views_used"] == 20 and result.grade["intrinsics"]["installable"] is True
    assert np.abs(np.asarray(result.intrinsics["K"]) - K_TRUE).max() < 1.5
    assert result.picks["found"] == 20 and result.picks["extrinsics_search"]["found"] == 0
    assert result.log[3:5] == [
        "Board found near 20 of 30 targets.",
        "For the extrinsics, board found near 0 of 20 targets among the frames with head tracking.",
    ]
    assert result.log[-2:] == [f"Extrinsics were not solved: {NOT_SEEN_TRACKED}", "Overall: excellent."]
    # Asked for the position alone there is nothing to return, and the refusal says where the board was missed.
    with pytest.raises(CalibrationError) as refused:
        _run(take, mode="extrinsic", installed_intrinsics=INSTALLED)
    assert str(refused.value) == (
        "The board was not found in any frame of head_camera that has head tracking. Check it is the 8x6 "
        "DICT_4X4_50 board, and that it is in view while the headset and both controllers are tracked."
    )


def test_a_run_of_both_parts_with_too_few_tracked_views_of_the_board_keeps_its_intrinsics(tmp_path):
    # Two frames of the board before the tracking stopped.
    take = _session_take(tmp_path, frames=FRAMES, tracking_hole=(20, 59), board_frames=range(18, FRAMES))
    result = _run(take)
    assert result.extrinsics is None and result.picks["extrinsics_search"]["found"] == 2
    assert result.extrinsics_problem == (
        "Only 2 views gave a pose of the board and at least 3 are needed. Record again, keeping the board in "
        "view for longer."
    )
    assert result.intrinsics["num_views_used"] == 21 and result.grade["overall"] == "excellent"


def test_tracking_that_covers_every_frame_picks_one_set_of_views_for_both_parts(episode):
    result = _run(episode, scan_step=2)
    assert "extrinsics_search" not in result.picks
    assert result.extrinsics["used_frames"] == [pick["frame"] for pick in result.picks["picks"]]
    assert not any(line.startswith("For the extrinsics") for line in result.log)


@pytest.fixture(scope="module")
def take_tracked_from_frame_eleven(tmp_path_factory):
    """Sixty frames of the board with head tracking from frame 11 on, a frame that neither every second nor
    every third frame of the take falls on."""
    path = tmp_path_factory.mktemp("tracked_late") / "session" / "episode"
    path.parent.mkdir()
    write_episode(path, frames=FRAMES, tracking_hole=(0, 10))
    return path


def _frames_read(messages):
    """How many frames a run's scan read, from the last thing it said of the scan."""
    last = [message for message in messages if message.startswith("Looking for the board: frame ")][-1]
    done, total = last.removeprefix("Looking for the board: frame ").split(" of ")
    assert done == total
    return int(total)


@pytest.mark.parametrize("scan_step", [2, 3])
def test_two_sets_of_views_are_found_in_one_scan_of_no_more_frames_than_the_scan_step_allows(
    take_tracked_from_frame_eleven, scan_step
):
    messages = []
    result = _run(
        take_tracked_from_frame_eleven,
        scan_step=scan_step,
        progress=lambda fraction, message: messages.append(message),
    )
    assert result.log[1] == "Head tracking covers 49 of the frames."
    # Stepping through the tracked frames on their own would start at frame 11 and read as many frames again.
    stepped = list(range(0, FRAMES, scan_step))
    assert _frames_read(messages) == result.picks["frames_scanned"] == len(stepped)
    # The extrinsics' views come from the frames the scan steps through anyway, those of them with a head pose.
    position = result.picks["extrinsics_search"]
    tracked = [frame for frame in stepped if frame >= 11]
    assert [pick["frame"] for pick in position["picks"] if pick["found"]] == tracked
    assert position["frames_scanned"] == len(tracked) and position["scan_step"] == scan_step
    assert result.extrinsics["used_frames"] == tracked and result.extrinsics_problem is None
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and result.intrinsics["num_views_used"] == len(stepped)


def test_a_frame_only_the_extrinsics_views_may_be_picked_from_is_still_read(take_tracked_from_frame_eleven):
    messages = []
    result = _run(
        take_tracked_from_frame_eleven, n_picks=10, progress=lambda fraction, message: messages.append(message)
    )
    # Ten targets over the take stand six frames apart and reach three either way: the last stops at frame 57.
    assert result.picks["stride"] == 6 and result.picks["picks"][-1]["target"] == 54
    assert result.picks["frames_scanned"] == 58
    # Over the tracked frames they stand four apart, the last of them on the take's last frame.
    last = result.picks["extrinsics_search"]["picks"][-1]
    assert last["target"] == 59 and last["found"] and last["frame"] in (58, 59)
    assert _frames_read(messages) == FRAMES


# --- a tracking dropout on each path the head poses are looked up on -------------------------------------------

HARDLY_MOVED = (
    "The headset hardly moved during the take, so the camera's place on it cannot be solved. Record again "
    "while moving and turning your head around the board. If you did move, check the headset was tracked."
)


@pytest.fixture(scope="module")
def late_take_with_a_dropout(tmp_path_factory):
    """Sixty frames stamped 20 ms late, with no tracking at frames 20 to 40."""
    path = tmp_path_factory.mktemp("dropout") / "session" / "episode"
    path.parent.mkdir()
    write_episode(path, frames=FRAMES, tracking_hole=(20, 40), camera_latency_s=0.02)
    return path


def test_a_lag_search_gives_no_head_pose_to_a_frame_the_adopted_lag_moves_into_a_dropout(late_take_with_a_dropout):
    result = _run(
        late_take_with_a_dropout, mode="extrinsic", installed_intrinsics=INSTALLED, latency_search_s=0.05
    )
    picked = [pick["frame"] for pick in result.picks["picks"]]
    # As recorded, frame 40 lies just past the dropout and is picked; frame 19, stamped late, lies inside it.
    assert picked == [*range(0, 19), *range(40, 60)]
    assert result.extrinsics["camera_latency_s"] == 0.02 and result.extrinsics["camera_latency_search"]["adopted"]
    # Taken 20 ms earlier, frame 40 is inside the dropout: a pose made up across it is not used.
    assert 40 not in result.extrinsics["used_frames"] and result.extrinsics["n_views"] == 38
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and result.grade["overall"] == "excellent"


def test_a_lag_given_by_the_caller_decides_which_frames_beside_a_dropout_have_a_head_pose(
    late_take_with_a_dropout,
):
    result = _run(
        late_take_with_a_dropout, mode="extrinsic", installed_intrinsics=INSTALLED, camera_latency_s=0.02
    )
    # With the lag taken off, the frames are where they were taken: 19 before the dropout, 40 inside it.
    assert [pick["frame"] for pick in result.picks["picks"]] == [*range(0, 20), *range(41, 60)]
    assert result.extrinsics["n_views"] == 39 and result.extrinsics["camera_latency_search"] is None
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5


@pytest.mark.parametrize("latency_search_s", [None, 0.05])
def test_a_still_head_is_told_from_the_rows_a_dropout_left_out(tmp_path, latency_search_s):
    write_episode(tmp_path / "episode", frames=FRAMES, tracking_hole=(20, 40), static_head=True)
    # The frames inside the dropout have no head pose; what stands in for one must not pass for motion.
    with pytest.raises(CalibrationError) as refused:
        _run(
            tmp_path / "episode",
            mode="extrinsic",
            installed_intrinsics=INSTALLED,
            latency_search_s=latency_search_s,
        )
    assert str(refused.value) == HARDLY_MOVED
    assert (
        _run(tmp_path / "episode", latency_search_s=latency_search_s, scan_step=4).extrinsics_problem
        == HARDLY_MOVED
    )


# --- a headset that loses its own position during the take ------------------------------------------------------

STAND = (
    "about a meter from the board, with part of the room in the headset's view: close up, with the board filling "
    "its view, the headset loses its position. Stop the take when it does."
)
WHY = (
    "Stand about a meter from the board with part of the room in the headset's view: close up, with the board "
    "filling its view, the headset loses its position."
)


class _NothingRead:
    """Stands in for the reader of the head track: every pose is taken for sound."""

    unusable_spans: list = []
    readings = np.zeros(0)
    stretch_count = 1

    def add(self, times, poses):
        pass

    def stretches(self, times):
        return np.zeros(len(times), dtype=int)


@pytest.fixture(scope="module")
def take_that_lost_its_position(tmp_path_factory):
    """Eight seconds. A second in, the headset loses its position for three seconds: what it reports is
    carried by its turning alone (samples 60 to 240, frames 30 to 120). Then it finds its position again 30 cm
    from the true one."""
    path = tmp_path_factory.mktemp("lost") / "session" / "episode"
    path.parent.mkdir()
    write_episode(path, frames=240, head_fault=position_carried(60, 240, then_off_by=np.array([0.3, 0.0, 0.0])))
    return path


@pytest.mark.parametrize("latency_search_s", [None, 0.03])
def test_a_take_whose_headset_lost_its_position_and_found_it_elsewhere_is_solved_from_the_longest_sound_stretch(
    take_that_lost_its_position, latency_search_s
):
    result = _run(
        take_that_lost_its_position,
        mode="extrinsic",
        installed_intrinsics=INSTALLED,
        latency_search_s=latency_search_s,
    )
    tracking = result.extrinsics["head_tracking"]
    assert list(tracking) == [
        "lost",
        "first_lost_s",
        "tracked_s",
        "sound_s",
        "lost_s",
        "stretches",
        "lowest_mm_per_degree",
        "median_mm_per_degree",
    ]
    # One span of time that cannot be used, from where the loss shows to the leap that ends it and a moment on.
    assert tracking["lost"] == 1 and 0.0 <= tracking["first_lost_s"] <= 1.0 and 3.2 < tracking["lost_s"] < 5.5
    # The leap begins another stretch, and the longer one is what follows it.
    assert tracking["stretches"] == 2 and 2.0 < tracking["sound_s"] < 3.9
    assert tracking["tracked_s"] == pytest.approx(8.0, abs=0.08)
    # While lost the position moved about a millimeter for each degree; tracked, it moved several.
    assert 0.3 < tracking["lowest_mm_per_degree"] < 1.2 and tracking["median_mm_per_degree"] > 2.0
    kept = result.picks["usable_frames"]
    used = result.extrinsics["used_frames"]
    assert 60 <= kept <= 113 and 240 - kept <= min(used) < 244 - kept and max(used) > 235
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 1.0 and degrees < 0.2
    # A position solved from sound tracking is as good as any; the operator is told what happened, and why.
    assert result.grade["extrinsics"]["grade"] == "excellent" and result.grade["extrinsics"]["installable"]
    told = (
        f"Head tracking lost its position during the take, first {tracking['first_lost_s']:.0f} s in, and found "
        "it again somewhere else: the camera's position {tense} solved from the longest stretch of sound "
        f"tracking, {tracking['sound_s']:.0f} s"
    )
    assert result.grade["feedback"] == [f"{told.format(tense='was')}. {WHY}"]
    assert result.log[1:4] == [
        "Head tracking covers 240 of the frames.",
        f"While the head turned, its position moved {tracking['lowest_mm_per_degree']:.1f} mm for each degree at "
        f"the least and {tracking['median_mm_per_degree']:.1f} mm at the median: under 2 mm the position counts "
        "as lost.",
        f"{told.format(tense='is')} and {kept} of the frames.",
    ]
    assert result.log[-1] == result.grade["feedback"][0]
    assert json.loads(json.dumps(result.to_record())) == result.to_record()


def test_the_same_take_read_without_its_head_track_is_put_down_to_a_board_that_moved(
    take_that_lost_its_position, monkeypatch
):
    monkeypatch.setattr(camera_pipeline, "HeadTrackReader", _NothingRead)
    with pytest.raises(CalibrationError, match="The board seemed to move: only "):
        _run(take_that_lost_its_position, mode="extrinsic", installed_intrinsics=INSTALLED)


def test_a_run_of_both_parts_solves_its_lens_from_the_whole_take_and_its_position_from_the_sound_stretch(
    take_that_lost_its_position,
):
    result = _run(take_that_lost_its_position)
    # The lens does not care where the headset thought it was.
    assert result.picks["usable_frames"] == 240 and result.picks["found"] == 30
    kept = result.picks["extrinsics_search"]["usable_frames"]
    assert 60 <= kept <= 113 and 240 - kept <= min(result.extrinsics["used_frames"]) < 244 - kept
    assert result.extrinsics_problem is None
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 1.0 and degrees < 0.2
    assert result.grade["overall"] == "excellent" and len(result.grade["feedback"]) == 1


def _slipping(first, last):
    """A ``head_fault``: between two tracking samples the headset's place follows the head by a tenth of its
    motion, slipping into that and out of it again over half a second each, so that it nowhere leaps."""
    held = {}

    def fault(k, head):
        held.setdefault("at", head[:3, 3].copy())
        if k <= first:
            held["at"] = head[:3, 3].copy()
        ease = float(np.clip(min(k - first, last - k) / 30.0, 0.0, 1.0))
        out = head.copy()
        # Outside the two samples the place is the true one; well inside, a tenth of the way to it.
        out[:3, 3] = head[:3, 3] + 0.9 * ease * (held["at"] - head[:3, 3])
        return out

    return fault


def test_a_position_lost_and_found_again_without_a_leap_costs_its_own_time_and_the_rest_is_solved_as_one(tmp_path):
    take = _session_take(tmp_path, frames=240, head_fault=_slipping(150, 330))
    result = _run(take, mode="extrinsic", installed_intrinsics=INSTALLED)
    tracking = result.extrinsics["head_tracking"]
    assert tracking["lost"] == 1 and tracking["stretches"] == 1 and 1.5 < tracking["lost_s"] < 4.5
    assert tracking["lowest_mm_per_degree"] < 1.5
    # What lies before the loss and what lies after it are solved from together; nothing in between is.
    used = result.extrinsics["used_frames"]
    assert min(used) < 40 and max(used) > 200 and not [frame for frame in used if 85 <= frame <= 155]
    assert result.picks["usable_frames"] == pytest.approx(30 * tracking["sound_s"], abs=3)
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 1.0 and degrees < 0.2 and result.grade["extrinsics"]["grade"] == "excellent"
    told = (
        f"Head tracking lost its position during the take, first {tracking['first_lost_s']:.0f} s in, for "
        f"{tracking['lost_s']:.0f} s in all: what was recorded meanwhile {{tense}} left out, and the camera's "
        f"position {{tense}} solved from the other {tracking['sound_s']:.0f} s"
    )
    assert result.grade["feedback"] == [f"{told.format(tense='was')}. {WHY}"]
    assert result.log[3] == f"{told.format(tense='is')} and {result.picks['usable_frames']} of the frames."


@pytest.mark.parametrize(
    "back_at, losses, kept",
    [
        # The position leaps a meter and stays there: the longer side is solved from.
        (None, 1, range(57, 120)),
        # It leaps a meter and back: what lies either side is in one frame, and what lies between is not.
        (130, 2, [*range(0, 50), *range(73, 120)]),
    ],
)
def test_a_position_that_jumps_splits_the_take_and_one_that_jumps_back_joins_it_again(
    tmp_path, back_at, losses, kept
):
    fault = position_off_from(100, np.array([1.0, 0.0, 0.0]), last=back_at)
    take = _session_take(tmp_path, frames=120, head_fault=fault)
    result = _run(take, mode="extrinsic", installed_intrinsics=INSTALLED)
    assert result.extrinsics["head_tracking"]["lost"] == losses
    assert result.extrinsics["head_tracking"]["stretches"] == 2
    assert result.picks["usable_frames"] == len(kept)
    used = result.extrinsics["used_frames"]
    assert set(used) <= set(kept) and (min(used), max(used)) == (min(kept), max(kept))
    assert result.extrinsics["num_views_outlier_removed"] == 0
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 1.0 and degrees < 0.2 and result.grade["extrinsics"]["grade"] == "excellent"


def test_views_that_disagree_after_the_headset_lost_its_position_are_not_put_down_to_a_board_that_moved(tmp_path):
    carried = position_carried(60, 240)

    def drifting(k, head):
        # Found again, the position slides away steadily: nothing in the track says so, the views do.
        out = carried(k, head)
        out[0, 3] += 0.01 * max(k - 240, 0)
        return out

    take = _session_take(tmp_path, frames=240, head_fault=drifting)
    with pytest.raises(CalibrationError) as refused:
        _run(take, mode="extrinsic", installed_intrinsics=INSTALLED)
    assert str(refused.value).startswith("Head tracking lost its position during the take, first ")
    assert str(refused.value).endswith(
        " s of sound tracking that are left do not agree on where the board stands, so the camera's position "
        f"was not solved. Record again standing {STAND}"
    )
    assert "seemed to move" not in str(refused.value)
    # A run of both parts keeps its lens and says the same of the position.
    both = _run(take)
    assert both.intrinsics is not None and both.extrinsics is None
    assert both.extrinsics_problem == str(refused.value)
    assert f"Extrinsics were not solved: {refused.value}" in both.log


@pytest.mark.parametrize(
    "first, last",
    [
        # Lost a moment into the take and for the rest of it: a tenth of a second of sound tracking.
        (8, 236),
        # Lost from the first pose to the last: none.
        (-2, 400),
    ],
)
def test_a_take_with_next_to_no_sound_tracking_is_refused_for_that_with_what_the_solve_lacked(
    tmp_path, first, last
):
    take = _session_take(tmp_path, frames=120, head_fault=position_stuck(first, last))
    with pytest.raises(CalibrationError) as refused:
        _run(take, mode="extrinsic", installed_intrinsics=INSTALLED)
    assert str(refused.value) == (
        "Head tracking lost its position during the take, first 0 s in, and the camera's position could not be "
        f"solved from the 0 s of sound tracking that are left: {HARDLY_MOVED} Stand {STAND}"
    )
    assert _run(take, scan_step=4).extrinsics_problem == str(refused.value)


# --- takes that fit well and cannot be right -------------------------------------------------------------------

HARDLY_TURNED = (
    "The headset hardly turned while the board was in view, so the camera's place on it cannot be solved. "
    "Record again, turning your head in every direction while you look at the board."
)


@pytest.fixture(scope="module")
def take_looked_at_from_a_still_head(tmp_path_factory):
    """The head turns towards the board for a third of the take, with the board not yet in view, and then
    holds still looking at it."""
    path = tmp_path_factory.mktemp("still") / "session" / "episode"
    path.parent.mkdir()
    write_episode(path, frames=FRAMES, still_from=20, board_frames=range(20, FRAMES))
    return path


@pytest.mark.parametrize("latency_search_s", [None, 0.2])
def test_a_head_that_moved_only_before_the_board_came_into_view_has_no_position_to_solve(
    take_looked_at_from_a_still_head, latency_search_s
):
    # The turn towards the board satisfies the check over the whole take; the views of the board show none.
    with pytest.raises(CalibrationError) as refused:
        _run(
            take_looked_at_from_a_still_head,
            mode="extrinsic",
            installed_intrinsics=INSTALLED,
            latency_search_s=latency_search_s,
        )
    assert str(refused.value) == HARDLY_TURNED


def test_views_that_are_all_one_view_solve_to_intrinsics_that_fit_and_are_not_installed(
    take_looked_at_from_a_still_head,
):
    result = _run(take_looked_at_from_a_still_head)
    assert result.extrinsics is None and result.extrinsics_problem == HARDLY_TURNED
    part = result.grade["intrinsics"]
    # Twenty views of the board, every corner fitted to a fraction of a pixel, and a focal length far out.
    assert result.intrinsics["num_views_used"] == 20 and part["rms_px"] < 0.5
    assert abs(result.intrinsics["K"][0][0] - K_TRUE[0, 0]) > 20
    assert part["grade"] == "bad" and part["installable"] is False and result.grade["overall"] == "bad"
    assert result.intrinsics["tilt_spread"] < 0.002 and result.intrinsics["corner_coverage"] < 0.5
    assert "its views hardly differ in tilt" in part["not_installable_reason"]
    assert any(
        line.startswith("The views of the board hardly differ in tilt") for line in result.grade["feedback"]
    )
    assert next(line for line in result.log if line.startswith("Intrinsics:")).endswith("graded bad.")
    assert result.log[-len(result.grade["feedback"]) :] == result.grade["feedback"]


# --- a camera lag where the search stopped looking --------------------------------------------------------------

BEYOND = "the true lag may lie beyond it."


def test_a_lag_found_at_the_end_of_the_range_searched_is_said_to_be_possibly_beyond_it(tmp_path):
    # The frames are stamped 50 ms late.
    write_episode(tmp_path / "episode", frames=30, camera_latency_s=0.05)
    # Searched 30 ms either way, the end of the range is the best there is and not the lag.
    short = _run(tmp_path / "episode", mode="extrinsic", installed_intrinsics=INSTALLED, latency_search_s=0.03)
    search = short.extrinsics["camera_latency_search"]
    assert search["at_range_end"] is True and short.extrinsics["camera_latency_s"] == 0.03
    lag_line = next(line for line in short.log if line.startswith("Camera lag"))
    assert lag_line.endswith(
        f"unsolvable as recorded). That is at or next to the end of the 30 ms searched: {BEYOND}"
    )
    warning = (
        "The camera lag found, 30 ms, lies at or next to the end of the range searched, so the true lag may be "
        "beyond it: solve the take again from the command line with a wider --latency-search-ms."
    )
    assert warning in short.grade["feedback"] and short.log[-1] == warning
    # A lag exactly at the end is solved as well as any, and is still said to be at the end.
    exact = _run(tmp_path / "episode", mode="extrinsic", installed_intrinsics=INSTALLED, latency_search_s=0.05)
    assert exact.extrinsics["camera_latency_s"] == 0.05 and exact.grade["extrinsics"]["installable"] is True
    assert exact.grade["extrinsics"]["grade"] == "excellent" and exact.grade["feedback"] == [
        warning.replace("30", "50")
    ]
    # Searched wide enough, the lag lies inside the range and nothing more is said.
    wide = _run(tmp_path / "episode", mode="extrinsic", installed_intrinsics=INSTALLED, latency_search_s=0.1)
    assert wide.extrinsics["camera_latency_search"]["at_range_end"] is False and wide.grade["feedback"] == []
    assert not any(BEYOND in line for line in wide.log)


def test_a_lag_at_the_end_of_the_range_is_said_whether_or_not_the_take_solves_as_recorded(episode):
    # Frames stamped on time and searched from 20 ms off: the true lag, none, is the end of a 20 ms range.
    result = _run(
        episode, mode="extrinsic", installed_intrinsics=INSTALLED, camera_latency_s=0.02, latency_search_s=0.02
    )
    search = result.extrinsics["camera_latency_search"]
    assert search["adopted"] is True and search["best_s"] == 0.0 and search["at_range_end"] is True
    lag_line = next(line for line in result.log if line.startswith("Camera lag"))
    assert search["spread_at_given_m"] is not None and lag_line.endswith(
        f" mm). That is at or next to the end of the 20 ms searched: {BEYOND}"
    )


# --- the lens model ----------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def fisheye_episode(tmp_path_factory):
    """Sixty frames of the board carried round the wide field of a fisheye head camera."""
    path = tmp_path_factory.mktemp("fisheye") / "session" / "episode"
    path.parent.mkdir()
    write_episode(path, frames=FRAMES, fisheye=True)
    return path


@pytest.fixture(scope="module")
def late_fisheye_episode(tmp_path_factory):
    """The same take with its frames stamped 20 ms after they were taken."""
    path = tmp_path_factory.mktemp("fisheye_late") / "session" / "episode"
    path.parent.mkdir()
    write_episode(path, frames=FRAMES, fisheye=True, camera_latency_s=0.02)
    return path


@pytest.mark.parametrize("model", ["", "equidistant", None])
def test_a_lens_model_the_run_does_not_know_is_refused_as_the_callers_mistake(episode, model):
    with pytest.raises(ValueError, match="model must be pinhole or fisheye") as refused:
        _run(episode, model=model)
    assert not isinstance(refused.value, CalibrationError)


def test_a_full_run_under_the_fisheye_model_recovers_the_lens_and_where_the_camera_sits(fisheye_episode, tmp_path):
    before = tree_snapshot(fisheye_episode.parent)
    work = tmp_path / "review"
    result = _run(fisheye_episode, model=FISHEYE, work_dir=work)
    assert tree_snapshot(fisheye_episode.parent) == before
    intrinsics = result.intrinsics
    # The frames were bent through the lens and its corners found in them: the lens comes back out.
    assert intrinsics["model"] == "fisheye" and intrinsics["distortion_model"] == "k1_k2_k3_k4"
    assert np.abs(np.asarray(intrinsics["K"]) - FISHEYE_K).max() < 1.5
    assert np.abs(np.asarray(intrinsics["dist_coeffs"]) - FISHEYE_DIST).max() < 0.03
    assert intrinsics["rms_calibrate_camera"] < 0.3 and intrinsics["num_views_used"] >= 28
    loaded = intrinsics_from_record(json.loads((work / INTRINSICS_FILE).read_text()), "x.json")
    assert loaded.model == FISHEYE and loaded.image_size_wh == SIZE and loaded.dist.shape == (4,)
    # The position is solved through the lens just solved.
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and result.extrinsics["invert_head"] is False
    assert result.extrinsics["mean_pnp_reproj_rms_px"] < 0.5 and result.extrinsics["n_views"] >= 25
    assert result.grade["overall"] == "excellent" and result.grade["feedback"] == []
    assert result.grade["intrinsics"]["installable"] and result.grade["extrinsics"]["installable"]
    # A fisheye solve takes no view of fewer than five corners, and the search is told so.
    assert result.picks["min_corners"] == 5 and result.picks["found"] == result.picks["targets"] == 30
    seen, corner = intrinsics["max_field_angle_deg"], intrinsics["picture_corner_angle_deg"]
    assert 65.0 < seen < corner < 82.0 and seen >= 0.85 * corner
    assert result.log[6] == (
        f"Corners seen out to {seen:.0f} degrees from the axis; the picture's corners lie at {corner:.0f} degrees."
    )
    assert result.log[5].startswith("Intrinsics: RMS 0.") and result.log[-1] == "Overall: excellent."
    assert json.loads(json.dumps(result.to_record())) == result.to_record()


def test_a_fisheye_run_solves_its_lens_from_the_views_reaching_furthest_out_as_well_and_its_position_without(
    fisheye_episode, tmp_path
):
    work = tmp_path / "review"
    result = _run(fisheye_episode, model=FISHEYE, work_dir=work)
    targets = [pick["frame"] for pick in result.picks["picks"]]
    reach_picks = result.picks["reach_picks"]
    assert [pick["corner"] for pick in reach_picks] == ["top_left", "top_right", "bottom_left", "bottom_right"]
    assert all(0.85 < pick["reach"] < 0.9 and pick["corners"] >= 19 for pick in reach_picks)
    # Three of the four are frames a target picked anyway; the fourth is kept beside the targets' thirty.
    further = sorted({pick["frame"] for pick in reach_picks} - set(targets))
    assert len(further) == 1 and len(targets) == 30
    assert result.log[4] == "Kept 1 more frame for showing the board furthest into the picture's corners."
    solved_from = [entry["frame"] for entry in result.intrinsics["per_image_rms_px"]]
    assert solved_from == sorted([*targets, *further]) and result.intrinsics["num_views_used"] == 31
    # The position is solved from the targets' views alone.
    assert result.extrinsics["n_views"] == 30
    # Every one of them is in the review folder, named in the summary, with its corners drawn.
    summary = json.loads((work / PICKS_FILE).read_text())
    assert summary["reach_picks"] == reach_picks
    assert [pick["image"] for pick in reach_picks] == [f"pick_{pick['frame']:05d}.jpg" for pick in reach_picks]
    assert all((work / pick["image"]).is_file() for pick in reach_picks)
    assert len(list(work.glob("pick_*.jpg"))) == 31
    # Under the pinhole model, and when no lens is solved, the targets' views are all there is.
    for options in (
        {"model": PINHOLE},
        {"mode": "extrinsic", "installed_intrinsics": FISHEYE_CAMERA, "model": FISHEYE},
    ):
        other = _run(fisheye_episode, **options)
        assert other.picks["reach_picks"] == [] and not any(line.startswith("Kept ") for line in other.log)


def test_a_fisheye_take_the_guide_calls_ready_is_solved_with_the_reach_the_guide_saw(fisheye_episode):
    take = CalibrationTake(fisheye_episode)
    guide = CaptureGuide(SPEC, SIZE, needs_head_motion=False, model=FISHEYE)
    statuses = [guide.observe(frame, None, float(index)) for index, frame in take.frames(CAMERA, range(FRAMES))]
    seen = statuses[-1].coverage["corner_reach"]
    assert statuses[-1].ready is True and min(seen.values()) > 0.85
    result = _run(fisheye_episode, mode="intrinsic", model=FISHEYE)
    # The frames the solve keeps reach as far into each corner of the picture as any the guide was shown.
    kept = {pick["corner"]: pick["reach"] for pick in result.picks["reach_picks"]}
    assert kept == pytest.approx(seen)
    # And the grade, which measures the solved lens, finds the reach it asks for.
    intrinsics = result.intrinsics
    assert intrinsics["max_field_angle_deg"] >= 0.85 * intrinsics["picture_corner_angle_deg"]
    assert result.grade["intrinsics"]["grade"] == "excellent" and result.grade["feedback"] == []


def test_the_same_fisheye_take_solved_as_a_pinhole_camera_fits_worse_and_is_not_installed(fisheye_episode):
    result = _run(fisheye_episode, model=PINHOLE)
    part = result.grade["intrinsics"]
    assert result.intrinsics["model"] == "pinhole" and result.picks["min_corners"] == 4
    assert part["rms_px"] > 0.5 and part["installable"] is False
    # A position solved under the wrong lens is degrees out, and is not installed over it either.
    assert _extrinsics_error(result.extrinsics)[1] > 1.0
    assert result.grade["extrinsics"]["installable"] is False


def test_an_extrinsics_only_run_solves_through_an_installed_fisheye_camera(fisheye_episode):
    result = _run(fisheye_episode, mode="extrinsic", installed_intrinsics=FISHEYE_CAMERA)
    assert result.intrinsics is None and result.grade["overall"] == "excellent"
    millimeters, degrees = _extrinsics_error(result.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5
    # No lens is solved, so a view needs only what a pose needs, whatever model the caller names.
    assert result.picks["min_corners"] == 4
    assert (
        _run(fisheye_episode, mode="extrinsic", installed_intrinsics=FISHEYE_CAMERA, model=FISHEYE).picks[
            "min_corners"
        ]
        == 4
    )
    # The installed camera's own model is what the corners are read through: taken for a plain lens with the
    # same matrix, the same take does not hold together.
    misread = Intrinsics(FISHEYE_K, NO_DISTORTION, SIZE, {}, PINHOLE)
    with pytest.raises(CalibrationError, match="The board seemed to move"):
        _run(fisheye_episode, mode="extrinsic", installed_intrinsics=misread)


def test_a_lag_search_recovers_a_fisheye_camera_whose_frame_times_are_off(late_fisheye_episode):
    as_recorded = _run(late_fisheye_episode, mode="extrinsic", installed_intrinsics=FISHEYE_CAMERA)
    assert _extrinsics_error(as_recorded.extrinsics)[0] > 10.0 and as_recorded.grade["overall"] == "bad"
    searched = _run(late_fisheye_episode, model=FISHEYE, latency_search_s=0.05)
    search = searched.extrinsics["camera_latency_search"]
    assert searched.extrinsics["camera_latency_s"] == 0.02 and search["adopted"] is True
    assert search["at_range_end"] is False and search["spread_at_given_m"] > 10 * search["spread_at_best_m"]
    millimeters, degrees = _extrinsics_error(searched.extrinsics)
    assert millimeters < 3.0 and degrees < 0.5 and searched.grade["overall"] == "excellent"
    lag_line = next(line for line in searched.log if line.startswith("Camera lag"))
    assert lag_line.startswith(
        "Camera lag: frames taken 20 ms before their recorded times give the stillest board ("
    )


def test_the_fewest_corners_of_a_picked_view_can_be_given_and_otherwise_follow_the_lens_model(episode):
    assert _run(episode, mode="intrinsic", scan_step=3).picks["min_corners"] == 4
    assert _run(episode, mode="intrinsic", scan_step=3, model=FISHEYE).picks["min_corners"] == 5
    asked = _run(episode, mode="intrinsic", scan_step=3, model=FISHEYE, min_corners=12)
    assert asked.picks["min_corners"] == 12 and asked.intrinsics["model"] == "fisheye"
