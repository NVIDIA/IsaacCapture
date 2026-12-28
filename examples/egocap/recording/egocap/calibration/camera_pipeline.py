# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""One camera's calibration from one recorded take: pick frames, solve, grade.

The take is read and never written. Anything kept for review goes to a separate directory the caller names.
Every failure an operator can cause is a ``CalibrationError`` whose message is meant for them. The one such
failure that is returned instead of raised is that of the extrinsics in a run that also solved intrinsics:
the intrinsics are still a result, and the message comes back beside them.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import provenance
from .board import BoardDetector, BoardSpec, BoardView, CalibrationError, as_gray, draw_corners
from .extrinsics import (
    TRACK_FROZEN_M_PER_DEG,
    HeadTrackReader,
    ViewsDisagreeError,
    board_position_spread_m,
    head_motion_problem,
    solve_with_head_direction_check,
    solve_with_latency_search,
)
from .files import FISHEYE, PINHOLE, Intrinsics, camera_stamp, intrinsics_from_record
from .grading import grade_calibration
from .intrinsics import MIN_CORNERS, PICTURE_CORNERS, corner_reach, solve_intrinsics, usable_for
from .take import CalibrationTake

logger = logging.getLogger("isaaccapture.egocap.camera_pipeline")

#: Frames picked from a take by default, under either lens model. Measured on synthetic fisheye takes within
#: the grade's limits on reach, coverage, tilt and focal uncertainty: from 30 views 0 of 233 solves were over
#: 5 px off at the picture's corners, from 40 views 1 of 250, so more picks buy nothing.
DEFAULT_PICKS = 30
#: The fewest corners a picked frame shows when no lens model's solver asks for more.
DEFAULT_MIN_CORNERS = MIN_CORNERS[PINHOLE]
#: What a run solves: both parts, or one of them.
MODES = ("both", "intrinsic", "extrinsic")
#: How far either side of no lag a solve looks for the camera's lag when the caller leaves the lag to it. A
#: camera lags tracking by tens of milliseconds. The page's solve and the command line's both use it.
DEFAULT_LAG_SEARCH_S = 0.2
#: A frame inside a tracking gap longer than this has no trustworthy head pose: the recorder writes no
#: tracking row while tracking is lost, and a pose interpolated across the hole is a guess.
MAX_TRACKING_GAP_S = 0.25
#: Step between the moments at which a take's head track is read to see whether its positions are sound, in
#: seconds. The track is told by the paths of its poses as recorded; read between them this finely, the
#: figure comes out within about 2% of theirs (measured on tracks of 60 and 90 poses a second).
_TRACK_STEP_S = 0.002

#: Files written to the review directory; each picked frame is saved beside them as a JPEG.
PICKS_FILE = "picks.json"
INTRINSICS_FILE = "intrinsics.json"
EXTRINSICS_FILE = "extrinsics.json"
SUMMARY_FILE = "summary.json"

#: Share of a run's progress given to scanning the video, by far its longest step.
_SCAN_SHARE = 0.85
#: Where the extrinsics begin in a run's progress: halfway through what the scan leaves.
_EXTRINSICS_START = (1.0 + _SCAN_SHARE) / 2.0

#: Called with the fraction done (0 to 1) and a short message for the operator.
Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class PickedViews:
    """The frames picked from a take: the views to solve from, and a summary of the search for review."""

    views: list[BoardView]
    summary: dict[str, Any]


@dataclass(frozen=True)
class CameraCalibrationResult:
    """What one calibration run produced."""

    camera: str
    mode: str
    #: The intrinsics record, None when the run did not solve them.
    intrinsics: dict[str, Any] | None
    #: The head-camera extrinsics record, None when the run did not solve them.
    extrinsics: dict[str, Any] | None
    #: The grade, install decisions and advice, as ``grading.grade_calibration`` returns them.
    grade: dict[str, Any]
    #: The summary of the frame search. When the extrinsics' views were picked apart from the intrinsics',
    #: the summary of their search is inside it as ``extrinsics_search``.
    picks: dict[str, Any]
    #: The lines an operator would want to read, in order.
    log: list[str]
    #: Why a run of both parts solved the intrinsics but not the extrinsics, for the operator; None otherwise.
    extrinsics_problem: str | None = None

    def to_record(self) -> dict[str, Any]:
        """The whole result as a JSON-serialisable dict."""
        return {
            "camera": self.camera,
            "mode": self.mode,
            "intrinsics": self.intrinsics,
            "extrinsics": self.extrinsics,
            "grade": self.grade,
            "picks": self.picks,
            "log": list(self.log),
            "extrinsics_problem": self.extrinsics_problem,
        }


class _Search:
    """Targets spread evenly along the frames that may be picked, and the best view found near each.

    A target's best view is the one showing most of the board, which near the rim of a wide lens is never
    the one that reaches furthest out: a board taken into a corner of the picture hangs partly out of frame.
    A fisheye solve is graded on how far out its corners were seen (``grading.INTRINSICS_REACH``), so for
    one the search also keeps, per corner of the picture, the view that reaches furthest into it
    (``intrinsics.corner_reach``). Measured on 240 synthetic fisheye takes of one to two minutes that carry
    the board whole over the middle of the picture and dip it into each corner for 1 to 2.4 s: solved from
    the targets' views alone none was excellent and 173 were refused for their reach; with the four views
    that reach furthest every solve was excellent, graded on a reach within 0.01 of the take's own, and none
    was over 5 px off at the picture's corners.
    """

    def __init__(
        self,
        total: int,
        n_picks: int,
        scan_step: int,
        usable: np.ndarray | None,
        wider: _Search | None = None,
        picture_wh: tuple[int, int] | None = None,
    ) -> None:
        """Lay out the targets over the ``usable`` frames of ``total`` (all of them, when None).

        ``wider`` is a search over frames that include this one's and that shares its scan: this search then
        looks at the frames that one steps through, not at every ``scan_step``-th of its own. ``picture_wh``
        is the picture's size when the views reaching furthest into its corners are to be kept as well.
        """
        # Fewer would leave no target to pick for, or a scan that never moves on.
        if n_picks < 1 or scan_step < 1:
            raise ValueError("n_picks and scan_step must be at least 1")
        self.total = total
        self.scan_step = scan_step
        # Places along the usable frames, not frame numbers, are what is spread over: a stretch without
        # head tracking then costs no picks.
        self.frames = np.flatnonzero(
            np.ones(total, dtype=bool) if usable is None else np.asarray(usable, dtype=bool)
        )
        self.stride = max(len(self.frames) // n_picks, 1)
        self.radius = max(self.stride // 2, 1)
        self.targets = list(range(0, len(self.frames), self.stride))
        # The step is what bounds a scan, the slow part of a run. Two searches each stepping through its own
        # frames fall on different ones, and their scan would read nearly twice what the step allows.
        stepped = (self if wider is None else wider).frames[::scan_step]
        #: The frames this search looks at, each with its place along the usable frames.
        self.places = {
            int(self.frames[place]): place
            for place in np.flatnonzero(np.isin(self.frames, stepped)).tolist()
            if self._slot(place) is not None
        }
        # Per target: how good its best frame so far is, that frame's view, and whether the legacy layout
        # found it.
        self._best: dict[int, tuple[tuple[int, int], BoardView, bool]] = {}
        self._picture_wh = picture_wh
        # Per corner of the picture, in the order of ``PICTURE_CORNERS``: how far into it the furthest view
        # so far reaches, and that view.
        self._furthest: dict[int, tuple[float, BoardView]] = {}

    def _slot(self, place: int) -> int | None:
        """The target a place competes for; None for one past the last target's reach."""
        slot = min((place + (self.stride - 1) // 2) // self.stride, len(self.targets) - 1)
        return slot if abs(place - self.targets[slot]) <= self.radius else None

    def offer(self, view: BoardView, legacy: bool) -> None:
        """Let a frame's view compete for its target, when this search looks at that frame at all."""
        place = self.places.get(view.frame)
        # A scan shared with another search also passes frames only that one may pick.
        if place is None:
            return
        slot = self._slot(place)
        # More corners first, then nearer the target.
        rank = (view.corners, -abs(place - self.targets[slot]))
        # Strictly better only, so of two equal frames the one seen first, the earlier, is kept.
        if slot not in self._best or rank > self._best[slot][0]:
            self._best[slot] = (rank, view, legacy)
        if self._picture_wh is not None:
            for corner, reach in enumerate(corner_reach([view], self._picture_wh).tolist()):
                # Strictly further only, as above; a view with no corner in a quarter reaches nowhere in it.
                if reach > self._furthest.get(corner, (0.0, view))[0]:
                    self._furthest[corner] = (reach, view)

    def reaching(self) -> list[BoardView]:
        """The views kept for reaching furthest into a corner of the picture, in frame order, less those a
        target picked anyway."""
        taken = {view.frame for _, view, _ in self._best.values()}
        further = {view.frame: view for _, view in self._furthest.values() if view.frame not in taken}
        return [further[frame] for frame in sorted(further)]

    def picked(self, camera: str, min_corners: int) -> PickedViews:
        """The views found for the targets, in frame order, with the summary of the search."""
        picks = []
        for slot, target in enumerate(self.targets):
            view = self._best[slot][1] if slot in self._best else None
            picks.append(
                {
                    "target": int(self.frames[target]),
                    "found": view is not None,
                    "frame": None if view is None else view.frame,
                    "corners": 0 if view is None else view.corners,
                    "image": None,
                }
            )
        # One entry per corner of the picture a view reached into, whether or not a target picked that view.
        reach_picks = [
            {
                "corner": PICTURE_CORNERS[corner],
                "frame": view.frame,
                "corners": view.corners,
                "reach": reach,
                "image": None,
            }
            for corner, (reach, view) in sorted(self._furthest.items())
        ]
        summary = {
            "camera": camera,
            "frames": self.total,
            "usable_frames": len(self.frames),
            "stride": self.stride,
            "radius": self.radius,
            "scan_step": self.scan_step,
            "min_corners": min_corners,
            "frames_scanned": len(self.places),
            "targets": len(self.targets),
            "found": len(self._best),
            "legacy_layout": any(legacy for _, _, legacy in self._best.values()),
            "picks": picks,
            "reach_picks": reach_picks,
        }
        return PickedViews([self._best[slot][1] for slot in sorted(self._best)], summary)


def _scan(
    take: CalibrationTake,
    camera: str,
    detector: BoardDetector,
    searches: Sequence[_Search],
    min_corners: int,
    progress: Progress | None,
    model: str | None = None,
) -> None:
    """Decode the video once, front to back, and offer every usable view of the board to each search.

    ``model`` is the lens model the views are solved under, when intrinsics are solved from them: a view
    its solver would leave out is then worth no pick.
    """
    # Decoding and detection are by far the slowest step, so a frame several searches look at is read once.
    frames = sorted(set().union(*(search.places for search in searches)))
    percent = -1
    for done, (frame, image) in enumerate(take.frames(camera, frames), start=1):
        detection = detector.detect(as_gray(image))
        # Reported per whole percent, so a long video does not flood the caller.
        if progress is not None and 100 * done // len(frames) != percent:
            percent = 100 * done // len(frames)
            progress(done / len(frames), f"Looking for the board: frame {done} of {len(frames)}")
        # Too little of the board to be worth a pick.
        if detection is None or len(detection.ids) < min_corners:
            continue
        view = detector.view(frame, detection)
        # Corners along one line fix no pose, however many there are; a solver may ask for more than a pose.
        if not (view.spans_plane if model is None else usable_for(view, model)):
            continue
        for search in searches:
            search.offer(view, detection.legacy)


def pick_views(
    take: CalibrationTake,
    camera: str,
    detector: BoardDetector,
    *,
    n_picks: int = DEFAULT_PICKS,
    min_corners: int = DEFAULT_MIN_CORNERS,
    scan_step: int = 1,
    usable: np.ndarray | None = None,
    progress: Progress | None = None,
) -> PickedViews:
    """Pick up to about ``n_picks`` frames spread over a camera's video, each the best view near its place.

    The usable frames are taken in order and targets spaced evenly along them (``stride = max(count //
    n_picks, 1)``). Each target takes the frame within ``max(stride // 2, 1)`` places of it that shows the
    most corners, the nearest to the target on a tie. A frame counts only with at least ``min_corners``
    corners that are not all on one line. Every frame belongs to its nearest target (the earlier one when
    halfway), so the video is decoded once, front to back, and no frame is picked twice.

    ``usable`` masks the frames that may be picked (all, when None); ``scan_step`` looks at every n-th usable
    frame only, trading thoroughness for time.
    """
    search = _Search(take.frame_count(camera), n_picks, scan_step, usable)
    _scan(take, camera, detector, [search], min_corners, progress)
    return search.picked(camera, min_corners)


def _review_dir(episode_dir: Path | str, work_dir: Path | str | None) -> Path | None:
    """Where review files go, resolved; refused when writing there would touch the recorded session the take
    belongs to, or would mix with what the folder already holds."""
    # Without a review folder the run writes nothing at all.
    if work_dir is None:
        return None
    # Resolved first, so a link into the recording is caught as the recording.
    episode, work = Path(episode_dir).resolve(), Path(work_dir).resolve()
    if work == episode or episode in work.parents or work in episode.parents:
        raise CalibrationError("The review folder cannot be the take itself, inside it or around it.")
    # The session holds the take and every take recorded beside it; whatever is around the take is around
    # the session too, so what is left to refuse here is a folder elsewhere inside the session.
    if episode.parent in work.parents:
        raise CalibrationError(
            "The review folder cannot be inside the recorded session the take belongs to. Name a folder "
            "outside the session."
        )
    # A run leaves no file for a part it did not solve, so in a used folder an earlier run's files would
    # pass for this one's.
    if os.path.lexists(work) and (not work.is_dir() or any(work.iterdir())):
        raise CalibrationError(
            f"The review folder {work.name} already holds files. Name a new or an empty folder: review "
            "files are never replaced."
        )
    return work


def _write_json(directory: Path, name: str, record: dict[str, Any]) -> None:
    """Write one record into the review directory."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _write_picks(
    directory: Path,
    take: CalibrationTake,
    camera: str,
    picked: PickedViews,
    position: PickedViews,
    reaching: Sequence[BoardView],
) -> None:
    """Save each picked frame with its corners drawn, and the search summary naming those images.

    ``position`` is the set picked for the extrinsics, which is ``picked`` itself unless the two were
    picked apart; its frames are saved beside the others and named in its own summary. ``reaching`` are the
    views kept beside the targets' for how far into the picture's corners they reach.
    """
    directory.mkdir(parents=True, exist_ok=True)
    views = {view.frame: view for view in (*picked.views, *position.views, *reaching)}
    names = {}
    # The scan kept no images, so the picked frames are decoded again; they are few.
    for frame, image in take.frames(camera, sorted(views)):
        names[frame] = f"pick_{frame:05d}.jpg"
        draw_corners(image, views[frame].image_points, views[frame].ids)
        # Encoded in memory and written as bytes, so a write that fails raises rather than returning False.
        _, encoded = cv2.imencode(".jpg", image)
        (directory / names[frame]).write_bytes(encoded.tobytes())
    # A target that found no frame keeps no image name.
    for pick in (*picked.summary["picks"], *position.summary["picks"], *picked.summary["reach_picks"]):
        pick["image"] = names.get(pick["frame"])
    _write_json(directory, PICKS_FILE, picked.summary)


def _installed_camera(installed: Intrinsics | None, size: tuple[int, int]) -> Intrinsics:
    """The installed camera an extrinsics-only run solves against, under whichever lens model it holds."""
    # Board poses come from the camera matrix; without one there is nothing to solve the extrinsics against.
    if installed is None:
        raise CalibrationError(
            "Solving only the extrinsics needs the camera's installed intrinsics, and there are none. "
            "Calibrate the intrinsics first."
        )
    # A matrix solved at another image size describes other pixels.
    if tuple(installed.image_size_wh) != size:
        raise CalibrationError(
            f"The installed intrinsics are for a {installed.image_size_wh[0]}x{installed.image_size_wh[1]} image "
            f"but this take is {size[0]}x{size[1]}. Calibrate the intrinsics again at this size."
        )
    return installed


def _board_not_found(camera: str, spec: BoardSpec, tracked_only: bool) -> str:
    """The operator's message for a search that found the board nowhere; ``tracked_only`` when only the
    frames that have a head pose were searched, and they are not the whole take."""
    board = f"the {spec.squares[0]}x{spec.squares[1]} {spec.dictionary} board"
    if tracked_only:
        return (
            f"The board was not found in any frame of {camera} that has head tracking. Check it is {board}, "
            "and that it is in view while the headset and both controllers are tracked."
        )
    return (
        f"The board was not found in any frame of {camera}. Check it is {board}, and that it is in view, sharp "
        "and well lit."
    )


@dataclass(frozen=True)
class _HeadTrack:
    """What a take's head tracking lets the camera's position be solved from.

    A headset that loses its position goes on reporting poses (``extrinsics.HeadTrackReader``), so the
    frames that have a head pose are not yet the frames whose head pose is right. What was recorded while
    the position was lost is left out, and where the position leapt into another frame the position is
    solved from the longest stretch of sound tracking alone.
    """

    #: Which frames of the camera have a head pose at all, and which have one from the stretch kept.
    tracked: np.ndarray
    usable: np.ndarray
    #: The moments the track was read at, and which of them lie in the stretch kept.
    moments: np.ndarray
    sound: np.ndarray
    #: How many times the position could not be used, how far into the take it first could not (seconds;
    #: None when it always could), for how many seconds in all, and how many stretches the take is split into.
    lost: int
    first_lost_s: float | None
    lost_s: float
    stretches: int
    #: How many seconds the take's tracking and the stretch kept come to.
    tracked_s: float
    sound_s: float
    #: How far the head's position moved for each degree it turned, in mm, over the take's windows of
    #: turning: the lowest figure and the median one. None when the head turned too little in every window.
    lowest_mm_per_degree: float | None
    median_mm_per_degree: float | None

    def sound_at(self, times: np.ndarray) -> np.ndarray:
        """Whether each time lies in the stretch of sound tracking kept."""
        nearest = np.rint((np.asarray(times, dtype=np.float64) - self.moments[0]) / _TRACK_STEP_S).astype(int)
        inside = (nearest >= 0) & (nearest < len(self.moments))
        return inside & self.sound[np.clip(nearest, 0, len(self.moments) - 1)]

    def record(self) -> dict[str, Any]:
        """What the extrinsics record says of the take's head tracking."""
        return {
            "lost": self.lost,
            "first_lost_s": self.first_lost_s,
            "tracked_s": self.tracked_s,
            "sound_s": self.sound_s,
            "lost_s": self.lost_s,
            "stretches": self.stretches,
            "lowest_mm_per_degree": self.lowest_mm_per_degree,
            "median_mm_per_degree": self.median_mm_per_degree,
        }

    def lines(self) -> list[str]:
        """The log lines on the take's head tracking: how its position followed its turning, which is what
        a lost position is told by, and what became of a take that lost it."""
        limit = 1000.0 * TRACK_FROZEN_M_PER_DEG
        if self.lowest_mm_per_degree is None:
            lines = ["No two seconds of the take hold enough turning to say how the head's position followed it."]
        else:
            lines = [
                f"While the head turned, its position moved {self.lowest_mm_per_degree:.1f} mm for each degree "
                f"at the least and {self.median_mm_per_degree:.1f} mm at the median: under {limit:g} mm the "
                "position counts as lost."
            ]
        if self.lost:
            lines.append(f"{self._lost_words()} and {int(self.usable.sum())} of the frames.")
        return lines

    def _lost_words(self) -> str:
        """What became of a take whose headset lost its position, up to how much of it is solved from."""
        lost = f"Head tracking lost its position during the take, first {self.first_lost_s:.0f} s in"
        # A position that leapt left stretches nothing ties together; one that did not cost only its own time.
        if self.stretches > 1:
            return (
                f"{lost}, and found it again somewhere else: the camera's position is solved from the longest "
                f"stretch of sound tracking, {self.sound_s:.0f} s"
            )
        return (
            f"{lost}, for {self.lost_s:.0f} s in all: what was recorded meanwhile is left out, and the camera's "
            f"position is solved from the other {self.sound_s:.0f} s"
        )

    def refusal(self, error: CalibrationError) -> CalibrationError:
        """What to tell the operator of a position that could not be solved: the failure itself, unless the
        headset lost its position. Then that comes first, with what keeps a headset from losing it, and views
        that disagree are not put down to a board that moved."""
        if not self.lost:
            return error
        lost = f"Head tracking lost its position during the take, first {self.first_lost_s:.0f} s in"
        left = f"the {self.sound_s:.0f} s of sound tracking that are left"
        stand = (
            "about a meter from the board, with part of the room in the headset's view: close up, with the "
            "board filling its view, the headset loses its position. Stop the take when it does."
        )
        if isinstance(error, ViewsDisagreeError):
            return CalibrationError(
                f"{lost}, and the views from {left} do not agree on where the board stands, so the camera's "
                f"position was not solved. Record again standing {stand}"
            )
        # The solve's own sentence stays: what it asks for is still wanted of the next take.
        return CalibrationError(
            f"{lost}, and the camera's position could not be solved from {left}: {error} Stand {stand}"
        )


def _head_track(take: CalibrationTake, camera: str, latency_s: float, search_s: float | None) -> _HeadTrack:
    """A take's head tracking as the camera's position can be solved from it; refused when the head was not
    tracked or did not move.

    ``latency_s`` is the camera lag the frames are placed at, and ``search_s`` how far either side of it a
    lag search will look, so that the track is read wherever a frame may be placed.
    """
    times = take.camera_times(camera, latency_s)
    poses, tracked = take.head_poses_at(times, max_gap_s=MAX_TRACKING_GAP_S)
    # The recorder leaves out a tracking row whenever the headset or a controller is not tracked, which is
    # why the message names the controllers too.
    if not tracked.any():
        raise CalibrationError(
            "The take has no head tracking at the camera's frames. Check the headset and the controllers were "
            "on and tracked, and record again."
        )
    reach = _TRACK_STEP_S + (0.0 if search_s is None else search_s)
    moments = np.arange(times.min() - reach, times.max() + reach, _TRACK_STEP_S)
    read, known = take.head_poses_at(moments, max_gap_s=MAX_TRACKING_GAP_S)
    reader = HeadTrackReader()
    reader.add(moments[known], read[known])
    # A moment without a head pose belongs to no stretch, like one whose position was lost.
    stretch = np.full(len(moments), -1)
    stretch[known] = reader.stretches(moments[known])
    nearest = np.rint((times - moments[0]) / _TRACK_STEP_S).astype(int)
    at_frames = np.where(tracked, stretch[nearest], -1)
    # The stretch most frames lie in is the one kept; with no sound frame at all there is none.
    counts = np.bincount(at_frames[at_frames >= 0])
    sound = stretch == int(np.argmax(counts)) if counts.size else np.zeros(len(moments), dtype=bool)
    spans = reader.unusable_spans
    readings = 1000.0 * reader.readings
    track = _HeadTrack(
        tracked=tracked,
        usable=tracked & sound[nearest],
        moments=moments,
        sound=sound,
        lost=len(spans),
        # The track is read from a step before the first frame, which is still the take's start.
        first_lost_s=max(0.0, float(spans[0][0] - times.min())) if spans else None,
        lost_s=float(sum(end - start for start, end in spans)),
        stretches=reader.stretch_count,
        tracked_s=float(known.sum() * _TRACK_STEP_S),
        sound_s=float(sound.sum() * _TRACK_STEP_S),
        lowest_mm_per_degree=float(readings.min()) if readings.size else None,
        median_mm_per_degree=float(np.median(readings)) if readings.size else None,
    )
    # A cheap early refusal, before the slow scan: a head that never moved while its tracking was sound cannot
    # have moved over the views of the board. One that did move may still have held still while the board was
    # in view, which the solve judges over the views it uses.
    problem = head_motion_problem(poses[track.usable])
    if problem is not None:
        raise track.refusal(CalibrationError(problem))
    return track


def _say(log: list[str], line: str) -> None:
    """Add a line to the run's log, and to the process log as it happens."""
    log.append(line)
    logger.info("%s", line)


def _latency_line(search: dict[str, Any]) -> str:
    """The log line saying what a search for the camera's lag found."""
    if not search["adopted"]:
        return (
            f"Camera lag: no clearly better lag found within {1000.0 * search['half_range_s']:.0f} ms either way."
        )
    lag_ms = 1000.0 * search["best_s"]
    when = f"{abs(lag_ms):.0f} ms {'before' if lag_ms >= 0 else 'after'} their recorded times"
    stillness = f"{1000.0 * search['spread_at_best_m']:.1f} mm"
    # A lag found where the search stopped looking is the best of what was tried, not known to be the lag.
    # The lag taken can lie a step or two inside the range with its end no worse, so no more is claimed.
    searched = f"{1000.0 * search['half_range_s']:.0f} ms"
    beyond = (
        f" That is at or next to the end of the {searched} searched: the true lag may lie beyond it."
        if search["at_range_end"]
        else ""
    )
    # At the given lag there is either a spread to set this against, or nothing that could be solved.
    if search["spread_at_given_m"] is None:
        return (
            f"Camera lag: frames taken {when} give the stillest board ({stillness}; unsolvable as recorded)."
            f"{beyond}"
        )
    given = f"{1000.0 * search['spread_at_given_m']:.1f} mm"
    return f"Camera lag: frames taken {when} give the stillest board ({stillness} against {given}).{beyond}"


def _result_lines(
    intrinsics: dict[str, Any] | None, extrinsics: dict[str, Any] | None, grade: dict, problem: str | None
) -> list[str]:
    """The lines of the log that describe what was solved, what was not (``problem``), and how it graded."""
    lines = []
    if intrinsics is not None:
        lines.append(
            f"Intrinsics: RMS {intrinsics['rms_calibrate_camera']:.3f} px from {intrinsics['num_views_used']} "
            f"views ({intrinsics['num_views_outlier_removed']} dropped as outliers, "
            f"{intrinsics['num_views_skipped']} unusable), graded {grade['intrinsics']['grade']}."
        )
        lines.append(grade["intrinsics"]["field_of_view"])
    if extrinsics is not None:
        # Before the solve it explains: the lag decides which head pose each frame was solved against.
        if extrinsics["camera_latency_search"] is not None:
            lines.append(_latency_line(extrinsics["camera_latency_search"]))
        forward, left, up = (1000.0 * extrinsics["T_headset_camera"][axis][3] for axis in range(3))
        lines.append(
            f"Extrinsics: best solver {extrinsics['best_method']} over {extrinsics['n_views']} views, board "
            f"position spread {1000.0 * board_position_spread_m(extrinsics):.1f} mm, pose fit "
            f"{extrinsics['mean_pnp_reproj_rms_px']:.2f} px, head poses "
            f"{'inverted' if extrinsics['invert_head'] else 'as recorded'}, graded {grade['extrinsics']['grade']}."
        )
        lines.append(f"Camera on the headset: {forward:+.1f} mm forward, {left:+.1f} mm left, {up:+.1f} mm up.")
    # Said where the extrinsics would have stood, so the overall grade below is read as the intrinsics' alone.
    if problem is not None:
        lines.append(f"Extrinsics were not solved: {problem}")
    lines.append(f"Overall: {grade['overall']}.")
    return lines + grade["feedback"]


def _under_tracking_latency(record: dict[str, Any], take: CalibrationTake) -> dict[str, Any]:
    """An extrinsics record with the latency the recorder took off the take's tracking times, when the take
    states it.

    The camera's lag is measured against those times, so it holds for takes recorded under the same latency
    and no other: a reader moves the lag by what the latency has changed by since. A take that does not say
    leaves the key out, and its lag is then used as it stands.
    """
    latency_s = take.tracking_latency_s()
    return record if latency_s is None else record | {"tracking_latency_s": latency_s}


def _solve_extrinsics(
    take: CalibrationTake,
    camera: str,
    views: list[BoardView],
    intrinsics: Intrinsics,
    spec: BoardSpec,
    latency_s: float,
    search_s: float | None,
    report: Progress,
    track: _HeadTrack,
) -> dict[str, Any]:
    """The extrinsics record from the picked views and the take's head poses at their frames.

    The head poses are looked up with the camera's frames taken to be ``latency_s`` older than recorded, or,
    with ``search_s``, at whichever lag within that much of it leaves the board stillest. Either way the
    record says which lag it used (``camera_latency_s``), what a search found (``camera_latency_search``),
    what became of the take's head tracking (``head_tracking``: ``_HeadTrack.record``) and, when the take
    states it, the latency its tracking times were recorded under (``tracking_latency_s``).
    """
    recorded = take.camera_times(camera)[[view.frame for view in views]]

    def head_poses_at_lag(lag_s: float) -> tuple[np.ndarray, np.ndarray]:
        """The head pose at each picked frame under a camera lag, and which frames have one that can be
        used: under another lag a frame beside a loss of tracking falls inside it."""
        poses, known = take.head_poses_at(recorded - lag_s, max_gap_s=MAX_TRACKING_GAP_S)
        return poses, known & track.sound_at(recorded - lag_s)

    report(_EXTRINSICS_START, "Solving the extrinsics")
    if search_s is None:
        # Every picked frame was chosen for having a head pose that can be used at this lag.
        poses, _ = head_poses_at_lag(latency_s)
        record = solve_with_head_direction_check(views, poses, intrinsics, spec)
        return _under_tracking_latency(
            record
            | {
                "camera_latency_s": float(latency_s),
                "camera_latency_search": None,
                "head_tracking": track.record(),
            },
            take,
        )
    record = solve_with_latency_search(
        views,
        head_poses_at_lag,
        intrinsics,
        spec,
        given_s=latency_s,
        half_range_s=search_s,
        progress=lambda fraction, message: report(
            _EXTRINSICS_START + (1.0 - _EXTRINSICS_START) * fraction, message
        ),
    )
    return _under_tracking_latency(record | {"head_tracking": track.record()}, take)


def run_camera_calibration(
    episode_dir: Path | str,
    camera: str,
    *,
    mode: str,
    spec: BoardSpec = BoardSpec(),
    model: str = PINHOLE,
    n_picks: int = DEFAULT_PICKS,
    min_corners: int | None = None,
    scan_step: int = 1,
    camera_latency_s: float = 0.0,
    installed_intrinsics: Intrinsics | None = None,
    progress: Progress | None = None,
    work_dir: Path | str | None = None,
    latency_search_s: float | None = None,
) -> CameraCalibrationResult:
    """Calibrate one camera from one recorded take.

    ``mode`` is ``"both"`` (intrinsics, then extrinsics solved with them), ``"intrinsic"`` or ``"extrinsic"``
    (against ``installed_intrinsics``, which must be for the video's image size). ``model`` is the lens
    model the intrinsics are solved under, ``files.PINHOLE`` or ``files.FISHEYE``; a run that solves none
    uses the installed intrinsics' own. ``min_corners`` is by default what that model's solver asks of a
    view (``intrinsics.MIN_CORNERS``), and ``DEFAULT_MIN_CORNERS`` when no intrinsics are solved.

    The extrinsics are the camera's pose on the headset, so they need the take's head tracking and a head
    that moved. When ``"both"`` solves the intrinsics but cannot solve the extrinsics, the result carries the
    intrinsics, no extrinsics, and the reason as ``extrinsics_problem``; every other failure is raised.

    The extrinsics are solved from frames that have a head pose. The intrinsics need none, so in a run of
    both parts whose tracking covers only part of the take they are solved from views picked over every
    frame, and the extrinsics from views picked over the tracked frames, both found in one scan of every
    ``scan_step``-th frame of the take. Under the fisheye model the intrinsics are solved, beside the
    picked views, from the scanned frame that shows the board furthest into each corner of the picture
    (the summary's ``reach_picks``); the extrinsics are not.

    ``camera_latency_s`` is subtracted from the camera's frame times before head poses are looked up. With
    ``latency_search_s`` the extrinsics are also solved at lags up to that far either side of it, and the lag
    that leaves the board clearly stillest is used instead (see ``extrinsics.solve_with_latency_search``).
    ``work_dir``, when given, receives the search summary, the solved records and each picked frame with its
    corners drawn. It must lie outside the recorded session the take belongs to (not the session, inside it
    or around it) and be new or empty. Nothing else is written anywhere.
    """
    # These are chosen by the caller's code, not typed by an operator, so a wrong one is a plain error.
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if model not in MIN_CORNERS:
        raise ValueError(f"model must be {PINHOLE} or {FISHEYE}")
    if latency_search_s is not None and not latency_search_s > 0:
        raise ValueError("latency_search_s must be more than 0")
    report = progress if progress is not None else (lambda fraction, message: None)
    # Opened first: what is no recorded take has no session to keep the review folder out of.
    take = CalibrationTake(episode_dir)
    review = _review_dir(episode_dir, work_dir)
    size = take.image_size(camera)
    log: list[str] = []
    _say(log, f"{camera}: {take.frame_count(camera)} frames of {size[0]}x{size[1]}.")

    # What a view must show is its solver's to say; with no intrinsics to solve, a board pose is all a view
    # is for.
    if min_corners is None:
        min_corners = DEFAULT_MIN_CORNERS if mode == "extrinsic" else MIN_CORNERS[model]

    # Everything that can refuse the take cheaply comes before the scan, which is the slow part.
    lens = _installed_camera(installed_intrinsics, size) if mode == "extrinsic" else None
    track, tracked, head_problem = None, None, None
    if mode != "intrinsic":
        try:
            track = _head_track(take, camera, camera_latency_s, latency_search_s)
            # The frames the position may be solved from: those with a head pose from sound tracking.
            tracked = track.usable
            _say(log, f"Head tracking covers {int(track.tracked.sum())} of the frames.")
            for line in track.lines():
                _say(log, line)
        except CalibrationError as error:
            # Only the extrinsics need the head. A run of both parts still solves the intrinsics, from every
            # frame, and reports this beside them.
            if mode == "extrinsic":
                raise
            head_problem = str(error)

    # Only the extrinsics are held to frames with a head pose. A run of both parts whose tracking covers part
    # of the take therefore picks two sets of views, so that neither solve pays for what the other needs.
    apart = mode == "both" and tracked is not None and not tracked.all()
    total = take.frame_count(camera)
    # Views are held to what the intrinsics' solver can use only when intrinsics are solved from them, and
    # the ones reaching furthest out are kept only for the solve that is graded on its reach.
    solved_under = None if mode == "extrinsic" else model
    search = _Search(
        total,
        n_picks,
        scan_step,
        tracked if mode == "extrinsic" else None,
        picture_wh=size if solved_under == FISHEYE else None,
    )
    tracked_search = _Search(total, n_picks, scan_step, tracked, wider=search) if apart else search
    _scan(
        take,
        camera,
        BoardDetector(spec),
        [search, tracked_search] if apart else [search],
        min_corners,
        lambda fraction, message: report(_SCAN_SHARE * fraction, message),
        solved_under,
    )
    picked = search.picked(camera, min_corners)
    reaching = search.reaching()
    position = picked
    layout = " (printed in the legacy layout)" if picked.summary["legacy_layout"] else ""
    _say(log, f"Board found near {picked.summary['found']} of {picked.summary['targets']} targets{layout}.")
    if reaching:
        frames = "frame" if len(reaching) == 1 else "frames"
        _say(log, f"Kept {len(reaching)} more {frames} for showing the board furthest into the picture's corners.")
    if apart:
        position = tracked_search.picked(camera, min_corners)
        picked.summary["extrinsics_search"] = position.summary
        _say(
            log,
            f"For the extrinsics, board found near {position.summary['found']} of "
            f"{position.summary['targets']} targets among the frames with head tracking.",
        )
    # Written before solving, so a take that then fails to solve can still be looked at.
    if review is not None:
        _write_picks(review, take, camera, picked, position, reaching)
    if not picked.views:
        raise CalibrationError(_board_not_found(camera, spec, mode == "extrinsic" and not tracked.all()))

    intrinsics, extrinsics, solve_problem = None, None, None
    if mode != "extrinsic":
        report(_SCAN_SHARE, "Solving the intrinsics")
        # The position below is solved from the targets' views alone: a board hanging out of frame is posed
        # less surely, and adds nothing there.
        lens_views = sorted([*picked.views, *reaching], key=lambda view: view.frame)
        intrinsics = solve_intrinsics(lens_views, size, spec, model=model)
        lens = intrinsics_from_record(intrinsics, INTRINSICS_FILE)
    if tracked is not None:
        try:
            # Only views picked apart can be none at this point. Raised here, to be handled as any other
            # failure of the extrinsics is.
            if not position.views:
                raise CalibrationError(
                    "The board was not seen in any frame that has head tracking. Keep the headset and both "
                    "controllers tracked while the board is in view, and record again."
                )
            extrinsics = _solve_extrinsics(
                take, camera, position.views, lens, spec, camera_latency_s, latency_search_s, report, track
            )
        except CalibrationError as error:
            # A position that fails after the headset lost its own is told as that.
            told = track.refusal(error)
            # Intrinsics already solved are still a result; with none, the failure is all there is to report.
            if intrinsics is None:
                raise told from None
            solve_problem = str(told)
    # At most one of the two is set: without head poses the extrinsics are never attempted.
    problem = head_problem or solve_problem
    # One stamp for both records, so the files of one run can be seen to belong together.
    stamp = {"calibrated_at": datetime.now().astimezone().isoformat(timespec="seconds"), **camera_stamp(camera)}
    for record in filter(None, (intrinsics, extrinsics)):
        record.update(stamp)
    grade = grade_calibration(intrinsics, extrinsics)
    # Each record states what made it, how it was graded and the rule it is held to, so the file an install
    # writes carries them wherever it is copied.
    for part, record in (("intrinsics", intrinsics), ("extrinsics", extrinsics)):
        if record is not None:
            provenance.stamp(
                record,
                tool=provenance.CAMERA_CALIBRATION,
                grade=grade[part]["grade"],
                install_rule=grade[part]["install_rule"],
            )
    for line in _result_lines(intrinsics, extrinsics, grade, problem):
        _say(log, line)
    if review is not None:
        summary = {"camera": camera, "mode": mode, "grade": grade, "log": log, "extrinsics_problem": problem}
        # A part the run did not solve leaves no file, rather than an empty one.
        for name, record in (
            (INTRINSICS_FILE, intrinsics),
            (EXTRINSICS_FILE, extrinsics),
            (SUMMARY_FILE, summary),
        ):
            if record is not None:
                _write_json(review, name, record)
    report(1.0, "Done")
    return CameraCalibrationResult(camera, mode, intrinsics, extrinsics, grade, picked.summary, log, problem)
