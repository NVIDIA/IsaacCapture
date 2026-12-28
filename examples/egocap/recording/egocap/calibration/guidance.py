# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Live feedback while a calibration take is being recorded.

The guide is fed frames as they arrive and says what the operator should do next: show the board, slow down,
reach a corner of the picture, tilt the camera, move the head. It only advises. The solve runs later from the
recorded take and picks its own frames, so nothing the guide counts is used as data.

"Ready" means the take holds what the solve and its grade ask for, as far as that shows while recording:
measured by their functions against their limits, with a margin, from frames the solve could use. How well
the views will fit, and how tightly they pin the focal length, only the solve can say. Through a fisheye
lens that goes for the variety of tilt too: the corners alone do not show tilt there, so it is asked for and
not measured. How far out the lens was seen, which a fisheye solve is graded on, is measured in the picture,
for want of the lens: see ``_CORNER_REACH``.

A headset that loses its own position goes on sending head poses, and the solve leaves out what it recorded
then. The guide reads the head poses it is given as the solve reads the take's, says when the position is
lost, and counts head motion only from the sound tracking that will be solved from. A lost position shows
in every head pose that arrived, not in the one that came with each picture: a guide given only those says
when a position stands still, and of one that creeps along with the turning it says nothing.
"""

from __future__ import annotations

import dataclasses
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .board import BoardDetector, BoardSpec, BoardView, Detection, as_gray, sharpness
from .camera_pipeline import DEFAULT_PICKS
from .extrinsics import (
    MIN_HEAD_POSITION_STD_M,
    MIN_HEAD_ROTATION_FROBENIUS,
    MIN_HEAD_SECOND_TURN_DEG,
    MIN_HEAD_TURN_DEG,
    TRACK_FROZEN_M_PER_DEG,
    TRACK_WINDOW_S,
    HeadTrackReader,
    head_turn_spread_deg,
    position_uncertainty_m,
)
from .files import FISHEYE, PINHOLE
from .grading import (
    EXTRINSICS_SPREAD_M,
    EXTRINSICS_UNCERTAINTY_M,
    EXTRINSICS_VIEWS,
    INTRINSICS_COVERAGE,
    INTRINSICS_TILT_SPREAD,
    INTRINSICS_VIEWS,
)
from .intrinsics import (
    COVERAGE_GRID,
    MIN_CORNERS,
    PICTURE_CORNERS,
    corner_coverage,
    corner_reach,
    tilt_spread,
    usable_for,
)

#: Share of the board's corners a frame must show to count as a view, and the fewest that share may mean.
_GOOD_CORNER_SHARE = 0.2
_MIN_GOOD_CORNERS = 6
#: What the guide asks for before it says ready, as a multiple of what the solve or its grade stops at. The
#: solve picks other frames than the guide counted, and the margin is what that difference may cost.
_SOLVE_MARGIN = 1.5
#: How far into each corner of the picture a fisheye take must show a corner of the board, as a share of the
#: way from the picture's middle (``intrinsics.corner_reach``). A fisheye solve is graded on the angle from
#: the lens's axis at which its furthest corner was seen, against that of the picture's furthest corner
#: (``grading.INTRINSICS_REACH``); the guide has no lens to measure angles with, and pixels stand in for
#: them. It asks every corner, because it cannot tell which lies furthest from the axis, and the solve keeps
#: the frame that reaches furthest into each. Measured on 1052 synthetic lenses of three shapes (equal-angle,
#: equal-area, stereographic), 90 to 135 degrees across, their axis up to 4% of the picture off its middle:
#: a corner seen this share of the way into the picture corner furthest from the axis is at 0.75 of that
#: corner's angle or more, which installs, for all but 2 of them, and at 0.85 or more, which is excellent,
#: for 30%; of 148 orthographic lenses, which squeeze their rim hardest, a third reach 0.75. And on 128
#: synthetic takes of one lens that dip the board into the corners to several depths, solved from the frames
#: the pipeline picks: asked this, the 65 takes that had it all installed and 57 were excellent, and of the
#: 63 that had not one was excellent; asked 0.85, 21 excellent takes had not. The detector, on rendered
#: frames of takes that carry the board to the rim, saw corners 0.84 to 0.90 of the way into each corner.
_CORNER_REACH = 0.82
#: Pixels added around the detected corners when measuring the board's sharpness, to take in its outer squares.
_REGION_PAD_PX = 8
#: Sharpness is compared between frames in which the board's squares appear about the same size: how many
#: such bands a doubling of that size spans. Do not widen the comparison beyond the next band: a board at
#: under twice the size, rolled, read under 0.4 times as sharp through the same simulated lens.
_SIZE_BANDS_PER_OCTAVE = 3
#: For how long a frame goes on setting the bar for its band, counted in time the board was watched at that
#: size. Short of a take, so that one freak frame, or the light the take began in, does not hold every later
#: frame to its standard. A smear that outlasts it at one size is let through for that: its readings are the
#: freak frame's readings, one sharp frame and then softer ones, and nothing in them tells the two apart.
_SHARP_MEMORY_S = 30.0
#: A longer wait than this between two frames at a size means the camera was looking at another, and what
#: is remembered of the size does not age meanwhile: nothing was learned of it.
_AWAY_GAP_S = 2.0
#: What a guide given one head pose per picture calls a lost position, in meters per degree, and the longest
#: step between two such poses it reads across, in seconds. Between pictures a head turning about its neck
#: moves its headset by little more than a lost position creeps, so only one that stands still is called.
_COARSE_LOST_M_PER_DEG = 0.00025
_COARSE_STEP_S = 1.0
#: How many coverage cells across and down make one cell of the density grid. A coverage cell is covered by
#: one passing corner; a density cell, four of them, is a region of the picture that views can be counted in.
_DENSITY_CELLS = 2
#: How many counted views must have had a corner in a density cell for it to count as sampled.
_DENSITY_SAMPLES = 2
#: A frame is a new view once the corners it shares with the last counted view moved by this share of the
#: board's extent in the picture; "the corners" being those that moved furthest, up to this percentile.
_MIN_VIEW_SHIFT = 0.01
_SHIFT_PERCENTILE = 90.0
#: How many of the latest counted views and head poses are kept to judge the take by: minutes of either,
#: where a take lasts about one.
_VIEW_MEMORY = 512
_POSE_MEMORY = 4096
#: Tint laid over covered cells in a preview (BGR) and how strongly, and the colour of drawn corners.
_TINT = (80, 200, 80)
_TINT_STRENGTH = 0.25
_CORNER_COLOUR = (0, 255, 0)

#: The hint given while no head pose comes with the frames. A caller that knows why none does (and says so
#: itself) can recognise this one and leave it out.
HEAD_TRACKING_HINT = "Head tracking is not arriving: check the headset is on and tracked."

#: A board that is not found, or found by a few corners only, may be out of the picture or smeared past
#: reading. The frame does not say which, so these name the remedy for both.
_NOT_FOUND_HINT = "The board is not found in the picture: point the camera at it, and move slowly."
_TOO_LITTLE_HINT = "Too little of the board is readable for this view to count: show more of it, and move slowly."
_SMEARED_HINT = "The picture is smeared: move more slowly."
_SAME_VIEW_HINT = "This view is the same as the last one counted: move or tilt the camera."
_TURN_MORE_HINT = "Turn and tilt your head more, in every direction."
#: Said first while the headset's position is lost: nothing recorded meanwhile counts for the camera's place.
_LOST_HINT = (
    "The headset has lost its position: look around the room until it finds it again, then go on from about a "
    "meter back from the board, with part of the room in view."
)
#: Where to stand in a take the camera's position is solved from. Close up, with the board filling its view,
#: a headset loses its position.
_STAND_HINT = "from about a meter away, with part of the room in the headset's view"


@dataclass(frozen=True)
class GuideStatus:
    """What the guide knows after one frame. Every field is plain JSON data."""

    #: The image size corner positions are given in, as (width, height).
    image_size_wh: tuple[int, int]
    #: Whether the board is seen in this frame, how many of its corners, and how many the board has in all.
    board_visible: bool
    corners: int
    board_corners: int
    #: Pixel position ``[x, y]`` of each corner seen, for an overlay.
    corner_points: list[list[float]]
    #: Sharpness of the board in this frame (of the whole frame when no board is seen), and whether the frame
    #: is blurred: the board far less sharp than in the sharpest recent frame at its size. Never True of a
    #: frame in which the board is not found.
    sharpness: float
    blurred: bool
    #: Distinct good views collected so far, and how many make a take worth solving.
    views: int
    views_needed: int
    #: ``columns`` and ``rows`` of the grid over the image; ``cells[row][column]`` True once that cell is covered
    #: (row 0 at the top), which ``CaptureGuide`` says when it is; ``fraction`` of cells covered; ``corners``,
    #: the picture's four corners by name, True once the board was taken far enough into each (which
    #: ``CaptureGuide`` says too); ``corner_reach``, by the same names, how far into each a corner of the
    #: board was seen, as a share of the way from the picture's middle; ``edge_fraction``, the share
    #: covered of the border cells between the corner cells; ``density``, how often each part of the
    #: picture was sampled: ``columns`` and ``rows`` of a coarser grid, ``counts[row][column]`` the number of
    #: counted views that had a corner in that cell, and ``fraction_twice`` the share of its cells that two
    #: views or more did; and ``asked``, what the take's readiness holds ``fraction``, ``edge_fraction``,
    #: ``corners`` and ``corner_reach`` to, each under its own name and None where it asks nothing.
    coverage: dict[str, Any]
    #: When the intrinsics are solved, what the counted views amount to as the solve's grade reads its own:
    #: ``corner_coverage``, ``tilt_spread`` (None under the fisheye model, where the corners alone do not
    #: show it), ``enough``, and ``asked``: at least how much of each of the two figures the guide asks
    #: for. Otherwise None.
    evidence: dict[str, Any] | None
    #: When head motion is needed: ``tracking`` (a head pose came with this frame) and, over the frames that
    #: showed the board in the sound head tracking the position can be solved from, ``position_spread_m``,
    #: ``rotation_deg`` (the largest turn from the first pose), ``turn_spread_deg`` (about the axis turned
    #: most about, and the next), ``uncertainty_per_wander`` (of the camera's position, as a multiple of the
    #: board's wander; None while unpinned) and ``enough``. ``asked`` holds what the guide asks of each of
    #: those figures, under the same names: at least that much of the first three, at most that much of the
    #: last. ``health`` says how the head tracking itself is doing: ``state`` ("no_pose" when no head pose
    #: came with this frame, "lost" while the headset's position is not tracked, "still" when the head turned
    #: too little lately to tell, "tracked" otherwise), ``mm_per_degree`` (how far the head's position moved
    #: for each degree it turned over the last ``window_s`` seconds; None when it turned too little to tell),
    #: ``lost_below_mm_per_degree`` (under which that figure counts as lost), ``dense`` (whether the figure
    #: is taken over every head pose that arrived, or over the one that came with each picture, which tells
    #: less), ``lost_seconds_ago`` (how long ago the position was last lost: 0 while it is, None when it
    #: never was), ``losses`` (how many times it was lost), ``stretches`` (how many stretches the tracking
    #: is split into: more than one once the position leapt into another frame), ``sound_seconds`` (seconds
    #: of sound tracking with the board in view, in the longest stretch) and ``sound_seconds_wanted``.
    #: Otherwise None.
    head: dict[str, Any] | None
    #: Whether enough has been captured to stop the take.
    ready: bool
    #: What to do next, most useful first.
    hints: list[str]

    def to_record(self) -> dict[str, Any]:
        """The status as a JSON-serialisable dict."""
        return {**dataclasses.asdict(self), "image_size_wh": list(self.image_size_wh)}


def _usable_pose(head_pose: Any) -> np.ndarray | None:
    """A head pose as a 4x4 array, or None for what is no pose: nothing, one with holes in it, or one whose
    turn is no rotation."""
    if head_pose is None:
        return None
    pose = np.asarray(head_pose, dtype=np.float64).reshape(4, 4)
    usable = bool(np.all(np.isfinite(pose)) and np.linalg.det(pose[:3, :3]) > 0.0)
    return pose if usable else None


def _listed(names: list[str]) -> str:
    """Names joined as prose: "a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _holds(was: bool, share: float) -> bool:
    """Whether a measure counts as enough, given as a share of what the guide asks for.

    It gets there by reaching what is asked, and stays there while it holds what the solve itself stops at,
    one margin lower: a measure that shrinks while the operator pauses must not take "ready" back from a take
    that lost nothing the solve needs.
    """
    return share >= 1.0 or (was and share >= 1.0 / _SOLVE_MARGIN)


def _spread_evenly(items: Sequence[Any], count: int) -> list[Any]:
    """At most ``count`` of some items, spread evenly over them in order: how the solve picks from a take."""
    places = np.linspace(0, len(items) - 1, min(len(items), count)).round().astype(int)
    return [items[place] for place in places]


def _square_size_px(detection: Detection, corner_grid: tuple[int, int]) -> float | None:
    """How large a square of the board appears in a frame, in pixels; None when no two corners found are
    neighbours on the board.

    The median distance between neighbouring corners, along the board's rows and along its columns, and the
    larger of the two: a board seen at a slant is squeezed along one, and its sharpness follows the other.
    """
    columns, rows = corner_grid
    # Corner ids run along the board's rows, so laid out on its grid, neighbours are one step apart.
    grid = np.full((rows * columns, 2), np.nan)
    grid[detection.ids] = detection.corners
    grid = grid.reshape(rows, columns, 2)
    sizes = []
    for axis in (0, 1):
        steps = np.linalg.norm(np.diff(grid, axis=axis), axis=-1)
        steps = steps[np.isfinite(steps)]
        # A single line of corners has neighbours along one direction only.
        if steps.size:
            sizes.append(float(np.median(steps)))
    return max(sizes, default=None)


@dataclass
class _SizeMemory:
    """How sharp the board has looked at one size, for as long as that is remembered."""

    #: Seconds the board has been watched at this size, and the time it was last seen at it.
    watched_s: float = 0.0
    last_seen: float | None = None
    #: The frames still remembered, as (``watched_s`` when seen, sharpness), the sharpest first.
    frames: deque[tuple[float, float]] = dataclasses.field(default_factory=deque)


class CaptureGuide:
    """Follows a calibration take frame by frame and tells the operator how it is going.

    A view is counted when a frame shows at least ``good_corners`` corners spanning the board's plane, is not
    blurred, comes at least ``min_view_gap_s`` after the last counted one, and differs from it. A cell of the
    grid over the image is covered once a corner was seen in it in a sharp frame the solve could pick. A
    corner of the picture is reached, under the pinhole model, once its cell of the grid is covered; under
    the fisheye model, whose solve is graded on how far out it saw the board, once such a frame showed a
    corner of the board ``_CORNER_REACH`` of the way into it. Head motion is counted from the frames that
    show the board, the only ones the solve pairs a head pose with.

    The take is ready when ``views_needed`` views are in; when (``needs_coverage``) the grid is covered, the
    picture's four corners are reached and the counted views pass the intrinsics grade's limits on coverage
    and on tilt; and when (``needs_head_motion``) the head has moved, and turned far enough about two axes
    to pin the camera's position as that grade asks, within one stretch of sound head tracking long enough
    to hold the views that grade wants (see the module). Under the fisheye model the tilt is not measured
    (see the module): the hints ask for it all the same.

    A frame is blurred when the board in it is under ``blur_ratio`` as sharp as in the sharpest frame
    remembered that showed its squares at about the same size: of its own size band and of the band next to
    it, each remembering ``_SHARP_MEMORY_S`` seconds of watching. Sharpness is ``board.sharpness`` over the
    part of the frame the board occupies; judging it against the take's own frames allows for a lens that
    is never pixel-sharp. A frame in which the board is not found is not judged: the hint for it covers a
    board out of the picture and one smeared past reading alike. Frames are compared by the size of the
    board's squares and not by where in the picture the board is: a lens much softer at its rim than at its
    centre could have every frame at the rim read as blurred, and its corners never reached. That has not
    been tried on a lens.
    """

    def __init__(
        self,
        spec: BoardSpec,
        image_size_wh: tuple[int, int],
        *,
        needs_head_motion: bool,
        needs_coverage: bool = True,
        model: str = PINHOLE,
        grid: tuple[int, int] = COVERAGE_GRID,
        good_corners: int | None = None,
        min_view_gap_s: float = 1.0,
        views_needed: int | None = None,
        min_coverage: float = 0.8,
        blur_ratio: float = 0.5,
    ) -> None:
        """Start a guide for one take.

        ``image_size_wh`` is the camera's full image size; frames may be fed at a smaller size of the same
        shape and are scaled to it. ``grid`` is (columns, rows). ``needs_coverage`` is False when the
        intrinsics are not being solved, which is the only thing the corners of the picture and the variety
        of the views matter for. ``model`` is the lens model they are solved under (``files.PINHOLE`` or
        ``files.FISHEYE``), which says what a frame must show and how many views the grade wants.
        ``views_needed`` is the caller's to give; by default it is as many as the solve picks.
        """
        # The edges are the border cells between the corner cells; a narrower grid has none.
        if min(grid) < 3:
            raise ValueError("the coverage grid needs at least 3 columns and 3 rows")
        # Chosen by the caller's code, not typed by an operator, so a wrong one is a plain error.
        if model not in MIN_CORNERS:
            raise ValueError(f"model must be {PINHOLE} or {FISHEYE}")
        self._detector = BoardDetector(spec)
        self._corner_grid = (spec.squares[0] - 1, spec.squares[1] - 1)
        self._size = (int(image_size_wh[0]), int(image_size_wh[1]))
        self._needs_head_motion = needs_head_motion
        self._needs_coverage = needs_coverage
        self._model = model
        # A fisheye picture is no flat picture of the board, and its corners alone do not show tilt.
        self._measures_tilt = model != FISHEYE
        # Capped at the whole board, which is all a small one can ever show.
        share = max(_MIN_GOOD_CORNERS, math.ceil(_GOOD_CORNER_SHARE * spec.max_corners))
        self._good_corners = min(spec.max_corners, share) if good_corners is None else good_corners
        self._min_view_gap_s = min_view_gap_s
        # Never fewer than the grade wants under a solve it calls excellent, of either part.
        enough_views = max(DEFAULT_PICKS, INTRINSICS_VIEWS[model][0], EXTRINSICS_VIEWS[0])
        self._views_needed = enough_views if views_needed is None else views_needed
        self._min_coverage = min_coverage
        self._blur_ratio = blur_ratio
        self._covered = np.zeros((grid[1], grid[0]), dtype=bool)
        # How far into each corner of the picture the board was seen, in the order of ``PICTURE_CORNERS``.
        self._corner_reach = np.zeros(len(PICTURE_CORNERS))
        # How sharp the board has looked, by size band.
        self._sharp_by_size: dict[int, _SizeMemory] = {}
        # How many counted views had a corner in each cell of the density grid.
        self._density = np.zeros(
            (math.ceil(grid[1] / _DENSITY_CELLS), math.ceil(grid[0] / _DENSITY_CELLS)), dtype=int
        )
        self._board_corners = spec.max_corners
        self._views = 0
        self._last_view_time = -math.inf
        self._counted: deque[BoardView] = deque(maxlen=_VIEW_MEMORY)
        # What reads the head track, and whether it is given every head pose that arrives. Until a caller
        # hands those over it gets the pose of each picture, and is held to what that can tell.
        self._dense = False
        self._reader = HeadTrackReader(lost_below_m_per_deg=_COARSE_LOST_M_PER_DEG, longest_step_s=_COARSE_STEP_S)
        # The head pose that came with each picture, with its time and whether the picture showed the board.
        self._head_track: deque[tuple[float, np.ndarray, bool]] = deque(maxlen=_POSE_MEMORY)
        # The position is solved from one stretch of sound tracking, which must be long enough to hold the
        # views its grade wants, a gap apart; or the views this take is asked for, when those are fewer.
        self._sound_seconds_wanted = _SOLVE_MARGIN * min(EXTRINSICS_VIEWS[0], self._views_needed) * min_view_gap_s
        # What the counted views amount to, kept between views: it changes only when one is counted.
        self._corner_coverage = self._tilt_spread = 0.0
        # Verdicts on measures that can shrink again, each kept as ``_holds`` says.
        self._reaching = self._tilted = self._moved = self._turned = self._pinned = False
        # The solve's floor on turning from the first pose is a Frobenius distance; this is it as an angle.
        self._turn_floor_deg = math.degrees(2.0 * math.asin(MIN_HEAD_ROTATION_FROBENIUS / (2.0 * math.sqrt(2.0))))

    def _judge_sharpness(
        self, gray: np.ndarray, detection: Detection | None, now_seconds: float
    ) -> tuple[float, bool]:
        """A frame's sharpness and whether it is blurred.

        Only a board that is found is judged. A frame without it is as soft where the board left the picture
        as where a smear hid it, and sensor noise makes the whole frame read sharper again as the board's edges
        fade.
        """
        # The whole frame's sharpness is reported for want of the board's.
        if detection is None:
            return sharpness(gray), False
        # The box around the corners found, widened to take in the squares at the board's rim.
        height, width = gray.shape[:2]
        low = np.floor(detection.corners.min(axis=0)).astype(int) - _REGION_PAD_PX
        high = np.ceil(detection.corners.max(axis=0)).astype(int) + _REGION_PAD_PX
        x0, x1 = np.clip([low[0], high[0]], 0, width)
        y0, y1 = np.clip([low[1], high[1]], 0, height)
        value = sharpness(gray[y0:y1, x0:x1])
        size = _square_size_px(detection, self._corner_grid)
        # Corners that are not neighbours do not tell the size of the squares, so not which frames to judge
        # this one against either.
        if size is None:
            return value, False
        # A square under a pixel is never detected; the floor only keeps the logarithm defined.
        place = _SIZE_BANDS_PER_OCTAVE * math.log2(max(size, 1.0))
        band = math.floor(place)
        memory = self._watched(band, now_seconds)
        # The band next to this one on the side the size is nearer holds frames as like this one as its own
        # band's far end does. Without it a smear a hair across a band's edge from the sharp frame of the
        # same view would open an empty band and go unjudged.
        beside = self._sharp_by_size.get(band + 1 if place - band >= 0.5 else band - 1)
        bars = [held.frames[0][1] for held in (memory, beside) if held is not None and held.frames]
        # Judged before this frame joins its band, so that no frame is measured against itself; the first
        # frame at a size and the sizes beside it has nothing to fall short of.
        blurred = bool(bars) and value < self._blur_ratio * max(bars)
        remembered = memory.frames
        # A glimpse of a few corners is a patch too small to say how sharp the board can look.
        if len(detection.ids) >= self._good_corners:
            # A remembered frame that is older and no sharper can never be the sharpest again. With those
            # dropped the sharpest is the first and the oldest, and the next is what the bar falls back to
            # when that one is forgotten: a blurred frame is remembered for then, and sets no bar before.
            while remembered and remembered[-1][1] <= value:
                remembered.pop()
            remembered.append((memory.watched_s, value))
        return value, blurred

    def _watched(self, band: int, now_seconds: float) -> _SizeMemory:
        """What is remembered of a size band, once this frame's time at it is counted and what is older than
        ``_SHARP_MEMORY_S`` of watching is forgotten."""
        memory = self._sharp_by_size.setdefault(band, _SizeMemory())
        # Time away at another size is not time spent learning how sharp this one can look: a camera that
        # comes back to a size after half a minute elsewhere is still held to what it showed there.
        if memory.last_seen is not None:
            memory.watched_s += min(now_seconds - memory.last_seen, _AWAY_GAP_S)
        memory.last_seen = now_seconds
        # Forgotten by time watched, not by how many frames came since: a smear brings as many as it lasts.
        while memory.frames and memory.watched_s - memory.frames[0][0] > _SHARP_MEMORY_S:
            memory.frames.popleft()
        return memory

    def _mark_covered(self, points: np.ndarray) -> None:
        """Record which grid cells the corners of this frame fall in."""
        rows, columns = self._covered.shape
        column = np.clip((points[:, 0] / self._size[0] * columns).astype(int), 0, columns - 1)
        row = np.clip((points[:, 1] / self._size[1] * rows).astype(int), 0, rows - 1)
        self._covered[row, column] = True

    def _is_new_view(self, view: BoardView) -> bool:
        """Whether a view differs from the last one counted: the corners both show have moved."""
        # The first view has nothing to be the same as.
        if not self._counted:
            return True
        last = self._counted[-1]
        _, here, there = np.intersect1d(view.ids, last.ids, return_indices=True)
        # A board seen by other corners altogether has plainly moved.
        if not here.size:
            return True
        shift = np.linalg.norm(view.image_points[here] - last.image_points[there], axis=1)
        # Against the board's extent in the picture, so that the same motion counts near and far. Tilting
        # in place moves the corners at the board's rim and hardly any other, so the rim is what is asked;
        # short of the very furthest corner, which one misread corner would be.
        return bool(
            np.percentile(shift, _SHIFT_PERCENTILE) >= _MIN_VIEW_SHIFT * np.ptp(view.image_points, axis=0).max()
        )

    def _credit_view(self, view: BoardView, whole: bool, blurred: bool, now_seconds: float) -> str | None:
        """Count a frame as a view when it is one. Returns what to tell the operator when it is not, where
        no other hint says so: None for a counted view, a blurred frame and one too soon after the last."""
        # The hint that the picture is smeared says all there is to say of a blurred frame.
        if blurred:
            return None
        # Too few corners for a view, or all of them along one line.
        if not whole:
            return _TOO_LITTLE_HINT
        # Frames a moment apart show the same view; only ones spaced out add something to solve from.
        if now_seconds - self._last_view_time < self._min_view_gap_s:
            return None
        # A camera held still shows one view however long it looks.
        if not self._is_new_view(view):
            return _SAME_VIEW_HINT
        self._views += 1
        self._last_view_time = now_seconds
        self._counted.append(view)
        # One sample for each part of the picture the view has a corner in, however many corners.
        rows, columns = self._density.shape
        column = np.clip((view.image_points[:, 0] / self._size[0] * columns).astype(int), 0, columns - 1)
        row = np.clip((view.image_points[:, 1] / self._size[1] * rows).astype(int), 0, rows - 1)
        sampled = np.zeros_like(self._density, dtype=bool)
        sampled[row, column] = True
        self._density += sampled
        # What the views amount to matters to the intrinsics alone. It is measured over as many views as
        # the solve picks, spread over the take as its picks are.
        if self._needs_coverage:
            picked = _spread_evenly(self._counted, DEFAULT_PICKS)
            self._corner_coverage = corner_coverage(picked, self._size)
            if self._measures_tilt:
                self._tilt_spread = tilt_spread(picked)
        return None

    def _evidence_record(self) -> dict[str, Any]:
        """What the counted views amount to as the solve's grade reads its own views, and whether that is
        enough for intrinsics that may be installed."""
        # Intrinsics are installed only when excellent, so that is the limit asked of each. Both figures can
        # come down again, as the views picked from a longer take are spread wider over it.
        asked = _SOLVE_MARGIN * INTRINSICS_COVERAGE[0]
        self._reaching = _holds(self._reaching, self._corner_coverage / asked)
        # Where tilt cannot be measured it is not held against the take: the solve's grade judges it.
        if not self._measures_tilt:
            return {
                "corner_coverage": self._corner_coverage,
                "tilt_spread": None,
                "enough": self._reaching,
                "asked": {"corner_coverage": asked, "tilt_spread": None},
            }
        tilt_asked = _SOLVE_MARGIN * INTRINSICS_TILT_SPREAD[0]
        self._tilted = _holds(self._tilted, self._tilt_spread / tilt_asked)
        return {
            "corner_coverage": self._corner_coverage,
            "tilt_spread": self._tilt_spread,
            "enough": self._reaching and self._tilted,
            # What each figure is held to, from below; None for one that is not held to anything.
            "asked": {"corner_coverage": asked, "tilt_spread": tilt_asked},
        }

    def _read_head_track(
        self,
        pose: np.ndarray | None,
        now_seconds: float,
        head_track: Sequence[tuple[float, np.ndarray]] | None,
    ) -> None:
        """Hand the reader of the head track what arrived: every head pose since the last picture when the
        caller gives those, the picture's own pose otherwise."""
        if head_track is None:
            # A caller that hands over every pose does so with each picture; one that never did gives this one.
            if not self._dense and pose is not None:
                self._reader.add([now_seconds], [pose])
            return
        if not self._dense:
            # What was read from one pose per picture was held to other limits: the reading starts again.
            self._dense = True
            self._reader = HeadTrackReader()
            self._head_track.clear()
        arrived = [(seconds, _usable_pose(given)) for seconds, given in head_track]
        arrived = [(seconds, given) for seconds, given in arrived if given is not None]
        if arrived:
            self._reader.add([seconds for seconds, _ in arrived], [given for _, given in arrived])

    def _sound_stretch(self, times: np.ndarray, shown: np.ndarray) -> tuple[np.ndarray, float]:
        """Which of the pictures' head poses the position can be solved from (those of the longest stretch of
        sound tracking that came with the board in view), and how many seconds with the board in view that
        stretch holds."""
        stretch = self._reader.stretches(times)
        # Time counts between two poses of one stretch when the later one's frame showed the board; a long
        # wait between two poses counts for no more than a look away would.
        counts = (stretch[1:] >= 0) & (stretch[1:] == stretch[:-1]) & shown[1:]
        waits = np.minimum(np.diff(times), _AWAY_GAP_S)
        seconds = np.bincount(stretch[1:][counts], waits[counts], int(stretch.max(initial=0)) + 1)
        # The longest; of stretches that are as long, as two that hold one pose each are, the later.
        longest = len(seconds) - 1 - int(np.argmax(seconds[::-1]))
        return (stretch == longest) & shown, float(seconds[longest])

    def _health_record(self, tracking: bool, now_seconds: float) -> dict[str, Any]:
        """How the head tracking itself is doing, as the reader of the head track has it; without the
        seconds of sound tracking, which the caller adds."""
        per_degree = self._reader.reading()
        limit = TRACK_FROZEN_M_PER_DEG if self._dense else _COARSE_LOST_M_PER_DEG
        unusable = self._reader.unusable_spans
        # Lost over the window up to now, or within a span the reader has found. It finds a span a moment
        # after the window tells of it, so a window that tells of one the reader has not yet is a loss more.
        below = per_degree is not None and per_degree < limit
        lost = below or bool(unusable and now_seconds <= unusable[-1][1])
        ahead = below and not (unusable and unusable[-1][1] >= now_seconds - TRACK_WINDOW_S)
        if not tracking:
            state = "no_pose"
        elif lost:
            state = "lost"
        else:
            state = "still" if per_degree is None else "tracked"
        ago = None
        if lost:
            ago = 0.0
        elif unusable:
            ago = float(now_seconds - unusable[-1][1])
        return {
            "state": state,
            "mm_per_degree": None if per_degree is None else 1000.0 * per_degree,
            "window_s": TRACK_WINDOW_S,
            "lost_seconds_ago": ago,
            "losses": len(unusable) + int(ahead),
            # Whether the figure is taken over every head pose that arrived, or over one for each picture,
            # and what it must stay above not to count as lost.
            "dense": self._dense,
            "lost_below_mm_per_degree": 1000.0 * limit,
            "stretches": self._reader.stretch_count,
        }

    def _head_record(
        self,
        head_pose: np.ndarray | None,
        board_in_view: bool,
        now_seconds: float,
        head_track: Sequence[tuple[float, np.ndarray]] | None,
    ) -> dict[str, Any]:
        """Take in the head pose that came with a frame, and the head poses that arrived since the last when
        given; how the head tracking is doing, how far the head has moved and turned in the sound tracking the
        position can be solved from, and whether that is enough."""
        # Tracking that drops out sends nothing, or a pose with holes in it, or one whose turn is no
        # rotation; none of them is motion.
        pose = _usable_pose(head_pose)
        tracking = pose is not None
        self._read_head_track(pose, now_seconds, head_track)
        # Kept in the order of their times: a pose given for a moment no later than the last one is left out.
        if tracking and (not self._head_track or now_seconds > self._head_track[-1][0]):
            self._head_track.append((now_seconds, pose, board_in_view))
        times = np.array([time for time, _, _ in self._head_track])
        track = np.array([pose for _, pose, _ in self._head_track]).reshape(-1, 4, 4)
        shown = np.array([seen for _, _, seen in self._head_track], dtype=bool)
        # The solve pairs head poses with views of the board, so motion made while the board is out of
        # view gives it nothing: the walk up to the board must not pass for moving around it. Nor does
        # motion outside the sound tracking the position is solved from.
        counted, sound_s = self._sound_stretch(times, shown)
        spread = turn = most = second = 0.0
        uncertainty = None
        if counted.any():
            # Moving, and turning from the first pose, as the solve judges them over a whole take.
            poses = track[counted]
            spread = float(poses[:, :3, 3].std(axis=0).max())
            turn = float(np.degrees(Rotation.from_matrix(poses[0, :3, :3].T @ poses[:, :3, :3]).magnitude().max()))
            # How the turning pins the camera, as the solve judges it over its views: over as many poses as
            # it picks views, spread over the take, and for a board that wanders one unit.
            picked = np.stack(_spread_evenly(poses, DEFAULT_PICKS))
            uncertainty = position_uncertainty_m(1.0, picked)
            # One pose turns about nothing, and the solve's measure has no second figure for it.
            if len(picked) > 1:
                most, second = (float(angle) for angle in head_turn_spread_deg(picked)[:2])
        # Each verdict takes the solve's own floor, or its grade's limit, and the margin over it.
        self._moved = _holds(self._moved, spread / (_SOLVE_MARGIN * MIN_HEAD_POSITION_STD_M))
        turned = min(turn / self._turn_floor_deg, most / MIN_HEAD_TURN_DEG) / _SOLVE_MARGIN
        self._turned = _holds(self._turned, turned)
        # The grade holds the position's uncertainty and the board's wander each to its own limit, so the
        # head has turned enough once a wander at its limit leaves the uncertainty within its own.
        allowed = EXTRINSICS_UNCERTAINTY_M[0] / EXTRINSICS_SPREAD_M[0]
        pinned = 0.0 if uncertainty is None else allowed / uncertainty
        self._pinned = _holds(self._pinned, min(second / MIN_HEAD_SECOND_TURN_DEG, pinned) / _SOLVE_MARGIN)
        return {
            "tracking": tracking,
            "position_spread_m": spread,
            "rotation_deg": turn,
            "turn_spread_deg": [most, second],
            "uncertainty_per_wander": uncertainty,
            "enough": self._moved and self._turned and self._pinned and sound_s >= self._sound_seconds_wanted,
            # What each figure above is held to: the first three from below, the last from above.
            "asked": {
                "position_spread_m": _SOLVE_MARGIN * MIN_HEAD_POSITION_STD_M,
                "rotation_deg": _SOLVE_MARGIN * self._turn_floor_deg,
                "turn_spread_deg": [_SOLVE_MARGIN * MIN_HEAD_TURN_DEG, _SOLVE_MARGIN * MIN_HEAD_SECOND_TURN_DEG],
                "uncertainty_per_wander": allowed / _SOLVE_MARGIN,
            },
            "health": {
                **self._health_record(tracking, now_seconds),
                "sound_seconds": sound_s,
                "sound_seconds_wanted": self._sound_seconds_wanted,
            },
        }

    def _coverage_record(self) -> dict[str, Any]:
        """The grid as plain data, with the corner cells and the edges between them reported on their own."""
        covered = self._covered
        border = np.ones_like(covered)
        border[1:-1, 1:-1] = False
        # The corner cells are reported by name, so the edge share is of the border cells between them.
        border[[0, 0, -1, -1], [0, -1, 0, -1]] = False
        # A fisheye solve is graded on how far out the board was seen, which a cell does not say: under a
        # 130-degree lens its innermost pixel looks 0.71 to 0.74 of the way to the picture's corner, short of
        # what installs.
        if self._model == FISHEYE:
            reached = self._corner_reach >= _CORNER_REACH
        else:
            reached = np.array([covered[0, 0], covered[0, -1], covered[-1, 0], covered[-1, -1]])
        return {
            "columns": covered.shape[1],
            "rows": covered.shape[0],
            "cells": covered.tolist(),
            "fraction": float(covered.mean()),
            "corners": {name: bool(done) for name, done in zip(PICTURE_CORNERS, reached)},
            "corner_reach": {name: float(reach) for name, reach in zip(PICTURE_CORNERS, self._corner_reach)},
            "edge_fraction": float(covered[border].mean()),
            "density": {
                "columns": self._density.shape[1],
                "rows": self._density.shape[0],
                "counts": self._density.tolist(),
                "fraction_twice": float((self._density >= _DENSITY_SAMPLES).mean()),
            },
            "asked": self._coverage_asked(),
        }

    def _coverage_asked(self) -> dict[str, Any]:
        """What the take's readiness holds each figure of the coverage to, under the figure's own name; None
        for a figure it asks nothing of."""
        # A take that solves no lens asks nothing of where in the picture the board was seen.
        if not self._needs_coverage:
            return dict.fromkeys(("fraction", "edge_fraction", "corners", "corner_reach"))
        return {
            "fraction": self._min_coverage,
            "edge_fraction": self._min_coverage,
            "corners": dict.fromkeys(PICTURE_CORNERS, True),
            # Only a fisheye solve is held to how far into a corner the board was seen; under the pinhole
            # model a corner is reached by its cell being covered.
            "corner_reach": dict.fromkeys(PICTURE_CORNERS, _CORNER_REACH) if self._model == FISHEYE else None,
        }

    def _coverage_hints(self, coverage: dict[str, Any]) -> list[str]:
        """What is left to cover, the corners first: distortion is solved from the rim of the picture.

        Each says to move the camera: when the position is solved too, the board must not move at all.
        """
        hints = []
        missing = [name for name, reached in coverage["corners"].items() if not reached]
        if missing:
            noun = "corner" if len(missing) == 1 else "corners"
            hint = (
                f"Take the board into the {_listed([name.replace('_', '-') for name in missing])} {noun} of the "
                "picture by moving the camera; it may hang partly out of frame."
            )
            # Where a corner is reached by how far in the board was seen, how far that is so far is said: the
            # cell may be covered and the corner still short.
            if self._model == FISHEYE:
                so_far = [f"{math.floor(100 * coverage['corner_reach'][name])}%" for name in missing]
                hint += (
                    f" So far it was seen {_listed(so_far)} of the way there, and "
                    f"{round(100 * _CORNER_REACH)}% is needed."
                )
            hints.append(hint)
        if coverage["edge_fraction"] < self._min_coverage:
            covered = self._covered
            sides = {"top": covered[0, 1:-1], "bottom": covered[-1, 1:-1], "left": covered[1:-1, 0]}
            sides["right"] = covered[1:-1, -1]
            open_sides = [name for name, cells in sides.items() if not cells.all()]
            noun = "edge" if len(open_sides) == 1 else "edges"
            hints.append(
                f"Run the board along the {_listed(open_sides)} {noun} of the picture by moving the camera."
            )
        if coverage["fraction"] < self._min_coverage:
            hints.append(
                "Sweep the board over the rest of the picture by moving the camera: "
                f"{round(100 * coverage['fraction'])}% is covered."
            )
        return hints

    def _evidence_hints(self, evidence: dict[str, Any]) -> list[str]:
        """What the counted views still lack for the intrinsics, as shares of what is asked."""
        hints = []
        # Cells are covered by any frame the solve could pick, and it picks few: slower, more of them count.
        if not self._reaching:
            reached = evidence["corner_coverage"] / (_SOLVE_MARGIN * INTRINSICS_COVERAGE[0])
            hints.append(
                "Move the camera more slowly over the picture: the views counted so far reach "
                f"{round(100 * reached)}% of what is needed of it."
            )
        # Views that are alike in tilt fit any focal length, however many they are.
        if self._measures_tilt and not self._tilted:
            tilted = evidence["tilt_spread"] / (_SOLVE_MARGIN * INTRINSICS_TILT_SPREAD[0])
            hints.append(
                "Tilt the camera more between views, up, down and to each side: the views counted so far "
                f"differ in tilt by {round(100 * tilted)}% of what is needed."
            )
        return hints

    @staticmethod
    def _loss_words(health: dict[str, Any]) -> str:
        """What a loss of the headset's position has cost the count of sound seconds."""
        if health["state"] == "lost":
            return "The headset's position is lost now: what is recorded meanwhile does not count."
        lost = f"The headset's position was last lost {round(health['lost_seconds_ago'])} s ago"
        # Found again in another place, what lies before and after cannot be solved from together.
        if health["stretches"] > 1:
            return f"{lost} and was found again somewhere else, so only the longest stretch of tracking counts."
        return f"{lost}: what was recorded meanwhile does not count."

    def _head_hints(self, head: dict[str, Any]) -> list[str]:
        """What the head has still to do; nothing once it has moved and turned enough, in sound tracking."""
        hints = []
        health = head["health"]
        # While views are short and nothing was lost, the count of views says as much: said once that
        # count no longer does.
        short = health["sound_seconds"] < self._sound_seconds_wanted
        if short and (health["losses"] or self._views >= self._views_needed):
            hint = (
                f"Keep going with the board in view: {math.floor(health['sound_seconds'])} of the "
                f"{math.ceil(self._sound_seconds_wanted)} seconds of sound head tracking needed are in."
            )
            # A loss holds the count back, which the operator would otherwise see it do unexplained.
            if health["losses"]:
                hint += f" {self._loss_words(health)}"
            hints.append(hint)
        if not self._moved:
            hints.append("Move your head more: lean and step from side to side and up and down.")
        most, second = head["turn_spread_deg"]
        # A head that has hardly turned is told to turn before it is told about what.
        if not self._turned:
            hints.append(_TURN_MORE_HINT)
        # Far enough, but mostly about one axis: the camera's place along that axis cannot be solved from
        # it. A head that turned evenly needs more of the same.
        elif not self._pinned:
            hints.append(
                "Turn your head about a second axis as well: look up and down, left and right, and tilt it "
                "sideways."
                if 2.0 * second < most
                else _TURN_MORE_HINT
            )
        return hints

    def _hints(
        self,
        visible: bool,
        blurred: bool,
        view_hint: str | None,
        coverage: dict[str, Any],
        evidence: dict[str, Any] | None,
        head: dict[str, Any] | None,
    ) -> list[str]:
        """Everything still to do, most useful first; empty when the take is ready."""
        hints = []
        # What blocks everything else comes first: without tracking or the board, nothing below can be done.
        if head is not None and not head["tracking"]:
            hints.append(HEAD_TRACKING_HINT)
        # A headset that sends poses and no longer knows where it is: nothing recorded meanwhile counts.
        if head is not None and head["health"]["state"] == "lost":
            hints.append(_LOST_HINT)
        # Only a board that is found can be called smeared.
        if not visible:
            hints.append(_NOT_FOUND_HINT)
        elif blurred:
            hints.append(_SMEARED_HINT)
        if self._needs_coverage:
            hints.extend(self._coverage_hints(coverage))
        if self._views < self._views_needed:
            # Said only while views are short: reaching a corner leaves little of the board in frame on purpose.
            if view_hint is not None:
                hints.append(view_hint)
            # Worded for the camera: when the position is solved the board must not move at all. And then
            # for where to stand: the lens alone is served by coming close, the position is not.
            how = (
                f"tilting the camera between views, {_STAND_HINT}."
                if self._needs_head_motion
                else "tilting the camera and changing its distance to the board between views."
            )
            hints.append(f"{self._views} of {self._views_needed} views collected: keep going, {how}")
        if evidence is not None:
            hints.extend(self._evidence_hints(evidence))
        # Head motion last: it comes about on its own while the operator looks at the board from new places.
        if head is not None:
            hints.extend(self._head_hints(head))
        return hints

    def _is_ready(
        self, coverage: dict[str, Any], evidence: dict[str, Any] | None, head: dict[str, Any] | None
    ) -> bool:
        """Whether the take now holds what the solve needs."""
        pictured = evidence is None or (
            all(coverage["corners"].values())
            and coverage["fraction"] >= self._min_coverage
            and coverage["edge_fraction"] >= self._min_coverage
            and evidence["enough"]
        )
        moved = head is None or head["enough"]
        return self._views >= self._views_needed and pictured and moved

    def observe(
        self,
        frame: np.ndarray,
        head_pose: np.ndarray | None,
        now_seconds: float,
        *,
        counts: bool = True,
        head_track: Sequence[tuple[float, np.ndarray]] | None = None,
    ) -> GuideStatus:
        """Take in one frame (grayscale or BGR), the head pose that came with it if any, and the current time.

        Runs one board detection. ``now_seconds`` spaces counted views apart and ages the frames that blur is
        judged against, so any steady clock does. With ``counts`` False the frame is looked at and reported but
        credited nothing (no view, no coverage, no head motion): for a frame the take will not hold what
        the solve needs of.

        ``head_track`` is every head pose that arrived since the last call, oldest first, as
        ``(seconds, pose)`` pairs on the clock of ``now_seconds``, each pose a 4x4 world-from-head like
        ``head_pose``; an empty one when none arrived. Given with every picture, it is what the head
        tracking's health and its sound seconds are read from, and a lost position is told as the solve
        tells it. Never given, those are read from the pictures' own poses, which tell only a position
        that stands still. ``head_pose`` stays the pose that goes with the picture.
        """
        gray = as_gray(frame)
        detection = self._detector.detect(gray)
        value, blurred = self._judge_sharpness(gray, detection, now_seconds)
        points = np.zeros((0, 2))
        whole, view_hint = False, None
        if detection is not None:
            # Corners are reported in the full image's pixels, whatever size the frame was fed at.
            scale = (self._size[0] / gray.shape[1], self._size[1] / gray.shape[0])
            points = detection.corners.astype(np.float64) * scale
            view = BoardView(0, detection.ids, points.astype(np.float32), self._detector.object_points(detection))
            # What the solve could pick: a view its lens model's solver can use.
            usable = usable_for(view, self._model)
            whole = usable and view.corners >= self._good_corners
            if counts:
                # A frame the solve would drop, or could never pick, covers nothing for it.
                if usable and not blurred:
                    self._mark_covered(points)
                    self._corner_reach = np.maximum(self._corner_reach, corner_reach([view], self._size))
                view_hint = self._credit_view(view, whole, blurred, now_seconds)
        head = None
        if self._needs_head_motion:
            head = self._head_record(head_pose, counts and whole, now_seconds, head_track)
        evidence = self._evidence_record() if self._needs_coverage else None
        coverage = self._coverage_record()
        ready = self._is_ready(coverage, evidence, head)
        if ready:
            # What the current frame lacks no longer matters once enough is in.
            hints = ["Enough has been captured: you can stop the take."]
        else:
            hints = self._hints(detection is not None, blurred, view_hint, coverage, evidence, head)
        return GuideStatus(
            image_size_wh=self._size,
            board_visible=detection is not None,
            corners=len(points),
            board_corners=self._board_corners,
            corner_points=points.tolist(),
            sharpness=value,
            blurred=bool(blurred),
            views=self._views,
            views_needed=self._views_needed,
            coverage=coverage,
            evidence=evidence,
            head=head,
            ready=ready,
            hints=hints,
        )


def annotate(frame_bgr: np.ndarray, status: GuideStatus) -> np.ndarray:
    """A copy of a BGR frame with the covered cells lightly tinted and the detected corners drawn, for a preview.

    The frame may be any size of the image's shape; the grid and the corners are scaled to it.
    """
    out = frame_bgr.copy()
    height, width = out.shape[:2]
    # The grid stretched to the frame; blended rather than painted, so the picture under it stays visible.
    cells = np.asarray(status.coverage["cells"], dtype=np.uint8)
    covered = cv2.resize(cells, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    out[covered] = (out[covered] * (1.0 - _TINT_STRENGTH) + np.array(_TINT) * _TINT_STRENGTH).astype(np.uint8)
    scale = (width / status.image_size_wh[0], height / status.image_size_wh[1])
    for x, y in status.corner_points:
        cv2.circle(out, (round(x * scale[0]), round(y * scale[1])), 3, _CORNER_COLOUR, -1, cv2.LINE_AA)
    return out
