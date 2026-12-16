# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The ChArUco calibration board: describing it, finding it in an image, and judging an image's sharpness.

A ChArUco board is a chessboard with an ArUco marker in every white square. Its inner chessboard corners are
identified one by one, so a view showing only part of the board is still usable. Lengths are in meters and
image points in pixels.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

#: Fewest squares along a side that still leaves inner corners to find.
_MIN_SQUARES = 3
#: More squares than any printed board has; larger values are typing mistakes.
_MAX_SQUARES = 64
#: Corners a layout must find in a frame before that frame says anything about which layout is printed.
_LOCK_MIN_CORNERS = 8
#: Wins in a row after which the detector stops trying the other layout.
_LOCK_AFTER_WINS = 3
#: Colour of drawn corners (BGR), chosen to stand out on a black-and-white board.
_CORNER_COLOUR = (0, 255, 0)


class CalibrationError(ValueError):
    """A calibration that cannot be done, for a reason an operator can act on.

    The message is shown to the operator as written, so it never contains a directory path.
    """


class BoardError(CalibrationError):
    """A board description that no printed board could have."""


def _is_length(value: Any) -> bool:
    """Whether a value is a finite real number, which a bool is not."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class BoardSpec:
    """The printed board: its squares (columns, rows), their size, the marker size and the marker dictionary."""

    squares: tuple[int, int] = (14, 9)
    square_length_m: float = 0.04
    marker_length_m: float = 0.03
    dictionary: str = "DICT_5X5_1000"

    def __post_init__(self) -> None:
        """Refuse a description OpenCV would accept silently and then never detect."""
        squares = self.squares
        # A bool is an int to Python, and a board is not True squares wide.
        counted = isinstance(squares, (tuple, list)) and len(squares) == 2 and all(type(n) is int for n in squares)
        if not counted or not all(_MIN_SQUARES <= n <= _MAX_SQUARES for n in squares):
            raise BoardError(f"the board needs between {_MIN_SQUARES} and {_MAX_SQUARES} squares along each side")
        # A record read from JSON carries a list; the spec is hashable only with a tuple.
        object.__setattr__(self, "squares", (squares[0], squares[1]))
        # A square of a meter or more is a length typed in the wrong unit, not a board.
        if not _is_length(self.square_length_m) or not 0 < self.square_length_m < 1:
            raise BoardError("the square length must be more than 0 and less than 1 meter")
        # A marker filling its square has no white margin left to be told apart by.
        if not _is_length(self.marker_length_m) or not 0 < self.marker_length_m < self.square_length_m:
            raise BoardError("the marker length must be more than 0 and less than the square length")
        # Plain floats, so the record serialises whatever numeric type the lengths arrived as.
        object.__setattr__(self, "square_length_m", float(self.square_length_m))
        object.__setattr__(self, "marker_length_m", float(self.marker_length_m))
        # OpenCV holds both lengths in single precision and, when they are no longer a positive marker inside a
        # longer square there, fails in a way that corrupts its heap: such a board must never reach it.
        if not np.float32(self.square_length_m) > np.float32(self.marker_length_m) > 0:
            raise BoardError("the square and marker lengths are too small or too close together to tell apart")
        name = self.dictionary
        # OpenCV names its dictionaries by integer constants; nothing else in the module is one.
        known = isinstance(name, str) and name.startswith("DICT_") and type(getattr(cv2.aruco, name, None)) is int
        if not known:
            raise BoardError(f"{name!r} is not an ArUco dictionary OpenCV knows")
        # OpenCV builds a board whose markers run past the dictionary without complaint; none of it detects.
        needed = squares[0] * squares[1] // 2
        available = int(self._dictionary().bytesList.shape[0])
        if needed > available:
            raise BoardError(
                f"{name} has {available} markers but a {squares[0]}x{squares[1]} board needs {needed}"
            )

    def _dictionary(self) -> cv2.aruco.Dictionary:
        """OpenCV's marker dictionary of this board."""
        return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))

    @property
    def max_corners(self) -> int:
        """Inner chessboard corners the whole board shows."""
        return (self.squares[0] - 1) * (self.squares[1] - 1)

    def charuco_board(self, legacy: bool = False) -> cv2.aruco.CharucoBoard:
        """OpenCV's model of the board, in the current layout or the one older generators printed."""
        board = cv2.aruco.CharucoBoard(
            self.squares, self.square_length_m, self.marker_length_m, self._dictionary()
        )
        board.setLegacyPattern(legacy)
        return board

    def to_record(self) -> dict[str, Any]:
        """The board as the keys a calibration file stores it under."""
        return {
            "charuco_squares": list(self.squares),
            "square_length_m": self.square_length_m,
            "marker_length_m": self.marker_length_m,
            "aruco_dict": self.dictionary,
        }

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> BoardSpec:
        """The board a calibration file or a request describes; a missing key is a ``BoardError``."""
        keys = ("charuco_squares", "square_length_m", "marker_length_m", "aruco_dict")
        # Anything but an object has none of the keys.
        missing = [key for key in keys if not isinstance(record, dict) or key not in record]
        if missing:
            raise BoardError(f"the board description is missing {', '.join(missing)}")
        return cls(*(record[key] for key in keys))


@dataclass(frozen=True, eq=False)
class Detection:
    """The board's corners found in one image."""

    #: Pixel coordinates, shape (n, 2), float32.
    corners: np.ndarray
    #: Which inner corner of the board each one is, shape (n,).
    ids: np.ndarray
    #: Whether the legacy layout found them.
    legacy: bool


@dataclass(frozen=True, eq=False)
class BoardView:
    """One frame's view of the board, as a solver needs it: matching image and board points."""

    #: The frame's index in its video.
    frame: int
    #: Which inner corner of the board each point is, shape (n,).
    ids: np.ndarray
    #: Pixel coordinates, shape (n, 2), float32.
    image_points: np.ndarray
    #: The same corners on the board, shape (n, 3), float32, in meters with Z zero.
    object_points: np.ndarray

    @property
    def corners(self) -> int:
        """How many corners the view shows."""
        return len(self.image_points)

    @property
    def spans_plane(self) -> bool:
        """Whether the corners fix the board's pose: at least four, and not all along one line of the board.

        A board hanging off the edge of the image often shows a single row of corners, from which neither a
        homography nor a pose follows. Board points that are not numbers span nothing.
        """
        if self.corners < 4:
            return False
        board = self.object_points[:, :2].astype(np.float64)
        # Said here, where a caller asks, and not by the decomposition below, which raises on them.
        if not np.all(np.isfinite(self.object_points)):
            return False
        # The second singular value is how far the corners reach across their best-fitting line.
        centred = board - board.mean(axis=0)
        spread = np.linalg.svd(centred, compute_uv=False)
        return bool(spread[1] > 1e-3 * spread[0])


class BoardDetector:
    """Finds the board in grayscale images, whichever of the two ChArUco layouts it was printed in.

    Generators before OpenCV 4.6 placed the markers on the other squares when the board has an even number
    of rows. The inner corners and their ids are the same either way, so views from both layouts mix freely.

    Trying both layouts costs two detections per image, so the detector settles on one. Where the two layouts
    are the same pattern it uses the standard one from the start. Otherwise a frame is a win for the layout
    that finds more corners in it, provided it finds at least ``_LOCK_MIN_CORNERS`` (or the whole of a smaller
    board); after ``_LOCK_AFTER_WINS`` wins in a row the other layout is no longer tried. A physical board
    has one layout, so this never needs undoing.
    """

    def __init__(self, spec: BoardSpec) -> None:
        """Build a detector per layout for ``spec``."""
        self.spec = spec
        self._boards = {legacy: spec.charuco_board(legacy) for legacy in (False, True)}
        self._detectors = {legacy: cv2.aruco.CharucoDetector(board) for legacy, board in self._boards.items()}
        # Compared through the boards themselves so the rule for when the layouts differ stays OpenCV's.
        markers = {legacy: np.asarray(board.getObjPoints()) for legacy, board in self._boards.items()}
        self._settled: bool | None = False if np.array_equal(markers[False], markers[True]) else None
        self._lock_corners = min(_LOCK_MIN_CORNERS, spec.max_corners)
        self._leader: bool | None = None
        self._wins = 0

    @property
    def legacy_layout(self) -> bool | None:
        """The layout detection has settled on: True for legacy, False for standard, None while undecided."""
        return self._settled

    def _detect_layout(self, gray: np.ndarray, legacy: bool) -> Detection:
        """One layout's corners in the image; an empty detection when it finds none."""
        corners, ids, _, _ = self._detectors[legacy].detectBoard(gray)
        if ids is None:
            return Detection(np.zeros((0, 2), np.float32), np.zeros(0, np.int32), legacy)
        return Detection(corners.reshape(-1, 2).astype(np.float32), ids.reshape(-1).astype(np.int32), legacy)

    def _note_win(self, best: Detection) -> None:
        """Count a frame's better layout towards settling on it; a frame with too few corners says nothing."""
        if len(best.ids) < self._lock_corners:
            return
        # A win for the other layout starts the count again, so one stray decode cannot decide it.
        self._wins = self._wins + 1 if self._leader == best.legacy else 1
        self._leader = best.legacy
        if self._wins >= _LOCK_AFTER_WINS:
            self._settled = best.legacy

    def detect(self, gray: np.ndarray) -> Detection | None:
        """The board's corners in a grayscale image, from the layout that finds more; None when none are found."""
        if self._settled is not None:
            best = self._detect_layout(gray, self._settled)
        else:
            standard, legacy = self._detect_layout(gray, False), self._detect_layout(gray, True)
            # A tie goes to the standard layout, the one current generators print.
            best = legacy if len(legacy.ids) > len(standard.ids) else standard
            self._note_win(best)
        return best if len(best.ids) else None

    def object_points(self, detection: Detection) -> np.ndarray:
        """Where the detected corners are on the board, shape (n, 3), from the layout that detected them."""
        board = self._boards[detection.legacy]
        points, _ = board.matchImagePoints(detection.corners.reshape(-1, 1, 2), detection.ids.reshape(-1, 1))
        return np.asarray(points, dtype=np.float32).reshape(-1, 3)

    def view(self, frame: int, detection: Detection) -> BoardView:
        """A detection in frame ``frame`` as the matched points a solver takes."""
        return BoardView(int(frame), detection.ids, detection.corners, self.object_points(detection))


def as_gray(image: np.ndarray) -> np.ndarray:
    """A grayscale copy of a BGR image; a grayscale image is returned as it is."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def sharpness(gray: np.ndarray) -> float:
    """How crisp the edges of a grayscale image are: about 1 for a step between two pixels, towards 0 as it smears.

    Along each image axis this is the energy of the second difference over that of the first, halved, which
    for an edge spread over ``k`` pixels is about ``1 / k`` whatever the edge's contrast and however many
    edges the image holds. The weaker axis is returned: motion blur smears along one direction and leaves the
    edges that run along it crisp. An image with no edges at all scores 0.
    """
    image = gray.astype(np.float64)
    scores = []
    for axis in (0, 1):
        first = np.diff(image, axis=axis)
        energy = float(np.square(first).sum())
        # A flat image has no edge to be crisp or smeared.
        scores.append(0.5 * float(np.square(np.diff(first, axis=axis)).sum()) / energy if energy else 0.0)
    return min(scores)


def draw_corners(image_bgr: np.ndarray, corners: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Draw detected corners and their ids onto a BGR image, in place; returns the image."""
    # OpenCV refuses an empty corner list.
    if len(corners):
        cv2.aruco.drawDetectedCornersCharuco(
            image_bgr,
            np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2),
            np.asarray(ids, dtype=np.int32).reshape(-1, 1),
            _CORNER_COLOUR,
        )
    return image_bgr
