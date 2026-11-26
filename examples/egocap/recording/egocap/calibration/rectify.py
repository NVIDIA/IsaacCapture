# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Planning the correction of a camera's video into the picture of an ideal pinhole camera.

A plan is made from a camera's intrinsics, the size of the picture to correct and an explicit output geometry.
It holds the output camera matrix, the maps from each output pixel to the source position it samples, and the
figures that describe the result. The maps are what the remap table file carries to the GPU step, and what a
preview or an offline copy applies here. The view is never searched for and nothing falls back.

Where the corrected picture is much smaller than the camera's, the maps are made an oversample times larger a
side than the picture asked for, and a box filter shrinks what they give to that picture: the camera bridge's
own downscale, which runs after its steps. The picture asked for is the one published and recorded.

A calibration or a geometry that would bake an error into video is refused, never adjusted: raw video can
always be corrected later, a wrongly corrected video cannot be undone.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import groupby
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .camera_model import field_limit_deg, normalised_rays
from .files import FISHEYE, PINHOLE, CalibrationFileError, Intrinsics, intrinsics_from_record, intrinsics_identity

#: A solve at or above this reprojection RMS is not rectified with: its error would be in every frame.
MAX_RECTIFICATION_RMS_PX = 0.5
#: A lens that moves three quarters of its picture less than this, for every 640 pixels of the picture's longer
#: side, was almost certainly solved on video that was already corrected. Measured at 640 pixels wide: 99.4% of
#: solves of corrected video, in both models at up to 0.3 px corner noise, stay under it, half of them under
#: 0.4 px; a -0.05 radial lens at 640x360 gives 4.7. The distance is in pixels, so it grows with the picture.
MIN_LENS_DISPLACEMENT_PX = 4.0
#: How far, as a share of the output's width or height, its principal point may sit from its centre. Measured at
#: balance 0 on fisheyes whose axis is 5% of the picture off centre: 0.135 at 130 by 100 degrees, 0.19 at 140.
MAX_PRINCIPAL_POINT_OFFSET = 0.15
#: Source pixels per output pixel above which one bilinear pass skips source pixels. Measured: past 2, stripes four
#: source pixels a period come out as moire at 80% of their contrast.
ALIASING_RATIO = 2.0
#: The largest side of the maps planned for: they and their checks take about a hundred bytes per pixel.
MAX_OUTPUT_SIDE_PX = 4096
#: The largest oversample: the camera bridge's box filter divides a picture by at most this.
MAX_OVERSAMPLE = 8
#: The largest source side OpenCV's remap takes: it addresses the source in 16 bits.
MAX_SOURCE_SIDE_PX = 32766

#: The record key that says a solve was made with a ChArUco board.
_BOARD_KEY = "charuco_squares"
#: Pixels a side of the grid the lens's displacement is measured on; the picture's corners are on it.
_DISPLACEMENT_GRID = 33
#: The longer side, in pixels, of the pictures ``MIN_LENS_DISPLACEMENT_PX`` was measured at.
_DISPLACEMENT_MEASURED_AT_PX = 640
#: How far past what a calibration saw of its lens a corrected picture may look before the plan says so, in
#: degrees: the angle a solve records is that of one corner, and the lens model does not end at it.
_REACH_MARGIN_DEG = 1.0
#: The record key that says how far from the optical axis a solve saw the board, in degrees.
_SEEN_KEY = "max_field_angle_deg"
#: Where a map entry that names no source pixel is sent before OpenCV applies it: wholly in the border.
_NO_SOURCE = -2.0
_OUTLINE_BGR = (0, 255, 0)
#: Fractional bits of the outline's coordinates, so its curve is drawn to an eighth of a pixel.
_OUTLINE_SHIFT = 3

#: The remap table file: a little-endian header, then one ``(sx, sy)`` float32 pair per output pixel, row by row.
_TABLE_MAGIC = b"ICRMAP01"
#: Magic, header size, source width and height, output width and height, flags, payload hash, reserved.
_TABLE_HEADER = struct.Struct("<8s6I2Q")
#: The largest width or height a table may name: up to here a float32 holds every pixel position exactly.
_TABLE_MAX_SIDE = 1 << 24
_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_U64 = (1 << 64) - 1
#: Bytes hashed in one vectorised step.
_FNV_BLOCK = 1 << 17
#: ``_FNV_POWERS[i]`` is the prime to the power ``i + 1``, modulo 2**64.
_FNV_POWERS = np.cumprod(np.full(_FNV_BLOCK, _FNV_PRIME, dtype=np.uint64))


class RectificationError(RuntimeError):
    """A calibration, a geometry or a frame that cannot be rectified; the message is fit to show an operator."""


class RemapTableError(RectificationError):
    """A remap table file that cannot be written or is refused when read; the message names the file."""


# --- the geometry asked for ------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class OutputGeometry:
    """The corrected picture that is asked for: its size, and which part of the lens's view it shows."""

    #: Width and height of the corrected picture as it is published and recorded, both even.
    size_wh: tuple[int, int]
    #: 0 keeps only what the source can supply everywhere, 1 keeps the source's whole field of view.
    balance: float = 0.0
    #: Above 1 widens the view chosen from ``balance``, below 1 narrows it.
    fov_scale: float = 1.0
    #: Whether output pixels with no source pixel are accepted; they are filled with black.
    allow_border: bool = False
    #: The camera matrix of the corrected picture stated outright. ``balance`` and ``fov_scale`` are then not
    #: used.
    K: np.ndarray | None = None
    #: How many times larger a side the correction is made than ``size_wh`` before a box filter shrinks it to
    #: that size. One bilinear pass skips source pixels where it reduces the camera's picture by much; made
    #: larger first, it does not.
    oversample: int = 1

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> OutputGeometry:
        """The geometry a camera's entry of the station's plan file states; ``plan_rectification`` checks it."""
        # Anything that is not an object has no keys to read, and would fail far from this sentence.
        if not isinstance(record, Mapping):
            raise RectificationError("a camera's rectification choice must be an object")
        return cls(
            size_wh=record.get("output_size_wh"),
            balance=record.get("balance", 0.0),
            fov_scale=record.get("fov_scale", 1.0),
            allow_border=record.get("allow_border", False),
            K=record.get("K"),
            oversample=record.get("oversample", 1),
        )

    def record(self) -> dict[str, Any]:
        """This geometry under the keys of the station's plan file, as JSON values."""
        geometry = checked_geometry(self)
        return {
            "output_size_wh": list(geometry.size_wh),
            "balance": geometry.balance,
            "fov_scale": geometry.fov_scale,
            "allow_border": geometry.allow_border,
            "K": None if geometry.K is None else geometry.K.tolist(),
            "oversample": geometry.oversample,
        }


def _number(value: Any) -> float | None:
    """``value`` as a float when it is a real, finite number; a bool is not one."""
    real = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))
    if not real:
        return None
    try:
        number = float(value)
    except OverflowError:
        # JSON can carry a whole number that no float can hold.
        return None
    return number if math.isfinite(number) else None


def _size(value: Any, what: str, largest: int) -> tuple[int, int]:
    """A picture size as two positive whole numbers no larger than ``largest``; anything else is refused."""
    try:
        size = tuple(value)
    except TypeError:
        # A size that is no sequence at all (a number, nothing) is answered like one of the wrong length.
        size = ()
    # A bool is an int to Python, and OpenCV would truncate a fractional size without saying so.
    whole = all(isinstance(n, (int, np.integer)) and not isinstance(n, (bool, np.bool_)) and n > 0 for n in size)
    if len(size) != 2 or not whole:
        raise RectificationError(f"the {what} size must be two positive whole numbers of pixels")
    # A size past this is a slip of the hand, and its maps would not fit in memory.
    if max(size) > largest:
        raise RectificationError(f"the {what} size may be at most {largest} pixels a side")
    return int(size[0]), int(size[1])


def _stated_matrix(value: Any) -> np.ndarray:
    """An output camera matrix stated outright, refused unless it is an ideal pinhole camera's."""
    wrong = "the output camera matrix must be 3x3 with positive focal lengths, no skew and a last row of 0 0 1"
    try:
        matrix = np.array(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        # Text, an object, rows of unequal length, or a whole number no float can hold.
        raise RectificationError(wrong) from None
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise RectificationError(wrong)
    # Skew and a perspective row are what no reader of the recorded matrix expects a picture to have.
    pinhole = matrix[0, 0] > 0 and matrix[1, 1] > 0 and matrix[0, 1] == 0 and matrix[1, 0] == 0
    if not pinhole or matrix[2].tolist() != [0.0, 0.0, 1.0]:
        raise RectificationError(wrong)
    matrix.setflags(write=False)
    return matrix


def checked_geometry(geometry: OutputGeometry) -> OutputGeometry:
    """``geometry`` with every field checked and in its plain type; ``RectificationError`` says what is wrong."""
    size = _size(geometry.size_wh, "output", MAX_OUTPUT_SIDE_PX)
    # The GPU step writes 4:2:0 video, whose chroma planes are half the size in each direction.
    if size[0] % 2 or size[1] % 2:
        raise RectificationError(
            f"the output size must be even in both directions, and {size[0]}x{size[1]} is not"
        )
    balance, fov_scale = _number(geometry.balance), _number(geometry.fov_scale)
    if balance is None or not 0.0 <= balance <= 1.0:
        raise RectificationError(
            "the balance must be a number from 0 (only what the camera supplies) to 1 (the camera's whole view)"
        )
    if fov_scale is None or fov_scale <= 0.0:
        raise RectificationError("the field-of-view scale must be a number above 0")
    # A flag read as true because it was the text "false" would let black borders into a recording.
    if not isinstance(geometry.allow_border, (bool, np.bool_)):
        raise RectificationError("allowing borders must be true or false")
    matrix = None if geometry.K is None else _stated_matrix(geometry.K)
    oversample = geometry.oversample
    whole = isinstance(oversample, (int, np.integer)) and not isinstance(oversample, (bool, np.bool_))
    # The bridge's box filter divides by a whole number, and by no more than this.
    if not whole or not 1 <= oversample <= MAX_OVERSAMPLE:
        raise RectificationError(f"the oversample must be a whole number from 1 to {MAX_OVERSAMPLE}")
    # The maps are made at the oversample times the size, and it is their side that is bounded.
    if max(size) * oversample > MAX_OUTPUT_SIDE_PX:
        raise RectificationError(
            f"the output size times the oversample may be at most {MAX_OUTPUT_SIDE_PX} pixels a side, and "
            f"{size[0]}x{size[1]} times {oversample} is more"
        )
    return OutputGeometry(size, balance, fov_scale, bool(geometry.allow_border), matrix, int(oversample))


# --- the gates on a calibration --------------------------------------------------------------------------------


def _rays(pixels: np.ndarray, camera: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Where each pixel looks, as normalised image coordinates, and whether the lens model reaches the pixel.

    The camera model's own inverse, which has no direction for a pixel past the radius where the distortion
    turns over, or at 90 degrees and more from a fisheye's axis.
    """
    rays = normalised_rays(pixels, camera)
    return rays, np.isfinite(rays).all(axis=1)


def _lens_displacement_px(camera: Intrinsics) -> float | None:
    """How far the lens moves points from where a lens without distortion would put them: the distance three
    quarters of the picture stay under.

    Measured where the model can be followed, on a grid over the picture; None when that is nowhere. It asks
    how much the lens bends light, not how large its coefficients are: an ideal fisheye has none. The largest
    distance is not used: at the corners, past the board, a solve of corrected video extrapolates to tens of
    pixels, as much as a real lens.
    """
    width, height = camera.image_size_wh
    columns, rows = np.meshgrid(
        np.linspace(0.0, width - 1.0, _DISPLACEMENT_GRID), np.linspace(0.0, height - 1.0, _DISPLACEMENT_GRID)
    )
    pixels = np.stack([columns.ravel(), rows.ravel()], axis=1)
    rays, reached = _rays(pixels, camera)
    if not reached.any():
        return None
    focal, centre = np.diag(camera.K)[:2], camera.K[:2, 2]
    moved = np.linalg.norm(rays[reached] * focal + centre - pixels[reached], axis=1)
    return float(np.percentile(moved, 75))


def _provenance_problems(record: Mapping[str, Any]) -> list[str]:
    """What a calibration record fails to say about how well, with what and for which lens model it was made."""
    problems: list[str] = []
    # Only a solve that states how well it fitted can be judged at all.
    rms = _number(record.get("rms_calibrate_camera"))
    if rms is None or rms < 0:
        problems.append("the calibration does not record its solve error, so its quality is unknown")
    elif rms >= MAX_RECTIFICATION_RMS_PX:
        problems.append(
            f"the solve error is {rms:.2f} px, and rectification needs one under {MAX_RECTIFICATION_RMS_PX:g} px"
        )
    # A file without its board was made some other way or edited by hand: nothing vouches for it.
    if not record.get(_BOARD_KEY):
        problems.append("the calibration does not record a ChArUco board, so how it was made is unknown")
    # The same numbers mean different lenses in the two models, so a guess from their count is not accepted.
    if record.get("model") not in (PINHOLE, FISHEYE):
        problems.append("the calibration does not say which lens model it was solved with")
    return problems


def _lens_problems(camera: Intrinsics) -> list[str]:
    """Why a camera's solved lens must not drive rectification, whatever its record says of how it was made."""
    # OpenCV answers a camera without focal lengths with numbers, not with an error.
    if not (camera.K[0, 0] > 0 and camera.K[1, 1] > 0):
        return ["the calibration's focal lengths are not positive"]
    moved = _lens_displacement_px(camera)
    if moved is None:
        return ["the calibration's lens model does not hold anywhere in its picture"]
    # The same lens moves a point more pixels in a larger picture, so the limit is for this picture's size.
    limit = MIN_LENS_DISPLACEMENT_PX * max(camera.image_size_wh) / _DISPLACEMENT_MEASURED_AT_PX
    # A plan's own checks cannot see this: correcting corrected video a second time looks sound and bends it.
    if moved < limit:
        return [
            f"the lens model moves three quarters of the picture less than {moved:.1f} px from where a lens "
            f"without distortion would put it, and a lens to correct moves it {limit:g} px or more at this "
            "picture size: the calibration was probably made on video that was already corrected, and a lens "
            "that bends this little needs no correcting"
        ]
    return []


def rectification_problems(record: Mapping[str, Any]) -> list[str]:
    """Why an intrinsics file's record must not drive rectification; empty means it may."""
    problems = _provenance_problems(record)
    try:
        camera = intrinsics_from_record(dict(record), "the calibration")
    except CalibrationFileError as unusable:
        # A record with no camera in it has no lens to judge; the file reader's sentence says what is missing.
        return [*problems, str(unusable)]
    return [*problems, *_lens_problems(camera)]


# --- planning --------------------------------------------------------------------------------------------------


def _before_box_filter(K: np.ndarray, divisor: int) -> np.ndarray:
    """The camera matrix of a picture that a box filter by ``divisor`` shrinks to the picture ``K`` is of.

    A box-filtered pixel's centre sits ``(d - 1) / 2`` pixels of the larger picture past ``d`` times its index.
    """
    larger = np.array(K, dtype=np.float64)
    larger[:2, :] *= divisor
    larger[:2, 2] += (divisor - 1) / 2.0
    return larger


def _box_filtered(picture: np.ndarray, divisor: int) -> np.ndarray:
    """A picture shrunk by a whole number as the camera bridge shrinks a stream: every pixel the mean of a
    ``divisor`` by ``divisor`` block, and a mean of whole numbers rounded half up."""
    height, width = picture.shape[0] // divisor, picture.shape[1] // divisor
    blocks = picture.reshape(height, divisor, width, divisor, *picture.shape[2:])
    # A picture of real numbers has no levels to round to.
    if not np.issubdtype(picture.dtype, np.integer):
        return blocks.mean(axis=(1, 3), dtype=np.float64).astype(picture.dtype)
    total, count = blocks.sum(axis=(1, 3), dtype=np.int64), divisor * divisor
    return ((total + count // 2) // count).astype(picture.dtype)


def _source_camera(calibration: Intrinsics, source_size_wh: tuple[int, int], divisor: Any) -> Intrinsics | str:
    """The calibrated camera in the pixels of the picture to correct, or why the two do not belong together.

    A divisor above 1 declares that the calibration was solved on this picture after a box downscale by it.
    """
    if not isinstance(divisor, (int, np.integer)) or isinstance(divisor, (bool, np.bool_)) or divisor < 1:
        return "the calibration divisor must be a whole number of at least 1"
    solved = calibration.image_size_wh
    # No other relation is accepted: a scale, a crop or a turn that is guessed corrects the wrong lens.
    if (solved[0] * divisor, solved[1] * divisor) != source_size_wh:
        picture = f"{source_size_wh[0]}x{source_size_wh[1]} picture"
        which = f"the {picture}" if divisor == 1 else f"the {picture} divided by {divisor}"
        return f"the calibration was solved at {solved[0]}x{solved[1]}, which is not {which}"
    return replace(calibration, K=_before_box_filter(calibration.K, divisor), image_size_wh=source_size_wh)


def _border_pixels(size_wh: tuple[int, int]) -> np.ndarray:
    """The centre of every pixel on a picture's border, as ``(x, y)`` rows."""
    right, bottom = size_wh[0] - 1.0, size_wh[1] - 1.0
    columns, rows = np.arange(size_wh[0], dtype=np.float64), np.arange(1.0, bottom)
    edges = [
        np.stack([columns, np.zeros_like(columns)], axis=1),
        np.stack([columns, np.full_like(columns, bottom)], axis=1),
        np.stack([np.zeros_like(rows), rows], axis=1),
        np.stack([np.full_like(rows, right), rows], axis=1),
    ]
    return np.concatenate(edges)


def _calibrate_again(camera: Intrinsics) -> str:
    """What calibrating again can do about a lens model that ends short of the picture it is asked for.

    More of the board at the edge extends a fisheye model. A radial-tangential model of a wide lens turns over
    inside the picture whatever it is shown, and only the fisheye model follows such a lens there.
    """
    advice = "calibrate again taking the board to the picture's edge"
    return f"{advice}, or solve the lens under the fisheye model" if camera.model == PINHOLE else advice


def _view_centre(camera: Intrinsics, balance: float, held_rays: np.ndarray) -> np.ndarray:
    """Where the corrected view of a lens is centred, in normalised image coordinates, by OpenCV's rule for the
    lens model.

    ``held_rays`` are the directions of the pixels the widest view holds (of a fisheye the picture's four edge
    midpoints), which the caller has checked the lens model reaches.
    """
    if camera.model == FISHEYE:
        # The rule of ``cv2.fisheye.estimateNewCameraMatrixForUndistortRectify``: the mean direction of the
        # edge midpoints. Applied here, to the midpoints where they are, with the camera model's own inverse:
        # that function takes them at whole pixels, and its inverse answers with numbers that mean nothing for
        # a midpoint next to the angle where the model turns over.
        return held_rays.mean(axis=0)
    width, height = camera.image_size_wh
    fitted, _valid_area = cv2.getOptimalNewCameraMatrix(
        camera.K, camera.dist, (width, height), balance, (width, height)
    )
    # That function puts its view between the outermost pixel centres, so the view's middle is theirs.
    return np.array(
        [((width - 1) / 2.0 - fitted[0, 2]) / fitted[0, 0], ((height - 1) / 2.0 - fitted[1, 2]) / fitted[1, 1]]
    )


def _fitted_matrix(camera: Intrinsics, geometry: OutputGeometry) -> np.ndarray:
    """The output camera matrix for the balance and field-of-view scale asked for.

    The view is centred where OpenCV's function for the lens model centres it. Its focal lengths are not
    taken: it fits them to a few border points and each direction apart, which leaves slivers without a source
    pixel at balance 0 and stretches the picture. The zoom is one factor on the lens's own focal lengths,
    fitted to the border OpenCV fits to: at balance 0 the view just stays inside every border pixel, at 1 it
    just holds the whole border (of a fisheye the edge midpoints: its corners no pinhole picture holds). The
    view is fitted
    for a picture of the source's size, then scaled to cover the output and centred on it.
    """
    width, height = camera.image_size_wh
    out_width, out_height = geometry.size_wh
    border = _border_pixels(camera.image_size_wh)
    right, bottom = width - 1.0, height - 1.0
    midpoints = np.array([[right / 2, 0.0], [right, bottom / 2], [right / 2, bottom], [0.0, bottom / 2]])
    # The pixels the wide end must hold, then the pixels the tight end must stay inside.
    held = midpoints if camera.model == FISHEYE else border
    rays, reached = _rays(np.concatenate([held, border]), camera)
    # Where the model does not reach the pixels a view is fitted to, OpenCV answers with a matrix of zeros, of
    # NaN or of numbers that mean nothing, so it is not asked.
    if not reached[: len(held)].all():
        raise RectificationError(
            "the lens model cannot be followed to the picture's edge (it turns over first, or the edge is 90 "
            "degrees or more off the axis), so no view can be fitted from a balance; state the output camera "
            f"matrix, or {_calibrate_again(camera)}"
        )
    looks = _view_centre(camera, geometry.balance, rays[: len(held)])
    focal = np.array([camera.K[0, 0], camera.K[1, 1]])
    # The zoom at which each pixel lies on the edge of a source-size view. The view spans the picture's whole
    # extent, so its outermost pixel centres sit half a pixel inside the fit.
    with np.errstate(divide="ignore"):
        on_edge = np.min(np.array([width, height]) / 2.0 / (focal * np.abs(rays - looks)), axis=1)
    tight, wide = np.max(on_edge[reached]), np.min(on_edge[: len(held)])
    zoom = ((1.0 - geometry.balance) * tight + geometry.balance * wide) / geometry.fov_scale
    # One factor for both directions keeps pixels square; what does not fit is cut equally from both sides.
    focal = focal * zoom * max(out_width / width, out_height / height)
    return np.array(
        [
            [focal[0], 0.0, (out_width - 1) / 2.0 - focal[0] * looks[0]],
            [0.0, focal[1], (out_height - 1) / 2.0 - focal[1] * looks[1]],
            [0.0, 0.0, 1.0],
        ]
    )


def _maps(camera: Intrinsics, K_out: np.ndarray, size_wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """For every pixel of a ``size_wh`` picture seen through ``K_out``, the source column and row it samples."""
    build = cv2.fisheye.initUndistortRectifyMap if camera.model == FISHEYE else cv2.initUndistortRectifyMap
    return build(camera.K, camera.dist, np.eye(3), K_out, size_wh, cv2.CV_32FC1)


def _inside(map_x: np.ndarray, map_y: np.ndarray, source_size_wh: tuple[int, int]) -> np.ndarray:
    """Which map entries name a source pixel, by the GPU step's own test: a positive one, so NaN is outside."""
    width, height = source_size_wh
    return (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)


@dataclass(frozen=True)
class SourcePixelsPerOutputPixel:
    """How many source pixels one step between neighbouring map entries crosses, along the direction that
    crosses most: what one bilinear pass reduces the camera's picture by."""

    #: At the centre of the corrected picture; 0 when the centre has no source pixel.
    centre: float
    #: At the place inside the source where it is largest.
    worst: float


def _footprint(
    map_x: np.ndarray, map_y: np.ndarray, inside: np.ndarray
) -> tuple[SourcePixelsPerOutputPixel, bool]:
    """The source pixels each output step crosses, and whether the map folds anywhere inside the source.

    Both come from the map's Jacobian between neighbouring pixels. A determinant that is not positive means the
    picture is mirrored there: past the radius where a lens model turns over, the map runs back into the source.
    """
    # Only where every pixel of a difference samples the source: elsewhere the output is fill, not picture, and
    # the map may run to numbers whose squares do not fit a float.
    sampled = inside[:-1, :-1] & inside[:-1, 1:] & inside[1:, :-1]
    across_x, across_y = (np.where(sampled, np.diff(values, axis=1)[:-1, :], 0.0) for values in (map_x, map_y))
    down_x, down_y = (np.where(sampled, np.diff(values, axis=0)[:, :-1], 0.0) for values in (map_x, map_y))
    determinant = across_x * down_y - down_x * across_y
    folds = bool(np.any(sampled & ~(determinant > 0)))
    # The larger singular value of the 2x2 Jacobian, from its squared norm and its determinant.
    norm = across_x**2 + across_y**2 + down_x**2 + down_y**2
    stretch = np.sqrt((norm + np.sqrt(np.maximum(norm**2 - 4.0 * determinant**2, 0.0))) / 2.0)
    centre = stretch[stretch.shape[0] // 2, stretch.shape[1] // 2]
    return SourcePixelsPerOutputPixel(float(centre), float(stretch.max())), folds


def _field_of_view_deg(K: np.ndarray, size_wh: tuple[int, int]) -> tuple[float, float]:
    """The horizontal and vertical angle a picture spans, from its first pixel's outer edge to its last's."""
    spans = []
    for axis, pixels in enumerate(size_wh):
        focal, centre = K[axis, axis], K[axis, 2]
        spans.append(math.degrees(math.atan((centre + 0.5) / focal) + math.atan((pixels - 0.5 - centre) / focal)))
    return spans[0], spans[1]


def _view_reach_deg(K: np.ndarray, inside: np.ndarray) -> float:
    """The largest angle from the lens's axis that a pixel of the corrected picture with a source pixel looks
    along, in degrees.

    The corrected camera is not turned against the lens, so each of its pixels looks where the lens does.
    """
    rows, columns = np.nonzero(inside)
    off_axis = np.hypot((columns - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1])
    return math.degrees(math.atan(off_axis.max()))


def _plan_id(camera: Intrinsics, K_out: np.ndarray, size_wh: tuple[int, int]) -> str:
    """A hash of everything that determines a plan's maps: the two cameras, the two sizes and the OpenCV build."""
    digest = hashlib.sha256()
    digest.update(camera.model.encode())
    digest.update(np.asarray([*camera.image_size_wh, *size_wh], dtype="<i8").tobytes())
    for numbers in (camera.K, camera.dist, K_out):
        digest.update(np.asarray(numbers, dtype="<f8").tobytes())
    digest.update(cv2.__version__.encode())
    return digest.hexdigest()


def _largest_oversample(size_wh: tuple[int, int]) -> int:
    """The largest oversample a corrected picture of this size can be planned at."""
    return min(MAX_OVERSAMPLE, MAX_OUTPUT_SIDE_PX // max(size_wh))


def share_text(part: float) -> str:
    """A share of a picture in percent, in digits an operator reads at a glance: none is said as none, a
    sliver as a sliver and never in exponent form, and a share near a limit keeps the digit that tells them
    apart."""
    percent = 100.0 * part
    if percent == 0.0:
        return "0%"
    if percent < 0.01:
        return "under 0.01%"
    return f"{percent:.2f}%" if percent < 1.0 else f"{percent:.1f}%"


@dataclass(frozen=True, eq=False)
class RectificationPlan:
    """A sound rectification of one camera's picture: the output camera, the maps and what they amount to."""

    #: The geometry that was asked for, checked.
    geometry: OutputGeometry
    #: The camera matrix of the corrected picture as it is published and recorded; its distortion is zero.
    K: np.ndarray
    #: The camera matrix of the picture the maps make, which a box filter by the oversample shrinks to the
    #: published one. The same as ``K`` at an oversample of 1.
    table_K: np.ndarray
    #: ``map_x[v, u]`` and ``map_y[v, u]`` are the source column and row that pixel ``(u, v)`` of the maps'
    #: picture samples, with integer coordinates at pixel centres. An entry outside the source means the pixel
    #: is filled.
    map_x: np.ndarray
    map_y: np.ndarray
    #: The calibration the plan rests on, as its file states it.
    calibration: Intrinsics
    #: The box downscale declared between the picture and the calibration.
    calibration_divisor: int
    #: The only picture size this plan corrects.
    source_size_wh: tuple[int, int]
    #: The calibrated camera matrix in the pixels of that picture.
    source_K: np.ndarray
    #: The share of the maps' pixels with no source pixel.
    outside_share: float
    #: The horizontal and vertical field of view of the corrected picture.
    field_of_view_deg: tuple[float, float]
    #: How much the one bilinear pass through the maps reduces the camera's picture: above ``ALIASING_RATIO``
    #: it skips source pixels. The box filter after it skips none.
    source_pixels_per_output_pixel: SourcePixelsPerOutputPixel
    #: The largest angle from the lens's axis the corrected picture looks along, in degrees.
    view_reach_deg: float
    #: How far from the axis the calibration saw the board, in degrees: the lens model is measured out to
    #: there and a guess beyond. None when the calibration's record does not say.
    calibrated_to_deg: float | None
    #: What an operator should know about a plan that is nevertheless sound.
    warnings: tuple[str, ...]
    #: The same for two plans exactly when their maps are the same.
    plan_id: str

    @property
    def size_wh(self) -> tuple[int, int]:
        """The size of a corrected picture as it is published and recorded."""
        return self.geometry.size_wh

    @property
    def table_size_wh(self) -> tuple[int, int]:
        """The size of the picture the maps make: the published size times the oversample."""
        width, height = self.geometry.size_wh
        return width * self.geometry.oversample, height * self.geometry.oversample

    @property
    def suggested_oversample(self) -> int:
        """The smallest oversample at which the one pass through the maps skips no source pixels, as far as
        the picture's size allows one: what to set where the plan warns of shimmer."""
        per_published_pixel = self.source_pixels_per_output_pixel.worst * self.geometry.oversample
        return max(1, min(math.ceil(per_published_pixel / ALIASING_RATIO), _largest_oversample(self.size_wh)))

    @property
    def principal_point(self) -> tuple[float, float]:
        """Where the lens's axis meets the corrected picture, in its pixels."""
        return float(self.K[0, 2]), float(self.K[1, 2])

    @cached_property
    def outside(self) -> np.ndarray:
        """Which pixels of the maps' picture have no source pixel and are filled."""
        return ~_inside(self.map_x, self.map_y, self.source_size_wh)

    @cached_property
    def _single_pass(self) -> tuple[np.ndarray, np.ndarray]:
        """The maps in the fixed-point form OpenCV applies, with every entry outside the source in the border.

        OpenCV blends a position within a pixel of the edge with the border and reads a NaN as a pixel on some
        machines; the GPU step fills both. Moving them out makes a preview show what the step produces.
        """
        map_x = np.where(self.outside, np.float32(_NO_SOURCE), self.map_x)
        map_y = np.where(self.outside, np.float32(_NO_SOURCE), self.map_y)
        return cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)

    def remap(self, frame_bgr: np.ndarray) -> np.ndarray:
        """The corrected copy of a source-size frame as the bridge publishes it: one bilinear pass through the
        maps, then a box filter by the oversample. Pixels with no source pixel are black."""
        height, width = frame_bgr.shape[:2]
        # OpenCV remaps a frame of any size without complaint, and the result would be a wrong picture.
        if (width, height) != self.source_size_wh:
            raise RectificationError(
                f"a {width}x{height} frame cannot be corrected by a plan made for "
                f"{self.source_size_wh[0]}x{self.source_size_wh[1]}"
            )
        made = cv2.remap(frame_bgr, *self._single_pass, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        # At an oversample of 1 the maps' picture is the published one.
        return made if self.geometry.oversample == 1 else _box_filtered(made, self.geometry.oversample)

    def figures(self) -> dict[str, Any]:
        """The numbers that describe the corrected picture, as JSON values."""
        return {
            "outside_share": self.outside_share,
            "field_of_view_deg": list(self.field_of_view_deg),
            "source_pixels_per_output_pixel": {
                "centre": self.source_pixels_per_output_pixel.centre,
                "worst": self.source_pixels_per_output_pixel.worst,
            },
            "principal_point": list(self.principal_point),
            "K": self.K.tolist(),
            "field_angle_deg": {"view": self.view_reach_deg, "calibrated": self.calibrated_to_deg},
            "oversample": self.geometry.oversample,
            "table_size_wh": list(self.table_size_wh),
            "suggested_oversample": self.suggested_oversample,
        }

    def metadata(
        self, *, calibration_file: str | None = None, calibration_sha256: str | None = None
    ) -> dict[str, Any]:
        """What is recorded beside video corrected by this plan: the corrected camera and what produced it.

        The top level reads as an intrinsics record of the corrected picture as it is published: at an
        oversample above 1, the picture after the box filter. The caller names the calibration file and its
        hash, which a plan made from parsed intrinsics does not know.
        """
        stated = self.geometry.K is not None
        figures = self.figures()
        return {
            "rectified": True,
            "model": PINHOLE,
            # The remap removed the distortion, so nothing measured on the output may apply the source's again.
            "dist_coeffs": [0.0] * 5,
            "image_size_wh": list(self.size_wh),
            "K": figures["K"],
            "R": np.eye(3).tolist(),
            "source_model": self.calibration.model,
            "source_image_size_wh": list(self.source_size_wh),
            "source_K": self.source_K.tolist(),
            "source_dist_coeffs": self.calibration.dist.tolist(),
            "calibration_divisor": self.calibration_divisor,
            # A stated matrix is the whole view: the two numbers below took no part in it.
            "balance": None if stated else self.geometry.balance,
            "fov_scale": None if stated else self.geometry.fov_scale,
            "allow_border": self.geometry.allow_border,
            "explicit_K": stated,
            "oversample": figures["oversample"],
            "table_size_wh": figures["table_size_wh"],
            "outside_share": figures["outside_share"],
            "field_of_view_deg": figures["field_of_view_deg"],
            "source_pixels_per_output_pixel": figures["source_pixels_per_output_pixel"],
            "field_angle_deg": figures["field_angle_deg"],
            "calibration": {
                "file": calibration_file,
                "sha256": calibration_sha256,
                "identity": intrinsics_identity(self.calibration),
                "calibrated_at": self.calibration.record.get("calibrated_at"),
                "rms_px": self.calibration.record.get("rms_calibrate_camera"),
            },
            "plan_id": self.plan_id,
            "opencv_version": cv2.__version__,
        }


def _refuse_far_centre(K_out: np.ndarray, geometry: OutputGeometry) -> None:
    """Refuse a fitted view whose principal point lies far from the corrected picture's centre.

    OpenCV centres a view on what the lens covers, which for a wide lens whose axis is off the picture's centre
    is far from the axis. A stated matrix is the operator's own placement and is not brought here.
    """
    width, height = geometry.size_wh
    off = max(abs(K_out[0, 2] - (width - 1) / 2.0) / width, abs(K_out[1, 2] - (height - 1) / 2.0) / height)
    if off > MAX_PRINCIPAL_POINT_OFFSET:
        # A wider view is centred nearer the axis, but at the widest there is no balance left to raise.
        remedy = "raise the balance, or state" if geometry.balance < 1.0 else "state"
        limit = f"{100.0 * MAX_PRINCIPAL_POINT_OFFSET:g}%"
        raise RectificationError(
            f"the corrected picture would be centred far off the lens's axis (its principal point "
            f"{share_text(off)} of the picture from the centre, and at most {limit} is accepted); {remedy} the "
            "output camera matrix"
        )


def _narrower(geometry: OutputGeometry) -> str:
    """What an operator can change to narrow a view that reaches past the source: only what this view used."""
    if geometry.K is not None:
        return "change the output camera matrix"
    return (
        "lower the balance or the field-of-view scale"
        if geometry.balance > 0.0
        else "lower the field-of-view scale"
    )


def plan_rectification(
    intrinsics: Intrinsics,
    source_size_wh: Any,
    geometry: OutputGeometry,
    *,
    calibration_divisor: int = 1,
) -> RectificationPlan:
    """Plan the correction of ``source_size_wh`` pictures of a calibrated camera into ``geometry``.

    The calibration must be for those pictures: solved at their size, or at their size divided by
    ``calibration_divisor`` when the pictures were box downscaled by it before the solve. The maps are made
    at the geometry's oversample times its size. Every refusal is a ``RectificationError`` whose message is
    one sentence for an operator.
    """
    geometry = checked_geometry(geometry)
    source = _size(source_size_wh, "source", MAX_SOURCE_SIDE_PX)
    camera = _source_camera(intrinsics, source, calibration_divisor)
    # Every reason the calibration cannot be used is told at once: each needs another fix.
    problems = [*_provenance_problems(intrinsics.record), *_lens_problems(intrinsics)]
    if isinstance(camera, str):
        raise RectificationError("; ".join([*problems, camera]))
    if problems:
        raise RectificationError("; ".join(problems))

    stated = geometry.K is not None
    K_out = geometry.K if stated else _fitted_matrix(camera, geometry)
    # Told before anything about the maps: a view centred this far off leaves pixels without a source and
    # folds, and those are its symptoms, not what the operator can act on.
    if not stated:
        _refuse_far_centre(K_out, geometry)
    # The maps make the picture that the bridge's box filter shrinks to the one asked for, so they are made
    # for the camera of that larger picture.
    oversample = geometry.oversample
    table_size = (geometry.size_wh[0] * oversample, geometry.size_wh[1] * oversample)
    K_table = _before_box_filter(K_out, oversample)
    map_x, map_y = _maps(camera, K_table, table_size)
    inside = _inside(map_x, map_y, source)
    footprint, folds = _footprint(map_x, map_y, inside)
    # A picture none of which is picture: a stated matrix that looks past the lens's view.
    if footprint.worst == 0.0:
        raise RectificationError("no part of the corrected picture comes from the camera's picture")
    if folds:
        raise RectificationError(
            "part of the corrected picture would show the scene mirrored: the lens model turns over inside the "
            f"view; narrow the view, or {_calibrate_again(camera)}"
        )
    reach, limit = _view_reach_deg(K_table, inside), field_limit_deg(camera)
    # Past the angle where a model's radial curve turns, and again where it changes sign, the maps still name
    # source pixels, and a view lying wholly beyond shows no fold: only the angle tells.
    if reach > limit:
        raise RectificationError(
            f"the corrected picture looks up to {reach:.0f} degrees off the lens's axis, and the lens model holds "
            f"only out to {limit:.0f} degrees; narrow the view, or {_calibrate_again(camera)}"
        )
    outside_share = 1.0 - float(np.mean(inside))
    if outside_share > 0.0 and not geometry.allow_border:
        raise RectificationError(
            f"{share_text(outside_share)} of the corrected picture has no source pixel; {_narrower(geometry)}, or "
            "allow borders"
        )

    warnings = []
    if footprint.worst > ALIASING_RATIO:
        # The pass through maps made larger crosses that many fewer source pixels, and the box filter after
        # it crosses none: the oversample that brings the pass under the limit is what cures this.
        per_published_pixel = footprint.worst * oversample
        needed, largest = math.ceil(per_published_pixel / ALIASING_RATIO), _largest_oversample(geometry.size_wh)
        remedy = (
            f"an oversample of {needed} avoids it"
            if needed <= largest
            else f"the largest oversample this size takes, {largest}, leaves {per_published_pixel / largest:.1f}, "
            "so a larger output or a narrower view is needed as well"
        )
        warnings.append(
            f"one pass of the correction covers up to {footprint.worst:.1f} source pixels a pixel: it skips "
            f"detail there, so fine texture will shimmer; {remedy}"
        )
    seen = _number(intrinsics.record.get(_SEEN_KEY))
    # Said, not refused: the model is sound where the board was seen, and how far a real lens lets a board be
    # detected has not been measured. A calibration that does not say how far it saw is not held to it.
    if seen is not None and reach > seen + _REACH_MARGIN_DEG:
        warnings.append(
            f"the corrected picture looks up to {reach:.0f} degrees off the lens's axis, and the calibration saw "
            f"the board only out to {seen:.0f} degrees: beyond that the lens model is a guess, so the picture's "
            "rim may be bent; calibrate again taking the board further out, or narrow the view"
        )
    for array in (K_out, K_table, map_x, map_y, camera.K):
        array.setflags(write=False)
    return RectificationPlan(
        geometry=geometry,
        K=K_out,
        table_K=K_table,
        map_x=map_x,
        map_y=map_y,
        calibration=intrinsics,
        calibration_divisor=int(calibration_divisor),
        source_size_wh=source,
        source_K=camera.K,
        outside_share=outside_share,
        field_of_view_deg=_field_of_view_deg(K_out, geometry.size_wh),
        source_pixels_per_output_pixel=footprint,
        view_reach_deg=reach,
        calibrated_to_deg=seen,
        warnings=tuple(warnings),
        plan_id=_plan_id(camera, K_table, table_size),
    )


# --- previews --------------------------------------------------------------------------------------------------


def _border_trace(plan: RectificationPlan) -> np.ndarray:
    """Where the corrected picture's border samples the source, walked once around, as ``(x, y)`` rows."""
    walk = []
    for values in (plan.map_x, plan.map_y):
        walk.append(np.concatenate([values[0, :], values[1:, -1], values[-1, -2::-1], values[-2:0:-1, 0]]))
    return np.stack(walk, axis=1).astype(np.float64)


def preview_tiles(frame_bgr: np.ndarray, plan: RectificationPlan) -> tuple[np.ndarray, np.ndarray]:
    """Two BGR pictures for judging a plan by eye: the frame as received, and the frame corrected.

    The received one is a copy with the area the corrected picture is taken from outlined in green: the plan's
    map followed along the output's border.
    """
    corrected = plan.remap(frame_bgr)
    received = frame_bgr.copy()
    width, height = plan.source_size_wh
    trace = _border_trace(plan)
    # A wide view's border runs far outside the source, or nowhere; only what is near the picture is drawn,
    # because a coordinate past OpenCV's integer range would be drawn somewhere else.
    middle, reach = np.array([width, height]) / 2.0, np.array([width, height]) * 1.5
    near = (np.abs(trace - middle) <= reach).all(axis=1)
    closed = bool(near.all())
    if not closed:
        # Started at a break, so that no stretch of the outline is cut in two by the walk's own start.
        first_gap = int(np.argmin(near))
        trace, near = np.roll(trace, -first_gap, axis=0), np.roll(near, -first_gap)
    # The outline scales with the picture so it survives being shown small.
    thickness = max(1, round(min(width, height) / 240))
    position = 0
    for drawn, group in groupby(near):
        length = len(list(group))
        if drawn:
            stretch = np.round(trace[position : position + length] * (1 << _OUTLINE_SHIFT)).astype(np.int32)
            cv2.polylines(received, [stretch], closed, _OUTLINE_BGR, thickness, cv2.LINE_AA, _OUTLINE_SHIFT)
        position += length
    return received, corrected


# --- the remap table file --------------------------------------------------------------------------------------


def _running_parity(bits: np.ndarray) -> np.ndarray:
    """For each position, whether an odd number of ``bits`` are set up to and including it."""
    size = bits.size
    packed = np.zeros(-(-size // 64) * 8, dtype=np.uint8)
    packed[: -(-size // 8)] = np.packbits(bits, bitorder="little")
    # Sixty-four positions a word: the parity runs along each word by doubling shifts, then from word to word.
    words = packed.view("<u8")
    for shift in (1, 2, 4, 8, 16, 32):
        words ^= words << shift
    carried = np.bitwise_xor.accumulate(words >> 63)
    words[1:] ^= carried[:-1] * np.uint64(_U64)
    return np.unpackbits(packed, count=size, bitorder="little")


def fnv1a64(data: bytes | bytearray | memoryview) -> int:
    """The FNV-1a 64-bit hash of ``data``, which a remap table file carries of its payload.

    The hash is a chain, one multiplication a byte. Its exclusive-or reaches only the low byte of the state,
    and bit k of that byte depends on the bits below it alone, so the low bytes are found a bit at a time for a
    whole block, and what remains is a sum of products modulo 2**64.
    """
    octets = np.frombuffer(data, dtype=np.uint8)
    multiplier = np.uint8(_FNV_PRIME & 0xFF)
    state = _FNV_OFFSET
    for start in range(0, octets.size, _FNV_BLOCK):
        block = octets[start : start + _FNV_BLOCK]
        low = state & 0xFF
        # mixed[n] becomes the low byte of the state before byte n, exclusive-ored with that byte.
        mixed = np.zeros(block.size, dtype=np.uint8)
        for bit in range(8):
            place = np.uint8(1 << bit)
            carry = (mixed * multiplier) & place
            found = _running_parity(((block & place) ^ carry) != 0) * place
            found ^= carry
            if low & place:
                found ^= place
            mixed |= found
        # Each step adds what the exclusive-or changed, then multiplies: a sum weighted by powers of the prime.
        change = mixed.astype(np.int64)
        change[1:] -= (mixed[:-1] * multiplier).astype(np.int64)
        change[0] -= low
        total = int(np.dot(change.view(np.uint64), _FNV_POWERS[block.size - 1 :: -1]))
        state = (state * int(_FNV_POWERS[block.size - 1]) + total) & _U64
    return state


def _even(size_wh: tuple[int, int]) -> bool:
    """Whether a size is one a 4:2:0 picture can have: both sides even and not zero."""
    return all(side > 0 and side % 2 == 0 for side in size_wh)


def write_remap_table(path: Path | str, plan: RectificationPlan) -> dict[str, Any]:
    """Write ``plan``'s maps as the remap table file the GPU step loads; returns the file's facts.

    The facts are ``{"file": base name, "fnv1a64": the payload's hash in hexadecimal, "bytes": the length}``.
    Entries outside the source are written as they are: the step fills them. The file appears whole or not at
    all. ``RemapTableError`` when the step could not use the table or the file cannot be written.
    """
    path = Path(path)
    # The step's reader refuses an odd source, and an operator should hear it before the stack is started.
    if not _even(plan.source_size_wh):
        raise RemapTableError(
            f"{path.name}: the GPU step corrects pictures with an even width and height, and the source is "
            f"{plan.source_size_wh[0]}x{plan.source_size_wh[1]}"
        )
    payload = np.stack([plan.map_x, plan.map_y], axis=-1).astype("<f4").tobytes()
    digest = fnv1a64(payload)
    # The step makes the maps' picture; at an oversample above 1 the bridge's own downscale then shrinks it.
    header = _TABLE_HEADER.pack(
        _TABLE_MAGIC, _TABLE_HEADER.size, *plan.source_size_wh, *plan.table_size_wh, 0, digest, 0
    )
    # Written beside the destination and renamed over it, so a reader never sees half a table. The name is
    # ours to choose, not a private temporary file's: the table gets the permissions of any new file.
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(temporary, "xb") as file:
            file.write(header)
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    except OSError:
        # The system's own message names the directory, which an operator is not shown.
        raise RemapTableError(f"{path.name} could not be written") from None
    finally:
        # Renamed away by now, or left by a failure or by an interrupt, which is no OSError: a launcher stopped
        # in the middle of the write would otherwise leave a file as large as the table behind.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            # Where the file could not even be made there is none to remove, and the refusal above stands.
            pass
    return {"file": path.name, "fnv1a64": f"{digest:016x}", "bytes": len(header) + len(payload)}


@dataclass(frozen=True, eq=False)
class RemapTable:
    """A remap table file's content: the two sizes and, for each output pixel, the source position it samples."""

    source_size_wh: tuple[int, int]
    output_size_wh: tuple[int, int]
    map_x: np.ndarray
    map_y: np.ndarray
    #: The payload's FNV-1a 64-bit hash, in hexadecimal, as ``write_remap_table`` reports it.
    fnv1a64: str


def _table_header(header: bytes, name: str) -> tuple[tuple[int, int], tuple[int, int], int]:
    """A table file's source size, output size and payload hash, after the checks that need the header alone."""
    if header[: len(_TABLE_MAGIC)] != _TABLE_MAGIC:
        raise RemapTableError(f"{name} is not a remap table")
    if len(header) < _TABLE_HEADER.size:
        raise RemapTableError(f"{name} ends inside its header")
    _magic, header_bytes, source_w, source_h, out_w, out_h, flags, digest, _reserved = _TABLE_HEADER.unpack(header)
    if header_bytes != _TABLE_HEADER.size:
        raise RemapTableError(
            f"{name} has a header of {header_bytes} bytes, and this reader knows the {_TABLE_HEADER.size}-byte one"
        )
    if flags != 0:
        raise RemapTableError(f"{name} has flags this reader does not know")
    sizes = f"source {source_w}x{source_h}, output {out_w}x{out_h}"
    if not _even((source_w, source_h)) or not _even((out_w, out_h)):
        raise RemapTableError(f"{name} has a zero or odd size ({sizes})")
    if max(source_w, source_h, out_w, out_h) > _TABLE_MAX_SIDE:
        raise RemapTableError(f"{name} has a size above {_TABLE_MAX_SIDE} ({sizes})")
    return (source_w, source_h), (out_w, out_h), digest


def read_remap_table(path: Path | str) -> RemapTable:
    """Read a remap table file, refusing what the GPU step's own reader refuses; errors name the file."""
    path = Path(path)
    name = path.name
    try:
        with open(path, "rb") as file:
            source, output, digest = _table_header(file.read(_TABLE_HEADER.size), name)
            expected = output[0] * output[1] * 8
            # Asked of the file, not found by reading: a header may announce more than any memory holds.
            length = os.fstat(file.fileno()).st_size
            if length != _TABLE_HEADER.size + expected:
                raise RemapTableError(
                    f"{name} is {length} bytes, which is not the length of a {output[0]}x{output[1]} table"
                )
            payload = file.read(expected)
    except OSError:
        raise RemapTableError(f"{name} could not be read") from None
    if fnv1a64(payload) != digest:
        raise RemapTableError(f"{name} is damaged: its payload does not match its hash")
    entries = np.frombuffer(payload, dtype="<f4").reshape(output[1], output[0], 2)
    return RemapTable(source, output, entries[..., 0], entries[..., 1], f"{digest:016x}")
