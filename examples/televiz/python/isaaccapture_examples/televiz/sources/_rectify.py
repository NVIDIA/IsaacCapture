# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stereo rectification for the sources that receive raw frames: loads
the calibration, applies source.rectify_alpha, and builds the remap tables
and the rectified intrinsics."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ..pipeline.config import ConfigError, SourceConfig
from ..pipeline.messages import CameraModel

log = logging.getLogger("isaaccapture.televiz.sources._rectify")

#: The first line of a file OpenCV's FileStorage writes. PyYAML refuses it:
#: a YAML directive has a space where this has a colon.
_OPENCV_HEADER = "%YAML:1.0"

#: The smallest region valid in both eyes, in pixels either way, to show.
_MIN_VALID_PX = 32

#: What a calibration must hold: the two lenses, then the pair's pose to
#: compute a rectification from, or the rectification it stores.
_LENS_KEYS = ("image_width", "image_height", "K1", "D1", "K2", "D2")
_COMPUTED_KEYS = (*_LENS_KEYS, "R", "T")
_STORED_KEYS = (*_LENS_KEYS, "R1", "R2", "P1", "P2")


def load_calib(path):
    """Load the stereo calibration; matrix keys become float64 numpy arrays.

    Accepts plain YAML (matrices as nested lists) and OpenCV FileStorage
    output (its ``%YAML:1.0`` first line and ``!!opencv-matrix`` tags).
    Raises ConfigError naming the path."""
    import yaml

    class _Loader(yaml.SafeLoader):
        pass

    def _opencv_matrix(loader, node):
        m = loader.construct_mapping(node, deep=True)
        rows, cols, data = int(m["rows"]), int(m["cols"]), m["data"]
        return [data[i * cols : (i + 1) * cols] for i in range(rows)]

    _Loader.add_constructor("tag:yaml.org,2002:opencv-matrix", _opencv_matrix)

    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        first, newline, rest = text.partition("\n")
        if first.rstrip() == _OPENCV_HEADER:
            # An empty first line keeps a parse error's line numbers right.
            text = newline + rest
        data = yaml.load(text, Loader=_Loader)
        if isinstance(data, dict):
            data = {
                k: (np.asarray(v, dtype=np.float64) if isinstance(v, list) else v)
                for k, v in data.items()
            }
    except OSError as exc:
        raise ConfigError(f"cannot open calib {path!r}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"cannot parse calib {path!r}: {exc}") from exc
    except (KeyError, TypeError, ValueError) as exc:
        # A matrix without its rows, cols or data, or one that is not numbers.
        raise ConfigError(
            f"calib {path!r} holds a malformed matrix: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise ConfigError(f"calib {path!r} is not a mapping")
    return data


def stereo_rectify_alpha(calib, alpha):
    """Recompute stereo rectification at the given OpenCV free-scaling alpha.

    Returns ``(R1, R2, P1, P2, roi, baseline_m)``. ``roi = (x0, y0, w, h)``
    is the largest rectangle valid in both eyes, even-aligned, and empty
    when OpenCV finds no pixel valid in both. One shared rectangle keeps
    the pair's intrinsics identical and its rows aligned. At alpha 0 it
    also removes the black border OpenCV can leave with wide-angle lenses."""
    import cv2

    cw, ch = int(calib["image_width"]), int(calib["image_height"])
    R1, R2, P1, P2, _Q, roi1, roi2 = cv2.stereoRectify(
        calib["K1"],
        calib["D1"],
        calib["K2"],
        calib["D2"],
        (cw, ch),
        calib["R"],
        calib["T"],
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=float(alpha),
    )
    baseline_m = float(-P2[0, 3] / P2[0, 0])
    x0 = max(roi1[0], roi2[0])
    y0 = max(roi1[1], roi2[1])
    x1 = min(roi1[0] + roi1[2], roi2[0] + roi2[2])
    y1 = min(roi1[1] + roi1[3], roi2[1] + roi2[3])
    w = max(x1 - x0, 0) & ~1  # even, as a subsampled chroma plane needs
    h = max(y1 - y0, 0) & ~1
    return R1, R2, P1, P2, (int(x0), int(y0), int(w), int(h)), baseline_m


@dataclass(frozen=True)
class Rectification:
    """What a source needs to rectify its frames and describe them."""

    model: CameraModel  # rectified intrinsics at the output size
    baseline_m: float
    src_wh: Tuple[int, int]  # calibrated sensor size (map values index this)
    out_wh: Tuple[int, int]  # rectified output size (maps are this size)
    mapLx: object  # float32 numpy dest->src maps
    mapLy: object
    mapRx: object
    mapRy: object
    R1: object  # left rectification rotation, rectified <- raw


def _require_side_by_side(P2, calib_ref) -> None:
    """Raise ConfigError unless the rectified projection ``P2`` puts the
    right eye beside the left one, to its right."""
    shift = np.asarray(P2, dtype=np.float64)[:, 3]
    # One eye above the other, or the two in the other order.
    if not shift[0] < 0.0 or np.abs(shift[1:]).max() > 1e-6 * -shift[0]:
        raise ConfigError(
            f"calib {calib_ref!r}: no positive baseline from the left eye "
            "to the right: the pair must be side by side, left first"
        )


def _require_keys(calib: dict, calib_ref, alpha: float) -> None:
    """Raise ConfigError unless ``calib`` holds what ``alpha`` needs."""
    needed = _COMPUTED_KEYS if alpha >= 0.0 else _STORED_KEYS
    missing = [key for key in needed if calib.get(key) is None]
    if missing:
        raise ConfigError(
            f"calib {calib_ref!r} lacks {', '.join(missing)}: "
            + ("rectifying it" if alpha >= 0.0 else "its stored rectification")
            + f" (source.rectify_alpha {alpha:g}) needs {', '.join(needed)}"
        )


def check_calibration_file(path: str, alpha: float) -> None:
    """Raise ConfigError unless the calibration file at ``path`` can be read
    and holds what ``alpha`` needs. Builds no maps."""
    _require_keys(load_calib(path), path, float(alpha))


def build_rectification(
    config: SourceConfig,
    tag: str,
    calib_path: str | None = None,
    calib: dict | None = None,
) -> Rectification:
    """Calibration -> rectification maps + rectified intrinsics, honoring
    ``source.rectify_alpha`` (-1 = the calibration's stored R1/P1; 0..1 =
    recompute and crop to the jointly valid rectangle). ``calib_path``
    overrides ``source.calibration``; ``calib`` is a calibration already in
    memory, for a camera that stores its own."""
    import cv2

    calib_ref = calib_path or config.calibration or tag
    if calib is None:
        calib = load_calib(calib_ref)
    alpha = float(config.rectify_alpha)
    _require_keys(calib, calib_ref, alpha)
    cw = int(calib["image_width"])
    ch = int(calib["image_height"])
    if alpha >= 0.0:
        R1, R2, P1, P2, roi, baseline_m = stereo_rectify_alpha(calib, alpha)
        _require_side_by_side(P2, calib_ref)
        rx0, ry0, rw, rh = roi
        if rw < _MIN_VALID_PX or rh < _MIN_VALID_PX:
            raise ConfigError(
                f"calib {calib_ref!r}: at source.rectify_alpha {alpha:g} the two "
                f"eyes have no common valid region to show ({rw}x{rh} pixels): "
                "check the calibration" + (", or lower the alpha" if alpha else "")
            )
        P1 = P1.copy()
        P2 = P2.copy()
        P1[0, 2] -= rx0
        P1[1, 2] -= ry0  # recenter principal point for the ROI crop
        P2[0, 2] -= rx0
        P2[1, 2] -= ry0
        fx, fy = float(P1[0, 0]), float(P1[1, 1])
        cx, cy = float(P1[0, 2]), float(P1[1, 2])
        out_w, out_h = rw, rh
        log.info(
            "%s: stereoRectify alpha=%.2f -> valid ROI %dx%d at (%d,%d)",
            tag,
            alpha,
            rw,
            rh,
            rx0,
            ry0,
        )
    else:
        import numpy as np

        R1, R2 = calib["R1"], calib["R2"]
        P1 = np.asarray(calib["P1"], dtype=np.float64)
        P2 = np.asarray(calib["P2"], dtype=np.float64)
        # The intrinsics come from P1, which the maps are built from, so
        # the two cannot disagree. The file's rectified_* keys are checked
        # against them below, so a stale or hand-edited file fails.
        fx, fy = float(P1[0, 0]), float(P1[1, 1])
        cx, cy = float(P1[0, 2]), float(P1[1, 2])
        if not (fx > 0.0 and fy > 0.0):
            # With the shift below negative too, the baseline would be.
            raise ConfigError(
                f"calib {calib_ref!r}: P1 holds no positive focal length "
                f"(fx={fx}, fy={fy})"
            )
        _require_side_by_side(P2, calib_ref)
        if not np.allclose(P1[:, :3], P2[:, :3], rtol=0.0, atol=1e-3):
            # The frame carries one camera model for both eyes.
            raise ConfigError(
                f"calib {calib_ref!r}: P1 and P2 differ in focal length or "
                "principal point, and this example takes one for both eyes. "
                "With R and T in the file, source.rectify_alpha from 0 to 1 "
                "computes a rectification that has one"
            )
        # The baseline comes from the projection pair, as the intrinsics
        # do, and the file's baseline_m is checked against it.
        baseline_m = float(-P2[0, 3] / P1[0, 0])
        stated = calib.get("baseline_m")
        if stated is not None and abs(float(stated) - baseline_m) > 0.01 * baseline_m:
            raise ConfigError(
                f"calib {calib_ref!r}: baseline_m={float(stated)} disagrees with "
                f"the value derived from P1/P2 ({baseline_m}), both in metres: "
                "a stale or inconsistent calibration"
            )
        out_w, out_h = cw, ch
        crop = calib.get("crop_rect")
        if crop is not None:
            # An optional shared crop of the rectified output, [x y w h]:
            # the output takes the crop's size and the principal point
            # shifts with it. Building the maps with the shifted P equals
            # building them in full and slicing.
            vals = [round(float(v)) for v in np.asarray(crop).ravel()]
            if len(vals) != 4:
                raise ConfigError(
                    f"calib {calib_ref!r}: crop_rect must be "
                    f"4 ints [x y w h], got {vals}"
                )
            x0, y0, rw, rh = vals
            if rw <= 0 or rh <= 0 or x0 < 0 or y0 < 0 or x0 + rw > cw or y0 + rh > ch:
                raise ConfigError(
                    f"calib {calib_ref!r}: crop_rect {vals} outside "
                    f"the rectified frame {cw}x{ch}"
                )
            P1 = P1.copy()
            P2 = P2.copy()
            P1[0, 2] -= x0
            P1[1, 2] -= y0
            P2[0, 2] -= x0
            P2[1, 2] -= y0
            cx, cy = float(P1[0, 2]), float(P1[1, 2])
            out_w, out_h = rw, rh
            log.info("%s: calib crop_rect -> %dx%d at (%d,%d)", tag, rw, rh, x0, y0)
        # A cropped calibration stores rectified_cx/cy relative to the
        # crop while P1/P2 stay uncropped. Trusting one and building maps
        # from the other is off by the crop offset, so a mismatch fails.
        for key, derived in (
            ("rectified_fx", fx),
            ("rectified_fy", fy),
            ("rectified_cx", cx),
            ("rectified_cy", cy),
        ):
            stored = calib.get(key)
            if stored is not None and abs(float(stored) - derived) > 0.5:
                raise ConfigError(
                    f"calib {calib_ref!r}: {key}={float(stored)} "
                    f"disagrees with the value derived from P1/crop_rect "
                    f"({derived}) — stale or inconsistent calibration"
                )

    mLx, mLy = cv2.initUndistortRectifyMap(
        calib["K1"], calib["D1"], R1, P1, (out_w, out_h), cv2.CV_32FC1
    )
    mRx, mRy = cv2.initUndistortRectifyMap(
        calib["K2"], calib["D2"], R2, P2, (out_w, out_h), cv2.CV_32FC1
    )
    log.info(
        "%s: src %dx%d -> out %dx%d rectified fx=%.1f baseline=%.4fm",
        tag,
        cw,
        ch,
        out_w,
        out_h,
        fx,
        baseline_m,
    )
    return Rectification(
        model=CameraModel(width=out_w, height=out_h, fx=fx, fy=fy, cx=cx, cy=cy),
        baseline_m=baseline_m,
        src_wh=(cw, ch),
        out_wh=(out_w, out_h),
        mapLx=mLx,
        mapLy=mLy,
        mapRx=mRx,
        mapRy=mRy,
        R1=R1,
    )


def picture_undistortion(K, D, R_out_from_picture, size, alpha: float):
    """Remap tables that turn the raw image of a camera's separate picture
    sensor into a pinhole image oriented like the output frame, and that
    image's intrinsics.

    ``alpha`` is OpenCV's free scaling: 0 keeps valid pixels only, 1 keeps
    the whole field of view with black where the lens saw nothing.
    """
    import cv2

    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    R = np.asarray(R_out_from_picture, dtype=np.float64)
    if not D.any() and np.array_equal(R, np.eye(3)) and K[0, 0] == K[1, 1]:
        # Nothing to undo. OpenCV 4.5's estimate puts the frame's edge one
        # pixel outside the image, which the loop below answers by zooming.
        new_K = K.copy()
    else:
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, size, float(alpha), size)
        # OpenCV scales the two axes independently to fill the frame, which
        # on a wide lens squeezes one of them. The longer focal length for
        # both keeps the pixels square and stays inside what the other axis
        # covered.
        new_K[0, 0] = new_K[1, 1] = max(new_K[0, 0], new_K[1, 1])
    while True:
        map_x, map_y = cv2.initUndistortRectifyMap(K, D, R, new_K, size, cv2.CV_32FC1)
        inside = (
            map_x.min() >= 0
            and map_x.max() <= size[0] - 1
            and map_y.min() >= 0
            and map_y.max() <= size[1] - 1
        )
        # OpenCV's estimate ignores the rotation, which can leave a sliver
        # of the output outside the lens. Zoom in until none is left.
        if alpha > 0 or inside:
            break
        if new_K[0, 0] > 4 * max(K[0, 0], K[1, 1]):
            raise ConfigError(
                "the picture sensor's calibration cannot fill the output at "
                "rectify_alpha 0: the lens does not see where the output looks"
            )
        new_K[0, 0] = new_K[1, 1] = new_K[0, 0] * 1.01
    model = CameraModel(
        width=size[0],
        height=size[1],
        fx=float(new_K[0, 0]),
        fy=float(new_K[1, 1]),
        cx=float(new_K[0, 2]),
        cy=float(new_K[1, 2]),
    )
    return map_x, map_y, model
