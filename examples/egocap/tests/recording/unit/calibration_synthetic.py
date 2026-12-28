# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic truth shared by the calibration tests: known cameras, a board, and a small recorded episode.

Views come two ways. Exact views project the board's corners through the known camera, so a solver test
depends on no rendering. Rendered frames warp the board's own image by a pose's homography (no lens
distortion), or remap it through a fisheye lens, for the tests that need real detection.

The fisheye projection and its inverse are written out here from the model's definition and share no code
with the library, so a test that sets one against the other tests the library. Nothing here is a test.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import zarr
from scipy.spatial.transform import Rotation

from egocap.calibration.board import BoardSpec, BoardView
from egocap.calibration.files import FISHEYE, PINHOLE, Intrinsics
from egocap.calibration.frames import R_OPENXR_FROM_FLU, homogeneous, invert_pose
from egocap.recording.episode_store import EpisodeStore, FieldSpec, NumericSourceSpec, VideoSourceSpec

SIZE = (640, 480)
K_TRUE = np.array([[520.0, 0.0, 322.0], [0.0, 515.0, 238.0], [0.0, 0.0, 1.0]])
DIST_TRUE = np.array([-0.12, 0.05, 0.001, -0.0015, -0.01])
NO_DISTORTION = np.zeros(5)
#: The same camera as the one object the library passes about, with its distortion and without any.
PINHOLE_CAMERA = Intrinsics(K_TRUE, DIST_TRUE, SIZE, {}, PINHOLE)
IDEAL_CAMERA = Intrinsics(K_TRUE, NO_DISTORTION, SIZE, {}, PINHOLE)

#: A fisheye lens for the same picture: about 128 degrees across and 98 down, its furthest corner 80 degrees
#: off the axis, its principal point off centre, and close to but not quite the lens that spaces equal
#: angles equally.
FISHEYE_K = np.array([[282.0, 0.0, 326.0], [0.0, 280.0, 236.0], [0.0, 0.0, 1.0]])
FISHEYE_DIST = np.array([0.02, -0.004, 0.001, 0.0002])
FISHEYE_CAMERA = Intrinsics(FISHEYE_K, FISHEYE_DIST, SIZE, {}, FISHEYE)

#: An even number of rows, so the standard and the legacy layout are different patterns.
SPEC = BoardSpec(squares=(8, 6), square_length_m=0.05, marker_length_m=0.0375, dictionary="DICT_4X4_50")
CAMERA = "head_camera"
FPS = 30.0
START_TIME = 100.0

#: The camera's pose on the headset (forward-left-up) and the static board's pose in the world.
T_HEADSET_CAMERA = homogeneous(
    Rotation.from_euler("xyz", [-100, 4, -88], degrees=True).as_matrix(), [0.08, 0.02, -0.03]
)
T_WORLD_BOARD = homogeneous(Rotation.from_euler("xyz", [80, 5, 30], degrees=True).as_matrix(), [1.0, 0.4, 1.2])
T_OPENXR_FROM_FLU = homogeneous(R_OPENXR_FROM_FLU, np.zeros(3))

TRACKING = NumericSourceSpec(
    "pico_controller",
    (
        FieldSpec("head_pose", "float64", (4, 4)),
        FieldSpec("left_pose", "float64", (4, 4)),
        FieldSpec("right_pose", "float64", (4, 4)),
    ),
)
GLOVES = NumericSourceSpec(
    "manus_glove",
    (FieldSpec("left_hand_pose", "float64", (25, 4, 4)), FieldSpec("right_hand_pose", "float64", (25, 4, 4))),
)

#: Pixels per meter of the board image that frames are rendered from.
_RENDER_PPM = 1000


def board_pose(rx_deg, ry_deg, rz_deg, centre_in_camera, spec=SPEC):
    """T_camera_board for a board turned by the given angles with its middle at a point in the camera."""
    rotation = Rotation.from_euler("xyz", [rx_deg, ry_deg, rz_deg], degrees=True).as_matrix()
    middle = np.array(
        [spec.squares[0] * spec.square_length_m / 2, spec.squares[1] * spec.square_length_m / 2, 0.0]
    )
    return homogeneous(rotation, np.asarray(centre_in_camera, dtype=np.float64) - rotation @ middle)


def sweep_pose(s, spec=SPEC):
    """T_camera_board along a smooth sweep, ``s`` from 0 to 1: the board tilts about every axis and wanders
    over the image, while staying almost wholly in view."""
    a = 2 * np.pi * s
    angles = (28 * np.sin(a), 30 * np.sin(2 * a + 0.7), 22 * np.sin(3 * a + 0.3))
    where = (0.10 * np.sin(2 * a), 0.07 * np.cos(3 * a), 0.62 + 0.10 * np.sin(a + 1.0))
    return board_pose(*angles, where, spec)


def solver_poses(count=14):
    """Board poses spread along the sweep, for solver tests on exact views."""
    return [sweep_pose(i / count) for i in range(count)]


def fisheye_sweep_pose(s, spec=SPEC, reach=1.0):
    """T_camera_board along a sweep for a fisheye camera, ``s`` from 0 to 1: the board is held near, tilts
    about every axis, and is carried round the wide field, out to the picture's rim and partly past it.
    ``reach`` under 1 keeps it that share of the way in, short of the rim."""
    a = 2 * np.pi * s
    # Where the board sits, as angles off the camera's axis, and how far away.
    pan, tip = np.radians(52 * reach * np.sin(2 * a + 0.4)), np.radians(38 * reach * np.cos(3 * a))
    direction = np.array([np.sin(pan) * np.cos(tip), np.sin(tip), np.cos(pan) * np.cos(tip)])
    angles = (26 * np.sin(a), 28 * np.sin(2 * a + 0.7), 22 * np.sin(3 * a + 0.3))
    return board_pose(*angles, (0.30 + 0.06 * np.sin(a + 1.0)) * direction, spec)


def fisheye_solver_poses(count=30, reach=1.0):
    """Board poses spread along the fisheye sweep, for solver tests on exact views."""
    return [fisheye_sweep_pose(i / count, reach=reach) for i in range(count)]


def exact_view(frame, camera_board, spec=SPEC, K=K_TRUE, dist=DIST_TRUE, noise_px=0.0, seed=0, ids=None):
    """The board's corners projected exactly through a camera, optionally only some ids, optionally noisy."""
    corners = spec.charuco_board().getChessboardCorners().astype(np.float64)
    ids = np.arange(len(corners)) if ids is None else np.asarray(ids)
    rvec, _ = cv2.Rodrigues(camera_board[:3, :3])
    projected, _ = cv2.projectPoints(corners[ids], rvec, camera_board[:3, 3], K, dist)
    noise = np.random.default_rng(seed + frame).normal(0.0, noise_px, (len(ids), 2)) if noise_px else 0.0
    return BoardView(
        frame,
        ids.astype(np.int32),
        (projected.reshape(-1, 2) + noise).astype(np.float32),
        corners[ids].astype(np.float32),
    )


def _fisheye_radius(angle, dist):
    """Where a ray at an angle from the axis (radians) lands, in focal lengths from the principal point."""
    return angle * (1 + dist[0] * angle**2 + dist[1] * angle**4 + dist[2] * angle**6 + dist[3] * angle**8)


def fisheye_project(points_camera, K=FISHEYE_K, dist=FISHEYE_DIST):
    """Pixels of points in the camera's frame through a fisheye lens; a point behind the camera has none."""
    points = np.asarray(points_camera, dtype=np.float64).reshape(-1, 3)
    across = np.hypot(points[:, 0], points[:, 1])
    angle = np.arctan2(across, points[:, 2])
    # Along the axis there is no direction to scale, and the point lands on the principal point.
    scale = np.divide(_fisheye_radius(angle, dist), across, out=np.zeros(len(points)), where=across > 0)
    pixels = np.column_stack([K[0, 0] * points[:, 0] * scale + K[0, 2], K[1, 1] * points[:, 1] * scale + K[1, 2]])
    pixels[angle >= np.pi / 2] = np.nan
    return pixels


def fisheye_rays(pixels, K=FISHEYE_K, dist=FISHEYE_DIST):
    """The unit direction each pixel looks along through a fisheye lens whose curve rises all the way to 90
    degrees; NaN for a pixel past that."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    plane = (pixels - K[:2, 2]) / [K[0, 0], K[1, 1]]
    radius = np.hypot(plane[:, 0], plane[:, 1])
    low, high = np.zeros(len(radius)), np.full(len(radius), np.pi / 2)
    for _ in range(60):
        middle = (low + high) / 2
        beyond = _fisheye_radius(middle, dist) > radius
        low, high = np.where(beyond, low, middle), np.where(beyond, middle, high)
    angle = (low + high) / 2
    sideways = np.divide(np.sin(angle), radius, out=np.zeros(len(radius)), where=radius > 0)
    rays = np.column_stack([plane * sideways[:, None], np.cos(angle)])
    rays[radius >= _fisheye_radius(np.pi / 2, dist)] = np.nan
    return rays


def fisheye_view(frame, camera_board, spec=SPEC, K=FISHEYE_K, dist=FISHEYE_DIST, noise_px=0.0, seed=0, ids=None):
    """The board's corners as a fisheye camera sees them: those of ``ids`` (all, unless given) that land in
    the picture, optionally noisy."""
    corners = spec.charuco_board().getChessboardCorners().astype(np.float64)
    ids = np.arange(len(corners)) if ids is None else np.asarray(ids)
    projected = fisheye_project(corners[ids] @ camera_board[:3, :3].T + camera_board[:3, 3], K, dist)
    seen = (
        np.isfinite(projected).all(axis=1)
        & (projected[:, 0] >= 0)
        & (projected[:, 0] <= SIZE[0] - 1)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] <= SIZE[1] - 1)
    )
    ids, projected = ids[seen], projected[seen]
    noise = np.random.default_rng(seed + frame).normal(0.0, noise_px, projected.shape) if noise_px else 0.0
    return BoardView(
        frame, ids.astype(np.int32), (projected + noise).astype(np.float32), corners[ids].astype(np.float32)
    )


_FISHEYE_RAYS = {}


def render_fisheye(camera_board, spec=SPEC, legacy=False, K=FISHEYE_K, dist=FISHEYE_DIST, size=SIZE):
    """A BGR frame of the board at a pose, seen through a fisheye lens, on a gray background.

    The ideal picture of the board is remapped through the lens: each pixel of the frame looks along its
    ray, and takes the colour of the board where that ray meets it.
    """
    width = round(spec.squares[0] * spec.square_length_m * _RENDER_PPM)
    height = round(spec.squares[1] * spec.square_length_m * _RENDER_PPM)
    image = spec.charuco_board(legacy).generateImage((width, height))
    # The rays of a lens are the same for every frame, and there is one for each of its pixels.
    lens = (K.tobytes(), np.asarray(dist).tobytes(), size)
    if lens not in _FISHEYE_RAYS:
        across, down = np.meshgrid(np.arange(size[0], dtype=np.float64), np.arange(size[1], dtype=np.float64))
        _FISHEYE_RAYS[lens] = fisheye_rays(np.column_stack([across.ravel(), down.ravel()]), K, dist)
    rays = _FISHEYE_RAYS[lens]
    # A ray meets the board's plane where its direction, in the board's frame, has run out the camera's height
    # over that plane; one running away from the plane never does.
    in_board = rays @ camera_board[:3, :3]
    origin = -camera_board[:3, :3].T @ camera_board[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        along = -origin[2] / in_board[:, 2]
    meets = np.isfinite(along) & (along > 0)
    where = np.where(meets[:, None], origin[:2] + along[:, None] * in_board[:, :2], -1.0) * _RENDER_PPM
    # The board image is the board in pixels, read as ``render`` reads it. Measured: corners detected in such
    # a frame lie within 0.4 to 0.7 px of ``fisheye_view``, the most at the picture's rim; with the board
    # image shifted half a pixel either way they are all off by half a pixel one way.
    map_x = where[:, 0].reshape(size[1], size[0]).astype(np.float32)
    map_y = where[:, 1].reshape(size[1], size[0]).astype(np.float32)
    gray = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=128)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def render(camera_board, spec=SPEC, legacy=False, K=K_TRUE, size=SIZE):
    """A BGR frame of the board at a pose, seen by an undistorted camera, on a gray background."""
    width = round(spec.squares[0] * spec.square_length_m * _RENDER_PPM)
    height = round(spec.squares[1] * spec.square_length_m * _RENDER_PPM)
    image = spec.charuco_board(legacy).generateImage((width, height))
    # A point (X, Y, 0) of the board lands at K [r1 r2 t] (X, Y, 1); the board image is the board in pixels.
    plane = np.column_stack([camera_board[:3, 0], camera_board[:3, 1], camera_board[:3, 3]])
    homography = K @ plane @ np.diag([1 / _RENDER_PPM, 1 / _RENDER_PPM, 1.0])
    gray = cv2.warpPerspective(image, homography, size, flags=cv2.INTER_AREA, borderValue=128)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def blank_frame(size=SIZE):
    """A frame showing no board."""
    return np.full((size[1], size[0], 3), 128, dtype=np.uint8)


def head_pose_for(camera_board, headset_camera=T_HEADSET_CAMERA):
    """The recorded head pose (world from head, OpenXR axes) when the camera sees the static board at a pose."""
    world_head = T_WORLD_BOARD @ invert_pose(camera_board) @ invert_pose(headset_camera)
    return world_head @ invert_pose(T_OPENXR_FROM_FLU)


def write_episode(
    path,
    *,
    frames=60,
    camera=CAMERA,
    tracking=True,
    gloves=False,
    invert_head=False,
    static_head=False,
    legacy=False,
    show_board=True,
    camera_latency_s=0.0,
    tracking_hole=None,
    spec=SPEC,
    board_frames=None,
    still_from=None,
    fisheye=False,
    head_fault=None,
):
    """Write a small episode through the real store: a rendered sweep, and head poses that follow from it.

    Tracking runs at twice the frame rate, starting before the first frame and ending after the last, with
    every other sample on a frame's time. ``invert_head`` stores each head pose inverted, ``static_head``
    freezes it, ``camera_latency_s`` delays the recorded frame times, ``tracking=False`` leaves the tracking
    group without rows, and ``tracking_hole=(first, last)`` drops the tracking samples at those frames and
    between them. ``board_frames`` are the frames that show the board (all of them unless given), and from
    frame ``still_from`` on the sweep stops: the head holds still and every frame shows the same view.
    With ``fisheye`` the camera is ``FISHEYE_CAMERA`` and the sweep is the one that carries the board round
    its wide field. ``head_fault(k, head)`` gives the pose stored for tracking sample ``k`` (two to a frame,
    sample ``2 * i`` at frame ``i``) in place of its true pose ``head``: a headset whose tracking goes wrong.
    Returns the true T_camera_board of each frame.
    """
    video = VideoSourceSpec(camera, SIZE[0], SIZE[1], FPS, "opencv_mp4v", intrinsics=False)
    store = EpisodeStore(Path(path), (TRACKING, GLOVES), (video,))
    store.start_encoders()
    held = float("inf") if still_from is None else still_from

    along, draw = (fisheye_sweep_pose, render_fisheye) if fisheye else (sweep_pose, render)

    def sweep_at(frame):
        return along(min(frame, held) / frames, spec)

    truth = [sweep_at(i) for i in range(frames)]
    shown = range(frames) if board_frames is None else board_frames
    for i, camera_board in enumerate(truth):
        time = START_TIME + i / FPS + camera_latency_s
        image = draw(camera_board, spec, legacy) if show_board and i in shown else blank_frame()
        store.append_video(camera, image, time, time + 0.01)
    hole = range(0) if tracking_hole is None else range(2 * tracking_hole[0], 2 * tracking_hole[1] + 1)
    for k in range(-2, 2 * frames + 2) if tracking else ():
        if k in hole:
            continue
        time = START_TIME + k / (2 * FPS)
        head = head_pose_for(truth[0] if static_head else sweep_at(k / 2))
        if head_fault is not None:
            head = head_fault(k, head)
        left = homogeneous(np.eye(3), [0.1 * k, 0.0, 0.0])
        right = homogeneous(Rotation.from_euler("z", 2.0 * k, degrees=True).as_matrix(), [0.0, 0.1 * k, 0.0])
        fields = {"head_pose": invert_pose(head) if invert_head else head, "left_pose": left, "right_pose": right}
        store.append_numeric("pico_controller", time, time + 0.01, fields)
        if gloves:
            hand = np.broadcast_to(np.eye(4), (25, 4, 4)).copy()
            hand[:, 0, 3] = 0.01 * k
            store.append_numeric(
                "manus_glove", time, time + 0.01, {"left_hand_pose": hand, "right_hand_pose": 2 * hand}
            )
    store.seal()
    return truth


def position_stuck(first, last, then_off_by=None):
    """A ``head_fault`` for ``write_episode``: from tracking sample ``first`` to ``last`` the headset reports
    the place it had at ``first`` while its orientation stays true, as one that has lost its position does;
    after ``last`` it is true again, or off by ``then_off_by`` meters for the rest of the take."""
    held = {}

    def fault(k, head):
        out = head.copy()
        if k == first:
            held["at"] = head[:3, 3].copy()
        if first <= k <= last:
            out[:3, 3] = held["at"]
        elif k > last and then_off_by is not None:
            out[:3, 3] += then_off_by
        return out

    return fault


def position_carried(first, last, arm=(0.0, 0.035, -0.049), then_off_by=None):
    """A ``head_fault`` for ``write_episode``: from tracking sample ``first`` to ``last`` the headset reports a
    place that only its turning carries, on a fixed ``arm`` of 6 cm from where it was at ``first``, as one
    that has lost its position does; after ``last`` it is true again, or off by ``then_off_by`` meters."""
    held = {}

    def fault(k, head):
        out = head.copy()
        if k == first:
            held["at"] = head.copy()
        if first <= k <= last:
            out[:3, 3] = held["at"][:3, 3] + (head[:3, :3] - held["at"][:3, :3]) @ np.asarray(arm)
        elif k > last and then_off_by is not None:
            out[:3, 3] += then_off_by
        return out

    return fault


def position_off_from(first, off_by, last=None):
    """A ``head_fault`` for ``write_episode``: from tracking sample ``first`` on, or up to ``last`` when given,
    the headset reports its place off by ``off_by`` meters: a position that jumped."""

    def fault(k, head):
        out = head.copy()
        if k >= first and (last is None or k <= last):
            out[:3, 3] += off_by
        return out

    return fault


def worn_head_track(seconds, rate, lever=(0.0, 0.09, -0.09)):
    """Times and poses (world from head, OpenXR axes) of a headset on a head that looks about for ``seconds``,
    sampled ``rate`` times a second: it looks left and right and nods about the neck, which the headset sits
    off by ``lever``, and the body moves about under it, so that the headset's place moves some 5 mm for each
    degree the head turns."""
    times = np.arange(0.0, seconds, 1.0 / rate)
    turn = Rotation.from_euler(
        "yx",
        np.column_stack([20.0 * np.sin(2 * np.pi * 0.2 * times), 12.0 * np.sin(2 * np.pi * 0.15 * times + 1.0)]),
        degrees=True,
    )
    sway = np.column_stack(
        [
            0.15 * np.sin(2 * np.pi * 0.10 * times),
            0.06 * np.sin(2 * np.pi * 0.13 * times + 2.0),
            0.09 * np.sin(2 * np.pi * 0.08 * times + 4.0),
        ]
    )
    poses = np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
    poses[:, :3, :3] = turn.as_matrix()
    poses[:, :3, 3] = sway + turn.apply(lever)
    return times, poses


def carried_track(times, poses, start_s, seconds, then="true", arm=(0.0, 0.035, -0.049)):
    """The track of a headset that lost its position at ``start_s`` for ``seconds``: its turning alone
    carries the place it reports, on a fixed ``arm`` of 6 cm, from where it was. Afterwards the place is true
    again (``then="true"``, which leaps back to it), goes on from where it was carried to (``"on"``, no
    leap), or is off the truth by the meters given."""
    out = poses.copy()
    held = (times >= start_s) & (times < start_s + seconds)
    first, last = int(np.argmax(held)), int(np.flatnonzero(held)[-1])
    out[held, :3, 3] = poses[first, :3, 3] + (poses[held, :3, :3] - poses[first, :3, :3]) @ np.asarray(arm)
    after = times >= start_s + seconds
    if isinstance(then, str):
        out[after, :3, 3] += (out[last, :3, 3] - poses[last, :3, 3]) if then == "on" else 0.0
    else:
        out[after, :3, 3] += then
    return out


def write_bare_episode(path, *, camera="cam", video_frames=5, camera_rows=None, video_bytes=None, sources=None):
    """Write an episode in the recorder's layout by hand, for shapes the real store would refuse to write.

    The camera gets ``video_frames`` frames (frame ``i`` is filled with the value ``10 * i``) and
    ``camera_rows`` time rows (as many as frames unless given); ``video_bytes`` replaces the video file's
    content. ``sources`` maps a group name to its arrays, written as given.
    """
    path = Path(path)
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    rows = video_frames if camera_rows is None else camera_rows
    times = START_TIME + np.arange(rows) / FPS
    for name, arrays in {camera: {"capture_time": times, "receive_time": times}, **(sources or {})}.items():
        group = root.create_group(name)
        for field, values in arrays.items():
            group.create_array(field, data=np.asarray(values))
    video = path / f"{camera}.mp4"
    if video_bytes is not None:
        video.write_bytes(video_bytes)
        return path
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
    for i in range(video_frames):
        writer.write(np.full((48, 64, 3), 10 * i, dtype=np.uint8))
    writer.release()
    return path


def tree_snapshot(path):
    """Every file under a directory with its size and modification time, to show a tree was left untouched."""
    found = {}
    for directory, _, names in os.walk(path):
        for name in names:
            status = os.stat(os.path.join(directory, name))
            found[os.path.relpath(os.path.join(directory, name), path)] = (status.st_size, status.st_mtime_ns)
    return found


def rotation_error_deg(a, b):
    """The angle between two rotation matrices, in degrees."""
    return float(np.degrees(Rotation.from_matrix(np.asarray(a)[:3, :3] @ np.asarray(b)[:3, :3].T).magnitude()))
