# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drawn stereo camera: a pair of eyes turning inside a scene file.

Its own logic runs everywhere, against stand-ins for the renderer and for
CuPy. The tests that draw need a CUDA device that EGL lists and the
renderer of ``isaaccapture``; they skip cleanly without them.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import yaml
from repo_paths import repo_root

from isaaccapture_examples.televiz_cameras.sources import (
    build_local_camera,
    build_stereo_camera,
    describe_stereo_camera,
    resolve_scene_paths,
)
from isaaccapture_examples.televiz_cameras.sources import _egl as egl
from isaaccapture_examples.televiz_cameras.sources import synthetic_scene as scene

ROOM = {
    "name": "room",
    "type": "synthetic",
    "stereo": True,
    "scene": "room",
    "width": 64,
    "height": 36,
    "fps": 1000,
}


def _renderer_available() -> bool:
    try:
        import cupy as cp

        gpu = egl.pci_address(cp.cuda.Device().pci_bus_id)
        scene._SceneRenderer.backend()
    except Exception:
        return False
    return gpu is not None and gpu in map(egl.pci_address, egl.egl_device_addresses())


requires_renderer = pytest.mark.skipif(
    not _renderer_available(),
    reason="needs a CUDA device that EGL lists and the renderer of isaaccapture",
)


def _read_any(source, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        frame = source.latest()
        if frame is not None:
            return frame
        time.sleep(0.001)
    raise AssertionError("no frame arrived")


def _wait_for(condition, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "it did not happen"
        time.sleep(0.001)


class _SceneClock:
    """In place of ``time`` in the scene's module: the test sets the time
    the drawings are stamped with, and so where the camera has turned to."""

    monotonic = staticmethod(time.monotonic)

    def __init__(self):
        self.ns = 0

    def monotonic_ns(self):
        return self.ns


def _drawing_at(source, clock, seconds, timeout_s=10.0):
    """The drawing of the scene ``seconds`` after its camera started."""
    clock.ns = int(seconds * 1e9)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        frame = source.latest()
        if frame is not None and frame.timestamp_ns == clock.ns:
            return frame
        time.sleep(0.001)
    raise AssertionError("no drawing stamped with that time arrived")


# ── which scene, and where its file is (no GPU needed) ──────────────


def test_a_scene_is_a_shipped_one_by_name_or_the_path_of_a_file():
    room = scene.scene_file("room")
    # Beside the module, wherever the example is installed.
    assert room == Path(scene.__file__).parent / "scenes" / "room.xml"
    assert room.is_file()
    assert scene.scene_file("~/worlds/Lab.XML") == Path.home() / "worlds" / "Lab.XML"
    assert scene.scene_file(Path("lab.xml")) == Path("lab.xml")
    for unknown in ("forest", "room.usd", 5, None):
        with pytest.raises(ValueError, match=r"unknown scene .* \(scenes: room, or"):
            scene.scene_file(unknown)


def test_the_shipped_room_config_names_the_room_as_a_stereo_camera():
    shipped = (
        repo_root()
        / "examples"
        / "televiz"
        / "cameras"
        / "configs"
        / "synthetic_room.yaml"
    )
    config = yaml.safe_load(shipped.read_text())
    (entry,) = config["cameras"]
    traits = describe_stereo_camera(entry)  # opens nothing
    assert entry["scene"] == "room" and traits.calibrated and traits.rectified
    assert entry["name"] in config["display"]["placements"]


def test_a_relative_scene_file_is_anchored_to_the_config(tmp_path):
    cfg = {
        "cameras": [
            {"name": "mine", "type": "synthetic", "scene": "worlds/lab.xml"},
            {"name": "named", "type": "synthetic", "scene": "room"},
            {"name": "absolute", "type": "synthetic", "scene": "/srv/lab.xml"},
            {"name": "bars", "type": "synthetic"},
            {"name": "clip", "type": "video", "path": "clip.mp4", "scene": "x.xml"},
        ]
    }
    resolve_scene_paths(cfg, tmp_path)
    mine, named, absolute, bars, clip = cfg["cameras"]
    assert mine["scene"] == str(tmp_path / "worlds" / "lab.xml")
    assert named["scene"] == "room" and absolute["scene"] == "/srv/lab.xml"
    assert "scene" not in bars and clip["scene"] == "x.xml"


def test_the_sources_load_where_isaaccapture_is_not_installed():
    code = (
        "import sys\n"
        "sys.modules['isaaccapture'] = None\n"  # as where it is not installed
        "import isaaccapture_examples.televiz_cameras.sources\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# ── the calibration and the motion (no GPU needed) ──────────────────


def test_the_calibration_is_a_rectified_pinhole_pair_a_baseline_apart():
    calibration = scene.scene_calibration(1280, 720)
    assert calibration.rectified
    assert (calibration.width, calibration.height) == (1280, 720)
    np.testing.assert_array_equal(
        calibration.left_K, [[800.0, 0.0, 639.5], [0.0, 800.0, 359.5], [0.0, 0.0, 1.0]]
    )
    np.testing.assert_array_equal(calibration.right_K, calibration.left_K)
    assert not calibration.left_D.any() and not calibration.right_D.any()
    np.testing.assert_array_equal(calibration.R, np.eye(3))
    np.testing.assert_array_equal(calibration.T, [-0.063, 0.0, 0.0])
    # The focal length follows the width; the axis stays in the middle.
    small = scene.scene_calibration(640, 480).left_K
    assert (small[0, 0], small[1, 1], small[0, 2], small[1, 2]) == (
        400.0,
        400.0,
        319.5,
        239.5,
    )


def test_the_drawn_camera_holds_still_then_swings_and_nods():
    np.testing.assert_array_equal(scene.scene_rotation(0.0), np.eye(3))
    np.testing.assert_array_equal(scene.scene_rotation(scene.STILL_S), np.eye(3))
    forward = np.array([0.0, 0.0, 1.0])
    # A quarter of the swing's period in: turned fully to the right.
    turned = scene.scene_rotation(scene.STILL_S + scene.YAW_PERIOD_S / 4.0) @ forward
    assert np.degrees(np.arctan2(turned[0], turned[2])) == pytest.approx(scene.YAW_DEG)
    # A quarter of the nod's period in: tilted fully up, which is -y.
    nodded = scene.scene_rotation(scene.STILL_S + scene.PITCH_PERIOD_S / 4.0) @ forward
    assert np.degrees(np.arcsin(-nodded[1])) == pytest.approx(scene.PITCH_DEG)
    rotation = scene.scene_rotation(scene.STILL_S + 3.3)
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert (scene.STILL_S, scene.YAW_DEG, scene.YAW_PERIOD_S) == (2.0, 35.0, 10.0)
    assert (scene.PITCH_DEG, scene.PITCH_PERIOD_S) == (8.0, 7.0)


# ── the camera against stand-ins (no GPU needed) ────────────────────


def _host_arrays():
    """In place of CuPy: frames in host memory, and a GPU in name only."""

    class Device:
        id = 0
        pci_bus_id = "0000:01:00.0"

        def __init__(self, _id=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    stream = types.SimpleNamespace(null=types.SimpleNamespace(synchronize=lambda: None))
    module = types.ModuleType("cupy")
    module.empty, module.uint8 = np.empty, np.uint8
    module.asarray, module.copyto = np.asarray, np.copyto
    module.cuda = types.SimpleNamespace(Device=Device, Stream=stream)
    return module


class _Drawer:
    """In place of the renderer. Both eyes of drawing ``n`` carry ``n`` in
    red, and blue above 255; green tells the eyes apart. Drawings are
    counted across drawers, so a camera that starts again carries on. Like
    the renderer, it hands out the same two images every time."""

    made: ClassVar[list] = []
    drawings: ClassVar[list] = [0]
    #: Raised in place of making the next drawer.
    fails: ClassVar = None

    @staticmethod
    def backend():
        return None

    def __init__(self, scene_path, calibration, gpu):
        if _Drawer.fails is not None:
            raise _Drawer.fails
        self.scene_path, self.calibration, self.gpu = scene_path, calibration, gpu
        shape = (calibration.height, calibration.width, 4)
        self._left, self._right = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
        self.rotations = {}
        self.threads = [threading.get_ident()]
        self.closed = threading.Event()
        _Drawer.made.append(self)

    def draw(self, rotation):
        _Drawer.drawings[0] += 1
        number = _Drawer.drawings[0]
        self.rotations[number] = rotation
        self.threads.append(threading.get_ident())
        for image, green in ((self._left, 0), (self._right, 255)):
            image[...] = (number % 256, green, number // 256, 255)
        return self._left, self._right

    def close(self):
        self.threads.append(threading.get_ident())
        self.closed.set()


@pytest.fixture
def drawers(monkeypatch):
    """The camera on stand-ins for the renderer and for CuPy. Yields the
    drawers it makes, one per session."""
    monkeypatch.setitem(sys.modules, "cupy", _host_arrays())
    monkeypatch.setattr(scene, "_SceneRenderer", _Drawer)
    monkeypatch.setattr(_Drawer, "made", [])
    monkeypatch.setattr(_Drawer, "drawings", [0])
    monkeypatch.setattr(_Drawer, "fails", None)
    return _Drawer.made


def _drawing_of(frame):
    """Which drawing each eye of ``frame`` shows, and each eye's green."""
    left, right = frame.image[0, 0], frame.image_right[0, 0]
    return (
        int(left[0]) + 256 * int(left[2]),
        int(right[0]) + 256 * int(right[2]),
        int(left[1]),
        int(right[1]),
    )


def test_a_frame_holds_both_eyes_of_one_drawing_stamped_when_it_was_drawn(
    drawers, monkeypatch
):
    clock = _SceneClock()
    monkeypatch.setattr(scene, "time", clock)
    source = build_stereo_camera(ROOM)
    assert (source.spec.name, source.spec.width, source.spec.height) == ("room", 64, 36)
    assert source.spec.pixel_format == "rgba8" and source.imu() is None
    source.start()
    try:
        for seconds in (0.5, scene.STILL_S + 1.0, scene.STILL_S + 2.5):
            frame = _drawing_at(source, clock, seconds)
            assert frame.image.shape == frame.image_right.shape == (36, 64, 4)
            left, right, left_green, right_green = _drawing_of(frame)
            assert left == right, "the two eyes are of different drawings"
            assert (left_green, right_green) == (0, 255)
            # What was drawn is where the camera says it was at that stamp.
            np.testing.assert_array_equal(
                drawers[0].rotations[left], source.rotation_at(frame.timestamp_ns)
            )
            np.testing.assert_allclose(
                source.rotation_at(frame.timestamp_ns),
                scene.scene_rotation(seconds),
                atol=1e-12,
            )
    finally:
        source.stop()
    (drawer,) = drawers
    assert drawer.scene_path == scene.scene_file("room")
    assert drawer.calibration is source.calibration()
    assert drawer.gpu == "0000:01:00.0"
    # Made, used and closed on one thread, which is the camera's own.
    assert drawer.closed.is_set() and len(set(drawer.threads)) == 1
    assert drawer.threads[0] != threading.get_ident()


def test_a_drawn_frame_stays_intact_while_the_reader_holds_it(drawers):
    source = build_stereo_camera(ROOM)
    source.start()
    try:
        held = _read_any(source)
        before = held.image.copy(), held.image_right.copy()
        number = _drawing_of(held)[0]
        _wait_for(lambda: _Drawer.drawings[0] >= number + 6)  # the camera draws on
        np.testing.assert_array_equal(held.image, before[0])
        np.testing.assert_array_equal(held.image_right, before[1])
        later = _read_any(source)
        newer = _drawing_of(later)[0]
        assert newer > number and later.timestamp_ns > held.timestamp_ns
        # Every drawing between the two that were read is counted.
        assert source.dropped_captures == newer - number - 1 > 0
    finally:
        source.stop()


def test_a_restarted_drawn_camera_hands_out_nothing_of_its_last_session(drawers):
    source = build_stereo_camera(ROOM)
    source.start()
    try:
        number = _drawing_of(_read_any(source))[0]
        # Drawings arrive and stay unread.
        _wait_for(lambda: _Drawer.drawings[0] >= number + 3)
    finally:
        source.stop()
    last_session = _Drawer.drawings[0]
    restarted_ns = time.monotonic_ns()
    source.start()
    try:
        frame = _read_any(source)
    finally:
        source.stop()
    assert _drawing_of(frame)[0] > last_session
    assert frame.timestamp_ns >= restarted_ns
    assert len(drawers) == 2 and all(drawer.closed.is_set() for drawer in drawers)


def test_a_drawn_camera_starts_again_after_a_stop_that_gave_up_waiting(
    drawers, monkeypatch
):
    draw, drawing, release = _Drawer.draw, threading.Event(), threading.Event()

    def slow(self, rotation):  # a drawing that takes its time
        drawing.set()
        release.wait(10.0)
        return draw(self, rotation)

    monkeypatch.setattr(_Drawer, "draw", slow)
    monkeypatch.setattr(scene, "_STOP_S", 0.05)
    source = build_stereo_camera(ROOM)
    source.start()
    try:
        assert drawing.wait(10.0)
        source.stop()  # gives up: the thread is inside the drawing
        with pytest.raises(RuntimeError, match="still stopping"):
            source.start()
        release.set()  # the drawing ends, and the thread with it
        restarted_ns = time.monotonic_ns()
        deadline = time.monotonic() + 10.0
        while True:
            try:
                source.start()
                break
            except RuntimeError:
                assert time.monotonic() < deadline
                time.sleep(0.001)
        assert _read_any(source).timestamp_ns >= restarted_ns
    finally:
        release.set()
        monkeypatch.setattr(scene, "_STOP_S", 5.0)  # this stop waits
        source.stop()


def test_the_rate_holds_however_long_a_drawing_takes_and_however_late_it_wakes(
    drawers, monkeypatch
):
    class Clock:  # time that only the camera's own work and waits move
        now = 0.0

        def monotonic(self):
            return self.now

        def monotonic_ns(self):
            return round(self.now * 1e9)

    clock, draw = Clock(), _Drawer.draw

    def takes_a_while(self, rotation):
        clock.now += 0.004
        return draw(self, rotation)

    monkeypatch.setattr(scene, "time", clock)
    monkeypatch.setattr(_Drawer, "draw", takes_a_while)
    source = scene.SyntheticSceneSource("room", 64, 36, fps=60.0)

    read = threading.Semaphore(0)  # one permit for each drawing that was read

    def woken_late(timeout=None):
        # Only once the reader has this drawing, so that none goes unread.
        while not read.acquire(timeout=0.01) and not source._stop.is_set():
            pass
        clock.now += timeout + 0.0007
        return source._stop.is_set()

    source._stop.wait = woken_late
    source.start()
    stamps = []
    try:
        for _ in range(120):
            stamps.append(_read_any(source).timestamp_ns)
            read.release()
    finally:
        source.stop()
    # Each is one period after the last: a whole number of periods from
    # the start, and one late wake-up.
    np.testing.assert_allclose(np.diff(stamps[1:]) * 1e-9, 1.0 / 60.0, atol=1e-6)
    late = np.array(stamps[1:]) * 1e-9 * 60.0 % 1.0 / 60.0
    np.testing.assert_allclose(late, 0.0007, atol=1e-6)


def test_a_rate_too_low_to_wait_out_draws_once_and_then_waits(drawers):
    source = scene.SyntheticSceneSource("room", 64, 36, fps=1e-320)
    waits, wait = [], source._stop.wait

    def recorded(timeout=None):
        waits.append(timeout)
        return wait(timeout)

    source._stop.wait = recorded
    source.start()
    try:
        _read_any(source)
        _wait_for(lambda: waits)  # the camera waits for its next drawing
    finally:
        source.stop()
    assert source.latest() is None  # it waited: it neither failed nor drew on
    assert len(drawers[0].rotations) == 1


def test_a_scene_that_cannot_be_drawn_fails_the_reader(drawers, monkeypatch):
    failure = RuntimeError("room.xml has no site named 'camera'")
    monkeypatch.setattr(_Drawer, "fails", failure)
    source = build_stereo_camera(ROOM)
    source.start()
    try:
        with pytest.raises(
            RuntimeError, match=r"'room' failed: room\.xml has no site"
        ) as error:
            _read_any(source)
        assert error.value.__cause__ is failure
    finally:
        source.stop()


def test_a_scene_of_ones_own_is_drawn_from_its_file(drawers, tmp_path):
    mine = tmp_path / "lab.xml"
    mine.write_text("<mujoco/>")
    for build in (
        build_stereo_camera,
        lambda entry: build_local_camera(entry)[0],
    ):
        source = build({**ROOM, "scene": str(mine)})
        assert isinstance(source, scene.SyntheticSceneSource)
        source.start()
        try:
            _read_any(source)
        finally:
            source.stop()
        assert drawers[-1].scene_path == mine
    with pytest.raises(FileNotFoundError, match=r"no scene file at .*missing\.xml"):
        build_stereo_camera({**ROOM, "scene": str(tmp_path / "missing.xml")})
    with pytest.raises(ValueError, match=r"a drawn stereo camera sets `stereo: true`"):
        build_local_camera({**ROOM, "stereo": False})


def test_a_camera_without_the_renderer_says_so_when_it_starts(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", _host_arrays())
    for module in ("isaaccapture", "isaaccapture.viz", "isaaccapture.viz.robot"):
        monkeypatch.setitem(sys.modules, module, None)  # as if not installed
    source = build_stereo_camera(ROOM)  # described and built without it
    assert source.calibration().rectified
    with pytest.raises(
        RuntimeError, match=r"needs the MuJoCo renderer of `isaaccapture`"
    ) as error:
        source.start()
    assert isinstance(error.value.__cause__, ImportError)
    assert source.latest() is None  # nothing was started
    source.stop()


# ── what the renderer draws (GPU) ───────────────────────────────────

#: A camera entry for the tests that draw.
DRAWN = {**ROOM, "width": 1280, "height": 720, "fps": 120}
#: Where the test scene's camera rests, and its site's x, y and z axes as
#: columns: it looks along -z, level, to one side of the scene's +x.
SITE_POSITION = np.array([1.0, 2.0, 0.5])
SITE_AXES = np.array([[0.6, -0.8, 0.0], [0.0, 0.0, 1.0], [-0.8, -0.6, 0.0]]).T
#: Balls of one colour each, in the axes of the camera at rest: x right, y
#: down, z forward. Every one stays in both pictures through the turn below.
MARKERS = {
    0: np.array([0.6, -0.3, 2.0]),
    1: np.array([-0.4, 0.4, 3.0]),
    2: np.array([0.1, 0.15, 1.2]),
}


def _marker_scene(path, with_site=True):
    """A black scene with one small ball per marker, each in full colour
    whatever the light."""
    balls = []
    for channel, in_camera in MARKERS.items():
        x, y, z = SITE_POSITION + SITE_AXES @ (in_camera * [1.0, -1.0, -1.0])
        rgba = " ".join("1" if c in (channel, 3) else "0" for c in range(4))
        balls.append(
            f'<geom type="sphere" size="0.03" pos="{x} {y} {z}" rgba="{rgba}"/>'
        )
    site = '<site name="camera" pos="1 2 0.5" xyaxes="0.6 -0.8 0 0 0 1"/>'
    path.write_text(
        "<mujoco><visual>"
        '<headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/>'
        f"</visual><worldbody>{site if with_site else ''}{''.join(balls)}"
        "</worldbody></mujoco>"
    )
    return path


def _seen(image, channel):
    """The middle of the ball of colour ``channel`` in ``image``, as
    ``(column, row)``."""
    others = [c for c in range(3) if c != channel]
    rows, columns = np.nonzero(
        (image[..., channel] > 200) & (image[..., others] < 50).all(axis=-1)
    )
    assert rows.size > 100, "the ball is not in the picture"
    return columns.mean(), rows.mean()


def _projected(calibration, rotation, in_world, right):
    """Where the calibration puts a point in the picture of an eye. The
    camera has turned by ``rotation`` about the middle between its eyes."""
    left_eye = rotation @ [-0.5 * scene.BASELINE_M, 0.0, 0.0]
    in_eye = rotation.T @ (in_world - left_eye)
    K = calibration.left_K
    if right:
        in_eye, K = calibration.R @ in_eye + calibration.T, calibration.right_K
    column, row, depth = K @ in_eye
    return column / depth, row / depth


def _assert_markers_are_where_the_calibration_puts_them(source, frame):
    calibration = source.calibration()
    rotation = source.rotation_at(frame.timestamp_ns)
    for right, image in ((False, frame.image.get()), (True, frame.image_right.get())):
        assert (image[..., 3] == 255).all()
        for channel, in_world in MARKERS.items():
            np.testing.assert_allclose(
                _seen(image, channel),
                _projected(calibration, rotation, in_world, right),
                atol=0.2,  # pixels; half a pixel is a principal point misplaced
            )
    return rotation


@requires_renderer
def test_a_point_is_drawn_where_the_calibration_puts_it_in_both_eyes(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(scene, "time", _SceneClock())  # stands still: at rest
    mine = _marker_scene(tmp_path / "markers.xml")
    source = build_stereo_camera({**DRAWN, "scene": str(mine)})
    source.start()
    try:
        frame = _read_any(source)
        rotation = _assert_markers_are_where_the_calibration_puts_them(source, frame)
        np.testing.assert_array_equal(rotation, np.eye(3))
        first = frame.image.get()
    finally:
        source.stop()
    # A second session makes its renderer anew and draws the same.
    source.start()
    try:
        np.testing.assert_array_equal(_read_any(source).image.get(), first)
    finally:
        source.stop()


@requires_renderer
def test_a_point_stays_where_the_calibration_puts_it_as_the_camera_turns(
    monkeypatch, tmp_path
):
    clock = _SceneClock()
    monkeypatch.setattr(scene, "time", clock)
    mine = _marker_scene(tmp_path / "markers.xml")
    source = scene.SyntheticSceneSource("markers", 1280, 720, 120.0, 0.0, scene=mine)
    source.start()
    try:
        # Back and forth between two headings: an eye left over from the
        # drawing before would show the balls where they were then.
        for seconds in (0.8, 0.3) * 5:
            frame = _drawing_at(source, clock, seconds)
            rotation = _assert_markers_are_where_the_calibration_puts_them(
                source, frame
            )
        turned = rotation @ [0.0, 0.0, 1.0]
        # The headings are degrees apart, to the right and up: many pixels.
        assert np.degrees(np.arctan2(turned[0], turned[2])) > 5.0
        assert np.degrees(np.arcsin(-turned[1])) > 1.5
    finally:
        source.stop()


@requires_renderer
def test_a_scene_without_a_site_for_the_camera_is_refused(tmp_path):
    mine = _marker_scene(tmp_path / "markers.xml", with_site=False)
    source = build_stereo_camera({**DRAWN, "scene": str(mine)})
    source.start()
    try:
        with pytest.raises(RuntimeError, match=r"has no site named 'camera'"):
            _read_any(source)
    finally:
        source.stop()


@requires_renderer
def test_the_shipped_room_has_marks_to_follow_wherever_the_camera_turns(monkeypatch):
    clock = _SceneClock()
    monkeypatch.setattr(scene, "time", clock)
    source = build_stereo_camera(DRAWN)
    source.start()
    try:
        pictures = []
        # At rest, then turned fully to the right and fully to the left.
        for quarters in (0.0, 1.0, 3.0):
            seconds = scene.STILL_S + quarters * scene.YAW_PERIOD_S / 4.0
            frame = _drawing_at(source, clock, seconds)
            left, right = frame.image.get(), frame.image_right.get()
            assert (left[..., 3] == 255).all() and (left != right).any()
            pictures.append(left)
            # No part of the picture is blank: each cell of a coarse grid
            # has contrast.
            grey = left[..., :3].mean(axis=-1)
            for band in np.array_split(grey, 3, axis=0):
                for cell in np.array_split(band, 4, axis=1):
                    assert cell.std() > 5.0
        assert (pictures[0] != pictures[1]).any() and (pictures[1] != pictures[2]).any()
    finally:
        source.stop()
