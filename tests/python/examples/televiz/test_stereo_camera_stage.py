# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The camera stage: the camera in ``source.camera`` is opened by the
camera package's code, which also decides what a stereo camera is. Its
pairs become the frames the tracker and the view take."""

from __future__ import annotations

import dataclasses
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _app import EXAMPLE_DIR, ZED_SOURCE, guide_text

from isaaccapture_examples.televiz import app as televiz
from isaaccapture_examples.televiz import cameras
from isaaccapture_examples.televiz.pipeline.config import (
    AppConfig,
    ConfigError,
    SourceConfig,
)
from isaaccapture_examples.televiz.pipeline.mailbox import Mailbox
from isaaccapture_examples.televiz.pipeline.messages import CameraModel, StereoFrame
from isaaccapture_examples.televiz.render.quad_stage import _texture_model
from isaaccapture_examples.televiz.sources import _rectify
from isaaccapture_examples.televiz.sources import stereo_camera as sc

# What the camera package's cameras hand out.
ImuSamples = cameras.frames().ImuSamples
PictureCalibration = cameras.frames().PictureCalibration
StereoCalibration = cameras.frames().StereoCalibration

CONFIG = EXAMPLE_DIR / "configs" / "stabilized" / "zed.yaml"
CALIBRATION = (
    EXAMPLE_DIR / "configs" / "stabilized" / "calibrations" / "calibration_params.yaml"
)
ZED_ENTRY = {"name": "zed", "type": "zed", "stereo": True, "width": 1280, "height": 720}
#: What a stand-in for the camera package says of any entry: a camera that stores
#: its calibration, of rectified images, with no picture of its own.
TRAITS = SimpleNamespace(calibrated=True, rectified=True, picture=False)

# -- the config --------------------------------------------------------------


def _write(tmp_path, text):
    path = tmp_path / "televiz.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_shipped_zed_config_names_a_camera_that_the_camera_package_takes():
    config = AppConfig.load(CONFIG)
    assert config.source.camera["type"] == "zed" and config.source.camera["stereo"]
    assert [s.name for s in televiz.build_pipeline(config).stages] == [
        "camera:zed",
        "pose:cuvslam",
    ]


def test_the_shipped_no_camera_config_asks_the_camera_package_to_draw_a_room():
    config = AppConfig.load(EXAMPLE_DIR / "configs" / "stabilized" / "synthetic.yaml")
    assert config.source.camera["type"] == "synthetic"
    assert config.source.camera["scene"] == "room"
    assert config.source.calibration == ""  # the drawn camera knows its own
    assert [s.name for s in televiz.build_pipeline(config).stages] == [
        "camera:synthetic",
        "pose:cuvslam",
    ]


def test_the_camera_entry_reaches_the_camera_package_as_it_is_written(
    tmp_path, monkeypatch
):
    entry = {**ZED_ENTRY, "fps": 60, "serial_number": 1234, "a_future_key": [1, 2]}
    seen = []
    monkeypatch.setattr(
        sc,
        "_camera_package",
        lambda: SimpleNamespace(
            resolve_video_paths=lambda cfg, base: None,
            resolve_scene_paths=lambda cfg, base: None,
            describe_stereo_camera=lambda entry: seen.append(entry) or TRAITS,
        ),
    )
    config = AppConfig.load(_write(tmp_path, f"source:\n  camera: {entry}\n"))
    assert seen == [entry] and config.source.camera == entry


def test_a_config_without_a_camera_is_refused(tmp_path):
    with pytest.raises(ConfigError, match=r"televiz\.yaml: source\.camera is missing"):
        AppConfig.load(_write(tmp_path, "display: {mode: none}\n"))


@pytest.mark.parametrize(
    "camera, reason",
    [
        ("{name: webcam, type: v4l2}", r"'webcam' is not a stereo camera.*one image"),
        (
            "{name: zed, type: zed, width: 1280, height: 720}",
            r"'zed' is not a stereo camera.*`stereo: true`",
        ),
        (
            "{name: zed, type: zed, stereo: true, width: 1280, height: 720, gain: 900}",
            r"gain must be within 0\.\.100",
        ),
        ("zed", r"source\.camera: expected a mapping, got str"),
        (
            "{name: zed, type: zed, stereo: true, width: 1280, height: null}",
            r"source\.camera: camera 'zed': width, height, fps and serial_number",
        ),
        (
            "{name: clip, type: video, stereo: true, path: clip.mp4}",
            r"stores no calibration.*source\.calibration",
        ),
    ],
)
def test_what_the_camera_package_refuses_fails_when_the_config_is_loaded(
    tmp_path, camera, reason
):
    with pytest.raises(ConfigError, match=reason):
        AppConfig.load(_write(tmp_path, f"source:\n  camera: {camera}\n"))


def test_the_shipped_oakd_config_is_a_mono_view_of_the_colour_camera():
    config = AppConfig.load(EXAMPLE_DIR / "configs" / "stabilized" / "oakd.yaml")
    camera = config.source.camera
    assert (camera["type"], camera["mode"]) == ("oakd", "stereo_rgb")
    # Three full-size streams do not fit on the USB link at this rate.
    assert (camera["width"], camera["height"], camera["fps"]) == (640, 400, 45)
    assert (camera["rgb_width"], camera["rgb_height"]) == (1280, 800)
    assert config.source.calibration == ""  # the device stores its own
    assert config.render.stereo is False and config.viewpoint.anchor_eye == "midpoint"
    assert [s.name for s in televiz.build_pipeline(config).stages] == [
        "camera:oakd",
        "pose:cuvslam",
    ]


def test_a_camera_shown_as_its_one_colour_picture_cannot_be_shown_in_stereo(tmp_path):
    oakd = (
        "source:\n  camera: {name: oak, type: oakd, mode: stereo_rgb, width: 640, "
        "height: 400}\n"
    )
    with pytest.raises(ConfigError, match=r"render\.stereo must be false"):
        AppConfig.load(_write(tmp_path, oakd + "render: {stereo: true}\n"))
    AppConfig.load(_write(tmp_path, oakd + "render: {stereo: false}\n"))
    # Without a display there is nothing to show in stereo.
    AppConfig.load(_write(tmp_path, oakd), display_mode="none")
    # The pair alone is shown as a pair.
    pair = oakd.replace("mode: stereo_rgb", "stereo: true")
    AppConfig.load(_write(tmp_path, pair + "render: {stereo: true}\n"))


def test_a_rectification_the_camera_s_calibration_lacks_fails_at_load(tmp_path):
    oakd = (
        "source:\n  camera: {name: oak, type: oakd, stereo: true, width: 640, "
        "height: 400}\n"
    )
    with pytest.raises(
        ConfigError, match=r"rectify_alpha must be in \[0, 1\] for this"
    ):
        AppConfig.load(_write(tmp_path, oakd + "  rectify_alpha: -1\n"))
    AppConfig.load(_write(tmp_path, oakd + "  rectify_alpha: 0.0\n"))
    # A camera that rectifies its own images has nothing to choose there.
    AppConfig.load(_write(tmp_path, ZED_SOURCE.rstrip() + "\n"))


def test_the_shipped_replay_config_names_a_side_by_side_recording(tmp_path):
    shutil.copytree(EXAMPLE_DIR / "configs", tmp_path / "configs")
    path = tmp_path / "configs" / "stabilized" / "replay.yaml"
    # The recording is the user's own: the config is refused without it.
    with pytest.raises(ConfigError, match=r"no recording at .*stereo_sbs\.mp4"):
        AppConfig.load(path)
    (tmp_path / "test_data").mkdir()
    (tmp_path / "test_data" / "stereo_sbs.mp4").touch()
    config = AppConfig.load(path)
    camera = config.source.camera
    assert (camera["type"], camera["stereo"]) == ("video", True)
    assert Path(camera["path"]).is_absolute()
    assert Path(config.source.calibration).is_file()


def test_the_view_is_sized_from_the_camera_whose_image_it_shows():
    left = CameraModel(1280, 800, 508.0, 508.0, 616.0, 454.0)
    colour = CameraModel(1280, 800, 477.0, 477.0, 624.8, 391.5)
    frame = dict(
        left=None, right=None, timestamp_ns=1, seq=0, left_model=left, baseline_m=0.075
    )
    assert _texture_model(StereoFrame(**frame)) is left
    assert _texture_model(StereoFrame(**frame, color_model=colour)) is colour


def test_a_recording_is_found_next_to_the_config(tmp_path):
    (tmp_path / "clips").mkdir()
    (tmp_path / "clips" / "sbs.mp4").touch()
    config = AppConfig.load(
        _write(
            tmp_path,
            "source:\n"
            "  camera: {name: clip, type: video, stereo: true, path: clips/sbs.mp4}\n"
            f"  calibration: {CALIBRATION}\n",
        )
    )
    assert config.source.camera["path"] == str(tmp_path / "clips" / "sbs.mp4")


def test_a_scene_file_is_found_next_to_the_config(tmp_path):
    config = AppConfig.load(
        _write(
            tmp_path,
            "source:\n"
            "  camera: {name: drawn, type: synthetic, stereo: true, "
            "scene: scenes/bench.xml, width: 640, height: 360}\n",
        )
    )
    assert config.source.camera["scene"] == str(tmp_path / "scenes" / "bench.xml")


def test_without_the_camera_package_the_config_names_the_install_step(
    tmp_path, monkeypatch
):
    # None in sys.modules makes the import fail, as if it were not installed.
    monkeypatch.setitem(sys.modules, cameras.PACKAGE, None)
    monkeypatch.setitem(sys.modules, f"{cameras.PACKAGE}.sources", None)
    with pytest.raises(
        ConfigError,
        match=r"camera package, which is not in this environment.*"
        r'uv pip install -e "\./examples/televiz/cameras\[oakd\]" --no-sources',
    ):
        AppConfig.load(_write(tmp_path, ZED_SOURCE))


@pytest.mark.parametrize(
    "extra, imu",
    [
        ("", True),  # gravity alignment is on by default
        ("corrections: {gravity_align_s: 0}\n", False),
        ("display: {mode: none}\npose: {type: none}\n", False),
    ],
)
def test_the_imu_is_asked_for_only_when_gravity_alignment_uses_it(tmp_path, extra, imu):
    config = AppConfig.load(_write(tmp_path, ZED_SOURCE + extra))
    assert televiz.build_pipeline(config).stages[0]._imu is imu


# -- the stage ---------------------------------------------------------------


class Camera:
    """A stereo camera as the camera package builds one: frames are handed out
    once, in order."""

    def __init__(
        self,
        frames=(),
        size=(1280, 720),
        calibration=None,
        imu=None,
        pixel_format="rgba8",
    ):
        self.spec = SimpleNamespace(
            name="head", width=size[0], height=size[1], pixel_format=pixel_format
        )
        self.frames = list(frames)
        self._calibration = calibration
        self._imu = list(imu or [])
        self.imu_reads = 0
        self.running = False
        self.dropped_captures = 0

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def latest(self):
        return self.frames.pop(0) if self.frames else None

    def calibration(self):
        return self._calibration

    def imu(self):
        self.imu_reads += 1
        return self._imu.pop(0) if self._imu else None


def _stage(monkeypatch, camera, *, imu=False, clock=None, entry=ZED_ENTRY, **source):
    """The stage over ``camera``, set up, with ``entry`` as its config's
    camera. ``opened`` records how the camera package was asked for it. ``clock``
    times its wait for a capture."""
    opened = []

    def build(entry, imu):
        opened.append((entry, imu))
        return camera

    monkeypatch.setattr(
        sc,
        "_camera_package",
        lambda: SimpleNamespace(
            build_stereo_camera=build,
            describe_stereo_camera=lambda entry: TRAITS,
        ),
    )
    monkeypatch.setattr(sc, "POLL_S", 0.0)
    frames = Mailbox("frames")
    config = SourceConfig(camera=dict(entry), **source)
    stage = sc.StereoCameraStage(config, frames, imu=imu)
    if clock is not None:
        stage._clock = clock
    stage.setup()
    return stage, frames, opened


def test_the_stage_opens_the_camera_through_the_camera_package_and_stops_it(
    monkeypatch,
):
    camera = Camera()
    stage, _, opened = _stage(monkeypatch, camera, imu=True)
    assert opened == [(ZED_ENTRY, True)] and camera.running
    assert stage.name == "camera:zed"
    stage.teardown()
    assert not camera.running


def test_a_camera_that_never_delivers_ends_the_run(monkeypatch):
    now = [100.0]
    stage, _, _ = _stage(monkeypatch, Camera(), clock=lambda: now[0])
    now[0] += sc.START_ALLOWANCE_S
    assert stage.step() is False  # within the allowance: keep waiting
    now[0] += 0.5
    allowance = f"{sc.START_ALLOWANCE_S:.0f}"
    with pytest.raises(
        RuntimeError, match=rf"'head' delivered nothing within {allowance} s of"
    ):
        stage.step()


def test_a_run_that_ends_before_the_camera_delivered_says_so(monkeypatch, caplog):
    now = [100.0]
    stage, _, _ = _stage(monkeypatch, Camera(), clock=lambda: now[0])
    now[0] += 10.0  # a short run: the start allowance has not passed
    assert stage.step() is False
    with caplog.at_level("WARNING", logger=sc.log.name):
        stage.teardown()
    assert "camera 'head' delivered no frame in the 10 s it was open" in caplog.text


def test_a_run_stopped_at_once_says_nothing_of_the_camera(monkeypatch, caplog):
    now = [100.0]
    stage, _, _ = _stage(monkeypatch, Camera(), clock=lambda: now[0])
    now[0] += 0.5
    with caplog.at_level("WARNING", logger=sc.log.name):
        stage.teardown()
    assert "delivered no frame" not in caplog.text


def test_a_camera_that_delivers_another_pixel_format_is_refused(monkeypatch):
    with pytest.raises(ConfigError, match=r"'head' delivers nv12 images.*reads rgba8"):
        _stage(monkeypatch, Camera(pixel_format="nv12"))


def test_reported_drops_show_in_the_statistics(monkeypatch):
    camera = Camera()
    stage, _, _ = _stage(monkeypatch, camera)
    assert stage.stats_extra() is None
    camera.dropped_captures = 1
    assert "1 capture was replaced before being read" in stage.stats_extra()
    camera.dropped_captures = 7
    assert "7 captures were replaced before being read" in stage.stats_extra()


# -- the stage's images (GPU) ------------------------------------------------


def _has_gpu():
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 - no CuPy, or no driver
        return False


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="no CUDA device")

RECTIFIED = StereoCalibration(
    width=1280,
    height=720,
    left_K=np.array([[700.0, 0.0, 640.5], [0.0, 701.0, 360.25], [0.0, 0.0, 1.0]]),
    left_D=np.zeros(5),
    right_K=np.array([[700.0, 0.0, 640.5], [0.0, 701.0, 360.25], [0.0, 0.0, 1.0]]),
    right_D=np.zeros(5),
    R=np.eye(3),
    T=np.array([-0.063, 0.0, 0.0]),
    rectified=True,
    R_left_from_imu=np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
)


def _pair(
    left_rgb,
    right_rgb,
    size=(1280, 720),
    timestamp_ns=10,
    stream=0,
    picture_rgb=None,
    picture_size=(1280, 800),
):
    import cupy as cp

    def image(rgb, wh):
        pixels = cp.empty((wh[1], wh[0], 4), dtype=cp.uint8)
        pixels[..., :3] = cp.asarray(rgb, dtype=cp.uint8)
        pixels[..., 3] = 255
        return pixels

    return SimpleNamespace(
        image=image(left_rgb, size),
        image_right=None if right_rgb is None else image(right_rgb, size),
        picture=None if picture_rgb is None else image(picture_rgb, picture_size),
        timestamp_ns=timestamp_ns,
        stream=stream,
    )


class DeviceView:
    """What the camera package's Jetson source hands out: device memory with the
    CUDA array interface and a device id, and nothing else of an array."""

    def __init__(self, array):
        self._array = array
        self.__cuda_array_interface__ = array.__cuda_array_interface__
        self.device = SimpleNamespace(id=array.device.id)


def _coloured_by_place(size, other=False):
    """An image whose colour says where a pixel is: red grows to the right
    and green downward. The other one has red grow downward, green to the
    left, and some blue."""
    import cupy as cp

    width, height = size
    across = cp.linspace(0, 255, width).astype(cp.uint8)[None, :]
    down = cp.linspace(0, 255, height).astype(cp.uint8)[:, None]
    image = cp.zeros((height, width, 4), dtype=cp.uint8)
    if other:
        image[..., 0], image[..., 1], image[..., 2] = down, across[:, ::-1], 128
    else:
        image[..., 0], image[..., 1] = across, down
    image[..., 3] = 255
    return image


def _colour_at(size, x, y, other=False):
    """What ``_coloured_by_place`` shows at ``(x, y)``."""
    across = 255.0 * x / (size[0] - 1)
    down = 255.0 * y / (size[1] - 1)
    return (down, 255.0 - across, 128.0) if other else (across, down, 0.0)


def _luma(rgb):
    return int(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def _publish(stage):
    """Step past the capture the stage prepares itself on, to the first
    one it publishes."""
    assert stage.step() is False
    assert stage.step() is True


@needs_gpu
def test_a_rectified_pair_is_converted_without_a_remap(monkeypatch):
    import cupy as cp

    pair = _pair((200, 100, 50), (10, 20, 30), timestamp_ns=1234)
    camera = Camera([_pair((9, 9, 9), (9, 9, 9)), pair], calibration=RECTIFIED)
    stage, frames, _ = _stage(monkeypatch, camera)
    _publish(stage)
    assert stage.step() is False
    frame, _ = frames.latest()

    model = frame.left_model
    assert (model.width, model.height) == (1280, 720)
    assert (model.fx, model.fy, model.cx, model.cy) == (700.0, 701.0, 640.5, 360.25)
    assert frame.baseline_m == pytest.approx(0.063)
    assert frame.timestamp_ns == 1234 and frame.seq == 0
    assert frame.left.shape == frame.right.shape == (720, 1280)
    for corner in ((0, 0), (719, 1279), (360, 640)):
        assert int(frame.left[corner]) == _luma((200, 100, 50))
        assert int(frame.right[corner]) == _luma((10, 20, 30))
        assert tuple(cp.asnumpy(frame.color[corner])) == (200, 100, 50, 255)
        assert tuple(cp.asnumpy(frame.color_right[corner])) == (10, 20, 30, 255)
    # The camera reuses its buffers: the frame holds copies.
    pair.image[...] = 0
    assert tuple(cp.asnumpy(frame.color[0, 0])) == (200, 100, 50, 255)
    np.testing.assert_array_equal(frame.R_cam_from_imu, RECTIFIED.R_left_from_imu)
    stage.teardown()


def _shades(stage_of, shades):
    """A stage that is prepared, over one gray capture per shade."""
    captures = [_pair((9, 9, 9), (9, 9, 9))]
    captures += [
        _pair((shade,) * 3, (shade + 1,) * 3, timestamp_ns=shade) for shade in shades
    ]
    stage, frames, _ = stage_of(Camera(captures, calibration=RECTIFIED))
    assert stage.step() is False  # the capture the stage prepares itself on
    return stage, frames


@needs_gpu
def test_a_frame_a_reader_holds_keeps_its_pixels(monkeypatch):
    """Its arrays are its alone, however many frames follow it."""
    import cupy as cp

    shades = range(10, 110, 10)
    stage, frames = _shades(lambda camera: _stage(monkeypatch, camera), shades)
    held = []
    for _ in shades:
        assert stage.step() is True
        held.append(frames.latest()[0])
    for shade, frame in zip(shades, held):
        assert frame.timestamp_ns == shade
        for corner in ((0, 0), (719, 1279)):
            assert tuple(cp.asnumpy(frame.color[corner])) == (shade,) * 3 + (255,)
            assert int(frame.color_right[corner][0]) == shade + 1
            assert abs(int(frame.left[corner]) - shade) <= 1
            assert abs(int(frame.right[corner]) - shade - 1) <= 1
    stage.teardown()


@needs_gpu
def test_frames_no_reader_holds_give_their_memory_back(monkeypatch):
    import cupy as cp

    shades = range(10, 130, 10)
    stage, _ = _shades(lambda camera: _stage(monkeypatch, camera), shades)
    pool = cp.get_default_memory_pool()
    for _ in shades[:4]:
        assert stage.step() is True
    in_use = pool.total_bytes()
    for _ in shades[4:]:
        assert stage.step() is True
    # The mailbox holds the newest frame alone: nothing more was allocated.
    assert pool.total_bytes() == in_use
    stage.teardown()


@needs_gpu
def test_a_frame_is_complete_when_it_is_published(monkeypatch):
    """On a thread and a stream of its own, as a running stage has them,
    and behind work of its own that is still running."""
    import threading

    import cupy as cp

    spin = cp.RawKernel(
        """extern "C" __global__ void spin(long long cycles) {
            long long began = clock64();
            while (clock64() - began < cycles) {}
        }""",
        "spin",
    )
    shades = range(10, 60, 10)
    stage, frames = _shades(lambda camera: _stage(monkeypatch, camera), shades)
    complete, publish = [], frames.publish

    def published(frame):
        complete.append(stage.cuda_stream.done)
        publish(frame)

    monkeypatch.setattr(frames, "publish", published)

    def run():
        stage.cuda_stream = cp.cuda.Stream(non_blocking=True)
        with stage.cuda_stream:
            for _ in shades:
                spin((1,), (1,), (np.int64(20_000_000),))
                stage.step()

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert complete == [True] * len(shades)
    stage.teardown()


@needs_gpu
def test_a_capture_smaller_than_the_first_ends_the_run(monkeypatch):
    """The kernels read the size the stage was set up for."""
    small = _pair((5, 5, 5), (6, 6, 6), size=(1280, 360), timestamp_ns=20)
    captures = [_pair((9, 9, 9), (9, 9, 9)), small]
    stage, _, _ = _stage(monkeypatch, Camera(captures, calibration=RECTIFIED))
    assert stage.step() is False  # the capture the stage prepares itself on
    with pytest.raises(RuntimeError, match="smaller than the 1280x720 it began with"):
        stage.step()
    stage.teardown()


def _calibration_from_file(**changes):
    calib = _rectify.load_calib(str(CALIBRATION))
    fields = dict(
        width=int(calib["image_width"]),
        height=int(calib["image_height"]),
        left_K=calib["K1"],
        left_D=calib["D1"],
        right_K=calib["K2"],
        right_D=calib["D2"],
        R=calib["R"],
        T=calib["T"],
    )
    return StereoCalibration(**{**fields, **changes})


@needs_gpu
@pytest.mark.parametrize("reported_by", ["a file", "the camera"])
def test_an_unrectified_pair_is_rectified_here(monkeypatch, reported_by):
    pytest.importorskip("cv2", reason="needs OpenCV")
    import cupy as cp

    size = (2560, 1984)
    pairs = [_pair((0, 0, 0), (0, 0, 0), size) for _ in range(2)]
    for pair in pairs:
        # A bare view of device memory, as some of the camera package's sources give.
        pair.image = DeviceView(_coloured_by_place(size))
        pair.image_right = DeviceView(_coloured_by_place(size, other=True))
    R_left_from_imu = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    if reported_by == "the camera":
        camera = Camera(
            pairs, size, _calibration_from_file(R_left_from_imu=R_left_from_imu)
        )
        stage, frames, _ = _stage(monkeypatch, camera, rectify_alpha=0.0)
    else:
        camera = Camera(pairs, size)
        stage, frames, _ = _stage(
            monkeypatch, camera, calibration=str(CALIBRATION), rectify_alpha=0.0
        )
    _publish(stage)
    frame, _ = frames.latest()

    expected = _rectify.build_rectification(
        SourceConfig(calibration=str(CALIBRATION), rectify_alpha=0.0), "expected"
    )
    assert frame.left_model == expected.model
    assert frame.baseline_m == pytest.approx(expected.baseline_m)
    assert frame.left.shape == frame.right.shape == expected.out_wh[::-1]
    # Each output pixel shows the raw image where the rectification says,
    # which is not where a copy or a crop of the raw image would look.
    width, height = expected.out_wh
    eyes = (
        (frame.color, frame.left, expected.mapLx, expected.mapLy),
        (frame.color_right, frame.right, expected.mapRx, expected.mapRy),
    )
    places = [
        (u * width // 8, v * height // 8) for u, v in ((4, 4), (1, 1), (7, 2), (2, 7))
    ]
    for other, (colour, gray, map_x, map_y) in enumerate(eyes):
        shown, luma = cp.asnumpy(colour), cp.asnumpy(gray)
        offsets = []
        for u, v in places:
            x, y = float(map_x[v, u]), float(map_y[v, u])
            offsets.append((x - u, y - v))
            there = _colour_at(size, x, y, other=bool(other))
            np.testing.assert_allclose(shown[v, u, :3], there, atol=3.0)
            assert luma[v, u] == pytest.approx(_luma(there), abs=3.0), (u, v)
        assert np.ptp(offsets, axis=0).max() > 100.0  # no one crop fits them all
    if reported_by == "the camera":
        np.testing.assert_allclose(
            frame.R_cam_from_imu, np.asarray(expected.R1) @ R_left_from_imu
        )
    else:
        assert frame.R_cam_from_imu is None
    stage.teardown()


def _small_calibration(**changes):
    """An unrectified pair without distortion, 75 mm apart."""
    K = np.array([[300.0, 0.0, 159.5], [0.0, 300.0, 119.5], [0.0, 0.0, 1.0]])
    fields = dict(
        width=320,
        height=240,
        left_K=K,
        left_D=np.zeros(5),
        right_K=K.copy(),
        right_D=np.zeros(5),
        R=np.eye(3),
        T=np.array([-0.075, 0.0, 0.0]),
    )
    return StereoCalibration(**{**fields, **changes})


SMALL = (320, 240)
PICTURE_SIZE = (640, 400)
PICTURE = PictureCalibration(
    width=640,
    height=400,
    K=np.array([[500.0, 0.0, 319.5], [0.0, 500.0, 199.5], [0.0, 0.0, 1.0]]),
    D=np.zeros(5),
    R_left_from_picture=np.eye(3),
)


def _with_picture(timestamp_ns=10):
    return _pair(
        (90, 90, 90),
        (40, 40, 40),
        SMALL,
        timestamp_ns=timestamp_ns,
        picture_rgb=(200, 100, 50),
        picture_size=PICTURE_SIZE,
    )


def _gradient_picture():
    """Red grows to the right and green grows downward, so a pixel's colour
    says where in the picture it came from."""
    import cupy as cp

    width, height = PICTURE_SIZE
    picture = cp.zeros((height, width, 4), dtype=cp.uint8)
    picture[..., 0] = cp.linspace(0, 255, width).astype(cp.uint8)[None, :]
    picture[..., 1] = cp.linspace(0, 255, height).astype(cp.uint8)[:, None]
    picture[..., 3] = 255
    return picture


@needs_gpu
def test_a_camera_with_a_picture_is_tracked_on_its_pair_and_shown_as_the_picture(
    monkeypatch,
):
    pytest.importorskip("cv2", reason="needs OpenCV")
    import cupy as cp

    # The colour sensor sits turned by 5 degrees about its optical axis.
    turn = np.radians(5.0)
    R_left_from_picture = np.array(
        [
            [np.cos(turn), -np.sin(turn), 0.0],
            [np.sin(turn), np.cos(turn), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    turned = dataclasses.replace(PICTURE, R_left_from_picture=R_left_from_picture)
    captures = [_with_picture(1), _with_picture(2)]
    for capture in captures:
        capture.picture = _gradient_picture()
    camera = Camera(captures, SMALL, _small_calibration(picture=turned))
    stage, frames, _ = _stage(monkeypatch, camera, rectify_alpha=0.0)
    _publish(stage)
    frame, _ = frames.latest()

    # One colour sensor: one picture, with a model of its own.
    assert frame.color_right is None
    model = frame.color_model
    assert (model.width, model.height) == PICTURE_SIZE and model.fx == model.fy
    assert frame.color.shape == (400, 640, 4)
    # Each pixel shows what the sensor saw along that pixel's ray, turned
    # from the left rectified eye's frame into the sensor's.
    shown = cp.asnumpy(frame.color)
    K = np.asarray(PICTURE.K)
    for u, v in ((320, 200), (520, 200), (320, 320), (150, 90)):
        ray = np.array([(u - model.cx) / model.fx, (v - model.cy) / model.fy, 1.0])
        seen = R_left_from_picture.T @ ray
        source_x = K[0, 0] * seen[0] / seen[2] + K[0, 2]
        source_y = K[1, 1] * seen[1] / seen[2] + K[1, 2]
        expected = (255.0 * source_x / 639.0, 255.0 * source_y / 399.0)
        assert shown[v, u, 0] == pytest.approx(expected[0], abs=3.0), (u, v)
        assert shown[v, u, 1] == pytest.approx(expected[1], abs=3.0), (u, v)
    # The tracker reads the mono pair, rectified.
    centre = (frame.left.shape[0] // 2, frame.left.shape[1] // 2)
    assert int(frame.left[centre]) == 90 and int(frame.right[centre]) == 40
    assert frame.left_model.fx == pytest.approx(300.0, rel=0.02)
    assert frame.baseline_m == pytest.approx(0.075)
    stage.teardown()


@needs_gpu
def test_a_capture_without_the_picture_the_camera_gave_before_ends_the_run(
    monkeypatch,
):
    pytest.importorskip("cv2", reason="needs OpenCV")
    bare = _pair((90, 90, 90), (40, 40, 40), SMALL, timestamp_ns=3)
    captures = [_with_picture(1), _with_picture(2), bare]
    camera = Camera(captures, SMALL, _small_calibration(picture=PICTURE))
    stage, frames, _ = _stage(monkeypatch, camera, rectify_alpha=0.0)
    _publish(stage)
    with pytest.raises(RuntimeError, match=r"'head' gave a frame without its pic"):
        stage.step()
    assert frames.latest()[0].timestamp_ns == 2  # nothing more was published


@needs_gpu
def test_a_picture_without_a_calibration_of_its_own_is_refused(monkeypatch):
    pytest.importorskip("cv2", reason="needs OpenCV")
    camera = Camera([_with_picture()], SMALL, _small_calibration())
    stage, _, _ = _stage(monkeypatch, camera, rectify_alpha=0.0)
    with pytest.raises(ConfigError, match=r"a picture of its own but reports no calib"):
        stage.step()


@needs_gpu
def test_a_lens_model_this_example_cannot_rectify_is_refused(monkeypatch):
    pytest.importorskip("cv2", reason="needs OpenCV")
    eyes = _small_calibration(distortion_model="fisheye")
    camera = Camera([_pair((1, 2, 3), (4, 5, 6), SMALL)], SMALL, eyes)
    stage, _, _ = _stage(monkeypatch, camera, rectify_alpha=0.0)
    with pytest.raises(
        ConfigError, match=r"lenses are calibrated as fisheye.*brown_conrady only"
    ):
        stage.step()

    picture = dataclasses.replace(PICTURE, distortion_model="fisheye")
    camera = Camera([_with_picture()], SMALL, _small_calibration(picture=picture))
    stage, _, _ = _stage(monkeypatch, camera, rectify_alpha=0.0)
    with pytest.raises(ConfigError, match=r"picture's lens is calibrated as fisheye"):
        stage.step()

    # A camera that rectifies its own images may have any lens.
    own = dataclasses.replace(RECTIFIED, distortion_model="fisheye")
    camera = Camera(
        [_pair((1, 2, 3), (4, 5, 6)), _pair((1, 2, 3), (4, 5, 6))], calibration=own
    )
    stage, _, _ = _stage(monkeypatch, camera)
    _publish(stage)


@needs_gpu
def test_captures_whose_timestamps_do_not_increase_are_skipped_then_end_the_run(
    monkeypatch,
):
    stamps = [10, 20, 20, 15, 30, 5, 5, 5]
    camera = Camera(
        [_pair((1, 2, 3), (4, 5, 6), timestamp_ns=stamp) for stamp in stamps],
        calibration=RECTIFIED,
    )
    stage, frames, _ = _stage(monkeypatch, camera)
    monkeypatch.setattr(sc, "REPEATS_ALLOWED", 2)
    _publish(stage)  # 10 prepares the stage, 20 is published
    assert stage.step() is False and stage.step() is False  # 20 again, then 15
    assert frames.latest()[0].timestamp_ns == 20
    assert stage.step() is True and frames.latest()[0].timestamp_ns == 30
    assert stage.step() is False and stage.step() is False  # the clock went back
    with pytest.raises(
        RuntimeError, match=r"3 captures in a row.*does not increase.*clock went back"
    ):
        stage.step()


@needs_gpu
def test_a_camera_that_turns_out_to_have_no_calibration_needs_a_file(monkeypatch):
    stage, _, _ = _stage(monkeypatch, Camera([_pair((1, 2, 3), (4, 5, 6))]))
    with pytest.raises(
        ConfigError, match=r"reports no calibration.*source\.calibration"
    ):
        stage.step()


@needs_gpu
def test_a_camera_s_unrectified_calibration_stores_no_rectification(monkeypatch):
    size = (2560, 1984)
    camera = Camera([_pair((1, 2, 3), (4, 5, 6), size)], size, _calibration_from_file())
    stage, _, _ = _stage(monkeypatch, camera, rectify_alpha=-1.0)
    with pytest.raises(ConfigError, match=r"rectify_alpha must be in \[0, 1\]"):
        stage.step()


@needs_gpu
@pytest.mark.parametrize(
    "calibration, source, message",
    [
        (
            None,
            {"calibration": str(CALIBRATION)},
            "1280x720 but the calibration is for 2560x1984",
        ),
        (
            dataclasses.replace(RECTIFIED, width=672, height=376),
            {},
            "1280x720 but reports a calibration for 672x376",
        ),
    ],
)
def test_a_camera_of_another_size_than_its_calibration_is_refused(
    monkeypatch, calibration, source, message
):
    pytest.importorskip("cv2", reason="needs OpenCV")
    camera = Camera([_pair((1, 2, 3), (4, 5, 6))], calibration=calibration)
    stage, _, _ = _stage(monkeypatch, camera, **source)
    with pytest.raises(ConfigError, match=message):
        stage.step()


@needs_gpu
def test_images_on_another_gpu_than_the_stage_s_are_refused(monkeypatch):
    pair = _pair((1, 2, 3), (4, 5, 6))
    pair.image = DeviceView(pair.image)
    pair.image.device.id += 5
    stage, _, _ = _stage(monkeypatch, Camera([pair], calibration=RECTIFIED))
    with pytest.raises(RuntimeError, match=r"are on GPU \d+ but this stage runs on"):
        stage.step()


@needs_gpu
def test_imu_samples_ride_on_the_frame_only_when_asked_for(monkeypatch):
    samples = ImuSamples(
        timestamps_ns=np.array([5, 7], dtype=np.int64),
        accel=np.array([[0.0, 9.8, 0.1], [0.0, 9.9, 0.2]]),
    )

    def captures():
        return [_pair((1, 2, 3), (4, 5, 6), timestamp_ns=10 * n) for n in (1, 2, 3)]

    asked = Camera(captures(), calibration=RECTIFIED, imu=[samples])
    stage, frames, _ = _stage(monkeypatch, asked, imu=True)
    _publish(stage)
    np.testing.assert_array_equal(frames.latest()[0].imu_accel, samples.accel)
    assert stage.step() is True
    assert frames.latest()[0].imu_accel is None  # nothing new since

    quiet = Camera(captures(), calibration=RECTIFIED, imu=[samples])
    stage, frames, _ = _stage(monkeypatch, quiet)
    _publish(stage)
    assert frames.latest()[0].imu_accel is None and quiet.imu_reads == 0


@needs_gpu
@pytest.mark.parametrize(
    "pair, message",
    [
        (lambda: _pair((1, 2, 3), None), r"'head' gave a frame with one eye"),
        (
            lambda: _pair((1, 2, 3), (4, 5, 6), stream=77),
            r"a frame on a CUDA stream of its own",
        ),
    ],
)
def test_a_frame_the_stage_cannot_read_ends_the_run(monkeypatch, pair, message):
    stage, _, _ = _stage(monkeypatch, Camera([pair()], calibration=RECTIFIED))
    with pytest.raises(RuntimeError, match=message):
        stage.step()


@needs_gpu
def test_a_camera_that_stops_delivering_ends_the_run(monkeypatch):
    camera = Camera(
        [_pair((1, 2, 3), (4, 5, 6)), _pair((1, 2, 3), (4, 5, 6))],
        calibration=RECTIFIED,
    )
    now = [100.0]
    stage, _, _ = _stage(monkeypatch, camera, clock=lambda: now[0])
    _publish(stage)
    now[0] += sc.GAP_ALLOWANCE_S
    assert stage.step() is False  # within the allowance
    now[0] += 0.5
    allowance = f"{sc.GAP_ALLOWANCE_S:.0f}"
    with pytest.raises(
        RuntimeError, match=rf"'head' delivered nothing for {allowance} s"
    ):
        stage.step()


# -- a recording that loops ---------------------------------------------------

FRAME_NS = 33_333_333
CLIP = 90  # frames in the recording the tests play
T0_NS = 1_000_000_000  # when its first play begins, on the camera's clock


def _restarts(
    taken, played, signature=lambda index: bytes([index]), length_s=None, clip=None
):
    """The frames with which a looping recording is seen to start over.
    Frames are numbered from its first play on, ``clip`` (``CLIP``) to a
    play and one every ``FRAME_NS``: ``taken`` are read while it begins,
    ``played`` after. ``length_s`` is the recording's length, when known."""
    clip = clip or CLIP
    start = sc._RecordingStart(length_s)
    for n in taken:
        if not start.learn(signature(n % clip), n * FRAME_NS):
            break
    return [n for n in played if start.starts_over(signature(n % clip), n * FRAME_NS)]


CLIP_S = CLIP * FRAME_NS / 1e9


def _dark_at(*dark):
    """Signatures of a recording that is black at the frames ``dark``."""
    return lambda index: bytes(8) if index in dark else bytes([index, 1, 2])


def test_a_later_frame_that_equals_a_first_frame_is_no_restart():
    def repeating(index):  # frame 50 shows what frame 2 showed
        return bytes([2 if index == 50 else index, 7])

    wraps = [90, 180, 270]
    assert _restarts(range(20), range(12, 300), repeating, CLIP_S) == wraps
    # Without the recording's length there is nothing to tell them apart by.
    assert _restarts(range(20), range(12, 300), repeating) == [
        50,
        90,
        140,
        180,
        230,
        270,
    ]


def test_a_black_frame_is_not_what_a_recording_is_known_by():
    # Black as it begins, once in the middle and again near its end: it is
    # seen to start over with the first frame after the wrap that shows
    # something, with or without its length.
    dark = _dark_at(0, 1, 2, 3, 4, 50, 85)
    assert _restarts(range(20), range(12, 300), dark, CLIP_S) == [95, 185, 275]
    assert _restarts(range(20), range(12, 300), dark) == [95, 185, 275]


def test_a_recording_that_fades_in_is_read_until_it_shows_something():
    start = sc._RecordingStart()
    dark = _dark_at(*range(20))
    learned = [start.learn(dark(n), n * FRAME_NS) for n in range(26)]
    # Twenty black frames, three to know it by, and then no more.
    assert learned == [True] * 23 + [False] * 3
    assert not start.starts_over(dark(40), 40 * FRAME_NS)  # played on, past them
    assert start.starts_over(dark(21), (CLIP + 21) * FRAME_NS)


def test_a_recording_shorter_than_the_learned_stretch_still_starts_over():
    clip = 6  # a fifth of a second
    restarts = _restarts(
        range(6), range(3, 20), length_s=clip * FRAME_NS / 1e9, clip=clip
    )
    assert restarts == [6, 12, 18]


def test_a_looping_recording_starts_over_at_each_wrap_and_nowhere_else():
    assert _restarts(range(20), range(12, 300)) == [90, 180, 270]


def test_only_the_first_quarter_second_of_a_recording_is_learned():
    start = sc._RecordingStart()
    learned = [start.learn(bytes([n]), n * FRAME_NS) for n in range(10)]
    assert learned == [True] * 8 + [False] * 2
    # A frame from further in, read late, is not taken for the beginning.
    assert not start.starts_over(bytes([9]), 99 * FRAME_NS)


def test_a_reader_that_missed_the_first_frames_after_a_wrap_still_sees_it():
    played = [n for n in range(12, 300) if n not in (90, 180, 181, 182)]
    assert _restarts(range(20), played) == [91, 183, 270]


def test_a_recording_that_begins_with_a_still_image_starts_over_once_a_play():
    def still(index):
        return bytes([max(index, 40)])  # its first frames are one image

    assert _restarts(range(20), range(12, 300), still) == [90, 180, 270]


def test_first_frames_missed_while_they_were_learned_are_no_second_restart():
    assert _restarts([0, 4, 5, 6, 7, 8], range(12, 300)) == [90, 180, 270]


RECORDING = {"name": "clip", "type": "video", "stereo": True, "path": "clip.mp4"}
SMALL_SIZE = (64, 48)


def _recording(numbers, clip):
    """The captures ``numbers`` of a recording of ``clip`` frames that
    loops, numbered from its first play on. A frame of the file is the same
    image at every play."""
    file = [
        _pair((5 * n + 3, 250 - 5 * n, n), (n, n, n), SMALL_SIZE) for n in range(clip)
    ]
    return [
        SimpleNamespace(
            image=file[n % clip].image,
            image_right=file[n % clip].image_right,
            picture=None,
            timestamp_ns=T0_NS + n * FRAME_NS,
            stream=0,
        )
        for n in numbers
    ]


@needs_gpu
def test_the_frames_of_a_looping_recording_count_its_restarts(monkeypatch):
    clip = 20
    # The reader misses the first frame of the third play.
    numbers = [n for n in range(3 * clip) if n != 2 * clip]
    small = dataclasses.replace(RECTIFIED, width=SMALL_SIZE[0], height=SMALL_SIZE[1])
    camera = Camera(_recording(numbers, clip), SMALL_SIZE, small)
    stage, frames, _ = _stage(monkeypatch, camera, entry=RECORDING)
    counted = {}
    while camera.frames:
        if stage.step():
            frame, _ = frames.latest()
            counted[(frame.timestamp_ns - T0_NS) // FRAME_NS] = frame.restarts
    # The first quarter second is read to know the recording by, and the
    # capture after it prepares the stage.
    assert min(counted) == 10
    assert counted == {
        n: 0 if n < clip else 1 if n <= 2 * clip else 2 for n in numbers if n >= 10
    }
    stage.teardown()


class Replayed(Camera):
    """Counts how often it is started."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.starts = 0

    def start(self):
        super().start()
        self.starts += 1


@needs_gpu
@pytest.mark.parametrize(
    "entry, starts",
    [(RECORDING, 2), ({**RECORDING, "loop": False}, 2), (ZED_ENTRY, 1)],
    ids=["looping", "once", "camera"],
)
def test_a_recording_is_played_from_its_start_once_the_stage_is_prepared(
    monkeypatch, entry, starts
):
    """It has played on since setup(); a camera's stream is not begun again."""
    small = dataclasses.replace(RECTIFIED, width=SMALL_SIZE[0], height=SMALL_SIZE[1])
    camera = Replayed(_recording(range(40), 20), SMALL_SIZE, small)
    stage, _, _ = _stage(monkeypatch, camera, entry=entry)
    assert camera.starts == 1
    published = 0
    while camera.frames:
        published += stage.step()
    assert camera.starts == starts and camera.running
    assert published > 0
    stage.teardown()


@needs_gpu
def test_a_recording_that_does_not_loop_ends_the_run_when_it_has_played_out(
    monkeypatch, caplog
):
    small = dataclasses.replace(RECTIFIED, width=SMALL_SIZE[0], height=SMALL_SIZE[1])
    camera = Camera(_recording(range(20), 20), SMALL_SIZE, small)
    now = [100.0]
    stage, _, _ = _stage(
        monkeypatch, camera, clock=lambda: now[0], entry={**RECORDING, "loop": False}
    )
    published = 0
    while camera.frames:
        published += stage.step()
    assert published > 0 and not stage.stop_requested
    now[0] += sc.RECORDING_END_S
    assert stage.step() is False and not stage.stop_requested  # still within it
    now[0] += 0.1
    with caplog.at_level("INFO", logger="isaaccapture.televiz"):
        assert stage.step() is False  # and no error
    assert stage.stop_requested
    assert "the recording has played out" in caplog.text
    stage.teardown()


@needs_gpu
def test_a_slow_recording_that_does_not_loop_is_played_to_its_end(monkeypatch):
    """Its frames are farther apart than a recording's end is waited for."""
    small = dataclasses.replace(RECTIFIED, width=SMALL_SIZE[0], height=SMALL_SIZE[1])
    camera = Camera(_recording(range(6), 6), SMALL_SIZE, small)
    now = [100.0]
    stage, _, _ = _stage(
        monkeypatch, camera, clock=lambda: now[0], entry={**RECORDING, "loop": False}
    )
    apart = 2.0 * sc.RECORDING_END_S
    published = 0
    while camera.frames:
        published += stage.step()  # a frame
        held, camera.frames = camera.frames, []
        now[0] += apart - 0.1
        assert stage.step() is False and not stage.stop_requested  # none yet
        now[0] += 0.1
        camera.frames = held
    assert published >= 3
    # The last frame is ``apart`` ago. The end is waited for as long as a
    # camera may go without a frame, which is less than twice ``apart``.
    now[0] += sc.GAP_ALLOWANCE_S - apart - 0.1
    assert stage.step() is False and not stage.stop_requested  # still within it
    now[0] += 0.2
    assert stage.step() is False and stage.stop_requested
    stage.teardown()


@needs_gpu
@pytest.mark.parametrize("entry", [ZED_ENTRY, {**RECORDING, "loop": False}])
def test_a_camera_whose_stream_cannot_start_over_is_not_read_for_it(monkeypatch, entry):
    def refuse(image):
        raise AssertionError("a signature was read")

    monkeypatch.setattr(sc, "_signature", refuse)
    same = [_pair((1, 2, 3), (4, 5, 6), timestamp_ns=10 * n) for n in (1, 2, 3, 4)]
    stage, frames, _ = _stage(
        monkeypatch, Camera(same, calibration=RECTIFIED), entry=entry
    )
    _publish(stage)
    assert stage.step() is True and stage.step() is True
    assert frames.latest()[0].restarts == 0


# -- with the camera package's own code (GPU) ----------------------------------------


def _write_recording(tmp_path, images):
    """``sbs.mp4``, a 640x240 side-by-side recording of ``images``, and
    ``calib.yaml``, the calibration of its two 320x240 eyes."""
    cv2 = pytest.importorskip("cv2", reason="needs OpenCV")
    writer = cv2.VideoWriter(
        str(tmp_path / "sbs.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 240)
    )
    if not writer.isOpened():
        pytest.skip("cv2.VideoWriter cannot encode mp4v here")
    for image in images:
        writer.write(image)
    writer.release()
    (tmp_path / "calib.yaml").write_text(
        "image_width: 320\nimage_height: 240\n"
        "K1: [[300.0, 0.0, 159.5], [0.0, 300.0, 119.5], [0.0, 0.0, 1.0]]\n"
        "D1: [[0.0, 0.0, 0.0, 0.0, 0.0]]\n"
        "K2: [[300.0, 0.0, 159.5], [0.0, 300.0, 119.5], [0.0, 0.0, 1.0]]\n"
        "D2: [[0.0, 0.0, 0.0, 0.0, 0.0]]\n"
        "R: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]\n"
        "T: [[-0.06], [0.0], [0.0]]\n",
        encoding="utf-8",
    )


@needs_gpu
def test_a_side_by_side_recording_goes_from_the_camera_package_to_a_tracked_frame(
    tmp_path,
):
    """Nothing stands in here: the camera package builds the camera from the entry
    and the stage publishes what it reads."""
    left_bgr, right_bgr = (40, 80, 200), (200, 80, 40)
    side_by_side = np.empty((240, 640, 3), dtype=np.uint8)
    side_by_side[:, :320], side_by_side[:, 320:] = left_bgr, right_bgr
    _write_recording(tmp_path, [side_by_side] * 30)
    config = AppConfig.load(
        _write(
            tmp_path,
            "source:\n"
            "  camera: {name: clip, type: video, stereo: true, path: sbs.mp4, fps: 30}\n"
            "  calibration: calib.yaml\n"
            "  rectify_alpha: 0.0\n",
        )
    )
    frames = Mailbox("frames")
    stage = sc.StereoCameraStage(config.source, frames)
    stage.setup()
    try:
        deadline = time.monotonic() + 20.0
        while not stage.step():
            assert time.monotonic() < deadline, "no frame was published"
        frame, _ = frames.latest()
    finally:
        stage.teardown()
    assert stage.name == "camera:clip"
    assert frame.baseline_m == pytest.approx(0.06)
    height, width = frame.left.shape
    assert (width, height) == (frame.left_model.width, frame.left_model.height)
    centre = (height // 2, width // 2)
    # The codec moves the values a little.
    assert abs(int(frame.left[centre]) - _luma(left_bgr[::-1])) <= 8
    assert abs(int(frame.right[centre]) - _luma(right_bgr[::-1])) <= 8


@needs_gpu
def test_a_looping_recording_played_by_the_camera_package_counts_its_restarts(
    tmp_path, monkeypatch
):
    """Nothing stands in here either: the camera package decodes the file again at
    every play, and the stage knows its first frames when they come."""
    step = 6  # how much brighter each frame of the file is than the one before
    # A ramp across each frame: a frame of one colour is not learned.
    ramp = np.tile(np.linspace(0, 60, 640).astype(np.uint8)[None, :, None], (240, 1, 3))
    _write_recording(tmp_path, [ramp + np.uint8(8 + step * n) for n in range(30)])
    first_level = 8 + int(ramp[0, 160, 0])  # the first frame, mid left eye
    config = AppConfig.load(
        _write(
            tmp_path,
            "source:\n"
            "  camera: {name: clip, type: video, stereo: true, path: sbs.mp4, fps: 60}\n"
            "  calibration: calib.yaml\n"
            "  rectify_alpha: 0.0\n",
        )
    )
    # The recording is half a second long.
    monkeypatch.setattr(sc, "RECORDING_START_S", 0.1)
    frames = Mailbox("frames")
    stage = sc.StereoCameraStage(config.source, frames)
    stage.setup()
    played = []  # (the frame of the file, the restarts counted) as published
    try:
        deadline = time.monotonic() + 20.0
        while not played or played[-1][1] < 2:
            assert time.monotonic() < deadline, "the recording did not start over"
            if stage.step():
                frame, _ = frames.latest()
                height, width = frame.left.shape
                level = int(frame.left[height // 2, width // 2])
                played.append((round((level - first_level) / step), frame.restarts))
    finally:
        stage.teardown()
    assert played[0][1] == 0
    wraps = 0
    for (before, counted), (index, restarts) in zip(played, played[1:]):
        wraps += index < before
        # One more for each time the file went back to its beginning, counted
        # with the first of its first frames that is read: a slow reader can
        # miss some.
        assert restarts in (wraps, wraps - 1) and restarts >= counted, played
        if index >= 6:  # past the frames it is known by
            assert restarts == wraps, played


@needs_gpu
def test_the_drawn_room_goes_from_the_camera_package_to_a_frame_with_its_own_calibration():
    config = AppConfig.load(EXAMPLE_DIR / "configs" / "stabilized" / "synthetic.yaml")
    frames = Mailbox("frames")
    stage = sc.StereoCameraStage(config.source, frames)
    stage.setup()
    try:
        deadline = time.monotonic() + 20.0
        while not stage.step():
            assert time.monotonic() < deadline, "no frame was published"
        frame, _ = frames.latest()
        left, right = frame.left.get(), frame.right.get()
    finally:
        stage.teardown()
    model = frame.left_model
    assert (model.width, model.height) == (1280, 720) and left.shape == (720, 1280)
    assert (model.fx, model.cx, model.cy) == (800.0, 639.5, 359.5)
    assert frame.baseline_m == pytest.approx(0.063)
    assert frame.imu_accel is None and frame.R_cam_from_imu is None
    # Painted walls, seen by two eyes a baseline apart.
    assert left.std() > 10.0 and (left != right).any()


def test_the_guide_gives_the_install_line_the_error_names():
    assert sc._INSTALL in guide_text()


def _replay_config(tmp_path, calibration="calib.yaml", **camera):
    entry = {"name": "clip", "type": "video", "stereo": True, "path": "sbs.mp4"}
    entry.update(camera)
    return _write(
        tmp_path, f"source:\n  camera: {entry!r}\n  calibration: {calibration}\n"
    )


def test_a_recording_of_its_calibration_s_size_loads(tmp_path):
    _write_recording(tmp_path, [np.zeros((240, 640, 3), np.uint8)] * 2)
    AppConfig.load(_replay_config(tmp_path))


def test_a_recording_of_another_size_than_its_calibration_fails_at_load(tmp_path):
    _write_recording(tmp_path, [np.zeros((240, 640, 3), np.uint8)] * 2)
    with pytest.raises(
        ConfigError,
        match=r"the recording is 320x240 per eye but the calibration .* is for 2560x1984",
    ):
        AppConfig.load(_replay_config(tmp_path, calibration=str(CALIBRATION)))
    # The entry's own size is what the camera package plays it at.
    with pytest.raises(ConfigError, match=r"the recording is 160x120 per eye"):
        AppConfig.load(_replay_config(tmp_path, width=160, height=120))
