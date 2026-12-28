# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator actions: the stream every input path posts to
(pipeline/actions.py), the config's bindings table, the input with a fixed
key (space in the run terminal), and what the Viewpoint does with an
action. No headset, no controller: pure Python."""

import atexit
import dataclasses
import math
import os
import shutil
import sys
import termios
import threading
import time
import tty

import numpy as np
import pytest

from isaaccapture_examples.televiz import app as televiz
from _app import EXAMPLE_DIR, ZED_SOURCE
from isaaccapture_examples.televiz.pipeline import actions as actions_mod
from isaaccapture_examples.televiz.pipeline.actions import (
    CONTROLLER_INPUTS,
    SOURCE_CONTROLLER,
    SOURCE_TTY_KEY,
    Action,
    ActionEvent,
    ActionStream,
    Axis,
)
from isaaccapture_examples.televiz.pipeline.config import (
    AppConfig,
    BindingsConfig,
    ConfigError,
    ViewpointConfig,
)
from isaaccapture_examples.televiz.render import viewpoint as viewpoint_mod
from isaaccapture_examples.televiz.render.recenter import COORDINATOR, RecenterSource
from isaaccapture_examples.televiz.render.viewpoint import Viewpoint, request_recenter

# -- the stream ----------------------------------------------------------------


def test_a_reader_gets_each_event_once_and_in_order():
    stream = ActionStream()
    reader = stream.reader()
    assert reader.poll() == []
    stream.post(Action.RECENTER, SOURCE_CONTROLLER)
    stream.post(Action.LOCK_MODE, SOURCE_CONTROLLER)
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    assert reader.poll() == [
        ActionEvent(Action.RECENTER, SOURCE_CONTROLLER),
        ActionEvent(Action.LOCK_MODE, SOURCE_CONTROLLER),
        ActionEvent(Action.RECENTER, SOURCE_TTY_KEY),
    ]
    assert reader.poll() == []


def test_the_same_action_twice_is_two_events():
    """Two presses of one toggle must not collapse into one."""
    stream = ActionStream()
    reader = stream.reader()
    stream.post(Action.LOCK_MODE, SOURCE_CONTROLLER)
    stream.post(Action.LOCK_MODE, SOURCE_CONTROLLER)
    assert len(reader.poll()) == 2
    stream.post(Action.LOCK_MODE, SOURCE_CONTROLLER)  # equal to the last one seen
    assert len(reader.poll()) == 1


def test_every_reader_gets_every_event():
    stream = ActionStream()
    first, second = stream.reader(), stream.reader()
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    assert len(first.poll()) == 1
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    assert len(second.poll()) == 2  # the first reader's poll took nothing away
    assert len(first.poll()) == 1


def test_a_new_reader_does_not_see_the_past():
    stream = ActionStream()
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    reader = stream.reader()
    assert reader.poll() == []
    stream.post(Action.LOCK_MODE, SOURCE_CONTROLLER)
    assert [e.action for e in reader.poll()] == [Action.LOCK_MODE]


def test_a_reader_that_fell_behind_gets_the_newest_events():
    stream = ActionStream(keep=4)
    reader = stream.reader()
    for n in range(10):
        stream.post(Action.RECENTER, f"source {n}")
    assert [event.source for event in reader.poll()] == [
        "source 6",
        "source 7",
        "source 8",
        "source 9",
    ]
    assert reader.poll() == []


def test_only_known_actions_can_be_posted():
    stream = ActionStream()
    stream.post("recenter", SOURCE_TTY_KEY)  # the name is accepted ...
    with pytest.raises(ValueError):
        stream.post("map_reset", SOURCE_TTY_KEY)  # ... an unknown one is not


def test_posting_from_many_threads_loses_nothing():
    stream = ActionStream(keep=10_000)
    reader = stream.reader()
    seen = []

    def post(source):
        for _ in range(500):
            stream.post(Action.RECENTER, source)

    threads = [threading.Thread(target=post, args=(f"t{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        seen += reader.poll()
    for t in threads:
        t.join()
    seen += reader.poll()
    assert len(seen) == 8 * 500
    for i in range(8):  # every thread's 500 arrived
        assert sum(e.source == f"t{i}" for e in seen) == 500


# -- the bindings table --------------------------------------------------------


def test_by_default_no_controller_input_does_anything():
    assert set(dataclasses.asdict(BindingsConfig()).values()) == {"none"}


def test_every_action_and_axis_has_exactly_one_binding_line():
    lines = {f.name for f in dataclasses.fields(BindingsConfig)} - {"hold"}
    assert lines == {action.value for action in Action} | {a.value for a in Axis}


def test_a_config_that_binds_nothing_acts_on_no_controller_input(tmp_path):
    """Controllers worn for teleoperation give their buttons a meaning of
    their own. The view must not act on those presses unless told to."""
    path = tmp_path / "rig.yaml"
    path.write_text(ZED_SOURCE)
    assert AppConfig.load(path).bindings == BindingsConfig()


#: The layout of the camera package, with the stabilization on its
#: shape button.
VIEWER_LAYOUT = BindingsConfig(
    recenter="right_thumbstick",
    lock_mode="right_primary",
    mono_stereo="right_secondary",
    reset="left_secondary",
    stabilization="left_primary",
    size="left_thumbstick_x",
    height="left_thumbstick_y",
    stereo_gap="right_thumbstick_x",
)


@pytest.mark.parametrize(
    "config",
    ["zed.yaml", "oakd.yaml", "replay.yaml", "synthetic.yaml", "synthetic_orin.yaml"],
)
def test_the_shipped_configs_bind_the_camera_package_s_layout(config, tmp_path):
    shutil.copytree(EXAMPLE_DIR / "configs", tmp_path / "configs")
    # replay.yaml loads only with the recording it names, the user's own.
    (tmp_path / "test_data").mkdir()
    (tmp_path / "test_data" / "stereo_sbs.mp4").touch()
    assert (
        AppConfig.load(tmp_path / "configs" / "stabilized" / config).bindings
        == VIEWER_LAYOUT
    )


def test_a_config_can_bind_rebind_and_unbind(tmp_path):
    path = tmp_path / "rig.yaml"
    path.write_text(
        ZED_SOURCE
        + "bindings:\n  hold: right_squeeze\n  recenter: left_secondary\n"
        + "  lock_mode: none\n  height: right_thumbstick_y\n"
    )
    assert AppConfig.load(path).bindings == BindingsConfig(
        hold="right_squeeze",
        recenter="left_secondary",
        lock_mode="none",
        height="right_thumbstick_y",
    )


@pytest.mark.parametrize(
    "bindings, complaint",
    [
        (
            {"recenter": "right_c"},
            "bindings.recenter: 'right_c' is not a controller input",
        ),
        (
            {"recenter": "right_a"},
            "bindings.recenter: 'right_a' is not a controller input",
        ),  # by role, not letter
        (
            {"recenter": "right_menu"},
            "bindings.recenter: 'right_menu' is not a controller input",
        ),
        ({"hold": "left_grip"}, "bindings.hold: 'left_grip' is not a controller input"),
        ({"recenter": 3}, "bindings.recenter: 3 is not a controller input"),
        ({"recenter": ["right_primary"]}, "is not a controller input"),
        ({"recenter": None}, "bindings.recenter: write the word none"),
        ({"lock_mode": False}, "bindings.lock_mode: write the word none"),
        ({"hold": None}, "bindings.hold: write the word none"),
        (
            {"hold": "left_squeeze", "recenter": "left_squeeze"},
            "left_squeeze is the hold input",
        ),
        (
            {"recenter": "left_primary", "lock_mode": "left_primary"},
            "lock_mode and recenter are both on left_primary",
        ),
        (
            {"size": "left_primary"},
            "bindings.size: 'left_primary' is not a controller stick axis",
        ),
        (
            {"reset": "left_thumbstick_x"},
            "bindings.reset: 'left_thumbstick_x' is not a controller input",
        ),
        (
            {"size": "left_thumbstick_x", "height": "left_thumbstick_x"},
            "height and size are both on left_thumbstick_x",
        ),
    ],
)
def test_a_binding_that_cannot_work_is_refused(bindings, complaint):
    with pytest.raises(ConfigError, match=complaint):
        BindingsConfig(**bindings)


@pytest.mark.parametrize("unbound", ["null", "~", "off", "no"])
def test_yamls_ways_of_saying_nothing_point_at_the_word_none(tmp_path, unbound):
    path = tmp_path / "rig.yaml"
    path.write_text(f"bindings:\n  recenter: {unbound}\n")
    with pytest.raises(ConfigError, match="write the word none"):
        AppConfig.load(path)


def test_an_unknown_action_in_the_table_is_refused(tmp_path):
    path = tmp_path / "rig.yaml"
    path.write_text("bindings:\n  map_reset: right_b\n")
    with pytest.raises(ConfigError, match="bindings: unknown key"):
        AppConfig.load(path)


def test_two_actions_can_both_be_unbound():
    BindingsConfig(recenter="none", lock_mode="none")


def test_a_hold_is_an_input_or_none():
    assert BindingsConfig(hold="none", recenter="left_primary").hold == "none"
    assert BindingsConfig(hold="left_squeeze").hold == "left_squeeze"


def test_the_input_names_cover_both_controllers():
    for name, (hand, field) in CONTROLLER_INPUTS.items():
        assert name.startswith(hand + "_")
        assert field.endswith(("_click", "_value"))
    assert "right_menu" not in CONTROLLER_INPUTS  # runtimes keep that button


# -- inputs with fixed keys -----------------------------------------------------


@pytest.fixture()
def stream(monkeypatch):
    """A fresh process-wide stream: what televiz's handlers post to."""
    fresh = ActionStream()
    monkeypatch.setattr(actions_mod, "ACTIONS", fresh)
    return fresh


def test_space_in_the_run_terminal_recenters(stream):
    reader = stream.reader()
    televiz._on_tty_key(" ")
    assert reader.poll() == [ActionEvent(Action.RECENTER, SOURCE_TTY_KEY)]


@pytest.mark.parametrize("key", ["x", "w", "\n", "", "0", "1"])
def test_any_other_key_does_nothing(stream, key):
    reader = stream.reader()
    televiz._on_tty_key(key)
    assert reader.poll() == []


def test_a_run_without_a_terminal_reads_no_keys(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    before = threading.active_count()
    restore = televiz._install_recenter_inputs()
    assert threading.active_count() == before
    restore()  # nothing was changed, so nothing to put back


def test_the_key_reader_ends_with_its_input_and_the_terminal_can_be_put_back(
    monkeypatch,
):
    reads, terminal = [], ["as it was"]

    class Stdin:
        def isatty(self):
            return True

        def fileno(self):
            return 0

        def read(self, count):
            reads.append(count)
            if len(reads) > 1:  # ends a reader that read on
                raise EOFError("read past the end of the input")
            return ""  # the terminal is gone

    monkeypatch.setattr(sys, "stdin", Stdin())
    monkeypatch.setattr(os, "tcgetpgrp", lambda fd: os.getpgrp())  # the foreground
    monkeypatch.setattr(termios, "tcgetattr", lambda fd: terminal[-1])
    monkeypatch.setattr(
        termios, "tcsetattr", lambda fd, when, attributes: terminal.append(attributes)
    )
    monkeypatch.setattr(tty, "setcbreak", lambda fd: terminal.append("cbreak"))
    monkeypatch.setattr(atexit, "register", lambda *args: None)
    restore = televiz._install_recenter_inputs()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and (
        not reads or any(t.name == "tty-recenter" for t in threading.enumerate())
    ):
        time.sleep(0.005)
    assert reads == [1]  # one read, and the reader returned
    restore()
    assert terminal == ["as it was", "cbreak", "as it was"]


class Terminal:
    """stdin as a terminal on descriptor 0."""

    def isatty(self):
        return True

    def fileno(self):
        return 0


def test_a_run_in_the_background_leaves_its_terminal_alone(monkeypatch, caplog):
    """Changing the terminal from the background stops the process."""
    monkeypatch.setattr(sys, "stdin", Terminal())
    monkeypatch.setattr(os, "tcgetpgrp", lambda fd: os.getpgrp() + 1)
    monkeypatch.setattr(
        tty, "setcbreak", lambda fd: pytest.fail("the terminal was changed")
    )
    before = threading.active_count()
    with caplog.at_level("INFO", logger="isaaccapture.televiz"):
        restore = televiz._install_recenter_inputs()
    assert threading.active_count() == before
    assert "not in the foreground" in caplog.text
    restore()


def test_a_run_whose_stdin_is_closed_reads_no_keys(monkeypatch):
    monkeypatch.setattr(sys, "stdin", None)
    before = threading.active_count()
    televiz._install_recenter_inputs()()
    assert threading.active_count() == before


def test_a_terminal_that_cannot_be_taken_is_reported_and_the_run_goes_on(
    monkeypatch, caplog
):
    monkeypatch.setattr(sys, "stdin", Terminal())
    monkeypatch.setattr(os, "tcgetpgrp", lambda fd: os.getpgrp())

    def refuse(fd):
        raise termios.error(25, "Inappropriate ioctl for device")

    monkeypatch.setattr(termios, "tcgetattr", refuse)
    before = threading.active_count()
    with caplog.at_level("WARNING", logger="isaaccapture.televiz"):
        televiz._install_recenter_inputs()()
    assert threading.active_count() == before
    assert "this terminal's key is off" in caplog.text


# -- what the Viewpoint does with an action -------------------------------------


def eyes(yaw_deg=0.0, x=0.0):
    a = math.radians(yaw_deg)
    R = np.array(
        [
            [math.cos(a), 0.0, math.sin(a)],
            [0.0, 1.0, 0.0],
            [-math.sin(a), 0.0, math.cos(a)],
        ]
    )
    poses = []
    for dx in (-0.032, +0.032):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.array([x, 1.5, 0.0]) + R @ np.array([dx, 0.0, 0.0])
        poses.append(T)
    return poses


def anchored(stream):
    """A Viewpoint on ``stream`` that has seen its first frame and pose.
    Its automatic recenters are off, so only an action can move the anchor
    (these tests turn the head by tens of degrees between two frames, which
    the headset-jump detector would otherwise take for a recenter)."""
    quiet = ViewpointConfig(recenter_on_first_pose=False, auto_relatch=False)
    vp = Viewpoint(quiet, actions=stream)
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    return vp


def test_a_recenter_action_recenters_like_any_other_recenter():
    moved = eyes(yaw_deg=40.0, x=0.3)

    reference = anchored(ActionStream())
    request_recenter()  # the route the automatic triggers take
    reference.update(moved, T_map_from_cam=np.eye(4))

    stream = ActionStream()
    by_action = anchored(stream)  # created after that request: it does not see it
    before, epoch = by_action.T_view_from_map.copy(), by_action.anchor_epoch
    stream.post(Action.RECENTER, SOURCE_CONTROLLER)
    by_action.update(moved, T_map_from_cam=np.eye(4))

    assert by_action.anchor_epoch == epoch + 1
    assert not np.allclose(by_action.T_view_from_map, before)
    np.testing.assert_array_equal(by_action.T_view_from_map, reference.T_view_from_map)


def test_one_recenter_action_is_acted_on_once():
    stream = ActionStream()
    vp = anchored(stream)
    epoch = vp.anchor_epoch
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    vp.update(eyes(yaw_deg=40.0), T_map_from_cam=np.eye(4))
    assert vp.anchor_epoch == epoch + 1
    vp.update(
        eyes(yaw_deg=80.0), T_map_from_cam=np.eye(4)
    )  # the head moved on; no new action
    assert vp.anchor_epoch == epoch + 1


def test_without_an_action_the_scene_stays_where_it_is():
    vp = anchored(ActionStream())
    before, epoch = vp.T_view_from_map.copy(), vp.anchor_epoch
    vp.update(eyes(yaw_deg=40.0, x=0.3), T_map_from_cam=np.eye(4))
    assert vp.anchor_epoch == epoch
    np.testing.assert_array_equal(vp.T_view_from_map, before)


def test_every_viewpoint_acts_on_a_recenter_action():
    stream = ActionStream()
    first, second = anchored(stream), anchored(stream)
    epochs = first.anchor_epoch, second.anchor_epoch
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    first.update(eyes(yaw_deg=20.0), T_map_from_cam=np.eye(4))
    second.update(eyes(yaw_deg=20.0), T_map_from_cam=np.eye(4))
    assert (first.anchor_epoch, second.anchor_epoch) == (epochs[0] + 1, epochs[1] + 1)


def test_a_new_viewpoint_ignores_actions_from_before_it_existed():
    stream = ActionStream()
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    vp = anchored(stream)
    epoch = vp.anchor_epoch
    # Its first frame seated it once, as it does with nothing posted before.
    assert epoch == anchored(ActionStream()).anchor_epoch
    vp.update(eyes(yaw_deg=20.0), T_map_from_cam=np.eye(4))
    assert vp.anchor_epoch == epoch


@pytest.mark.parametrize(
    "source, counted_as",
    [
        (SOURCE_CONTROLLER, RecenterSource.CHORD),
        (SOURCE_TTY_KEY, RecenterSource.TTY_KEY),
        ("something-new", RecenterSource.EXTERNAL),
    ],
)
def test_an_operators_recenter_is_counted_under_its_source(source, counted_as):
    stream = ActionStream()
    vp = anchored(stream)
    before = COORDINATOR._counts[counted_as]
    stream.post(Action.RECENTER, source)
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert COORDINATOR._counts[counted_as] == before + 1


def test_the_recenter_onto_the_first_pose_is_counted_once_and_not_broadcast():
    """It is one Viewpoint's own: the counters know of it, and the other
    Viewpoints are not asked to recenter."""
    counted = COORDINATOR._counts[RecenterSource.FIRST_POSE]
    generation = COORDINATOR.generation
    vp = Viewpoint(actions=ActionStream())
    vp.update(eyes())  # no camera pose yet: nothing to recenter onto
    assert COORDINATOR._counts[RecenterSource.FIRST_POSE] == counted
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert COORDINATOR._counts[RecenterSource.FIRST_POSE] == counted + 1
    assert COORDINATOR.generation == generation
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert COORDINATOR._counts[RecenterSource.FIRST_POSE] == counted + 1


def test_an_operators_recenter_is_not_also_counted_as_a_drift_recenter():
    """The operator recenters on the very frame a drift recenter comes due:
    one latch, counted under the operator's source."""
    stream = ActionStream()
    config = ViewpointConfig(
        recenter_on_first_pose=False, auto_relatch=False, auto_recenter_threshold_m=0.1
    )
    vp = Viewpoint(config, actions=stream)
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    request_recenter()  # a first latch: drift is measured from here
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    for _ in range(viewpoint_mod.AUTO_RECENTER_DEBOUNCE_FRAMES - 1):
        vp.update(
            eyes(x=0.5), T_map_from_cam=np.eye(4)
        )  # drifted, not yet for long enough
    drift, key, epoch = (
        COORDINATOR._counts[RecenterSource.DRIFT],
        COORDINATOR._counts[RecenterSource.TTY_KEY],
        vp.anchor_epoch,
    )
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    vp.update(
        eyes(x=0.5), T_map_from_cam=np.eye(4)
    )  # the frame the drift recenter is due
    assert vp.anchor_epoch == epoch + 1
    assert COORDINATOR._counts[RecenterSource.TTY_KEY] == key + 1
    assert COORDINATOR._counts[RecenterSource.DRIFT] == drift


class Controller:
    """Stands in for ControllerActions: counts its per-frame reads and posts
    what the test tells it to."""

    def __init__(self, stream):
        self.stream, self.updates, self.closed, self.press = stream, 0, False, None

    def update(self):
        self.updates += 1
        if self.press is not None:
            self.stream.post(self.press, SOURCE_CONTROLLER)
            self.press = None

    def close(self):
        self.closed = True


def test_the_controller_is_read_once_per_frame_and_its_press_acts_that_frame():
    stream = ActionStream()
    controller = Controller(stream)
    # No automatic recenter: only the press can move the anchor.
    vp = Viewpoint(
        ViewpointConfig(recenter_on_first_pose=False, auto_relatch=False),
        controller=controller,
        actions=stream,
    )
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert controller.updates == 1
    epoch = vp.anchor_epoch
    controller.press = Action.RECENTER
    vp.update(eyes(yaw_deg=20.0), T_map_from_cam=np.eye(4))
    # In the same frame, not the next.
    assert controller.updates == 2 and vp.anchor_epoch == epoch + 1
    vp.close()
    assert controller.closed


def test_update_returns_nothing():
    """It used to return whether a map reset was requested."""
    assert anchored(ActionStream()).update(eyes(), T_map_from_cam=np.eye(4)) is None
