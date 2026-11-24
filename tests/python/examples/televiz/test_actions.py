# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator actions: the stream every input path posts to
(pipeline/actions.py), and what the Viewpoint does with an
action. No headset, no controller: pure Python."""

import math
import threading

import numpy as np
import pytest

from isaaccapture_examples.televiz.pipeline.actions import (
    CONTROLLER_INPUTS,
    SOURCE_CONTROLLER,
    SOURCE_TTY_KEY,
    Action,
    ActionEvent,
    ActionStream,
)
from isaaccapture_examples.televiz.pipeline.config import (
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
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)
    stream.post(Action.RECENTER, SOURCE_TTY_KEY)
    assert reader.poll() == [
        ActionEvent(Action.RECENTER, SOURCE_CONTROLLER),
        ActionEvent(Action.LAZY_TOGGLE, SOURCE_CONTROLLER),
        ActionEvent(Action.RECENTER, SOURCE_TTY_KEY),
    ]
    assert reader.poll() == []


def test_the_same_action_twice_is_two_events():
    """Two presses of one toggle must not collapse into one."""
    stream = ActionStream()
    reader = stream.reader()
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)
    assert len(reader.poll()) == 2
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)  # equal to the last one seen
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
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)
    assert [e.action for e in reader.poll()] == [Action.LAZY_TOGGLE]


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


def test_the_input_names_cover_both_controllers():
    for name, (hand, field) in CONTROLLER_INPUTS.items():
        assert name.startswith(hand + "_")
        assert field.endswith(("_click", "_value"))
    assert "right_menu" not in CONTROLLER_INPUTS  # runtimes keep that button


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


class CoordinatorClock:
    """Stands in for the ``time`` module render/recenter.py reads."""

    now = 1000.0

    def monotonic(self):
        return self.now


@pytest.fixture()
def coordinator_clock(monkeypatch):
    """The coordinator's clock, moved by the test and by nothing else."""
    clock = CoordinatorClock()
    monkeypatch.setattr("isaaccapture_examples.televiz.render.recenter.time", clock)
    # Put back afterwards: a time read from this clock means nothing to the real one.
    monkeypatch.setattr(COORDINATOR, "_last_t", COORDINATOR._last_t)
    return clock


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
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)
    vp = anchored(stream)
    epoch = vp.anchor_epoch
    vp.update(eyes(yaw_deg=20.0), T_map_from_cam=np.eye(4))
    assert vp.anchor_epoch == epoch and not vp.lazy_enabled


def test_the_lazy_toggle_action_switches_lazy_lock_each_time():
    stream = ActionStream()
    vp = anchored(stream)
    assert not vp.lazy_enabled
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert vp.lazy_enabled
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert not vp.lazy_enabled
    stream.post(
        Action.LAZY_TOGGLE, SOURCE_CONTROLLER
    )  # two presses between two frames:
    stream.post(Action.LAZY_TOGGLE, SOURCE_CONTROLLER)  # on and off again
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert not vp.lazy_enabled


@pytest.mark.parametrize(
    "source, counted_as",
    [
        (SOURCE_CONTROLLER, RecenterSource.CHORD),
        (SOURCE_TTY_KEY, RecenterSource.TTY_KEY),
        ("something-new", RecenterSource.EXTERNAL),
    ],
)
def test_an_operators_recenter_is_counted_under_its_source(
    coordinator_clock, source, counted_as
):
    stream = ActionStream()
    vp = anchored(stream)
    before = COORDINATOR._counts[counted_as]
    stream.post(Action.RECENTER, source)
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert COORDINATOR._counts[counted_as] == before + 1
    coordinator_clock.now += 2.5
    assert COORDINATOR.seconds_since_last == 2.5


def test_the_recenter_onto_the_first_pose_is_counted_once_and_not_broadcast(
    coordinator_clock,
):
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
    coordinator_clock.now += 2.5
    assert COORDINATOR.seconds_since_last == 2.5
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
    vp = Viewpoint(
        ViewpointConfig(recenter_on_first_pose=False),
        controller=controller,
        actions=stream,
    )
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert controller.updates == 1
    controller.press = Action.LAZY_TOGGLE
    vp.update(eyes(), T_map_from_cam=np.eye(4))
    assert controller.updates == 2 and vp.lazy_enabled  # same frame, not the next
    vp.close()
    assert controller.closed


def test_update_returns_nothing():
    """It used to return whether a map reset was requested."""
    assert anchored(ActionStream()).update(eyes(), T_map_from_cam=np.eye(4)) is None
