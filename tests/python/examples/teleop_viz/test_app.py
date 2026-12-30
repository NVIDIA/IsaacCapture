# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The viewer run end to end, with a stand-in session and viser server."""

import io
import itertools
import json

import session_support as support
from isaaccapture.teleop_session_manager import SessionMode
from isaaccapture_examples.teleop_viz.app import Limits, Pacer, main, run
from isaaccapture_examples.teleop_viz.render.viser_view import ViserView
from isaaccapture_examples.teleop_viz.scene import Scene
from isaaccapture_examples.teleop_viz.status import StatusLine
from isaaccapture_examples.teleop_viz.view import ViewFrame

HAND = ["teleop_viz", "--view", "hand"]


def tracked() -> dict:
    return support.hand_result(
        left=support.hand(),
        right=support.hand(invalid=(10,)),
        head=support.head(),
        controller_left=support.controller(),
    )


def json_lines(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_json_status_is_a_start_line_frame_lines_and_an_exit_line(capsys):
    session = support.FakeSession([tracked()])
    server = support.RecordingServer()
    server.port = 8124  # viser found 8123 taken and bound the next port

    code = main(
        [*HAND, "--frames", "5", "--status", "json", "--port", "8123"],
        support.fake_runtime(session, server),
    )

    assert code == 0
    start, *frames, end = json_lines(capsys)
    assert start == {
        "event": "start",
        "view": "hand",
        "input": "optical",
        "mode": "live",
        "headset": False,
        "viser_port": 8124,
    }
    assert [line["event"] for line in frames] == ["frame"]
    assert frames[0]["frame"] == 1
    assert frames[0]["view"] == {
        "hand_left": {"active": True, "joints_valid": 26},
        "hand_right": {"active": True, "joints_valid": 25},
        "head": True,
        "controller_left": True,
        "controller_right": False,
    }
    assert end == {"event": "exit", "frames": 5, "reason": "frames"}
    assert session.steps == 5
    assert server.stopped


def test_session_is_live_and_runs_the_view_pipeline(capsys):
    session = support.FakeSession([tracked()])

    main([*HAND, "--frames", "1", "--status", "json"], support.fake_runtime(session))

    assert session.config.mode is SessionMode.LIVE
    assert session.config.plugins == []
    assert set(session.config.pipeline.output_types()) == set(tracked())


def test_each_frame_reaches_the_viser_scene(capsys):
    moved = support.hand_result(left=support.hand(support.hand_positions((0, 1, 0))))
    session = support.FakeSession([tracked(), moved])
    server = support.RecordingServer()

    main([*HAND, "--frames", "2"], support.fake_runtime(session, server))

    assert server.visible() >= {"/hand_left/joints", "/hand_left/bones"}
    assert "/hand_right/joints" not in server.visible()
    assert server.nodes["/hand_left/joints"].points[0].tolist() == [0, 1, 0]


def test_frame_lines_come_on_the_first_frame_then_every_nth(capsys):
    session = support.FakeSession([tracked()])

    main(
        [*HAND, "--frames", "5", "--status", "json", "--status-every", "2"],
        support.fake_runtime(session),
    )

    frames = [line["frame"] for line in json_lines(capsys) if line["event"] == "frame"]
    assert frames == [1, 2, 4]


def test_duration_stops_the_run(capsys):
    session = support.FakeSession([tracked()])
    ticks = iter(range(1000))

    code = main(
        [*HAND, "--duration", "10", "--status", "json"],
        support.fake_runtime(session, clock=lambda: float(next(ticks))),
    )

    assert code == 0
    end = json_lines(capsys)[-1]
    assert end["reason"] == "duration"
    assert 0 < end["frames"] < 10


def test_ctrl_c_ends_the_run_cleanly(capsys):
    session = support.FakeSession([tracked(), tracked(), KeyboardInterrupt()])
    server = support.RecordingServer()

    code = main([*HAND, "--status", "json"], support.fake_runtime(session, server))

    assert code == 0
    assert json_lines(capsys)[-1] == {
        "event": "exit",
        "frames": 2,
        "reason": "interrupt",
    }
    assert server.stopped


def test_text_status_names_the_same_events(capsys):
    session = support.FakeSession([tracked()])

    main([*HAND, "--frames", "1"], support.fake_runtime(session))

    start, frame, end = capsys.readouterr().out.splitlines()
    assert start.startswith("[teleop_viz] start view=hand input=optical mode=live")
    assert (
        "frame=1" in frame and "hand_left=Y/26" in frame and "hand_right=Y/25" in frame
    )
    assert end == "[teleop_viz] exit frames=1 reason=frames"


def test_loop_is_paced_to_the_frame_rate(capsys):
    session = support.FakeSession([tracked()])
    now = [0.0]
    naps = []

    def sleep(seconds: float) -> None:
        naps.append(seconds)
        now[0] += seconds

    main(
        [*HAND, "--frames", "4", "--fps", "20"],
        support.fake_runtime(session, clock=lambda: now[0], sleep=sleep),
    )

    assert naps == [0.05, 0.05, 0.05]


class CountingView:
    """A view that notes how it was entered and the time step of each frame."""

    name, input_name, plugins, pipeline = "counting", None, [], None

    def __init__(self) -> None:
        self.entered = 0
        self.steps: list[float] = []

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc_info) -> None:
        return None

    def step(self, result, dt):
        self.steps.append(dt)
        return ViewFrame(Scene(), {})


def looped(view, limits: Limits, clock) -> tuple[int, str]:
    session = support.FakeSession([{}])
    return run(
        lambda: session,
        view,
        ViserView(support.RecordingServer()),
        StatusLine("json", io.StringIO(), every=60),
        limits,
        Pacer(0.0, clock, lambda seconds: None),
        clock,
    )


def test_a_replay_steps_the_view_by_the_recorded_period_at_any_pace():
    slow_loop = itertools.count(step=0.5).__next__  # half a second per clock read
    view = CountingView()

    frames, reason = looped(
        view, Limits(session_frames=3, frame_period=0.02), slow_loop
    )

    assert (frames, reason) == (3, "eof")
    assert view.steps == [0.02, 0.02, 0.02]


def test_a_live_run_steps_the_view_by_the_time_between_frames():
    ticks = itertools.count(step=0.5).__next__
    view = CountingView()

    looped(view, Limits(frames=3), ticks)

    assert view.steps[0] == 0.0
    assert all(step > 0 for step in view.steps[1:])


def test_a_looped_replay_enters_the_view_again_for_each_pass():
    view = CountingView()

    frames, reason = looped(
        view, Limits(frames=7, session_frames=3, loop=True), itertools.count().__next__
    )

    assert (frames, reason) == (7, "frames")
    assert view.entered == 3
