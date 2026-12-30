# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The viewer run with --headset, against stand-ins for the session and viz."""

import contextlib
import json
import logging
import sys

import numpy as np
import pytest

import session_support as support
from fake_viz import OXR_HANDLES, FakeViz, GpuArray
from isaaccapture_examples.teleop_viz.app import main

HEADSET = ["teleop_viz", "--view", "hand", "--headset", "--status", "json"]
IDENTITY = (1.0, 0.0, 0.0, 0.0)


class TrackingSession(support.FakeSession):
    """Asks the XR session factory for handles, as TeleopSession does on entry."""

    def __init__(self, results, events: list[str]) -> None:
        super().__init__(results)
        self.events = events
        self.handles = None

    def __enter__(self) -> "TrackingSession":
        self.handles = self.config.oxr_session_factory(["XR_EXT_hand_tracking"])
        self.events.append("session.enter")
        return super().__enter__()

    def __exit__(self, *exc_info) -> None:
        self.events.append("session.exit")


def tracked() -> dict:
    return support.hand_result(left=support.hand(), head=support.head())


def headset_runtime(session, viz: FakeViz, **overrides):
    @contextlib.contextmanager
    def cloudxr(args):
        viz.events.append("cloudxr.start")
        try:
            yield
        finally:
            viz.events.append("cloudxr.stop")

    return support.fake_runtime(
        session,
        **{
            "cloudxr": cloudxr,
            "viz": lambda: viz,
            "gpu_upload": lambda: GpuArray,
            **overrides,
        },
    )


def run(argv_tail, results, viz: FakeViz, **overrides):
    session = TrackingSession(results, viz.events)
    code = main([*HEADSET, *argv_tail], headset_runtime(session, viz, **overrides))
    return code, session


def json_lines(capsys) -> list[dict]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


FRAME = ["submit", "render"]
OPEN = ["cloudxr.start", "viz.create", "session.enter"]
CLOSE = ["session.exit", "viz.destroy", "cloudxr.stop"]


def test_panel_session_outlives_the_tracking_session(capsys):
    viz = FakeViz()

    code, _ = run(["--frames", "3"], [tracked()], viz)

    assert code == 0
    assert viz.events == [*OPEN, *FRAME * 3, *CLOSE]
    assert json_lines(capsys)[-1] == {"event": "exit", "frames": 3, "reason": "frames"}


def test_tracking_runs_in_the_xr_session_the_panel_opened(capsys):
    viz = FakeViz()

    _, session = run(["--frames", "1", "--xr-wait", "5"], [tracked()], viz)

    (xr,) = viz.sessions
    assert xr.config.mode == FakeViz.DisplayMode.kXr
    assert xr.config.required_extensions == ["XR_EXT_hand_tracking"]
    assert xr.config.xr_system_wait_seconds == 5
    assert (session.handles.instance, session.handles.session) == OXR_HANDLES[:2]


def test_start_line_reports_the_headset(capsys):
    run(["--frames", "1"], [tracked()], FakeViz())

    start = json_lines(capsys)[0]
    assert (start["event"], start["headset"]) == ("start", True)


def test_each_frame_puts_a_picture_of_the_panel_size_on_the_panel(capsys):
    viz = FakeViz()

    run(["--frames", "2"], [tracked()], viz)

    width, height = viz.layer.config.resolution
    shapes = [frame.array.shape for frame in viz.layer.submitted]
    assert shapes == [(height, width, 4)] * 2
    # The hand is drawn: the picture is not one flat colour.
    picture = viz.layer.submitted[0].array.host
    assert len(np.unique(picture.reshape(-1, 4), axis=0)) > 1


def test_panel_flags_place_and_size_the_panel(capsys):
    poses = [
        ((0.0, 1.6, 0.0), IDENTITY),
        ((3.0, 1.6, 0.0), IDENTITY),
        ((9.0, 1.6, 0.0), IDENTITY),
    ]
    viz = FakeViz(head_poses=poses)
    flags = ["--panel-anchor", "world", "--panel-distance", "1.5"]

    run(["--frames", "3", "--panel-width", "0.8", *flags], [tracked()], viz)

    first, second, third = (frame.placement for frame in viz.layer.submitted)
    width, height = viz.layer.config.resolution
    assert first.size_meters == pytest.approx((0.8, 0.8 * height / width))
    assert first.pose.position == pytest.approx((0.0, 1.6, -1.5))
    # The head moved, so the panel settles in front of where it now is.
    assert second.pose.position == pytest.approx((3.0, 1.6, -1.5))
    assert third.pose.position == second.pose.position


def test_panel_follows_the_head_by_default(capsys):
    poses = [((0.0, 1.6, 0.0), IDENTITY), ((3.0, 1.6, 0.0), IDENTITY)]
    viz = FakeViz(head_poses=poses)

    run(["--frames", "2"], [tracked()], viz)

    first, second = (frame.placement.pose.position for frame in viz.layer.submitted)
    assert first == pytest.approx((0.0, 1.6, -0.9))
    assert second == pytest.approx((3.0, 1.6, -0.9))


def test_closing_the_headset_session_ends_the_run(capsys):
    viz = FakeViz(closes_after=2)

    code, _ = run(["--frames", "50"], [tracked()], viz)

    assert code == 0
    assert json_lines(capsys)[-1] == {
        "event": "exit",
        "frames": 2,
        "reason": "headset_closed",
    }
    assert viz.events == [*OPEN, *FRAME * 2, *CLOSE]


def test_ctrl_c_closes_tracking_then_the_panel(capsys):
    viz = FakeViz()

    code, _ = run([], [tracked(), KeyboardInterrupt()], viz)

    assert code == 0
    assert json_lines(capsys)[-1]["reason"] == "interrupt"
    assert viz.events == [*OPEN, *FRAME, *CLOSE]


def test_failing_loop_still_closes_tracking_then_the_panel(capsys):
    viz = FakeViz()

    with pytest.raises(ZeroDivisionError):
        run([], [tracked(), ZeroDivisionError()], viz)

    assert viz.events == [*OPEN, *FRAME, *CLOSE]


def test_headset_frames_pace_the_loop_instead_of_the_frame_rate(capsys):
    naps = []

    run(["--frames", "4", "--fps", "20"], [tracked()], FakeViz(), sleep=naps.append)

    assert naps == []


def test_loop_idles_while_the_headset_shows_nothing(capsys):
    naps = []
    viz = FakeViz(should_render=[False, False, True])

    run(["--frames", "4"], [tracked()], viz, sleep=naps.append)

    assert len(naps) == 2


def test_panel_failure_stops_the_run_with_an_error(capsys, caplog):
    viz = FakeViz(render_fails_on=3)
    server = support.RecordingServer()

    with caplog.at_level(logging.WARNING, logger="isaaccapture"):
        code, session = run(
            ["--frames", "50"], [tracked()], viz, viser_server=lambda *_: server
        )

    assert code == 1
    assert "the headset panel failed: device lost" in capsys.readouterr().err
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert session.steps == 3
    assert viz.events == [*OPEN, *FRAME * 2, "submit", *CLOSE]
    assert server.stopped


def test_no_headset_within_the_wait_stops_the_run_with_an_error(capsys):
    viz = FakeViz(create_fails=True)
    server = support.RecordingServer()

    code, session = run([], [tracked()], viz, viser_server=lambda *_: server)

    assert code == 1
    assert "no headset" in capsys.readouterr().err
    assert session.steps == 0
    assert viz.events == ["cloudxr.start", "cloudxr.stop"]
    assert server.stopped


def test_headset_with_replay_is_a_usage_error(capsys, tmp_path):
    recording = tmp_path / "take.mcap"
    recording.touch()
    session = TrackingSession([tracked()], [])

    with pytest.raises(SystemExit) as stopped:
        main(
            [*HEADSET, "--replay", str(recording)],
            headset_runtime(session, FakeViz()),
        )

    assert stopped.value.code == 2
    assert "replay is desktop only" in capsys.readouterr().err
    assert session.entered == 0


def test_headset_without_cupy_is_a_usage_error_before_anything_starts(
    capsys, monkeypatch
):
    monkeypatch.setitem(sys.modules, "cupy", None)
    viz = FakeViz()
    session = TrackingSession([tracked()], viz.events)
    servers = []
    runtime = support.fake_runtime(
        session,
        viz=lambda: viz,
        viser_server=lambda *_: servers.append(1),
    )

    with pytest.raises(SystemExit) as stopped:
        main(HEADSET, runtime)

    assert stopped.value.code == 2
    assert "pip install cupy-cuda12x" in capsys.readouterr().err
    assert viz.events == [] and servers == [] and session.entered == 0


def test_run_without_headset_never_loads_viz_or_the_gpu_upload(capsys):
    def unwanted():
        raise AssertionError("loaded without --headset")

    session = support.FakeSession([tracked()])
    runtime = support.fake_runtime(session, viz=unwanted, gpu_upload=unwanted)

    code = main(["teleop_viz", "--view", "hand", "--frames", "2"], runtime)

    assert code == 0
    assert session.config.oxr_session_factory is None
