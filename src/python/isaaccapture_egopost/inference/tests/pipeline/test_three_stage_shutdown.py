# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Three-stage shutdown at claim and callback boundaries, without GPU workers."""

import multiprocessing as mp
import queue
import signal
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("cv2")

from inference.pipeline import pipeline_three_stage as ts  # noqa: E402
from inference.tests.pipeline.test_three_stage_outputs import (  # noqa: E402
    _request,
    _stages,
)


@pytest.mark.parametrize("stop_at", ["before", "during"])
def test_threaded_stop_at_claim_boundary(tmp_path, stop_at):
    runner = ts.ThreadedThreeStage(*_stages(), poll_s=0.01)
    requests = [_request(tmp_path, i, 1) for i in range(2)]
    failure = RuntimeError("stop at claim boundary")

    def claims():
        for request in ts.claim_requests(requests, str(tmp_path)):
            if stop_at == "during":
                runner._set_fatal(failure)
            yield request

    if stop_at == "before":
        runner._set_fatal(failure)
    records = []
    with patch.object(runner.prepare, "run", side_effect=AssertionError) as prepare:
        runner.run(claims(), records.append)

    prepare.assert_not_called()
    assert runner.fatal is failure
    expected = [] if stop_at == "before" else [0]
    assert [int(p.stem) for p in tmp_path.glob("*.claim")] == expected
    reported = [(r["i"], r["status"]) for r in records]
    assert reported == [(i, "aborted") for i in expected]


@pytest.mark.parametrize(
    ("fail_at", "broken_pipe"),
    [
        ("on_event:record", False),
        ("on_record", False),
        ("on_event:drain", False),
        ("on_record", True),
    ],
)
def test_process_callback_failure_stops_delivery_and_cleans_up(
    tmp_path, monkeypatch, fail_at, broken_pipe
):
    shm = tmp_path / "shm"
    stop = threading.Event()
    children = []
    previous = signal.getsignal(signal.SIGTERM)

    class Queue(queue.Queue):
        def get(self, **kwargs):
            if broken_pipe and stop.is_set():
                raise OSError("control pipe closed during drain")
            return super().get(**kwargs)

    class Process:
        def __init__(self, *, target, args, name):
            self.target = target
            self.ctrl = args[-2]
            self.pid = self.exitcode = None

        def start(self):
            assert signal.getsignal(signal.SIGTERM) is not previous
            children.append(self)
            self.pid = len(children)
            if self.target is not ts._p1_main:
                stage = "head" if self.target is ts._p2_main else "soma"
                self.ctrl.put(("ready", stage, self.pid, 0, "weak_perspective", {}))
                return
            (shm / "crops.npy").touch()
            self.ctrl.put(("ready", "prepare", self.pid, 0, []))
            for i in range(2):
                self.ctrl.put(("record", {"i": i, "status": "ok"}))
            # Other workers' messages can arrive after SOMA ends the main loop.
            self.ctrl.put(("done", "soma", 2, {}))
            self.ctrl.put(("done", "head", {}, {}))
            self.ctrl.put(("done", "prepare", 2))

        def is_alive(self):
            return self.exitcode is None

        def terminate(self):
            self.exitcode = -signal.SIGTERM

        def join(self, timeout):
            if self.is_alive():
                self.exitcode = 0

    ctx = SimpleNamespace(
        Queue=Queue,
        Event=lambda: stop,
        Semaphore=threading.Semaphore,
        Process=Process,
    )
    monkeypatch.setattr(mp, "get_context", lambda method: ctx)
    failures = []

    def callback(where):
        if where == fail_at or failures:
            failures.append(where)
            raise RuntimeError(f"{where} failure #{len(failures)}")

    def on_event(message):
        kind = "drain" if message[:2] == ("done", "head") else message[0]
        callback(f"on_event:{kind}")

    # Leave a request unrecorded to exercise synthetic abort delivery too.
    requests = [_request(tmp_path, i, 1) for i in range(3)]
    try:
        info = ts.run_process_pipeline(
            {"shm_dir": str(shm)},
            requests,
            on_record=lambda record: callback("on_record"),
            on_event=on_event,
            ready_timeout_s=10,
        )
        assert signal.getsignal(signal.SIGTERM) is previous
    finally:
        signal.signal(signal.SIGTERM, previous)

    assert f"{fail_at} failure #1" in info["abort"]
    assert failures == [fail_at]
    assert stop.is_set()
    assert len(children) == 3 and not any(p.is_alive() for p in children)
    exitcode = -signal.SIGTERM if broken_pipe else 0
    assert info["exitcodes"] == dict.fromkeys(("soma", "head", "prepare"), exitcode)
    assert not shm.exists()
