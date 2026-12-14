# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Three-stage shutdown at claim and callback boundaries, without GPU workers."""

import multiprocessing as mp
import queue
import signal
import sys
import threading
from contextlib import contextmanager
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


def test_claims_survive_success_failure_and_retry_in_same_directory(tmp_path):
    requests = [_request(tmp_path, 0, 2), _request(tmp_path, 1, 0)]
    claimed = ts.claim_requests(requests, str(tmp_path))
    records = []
    ts.run_serial(*_stages(), claimed, records.append)
    assert [r["status"] for r in records] == ["ok", "error"], records
    assert not list(ts.claim_requests(requests, str(tmp_path)))
    assert sorted(int(p.stem) for p in tmp_path.glob("*.claim")) == [0, 1]

    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert [r.index for r in ts.claim_requests(requests, str(fresh))] == [0, 1]


@contextmanager
def _fake_processes(start_prepare, *, broken_pipe=False):
    stop = threading.Event()
    children = []
    previous = signal.getsignal(signal.SIGTERM)

    class Queue(queue.Queue):
        def get(self, **kwargs):
            if broken_pipe and stop.is_set():
                raise OSError("control pipe closed during drain")
            return super().get(**kwargs)

        def cancel_join_thread(self):
            pass

    class Process:
        def __init__(self, *, target, args, name):
            self.target = target
            self.args = args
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
            start_prepare(self)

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
    with patch.object(mp, "get_context", return_value=ctx):
        try:
            yield stop, children
            assert signal.getsignal(signal.SIGTERM) is previous
        finally:
            signal.signal(signal.SIGTERM, previous)


@pytest.mark.parametrize("stop_at", ["before", "during"])
def test_process_stop_at_claim_boundary(tmp_path, monkeypatch, stop_at):
    other = tmp_path / "00000.claim"
    other.write_text("999999 0\n")
    requests = [_request(tmp_path, i, 1) for i in range(3)]
    settings = {
        "claim_dir": str(tmp_path),
        "shm_dir": str(tmp_path / "shm"),
        "device": "cpu",
        "detector_cfg": None,
        "hands": ["left"],
        "batch_size": 1,
        "use_perspective_cropping": False,
        "smooth": False,
    }
    claim_requests = ts.claim_requests

    def claims(*args, **kwargs):
        for request in claim_requests(*args, **kwargs):
            stop.set()
            yield request

    def start_prepare(child):
        if stop_at == "before":
            stop.set()
        with patch("os.getpid", return_value=child.pid):
            ts._p1_main(*child.args)
        child.ctrl.put(("fatal", "head", "injected failure", ""))

    monkeypatch.setitem(sys.modules, "warp", None)
    monkeypatch.setattr(ts, "build_detector", lambda *_: object())
    monkeypatch.setattr(ts, "claim_requests", claims)
    records = []
    with (
        _fake_processes(start_prepare) as (stop, _),
        patch.object(ts.PrepareStage, "run", side_effect=AssertionError) as prepare,
    ):
        info = ts.run_process_pipeline(settings, requests, records.append)

    prepare.assert_not_called()
    assert "injected failure" in info["abort"]
    assert info["recorded"] == []  # Only the parent's PID-based abort pass reports.
    assert other.read_text() == "999999 0\n"
    expected = [] if stop_at == "before" else [1]
    assert sorted(int(p.stem) for p in tmp_path.glob("*.claim")) == [0, *expected]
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
    tmp_path, fail_at, broken_pipe
):
    shm = tmp_path / "shm"
    failures = []

    def start_prepare(child):
        (shm / "crops.npy").touch()
        child.ctrl.put(("ready", "prepare", child.pid, 0, []))
        for i in range(2):
            child.ctrl.put(("record", {"i": i, "status": "ok"}))
        # Other workers' messages can arrive after SOMA ends the main loop.
        child.ctrl.put(("done", "soma", 2, {}))
        child.ctrl.put(("done", "head", {}, {}))
        child.ctrl.put(("done", "prepare", 2))

    def callback(where):
        if where == fail_at or failures:
            failures.append(where)
            raise RuntimeError(f"{where} failure #{len(failures)}")

    def on_event(message):
        kind = "drain" if message[:2] == ("done", "head") else message[0]
        callback(f"on_event:{kind}")

    # Leave a request unrecorded to exercise synthetic abort delivery too.
    requests = [_request(tmp_path, i, 1) for i in range(3)]
    with _fake_processes(start_prepare, broken_pipe=broken_pipe) as (stop, children):
        info = ts.run_process_pipeline(
            {"shm_dir": str(shm)},
            requests,
            on_record=lambda record: callback("on_record"),
            on_event=on_event,
            ready_timeout_s=10,
        )

    assert f"{fail_at} failure #1" in info["abort"]
    assert failures == [fail_at]
    assert stop.is_set()
    assert len(children) == 3 and not any(p.is_alive() for p in children)
    exitcode = -signal.SIGTERM if broken_pipe else 0
    assert info["exitcodes"] == dict.fromkeys(("soma", "head", "prepare"), exitcode)
    assert not shm.exists()
