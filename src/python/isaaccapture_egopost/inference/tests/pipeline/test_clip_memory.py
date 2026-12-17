# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Per-video native heap cleanup and its serial/threaded completion boundaries."""

import ctypes
import gc
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from inference.pipeline import clip_memory


@pytest.mark.parametrize("missing", [AttributeError, OSError])
def test_unsupported_allocator_keeps_periodic_gc(monkeypatch, missing):
    monkeypatch.setattr(clip_memory.ctypes, "CDLL", Mock(side_effect=missing))
    collect = Mock()
    monkeypatch.setattr(clip_memory.gc, "collect", collect)
    records = []
    cleanup = clip_memory.ClipMemoryCleanup(records.append)
    inputs = [{"status": status} for status in ["ok", "error", "aborted", "ok", "ok"]]
    for record in inputs:
        cleanup(record)
    assert records == inputs
    collect.assert_called_once_with()


def test_gc_releases_cyclic_buffer_owner_before_trim(monkeypatch):
    class Owner:
        def __init__(self):
            self.buffer = bytearray(1024)
            self.cycle = self

    trim = Mock()
    monkeypatch.setattr(
        clip_memory.ctypes, "CDLL", lambda _: SimpleNamespace(malloc_trim=trim)
    )
    cleanup = clip_memory.ClipMemoryCleanup(lambda _: None)
    assert trim.argtypes == [ctypes.c_size_t]
    assert trim.restype is ctypes.c_int
    enabled = gc.isenabled()
    gc.disable()
    try:
        owner = Owner()
        ref = weakref.ref(owner)
        del owner
        for _ in range(4):
            cleanup({})
        assert ref() is not None
        trim.side_effect = lambda _: (
            pytest.fail("GC must run before trim") if ref() else None
        )
        cleanup({})
        assert ref() is None
        assert trim.call_count == 5
        trim.assert_called_with(0)
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("mode", ["serial", "thr"])
@pytest.mark.parametrize("count", [0, 4, 11])
def test_scheduler_cleanup_cadence_includes_failures(
    tmp_path, monkeypatch, mode, count
):
    pytest.importorskip("cv2")
    from inference.pipeline import pipeline_three_stage as ts
    from inference.tests.pipeline.test_three_stage_outputs import _request, _stages

    events = []
    caller = threading.get_ident()

    def trim(pad):
        assert pad == 0
        assert threading.get_ident() == caller
        events.append("trim")

    monkeypatch.setattr(
        clip_memory.ctypes,
        "CDLL",
        lambda _: SimpleNamespace(malloc_trim=Mock(side_effect=trim)),
    )
    monkeypatch.setattr(clip_memory.gc, "collect", lambda: events.append("gc"))
    prepare, head, soma = _stages(writer=lambda *_: {"left": 1, "right": 0})
    prepare_run, head_run, soma_finish = prepare.run, head.run, soma.finish

    def run_prepare(request):
        if request.index == 2:
            clip = ts.PreparedClip(request)
            clip.fail("prepare", ValueError("prepare failed"))
            return clip
        return prepare_run(request)

    def run_head(clip, emit):
        if clip.request.index == 4:
            raise ValueError("head failed on GC boundary")
        return head_run(clip, emit)

    def finish(clip):
        if clip.request.index == 7:
            raise ValueError("export failed")
        return soma_finish(clip)

    monkeypatch.setattr(prepare, "run", run_prepare)
    monkeypatch.setattr(head, "run", run_head)
    monkeypatch.setattr(soma, "finish", finish)
    records = []

    def on_record(record):
        assert threading.get_ident() == caller
        events.append(("record", record["i"]))
        records.append(record)

    requests = [_request(tmp_path, i, 2) for i in range(count)]
    if mode == "serial":
        ts.run_serial(prepare, head, soma, requests, on_record)
    else:
        runner = ts.ThreadedThreeStage(prepare, head, soma, poll_s=0.01)
        runner.run(requests, on_record)
        assert runner.fatal is None
    expected = []
    for i in range(count):
        if (i + 1) % 5 == 0:
            expected.append("gc")
        expected.extend(["trim", ("record", i)])
    assert events == expected
    assert [r["status"] for r in records] == [
        "error" if i in (2, 4, 7) else "ok" for i in range(count)
    ]
