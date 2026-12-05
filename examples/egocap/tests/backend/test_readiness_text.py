# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The sentences the readiness check writes are the only capture reasons that may be passed on."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from egocap_web import app as app_module
from egocap_web import readiness_text
from egocap_web.readiness_text import camera_stale, readiness_sentence


@pytest.mark.parametrize(
    "sentence",
    [
        readiness_text.TRACKING_NOT_ACCEPTED,
        readiness_text.CAPTURE_NOT_RUNNING,
        readiness_text.TRACKING_STALE,
        readiness_text.NO_CAMERA_SELECTED,
        readiness_text.TRACKING_UNSUPPORTED,
        camera_stale("head_human_camera"),
        camera_stale("cam-2.left"),
    ],
)
def test_every_sentence_the_backend_writes_is_recognised_with_or_without_what_follows_it(sentence):
    assert readiness_sentence(sentence) == sentence
    assert readiness_sentence(f"{sentence}; encoder release unconfirmed") == sentence
    assert readiness_sentence(f"{sentence}: field 'x' is missing") == sentence


@pytest.mark.parametrize(
    "text",
    [
        "",
        "ERROR",
        "X_LINK_ERROR device ABC123 disconnected",
        "ValueError: invalid literal for int() with base 10: 'abc'",
        " capture is not running",
        "Capture is not running",
        "camera head_human_camera is stale or has no sample yet",
        "camera 'head human' is stale or has no sample yet",
        "camera '../x' is stale or has no sample yet",
        "camera '" + "a" * 65 + "' is stale or has no sample yet",
        "camera 'head_human_camera' is stale",
        "the camera 'head_human_camera' is stale or has no sample yet",
    ],
)
def test_text_that_is_not_one_of_those_sentences_is_not_recognised(text):
    assert readiness_sentence(text) is None


def _monitor(*, descriptor=object(), running=True, tracking_age=0.0, cameras=(), camera_ages=None):
    """A capture monitor as the readiness check reads it, with every fact settable."""
    now = time.monotonic()
    camera_ages = camera_ages or {}
    preview = SimpleNamespace(
        tracking=lambda: None if tracking_age is None else SimpleNamespace(received_monotonic=now - tracking_age),
        camera=lambda name: (
            SimpleNamespace(received_monotonic=now - camera_ages[name]) if name in camera_ages else None
        ),
    )
    return SimpleNamespace(
        tracking_descriptor=descriptor,
        native=SimpleNamespace(status=SimpleNamespace(running=running), started=None),
        preview=preview,
        camera_descriptors=tuple(SimpleNamespace(name=name) for name in cameras),
    )


def test_the_readiness_check_answers_in_exactly_those_sentences(monkeypatch):
    monkeypatch.setattr(app_module, "validate_tracking_descriptor", lambda descriptor: None)

    def reason(**facts):
        ready, why = app_module._recording_readiness_check(_monitor(**facts))()
        assert not ready
        return why

    assert reason(descriptor=None) == "tracking source not yet accepted"
    assert reason(running=False) == "capture is not running"
    assert reason(tracking_age=None) == "tracking source is stale or has no sample yet"
    assert reason(tracking_age=60.0) == "tracking source is stale or has no sample yet"
    assert reason() == "no camera selected"
    assert reason(cameras=("head_human_camera",)) == "camera 'head_human_camera' is stale or has no sample yet"
    stale = reason(cameras=("head_human_camera",), camera_ages={"head_human_camera": 60.0})
    assert stale == "camera 'head_human_camera' is stale or has no sample yet"
    for why in (reason(descriptor=None), reason(running=False), reason(tracking_age=None), reason(), stale):
        assert readiness_sentence(why) == why
    ready = app_module._recording_readiness_check(
        _monitor(cameras=("head_human_camera",), camera_ages={"head_human_camera": 0.0})
    )()
    assert ready == (True, None)


def test_an_unsupported_descriptor_is_recognised_by_its_sentence_and_its_detail_is_not_part_of_it(monkeypatch):
    def refuse(descriptor):
        raise app_module.RecordingAdapterError("field 'head.position' has shape (4,)")

    monkeypatch.setattr(app_module, "validate_tracking_descriptor", refuse)
    ready, why = app_module._recording_readiness_check(_monitor())()
    assert (ready, why) == (
        False,
        "tracking descriptor unsupported for recording: field 'head.position' has shape (4,)",
    )
    assert readiness_sentence(why) == "tracking descriptor unsupported for recording"
