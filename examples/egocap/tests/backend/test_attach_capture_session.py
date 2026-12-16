# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``RecordingSessionCoordinator._attach_capture_session``: metadata never stops a take being saved."""

import logging

from egocap_web.recording_session import RecordingSessionCoordinator

attach = RecordingSessionCoordinator._attach_capture_session


class FakeService:
    def __init__(self, failures=()):
        self.calls = []
        self._failures = list(failures)

    def set_episode_capture_session(self, episode_id, facts):
        self.calls.append((episode_id, facts))
        if self._failures:
            raise self._failures.pop(0)


def test_facts_and_pipeline_are_merged_into_one_call():
    service = FakeService()
    attach(service, "e1", {"a": 1}, {"ingress": {}})
    assert service.calls == [("e1", {"a": 1, "pipeline": {"ingress": {}}})]


def test_falls_back_to_pipeline_alone_when_the_merged_facts_cannot_be_written(caplog):
    service = FakeService([TypeError("not serializable")])
    with caplog.at_level(logging.ERROR):
        attach(service, "e1", {"a": object()}, {"ingress": {}})
    assert [c[1] for c in service.calls] == [
        {"a": service.calls[0][1]["a"], "pipeline": {"ingress": {}}},
        {"pipeline": {"ingress": {}}},
    ]
    assert "could not be recorded" in caplog.text


def test_both_attempts_failing_logs_and_returns(caplog):
    service = FakeService([TypeError("x"), ValueError("y")])
    with caplog.at_level(logging.ERROR):
        attach(service, "e1", {"a": 1}, {"p": 1})
    assert len(service.calls) == 2
    assert caplog.text.count("could not be recorded") == 2


def test_nothing_to_attach_makes_no_call():
    service = FakeService()
    attach(service, "e1", None, None)
    attach(service, "e1", {}, None)
    assert service.calls == []


def test_facts_without_pipeline_pass_facts_only():
    service = FakeService()
    attach(service, "e1", {"a": 1}, None)
    assert service.calls == [("e1", {"a": 1})]


def test_pipeline_without_facts_passes_pipeline_only():
    service = FakeService()
    attach(service, "e1", None, {"p": 1})
    assert service.calls == [("e1", {"pipeline": {"p": 1}})]


def test_facts_only_failure_has_no_fallback_and_does_not_raise():
    service = FakeService([TypeError("x")])
    attach(service, "e1", {"a": 1}, None)
    assert len(service.calls) == 1


def test_any_other_exception_is_logged_and_swallowed(caplog):
    service = FakeService([RuntimeError("boom")])
    with caplog.at_level(logging.ERROR):
        attach(service, "e1", {"a": 1}, None)
    assert len(service.calls) == 1
    assert "could not be recorded" in caplog.text


def test_a_non_serialization_failure_still_falls_back_to_the_pipeline_alone():
    service = FakeService([RuntimeError("boom")])
    attach(service, "e1", {"a": 1}, {"p": 1})
    assert [c[1] for c in service.calls] == [{"a": 1, "pipeline": {"p": 1}}, {"pipeline": {"p": 1}}]
