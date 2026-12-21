# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the backend asks of the recorder for the camera timing summary: the basis of each LiveKit stream, the
per-take provider, and the refusal of the option under the native writer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from capture_server import protocol as p
from egocap_web import app as app_module
from egocap_web import human1m_station as station
from egocap_web.livekit_recording import camera_time_basis
from egocap_web.operator_settings import CAMERA_TIMING_ENV, EPISODE_WRITER_ENV
from recording_service.human1m_fields import Human1MInputs
from tests.backend.test_human1m_station import _MANIFEST, _calibration_dir

SENSOR = p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US
READY = p.LiveKitTimestampBasis.PUBLISHER_MONOTONIC_US


def _stream(stream_id: int, name: str, basis) -> p.LiveKitCameraStream:
    return p.LiveKitCameraStream(
        stream_id=stream_id,
        name=name,
        url="wss://lk",
        room="r",
        publisher="o",
        track=f"t{stream_id}",
        timestamp_basis=basis,
    )


# -- the basis table --
def test_a_sensor_capture_stream_is_a_mapped_capture_time_and_a_frame_ready_stream_is_unavailable():
    table = camera_time_basis([_stream(1, "head", SENSOR), _stream(2, "wrist", READY)])
    assert table == {"head": ("mapped_capture", None), "wrist": ("unavailable", "frame_ready_time")}


def test_no_streams_give_an_empty_table():
    assert camera_time_basis([]) == {}


def test_every_basis_the_table_emits_is_one_the_format_accepts():
    acq = pytest.importorskip("data_quality_toolkit.human1m.acquisition")
    for kind, reason in camera_time_basis([_stream(1, "a", SENSOR), _stream(2, "b", READY)]).values():
        assert kind in acq.BASES
        assert (reason is None) == (kind != acq.UNAVAILABLE)


def test_a_basis_the_recorder_cannot_save_is_not_labelled_a_capture_time():
    # Only the two recordable bases are listed; anything else falls to the unavailable side, never to capture.
    other = SimpleNamespace(name="x", timestamp_basis="something_else")
    assert camera_time_basis([other]) == {"x": ("unavailable", "frame_ready_time")}


# -- the station's provider --
def test_station_inputs_leave_the_summary_off_without_a_provider(tmp_path):
    _calibration_dir(tmp_path)
    inputs = station.station_inputs(lambda: tmp_path, lambda: "cam0")(_MANIFEST)
    assert isinstance(inputs, Human1MInputs) and inputs.camera_time_basis is None


def test_station_inputs_ask_for_the_summary_with_the_providers_table(tmp_path):
    _calibration_dir(tmp_path)
    table = {"cam0": ("mapped_capture", None)}
    inputs = station.station_inputs(lambda: tmp_path, lambda: "cam0", camera_time_basis=lambda: table)(_MANIFEST)
    assert inputs.camera_time_basis == table


def test_a_provider_that_returns_none_leaves_the_summary_off(tmp_path):
    _calibration_dir(tmp_path)
    inputs = station.station_inputs(lambda: tmp_path, lambda: "cam0", camera_time_basis=lambda: None)(_MANIFEST)
    assert inputs.camera_time_basis is None


def test_an_empty_table_still_asks_for_the_summary(tmp_path):
    _calibration_dir(tmp_path)
    inputs = station.station_inputs(lambda: tmp_path, lambda: "cam0", camera_time_basis=dict)(_MANIFEST)
    assert inputs.camera_time_basis == {}


def test_the_provider_is_read_again_for_every_take(tmp_path):
    _calibration_dir(tmp_path)
    tables = iter([{"cam0": ("mapped_capture", None)}, {"cam0": ("unavailable", "frame_ready_time")}])
    provide = station.station_inputs(lambda: tmp_path, lambda: "cam0", camera_time_basis=lambda: next(tables))
    assert provide(_MANIFEST).camera_time_basis["cam0"][0] == "mapped_capture"
    assert provide(_MANIFEST).camera_time_basis["cam0"][0] == "unavailable"


# -- the app's provider --
def _monitor(*streams):
    return SimpleNamespace(native=SimpleNamespace(started=SimpleNamespace(livekit_streams=list(streams))))


def test_the_zero_the_launcher_sets_gives_no_provider(monkeypatch):
    monkeypatch.setenv(CAMERA_TIMING_ENV, "0")
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    assert app_module._camera_time_basis_provider(_monitor()) is None


def test_the_app_asks_for_nothing_when_the_option_is_not_set(monkeypatch):
    monkeypatch.delenv(CAMERA_TIMING_ENV, raising=False)
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    assert app_module._camera_time_basis_provider(_monitor()) is None


@pytest.mark.parametrize("value", ["0", "", "true", "yes"])
def test_only_the_value_one_turns_the_option_on(monkeypatch, value):
    monkeypatch.setenv(CAMERA_TIMING_ENV, value)
    monkeypatch.setenv(EPISODE_WRITER_ENV, "egocap")
    assert app_module._camera_time_basis_provider(_monitor()) is None


@pytest.mark.parametrize("writer", [None, "egocap"])
def test_the_option_under_the_native_writer_is_a_configuration_error(monkeypatch, writer):
    monkeypatch.setenv(CAMERA_TIMING_ENV, "1")
    if writer is None:
        monkeypatch.delenv(EPISODE_WRITER_ENV, raising=False)
    else:
        monkeypatch.setenv(EPISODE_WRITER_ENV, writer)
    with pytest.raises(app_module.ConfigurationError, match=CAMERA_TIMING_ENV):
        app_module._camera_time_basis_provider(_monitor())


def test_the_app_provider_reads_the_streams_started_at_the_time_of_each_take(monkeypatch):
    monkeypatch.setenv(CAMERA_TIMING_ENV, "1")
    monkeypatch.setenv(EPISODE_WRITER_ENV, "human1m")
    seen = []
    monkeypatch.setattr(app_module, "recordable_livekit_streams", lambda started: seen.append(started) or [])
    monkeypatch.setattr(app_module, "camera_time_basis", lambda streams: {"n": ("mapped_capture", None)})
    monitor = _monitor()
    provider = app_module._camera_time_basis_provider(monitor)
    assert seen == []
    assert provider() == {"n": ("mapped_capture", None)}
    monitor.native.started = "later"
    provider()
    assert seen[1] == "later" and len(seen) == 2
