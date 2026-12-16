# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The app's wiring of recordable LiveKit streams: the recorder's token and the recording config."""

from __future__ import annotations

import dataclasses
import time
from types import SimpleNamespace

import numpy as np
import pytest

from capture_server import protocol as p
from capture_server.livekit_receiver import RECEIVER_FRAMES_PER_STREAM
from egocap.recording.capture_qc_policy import CaptureQcPolicy, resolve_policy
from egocap_web import app as app_module
from egocap_web.recording_adapter import MANUS_GLOVE_EARLIER_SPECS, PICO_CONTROLLER_SPEC, RecordingIngress
from recording_service import ConfigurationError, PixelFormat, RecordingService, VideoSample
from recording_service import recording_service as service_module


def _stream(stream_id: int, basis, width=6) -> p.LiveKitCameraStream:
    return p.LiveKitCameraStream(
        stream_id=stream_id,
        name=f"cam{stream_id}",
        url="wss://lk",
        room="r",
        publisher="o",
        track=f"t{stream_id}",
        timestamp_basis=basis,
        width=width,
        height=4,
        fps=30.0,
    )


def _monitor(streams):
    return SimpleNamespace(native=SimpleNamespace(started=SimpleNamespace(streams=streams)))


def test_config_factory_declares_and_requires_each_recordable_livekit_stream(tmp_path):
    capture = p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US
    monitor = _monitor(
        [
            _stream(16, capture),
            _stream(17, p.LiveKitTimestampBasis.PUBLISHER_PROCESSING_UNIX_US),
            _stream(18, capture, width=None),
        ]
    )
    config = app_module._recording_config_factory(monitor, None, tmp_path)()
    assert [(v.name, v.width, v.height, v.fps, v.intrinsics) for v in config.video_sources] == [
        ("cam16", 6, 4, 30.0, False)
    ]
    assert "cam16" in config.qc.required_sources


def test_config_factory_reports_recorded_and_sensor_captured_names_each_time_it_builds(tmp_path):
    capture = p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US
    ready = p.LiveKitTimestampBasis.PUBLISHER_MONOTONIC_US
    monitor = _monitor([_stream(16, capture), _stream(17, ready)])
    reported = []
    factory = app_module._recording_config_factory(monitor, None, tmp_path, lambda *names: reported.append(names))
    factory()
    factory()
    assert reported == [(frozenset({"cam16", "cam17"}), frozenset({"cam16"}))] * 2


def test_config_factory_reports_no_names_when_nothing_is_recordable(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    reported = []
    app_module._recording_config_factory(monitor, None, tmp_path, lambda *names: reported.append(names))()
    assert reported == [(frozenset(), frozenset())]


def test_config_factory_without_a_started_session_has_no_livekit_sources(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    assert app_module._recording_config_factory(monitor, None, tmp_path)().video_sources == ()


def test_config_factory_does_not_carry_a_latency(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    assert app_module._recording_config_factory(monitor, None, tmp_path)().latency is None


@pytest.mark.parametrize("sensors", [False, True])
@pytest.mark.parametrize("opens_sessions", [False, True])
def test_config_factory_sensor_declaration_matches_rows_and_keeps_joint_validity(
    tmp_path, sensors, opens_sessions
):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    config = app_module._recording_config_factory(
        monitor, None, tmp_path, manus_sensors=sensors, opens_sessions=opens_sessions
    )()
    glove = next(source for source in config.numeric_sources if source.name == "manus_glove")
    fields = {field.name for field in glove.fields}

    assert {"left_hand_joint_valid", "right_hand_joint_valid"} <= fields
    assert ("left_sensor_pose" in fields) is sensors
    assert ("right_sensor_count" in fields) is sensors
    assert ("left_sensor_position" in fields) is sensors
    assert ("right_sensor_orientation" in fields) is sensors


@pytest.mark.parametrize("opens_sessions", [False, True])
def test_config_factory_names_the_glove_layouts_takes_were_left_waiting_with(tmp_path, opens_sessions):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))

    def build(sensors):
        return app_module._recording_config_factory(
            monitor, None, tmp_path, manus_sensors=sensors, opens_sessions=opens_sessions
        )()

    with_gloves, without = build(True), build(False)
    assert without.earlier_numeric_sources == (), "a station without the plugin records what it did"
    assert with_gloves.earlier_numeric_sources == tuple(
        (PICO_CONTROLLER_SPEC, spec) for spec in MANUS_GLOVE_EARLIER_SPECS
    )
    # What a backend that did not ask for the sensors recorded is the first of them, digest for digest.
    as_before = dataclasses.replace(with_gloves, numeric_sources=with_gloves.earlier_numeric_sources[0])
    assert service_module._layout_digest(as_before) == service_module._layout_digest(without)
    assert service_module._digest(as_before) == service_module._digest(without)


#: The layout digest takes were recorded with under each earlier glove layout. Constants, not computed from the
#: specs: a take left waiting on disk carries exactly these, whatever the specs become.
EARLIER_LAYOUT_DIGESTS = (
    "9616daffeefeb9cc6d472c3814d362bc42ae9ce56541e668ba3b361e258dc74e",
    "17eb40f347a036e6a81ef918e9ca75d3d6e99e1921f323f9f86bac2e2c457df8",
)


def test_each_earlier_glove_layout_still_has_the_digest_its_takes_were_recorded_with(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    config = app_module._recording_config_factory(monitor, None, tmp_path, manus_sensors=True)()
    digests = tuple(
        service_module._layout_digest(dataclasses.replace(config, numeric_sources=earlier))
        for earlier in config.earlier_numeric_sources
    )
    assert digests == EARLIER_LAYOUT_DIGESTS
    assert service_module._layout_digest(config) not in EARLIER_LAYOUT_DIGESTS


def test_recorder_token_is_signed_when_the_key_pair_is_set(monkeypatch):
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    assert app_module._recorder_livekit_token("room").count(".") == 2


@pytest.mark.parametrize("missing", ["LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"])
def test_recorder_token_names_the_missing_variables(monkeypatch, missing):
    monkeypatch.setenv("LIVEKIT_API_KEY", "key")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "secret")
    monkeypatch.delenv(missing)
    with pytest.raises(RuntimeError, match="LIVEKIT_API_KEY and LIVEKIT_API_SECRET"):
        app_module._recorder_livekit_token("room")


# --- recording readiness -------------------------------------------------------


def _ready_monitor(streams):
    now = time.monotonic()
    return SimpleNamespace(
        tracking_descriptor=object(),
        native=SimpleNamespace(status=SimpleNamespace(running=True), started=SimpleNamespace(streams=streams)),
        preview=SimpleNamespace(tracking=lambda: SimpleNamespace(received_monotonic=now)),
    )


@pytest.fixture
def accepted_tracking(monkeypatch):
    monkeypatch.setattr(app_module, "validate_tracking_descriptor", lambda descriptor: None)


def test_readiness_accepts_recordable_livekit_streams(accepted_tracking):
    capture = p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US
    check = app_module._recording_readiness_check(_ready_monitor([_stream(16, capture)]), None)
    assert check() == (True, None)


def test_readiness_without_any_stream_says_no_camera(accepted_tracking):
    assert app_module._recording_readiness_check(_ready_monitor([]), None)() == (False, "no camera selected")


def test_readiness_names_a_stream_whose_timestamps_are_not_monotonic(accepted_tracking):
    streams = [
        _stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US),
        _stream(17, p.LiveKitTimestampBasis.PUBLISHER_PROCESSING_UNIX_US),
    ]
    check = app_module._recording_readiness_check(_ready_monitor(streams), None)
    assert check() == (
        False,
        "LiveKit stream 'cam17': its timestamps are not on the publisher's monotonic clock, "
        "so it cannot be recorded",
    )


def test_readiness_names_a_stream_without_geometry(accepted_tracking):
    stream = _stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US, width=None)
    check = app_module._recording_readiness_check(_ready_monitor([stream]), None)
    assert check() == (False, "LiveKit stream 'cam16': width, height and fps must be configured to record it")


# --- memory budget with full-size decoded frames -------------------------------

FULL_WIDTH, FULL_HEIGHT = 2560, 1984


def _full_size_streams(count):
    capture = p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US
    return [_full(16 + i, capture) for i in range(count)]


def _full(stream_id, basis):
    return p.LiveKitCameraStream(
        stream_id=stream_id,
        name=f"cam{stream_id}",
        url="wss://lk",
        room="r",
        publisher="o",
        track=f"t{stream_id}",
        timestamp_basis=basis,
        width=FULL_WIDTH,
        height=FULL_HEIGHT,
        fps=30.0,
    )


def test_full_size_livekit_frames_fit_ordinary_back_pressure_in_the_ingress():
    started = SimpleNamespace(streams=_full_size_streams(2))
    frame_bytes = FULL_WIDTH * FULL_HEIGHT * 3
    ingress = RecordingIngress(
        queue_capacity=4096,
        queue_bytes=app_module._ingress_queue_bytes(started),
        submit=lambda sample: None,
    )
    image = np.zeros((FULL_HEIGHT, FULL_WIDTH, 3), dtype=np.uint8)
    sample = VideoSample(
        source="cam16", image=image, pixel_format=PixelFormat.RGB8, capture_time=1.0, receive_time=1.0
    )
    # About 200 ms of a stalled consumer at 30 fps on two streams.
    assert all(ingress.offer(sample) for _ in range(12))
    assert ingress.failure is None
    assert app_module._ingress_queue_bytes(started) >= 12 * frame_bytes


def test_config_factory_with_two_full_size_streams_fits_its_total_budget(tmp_path):
    started = SimpleNamespace(streams=_full_size_streams(2))
    monitor = SimpleNamespace(native=SimpleNamespace(started=started))
    config = app_module._recording_config_factory(monitor, None, tmp_path)()
    frame_bytes = FULL_WIDTH * FULL_HEIGHT * 3
    total = (
        app_module._RECORDING_QUEUE_MEMORY_BUDGET_BYTES
        + app_module._livekit_ingress_bytes(started)
        + app_module._livekit_receiver_bytes(started)
    )
    held = (
        app_module._ingress_queue_bytes(started)
        + app_module._livekit_receiver_bytes(started)
        + frame_bytes
        + (config.queue_capacity + 2) * frame_bytes
    )
    assert config.queue_capacity >= 1
    assert held <= total


def test_owned_bytes_of_two_full_size_streams_never_exceed_the_allowances(tmp_path):
    started = SimpleNamespace(streams=_full_size_streams(2))
    monitor = SimpleNamespace(native=SimpleNamespace(started=started))
    config = app_module._recording_config_factory(monitor, None, tmp_path)()
    frame_bytes = FULL_WIDTH * FULL_HEIGHT * 3
    owned = (
        app_module._ingress_queue_bytes(started)
        + app_module._livekit_receiver_bytes(started)
        + frame_bytes
        + 2 * frame_bytes
        + config.queue_capacity * frame_bytes
    )
    allowed = (
        app_module._RECORDING_QUEUE_MEMORY_BUDGET_BYTES
        + app_module._livekit_ingress_bytes(started)
        + app_module._livekit_receiver_bytes(started)
    )
    assert owned <= allowed
    # The capacity is the largest that fits: one more decoded frame would exceed the allowance.
    assert owned + frame_bytes > allowed


def test_receiver_queues_are_part_of_the_livekit_budget():
    started = SimpleNamespace(streams=_full_size_streams(2))
    frame_bytes = FULL_WIDTH * FULL_HEIGHT * 3
    assert app_module._livekit_receiver_bytes(started) == 2 * frame_bytes * RECEIVER_FRAMES_PER_STREAM


def test_without_livekit_streams_the_ingress_budget_is_the_tracking_allowance():
    assert app_module._ingress_queue_bytes(None) == app_module._INGRESS_QUEUE_BYTES


def test_config_factory_without_livekit_streams_still_sizes_a_queue(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=SimpleNamespace(streams=[])))
    config = app_module._recording_config_factory(monitor, None, tmp_path)()
    assert config.queue_capacity >= 1


def test_live_item_bytes_follow_the_largest_livekit_frame(tmp_path):
    small = _stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US)
    sizes = {}
    for label, streams in (("small", [small]), ("full", _full_size_streams(1))):
        monitor = SimpleNamespace(native=SimpleNamespace(started=SimpleNamespace(streams=streams)))
        sizes[label] = app_module._recording_config_factory(monitor, None, tmp_path)().queue_capacity
    # The larger frame is charged to the budget, so fewer of them fit in the decoded queue.
    assert sizes["full"] < sizes["small"]


# --- recording needs CaptureServer on this machine -----------------------------


def test_readiness_refuses_livekit_recording_when_capture_server_is_remote(accepted_tracking):
    capture = p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US
    check = app_module._recording_readiness_check(
        _ready_monitor([_stream(16, capture)]), None, "ws://10.0.0.5:8082"
    )
    ready, reason = check()
    assert not ready and "CaptureServer on this machine" in reason


def test_readiness_accepts_livekit_recording_with_a_loopback_capture_server(accepted_tracking):
    capture = p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US
    check = app_module._recording_readiness_check(
        _ready_monitor([_stream(16, capture)]), None, "ws://127.0.0.1:8082"
    )
    assert check() == (True, None)


def test_config_factory_numeric_sources_carry_their_frame_types(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    config = app_module._recording_config_factory(monitor, None, tmp_path)()
    assert {s.name: s.frame_type for s in config.numeric_sources} == {
        "pico_controller": "PicoTrackingFrame",
        "manus_glove": "ManusFrame",
    }


def test_config_factory_writes_every_camera_with_the_default_encoder_unless_told_otherwise(tmp_path):
    monitor = _monitor([_stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US)])
    config = app_module._recording_config_factory(monitor, None, tmp_path)()
    assert [(v.name, v.encoder, v.encoder_options) for v in config.video_sources] == [
        ("cam16", "ffmpeg_h264", None),
    ]


def test_config_factory_passes_the_station_encoder_to_livekit_streams(tmp_path):
    monitor = _monitor([_stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US)])
    config = app_module._recording_config_factory(
        monitor, None, tmp_path, video_encoder="ffmpeg_h264_nvenc", video_encoder_options={"crf": 12}
    )()
    assert [(v.name, v.encoder, v.encoder_options) for v in config.video_sources] == [
        ("cam16", "ffmpeg_h264_nvenc", {"crf": 12}),
    ]


def test_config_factory_declares_capture_qc_fps_for_each_recordable_livekit_stream(tmp_path):
    stream = _stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US)
    config = app_module._recording_config_factory(
        _monitor([stream]), None, tmp_path, video_encoder="ffmpeg_h264_nvenc", video_encoder_options={"crf": 12}
    )()
    assert config.qc.capture.camera_expected_fps == ((stream.name, None),)
    assert [(v.name, v.encoder, v.encoder_options) for v in config.video_sources] == [
        (stream.name, "ffmpeg_h264_nvenc", {"crf": 12})
    ]


POSES = (("pico_controller", "head_pose"), ("pico_controller", "left_pose"), ("pico_controller", "right_pose"))
GLOVES = (("manus_glove", "left_hand_pose"), ("manus_glove", "right_hand_pose"))


@pytest.mark.parametrize("started", [None, SimpleNamespace(streams=[])])
def test_config_factory_judges_only_the_pose_streams_without_any_livekit_stream(tmp_path, started):
    monitor = SimpleNamespace(native=SimpleNamespace(started=started))
    config = app_module._recording_config_factory(monitor, None, tmp_path)()
    capture = config.qc.capture
    assert capture is not None and capture.camera_expected_fps == ()
    assert capture.camera_expected_size == ()
    assert capture.pose_streams == POSES and capture.tracking_gap_sources == ("pico_controller",)
    assert capture.duration_limits_s == (1.0, 600.0)
    assert config.qc.required_sources == ("pico_controller",)


def test_config_factory_judges_a_livekit_camera_by_its_own_rate_and_size(tmp_path):
    stream = _stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US)
    monitor = SimpleNamespace(native=SimpleNamespace(started=_monitor([stream]).native.started))
    config = app_module._recording_config_factory(monitor, None, tmp_path)()
    capture = config.qc.capture
    assert capture.camera_expected_fps == (("cam16", None),)
    assert capture.camera_expected_size == (("cam16", None),)
    assert capture.pose_streams == POSES
    assert config.qc.required_sources == ("pico_controller", "cam16")


def test_config_factory_with_no_camera_at_all_still_judges_the_pose_streams(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    capture = app_module._recording_config_factory(monitor, None, tmp_path)().qc.capture
    assert capture.camera_expected_fps == () and capture.pose_streams == POSES


def test_config_factory_quarantines_by_default_and_follows_the_station_switch(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    assert app_module._recording_config_factory(monitor, None, tmp_path)().quarantine is True
    kept = resolve_policy({}, {"guardrails": {"quarantine": False}})
    assert app_module._recording_config_factory(monitor, None, tmp_path, qc_policy=kept)().quarantine is False


def test_config_factory_requires_and_judges_the_gloves_only_where_the_station_expects_them(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    expected = resolve_policy({}, {"guardrails": {"gloves_expected": True}})
    config = app_module._recording_config_factory(monitor, None, tmp_path, qc_policy=expected)()
    assert config.qc.required_sources == ("pico_controller", "manus_glove")
    assert config.qc.capture.pose_streams == POSES + GLOVES
    assert config.qc.capture.tracking_gap_sources == ("pico_controller", "manus_glove")
    default = app_module._recording_config_factory(monitor, None, tmp_path)()
    assert "manus_glove" not in default.qc.required_sources
    assert not set(GLOVES) & set(default.qc.capture.pose_streams)


def test_config_factory_takes_its_thresholds_and_camera_rates_from_the_policy(tmp_path):
    stream = _stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US)
    monitor = SimpleNamespace(native=SimpleNamespace(started=_monitor([stream]).native.started))
    policy = resolve_policy(
        {"guardrails": {"freeze_seconds": 3.0}},
        {"guardrails": {"camera_min_fps_ratio": 0.5, "camera_expected_fps": {"cam16": 30}}},
        defaults_file="site.yaml",
        defaults_sha256="digest",
    )
    capture = app_module._recording_config_factory(monitor, None, tmp_path, qc_policy=policy)().qc.capture
    assert (capture.freeze_seconds, capture.camera_min_fps_ratio) == (3.0, 0.5)
    assert capture.camera_expected_fps == (("cam16", 30.0),)
    assert (capture.source.defaults_file, capture.source.defaults_sha256) == ("site.yaml", "digest")


def test_config_factory_runs_no_capture_check_when_the_policy_switches_them_off(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    off = resolve_policy({"guardrails": {"enabled": False}})
    config = app_module._recording_config_factory(monitor, None, tmp_path, qc_policy=off)()
    assert config.qc.capture is None and config.qc.required_sources == ("pico_controller",)


def test_config_factory_builds_nothing_while_the_policy_could_not_be_read(tmp_path):
    monitor = SimpleNamespace(native=SimpleNamespace(started=None))
    factory = app_module._recording_config_factory(monitor, None, tmp_path, qc_policy=None)
    with pytest.raises(ConfigurationError, match="quality-check configuration is invalid"):
        factory()


def test_the_built_configuration_is_one_the_recording_service_accepts(tmp_path):
    stream = _stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US, width=8)
    monitor = SimpleNamespace(native=SimpleNamespace(started=_monitor([stream]).native.started))
    for policy in (CaptureQcPolicy(), resolve_policy({}, {"guardrails": {"gloves_expected": True}})):
        config = app_module._recording_config_factory(monitor, None, tmp_path, qc_policy=policy)()
        RecordingService(config)._validate_config()


# --- the capture-QC policy at startup ------------------------------------------


def test_the_policy_is_the_shipped_defaults_file_when_nothing_else_is_configured(monkeypatch):
    monkeypatch.delenv("EGOCAP_QC_CONFIG", raising=False)
    policy, error = app_module._load_qc_policy(None)
    assert error is None and policy.source.defaults_file == "data_check_config.yaml"
    assert policy.quarantine is True and policy.camera_min_fps_ratio == 0.86


def test_a_site_file_and_the_station_section_are_merged_into_the_policy(monkeypatch, tmp_path):
    site = tmp_path / "site_checks.yaml"
    site.write_text("guardrails:\n  freeze_seconds: 2.0\n  camera_min_fps_ratio: 0.9\n")
    monkeypatch.setenv("EGOCAP_QC_CONFIG", str(site))
    station = SimpleNamespace(data_check={"guardrails": {"camera_min_fps_ratio": 0.8}})
    policy, error = app_module._load_qc_policy(station)
    assert error is None and (policy.freeze_seconds, policy.camera_min_fps_ratio) == (2.0, 0.8)
    assert policy.source.defaults_file == "site_checks.yaml"


@pytest.mark.parametrize("content", ["guardrails:\n  freeze_seconds: -1\n", "guardrails: [unclosed\n", None])
def test_a_bad_qc_file_yields_no_policy_and_a_public_reason_without_its_path(
    monkeypatch, tmp_path, content, caplog
):
    site = tmp_path / "site_checks.yaml"
    if content is not None:
        site.write_text(content)
    monkeypatch.setenv("EGOCAP_QC_CONFIG", str(site))
    policy, error = app_module._load_qc_policy(None)
    assert policy is None and error == "quality-check configuration is invalid; see backend logs"
    assert str(tmp_path) not in error
    assert "new recording is blocked" in caplog.text


def test_a_bad_qc_configuration_blocks_recording_by_its_public_reason(accepted_tracking):
    stream = _stream(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US)
    monitor = _ready_monitor([stream])
    assert app_module._recording_readiness_check(monitor, None, None)() == (True, None)
    blocked = app_module._recording_readiness_check(monitor, None, None, app_module.QC_CONFIG_INVALID)()
    assert blocked == (False, "quality-check configuration is invalid; see backend logs")
    # A bad station file is the earlier step and is reported first.
    both = app_module._recording_readiness_check(
        monitor, "station is invalid", None, app_module.QC_CONFIG_INVALID
    )()
    assert both == (False, "station is invalid")


def test_the_ingress_has_room_for_what_each_stream_sends_while_a_take_s_files_are_opened():
    # A take begins at the press and holds each stream's decoded frames until it can write them.
    stream = _full(16, p.LiveKitTimestampBasis.SENSOR_CAPTURE_MONOTONIC_US)
    sixty = SimpleNamespace(streams=(dataclasses.replace(stream, fps=60.0),))
    slow = SimpleNamespace(streams=(dataclasses.replace(stream, fps=5.0),))
    frame_bytes = FULL_WIDTH * FULL_HEIGHT * 3
    assert app_module._LIVEKIT_START_HOLD_SECONDS == 0.5
    assert app_module._livekit_ingress_bytes(sixty) == 30 * frame_bytes
    # A slow stream keeps the few frames a consumer that stalls a moment needs.
    assert app_module._livekit_ingress_bytes(slow) == app_module._LIVEKIT_INGRESS_FRAMES_PER_STREAM * frame_bytes


def test_readiness_is_capture_s_reason_first_and_then_the_video_room_s():
    problem: list[str | None] = [None]
    capture: list[tuple[bool, str | None]] = [(True, None)]
    check = app_module._held_while_video_not_ready(lambda: problem[0], lambda: capture[0])
    assert check() == (True, None)
    problem[0] = "video not ready: reconnecting to the video room"
    assert check() == (False, "video not ready: reconnecting to the video room")
    # Capture that does not run is the earlier fact: the room is joined only for a session that runs.
    capture[0] = (False, "capture is not running")
    assert check() == (False, "capture is not running")
