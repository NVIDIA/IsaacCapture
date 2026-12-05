# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The minimal deployment-station-YAML startup slice, wired through the real app's lifespan:
a configured station seeds the label/instruction/output-root through the existing config/context
mechanisms, and a configured-but-invalid file blocks recording without crashing backend startup or
capture preview. Uses TestClient(app) so the real lifespan runs, exactly like
test_preview_routes.py; no real CaptureServer is started since none of this needs an actual
capture connection.

``meta.operator_name`` seeds the committed context's operator too, but ONLY as a wire
``default_operator`` prefill hint (see recording_command.py's ``snapshot()``): ``start_episode``
always replaces the committed operator with the browser command's own (required) operator before a
take can start, so this seeded value never itself admits or attributes a take -- see app.py's own
comment at the ``initial_context`` construction site. Whether the frontend may even use that hint
to prefill the entry field's draft is a separate wire flag, ``auto_fill_operator_name`` (off
unless ``meta.auto_fill_operator_name: true`` is set) -- never a signal to auto-commit either way.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from egocap_web import app as app_module
from egocap_web.recording_command import RecordingContext, handle_recording_command, parse_recording_command
from egocap_web.recording_session import RecordingSessionCoordinator, TaskContext
from egocap_web.station_config import DEFAULT_VIDEO_ENCODER
from recording_service import FieldSpec, NumericSourceSpec, ServiceConfig

NUMERIC = NumericSourceSpec("s", (FieldSpec("v", "float64"),))
ALWAYS_READY = lambda: (True, None)  # noqa: E731
TEST_CONTROL_TOKEN = "<test-token>"


def _write_station_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "station.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_configured_station_seeds_label_instruction_and_output_root(monkeypatch, tmp_path):
    output_dir = tmp_path / "recordings"
    path = _write_station_yaml(
        tmp_path,
        f"""
meta:
  egocap_station_name: Test Station
  task_description: Pour water.
  operator_name: Alex
recording:
  data_dir: {output_dir}
""",
    )
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    with TestClient(app_module.app) as client:
        context = client.app.state.recording_context.coordinator.snapshot().context
        assert context.task_text == "Pour water."
        assert context.operator == "Alex"
        # The wire prefill hint a fresh browser tab actually receives.
        assert client.app.state.recording_context.snapshot()["default_operator"] == "Alex"
        # Off by default: this station's YAML doesn't set auto_fill_operator_name.
        assert client.app.state.recording_context.snapshot()["auto_fill_operator_name"] is False
        assert client.app.state.monitor._config.station_label == "Test Station"
        # The SAME root the recordings-browsing UI would read (via app.state), not a separately
        # recomputed value -- this is the YAML's recording.data_dir.
        assert client.app.state.recording_output_root == output_dir


def test_configured_station_can_opt_in_to_auto_filling_the_operator_name(monkeypatch, tmp_path):
    path = _write_station_yaml(
        tmp_path,
        """
meta:
  egocap_station_name: Test Station
  operator_name: Alex
  auto_fill_operator_name: true
""",
    )
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    with TestClient(app_module.app) as client:
        assert client.app.state.recording_context.snapshot()["auto_fill_operator_name"] is True


def _spy_recording_config_factory(monkeypatch) -> dict:
    seen: dict = {}
    real = app_module._recording_config_factory

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(app_module, "_recording_config_factory", spy)
    return seen


def test_configured_station_encoder_and_options_reach_the_recording_config_factory(monkeypatch, tmp_path):
    path = _write_station_yaml(
        tmp_path,
        """
meta:
  egocap_station_name: Test Station
recording:
  video_encoder: ffmpeg_h264_nvenc
  video_encoder_options:
    crf: 20
""",
    )
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    seen = _spy_recording_config_factory(monkeypatch)
    with TestClient(app_module.app):
        pass
    assert seen["video_encoder"] == "ffmpeg_h264_nvenc"
    assert seen["video_encoder_options"] == {"crf": 20}


def test_no_station_file_passes_the_default_encoder_to_the_recording_config_factory(monkeypatch):
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    seen = _spy_recording_config_factory(monkeypatch)
    with TestClient(app_module.app):
        pass
    assert seen["video_encoder"] == DEFAULT_VIDEO_ENCODER
    assert seen["video_encoder_options"] is None


def test_invalid_station_config_blocks_recording_but_not_capture_preview(monkeypatch, tmp_path):
    path = _write_station_yaml(tmp_path, "meta: [unbalanced\n")  # malformed YAML
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    with TestClient(app_module.app) as client:
        ready, reason = client.app.state.recording_context.coordinator._readiness_check()
        assert ready is False
        assert reason is not None
        # The real failure detail (the tmp_path file's own path) never reaches this reason.
        assert str(path) not in reason

        # An unrelated route is completely unaffected -- capture preview stays up.
        assert client.get("/api/capture-status").status_code == 200


def test_an_invalid_qc_file_blocks_recording_but_not_capture_preview(monkeypatch, tmp_path):
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    site = tmp_path / "site_checks.yaml"
    site.write_text("guardrails:\n  camera_min_fps_ratio: 2.0\n", encoding="utf-8")
    monkeypatch.setenv("EGOCAP_QC_CONFIG", str(site))
    with TestClient(app_module.app) as client:
        ready, reason = client.app.state.recording_context.coordinator._readiness_check()
        assert (ready, reason) == (False, "quality-check configuration is invalid; see backend logs")
        assert client.app.state.recording_context.snapshot()["not_ready_reason"] == reason
        assert str(tmp_path) not in reason
        assert client.app.state.settings.qc_policy is None and client.app.state.settings.qc_error == reason
        # The preview has nothing to do with the thresholds and stays up.
        assert client.get("/api/capture-status").status_code == 200


def test_a_bad_data_check_key_in_the_station_file_blocks_recording_as_a_station_error(monkeypatch, tmp_path):
    path = _write_station_yaml(tmp_path, "data_check:\n  guardrails:\n    freeze_seconds: never\n")
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    with TestClient(app_module.app) as client:
        ready, reason = client.app.state.recording_context.coordinator._readiness_check()
        assert (ready, reason) == (False, "station configuration is invalid; see backend logs")
        assert client.get("/api/capture-status").status_code == 200


def test_the_stations_data_check_section_reaches_the_recording_config_factory_as_its_policy(monkeypatch, tmp_path):
    path = _write_station_yaml(
        tmp_path,
        "data_check:\n  guardrails:\n    camera_min_fps_ratio: 0.8\n    quarantine: false\n",
    )
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    monkeypatch.delenv("EGOCAP_QC_CONFIG", raising=False)
    seen = _spy_recording_config_factory(monkeypatch)
    with TestClient(app_module.app) as client:
        assert client.app.state.settings.qc_policy is seen["qc_policy"]
    policy = seen["qc_policy"]
    assert (policy.camera_min_fps_ratio, policy.quarantine, policy.freeze_seconds) == (0.8, False, 1.0)
    assert policy.source.defaults_file == "data_check_config.yaml"


def test_no_station_file_judges_takes_by_the_shipped_defaults(monkeypatch):
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    monkeypatch.delenv("EGOCAP_QC_CONFIG", raising=False)
    seen = _spy_recording_config_factory(monkeypatch)
    with TestClient(app_module.app):
        pass
    assert seen["qc_policy"].quarantine is True and seen["qc_policy"].source.station_overrides == ()


def test_the_aligner_is_told_the_cameras_only_when_a_session_opens_for_recording(monkeypatch, tmp_path):
    path = _write_station_yaml(
        tmp_path, f"recording:\n  data_dir: {tmp_path / 'out'}\nalignment:\n  index_source: head_human_camera\n"
    )
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    told = []
    real = app_module._recording_config_factory

    def spy(*args, **kwargs):
        told.append(args[3])
        return real(*args, **kwargs)

    monkeypatch.setattr(app_module, "_recording_config_factory", spy)
    with TestClient(app_module.app):
        pass
    # One factory records and tells the aligner which cameras the session has; the other only looks at what
    # earlier sessions left pending, and must not tell it anything.
    assert len(told) == 2 and told[0] is not None and told[1] is None


def test_only_the_factory_that_opens_sessions_writes_the_files_a_corrected_runs_sessions_carry(monkeypatch):
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    asked = []
    real = app_module._recording_config_factory

    def spy(*args, **kwargs):
        asked.append((kwargs["session_files"], kwargs["opens_sessions"]))
        return real(*args, **kwargs)

    monkeypatch.setattr(app_module, "_recording_config_factory", spy)
    with TestClient(app_module.app) as client:
        files = client.app.state.calibration._session_files
    # Both are given the run's files, so both name them. The one that only looks at what earlier sessions left
    # is built every few seconds, during a take too, and must not look for them: a copy found missing then
    # would hold recording in the middle of that take.
    assert asked == [(files, True), (files, False)]


def test_a_take_an_earlier_run_left_pending_is_listed_once_the_backend_has_started(monkeypatch, tmp_path):
    import asyncio
    import time

    from tests.backend.qc_takes import make_coordinator, offer, take_frames

    root = tmp_path / "out"

    async def leave_one_pending() -> str:
        coordinator = make_coordinator(root)
        coordinator.set_task("pour water")
        episode = await coordinator.start_episode("alex")
        offer(coordinator, take_frames(seconds=0.5))
        coordinator.on_capture_lost("capture is not running")
        for _ in range(500):
            if coordinator.pending_takes() and coordinator.snapshot().active_operation is None:
                break
            await asyncio.sleep(0.01)
        await coordinator.close()
        return episode.episode_id

    episode_id = asyncio.run(leave_one_pending())
    # The same station as the one that recorded the take: another station's sessions are not this one's to list.
    path = _write_station_yaml(
        tmp_path, f"meta:\n  egocap_station_name: Bench A\nrecording:\n  data_dir: {root}\n"
    )
    monkeypatch.setenv("EGOCAP_STATION_CONFIG", str(path))
    with TestClient(app_module.app) as client:
        context = client.app.state.recording_context
        deadline = time.monotonic() + 10.0
        while not context.snapshot()["pending_takes"] and time.monotonic() < deadline:
            time.sleep(0.05)
        (pending,) = context.snapshot()["pending_takes"]
        assert (pending["episode_id"], pending["current"], pending["phase"]) == (episode_id, False, "WRITING")
        assert (
            pending["reason"] == "A capture source stopped while the take was recording: capture is not running."
        )


def test_unconfigured_station_preserves_existing_development_default(monkeypatch):
    monkeypatch.delenv("EGOCAP_STATION_CONFIG", raising=False)
    with TestClient(app_module.app) as client:
        context = client.app.state.recording_context.coordinator.snapshot().context
        assert context.task_text == ""
        assert context.operator == ""
        assert client.app.state.recording_context.snapshot()["default_operator"] is None
        assert client.app.state.recording_context.snapshot()["auto_fill_operator_name"] is False
        ready, reason = client.app.state.recording_context.coordinator._readiness_check()
        assert ready is False  # no capture connected -- unrelated to station config
        assert reason != "station configuration is invalid; see backend logs"


async def test_a_committed_operator_in_context_still_requires_the_browsers_own_operator_token():
    """Whatever operator value is already committed in TaskContext (seeded or otherwise), the
    existing attribution/authorization gate in RecordingContext.apply() is untouched -- a command
    with no operator_token is still rejected, exactly as it is without a station configured."""

    def factory() -> ServiceConfig:
        return ServiceConfig(
            output_root=Path("/tmp/does-not-matter"), numeric_sources=(NUMERIC,), video_sources=()
        )

    coordinator = RecordingSessionCoordinator(
        factory,
        queue_capacity=8,
        readiness_check=ALWAYS_READY,
        initial_context=TaskContext(task_text="Pour water.", operator="Alex"),
    )
    context = RecordingContext(coordinator=coordinator, control_token=TEST_CONTROL_TOKEN)
    reply = await handle_recording_command(
        parse_recording_command(
            {
                "request_id": "r1",
                "action": "set_task",
                "payload": {"batch_id": context.batch_id, "task": "Something else"},
                "operator_token": None,
                "control_token": TEST_CONTROL_TOKEN,
            }
        ),
        context,
    )
    assert reply["outcome"] == "rejected"
    assert "operator" in reply["reason"].lower()
    # Unaffected by the rejection -- the seeded context is still what a real command would use.
    assert coordinator.snapshot().context.task_text == "Pour water."
    assert coordinator.snapshot().context.operator == "Alex"
