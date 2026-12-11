# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from mcap.writer import CompressionType, IndexType, Writer

from isaaccapture_examples.orbbec_ego import replay
from isaaccapture.schema import (
    OrbbecEgoRecoveryEvent,
    OrbbecEgoRecoveryStage,
    OrbbecEgoDiagnosticEvent,
)

TOPICS = {
    "orbbec_ego_metadata_colorleft/FrameMetadata",
    "orbbec_ego_metadata_colorright/FrameMetadata",
    "orbbec_ego_imu_accel/Imu",
    "orbbec_ego_imu_gyro/Imu",
    "orbbec_ego_device/DeviceState",
}


def write_recording(path, summary, topics=TOPICS):
    with path.open("wb") as stream:
        writer = Writer(
            stream,
            compression=CompressionType.NONE,
            use_chunking=False,
            index_types=IndexType.NONE,
            repeat_schemas=summary,
            repeat_channels=summary,
            use_statistics=summary,
            use_summary_offsets=summary,
        )
        writer.start()
        for topic in topics | {"orbbec_ego_metadata_colorleft/FrameMetadata_tracked"}:
            channel = writer.register_channel(topic, "test", 0)
            for sequence in range(1, 4 if topic in topics else 10):
                writer.add_message(channel, sequence, b"sample", sequence)
        writer.finish()


class Replay:
    def __init__(self):
        self.updates = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def update(self):
        self.updates += 1


class Tracker:
    def __init__(self, *_):
        pass

    def get_metadata(self, session):
        return SimpleNamespace(color_left=None, color_right=None)

    def get_data(self, session):
        if session.updates == 2:
            return None
        return SimpleNamespace(
            capture_epoch=1,
            sequence_number=session.updates,
            width=1600,
            height=1300,
            fps=30,
            pixel_format="H264",
            encoded_bytes=100,
            sample_rate_hz=48000,
            samples=[1],
            device_uid="ego",
            event_type=OrbbecEgoDiagnosticEvent.RecoveryEvent,
            event=OrbbecEgoRecoveryEvent(
                OrbbecEgoRecoveryStage.Recovered, "recovered", 1
            ),
        )


def mock_trackers(monkeypatch):
    for name in (
        "OrbbecEgoFrameMetadataTracker",
        "OrbbecEgoImuTracker",
        "OrbbecEgoDeviceStateTracker",
    ):
        monkeypatch.setattr(replay, name, Tracker)
    session = Replay()
    monkeypatch.setattr(replay, "ReplaySession", SimpleNamespace(run=lambda _: session))
    monkeypatch.setattr(replay, "McapReplayConfig", lambda *_: None)
    return session


@pytest.mark.parametrize("summary", [True, False])
def test_gap_does_not_end_replay_and_tracked_topics_do_not_extend_it(
    tmp_path, monkeypatch, capsys, summary
):
    recording = tmp_path / "gap.mcap"
    write_recording(recording, summary)
    session = mock_trackers(monkeypatch)
    counts = replay.replay(recording, 0)
    assert session.updates == 3
    assert session.closed
    assert set(counts.values()) == {2}
    assert "ColorLeft: epoch=1 seq=3" in capsys.readouterr().out


def test_explicit_update_limit_includes_gaps(tmp_path, monkeypatch):
    recording = tmp_path / "gap.mcap"
    write_recording(recording, True)
    session = mock_trackers(monkeypatch)
    counts = replay.replay(recording, 2)
    assert session.updates == 2
    assert set(counts.values()) == {1}


def test_missing_camera_metadata_names_the_channel(tmp_path, monkeypatch):
    recording = tmp_path / "missing_calibration.mcap"
    write_recording(recording, True)
    session = mock_trackers(monkeypatch)
    monkeypatch.setattr(Tracker, "get_metadata", lambda self, session: None)
    with pytest.raises(
        ValueError, match="orbbec_ego_metadata_colorleft/orbbec_ego_camera_metadata"
    ):
        replay.replay(recording, 0)
    assert session.closed
    assert session.updates == 0


@pytest.mark.parametrize("summary", [True, False])
def test_host_recording_without_device_state_replays_without_diagnostics(
    tmp_path, monkeypatch, summary
):
    path = tmp_path / "sensors.mcap"
    write_recording(path, summary, TOPICS - {replay.DEVICE_STATE_TOPIC})
    mock_trackers(monkeypatch)
    counts = replay.replay(path, 0)
    assert "DeviceState" not in counts
    assert len(counts) == 4
    assert set(counts.values()) == {2}


def test_recording_without_imu_replays_stereo(tmp_path, monkeypatch):
    path = tmp_path / "stereo.mcap"
    write_recording(
        path, True, {topic for topic in TOPICS if not topic.endswith("/Imu")}
    )
    mock_trackers(monkeypatch)
    assert replay.replay(path, 0) == {
        "ColorLeft": 2,
        "ColorRight": 2,
        "DeviceState": 2,
    }


@pytest.mark.parametrize("summary", ["full", "none", "statistics-only"])
@pytest.mark.parametrize("chunked", [True, False])
def test_empty_device_state_channel_still_requires_diagnostic_records(
    tmp_path, monkeypatch, summary, chunked
):
    path = tmp_path / "missing_diagnostics.mcap"
    with path.open("wb") as stream:
        writer = Writer(
            stream,
            compression=CompressionType.NONE,
            use_chunking=chunked,
            index_types=IndexType.NONE,
            repeat_schemas=summary == "full",
            repeat_channels=summary == "full",
            use_statistics=summary != "none",
            use_summary_offsets=summary != "none",
        )
        writer.start()
        writer.register_channel(replay.DEVICE_STATE_TOPIC, "test", 0)
        other_channel = writer.register_channel("other/ignored", "test", 0)
        writer.add_message(other_channel, 1, b"sample", 1)
        writer.finish()
    mock_trackers(monkeypatch)
    assert replay.replay(path, 0)["DeviceState"] == 0
