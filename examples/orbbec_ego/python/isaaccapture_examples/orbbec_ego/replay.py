# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay all structured EGO trackers from a recorded MCAP file.

Pass the MCAP file written by the host session.
"""

import argparse
import logging
from collections import Counter
from pathlib import Path

from isaaccapture.deviceio_session import McapReplayConfig, ReplaySession
from isaaccapture.deviceio_trackers import (
    OrbbecEgoFrameMetadataTracker,
    OrbbecEgoCalibrationTracker,
    OrbbecEgoDeviceStateTracker,
    OrbbecEgoImuTracker,
)
from isaaccapture.schema import (
    OrbbecEgoSdkReport,
    OrbbecEgoCaptureSummary,
    OrbbecEgoRecoveryEvent,
    OrbbecEgoDeviceSnapshot,
)
from mcap.reader import make_reader
from mcap.records import Channel, Message
from mcap.stream_reader import StreamReader

logger = logging.getLogger("isaaccapture.examples.orbbec_ego.replay")


DEVICE_STATE_TOPIC = "orbbec_ego_device/DeviceState"


def _topic_counts(path: Path, topics: set[str]) -> Counter[str]:
    with path.open("rb") as stream:
        summary = make_reader(stream).get_summary()
        counts: Counter[str] = Counter()
        if (
            summary is not None
            and (statistics := summary.statistics) is not None
            and statistics.channel_count == len(summary.channels)
            and statistics.channel_message_counts.keys() <= summary.channels.keys()
        ):
            for channel in summary.channels.values():
                if channel.topic in topics:
                    counts[channel.topic] = 0
            for channel_id, count in statistics.channel_message_counts.items():
                topic = summary.channels[channel_id].topic
                if topic in topics:
                    counts[topic] += count
            return counts

        # A channel can be declared without any messages.
        stream.seek(0)
        channel_topics: dict[int, str] = {}
        for record in StreamReader(stream).records:
            if isinstance(record, Channel) and record.topic in topics:
                channel_topics[record.id] = record.topic
                counts.setdefault(record.topic, 0)
            elif (
                isinstance(record, Message)
                and (topic := channel_topics.get(record.channel_id)) is not None
            ):
                counts[topic] += 1
        return counts


def replay(path: Path, max_updates: int) -> dict[str, int]:
    # One tracker per stream; each records under orbbec_ego_<kind>_<stream>.
    frame_trackers = {
        name: OrbbecEgoFrameMetadataTracker(f"ego/{name}")
        for name in ("ColorLeft", "ColorRight")
    }
    imu_trackers = {
        name: OrbbecEgoImuTracker(f"ego/{name}") for name in ("Accel", "Gyro")
    }
    calibration_tracker = OrbbecEgoCalibrationTracker("ego_calibration/Calibration")
    state_tracker = OrbbecEgoDeviceStateTracker("ego_device/DeviceState")
    trackers = [
        *(
            (tracker, f"orbbec_ego_metadata_{name.lower()}")
            for name, tracker in frame_trackers.items()
        ),
        *(
            (tracker, f"orbbec_ego_imu_{name.lower()}")
            for name, tracker in imu_trackers.items()
        ),
        (calibration_tracker, "orbbec_ego_calibration"),
    ]
    counts = {
        "ColorLeft": 0,
        "ColorRight": 0,
        "Accel": 0,
        "Gyro": 0,
        "Calibration": 0,
        "DeviceState": 0,
    }
    topics = {
        "orbbec_ego_metadata_colorleft/FrameMetadata",
        "orbbec_ego_metadata_colorright/FrameMetadata",
        "orbbec_ego_imu_accel/Imu",
        "orbbec_ego_imu_gyro/Imu",
        "orbbec_ego_calibration/Calibration",
        DEVICE_STATE_TOPIC,
    }
    topic_counts = _topic_counts(path, topics)
    diagnostics = DEVICE_STATE_TOPIC in topic_counts
    if diagnostics:
        trackers.append((state_tracker, "orbbec_ego_device"))
    else:
        del counts["DeviceState"]
    # ReplaySession has no EOF accessor; payload-less records also return None.
    updates = max(topic_counts.values(), default=0)
    if max_updates:
        updates = min(updates, max_updates)

    with ReplaySession.run(McapReplayConfig(str(path), trackers)) as session:
        for _ in range(updates):
            session.update()

            for name, tracker in frame_trackers.items():
                data = tracker.get_data(session)
                if data is not None:
                    counts[name] += 1
                    print(
                        f"{name}: epoch={data.capture_epoch} seq={data.sequence_number} "
                        f"profile={data.width}x{data.height}@{data.fps} "
                        f"format={data.pixel_format} bytes={data.encoded_bytes}"
                    )

            for name, tracker in imu_trackers.items():
                data = tracker.get_data(session)
                if data is not None:
                    counts[name] += 1
                    print(
                        f"{name}: epoch={data.capture_epoch} seq={data.sequence_number} "
                        f"rate_hz={data.sample_rate_hz} samples={len(data.samples)}"
                    )

            calibration = calibration_tracker.get_data(session)
            if calibration is not None:
                counts["Calibration"] += 1
                print(
                    f"Calibration: epoch={calibration.capture_epoch} "
                    f"device_uid={calibration.device_uid}"
                )

            state = state_tracker.get_data(session) if diagnostics else None
            if state is not None:
                counts["DeviceState"] += 1
                event = state.event
                if isinstance(event, OrbbecEgoSdkReport):
                    detail = f"seq={event.sequence_number} work_mode={event.work_mode} status_flags={event.status_flags} error_flags={event.error_flags} storage_free_bytes={event.storage_free_bytes}"
                elif isinstance(event, OrbbecEgoCaptureSummary):
                    detail = f"health={event.capture_health} queue={event.queue_peak}/{event.queue_capacity} dropped_events={event.dropped_events} dropped_video_frame_sets={event.dropped_video_frame_sets} final={event.is_final} reason={event.reason}"
                elif isinstance(event, OrbbecEgoRecoveryEvent):
                    detail = f"stage={event.stage} attempt={event.reconnect_attempt} reason={event.reason}"
                elif isinstance(event, OrbbecEgoDeviceSnapshot):
                    detail = f"imu_temperature_c={event.imu_temperature_c} properties={len(event.properties)}"
                else:
                    raise ValueError("Unsupported EGO diagnostic event")
                print(
                    f"DeviceState: event={state.event_type} epoch={state.capture_epoch} device_uid={state.device_uid} observed_at_ns={state.observed_at_ns} {detail}"
                )

    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mcap", type=Path, help="Path to an EGO metadata.mcap file")
    parser.add_argument(
        "--max-updates",
        type=int,
        default=0,
        help="Stop after this many replay updates; 0 reads to end of file",
    )
    args = parser.parse_args()
    if not args.mcap.is_file():
        parser.error(f"MCAP file does not exist: {args.mcap}")
    if args.max_updates < 0:
        parser.error("--max-updates must be non-negative")

    counts = replay(args.mcap, args.max_updates)
    print(
        "Replay counts: "
        + ", ".join(f"{name}={count}" for name, count in counts.items())
    )
    if not all(counts.values()):
        missing = ", ".join(name for name, count in counts.items() if count == 0)
        logger.error("Replay incomplete; no records for: %s", missing)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
