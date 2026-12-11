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
    topics = {
        "orbbec_ego_metadata_colorleft/FrameMetadata",
        "orbbec_ego_metadata_colorright/FrameMetadata",
        "orbbec_ego_imu_accel/Imu",
        "orbbec_ego_imu_gyro/Imu",
        DEVICE_STATE_TOPIC,
    }
    topic_counts = _topic_counts(path, topics)
    # One tracker per stream; each records under orbbec_ego_<kind>_<stream>.
    frame_trackers = {
        name: OrbbecEgoFrameMetadataTracker(f"ego/{name}")
        for name in ("ColorLeft", "ColorRight")
    }
    imu_trackers = {
        name: OrbbecEgoImuTracker(f"ego/{name}")
        for name in ("Accel", "Gyro")
        if f"orbbec_ego_imu_{name.lower()}/Imu" in topic_counts
    }
    state_tracker = OrbbecEgoDeviceStateTracker("ego/DeviceState")
    trackers = [
        *(
            (tracker, f"orbbec_ego_metadata_{name.lower()}")
            for name, tracker in frame_trackers.items()
        ),
        *(
            (tracker, f"orbbec_ego_imu_{name.lower()}")
            for name, tracker in imu_trackers.items()
        ),
    ]
    counts = dict.fromkeys((*frame_trackers, *imu_trackers), 0)
    diagnostics = DEVICE_STATE_TOPIC in topic_counts
    if diagnostics:
        trackers.append((state_tracker, "orbbec_ego_device"))
        counts["DeviceState"] = 0
    # ReplaySession has no EOF accessor; payload-less records also return None.
    updates = max(topic_counts.values(), default=0)
    if max_updates:
        updates = min(updates, max_updates)

    with ReplaySession.run(McapReplayConfig(str(path), trackers)) as session:
        for name, tracker in frame_trackers.items():
            calibration = tracker.get_metadata(session)
            if calibration is None:
                raise ValueError(
                    f"Missing camera calibration for {name}: "
                    f"orbbec_ego_metadata_{name.lower()}/orbbec_ego_camera_metadata"
                )
            eye = (
                calibration.color_left
                if name == "ColorLeft"
                else calibration.color_right
            )
            if eye is None:
                print(f"{name} calibration: intrinsics unavailable")
            else:
                print(
                    f"{name} calibration: {eye.width}x{eye.height} fx={eye.fx} fy={eye.fy} source={eye.source.name}"
                )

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
                    detail = f"imu_temperature_c={event.imu_temperature_c} properties={len(event.readings)}"
                else:
                    raise ValueError("Unsupported EGO diagnostic event")
                print(
                    f"DeviceState: event={state.event_type} epoch={state.capture_epoch} device_uid={state.device_uid} {detail}"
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

    try:
        counts = replay(args.mcap, args.max_updates)
    except ValueError as error:
        logger.error("%s", error)
        return 1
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
