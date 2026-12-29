<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# MCAP recording and replay with `TeleopSession`

For installation, live preview and the recording and replay commands, see
[MCAP Recording & Replay](https://nvidia.github.io/IsaacCapture/main/references/mcap_record_replay.html#runnable-example).

## `SessionMode`

```python
class SessionMode(Enum):
    LIVE = "live"
    REPLAY = "replay"
```

Determines whether `TeleopSession` creates a live OpenXR session or replays
from an MCAP file.

## `McapRecordingConfig`

```python
McapRecordingConfig(filename, tracker_names=None)
```

- **filename** — Path to the output MCAP file.
- **tracker_names** — See [Tracker names](#tracker-names).

Pass an `McapRecordingConfig` in the `mcap_config` field while keeping the
default `SessionMode.LIVE`.  `TeleopSession` automatically discovers
trackers from the pipeline, so you only need to provide the output filename.

```python
from isaaccapture.teleop_session_manager import TeleopSession, TeleopSessionConfig
from isaaccapture.deviceio import McapRecordingConfig

config = TeleopSessionConfig(
    app_name="MyApp",
    pipeline=pipeline,
    mcap_config=McapRecordingConfig("recording.mcap"),
)

with TeleopSession(config) as session:
    while True:
        result = session.step() # The tracker state is recorded to the MCAP file
```

This holds for the default `RetargetingExecutionMode.SYNC`. With `PIPELINED`, a
newer request can replace one that has not started, so some calls to
`session.step()` record nothing.

When the context manager exits, the MCAP file is finalized and closed.

## `McapReplayConfig`

```python
McapReplayConfig(filename, tracker_names=None)
```

- **filename** — Path to an existing MCAP file to replay.
- **tracker_names** — See [Tracker names](#tracker-names).

Set `mode=SessionMode.REPLAY` and pass an `McapReplayConfig`.  No OpenXR
session or headset connection is created — data is read directly from the MCAP
file.

```python
from isaaccapture.teleop_session_manager import (
    TeleopSession,
    TeleopSessionConfig,
    SessionMode,
)
from isaaccapture.deviceio import McapReplayConfig

config = TeleopSessionConfig(
    app_name="MyApp",
    pipeline=pipeline,
    mode=SessionMode.REPLAY,
    mcap_config=McapReplayConfig("recording.mcap"),
)

with TeleopSession(config) as session:
    while True:
        result = session.step()
        action = result["action"]
        # Process replayed action ...
```

`mcap_config` is **required** when `mode` is `SessionMode.REPLAY`.
Omitting it raises `ValueError`.

## Tracker names

`TeleopSession` always auto-discovers trackers from the pipeline's DeviceIO
sources and uses each source's `name` as the MCAP channel name.  For
example, a pipeline with `HeadSource(name="head")` and
`HandsSource(name="hands")` produces channels `"head"` and `"hands"`.

For both recording and replay, `tracker_names` is an optional list of
`(tracker, channel_name)` pairs. When empty, `TeleopSession` auto-populates it
from discovered sources. Explicit pairs are **appended** after the
auto-discovered sources. Use them to record additional trackers that are
not part of the pipeline.

When recording, also pass each additional tracker in
`TeleopSessionConfig.trackers`. `DeviceIOSession` rejects a recording
configuration that names a tracker the session does not have.

```python
import isaaccapture.deviceio as deviceio
from isaaccapture.deviceio import McapRecordingConfig
from isaaccapture.teleop_session_manager import TeleopSessionConfig

extra_tracker = deviceio.HandTracker()

mcap_config = McapRecordingConfig(
    "recording.mcap",
    [(extra_tracker, "extra_hands")],
)

config = TeleopSessionConfig(
    app_name="MyApp",
    pipeline=pipeline,
    trackers=[extra_tracker],
    mcap_config=mcap_config,
)

# Final tracker list will be:
#   [(head_source.tracker, "head"), (hands_source.tracker, "hands"),
#    (extra_tracker, "extra_hands")]
```

To replay the extra tracker, pass the same pair to `McapReplayConfig`.

```python
McapReplayConfig(
    "recording.mcap",
    [(extra_tracker, "extra_hands")],
)
```
