<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Remote sessions in C++

A remote session reads trackers on the workstation and makes their samples
available to a robot application on another machine. The workstation runs
`RemoteSessionHost`. The robot application uses `RemoteSessionClient` to
receive samples and `RemoteSession` to read them.

To try both ends on one Linux machine, run the loopback tests from the
repository root with a configured build directory and tests enabled.

```bash
cmake --build build --target remote_deviceio_session_tests mcap_tests
ctest --test-dir build -R '^(RemoteSession|TrackerSampleStream|McapTrackerViewers|merge_samples_records)' --output-on-failure --no-tests=error
```

The [session tests](../../../tests/cpp/core/remote_deviceio_session/test_remote_session_link.cpp)
connect a client to a host over TCP and WebSocket. The keyboard test presses a
key on the host and reads the corresponding key on the client. The headset
tests simulate a loss of tracking while the user holds a trigger.

## From a tracker to a sample

1. The robot application registers trackers with the same names the workstation
   uses when recording them. It opens a [remote link](../remote_link/README.md)
   and sends its request in `HELLO`.
2. The host accepts the connection and reads the request. After acknowledging
   it, the host starts a `DeviceIOSession` with the requested trackers and
   topics. `HELLO_ACK` acknowledges the request. `READY` indicates that the
   application can proceed. Samples can arrive before `READY`.
3. Each call to [tick()](cpp/inc/deviceio_session/remote_session_host.hpp)
   updates the trackers. The host sends the MCAP schemas and channels in
   `SETUP` before the first `SAMPLES` message that uses them. No recording
   file is needed. If a previous tick is still queued, the host merges the
   records so the newest reading of each channel survives.
4. The client maps the tick time to the robot machine's monotonic clock and
   feeds the [sample stream](../mcap/cpp/inc/mcap/sample_stream.hpp).
   [RemoteSession::update()](cpp/inc/deviceio_session/remote_session.hpp)
   publishes a snapshot for the replay trackers without waiting for the
   next tick.

## Missing input

Check the session and the individual tracker. A fresh tick can contain no
new reading. For example, a plugin can publish more slowly than the host
updates. Its last sample remains available until the collection disappears.
If the headset goes to sleep or a plugin stops providing data, the host sends
a record without data for each affected output that previously had a reading.

Calling `stop_session()` ends tracker updates but keeps the connection,
tick numbering and robot state. The last samples precede the next session's
channel declarations, even if the link was busy when the trackers stopped.
For a keyboard, a reading with no held keys means the keyboard is present.
A stopped keyboard reports no data.

At each update the robot checks both the mapped tick age and the time
since it received the tick. Before the first tick or when either exceeds
`max_tick_age_ns`, `is_fresh()` is false and the trackers report no data.
A clock offset error can make `tick_age_ns()` negative, but it cannot
extend the time allowed since receipt.

On link loss, check the client error and close the session. If you reuse
a sample stream reader for a new client, the reader keeps its subscriptions.
The next snapshot uses only the new connection's channel declarations and
samples. The new host can start at tick 1.
