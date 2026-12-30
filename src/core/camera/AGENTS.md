<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agent notes — `camera`

Follow [root preflight](../../../AGENTS.md), [core](../AGENTS.md) and local
rules. Read [Terms](README.md#terms) and linked task sections first.
Streams pool image slots. Groups publish frame sets. Leases hold slots.
Windows count unread and held sets.

## The library

Gate library and tests on `CMAKE_SYSTEM_NAME STREQUAL "Linux"`.

## Reading cameras

Read [Reading cameras](README.md#reading-cameras), including Python for bindings.

- Expose only `types.hpp` types in `camera_reader.hpp`. Hide sockets, pools and
  messages in the implementation. Views never copy or convert.
- Share state so frame sets outlive readers. Release must never throw or block,
  even from another thread or after plugin loss.
- Before mapping, check handshake version, requested group, `problem_with` and
  one pool per stream. Check events against the group before exposing views.
- `NEWEST` requests each set in `next`. Never drain the queue.
- `next` throws `CameraWindowExhausted` immediately only when the
  caller already holds the window's full capacity of frame sets.
- Bindings retain the frame set in every image view or array base. Check for
  retained leases at scope exit. Never back arrays with releasable memoryviews.
  Release the interpreter lock for waits and reject concurrent readers for
  `next` and any other unlocked wait.
- Associate IMU samples by published count from the reader's previous frame
  set to this one. Send the count only. Never match by time.
- With endpoint or instance, use only that plugin, full timeout, error if
  absent. Otherwise try all `default_endpoint_paths()` serially with a short
  fixed timeout. Skip refused connections silently. Skip any failure to
  describe publications, naming endpoint and reason in `open` errors and
  omitting it in `list`. Duplicate groups fail. No cache, index, retry,
  thread or discovery options.

## Publishing cameras

For this library and all `src/plugins/camera_*`, read the full
[Publishing cameras](README.md#publishing-cameras) section.
For new plugins follow [Writing a camera plugin](README.md#writing-a-camera-plugin).

- One plugin per vendor or SDK, one `Backend`, at most one external camera SDK.
  Confine SDK types to plugin `core/`. No SDK linkage in readers.
  No dynamic backend loading. Each SDK plugin gets its own default-off
  `BUILD_PLUGIN_CAMERA_<NAME>`. In `main` call only `run_camera_plugin`
  for shared arguments, config, endpoint and exits.
- Validate the entire shared config including foreign entries (id, `backend`,
  name/value settings). Open and list only matching cameras, except to report
  configured names when none match. Use `OptionReader` and `finish()`.
- Throw for invalid configuration as written. Call `Backend::open` once per
  batch, sharing SDK state. Return one entry per camera. Each source serves
  one camera and one group.
  For absence or device-dependent failures return promptly without a source,
  with a reason and no logging. The plugin retries missing cameras every two
  seconds and logs once per reason change.
- Catch thread errors and log stopped delivery. For recoverable loss set
  `lost()` and end the thread. Report shared SDK loss together.
  `CameraHost::release_lost()` stops sources, reclaims their slots, restarts
  groups on departure and frees sources. Never keep lost SDK objects or
  reconnect in a backend. Readers stay connected. Reopen the same device
  even if auto-selected, retaining description and lenses. Rejoin with
  `add_camera()` without restarting again.
- If `acquire` fails for lack of slots, abandon the whole set without waiting.
  Advance every image's `device_frame_id` per capture including drops.
  Publish pixels only. Readers encode. No codec, encoded stream or encoder
  control in the backend or protocol.
- Keep `FrameOutput` to both publisher slot acquisition paths, slot-free
  callback and restart. Pass reserve through `CameraSource::backend_reserve()`.
  Extend with a concrete pool and backend only.
- Publish intrinsics for the actual scaled, cropped or rectified image
  (`NONE` for rectified). Use OpenCV coefficient order and zero-pad to
  4, 5, 8, 12 or 14 (fisheye 4). Add unsupported lens models as distinct
  `DistortionModel` values with their cameras.
- Keep unknown intrinsics, pose and IMU empty (`std::optional`), without
  placeholders or validity flags. Keep `shutter` and `capture_moment`
  `UNKNOWN` absent SDK or sensor data sheet evidence.
- Both parsers remove `calibration` before backend options. No backend lens
  options or files. `run_camera_plugin` reads once at startup.
  `CameraHost::add_camera` applies overrides. Reject size mismatches without
  rescaling. Fail startup on initial errors. Log and leave out a mismatched
  late camera.
- Convert IMU to sensor-frame m/s² and rad/s. Use host monotonic `time_ns`
  and sensor `device_time_ns`.
- Expose `memory=gpu` and `on_gpu()`. GPU addresses are per plane, if present.
  Plugins choose memory. Only pool creation and mapping inspect `MemoryKind`.
  Wait for all writes before `publish()`, including device completion of
  host-to-CUDA copies (`copy_to_cuda`).
- For dmabuf, use board layout (`describe_dmabuf_stream()`) and give the SDK
  `slot_dmabuf()` for direct fill. Reject `acquire()`. Never copy. For SDK-owned
  buffers describe one by descriptor and provide descriptor copies once via
  `own_dmabufs()` at library slot count. Keep buffers for plugin lifetime,
  reusing on reconnect. Queue only via slot-free callback including initial
  free slots. Readers can still hold others.
- Block SIGINT/SIGTERM before spawning threads and wait in the plugin loop.
  Keep `StopSignalForwarding` for preexisting SDK threads to the first plugin.
  Never stop in a signal handler. Print usage and argument refusal together
  on one channel. Log all else via `isaaccapture::Logger` under
  `isaaccapture.camera.<Name>`.

## Slots, windows and leases

Read [Slots, windows and leases](README.md#slots-windows-and-leases).

- Keep types and publisher standard-library only, free of memory management
  for slots, sockets, platform headers and logging. Model one concept per
  field/type, layouts per plane, counters per group. Add formats, memory
  kinds and flags only with users.
- One group lock at a time. Registry lock for lookup only. Run
  `SlotFreeCallback` outside the lock.
- Validate descriptions centrally in `problem_with` on both sides. Use
  subtraction and division for foreign sizes to avoid overflow.
- For `NEWEST`, lease only on `request_newest` or a following release.
  Keep ready, held and done distinct. Disconnect does not prove work finished.
  Immediate reclamation for host/CUDA depends on surviving read-only mappings.
  Reassess for pools with writes or shorter lifetimes.

## Shared memory and the socket

Read [Shared memory and the socket](README.md#shared-memory-and-the-socket).

- Pass file descriptors over the existing Unix socket. Extend via pools only.
  Derive layouts from slot count and size. For dmabuf transmit allocator
  planes, buffer size and block heights. Reject invented layouts. Never send
  board structures. `NvBufSurfaceDestroy` closes the imported descriptor once.
- Seal host pools before export. Map host and CUDA read-only. Unsealable
  dmabuf descriptors are for board reads only. Only `ROWS` exposes CUDA
  planes. `BLOCKS` provides only the descriptor and `cuda_plane()` throws.
- Load drivers lazily, never link them. Keep CUDA headers and calls (including
  EGL planes) in `cuda_pool.cpp`, Jetson libraries in `dmabuf_pool.cpp`.
  Without toolkit or board headers keep interfaces with explanatory failures.
  Use the primary context, UUID across processes and reader-local
  `ImageView::cuda_device_index`.
- IMU ring has one writer. Write sample then advance count. Copy then recheck
  count and discard overwritten data. Keep every word atomic and both fences
  in `imu_ring.cpp`. No plain memcpy, interprocess lock, message or wakeup.
- One endpoint per plugin. Unlink sockets only under path lock, never other
  files. `default_endpoint_paths()` lists directory entries including stale
  sockets without connecting, probing, caching or reconstructing instances.

## The protocol

Before changing [the schema](../schema/fbs/camera_protocol.fbs), read
[schema guidance](../schema/AGENTS.md), [schema README](../schema/README.md)
and [The protocol](README.md#the-protocol). Preserve cross-release operation.

- Local IPC only. Never reuse the envelope for networking or recording,
  or wrap it in `Record` or `DeviceDataTimestamp`. One purpose per connection.
  Never add a message for data that fits in the handshake.
  Keep `CameraAcquire` per newest request.
- Mark informational messages `skippable`, never required operations.
  Version-gate required operations and new attachments. Send the ring only from
  `IMU_PROTOCOL_VERSION`, per-slot descriptors from `DMABUF_PROTOCOL_VERSION`.
  Never send unexpected descriptors.
- Number union members, flag bits and enums explicitly and permanently. Pin
  with `static_assert` and tests. Match schema and `types.hpp` enum values.
  Teach the decoder before sending. Mark unknown group kinds `unsupported`
  without losing sibling groups.
- Only `codec.cpp` and tests include generated FlatBuffers headers. Verify
  untrusted input, bound counts before filling arrays and require typed bodies.
  Leave semantics to `problem_with`. Reject oversized encodes without truncation.
  Keep frame encoding allocation-free.
- Add hand-built peer messages for old/new rules alongside golden checks.

## The endpoint

Read [The endpoint](README.md#the-endpoint), including What runs where.

- Reserve the path in construction. Only `start()` calls `listen()`, before
  the service thread. Reject bad readers independently.
- `subscribe` reserves silently. Send handshake answer and descriptors first,
  then `activate`. Always tear down via `drop()`. Unsubscribe before destroying
  the connection to exclude in-flight sends.
- Under the group lock, `EventSink::send_event` is noexcept. Encode and send
  inline without another lock, blocking, queue, thread hop, publisher reentry
  or per-frame log. Return statuses for full queues and closed peers.

## Tests

Read [Tests](README.md#tests) and [test guidance](../../../tests/AGENTS.md).

- Default to device-free `unit`, use `integration` for a second process.
  CUDA cases use `gpu` and start with
  `if (!cuda_unavailable().empty()) SKIP(cuda_unavailable());`
  ASan needs `ASAN_OPTIONS=protect_shadow_gap=0` or CUDA skips.
- In a separate process, repeatedly read and verify published CUDA frames. Run
  `ctest -L gpu --repeat until-fail:20 -j 4`. x64 GPU CI runs away from
  the build tree. Resolve peers via `test_executable` beside the binary.
  Never use CuPy kernels in Python camera tests. CI has only the driver.
- Tag dmabuf cases `gpu` and `dmabuf_pool`. Skip via `dmabuf_unavailable()`
  off Jetson. CI lacks board headers. Before pushing dmabuf changes run
  `camera_tests "[dmabuf_pool]"` twenty times on the board.
- Run the suite on one CPU (`taskset -c 0`) before pushing. Request after a
  named frame and wait for effects (`Served::wait_until_sent`) before counting.
  Stop and join helpers on failure too via `std::jthread` or guards.
- For discovery/defaults isolate and restore `XDG_RUNTIME_DIR` and for config
  `XDG_CONFIG_HOME` in short temp paths. Use `EndpointDirectory`,
  `UserDirectories` or Python's `endpoint_directory`.
- Start in-process plugin threads with stop signals blocked and target that
  thread only (`PluginRun`). Python uses `start_plugin` to stop and wait before
  socket cleanup even on failure. Stop manager plugins in `finally`.
