<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media transport

The media transport library is the boundary between an application's encoded video
or small binary messages and a network provider. Applications link
`media_transport::native` and load a provider library by absolute path. Only that
provider links its SDK. The loader currently requires Linux.

This guide explains how to implement a provider. The declarations in
[transport.hpp](cpp/inc/media_transport/transport.hpp) and
[messages.hpp](cpp/inc/media_transport/messages.hpp) are the authority for types,
ownership, threading and error behavior. Host/client installation and runnable
commands belong to the [Media Bridge example](../../../examples/media_bridge/README.md).

## What runs where

A camera plugin owns capture. An application reads it through CameraReader,
converts pixels if needed, and encodes them. A transport provider publishes the
encoded frames. On the receiving machine, the provider returns decoded frames to
the application's viewer or other consumer.

Unlike a camera plugin, this transport plugin is a shared library loaded **inside
the application process**. It has no camera endpoint, discovery loop or
`plugin.yaml` process launcher. Both ends need compatible provider protocols and
credentials; loading a library does not provision a server or establish trust.

The video boundary is explicitly configured H.264/HEVC Annex-B or AV1 low-overhead OBU input and owned host RGBA or CUDA
NV12 output, depending on provider capabilities and the requested receive mode.
If an SDK only delivers compressed video, its provider must supply the
decode/conversion needed for this output contract. Capture, sender-side encoding,
stereo matching, display and robot-control policy remain outside the provider.

## What a provider implements

| Interface | Responsibility |
| --- | --- |
| `Transport` | Create video publishers, video subscribers and message sessions from connection settings. |
| `Publisher` | Accept owned access units and expose keyframe/bitrate feedback for the application's encoder. |
| `Subscriber` | Expose the newest decoded frame without blocking, terminal state and local receive counters. |
| `MessageSession` | Send and receive bounded binary messages for the configured peer and topic. |
| `PluginApi` | Construct and destroy the provider through the versioned entry point. |

`Plugin` is the application's loader, not a base class for the provider. A session
is one API handle, not necessarily one SDK connection: multiple track handles may
need to share a connection or participant identity. Keep shared SDK state alive
until its last user finishes. Do not let closing one track disconnect its siblings.
The LiveKit provider shares video and message handles created by one `Plugin`
with identical URL/token settings. This lets an application answer clock requests
as its video publisher without opening a second connection with that identity.
Clock protocols and timestamp qualification remain application responsibilities.

Factories may block and throw. Applications call a session from one thread;
providers synchronize SDK callbacks and workers internally. Callbacks should feed
bounded storage, not call application capture or display code. Preserve terminal
errors so that polling callers see failures rather than waiting forever for frames.
There is no core reconnect loop or replay guarantee.

## Writing a transport plugin

1. **Create a provider target.** Put provider-specific code under
   `src/plugins/transport_<name>/cpp/`, with one `MODULE` library target in that
   leaf directory. Link `media_transport::native` and the SDK privately; do not
   expose SDK types in the core headers. Gate SDK lookup and building behind an
   opt-in option so an installation can build only its chosen transport.
2. **Map the connection.** Validate the endpoint and credential before opening
   SDK resources. Define how publisher identity, track names, message peers and
   topics map onto the provider's wire protocol. Provisioning/authentication is
   provider-specific; never log credentials. Keep server setup outside core.
3. **Implement video sessions.** Consume complete access units, propagate encoder
   feedback, and return owned images in the requested memory type. Handle late join/keyframe recovery and
   terminal disconnects explicitly. Bound asynchronous input and decoded output;
   a slow consumer must not create an ever-growing backlog. Document any blocking
   SDK submission in the provider's operational guidance.
4. **Implement messages.** Use `validate_payload()` for outgoing data and
   `MessageInbox` for bounded incoming FIFO/filtering where applicable. Check sizes
   before allocating from untrusted wire lengths. Reliable network delivery does
   not make a full application inbox lossless, nor does it acknowledge application
   processing. Preserve binary payloads, exact peer/topic matching and delivery mode.
5. **Export the entry point.** Build against the same headers, compiler, standard
   library and ABI settings as the application. The current entry point is shown
   below. A version match alone cannot establish toolchain compatibility.
6. **Validate before integrating a camera.** Test provider failures, messages and
   known encoded video first; then test real capture, multiple tracks and slow
   consumers. The checks below separate transport correctness from camera setup.

With `MyTransport` implementing `Transport`, the provider exports:

```cpp
#include <media_transport/transport.hpp>

namespace mt = isaaccapture::media_transport;

extern "C" const mt::PluginApi* isaac_media_transport_plugin_v5()
{
    static const mt::PluginApi api{
        mt::plugin_abi_version,
        []() -> mt::Transport* { return new MyTransport; },
        [](mt::Transport* provider) { delete provider; }
    };
    return &api;
}
```

The C symbol permits lookup; the objects crossing it are still C++. This is an
experimental same-toolchain ABI, not a stable binary extension API. The existing
LiveKit implementation under `src/plugins/transport_livekit/cpp/` demonstrates a
real provider. The [mock provider](../../../tests/cpp/core/media_transport/mock/plugin.cpp)
demonstrates loader/lifetime testing only; it is not a complete transport template.

## Ownership, recovery and timestamps

An encoded frame is owned by value. If an SDK retains its bytes after submission,
the provider must retain that storage until completion. A successful `publish()`
means local acceptance, not delivery to a viewer. A receiver's newest-frame
overwrite counter is not a network packet-loss counter.

Returned pixels must remain valid after their session is destroyed. The loader
keeps the provider library loaded for sessions and retained pixel leases, but it
cannot preserve an SDK buffer that the provider has already recycled. Use owned
storage or a lease that retains the SDK resources needed by that frame. During
destruction, stop new callbacks, unblock and join workers, and then release their
resources; destructors must not throw.

Preserve sender timestamps and frame IDs when the SDK carries them. Leave missing
metadata absent: receiver arrival time is not capture time, and independent
sequence counters do not establish stereo correspondence. Sender monotonic time
cannot be subtracted from receiver time without clock qualification. The public
core supplies neither clock synchronization nor a partial photon-to-photon report.

For a recoverable codec disruption, keep reference-frame validity and keyframe
requests consistent with the SDK. For terminal failure, report the error/end state
and permit queued output to be drained. Application restart policy is separate;
do not silently claim an old stream's identity/timing continuity after reconnect.

## Proving a provider works

The core's existing tests live in
[tests/cpp/core/media_transport](../../../tests/cpp/core/media_transport). In a
build with testing enabled, build `media_transport_loader_test` and
`media_transport_message_tests`, then run:

```bash
ctest --test-dir "$BUILD_DIR" -R '^media_transport_(native_lifetime|messages)$' --output-on-failure
```

Set `BUILD_DIR` to that configured build. These tests exercise the loader/mock and
shared message utilities; passing them does **not** validate a new SDK provider.
Add provider tests under `tests/cpp/plugins/transport_<name>/`, enabled with its
build option, covering:

- Known input for every advertised codec, correct RGBA dimensions/content, late join and keyframe recovery.
- Multiple simultaneous tracks on one identity, including closing one track while
  another continues. Test matching metadata independently of visual frame rate.
- Binary reliable/lossy messages, wrong peer/topic, boundary sizes, overflow and
  operation without a video subscription.
- Slow consumers, bounded memory, disconnect during traffic and shutdown during
  callbacks. Retain a decoded frame past session/loader destruction and verify it.
- Invalid configuration, missing SDK/library, incompatible ABI and initialization
  failure. Verify that selecting this provider requires no other transport SDK.

Measure sustained frame rate, drops and latency separately. A pipeline that delivers
valid frames is not automatically equivalent in buffering or latency to another.

## Where an interface extension is needed

Capability discovery describes local support; it does not negotiate a wire protocol
with the remote peer. Do not silently substitute different formats or delivery
guarantees for an unsupported operation.

Compressed receive as a public transport interface, acknowledged encoder-control
commands, reordered encoding and 10-bit/HDR still need explicit interface work. Evolve the
headers, loader entry/version, providers and tests together when changing the
vtable or frame layout; a private experimental ABI is not interchangeable with
the public one.

Small audio/tactile/control records can be application-defined message payloads.
Continuous sample blocks use the separate [streams.hpp](cpp/inc/media_transport/streams.hpp)
contract described below; opaque messages are not a substitute.

## Shared components and provider capabilities

`media_codec::encoder` supplies the `Encoder` interface and existing software
(libx264/libx265/libaom-av1) and Jetson V4L2 (H.264/HEVC) implementations. It consumes CameraReader image views;
the application retains each camera lease until encoding completes or is cancelled.
`media_codec::decoder` supplies `Decoder` and its FFmpeg implementation, returning
host RGBA or CUDA NV12. These libraries live under `src/core/media_codec`, depend
on no LiveKit SDK, and can also be used by a built-in transport. Applications
still choose capture, processing and display; transport providers need not replace
codecs that already meet their requirements.

Enable shared libraries independently with `BUILD_MEDIA_CODEC_ENCODER` and
`BUILD_MEDIA_CODEC_DECODER`. Encoder selection uses the existing
`MEDIA_BRIDGE_SOFTWARE_ENCODER` / `MEDIA_BRIDGE_V4L2` build options; CUDA decode
uses `MEDIA_BRIDGE_GPU`. Existing example/plugin builds enable the components
they need automatically. Software encoding requires the selected FFmpeg encoder library.

Providers may export `isaac_media_transport_capabilities_v1()` returning a static
`ProviderCapabilities`. Declare only implemented features: H.264/HEVC/AV1 publishing,
host RGBA/CUDA NV12 reception, reliable/lossy messages, video timing metadata,
and immediate playout. `Plugin::capabilities()` returns an optional declaration;
absence means unknown for older providers, not unsupported. The loader rejects
known-unsupported factory requests before opening a connection. Capabilities
report compiled support; factories still validate devices, credentials and runtime
resources. The codec field requires the v5 transport entry point; rebuild providers against matching headers.

The stock LiveKit provider declares publishing, host reception and messaging.
Its RTP adapter declares reception only, including CUDA NV12 when built with
CUDA. No audio or tactile streaming capability is implied by opaque messaging;
neither LiveKit provider currently implements the continuous-stream extension.

## Online profiling

`media_profiling::video` exposes the existing frame timing wire format and shared
clock qualification under `src/core/media_profiling`. PP2P keeps its original
markers, frame identity, boot identity and clock uncertainty checks. Moving the
code adds no pixel copies, telemetry traffic or extra per-frame callbacks.
Missing metadata and unqualified clocks must remain unavailable measurements,
not zero latency. The viewer owns aggregation and presentation.

Clock qualification is modality independent; the video marker sequence and PP2P
report are not. Continuous streams reuse qualification with sample sequence numbers and a
source-block-to-consumer boundary; device playback and actuation remain outside it.
Timing capability means metadata can be carried, not that a cross-machine span
is automatically valid or that display/camera optical latency has been measured.

## Built-in TCP baseline

Link `media_transport::providers` and construct `Provider` without a library path
to use TCP; supplying a library delegates to the existing `Plugin` loader. The
same video and message interfaces apply, alongside the optional stream extension. `BUILD_MEDIA_TRANSPORT_TCP=ON` enables
the library independently; the media bridge example enables it automatically.

A `tcp-listen://IP:PORT/identity` provider serves video/continuous publishers and message
channels; a `tcp://IP:PORT/identity` provider connects subscribers and message
channels. Numeric IPv4 and bracketed IPv6 addresses avoid unbounded DNS lookup.
One provider shares its listener across track and topic registrations. Different
processes must use different listening ports. Identity and channel matching are
routing checks, not authentication. There is no TLS or token verification.

Each track, continuous stream and message channel has its own socket. Records use `MBTC`, big-endian
version/type/length fields, bounded payloads and exact-length reads. Version 2
supports hello, acknowledgment, encoded video units, reliable binary messages and
continuous sample blocks (type 5; an empty body denotes end-of-stream).
The video acknowledgment contains one codec byte (`1` H.264, `2` HEVC, `3` AV1);
unknown codecs and older wire versions are rejected before decoding. Each codec
uses the framing and random-access contract in `video_codec.hpp`.
Access units carry frame ID, sender timestamp, keyframe flag and optional existing
video timing metadata. Receivers validate sizes before allocation and preserve
metadata through CPU or CUDA decode. Unknown records and partial/stalled records
close the connection; no payload is deserialized into executable types.

Each video publisher holds at most two queued access units plus the in-flight
send. Overload clears queued dependencies and requests an IDR; dependent frames
are suppressed until that keyframe. The receiver decodes in stream order before
replacing its newest-image slot. Socket stalls are bounded by the shared TCP
socket implementation. Message send/inbox queues use `MessageConfig::capacity`;
send overflow throws and inbox overflow rejects newest. Lossy delivery is rejected.
These limits bound buffering but do not bound network latency or provide a robot
control safety policy. Continuous sample blocks have their own bounded queues.

## Continuous sample streams

`StreamPublisher` and `StreamSubscriber` in [streams.hpp](cpp/inc/media_transport/streams.hpp)
carry independently usable, owned host-memory blocks. `StreamFormat` identifies
media type, encoding, sample rate and channel count. Applications define the byte
layout and units of custom encodings; the transport neither converts samples nor
opens audio/tactile devices. Formats are fixed for a session. TCP compares the
subscriber's expected format during the handshake and rejects mismatches.

Each block carries a strictly increasing sequence number, capture-availability
time, duration, sample count and sender boot identity. Publish and receive markers
are assigned at local admission and complete wire reception. A gap may originate
before publication or from queue overflow; it is not proof of network loss.
Zero clock identity denotes unavailable clock correlation. Metadata alone does
not synchronize clocks, schedule playback or synchronize modalities.

`StreamConfig` bounds both block count and queued bytes. Blocks are limited to
1 MiB; queues to 4096 blocks and 64 MiB. `RejectNewest` preserves queued FIFO data;
`DropOldest` favors freshness. Either policy may discard data despite reliable
TCP delivery. Publisher `false` means no subscriber or local queue rejection,
not a delivery acknowledgment. Queue counters exclude the one in-flight send.
Receiver statistics distinguish wire transfers, admitted blocks and local drops.
Applications needing lossless recording must detect/retry admission failures or
provide their own storage/backpressure policy; neither is implicit here.

The TCP publisher serves one subscriber for the stream session. `close()` begins
an asynchronous drain followed by end-of-stream; the drain has a three-second
deadline checked between bounded socket sends. Destruction aborts instead of
flushing. Drain subscriber data before ending; abrupt disconnects remain errors.
There is no reconnection, replay, encryption or authentication in this baseline.
Use separate connections for independent streams; within a stream TCP loss can
still cause head-of-line blocking. Camera video and opaque messages retain their
existing contracts.

Providers can implement the optional `ContinuousTransport` side interface and
export `isaac_media_transport_streams_v1()` returning a `StreamPluginApi`. Its
`get(Transport*)` returns a borrowed interface owned by that transport instance;
set the `ContinuousPublish`/`ContinuousReceive` capability bits as appropriate.
The loader retains the provider for session lifetimes. The continuous-stream extension does not change the transport
vtable; missing extensions reject stream factories rather than
silently tunneling large blocks through opaque messages. The same-toolchain C++
ABI requirements still apply. TCP implements this extension; the current LiveKit
and RTP providers do not.
