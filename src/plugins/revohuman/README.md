<!--
SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# RevoHuman plugin

The plugin reads RevoHuman gloves through the unmodified RevoHuman C SDK and
pushes, per hand, an injected OpenXR hand, the 21 encoder joint states and the
taxel forces with their TactileMetadata. The `isaaccapture` wheel contains
neither the plugin nor the SDK; start it from the CMake install tree.

Prerequisites, running, the wrist pose and troubleshooting are on the
[RevoHuman Glove](../../../docs/source/device/hand_tracking/revohuman.rst)
device page. This README adds the build, the hand mapping and the tactile
contract.

| Directory | Contents |
| --- | --- |
| `core/` | `HandModel` (SDK link poses to OpenXR joints and `TactileMetadata`, with kinematic calibration constants in `anatomical_calibration.inc`) and `HandPipeline` (what each hand pushes and when); unit-tested without a runtime |
| `app/` | `GloveSource` (gloves through the SDK), the OpenXR outputs, device status and `main` |

## Build and install

Follow the repository's build-from-source prerequisites first. With
`BUILD_PLUGIN_REVOHUMAN=ON`, the configure downloads the C SDK release pinned in
`CMakeLists.txt` and checks its SHA-256; `-DREVOHUMAN_SDK_ROOT=<prefix>` uses an
extracted package instead. A Python SDK wheel cannot replace the C headers and
library. From the repository root:

```bash
cmake -B build -DBUILD_PLUGIN_REVOHUMAN=ON
cmake --build build --target revohuman_plugin
cmake --install build --component revohuman
```

`<install-prefix>/plugins/revohuman` then holds the plugin, the SDK shared
library (found through `$ORIGIN`; keep its symlinks) and the SDK licence. An
incomplete SDK fails the configure.

## Gloves

The plugin finds at most one left and one right glove through the C SDK's
autokit (`rh_autokit_*`), which opens, retries and reopens them on its own
thread; `app/glove_source.cpp` turns each opened stream into hand metadata and
feeds its frames to the pipelines. Two gloves plugged in while neither is open,
as at start-up, open together in one two-hand kit, synced on one USB frame where
the SDK can (`RH_SYNC_BEST_EFFORT`). Otherwise, or when the two-hand kit cannot
open, each glove opens on its own, and a missing glove is looked for again every
`retry_ms` (the SDK default, which the plugin keeps; see `RhAutoKitOptions` in
`revohuman.h`) with the SDK reason in its `/glove` status. A glove that arrives
while the other already streams on its own also opens on its own, without
interrupting the other, and the two stay unpaired; restart the plugin with both
gloves plugged in to pair them.

The SDK reconnects a glove through dropouts and replugs itself without ending
its stream; when it reconnects one glove of a synced pair, it re-syncs the pair,
and the other glove's samples pause briefly. A stream ends only on a fatal SDK
error. A glove on its own then reopens after `retry_ms`; for a pair, both
gloves close and reopen as a pair once both are back, and if only one is back
for `pair_wait_ms` (also an SDK default) it opens on its own, the other follows on
its own, and they stay unpaired until the plugin restarts. Gloves streaming
without hardware sync to each other (host-time pairing, unpaired after a lost
pair, or opened separately) report `/glove` DEGRADED with the reason. While the
SDK's capture gate is closed a glove gives no samples, and `/glove` reports
DEGRADED with `capture gate closed (<cause>)`, or UNKNOWN before its first
sample.

A wrong product or incompatible firmware makes the SDK give the glove up, and a
glove whose hand model the plugin cannot map to OpenXR joints is not used; both
report `/glove` FAILED with the reason. The plugin keeps running, even with both
gloves given up. Do not run the plugin while the SDK viewer holds a glove's
port.

Started by hand, the plugin publishes `<id>/device_status` only with
`--plugin-root-id=<id>`; the plugin launcher passes it.

## Hand mapping

The plugin uses a single anatomical hand mapping across both PTV1 and
P1 gloves, driven by the SDK link rotations from `rh_hand_points`. Each glove's
SDK model follows its identified product through `rh_variant_hand_model`, and
`rh_hand_model_info` gives the model's URDF SHA-256. The plugin pins the PTV1
and P1 model hashes in `core/anatomical_calibration.inc`
(`kSupportedSdkModelHashes`) and fails a glove of any other model. Because PTV1
and P1 share identical exoskeleton link rotations in `palm_link` in C SDK 0.1.3,
the same fitted constants map both products (P1 has no tactile sensors).

An SDK release that changes either pinned model's URDF needs new fitted
constants: refit them and update the pinned hashes together with the SDK pin in
`CMakeLists.txt`. The glove's open log line names the mapping, hand model and
hash.

WRIST is a model point, not the anatomical wrist: the wrist keypoint of the SDK
hand model at the flat pose q* (`rh_hand_keypoints`), with OpenXR
X = -palm Y, Y = -palm X, Z = -palm Z. The anatomical wrist centre is nominally
about 4 cm towards the fingers. The plugin puts this WRIST at the host's wrist
pose, so with optical hand tracking the injected hand sits that far off the
tracked one; with a controller, set `--aim-to-wrist-left/right` to end at the
glove's WRIST.

### Anatomical skeleton and tactile binding

A fixed human skeleton driven by the exo link rotations, so the injected hand
keeps the properties of a hand: every bone has one constant length, all 26
OpenXR joints are valid, the four MCPs and the thumb CMC stay fixed in the palm,
and the flat pose q* is four straight, coplanar fingers.

- Index to little: each phalanx turns with the exo link riding it (MCP, PIP,
  DIP link) relative to q*; the MCP is fixed in the finger plane. Nothing is
  placed at a point fixed on an exo link, so no inter-joint distance follows
  the hinge geometry of the glove.
- Thumb: the CMC is a fixed centre of rotation in the palm. The metacarpal is
  the rigid bone from that CMC towards the MCP point the exo PIP link carries;
  the proximal phalanx is rigid in the PIP link frame and the distal phalanx in
  the DIP link frame.
- Tactile: each taxel binds statically to the joint at the base of the bone its
  SDK link rides (one segment, weight 1), at q*, with a per-link static bind
  offset aligning the skeleton-bound taxels with the SDK taxels across flat,
  fist and pinch poses. The anatomical joint centres do not coincide with the
  exoskeleton hinge axes, so in flexion the skinned taxels do not follow the
  SDK taxels exactly.

The constants of the mapping fall into three groups;
`tools/anatomical_fit/README.md` gives each group's generator, recordings
and scope:

- Read from the SDK hand model at q* when the plugin starts: the exo link
  rotations at q*, the thumb link offsets and dorsal directions, and WRIST.
- Fitted from paired recordings, directly in `core/anatomical_calibration.inc`
  (single source of truth): q*, the finger roots, directions and bone lengths,
  the thumb CMC, bone offsets and metacarpal length, and the taxel bind offsets.
  `tools/anatomical_fit/calibrate_anatomical.py` fits them
  mirror-symmetrically (shared bone lengths and mirrored palm-plane roots) from
  four independent paired recordings (~90 s each; two left-hand and two
  right-hand sessions across two adult wearers and four PTV1 glove units, two
  left and two right) pairing 200 Hz raw 21D glove encoder angles with OpenXR
  26-joint hand tracking on a shared monotonic clock. The four paired
  calibration recordings are published alongside the CTS submission archive. The
  constants are fitted to reference trajectories, not to ground truth. The
  references come from OpenXR hand tracking on a Meta Quest headset, which
  tracks the bare hand (the other hand, mirrored) as it performs guided
  calibration steps (flat hand, fist, single-finger flexion, thumb
  circumduction, thumb pad pinches). No hand-capture certification takes are
  used in the fit. The fit runs offline: at runtime the skeleton is a fixed
  function of each frame's glove joint angles, with no per-frame constraint.
- Chosen nominal adult values in the source: the finger plane, the fit priors
  and bounds, the flat thumb shape, the metacarpal lengths and the joint radii.

**Scope**: each glove's joint angles drive the pinned SDK link rotations, and
the structural skeleton properties above hold by construction for every wearer
and unit of the pinned PTV1 and P1 SDK hand models (whose URDF SHA-256 hashes
are checked at start-up). The fitted constants are one nominal adult set shared
across wearers and glove units; bone lengths and palm width do not rescale with
the wearer's hand. Across flexion, the
static-LBS taxel drift relative to the C SDK taxels is 2.2–2.9 mm median
(6.2–7.3 mm P95) on the paired calibration recordings and 3.2–4.7 mm median
(7.5–9.3 mm P95) on held-out multi-unit PTV1 recordings. For a markedly
different hand size or new hardware, collect paired recordings in the format
documented in `tools/anatomical_fit/README.md` and rerun
`calibrate_anatomical.py`. `tools/anatomical_fit/anatomical_model.py` is
the numpy reference and reads `core/anatomical_calibration.inc` directly. From
`src/plugins/revohuman/tools/anatomical_fit`:

```bash
# Refit core/anatomical_calibration.inc and the C++ test fixture from paired recordings:
python3 calibrate_anatomical.py --calib-dir <dir> --export
# Check the committed C++ calibration constants and test fixture against a fresh fit:
python3 calibrate_anatomical.py --calib-dir <dir> --check
```

`export_fixture.py` writes and checks the C++ parity fixture from
`core/anatomical_calibration.inc` (both require the installed C SDK). A
certification take is recorded separately with the hand capture script:

```bash
REVOHUMAN_WRIST_SOURCE=controller \
  src/python/isaaccapture/cts/hand/capture/record.sh revohuman \
  --plugin revohuman --note 'PTV1 anatomical'
```

The glove-open log identifies `anatomical`, the SDK model name and its hash.

## Tactile

| Collection | Contract |
| --- | --- |
| `<prefix>_<side>_tactile` | `TactileDataArray`: taxel-local forces in newtons along +Z (outward normal) |
| `<prefix>_<side>_tactile/metadata` | bare `TactileMetadata`: static LBS, each taxel rigid on one OpenXR joint (see the mapping) |

The metadata is built when a glove opens, from the SDK taxel layout of its model
(`rh_hand_model_taxel_layout`); a glove without tactile sensors (P1) gets no
tactile collections and a disabled tactile status. A glove whose taxel count
has no SDK layout for its model gets no tactile collections either; its tactile
status is failed and the log warns why. Forces are the SDK's newtons
(`rh_tactile_newtons`), unchanged.
A sample is pushed when the firmware has not marked it invalid, it is
calibrated, has the layout's taxel count, carries a sampling time no older than
`kTactileMaxAgeNs` (100 ms, in `core/inc/revohuman_plugin/pipeline.hpp`),
and both its sampling time and its device tick advanced. A skipped sample does
not remove forces already pushed; they are removed once older than that, and
the status names the skip reason. Consumers must check the tactile status as
well as data presence.

The plugin opens tactile split from the glove frames (`split_tactile` in
`RhGloveOptions`). Whether a glove splits it depends on its firmware and is
settled when the stream opens. A glove that splits it sends every tactile
sample on its own at about 215 Hz, above the 200 Hz frame rate, and the plugin
pushes each sample in sampling order; the frames' copies of the latest sample
are not used. A glove that does not split it sends tactile with the frames, and
the plugin takes one sample per frame once the stream's first `kSplitWaitFrames`
frames with tactile (`app/glove_source.hpp`) have arrived without a split
sample. The log names the source each glove uses.

### Taring the tactile sensors

Send `SIGUSR1` to the plugin (`kill -USR1 <pid>`) to tare the tactile sensors:
each streaming glove with tactile sensors gets one request and zeroes every
taxel at its current reading. This writes to the gloves, so keep both hands
still and the tactile surfaces untouched for about 3 s. The tactile stream
pauses briefly while the module tares; joint states are not affected.

Requests are never resent, and the log reports how each one ends: sent, or
otherwise a warning with the SDK's reason (for example the glove refused it, or
its result could not be confirmed). A request that cannot be made is logged with
why: the glove is not streaming, has no tactile sensors, is still running an
earlier request or is reconnecting, or its tare support is not known yet. Sent
means the glove has passed the tare to its tactile module; the glove does not
report when the module finishes it. A glove that cannot tare on request is tared
by holding its button for about 2 s. The log also reports tares started from the
button or another host, a reconnect or glove restart after which the last tare
is no longer confirmed, and a glove that reopened before its request's result
was known.

## Tests

`revohuman_core_tests` is configured with the plugin while `BUILD_TESTING` is
ON, the top-level default. It links the SDK library, not a fake, and needs
neither a glove nor an OpenXR runtime:

```bash
cmake --build build --target revohuman_core_tests
ctest --test-dir build/tests/cpp/plugins/revohuman --output-on-failure
```
