<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tracker coverage

## Generated today

| Manifest entry | Class | Notes |
| --- | --- | --- |
| `joint_state` | `JointStateTracker` | One generic joint-space device (leader arm, exoskeleton, ...) |
| `se3_tracker` | `Se3Tracker` | Overrides `class`; the default would give `Se3TrackerTracker` |
| `soma_body_joint_rotations` | `SomaBodyJointRotationsTracker` | Keyed SOMA body rotations for up to 77 controls of the 78-joint skeleton; defined against SOMA-X v0.3.1 |
| `soma_body_joint_poses` | `SomaBodyJointPosesTracker` | Keyed evaluated SOMA positions and orientations for up to 77 public joints |
| `soma_hand_joint_rotations` | `SomaHandJointRotationsTracker` | Keyed SOMA hand rotations for up to 25 controls; defined against SOMA-X v0.3.1 |
| `soma_hand_joint_poses` | `SomaHandJointPosesTracker` | Keyed evaluated SOMA positions and orientations for up to 25 joints |
| `oglo_tactile` | `OgloTactileTracker` | MCAP channels are `oglo`/`oglo_tracked`, so `channel` is overridden |
| `generic_3axis_pedal` | `Generic3AxisPedalTracker` | Schema lives in `pedals.fbs`, so `schema` and `channel` are overridden |
| `haptic_command` | `HapticCommandPushTracker` | `direction = "push"`: a typed producer wrapping `SchemaPusher` |
| `frame_metadata_oak` | `FrameMetadataTrackerOak` | Overrides `class` and `header` (file stem `frame_metadata_tracker_oak`) |
| `spacemouse` | `SpaceMouseTracker` | Overrides `class` and `traits`; the defaults would spell `Spacemouse` |
| `gamepad` | `GamepadTracker` | Gamepad state pushed by the gamepad plugin (SDL3); only `python_accessor` is overridden |

## Still hand-written

| Tracker | Why it is not generated |
| --- | --- |
| `HeadTracker`, `HandTracker`, `ControllerTracker` | Real `xrLocate*` / hand-tracking calls, not schema-based FlatBuffer readers |
| `FullBodyTracker` (PICO vendor) | Native `XR_BD_body_tracking` |
| `FullBodyTracker` (Noitom vendor) | Genuinely schema-based by mechanism, but a **vendor** of an existing facade — see below |
| `MessageChannelTracker` | `XR_NV_opaque_data_channel` with its own connection state machine |
| `HapticCommandReaderTracker` | Cross-process consumer: `read_all_samples` on one collection, buckets by `HapticCommand.endpoint` (left/right). Paired with generated `HapticCommandPushTracker`. |
| `TensorPushTracker` | Deliberately kept as the untyped `bytes` escape hatch |
| `KeyboardTracker` | In-process keyboard fed by host `KeyboardProvider`s, no OpenXR extension |

A quick way to tell the two groups apart: only schema-based impls mention `SchemaTracker` or
`SchemaPusher`. Of the hand-written live impls that use those helpers, each is listed above.

## Future work

**Multi-endpoint reader (rejected generated shape).** We briefly generated
`HapticCommandReaderTracker` with a `multi_endpoint` template (bucket samples by
`HapticCommand.endpoint` on one push-tensor collection). That shape was removed: it made the
codegen tree branchy for a single device, and a generic multi-endpoint reader does not fit
`pull/` or `push`. The hand-written reader remains the supported approach; a future redesign
(split tensors/collections per endpoint, or a dedicated generator) is optional follow-up.

**Vendored shape (Noitom).** `LiveFullBodyTrackerNoitomImpl` reads
`SchemaTracker<FullBodyPoseRecord, FullBodyPose>`, so it is schema-based by mechanism, but it is a
second *vendor* of the hand-written `FullBodyTracker` rather than its own tracker type. Generating
it would need a shape that emits **only** a live impl and a vendor-keyed dispatch row — no facade,
base interface, recording traits, replay half, or pybind block, since it shares all of those with the
PICO vendor. Its `collection_id` and `max_flatbuffer_size` also arrive through
`TrackerVendor::params` at runtime instead of being fixed at generation time.

**Schema pybind bindings.** The field-by-field `src/core/schema/python/*_bindings.h` files are
still hand-written. They are derivable from the `.bfbs` reflection data `flatc` already emits
(`--bfbs-gen-embed --reflect-names --reflect-types`), so this is a viable follow-up, but it is a
separate generator with its own risks.

**Manifest `python_accessor` (pybind method name).** Generated `pull` trackers use
`fragments/pybind_pull.template`, which binds whatever string `python_accessor` holds (default
`get_data`; `oglo_tactile` and `generic_3axis_pedal` override with device-specific names).
`direction = "push"` uses `push` via defaults. Future work: remove the manifest key and
hard-code `get_data` on readers (or maybe `pull`, paired with `push` on producers).
Maybe rename the C++ facade to match if we pick `pull`, so Python and C++ stay aligned without
per-tracker overrides.

If a prospective shape makes the templates hard to follow, leaving that tracker hand-written is the
correct outcome — the generator exists to remove mechanical duplication, not to model every device.
