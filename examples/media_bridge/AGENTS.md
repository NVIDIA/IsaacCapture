<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Media Bridge

- Hardware test instructions must specify both computers' processes, fresh-terminal
  exports, and a matched bundle/token flow. Do not require users to invent room
  credentials or infer receiver/viewer commands from a sender-only smoke test.

- Use the C++ CameraReader for discovery and frame acquisition; camera SDKs belong
  in camera plugins. Do not add GStreamer to this example.
- Keep the stock LiveKit baseline free of private SDK patches. Treat compressed
  reception, playout controls, and timing extensions as separate capability decisions.
- Preserve comparison builds outside the clean native review stack. Do not claim
  latency equivalence from successful frame delivery alone.
- Gate hardware trials on a successful build and identify the executed artifact;
  a stale executable must not be attributed to the source variant being tested.

- Make the stock native test the primary documentation entry point. Label patched
  reference paths explicitly and record the actual receiver and SDK used in trials.

- Keep prepared-machine commands in one canonical guide. When changing clients,
  update every linked entry point and copy the corrected docs to the client;
  historical hardware-validation notes must not supply active launch commands.

- Describe camera and client support through the required CameraReader format and
  local encoder backend. Label device-specific commands as examples, not as the
  scope of the transport; distinguish future modalities from implemented APIs.

- Camera plugin build examples require BUILD_PLUGINS=ON; a backend-specific flag
  does not enter src/plugins when the parent gate is disabled.

- Provider-facing interface documentation should show the current C++ declarations
  and implementation obligations; replace obsolete prototype APIs rather than
  presenting diagrams or old registration code as the plugin contract.

- When replacing a heading-adjacent document range with code, clear inherited
  paragraph page breaks and verify an exported render; text readback alone
  cannot catch one-code-line-per-page layout.

- Use a persistent checkout path in operator instructions; keep clone destinations
  and every fresh-terminal IC_DIR export consistent when changing that path.
  Keep the user's active host/client checkouts and builds current there before
  handing off a feature tested in temporary worktrees. For new CLI options, verify
  the executed client binary advertises them; a rebuild of an old branch is not deployment.
- Pixel-format conversion belongs before encoding, not in transport providers.
  Retain camera leases until asynchronous device reads finish, including error paths.
- CUDA sender builds require an explicit working nvcc path; an installed CUDA
  runtime alone does not make CMake's compiler discovery succeed.
- Detect MMAPI wrapper methods, not just V4L2 control macros, before using
  Thor-specific encoder operations; Orin headers can define the controls alone.

- Use explicit placeholders for site login usernames in public setup examples,
  not a developer's account name; explain what readers must substitute.

- Show each supported camera plugin's launch configuration explicitly in the
  operator steps, and repeat stream selection in the separate sender terminal.
- Present alternative stream configurations in separate runnable code blocks,
  each introduced by its purpose; do not hide alternatives in commented commands.
- Display-mode alternatives must include the complete compatible track selection
  and environment setup, not just a flag to append to another mode's command.
  Group the full commands together under explicit stream-count and display-mode
  headings so operators can copy their chosen command without editing it.

- Keep trial log collection optional in normal startup instructions. Distinguish
  each site's checkout and build directory when diagnosing executable paths.

- Network setup must establish stable host and client bundle paths for fresh
  terminals. Apply this to receiver, sender and messaging instructions together;
  do not require users to reconstruct timestamped bundle names.

- Keep sender-only CUDA and Jetson dependencies behind an explicit build option;
  ARM64 receiver-only builds must not configure the sender.

- Stereo eyes must retain the same CameraReader frame identity and timestamp;
  independent camera groups must not be presented as exposure-synchronized.
- Multi-track LiveKit handles must share a room connection for one token identity;
  opening a second room with the same identity evicts the first.
- Use stable, per-transport bundle paths in setup and fresh-terminal examples;
  reserve timestamps for trial results. Stop services before rotating credentials.
  Recovery/profile examples must reuse the bundle path established by network setup.
- Label local and SSH sender launch methods as mutually exclusive alternatives;
  a host terminal running an SSH launcher is not the host receiver.

- Keep operator setup in the example README and interface contracts beside their C++ declarations;
  keep provider-author workflow in the core README, linking to those declarations.
  Do not duplicate API reference manuals or camera-specific startup guides.
- Baseline host configure commands must reset optional XR, GPU processing and RTP
  flags when reusing a build tree; disabling GPU alone leaves dependent cached options enabled.
- Test subprocess calls must explicitly choose whether nonzero exits raise or are inspected.

- GPU receiver paths must preserve explicit memory-space and frame-lease contracts.
  IPC acknowledgments follow completed GPU reads and handle closure, not message receipt.
  Keep CPU and GPU reporting boundaries comparable; never label NV12 readiness as RGBA.

- Comparison builds must not share FETCHCONTENT_BASE_DIR: it contains dependency
  build artifacts as well as sources. Reuse only FETCHCONTENT_SOURCE_DIR_* inputs.

- GPU display tests must use the active X11 display and its authorization; do not assume :0.
- Present built-in TCP as the default setup path and transport SDKs as optional.
  Distinguish shell bundle labels from actual provider-selection arguments; keep
  shared camera preparation outside provider-specific installation sections.
  State common build prerequisites once before the transport choices; list only
  additional dependencies within each option.

- Keep camera alternatives in ZED, OAK, then Argus/Sensing order in both build
  and startup instructions.

- Profiling defaults must agree in CLI and YAML; off must suppress reporting and
  sender marker attachment. Report unavailable timing explicitly, and do not
  imply a missing stage or unqualified remote clock has zero latency.
- Timed hardware trials must finish their sender before the next trial reuses
  its listen port; a receiver exit does not stop a remote sender.

- For helper-based receive, state that connection exports and viewer launch share
  one terminal, and that helper subscriptions must cover every viewer track.
- Initial-frame and stereo-pair deadlines must allow the same startup window;
  a steady-state pairing timeout must not shorten cold-start tolerance.

- When extracting shared components from experimental work, compile their tests
  against the public interface; do not carry test calls to unmerged codec APIs.

- Processing examples must state the camera pixel format and published track name;
  single-stream publication defaults to `cam`, even when the source ID differs.
  Validate a hardware-specific memory handoff before claiming processing support.

- Keep client pre-encoding processing walkthroughs in the client sample document
  and host post-decoding walkthroughs in the host sample document. Each must
  include its own generator and site-specific commands; cross-link alternatives.
- When generating Markdown containing shell examples, use an outer heredoc
  delimiter that cannot occur in any embedded example.

- Public operator documentation identifies related pipelines by project name, not
  individual contributors. Remap examples must distinguish colour from stereo
  and state input-format limitations alongside the applicable command.

- Host processing uses the shared GPU step parser and per-camera calibration guard.
  Optional-feature build instructions must retain the receiver selected by connection setup.

- Review layers must build against their own tree; match conflict markers as complete lines, not substrings of CMake heading separators.
- When restoring snapshots into a reused build tree, refresh source timestamps or use a clean build so validation cannot run stale objects.
