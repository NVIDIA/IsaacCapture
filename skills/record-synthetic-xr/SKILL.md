---
name: record-synthetic-xr
description: Record and verify the shipped Franka stacking episode through Isaac Capture's Synthetic XR launcher without a headset. Use for simulated episode recording from this repository.
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Record a Synthetic XR episode

Use [the example launcher](../../examples/synthetic_xr/README.md) from this
checkout. Resolve the repository root through the canonical skill directory,
including when the skill was loaded through a discovery symlink. The launcher
owns dependency setup, browser connection, recording, verification and cleanup;
do not recreate its startup sequence in agent-generated scripts.

## Choose SDK and Lab checkout before setup

At the start of each new recording request, ask any unanswered choices:

- “Should I install the latest stable Isaac Teleop SDK, or use a specific
  version, branch or commit?”
- “What is the path to your existing Isaac Lab checkout?”

Ask before dependency installation or environment reuse. Preserve supplied refs
and answers through retries; do not ask again when the user already answered.
For “latest SDK”, resolve the official release once at execution time and record
its tag and immutable commit or platform artifact identity. Use the supplied Lab
checkout; do not select, resolve, clone or upgrade Lab for the user. A path or
prepared environment does not establish compatibility: inspect the selected
Lab lock and imports, then require the launcher’s installed identity, import and
native recording checks to pass.

The launcher builds this checkout's feature client and installs the selected Lab's
locked public SDK in a private environment. Pass `--sdk-version <exact-version>`
to bind the user's SDK choice; a mismatch with Lab's lock fails before setup.
Pass the user's existing checkout as the required
`--lab-root /absolute/path/to/IsaacLab`; the launcher records its commit and diff
identity. SDK choice and a Lab path do not accept license terms or certificate
trust.

## Record

- Default to one Franka stacking episode, seed 42, and a new dataset under
  `recordings/synthetic-xr/`. Honour a supplied output path or Lab checkout.
  Other tasks need their own supported adapter and task logic.
- Check the README's host prerequisites and graphical session. Install missing
  ordinary tools when permitted; report hardware or access blockers precisely.
  Use the supplied Lab checkout path when invoking the launcher.
  The public SDK supplies its own supported imports; require the post-install
  SDK identity and Lab import checks to pass.
- Obtain any missing NVIDIA license acceptance and temporary localhost
  certificate-trust decision. Prior authorization remains valid. After consent,
  pass `--accept-eula --trust-localhost` to run without prompts.

From the repository root, using a fresh dataset filename:

```bash
./examples/synthetic_xr/run.sh \
  --lab-root /absolute/path/to/IsaacLab \
  --task IsaacContrib-Stack-Cube-Franka-IK-Abs \
  --dataset_file ./recordings/synthetic-xr/franka.hdf5
```

Use the default renderer. Apply the README's software-rendering fallback only
when diagnosing a demonstrated browser problem. Preserve sandboxing and use
the selected public SDK with this checkout's feature client; do not patch Lab, copy compatibility modules,
replace the SDK, teleport objects or generate success flags to make a run pass.
For several episodes, run separate one-episode sessions with fresh filenames.

## Return the result

Require exit zero and `status: PASS` in the adjacent `franka.run/verification.json`,
then confirm the reported HDF5 path exists. The launcher checks native task
success, the episode data and orderly driver/worker completion. A dataset file
alone is not success; preserve a failed driver result even if export completed.
For failure, retain the report and relevant logs rather than retrying unchanged
inputs or weakening checks. Do not modify result files.

Let the launcher finish cleanup. If interrupted, request shutdown with Ctrl+C
and check its owned-process and certificate-removal results. Never stop another
user's services to reclaim ports.

Return the outcome, task/seed, native dataset and verification-report paths;
include the concrete blocker on failure. Capture browser/desktop video only
when requested. Upload artifacts only to a user-requested destination.
