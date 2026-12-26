<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tactile

The feeder opens and closes one synthetic OpenXR hand while publishing 20
tactile channels. The editor shows the moving hand and fingertip forces.
The optional printer displays the forces and records the tactile stream.

## Setup

Rebuild and reinstall Isaac Capture from this checkout using
[Running an example](../README.md#running-an-example). The feeder uses the
new native `OpenXRSession.push_hand` binding. Updating the pure Python example
alone leaves an older SDK without that method. With the same environment
active in each terminal, install the example once from the repository root.

```bash
uv pip install -e ./examples/tactile --no-sources
```

For the editor, also follow [Set up and launch](../../scripts/tactile_metadata/README.md#set-up-and-launch).
The feeder and printer need no metadata file, SOMA-X installation or local
model assets. The editor resolves SOMA assets when it opens a mesh.

## Preview in the editor

Live use requires a compatible OpenXR runtime and an available HMD system.
The feeder starts or attaches to CloudXR by default. Connect the headset
and use the same runtime for all processes. Stop any other plugin injecting
the selected hand. Hand tracking is selected by side, independently of the
tactile collection ID. The printer is optional.

1. In terminal 1, run **one** feeder from the repository root.

   ```bash
   python -m isaaccapture_examples.tactile.feeder soma --side right
   # Or
   python -m isaaccapture_examples.tactile.feeder hand-skeleton --side right
   ```

2. In terminal 2, choose the matching editor command. With the default
   CloudXR setup, **Connect Live** discovers the feeder's running service
   automatically. You can launch the editor before the feeder and connect
   once the feeder is publishing.

   ```bash
   cd scripts/tactile_metadata
   # SOMA
   python -m tactile_metadata_editor.cli --side right
   # Hand skeleton
   python -m tactile_metadata_editor.cli --hand-skeleton --side right
   ```

3. Open the Viser URL. Select **Preview**, set **Tactile Collection ID** to
   `tactile`, then select **Connect Live**. Once the layout arrives, choose
   **Metadata Source → Live**. All 20 taxels change color together.
   The editor color scale reaches red at 30 N. The feeder peaks at 20 N.

Use `--side left` on **both** commands for the left hand. The feeder defaults
to `hand-skeleton` and `right`. To switch modes or sides, disconnect Live,
stop the feeder, and restart with matching settings. Each live tracker keeps
the first valid metadata snapshot for its session.

## Motion and layout

By default the feeder sends 60 frames/s. One four-second cycle goes from
open to a fist and back. The hand holds each endpoint for 10% of the cycle.
A single closure fraction drives finger flexion, the thumb target and all
20 local force vectors `(0, 0, 20 × closure)` in newtons.

| Feeder option | Default | Meaning |
| --- | --- | --- |
| `--period` | `4` | Seconds per open–close–open cycle |
| `--rate` | `60` | Frames per second, at least four frames per cycle |
| `--duration` | `0` | Seconds to run, or 0 until Ctrl+C |
| `--collection-id` | `tactile` | Force collection shared by feeder, editor and printer |
| `--metadata-interval` | `1` | Seconds between static layout announcements |

The fixed layout replaces the joint count, taxel count and per-triangle
options. Channels 0–3 cover the thumb, then four each for the index, middle,
ring and little fingers. Each 2 × 2 grid starts with the row nearer the tip.
Columns advance along local +X. The nominal center spacing is 4 mm.

- **Hand skeleton** uses `TactileMetadata` with all 26 joints. Each taxel
  has one LBS weight of 1 on its finger’s `*_TIP` joint. The two rows lie
  8 and 12 mm toward the wrist and 8 mm toward the palm. Local taxel +Z
  points out of the pad. This schema stores poses only.
- **SOMA** uses `TactileLayoutMetadata` with 3 × 3 mm rectangles and a
  nominal 1 mm gap. [fingertips.py](python/isaaccapture_examples/tactile/fingertips.py)
  stores separate v0.3.1 MID face rows, barycentric coordinates and tangent
  coefficients for each side. These sample bindings were projected onto an
  open hand fitted at scale 1.12. Each grid is centered about 10 mm from the
  tip toward the distal joint, projected along the palmar surface normal.
  Spacing varies slightly as the surface bends.

## Print, record and replay

In a third terminal run the printer with the same mode and collection ID.
It reports one per-taxel Fz value for uniform normal loads and the first and
last vectors for other samples.

```bash
python -m isaaccapture_examples.tactile.printer soma --duration 0 --output recordings/glove.mcap
# Or
python -m isaaccapture_examples.tactile.printer hand-skeleton --duration 0 --output recordings/hand.mcap
```

Stop the printer with Ctrl+C before stopping the feeder. The recording
contains the tactile layout and force frames. The editor receives the hand
separately via OpenXR `HandTracker`. To print an MCAP without a runtime or
headset, use the recording’s binding mode.

```bash
python -m isaaccapture_examples.tactile.printer soma --replay recordings/glove.mcap
python -m isaaccapture_examples.tactile.printer hand-skeleton --replay recordings/hand.mcap
```
