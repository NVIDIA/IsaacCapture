<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Tactile

Use the same binding mode and `--collection-id` in both terminals. The feeder
publishes mock forces. The printer reads the layout from the stream, prints the
first and last force vectors, and records the session to MCAP.

| Mode | Static metadata | Printer tracker |
| --- | --- | --- |
| `hand-skeleton` (default) | `TactileMetadata` with `HandSkeletonRef` and `LBS` | `TactileTracker` |
| `soma` | `TactileLayoutMetadata` with a SOMA hand mesh | `TactileLayoutTracker` |

Install the example into a venv set up as in
[Running an example](../README.md#running-an-example).

```bash
uv pip install -e ./examples/tactile --no-sources
```

Start the printer first to launch CloudXR. Live initialization waits for an
OpenXR HMD system. Start the feeder in a second terminal on the same runtime.

## SOMA mesh

```bash
# Terminal 1
python -m isaaccapture_examples.tactile.printer soma --accept-eula --duration 0 --output recordings/glove.mcap

# Terminal 2
python -m isaaccapture_examples.tactile.feeder soma --side left --triangles 42 7 19 \
  --barycentric-uv 0.25 0.5 --tangent-coefficients 0.6 0.8 --footprint-mm 4 2
```

Neither command needs a metadata file, local model assets or a SOMA-X installation.
The feeder uses `soma_hand_asset_ref` to identify the pinned MID hand. The command
above places three taxels on triangle rows 42, 7 and 19 in that force order.
Each uses vertex weights `(1-u-v, u, v)`. The unit coefficient pair defines
taxel +X along `a(B-A) + b(C-A)`. The rectangle follows the taxel axes, with
dimensions converted from millimeters to meters.

`feeder soma` defaults to the right hand, the first 200 triangle centroids,
the first edge as +X and 4 × 2 mm rectangles. Use `--taxels N` for the first
N triangles or `--triangles INDEX ...` for specific rows. This synthetic layout
exercises transport and does not represent a calibrated glove.

## Hand skeleton

```bash
# Terminal 1
python -m isaaccapture_examples.tactile.printer hand-skeleton --accept-eula --duration 0 --output recordings/hand.mcap

# Terminal 2
python -m isaaccapture_examples.tactile.feeder hand-skeleton --joints 26 --taxels 200
```

Omitting the mode selects `hand-skeleton`. LBS segment indices address the
ordered joint list. Python pose arrays store position XYZ in meters followed
by a unit quaternion XYZW.

## Recording and replay

The feeder publishes static metadata on `<collection-id>/metadata` before the
first frame and every `--metadata-interval` seconds. Each `TactileDataArray`
on `<collection-id>` carries one force vector per taxel in layout order,
in newtons along the taxel-local axes. The default collection ID is `tactile`.

Stop the printer with `Ctrl+C`. It writes `./recordings/tactile_<timestamp>.mcap`
unless given `--output`. To replay without OpenXR, use the recording's mode and
the path printed by the printer.

```bash
python -m isaaccapture_examples.tactile.printer soma --replay recordings/glove.mcap
python -m isaaccapture_examples.tactile.printer hand-skeleton --replay recordings/hand.mcap
```
