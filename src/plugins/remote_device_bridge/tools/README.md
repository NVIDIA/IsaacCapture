<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# remote_device_bridge tools

For manual testing and debugging of `remote_device_bridge`; nothing in the runtime path uses them.

Commands run from the repository root. `remote_device_bridge` is the bridge from
`install/plugins/remote_device_bridge/`, started next to the OpenXR runtime in a shell that sourced the runtime's
`cloudxr.env` (default port 47500).

## remote_hand_sender_synthetic

Stands in for a hand plugin: connects to a bridge over TCP and pushes two synthetic hands (fingers open and close
on a 4 s sine) at `--rate-hz`, with the bridge's wrist pose as the hand root once it has one. `--schema-bytes=<n>`
adds a schema channel of fixed-size payloads at `--schema-rate-hz` for bandwidth tests; `--hands=0` / `--wrist=0`
drop the hand channels / wrist pull. It exits after `--duration-s` (default: on Ctrl+C), or with status 1 when the
bridge disconnects.

Built to `build/bin/`; a plain `cmake --install build` installs it to `install/bin/`, but the `remote_device_bridge`
component does not include it.

```bash
./build/bin/remote_hand_sender_synthetic --remote=<bridge-host>:47500 --duration-s=30
```

Expected output:

```text
remote_hand_sender_synthetic: connecting to <bridge-host>:47500
connected; mode=hands+wrist, tick 90 Hz
[sender] mode=hands+wrist frames=<n> schema=0 wrist L(valid=0,tracked=0) R(valid=0,tracked=0) offset_ns=<n>
...
stopping after <n> frames, 0 schema samples
```

The `[sender]` line repeats once per second; the bridge logs a matching `5s: rx hand=...` line per client. The wrist
fields read `valid=1,tracked=1` only while a headset or controller gives the runtime a wrist pose.

## latency_probe_xrclient.py

Samples the hand as a consumer sees it, through gr00t's `XRClient`, and writes `mono_ns,side,curl,n_set` rows
(curl = index-tip to wrist distance in metres) for `latency_breakdown.py`. Run it inside the gr00t virtual
environment on the runtime machine, against a running `xr_server`.

```bash
python src/plugins/remote_device_bridge/tools/latency_probe_xrclient.py --out=probe.csv --seconds=60
```

Expected output, at the end:

```text
latency_probe_xrclient: <rows> rows (<n> with curl) -> probe.csv
```

## latency_breakdown.py

Splits capture-to-consumer latency into stages from the `hand_<side>` rows of a bridge `--stats-csv` file and a
`latency_probe_xrclient.py` file recorded at the same time on the same machine. The consumer stage needs a step test (fast finger flexes on
real gloves); without enough correlated windows and paired edges it prints that it was not estimated.

```bash
./install/plugins/remote_device_bridge/remote_device_bridge --stats-csv=bridge.csv
uv run --no-project --with numpy python src/plugins/remote_device_bridge/tools/latency_breakdown.py \
    --bridge=bridge.csv --probe=probe.csv --side=right
```

Expected output:

```text
side=right bridge samples=<n> offset_ms=<x> (capture_mapped - capture_sender)
stage                                       p50 ms    p99 ms
(a) network+queue  recv - capture_mapped       <x>       <x>
(b) bridge         push - recv                 <x>       <x>
xcorr windows used <k>/<n> (peak >= 0.60), median peak <x>
step edges paired <n>, discarded <n> (outside median +- 3 MAD), kept <n> (need 3)
(c) consumer       xcorr probe vs bridge       <x>            (<k> x 10 s windows)
    step edges     probe - bridge              <x>            n=<n>: ...
(d) total          (a)+(b)+(c)                 <x>
```
