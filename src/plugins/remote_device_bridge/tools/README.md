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
on a 4 s sine), with the bridge's wrist pose as the hand root once it has one, and optionally a schema channel of
fixed-size payloads for bandwidth tests.

| Flag | Default | Meaning |
|---|---|---|
| `--remote=<host>[:<port>]` | `127.0.0.1:47500` | Bridge to connect to. |
| `--rate-hz=<n>` | `90` | Hand sample rate, per hand, from 1 to 1000. |
| `--duration-s=<s>` | `0` | Stop after this many seconds (a finite number, 0 or more); `0` runs until Ctrl+C. |
| `--schema-bytes=<n>` | `0` | Also open a schema channel (`synthetic_tactile`) with samples of this size. `0` opens none. The bridge refuses the channel when the size exceeds its `--max-schema-bytes`; the sender warns when the size exceeds the bridge's default and keeps running. Samples of at most 8388564 bytes (8 MiB minus the 44-byte frame header and sample prefix) are sent. A larger size, up to 16777196, is accepted but never sent: the sender logs `dropped a <frame size>-byte sample, larger than the channel's 8388608-byte send queue` once and keeps running, and its `5s:` line shows `schema=0` and `dropped queue` above 0, while the `[sender]` line's `schema=` still counts every sample. |
| `--schema-rate-hz=<n>` | `180` | Schema sample rate, from 1 to 1000. |
| `--hands=0\|1` | `1` | `0` opens no hand channels. |
| `--wrist=0\|1` | `1` | `0` does not ask the bridge for wrist poses. |
| `--help`, `-h` | | Print usage and exit. |

It exits with status 1 when it cannot connect, when the bridge refuses or disconnects it, when Ctrl+C stops it while
it waits for the bridge, on an unknown argument or a bad value, and when the flags leave nothing to send
(`--hands=0 --wrist=0` without `--schema-bytes`). Ctrl+C while it streams exits with status 0. A
refused channel does not stop it.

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

The `[sender]` line repeats once per second; the bridge logs a matching `5s: rx hand=...` line per plugin. The wrist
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
