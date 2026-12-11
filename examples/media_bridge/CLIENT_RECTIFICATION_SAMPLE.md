<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Client GPU rectification sample: fisheye-style effect

This example applies a smooth circular bulge **on the client before encoding**.
The center is magnified and the deformation fades to zero at the circle's boundary,
leaving the outer region unchanged. It uses the existing GPU `rectify` step with
an `ICRMAP01` lookup table. This is an artistic effect, not calibrated lens
correction or a physical fisheye lens model.

## Before starting

Complete the README's [client GPU processing setup](README.md#optional-gpu-processing-before-encoding)
and network setup. Keep the OAK camera plugin running with `oak-three-streams.yaml`.
Use the **client sender terminal**, with `MEDIA_BRIDGE_SENDER` and
`SENDER_CONNECTION` configured from the README. Stop the current sender before
launching its replacement.

Client processing requires NV12 input. OAK colour (`face/color`, 1280×720) is
supported; OAK stereo monochrome is GRAY8 and cannot use this sender hook yet.
The S56's NV12 streams are supported, but require maps matching their resolution.
For processing decoded video on the host instead, use the separate
[host sample](HOST_RECTIFICATION_SAMPLE.md).

## Generate the map — client

Run this entire block on the **client**. Python 3's standard library is sufficient.
The default strength of `0.6` gives approximately 2.5× magnification near the center.
The map preserves the 1280×720 input dimensions.

```bash
export COLOR_REMAP="$HOME/media-bridge-remaps/oak-fisheye.icrmap"

python3 - <<'PY'
import os
import struct
from pathlib import Path

src_w, src_h = 1280, 720
out_w, out_h = src_w, src_h
mirror = False
flip = False
crop_to_aspect = False
fisheye_strength = 0.6  # 0 disables the effect.

for size in (src_w, src_h, out_w, out_h):
    if not isinstance(size, int) or size < 2 or size > 8192 or size % 2:
        raise ValueError("Dimensions must be even integers from 2 through 8192")

if not 0 <= fisheye_strength <= 0.9:
    raise ValueError("fisheye_strength must be between 0 and 0.9")

crop_w, crop_h = float(src_w), float(src_h)
if crop_to_aspect:
    aspect = out_w / out_h
    if src_w / src_h > aspect:
        crop_w = src_h * aspect
    else:
        crop_h = src_w / aspect

left = (src_w - crop_w) / 2
top = (src_h - crop_h) / 2
payload = bytearray()
for y in range(out_h):
    v = y / (out_h - 1)
    if flip:
        v = 1 - v
    sy = top + v * (crop_h - 1)
    for x in range(out_w):
        u = x / (out_w - 1)
        if mirror:
            u = 1 - u
        sx = left + u * (crop_w - 1)
        cx, cy = (src_w - 1) / 2, (src_h - 1) / 2
        radius = (min(crop_w, crop_h) - 1) / 2
        dx, dy = sx - cx, sy - cy
        r2 = (dx * dx + dy * dy) / (radius * radius)
        scale = 1 - fisheye_strength * max(0.0, 1 - r2) ** 2
        payload.extend(struct.pack("<ff", cx + dx * scale, cy + dy * scale))

checksum = 0xCBF29CE484222325
for byte in payload:
    checksum = ((checksum ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

header = struct.pack(
    "<8s6I2Q", b"ICRMAP01", 48,
    src_w, src_h, out_w, out_h, 0, checksum, 0
)
path = Path(os.environ["COLOR_REMAP"])
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(header + payload)
print(f"Created {path}: {src_w}x{src_h} -> {out_w}x{out_h}")
PY
```

This generates the file once, not once per frame. A strength of `0` disables the
bulge; higher values strengthen it, up to `0.9`. Change the settings and rerun the
block to overwrite this sample map, then restart the sender to load it. No rebuild
or camera-plugin restart is needed.

Match `src_w` and `src_h` to the actual image at this processing step, including
any preceding resize. For the documented S56 stereo input, use 2560×1984 and
select its `head` streams instead of OAK's `face/color`. Real calibrated stereo
rectification needs an appropriate map for each eye.

## Start the transformed sender — client

In the **same client terminal**, run:

```bash
"$MEDIA_BRIDGE_SENDER" "${SENDER_CONNECTION[@]}" \
  --group face --stream face/color --track face/color \
  --gpu-step "rectify=$COLOR_REMAP" \
  --bitrate 15000000 --idr-frames 30 --camera-timeout 15 --seconds 3600
```

GPU processing precedes encoding and network transmission. On Thor, processed
CUDA rows use the encoder's pinned-input staging path; Orin retains direct
DMA-BUF submission. No LiveKit SDK patch is needed.

## View the result — host

In your prepared **host receiver terminal**, use the connection environment from
step 5 of the README. The RTP helper, if used, must also subscribe to `face/color`.
Keep the step 7 clock probe running for qualified PP2P measurements.

```bash
"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track face/color --display "$VIEWER_MODE" \
  --seconds 3600 --profiling on --clock-file "$HOME/media-bridge-results/clock.txt"
```

The video is already transformed when it reaches the host: do not add a second
`--gpu-step` to the receiver for this example. The map stays on the client and
does not need to be transferred to the host.

To return to ordinary video, restart the sender with `--gpu-step` omitted. The
published track remains `face/color`, so the viewer's track selection stays the
same.
