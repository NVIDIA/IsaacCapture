<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Host GPU transform sample

Use the host rectification kernel to mirror, flip and change the aspect ratio of
received video. This sample generates an `ICRMAP01` lookup table: each output
pixel specifies where to sample the decoded input. It demonstrates image
transformation, **not calibrated lens correction or stereo rectification**.

## Before starting

Complete the [host GPU processing setup](README.md#optional-gpu-processing-after-encoding)
and the README's network setup. Keep the client camera plugin and sender running;
for LiveKit RTP, also keep the host RTP helper running. Run the commands below in
the **host receiver terminal**, with `RECEIVER_CONNECTION` already configured
from step 5. Stop the previous viewer before starting its replacement.

The sample assumes the OAK stereo configuration's **1280×800 decoded input per
eye**. If your camera or sender processing produces another size, change `src_w`
and `src_h` below to match it. Output dimensions must be even, from 2 through
8192. Python 3's standard library is sufficient; no OpenCV or NumPy is needed.

## Generate the map on the host

This configuration mirrors horizontally, flips vertically, and stretches each
eye to **1280×720 (16:9)**. Both eyes can use the same synthetic transform.
Real calibrated stereo correction requires the appropriate map for each eye.

```bash
export LEFT_REMAP="$HOME/media-bridge-remaps/oak-transform.icrmap"
export RIGHT_REMAP="$LEFT_REMAP"

python3 - <<'PY'
import os
import struct
from pathlib import Path

src_w, src_h = 1280, 800
out_w, out_h = 1280, 720
mirror = True
flip = True
crop_to_aspect = False

for size in (src_w, src_h, out_w, out_h):
    if not isinstance(size, int) or size < 2 or size > 8192 or size % 2:
        raise ValueError("Dimensions must be even integers from 2 through 8192")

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
        payload.extend(struct.pack("<ff", sx, sy))

checksum = 0xCBF29CE484222325
for byte in payload:
    checksum = ((checksum ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

header = struct.pack(
    "<8s6I2Q", b"ICRMAP01", 48,
    src_w, src_h, out_w, out_h, 0, checksum, 0
)
path = Path(os.environ["LEFT_REMAP"])
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(header + payload)
print(f"Created {path}: {src_w}x{src_h} -> {out_w}x{out_h}")
PY
```

The file is generated once, not once per frame. Rerunning the block overwrites
this sample file. Stop the receiver before regenerating it, then restart the
receiver to load the new map.

## Display the transformed stereo pair

In the **same host terminal**, run this complete receiver command. Keep the
README's step 7 clock probe running for qualified PP2P measurements.

```bash
export IC_DIR="$HOME/IsaacCapture"
export MEDIA_BRIDGE_RECEIVER="$IC_DIR/build-media-bridge/examples/media_bridge/receiver/media_bridge_receiver"

"$MEDIA_BRIDGE_RECEIVER" "${RECEIVER_CONNECTION[@]}" \
  --publisher client-camera --track head/left --track head/right \
  --stereo head/left,head/right --display gpu-ipc --seconds 3600 \
  --gpu-step "head/left:rectify=$LEFT_REMAP" \
  --gpu-step "head/right:rectify=$RIGHT_REMAP" \
  --profiling verbose --clock-file "$HOME/media-bridge-results/clock.txt"
```

Use `--display gpu` instead of `gpu-ipc` for display within the receiver process.
Add `--track face/color` to display an OAK colour view alongside the stereo pair;
the per-eye steps leave that view unchanged. Do not apply this 1280×800 map to the
1280×720 colour stream.

Processing runs after GPU decode and stereo pairing, before display or CUDA IPC
export. The transformed pixels stay on the GPU. The verbose PP2P report includes
a GPU-processing contributor. No client rebuild, camera restart or LiveKit SDK
patch is needed for changes to this map.

## Try other transforms

Edit the generator settings, rerun it, then restart the receiver:

| Effect | Settings |
| --- | --- |
| Horizontal mirror | `mirror = True`, `flip = False` |
| Vertical flip | `mirror = False`, `flip = True` |
| Rotate 180° | `mirror = True`, `flip = True` |
| Stretch to 16:9 | `out_w, out_h = 1280, 720`, `crop_to_aspect = False` |
| Center crop to 16:9 without stretching | `out_w, out_h = 1280, 720`, `crop_to_aspect = True` |
| Identity (unchanged picture) | `mirror = False`, `flip = False`, `out_w, out_h = src_w, src_h` |

Flip/mirror settings combine with either aspect-ratio choice. Stretching changes
object proportions; cropping removes content at the edges. These remaps use
bilinear sampling; for substantial image reduction, the separate
`box-downscale` step provides box filtering.

The transforms affect pixels within each eye; they do **not** exchange left and
right tracks. Horizontal mirroring reverses stereo disparity, so this is a
desktop demonstration, not a calibrated XR viewing configuration.

To return to the ordinary view, restart the receiver with both `--gpu-step`
arguments omitted. The sender and its transmitted video remain unchanged.
