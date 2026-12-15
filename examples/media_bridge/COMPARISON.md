<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Split-stack validation — 2026-12-15

Hardware: the same Orin and S56 stereo cameras, Argus devices 0/1, mode 0,
2560×1984 per eye at 30 fps; receiving host uses an RTX PRO 6000 Blackwell.
Tests used the office Ethernet network. Encoders targeted 15 Mbps per eye.

| Path | Observation | Measurement boundary |
| --- | --- | --- |
| Media bridge TCP, H.264, NVDEC, CameraHost and test viewer | 752 stereo sets in a 25-second viewer run; 30.00–30.21 fps reporting intervals; no skipped sets | CameraReader delivery and window submission |
| Media bridge LiveKit/RTP, H.264, same receiver and viewer | 752 stereo sets; 29.75–30.25 fps intervals; no skipped sets | CameraReader delivery and window submission |
| Media bridge TCP, HEVC, NVDEC, CameraHost and test viewer | 752 stereo sets; 30.00–30.28 fps intervals; no skipped sets | CameraReader delivery and window submission |
| Current `examples/camera_streamer`, HEVC, TCP | 900 stereo bundles; 30.025 fps after excluding the first 60 bundles | Complete AVS1 bundles received on host; no decoder/viewer |

The standalone camera_streamer sender was built from this stack's base revision,
using its existing multiprocess Argus build option. Its host test read complete
AVS1 records. Mean sender capture-ready-to-enqueue time was 9.40 ms after the
initial 60 bundles. This is a local sender interval, not network or optical latency.

**These checks establish working throughput, not equivalent end-to-end latency.**
The running camera plugin used manual exposure/gain, while camera_streamer used
its automatic sensor controls. The first bridge runs also used H.264 rather than
HEVC. The camera_streamer check did not include its decoder or display consumer.
Those differences prevent a fair latency or image-quality ranking.

The new test viewer's approximately 0.15–0.21 ms local handoff values cover
receiver publication to CameraReader acquisition only. They exclude capture,
encoding, networking, decoding and display scanout. They must not be compared
with the earlier 100–150 ms optical results or treated as PP2P.

TCP and LiveKit sender restarts were also tested while keeping the receiver and CameraReader
viewer alive. The published camera returned automatically and resumed 30 fps;
the viewer completed without restarting.

## Complete the comparison

1. Match sensor mode, exposure/gain, scene, HEVC bitrate, GOP and power settings.
2. Run the media bridge receiver plus CameraReader viewer, then the standalone
   camera_streamer receiver plus its CUDA IPC display consumer, one at a time.
3. Use an ABBA order on the same Orin, host, cable and display. Save all process
   logs and source revisions. Confirm both sustain 30 fps before measuring latency.
4. Capture the physical flashing source and the displayed image in the same
   high-speed recording. Report optical latency separately from component timings.

The existing Argus camera owner was stopped only for the standalone throughput
check and restored afterward. No driver or daemon configuration was changed.
