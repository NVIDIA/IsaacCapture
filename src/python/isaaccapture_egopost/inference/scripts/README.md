<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: LicenseRef-OpenMDW-1.1
-->

# `run_egohand_inference_pipeline.py`

End-to-end EgoHand inference on video files, run directly on decoded video
frames: 2D hand bounding boxes, from either the optional RT-DETR detector
or precomputed bounding-box files, feed `EgoHandPredictor` inference against
an EgoHand checkpoint; the model type is
auto-detected from the checkpoint, no flag needed.

For overlapping work across multiple videos on CUDA, see the
[three-stage queue entrypoint](#three-stage-video-queues).
Both commands run [EgoHand v1 mono](../inference-v1-mono/README.md).

`inference/docker/egohand_inference.sh` is a thin wrapper around this script for
running it in a container -- see `inference/docker/README.md` for the
Docker-specific flags (`--image`, `--ckpt`, etc.) and which of the flags
below it hardcodes.

## Usage

Single video with live RT-DETR detection:
```bash
python inference/scripts/run_egohand_inference_pipeline.py \
    --input /path/to/video.mp4 \
    --output_dir outputs/infer_video/ \
    --intrinsics_json /path/to/intrinsics.json \
    --bbox_detector_config inference/hand_detector_2d/configs/rtdetr.yaml
```

Folder of MP4s:
```bash
python inference/scripts/run_egohand_inference_pipeline.py \
    --input /path/to/videos/ \
    --output_dir outputs/infer_video/ \
    --intrinsics_json /path/to/intrinsics.json \
    --bbox_detector_config inference/hand_detector_2d/configs/rtdetr.yaml
```

Reading precomputed bboxes in two stages (see
`inference/hand_detector_2d/scripts/README.md`). First generate source-frame
boxes with pixel-aspect rectification explicitly disabled:
```bash
python inference/hand_detector_2d/scripts/run_hand_detector.py \
    --input /path/to/video.mp4 \
    --output_dir /path/to/bboxes/ \
    --bbox_detector_config inference/hand_detector_2d/configs/rtdetr.yaml \
    --intrinsics_json /path/to/intrinsics.json \
    --no-rectify_pixel_aspect_ratio
```

Then run inference with perspective cropping. The bbox input path is read from
`saved_bboxes.yaml` (`saved_bbox_path: "${BBOX_DIR}"`), with `${BBOX_DIR}`
resolved from the environment at load time:
```bash
BBOX_DIR=/path/to/bboxes python inference/scripts/run_egohand_inference_pipeline.py \
    --input /path/to/video.mp4 \
    --bbox_detector_config inference/hand_detector_2d/configs/saved_bboxes.yaml \
    --output_dir outputs/infer_video/ \
    --intrinsics_json /path/to/intrinsics.json \
    --perspective_cropping
```

Keep `--no-rectify_pixel_aspect_ratio` in the first stage to match the source
images used by live detection with perspective cropping. Without it,
rectification can change detections when it resizes the input, although saved
boxes are still mapped back to source coordinates. With the supplied NVIDIA
calibration, rectification is a no-op. Perspective cropping uses source-frame
boxes and supports distorted cameras.
Standard pinhole cropping can omit `--perspective_cropping` if pixel-aspect
settings match the detector pass. Saved source-frame boxes cannot be used with
full-image undistortion; that mode requires a live detector.

Every example above omits `--egohand_ckpt` to use the default HF-downloaded
checkpoint; pass it explicitly (`--egohand_ckpt /path/to/checkpoint.ckpt`) to
use a local one instead.

Metric output depends on the intrinsics in every camera mode: the predicted
camera is converted to a translation with `compute_transl_full_cam(pred_cam,
bbx_xys, K)`, so depth scales with `fx`. Without `--intrinsics_json`,
this falls back to `estimate_K`'s `focal = max(W, H)`, which puts every hand
at the wrong distance whenever the true focal differs from that heuristic --
invisibly, because the overlay renders through the same wrong
`K`. Checkpoints trained with `camera_mode: sam3db_perspective` also feed `K`
to the network, so a wrong one perturbs the prediction as well; those get an
explicit warning when `--intrinsics_json` is omitted.

## Three-stage video queues

`run_egohand_three_stage.py` keeps the models resident and overlaps work on
different videos: preparing hand crops, running the model head, and reconstructing
and exporting hands. Use `run_egohand_inference_pipeline.py` for a single file,
an ordinary folder, or explicit frame batching. The queue optimizes throughput,
not the latency or memory footprint of a single long recording.

Example `queue.json` (paths are relative to the working directory):

```json
{
  "items": [
    {"name": "take_a", "video": "in/take_a.mp4", "intrinsics": "cam_a.json", "out_root": "out"},
    {"name": "take_b", "video": "in/take_b.mp4", "intrinsics": "cam_b.json", "out_root": "out"}
  ]
}
```

Put driver options before `--` and inference options after it:

```bash
python inference/scripts/run_egohand_three_stage.py \
    --queue queue.json --mode thr --summary out/queue_summary.json \
    -- --bbox_detector_config inference/hand_detector_2d/configs/rtdetr.yaml \
    --perspective_cropping --dtype bfloat16 --postprocessing_qc
```

- Start with `--mode thr` (default). Threads share one model and pass head
  tensors directly between CUDA streams. Use `serial` to debug without overlap.
- `--mode proc` runs each stage in a separate process on the selected device.
  It can help when Python work in different stages competes for the interpreter,
  but adds startup and transfers: crops go through `--shm_root` (default
  `/dev/shm`) and head outputs go through host memory. Benchmark your queue
  before switching. CUDA MPS may help concurrent processes; the driver does
  not start MPS. With the default `--trim_models`, the SOMA process skips
  the backbone at load time.

Each item writes to `<out_root>/<video_stem>/`.
The summary lists item status and stage timings. Exit codes are `0` for
success, `3` for a completed queue with failed items, `2` for invalid arguments
or configuration, and `1` for an aborted run.

| Option | Queue behavior |
| --- | --- |
| `--backbone_compile` | `off` (default), `block` or `whole`, as in the original pipeline. Put this and the other `--backbone_*` options **before** `--`. The release profile only supports `off`. |
| `--backbone_bf16_weights`, `--backbone_warmup` | Optionally cast matrix weights once (requires `--dtype bfloat16`). Compiled backbones warm up before the queue starts unless `--no-backbone_warmup` is set. |
| `--input`, `--output_dir`, `--intrinsics_json` | The queue supplies `video` and `out_root`. A per-item `intrinsics` overrides shared `--intrinsics_json`. Perspective crops and QC require calibration for each video. |
| `--background_model_load` | Applies only to the original pipeline. Queue workers load and warm models once before taking requests. |
| `--bbox_detector_config` | Use live RT-DETR or [saved boxes](../hand_detector_2d/README.md#use-your-own-detector-or-ground-truth-boxes). Set `BBOX_DIR` and select `inference/hand_detector_2d/configs/saved_bboxes.yaml` to skip detection. Different videos cannot share a stem under one saved-box root. |
| `--max_seconds N` | Process the first `int(N * fps)` frames of each video, including both decode passes when needed. Only that prefix contributes to live tracking and smoothing. |
| `--postprocessing_qc`, `--qc_max_bad_frac` | Evaluate both hands after postprocessing. A `drop` verdict does not delete predictions. |
| `--per_frame_results`, `--save_npzs` | The former replaces the clip-level files with individual result files. The latter adds full SOMA files, independently of the chosen layout. |
| `--perf_output` | One aggregate JSON for successful videos, written at queue completion. Omit for per-video `perf.json` (required with `--claim_dir`). Timings overlap; do not sum them to estimate queue throughput. |
| `--save_videos`, `--save_images` | Opt in to MP4 and/or JPG overlays in the full runtime. The default is no rendering; `--no_save_videos` is accepted. The renderer reopens the source for each view instead of keeping the decoded video in RAM. |
| `--no_mesh`, `--draw_skeleton`, `--save_crop_overlays` | Apply to requested overlays. Crop overlays need standard pinhole crops and at least one output format. Mesh overlays require a pinhole camera. |
| `--frame_batch_size`, non-CUDA devices | Not supported by this driver. `--batch_size` controls model inputs, not video segmentation. |
| Camera correction | Use `--perspective_cropping` for distorted inputs. Full-frame undistortion and pixel-aspect correction that would resize the raster require the original pipeline. |

Use distinct output directories per video. Choose a fresh `out_root` when
switching to per-frame results or rerunning after frame exports or overlays.
The queue rejects these conflicts to avoid mixing old frames with a shorter
or sparser run.

### Sharing a queue between workers

Omit `--claim_dir` for a single driver, even in `proc` mode. To split work
across several driver instances, give them the same ordered queue and the
same fresh `--claim_dir` for that run. Each worker needs a unique, unused
`--summary` path, or let the driver generate one.

A `.claim` file records a queue index **when claimed**, not when completed.
Reusing the directory skips all previously claimed indices, including failed
and aborted items. Use a new directory for every rerun, even with the same
videos. To retry failures only, build a new queue from the worker summaries
and check for missing items. Never clear claims while workers are running.

### Three-stage memory limits

In `serial` and `thr` modes, each reported video (including failures) triggers
`malloc_trim(0)` when the process allocator exposes it. Every fifth video also
runs a full Python GC before trimming, to release cyclic owners of native
buffers. This reduces unused CPU heap retention across a long queue; it does
not free live buffers or bound a single clip's memory. Unsupported allocators
skip trimming. Cleanup runs on the caller's thread before the completion
callback; in `thr` mode the other stages can continue running. `proc` mode is
unchanged.

The queue hands off a **whole clip** from Stage 1 to Stage 2. Once the crops
are ready, Stage 1 can prepare the next video while Stage 2 runs the model on
the current one. The model takes batches, but the queue retains the clip's
crops until the head is done. This is a scheduling choice, not a requirement
of tracking. Turning off tracking or reading saved boxes does not remove it.

The summary's `frame_strategy` describes source frames only.
`STREAM` finalizes independent boxes in each decoded chunk.
With whole-clip tracking, `CACHE_FRAMES` retains up to 4 GiB of source frames;
`REDECODE` reads the source again after the boxes are final. These correspond
to `A`, `B`, `C` in the original `frame_regime` field. A custom detector with
only `run()` and no chunking contract still receives all frames at once.

Each valid hand adds a 256 × 256 × 3 uint8 crop (192 KiB). Ten minutes at
30 fps with two hands in every frame is 36,000 crops, about 6.6 GiB before
metadata, other videos in flight, and Stage 3 geometry. `proc` also needs
space under `--shm_root`. The source frame budget does not bound total RAM,
shared memory or VRAM. Reducing `--batch_size` does not limit the crop list.

**Do not split a continuous recording into independent queue items if you
need whole-clip results.** Suppose the hand is missing in frame 64. With
frames 63 and 65 available, the tracker can interpolate the box. If the
first item ends at frame 64, it cannot see frame 65 and can use a different
box, changing the crop fed to the model. Filtering 3D poses separately
also changes the neighboring samples available to the smoother at the cut.

For long videos, [generate boxes separately](#usage) with `run_hand_detector.py`
and use `saved_bboxes.yaml` with `run_egohand_inference_pipeline.py --frame_batch_size 128`.
This limits decoded images and crops while retaining complete tracks and
whole-clip 3D smoothing. Result arrays still grow with the recording. Set
`--max_seconds` only to process a prefix, not to segment the entire video.

## Arguments

### Required

| Flag | Description |
| ---- | ----------- |
| `--input` | MP4 file or folder of MP4 files |
| `--output_dir` | Output root; per-video results go into `<output_dir>/<video_stem>/` |
| `--bbox_detector_config` | Path to a bbox detector config YAML. `main()` raises if this is omitted. Supports `${ENV_VAR}` substitution for per-video paths (e.g. `saved_bboxes.yaml`'s `${BBOX_DIR}`). `rtdetr` (live detection) or `saved_bboxes` (read precomputed JSONs) -- full schema for both in `inference/hand_detector_2d/scripts/README.md#bbox-detector-config-yaml-schema` |
| `--intrinsics_json` | Camera calibration in the [shared JSON format](../../README.md#camera-input-formats). Required with `--perspective_cropping`. Omitting it falls back to an estimated focal length and reduces 3D accuracy -- see [known limitation](../../README.md#known-limitation-running-without-calibration) |

### Detection

| Flag | Default | Description |
| ---- | ------- | ----------- |
| `--hand` | `both` | `left`, `right`, or `both` |

With `saved_bboxes`, keep the input JSONs in source pixels. If the original
pipeline rectifies non-square pixels, the detector wrapper maps these boxes
into model coordinates in memory. Only live detector outputs are rewritten
in source coordinates. Use a separate output root to keep predictions and
source annotations easy to distinguish.

### Camera / geometry

| Flag | Default | Description |
| ---- | ------- | ----------- |
| `--perspective_cropping` | off | Project each detected hand region into a virtual pinhole view using `--intrinsics_json` |
| `--rectify_pixel_aspect_ratio` / `--no-rectify_pixel_aspect_ratio` | on | For calibrations with `fx != fy`, resize each frame (and adjust its intrinsics) to what a square-pixel sensor of focal `max(fx, fy)` would have captured, before detection/inference -- EgoHand hand checkpoints are trained only on square-pixel cameras. No effect with `--perspective_cropping` or when `fx == fy`. Overlays, bbox JSONs and 3D outputs are all expressed in the original frame. For PINHOLE input, when pixel-aspect correction is applied, per-frame files written by `--save_npzs` retain `pred_keypoints_2d` normalized relative to the crop in the corrected image. See the warning below `--bbox_detector_config`/`--output_dir` if using `saved_bboxes` |

### Model / compute

| Flag | Default | Description |
| ---- | ------- | ----------- |
| `--egohand_ckpt` | resolved via `nvidia/EgoHand-v1` on HF | EgoHand checkpoint (`.ckpt`) or an inference-weights export folder written by `inference/scripts/export_inference_weights.py` (`model.safetensors` + `config.json`); downloads `--egohand_ckpt_hf_path` from [huggingface.co/nvidia/EgoHand-v1](https://huggingface.co/nvidia/EgoHand-v1) and caches locally if not given |
| `--background_model_load` / `--no-background_model_load` | on | Load the EgoHand model on a worker thread while frames are decoded and 2D boxes detected; the first forward waits for it. Pass `--no-background_model_load` to load synchronously before detection |
| `--egohand_ckpt_hf_path` | `egohand_s060000.ckpt` | Filename within `nvidia/EgoHand-v1` to fetch for `--egohand_ckpt`'s default. Only consulted when `--egohand_ckpt` is not given -- lets you pick a different HF-hosted checkpoint without a local copy or a code change |
| `--batch_size` | `32` | Batch size for EgoHand inference. RT-DETR takes its own batch size via the `rtdetr_config.batch_size` key in the detector YAML |
| `--backbone_compile` | `off` | `block` compiles each DINOv3 transformer block; `whole` compiles the backbone as one graph. Both use deterministic Inductor options for full inference batches only. Training, gradient-enabled calls and partial batches stay eager. Compilation may cost more than it saves on short runs. Validate compiled results against eager before relying on them downstream. The release profile only supports `off`. |
| `--soma_batch_size` | `0` | Run the SOMA hand layer once per this many crops instead of once per `--batch_size` batch (padded to this size). Must be `0` or at least `--batch_size` (e.g. `512`). Changes only float32 batched-product reduction order |
| `--device` | `cuda` | Torch device |
| `--dtype` | `float32` | `float32`, `float16`, or `bfloat16` |
| `--mhr_presorted_sparse` / `--no-mhr_presorted_sparse` | on | Build the MHR pose-corrective sparse matrix once, coalesced, at model load instead of sorting it on every SOMA call (works around NVIDIA/cccl#5297 in CUDA 13.0 builds on sm_90+ GPUs). Pass `--no-mhr_presorted_sparse` to keep the TorchScript forward |

### Postprocessing

| Flag | Default | Description |
| ---- | ------- | ----------- |
| `--postprocessing_smooth` / `--no-postprocessing_smooth` | on | Adaptively smooth SOMA rotations, camera translation and shape using video timestamps; rebuild joints and vertices and re-project 2D keypoints through the original camera. Filtering spans the complete clip before QC and export, including across `--frame_batch_size` boundaries. Missing predictions and large timestamp gaps split tracks. See `inference/postprocessing/adaptive_smoothing.py`. Distinct from bbox tracking, which processes the 2D boxes before inference |
| `--postprocessing_qc` / `--no-postprocessing_qc` | off | Run 3D quality control once per complete video and write `quality_control.json`. Predictions and overlays are kept even when QC reports `drop=true`. Requires `--hand both` and `--intrinsics_json`. See the [postprocessing README](../postprocessing/README.md) |
| `--qc_max_bad_frac` | `0.02` | Allowed fraction of flagged frame-hands for QC, in `[0, 1]` (default: up to 2%). Coverage checks always apply. Only used with `--postprocessing_qc` |
| `--soma_hand_assets` | resolved via `soma.get_assets_dir()` | SOMAHand asset folder; downloads from [huggingface.co/nvidia/SOMA-X](https://huggingface.co/nvidia/SOMA-X) and caches locally if not given |

### Output control

| Flag | Default | Description |
| ---- | ------- | ----------- |
| `--no_save_videos` | off (videos saved) | Skip `.mp4` overlay outputs |
| `--no_mesh` | off | Skip mesh rendering in overlays. Mesh overlays support PINHOLE input |
| `--save_crop_overlays` | off | Save `crop_overlay_<hand>.mp4` (and images, per `--save_images`). Mainly a debugging aid for bbox/crop alignment -- the crop window follows each frame's raw detected bbox, which `--postprocessing_smooth` never touches, so it can look jittery even though the mesh/pose inside it is smoothed. `bbox_viz.mp4`/`fullimg_overlay.mp4` are unaffected either way. Only for PINHOLE input without `--perspective_cropping` |
| `--draw_skeleton` / `--no-draw_skeleton` | on | Draw the 2D joint skeleton overlay |
| `--save_images` | off | Save per-frame `.jpg` outputs |
| `--save_npzs` | off | Save per-frame full SOMA `.npz` outputs |
| `--per_frame_results` | off | Write one result `.npz` per frame under `<video>/<hand>/results/` (legacy layout). Default: a single `<video>/<hand>_results.npz` per hand for the whole clip |
| `--perf_output` | `<output_dir>/<video_stem>/perf.json` | Where to write perf metrics JSON |

### Long-video / memory

| Flag | Default | Description |
| ---- | ------- | ----------- |
| `--max_seconds` | none (full video) | Limit inference to the first N seconds of each video |
| `--frame_batch_size` | none (single batch = whole clip) | Stream video in batches of this many frames to limit decoded-image memory. **Disables overlay rendering when set** because batch images are released after inference. Predictions are retained for the complete clip; adaptive smoothing also retains bboxes and cameras and runs once after all batches, before QC and exports. With live RT-DETR `bbox_smoothing: true`, this option is rejected because bbox filtering must finish before cropping. With `bbox_smoothing: false` and `tracking: true`, tracking runs independently within each batch. For whole-clip tracking with bounded decoding memory, generate boxes with `run_hand_detector.py` first and use `saved_bboxes.yaml` for reconstruction. |

## Exit codes

| Code | Description |
| ---- | ----------- |
| `0` | Success |
| `1` | Runtime failure, such as GPU failure, codec failure, and other unexpected errors |
| `2` | Invalid inputs, such as invalid arguments, input video not found, read-only output folder, invalid camera intrinsics or detector config |

## Output layout

```
<output_dir>/
  <video_stem>/
    <video_stem>_left_bbox.json      # written only by a live (non-saved_bboxes) detector backend
    <video_stem>_right_bbox.json
    left_results.npz                  # SOMA, whole-clip (or --per_frame_results layout)
    right_results.npz
    quality_control.json             # only with --postprocessing_qc
    bbox_viz.mp4                      # unless --no_save_videos
    crop_overlay_left.mp4             # only with --save_crop_overlays (only for PINHOLE input without --perspective_cropping)
    crop_overlay_right.mp4            # only with --save_crop_overlays (only for PINHOLE input without --perspective_cropping)
    fullimg_overlay.mp4
    perf.json                         # unless --perf_output overrides the path
```

### Result arrays

`left_results.npz` and `right_results.npz` contain the following arrays. `N`
is the number of predictions for that hand, not the video length; use
`frame_names[i]` to locate row `i` in the source video. Missing predictions
are omitted, so the two hands may have different frame lists. An empty hand
file contains only `num_frames=0` and an empty `frame_names` array.

| Array | Shape | Meaning and units |
| --- | --- | --- |
| `num_frames` | scalar | Number of saved predictions. |
| `frame_names` | `(N,)` | Zero-based source frame IDs, stored as strings. |
| `hand_poses` | `(N, 25, 3, 3)` | Joint rotation matrices in the SOMA pose convention. |
| `identity_coeffs` | `(N, 20)` or `(N, 5)` | Dimensionless SOMA or MHR identity coefficients. |
| `global_scale` | `(N,)` | Dimensionless uniform scale. |
| `scale_params` | `(N, 26)` | Optional MHR scale parameters. |
| `vertices` | `(N, Vh, 3)` | Wrist-relative mesh vertices, metres; `Vh` depends on the hand model. |
| `joints` | `(N, 25, 3)` | Wrist-relative SOMA-25 joint positions, metres. |
| `cam_t` | `(N, 3)` | Wrist translation in camera coordinates, metres. |
| `pred_kp2d_crop_presence` | `(N, 25)` | Optional model score in `[0, 1]` for each joint being inside the model crop. |
| `pred_kp2d_sigma` | `(N, 25, 2)` | Optional RLE uncertainty scales for x/y in normalized model-crop coordinates; one unit is the crop side length. |

Geometry uses camera axes: x right, y down, z forward. Camera-space joints
are `joints + cam_t[:, None, :]`; perspective-cropped predictions are already
rotated back to the source camera axes. The SOMA-25 order is wrist `0`, thumb
`1–4`, index `5–9`, middle `10–14`, ring `15–19`, and little finger `20–24`,
with each finger ordered from base to tip. See the exact hierarchy in
[`soma_constants.py`](../postprocessing/soma_constants.py).

The two optional joint signals come from the direct 2D head and remain raw
even when pose smoothing is enabled. Sigma describes the model crop (the
virtual crop with perspective cropping), not source pixels or smoothed 3D
positions. Neither field is calibrated 3D confidence or an occlusion label:
an occluded joint can still have high crop presence. Checkpoints without the
2D head omit both fields; no confidence values are fabricated.

`--per_frame_results` writes the same prediction fields without the leading
`N` axis; frame IDs are in filenames rather than `frame_names`.
`--save_npzs` additionally writes full SOMA files. Their joint signals have
shapes `(1, 25)` and `(1, 25, 2)`; `pred_projection_valid` is a `(1, 25)`
boolean mask for geometrically valid 2D projection, not visibility.
