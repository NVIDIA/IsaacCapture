# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""CPU-only checks for source-frame overlays after three-stage inference."""

from unittest.mock import call, patch

import cv2
import numpy as np
import pytest

from inference import video_io
from inference.pipeline import pipeline_three_stage as ts
from inference.visualization import overlay
from inference.visualization.three_stage import render_prepared_clip


@pytest.fixture
def clip(tmp_path):
    ids = ["000010", "000011", "000012"]
    return ts.PreparedClip(
        request=ts.ClipRequest(0, "clip", "clip.mp4", None, str(tmp_path)),
        out_dir=tmp_path / "clip",
        width=80,
        height=48,
        image_ids=ids,
        intrinsics_per_image={fid: np.eye(3) for fid in ids},
        bboxes_per_image={
            ids[0]: {"left": [20, 24, 24]},
            ids[2]: {"right": [60, 24, 24]},
        },
    )


def _config(**flags):
    return ts.StageConfig(
        hands=["left", "right"],
        use_perspective_cropping=False,
        camera_mode="sam3db_perspective",
        batch_size=2,
        smooth=False,
        no_mesh=True,
        **flags,
    )


@patch.object(overlay, "render_clip")
@patch.object(video_io, "read_video_frames_batched")
def test_no_output_skips_decoder_and_renderer(decoder, renderer, clip):
    render_prepared_clip(clip, {}, None, _config())
    decoder.assert_not_called()
    renderer.assert_not_called()
    assert not clip.out_dir.exists()


@patch.object(video_io, "read_video_frames_batched")
def test_sparse_hands_on_truncated_in_memory_frames(decoder, clip):
    def prediction(x):
        return {
            "transl": np.zeros(3),
            "poses": np.zeros((25, 3, 3)),
            "pred_keypoints_2d": np.tile([x, 0.0], (25, 1)),
        }

    shades = [16, 64, 112, 160]
    clip.request.frames = [np.full((48, 80, 3), v, np.uint8) for v in shades]
    results = {
        "left": {"000010": prediction(-0.25)},
        "right": {"000012": prediction(0.25)},
    }
    render_prepared_clip(clip, results, None, _config(save_images=True))
    decoder.assert_not_called()

    # Both red bbox centers and white joints have a high red channel after JPEG.
    for folder, suffix, xs in (
        ("bbox_viz", "bbox", [20, 60]),
        ("fullimg_overlay", "fullimg", [14, 66]),
    ):
        paths = sorted((clip.out_dir / folder).glob("*.jpg"))
        assert [p.stem for p in paths] == [f"{fid}_{suffix}" for fid in clip.image_ids]
        for i, path in enumerate(paths):
            image = cv2.imread(str(path))
            assert image.shape == (48, 80, 3)
            assert abs(int(image[-1, 0, 0]) - shades[i]) < 12
            assert (image[24, xs, 2] > 200).tolist() == [i == 0, i == 2]


def _batches(count):
    for i in range(count):
        yield [(str(i), i)]


@patch.object(overlay, "render_clip")
@patch.object(video_io, "read_video_frames_batched")
def test_video_decode_is_lazy_and_closes_independent_readers(decoder, renderer, clip):
    streams = [_batches(4), _batches(4)]
    decoder.side_effect = streams
    render_prepared_clip(clip, {}, None, _config(save_videos=True))
    assert renderer.call_args.kwargs["save_videos"]
    frames = renderer.call_args.kwargs["frames"]
    assert len(frames) == 3
    decoder.assert_not_called()

    bbox, full = iter(frames), iter(frames)
    assert next(bbox) == next(full) == 0
    assert decoder.call_args_list == [call("clip.mp4", batch_size=1, max_frames=3)] * 2
    bbox.close()
    assert next(streams[0], None) is None
    assert list(full) == [1, 2]
    assert next(streams[1], None) is None


@patch.object(overlay, "render_clip")
@patch.object(video_io, "read_video_frames_batched")
def test_short_decode_reports_missing_frames(decoder, renderer, clip):
    decoder.return_value = _batches(2)
    render_prepared_clip(clip, {}, None, _config(save_images=True))
    message = r"clip\.mp4: overlay decoded 2 frames, expected 3"
    with pytest.raises(RuntimeError, match=message):
        list(renderer.call_args.kwargs["frames"])
