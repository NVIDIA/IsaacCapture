# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Video prefixes and per-clip saved boxes in the prepare stage."""

import json
from contextlib import closing

import numpy as np
import pytest

pytest.importorskip("cv2")

from inference.hand_detector_2d.saved_bbox import SavedBBoxDetector  # noqa: E402
from inference.media import _pyav_video  # noqa: E402
from inference.pipeline import pipeline_three_stage as ts  # noqa: E402
from inference.tests.pipeline.test_three_stage import _write_test_video  # noqa: E402


def _request(tmp_path, index, name):
    video = tmp_path / f"{name}.mp4"
    _write_test_video(video, count=9, fps=11.0)
    return ts.ClipRequest(index, name, str(video), None, str(tmp_path))


def _stage(detector):
    config = ts.StageConfig(
        hands=["left", "right"],
        use_perspective_cropping=False,
        camera_mode="sam3db_perspective",
        batch_size=2,
        smooth=True,
        crop_workers=1,
        max_seconds=0.5,
    )
    stage = ts.PrepareStage(detector, config, device="cpu")
    stage.stream_chunk_size = 2
    stage.pyav_threads = 1
    return stage


def _box(index):
    return np.array([30 + index, 36, 20], dtype=np.float32)


class _ChunkDetector:
    requires_full_clip = False
    writes_bbox_json = False

    def __init__(self):
        self.batches = []

    def run(self, image_ids, images_bgr, hands, output_paths_per_hand=None):
        assert len(image_ids) == len(images_bgr)
        self.batches.append(list(image_ids))
        return {key: {hands[0]: _box(int(key))} for key in image_ids}


class _ClipDetector:
    requires_full_clip = True
    writes_bbox_json = False

    def __init__(self):
        self.detected = 0
        self.finalized = []

    def detect_frames(self, images_bgr):
        start = self.detected
        self.detected += len(images_bgr)
        return [_box(i) for i in range(start, self.detected)]

    def finalize_detections(
        self,
        image_ids,
        detections,
        hands,
        image_size,
        *,
        frame_times=None,
        images_bgr=None,
    ):
        self.finalized.append((list(image_ids), frame_times))
        return {hands[0]: dict(zip(image_ids, detections, strict=True))}


@pytest.mark.parametrize(
    ("strategy", "detector_type", "passes"),
    [
        (ts.FrameStrategy.STREAM, _ChunkDetector, 1),
        (ts.FrameStrategy.CACHE_FRAMES, _ClipDetector, 1),
        (ts.FrameStrategy.REDECODE, _ClipDetector, 2),
    ],
)
def test_max_seconds_per_pass(tmp_path, monkeypatch, strategy, detector_type, passes):
    # Extra frames on the crop pass can be decoded and silently discarded.
    decode = _pyav_video.iter_video_chunks_pyav
    decoded = []

    def observe_chunks(*args, **kwargs):
        sizes = []
        decoded.append(sizes)
        with closing(decode(*args, **kwargs)) as chunks:
            for chunk in chunks:
                sizes.append(len(chunk[0]))
                yield chunk

    monkeypatch.setattr(_pyav_video, "iter_video_chunks_pyav", observe_chunks)
    detector = detector_type()
    stage = _stage(detector)
    if strategy == ts.FrameStrategy.REDECODE:
        stage.ram_cache_budget_bytes = 1
    clip = stage.run(_request(tmp_path, 0, "prefix"))
    assert clip.error is None, clip.error_traceback
    assert clip.frame_regime == strategy
    assert decoded == [[2, 2, 1]] * passes
    ids = [f"{i:06d}" for i in range(5)]
    assert clip.image_ids == ids
    assert clip.frame_times == pytest.approx({key: i / 11 for i, key in enumerate(ids)})
    assert [r["image_id"] for r in clip.records] == ids
    assert [r["output_bbx_xys"][0] for r in clip.records] == [30, 31, 32, 33, 34]
    assert clip.num_jobs == len(clip.crops) == 5
    if detector.requires_full_clip:
        assert detector.detected == 5
        assert detector.finalized == [(ids, clip.frame_times)]
    else:
        assert detector.batches == [ids[:2], ids[2:4], ids[4:]]


def test_saved_boxes_are_read_only_and_clip_local(tmp_path):
    # The input JSONs deliberately share the output directory.
    stage = _stage(SavedBBoxDetector(tmp_path))

    def check_clip(index, name, hand, x):
        path = tmp_path / name / f"{name}_{hand}_bbox.json"
        path.parent.mkdir()
        boxes = {"000004": [x, 36, 20], "000001": [x, 32, 20], "000005": [x, 34, 16]}
        original = json.dumps(boxes).encode()
        path.write_bytes(original)
        clip = stage.run(_request(tmp_path, index, name))
        assert clip.error is None, clip.error_traceback
        assert clip.frame_regime == ts.FrameStrategy.STREAM
        assert [(r["image_id"], r["real_hand_side"]) for r in clip.records] == [
            ("000001", hand),
            ("000004", hand),
        ]
        assert clip.num_jobs == len(clip.crops) == 2
        for r in clip.records:
            np.testing.assert_array_equal(r["output_bbx_xys"], boxes[r["image_id"]])
        assert path.read_bytes() == original
        assert list(path.parent.glob("*_bbox.json")) == [path]

    check_clip(0, "first", "left", 30)
    missing = stage.run(_request(tmp_path, 1, "missing"))
    assert missing.error_stage == "prepare"
    assert "no matching bbox files" in missing.error
    check_clip(2, "next", "right", 60)


def test_run_only_backend_sees_prefix_once_without_time_keyword(tmp_path):
    detector = _ChunkDetector()
    detector.requires_full_clip = True
    stage = _stage(detector)
    clip = stage.run(_request(tmp_path, 0, "whole"))
    assert clip.error is None, clip.error_traceback
    assert detector.batches == [[f"{i:06d}" for i in range(5)]]
    assert clip.frame_regime is ts.FrameStrategy.FULL_DECODE
    stage.config.max_seconds = 0.001
    short = stage.run(_request(tmp_path, 1, "short"))
    assert short.error_stage == "prepare" and "no frames" in short.error
    assert len(detector.batches) == 1


def test_saved_boxes_validate_only_requested_hand_and_processed_frames(tmp_path):
    request = _request(tmp_path, 0, "single")
    folder = tmp_path / "single"
    folder.mkdir()
    (folder / "single_left_bbox.json").write_text(
        '{"000000": [20, 24, 10], "000005": [1, 2, 0]}'
    )
    (folder / "single_right_bbox.json").write_text("[]")
    stage = _stage(SavedBBoxDetector(tmp_path))
    stage.config.hands = ["left"]
    clip = stage.run(request)
    assert clip.error is None and len(clip.crops) == 1
    stage.config.max_seconds = None
    invalid = stage.run(request)
    assert invalid.error_stage == "prepare" and "000005" in invalid.error
