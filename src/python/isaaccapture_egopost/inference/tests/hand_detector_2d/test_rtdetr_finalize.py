# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""RT-DETR clip finalization and legacy frame-batch compatibility."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from inference.hand_detector_2d.configs import (
    DetectorConfigError,
    validate_detector_config,
)
from inference.hand_detector_2d.rtdetr.bbox_smoothing import BBoxSmoothingConfig
from inference.hand_detector_2d.rtdetr.detector import (
    RTDetrHandBBoxDetector,
    boxes_from_detections,
    boxes_from_tracks,
)
from inference.hand_detector_2d.rtdetr.onnx_model import Detection

_IDS = ["9", "10", "21"]
_HANDS = ["left", "right"]
_SIZE = (200, 100)
_IMAGES = [np.zeros((*_SIZE[::-1], 3), np.uint8) for _ in _IDS]
_TIMES = {"21": 0.11, "9": 0.0, "10": 0.04}
# After a gap the label flips, but overlap still favors the original left track.
_DETS = [
    [Detection("left_hand", 1, 0.9, (10, 10, 30, 30))],
    [],
    [Detection("right_hand", 2, 0.9, (26, 10, 46, 30))],
]


@pytest.mark.parametrize("params", [[], False, 0, ""])
def test_rtdetr_config_rejects_falsy_non_mappings(params):
    cfg = {"detector_backend": "rtdetr", "rtdetr_config": params}
    with pytest.raises(
        DetectorConfigError, match="rtdetr_config must be a YAML mapping"
    ):
        validate_detector_config(cfg)


@pytest.mark.parametrize("params", [{}, None])
def test_rtdetr_config_accepts_empty_mapping_or_null(params):
    cfg = {"detector_backend": "rtdetr", "rtdetr_config": params}
    assert validate_detector_config(cfg) == []


def _detector(mode):
    det = object.__new__(RTDetrHandBBoxDetector)
    det.use_tracker = mode != "per-frame"
    det.enforce_lr_order = True
    det.drop_gap_filled = mode == "sparse"
    det.smoothing = BBoxSmoothingConfig() if mode == "smoothing" else None
    if mode == "cleanup":
        det.track_boxes = Mock()
    det.detect_frames = Mock(return_value=_DETS)
    return det


@pytest.mark.parametrize("mode", ["per-frame", "tracking", "sparse", "smoothing"])
def test_finalize_and_run_match_box_helpers(mode):
    det = _detector(mode)
    times = _TIMES if mode == "smoothing" else None
    if mode == "per-frame":
        expected = boxes_from_detections(_IDS, _DETS, _HANDS)
    else:
        expected, _ = boxes_from_tracks(
            _IDS,
            _DETS,
            _HANDS,
            image_width=_SIZE[0],
            drop_gap_filled=mode == "sparse",
            smoothing=det.smoothing,
            frame_times=[0.0, 0.04, 0.11] if times else None,
        )

    by_hand = det.finalize_detections(_IDS, _DETS, _HANDS, _SIZE, frame_times=times)
    det.finalize_detections = Mock(wraps=det.finalize_detections)
    by_image = det.run(_IDS, _IMAGES, _HANDS, frame_times=times)
    det.finalize_detections.assert_called_once()
    assert list(by_image) == _IDS
    assert by_hand.keys() == expected.keys()
    for hand, boxes in expected.items():
        assert list(by_hand[hand]) == list(boxes)
        assert [i for i in _IDS if hand in by_image[i]] == list(boxes)
        for i, box in boxes.items():
            for actual in (by_hand[hand][i], by_image[i][hand]):
                np.testing.assert_array_equal(actual, box, strict=True)


@pytest.mark.parametrize(
    "times,message",
    [
        (None, "frame_times"),
        ({"9": 0.0, "21": 0.11}, "frame_times"),
        ({**_TIMES, "10": 0.12}, "strictly increasing"),
    ],
)
def test_smoothing_requires_complete_ordered_times(times, message):
    det = _detector("smoothing")
    with pytest.raises(ValueError, match=message):
        det.finalize_detections(_IDS, _DETS, _HANDS, _SIZE, frame_times=times)
    with pytest.raises(ValueError, match=message):
        det.run(_IDS, _IMAGES, _HANDS, frame_times=times)
    det.detect_frames.assert_not_called()


def test_run_merges_sparse_json_without_filling_empty_frames(tmp_path):
    paths = {hand: tmp_path / f"{hand}.json" for hand in _HANDS}
    paths["left"].write_text('{"8": [12, 20, 20]}')
    result = _detector("per-frame").run(_IDS, _IMAGES, _HANDS, paths)
    assert result["10"] == {}
    left = json.loads(paths["left"].read_text())
    assert left == {"8": [12, 20, 20], "9": [20, 20, 20]}
    assert json.loads(paths["right"].read_text()) == {"21": [36, 20, 20]}


@pytest.mark.parametrize("mode", ["per-frame", "tracking", "smoothing", "cleanup"])
def test_legacy_frame_batching_and_deferred_smoothing(mode, tmp_path):
    from inference.camera.types import ImageData
    from inference.pipeline.pipeline import EgoHandInferencePipeline
    from inference.scripts import run_egohand_inference_pipeline as script

    det = _detector(mode)
    allowed = mode in ("per-frame", "tracking")
    assert det.requires_full_clip is (mode != "per-frame")
    assert det.allows_frame_batching is allowed
    script.check_frame_batching(det, None)

    predictor = Mock(device="cpu", batch_size=3, smooth=True)
    pipeline = EgoHandInferencePipeline(predictor, det)
    data = {i: ImageData(f, np.eye(3), None, None) for i, f in zip(_IDS, _IMAGES)}
    options = dict(
        output_folder=tmp_path,
        write_soma_npzs=False,
        defer_smoothing=True,
        frame_times=_TIMES,
    )
    if not allowed:
        with pytest.raises(SystemExit) as exc:
            script.check_frame_batching(det, 3)
        assert exc.value.code == script.EXIT_INVALID_INPUT
        with pytest.raises(ValueError, match="clip"):
            pipeline.run(data, **options)
        det.detect_frames.assert_not_called()
        return

    script.check_frame_batching(det, 3)
    result = pipeline.run(data, **options)
    assert predictor.run.call_args.kwargs["defer_smoothing"] is True
    gap = result["bboxes_per_image"]["10"]
    if mode == "tracking":
        np.testing.assert_array_equal(gap["left"], [28, 20, 32])
    else:
        assert gap == {}
