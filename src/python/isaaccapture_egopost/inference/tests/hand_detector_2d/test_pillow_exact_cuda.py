# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Unit tests for Pillow-exact RT-DETR CUDA preprocessing, pipeline, and crop_uint8."""

from __future__ import annotations

import builtins
import importlib
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import PIL
import pytest
import torch
from PIL import Image

from inference.hand_detector_2d.rtdetr import onnx_model as onnx_model_module
from inference.hand_detector_2d.rtdetr.detector import RTDetrHandBBoxDetector
from inference.hand_detector_2d.rtdetr.onnx_model import HandDetector
from inference.hand_detector_2d.rtdetr.pillow_exact_cuda import (
    INPUT_SIZE,
    PillowExactCudaPreprocessor,
    _pillow_uses_vertical_first,
    pillow_bilinear_coefficients,
    pillow_exact_preprocess_eager,
    pillow_exact_preprocess_eager_hv,
    pillow_exact_preprocess_eager_vh,
)


def _tables(height: int, width: int, device) -> tuple[torch.Tensor, ...]:
    horizontal_bounds, horizontal_coefficients = pillow_bilinear_coefficients(width)
    vertical_bounds, vertical_coefficients = pillow_bilinear_coefficients(height)
    normalized_lut = np.arange(256, dtype=np.float32) / 255.0
    return tuple(
        torch.from_numpy(array).to(device)
        for array in (
            horizontal_bounds,
            horizontal_coefficients,
            vertical_bounds,
            vertical_coefficients,
            normalized_lut,
        )
    )


def _pillow_reference(raw_bgr: np.ndarray) -> np.ndarray:
    outputs = []
    for image_bgr in raw_bgr:
        image_rgb = np.ascontiguousarray(image_bgr[..., ::-1])
        resized = Image.fromarray(image_rgb).resize(
            (INPUT_SIZE, INPUT_SIZE),
            Image.Resampling.BILINEAR,
        )
        outputs.append(np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    return np.stack(outputs)


# ---------------------------------------------------------------------------
# Pillow-exact CPU eager math & Pillow 13.0.0 V->H pass-order fix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "height,width",
    [
        (1456, 1920),  # landscape H->V in PIL 13.0.0
        (1920, 1080),  # portrait V->H in PIL 13.0.0
        (641, 639),  # near-640 portrait V->H in PIL 13.0.0
        (639, 641),  # near-640 landscape H->V in PIL 13.0.0
        (700, 669),  # V->H boundary (2*669 = 1338 < 700+640 = 1340)
        (700, 670),  # H->V boundary (2*670 = 1340 == 700+640)
        (640, 640),  # identity
        (640, 1000),  # height == INPUT_SIZE
        (1000, 640),  # width == INPUT_SIZE
        (17, 23),  # small upscaling
        (240, 320),  # upscaling
    ],
)
def test_eager_fixed_point_matches_installed_pillow_on_cpu(height, width):
    rng = np.random.default_rng(height * 10000 + width)
    raw = rng.integers(0, 256, (1, height, width, 3), dtype=np.uint8)
    actual = pillow_exact_preprocess_eager(
        torch.from_numpy(raw),
        *_tables(height, width, "cpu"),
    ).numpy()
    expected = _pillow_reference(raw)

    assert np.array_equal(actual, expected)
    assert float(np.max(np.abs(actual - expected))) == 0.0


def test_pillow_pass_order_predicate_for_pillow_13_and_12(monkeypatch):
    monkeypatch.setattr(PIL, "__version__", "13.0.0")
    assert _pillow_uses_vertical_first(1456, 1920) is False
    assert _pillow_uses_vertical_first(1080, 1920) is False
    assert _pillow_uses_vertical_first(639, 641) is False
    assert _pillow_uses_vertical_first(700, 670) is False
    assert _pillow_uses_vertical_first(640, 640) is False
    assert _pillow_uses_vertical_first(1000, 640) is False
    assert _pillow_uses_vertical_first(640, 1000) is False

    assert _pillow_uses_vertical_first(1920, 1080) is True
    assert _pillow_uses_vertical_first(641, 639) is True
    assert _pillow_uses_vertical_first(700, 669) is True

    monkeypatch.setattr(PIL, "__version__", "12.1.1")
    assert _pillow_uses_vertical_first(1920, 1080) is False
    assert _pillow_uses_vertical_first(641, 639) is False
    assert _pillow_uses_vertical_first(700, 669) is False


def test_branchless_hv_and_vh_match_pillow_13_respectively():
    major = int(PIL.__version__.split(".", 1)[0])
    if major < 13:
        pytest.skip(f"Pillow >= 13 required, got {PIL.__version__}")

    rng = np.random.default_rng(1300)
    landscape = rng.integers(0, 256, (1, 1456, 1920, 3), dtype=np.uint8)
    hv_out = pillow_exact_preprocess_eager_hv(
        torch.from_numpy(landscape), *_tables(1456, 1920, "cpu")
    ).numpy()
    assert np.array_equal(hv_out, _pillow_reference(landscape))

    for height, width in ((1920, 1080), (641, 639)):
        portrait = rng.integers(0, 256, (1, height, width, 3), dtype=np.uint8)
        vh_out = pillow_exact_preprocess_eager_vh(
            torch.from_numpy(portrait), *_tables(height, width, "cpu")
        ).numpy()
        assert np.array_equal(vh_out, _pillow_reference(portrait))


@pytest.mark.parametrize(
    "fn,height,width",
    [
        (pillow_exact_preprocess_eager_hv, 1456, 1920),
        (pillow_exact_preprocess_eager_vh, 1920, 1080),
        (pillow_exact_preprocess_eager_vh, 641, 639),
    ],
)
def test_branchless_hv_and_vh_trace_with_fullgraph_dynamo_on_cpu(fn, height, width):
    major = int(PIL.__version__.split(".", 1)[0])
    if major < 13:
        pytest.skip(f"Pillow >= 13 required, got {PIL.__version__}")

    compiled = torch.compile(fn, backend="eager", fullgraph=True, dynamic=False)
    rng = np.random.default_rng(height * 100 + width)
    raw = rng.integers(0, 256, (1, height, width, 3), dtype=np.uint8)
    actual = compiled(
        torch.from_numpy(raw),
        *_tables(height, width, "cpu"),
    ).numpy()
    assert np.array_equal(actual, _pillow_reference(raw))


@pytest.mark.parametrize("input_size,output_size", [(0, 640), (10, 0), (-1, 5)])
def test_coefficient_generation_rejects_nonpositive_dimensions(input_size, output_size):
    with pytest.raises(ValueError, match="must be positive"):
        pillow_bilinear_coefficients(input_size, output_size)


def test_preprocessor_rejects_invalid_configured_batch():
    with pytest.raises(ValueError, match="must be positive"):
        PillowExactCudaPreprocessor(0)


def test_compiled_function_selects_branchless_hv_or_vh_and_respects_release_profile(
    monkeypatch,
):
    compiled_targets = []

    def fake_compile(fn, **kwargs):
        compiled_targets.append((fn, kwargs))
        return fn

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(PIL, "__version__", "13.0.0")
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", "full")

    pre_land = PillowExactCudaPreprocessor(full_batch_size=2)
    fn_land = pre_land._compiled_function(
        torch.zeros(2, 1456, 1920, 3, dtype=torch.uint8)
    )
    assert fn_land is pillow_exact_preprocess_eager_hv

    pre_port = PillowExactCudaPreprocessor(full_batch_size=2)
    fn_port = pre_port._compiled_function(
        torch.zeros(2, 1920, 1080, 3, dtype=torch.uint8)
    )
    assert fn_port is pillow_exact_preprocess_eager_vh

    assert compiled_targets == [
        (pillow_exact_preprocess_eager_hv, {"fullgraph": True, "dynamic": False}),
        (pillow_exact_preprocess_eager_vh, {"fullgraph": True, "dynamic": False}),
    ]

    # Release profile must never invoke torch.compile.
    compiled_targets.clear()
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", "release")
    pre_release = PillowExactCudaPreprocessor(full_batch_size=2)
    assert (
        pre_release._compiled_function(torch.zeros(2, 1456, 1920, 3, dtype=torch.uint8))
        is None
    )
    assert compiled_targets == []


# ---------------------------------------------------------------------------
# PyTorch-optional fallback & relative-import contract (Dockerfile.detector)
# ---------------------------------------------------------------------------


def test_pytorch_optional_fallback_when_torch_is_absent(monkeypatch, tmp_path):
    import onnxruntime as ort

    class FakeSession:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    weights = tmp_path / "model.onnx"
    weights.write_bytes(b"test")
    monkeypatch.setattr(ort, "InferenceSession", lambda _path, providers: FakeSession())
    monkeypatch.setattr(onnx_model_module, "_preload_cuda_libs", lambda: None)

    real_import = builtins.__import__

    def block_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("simulated Dockerfile.detector without torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_torch)
    detector = HandDetector(
        weights, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    assert detector.cuda_io_enabled is True
    assert detector.cuda_input_enabled is False
    assert detector.copy_stream is None
    assert detector.inference_stream is None
    assert detector._cuda_preprocessor is None

    # CPU preprocessing fallback still works without torch.
    pytest.importorskip("cv2")
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    batch, sizes = detector.preprocess_bgr_batch([frame])
    assert batch.shape == (1, 3, INPUT_SIZE, INPUT_SIZE)
    assert batch.dtype == np.float32
    assert sizes.tolist() == [[48, 32]]


def test_cuda_input_disabled_cleanly_when_torch_cuda_unavailable(monkeypatch, tmp_path):
    import onnxruntime as ort

    class FakeSession:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    weights = tmp_path / "model.onnx"
    weights.write_bytes(b"test")
    monkeypatch.setattr(ort, "InferenceSession", lambda _path, providers: FakeSession())
    monkeypatch.setattr(onnx_model_module, "_preload_cuda_libs", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    detector = HandDetector(
        weights, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )

    assert detector.cuda_io_enabled is True
    assert detector.cuda_input_enabled is False
    assert detector.copy_stream is None
    assert detector.inference_stream is None
    assert detector._cuda_preprocessor is None


def test_cpu_ort_session_keeps_legacy_input_path(monkeypatch, tmp_path):
    import onnxruntime as ort

    captured = {}

    class FakeSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    def create_session(path, *, providers):
        captured.update(path=path, providers=providers)
        return FakeSession()

    weights = tmp_path / "model.onnx"
    weights.write_bytes(b"test")
    monkeypatch.setattr(ort, "InferenceSession", create_session)
    detector = HandDetector(weights, providers=["CPUExecutionProvider"])

    assert captured["providers"] == ["CPUExecutionProvider"]
    assert detector.cuda_io_enabled is False
    assert detector.cuda_input_enabled is False
    assert detector.copy_stream is None
    assert detector.inference_stream is None
    with pytest.raises(RuntimeError, match="CUDA input pipeline"):
        detector.prepare_cuda_tensor(torch.zeros(1, 8, 8, 3, dtype=torch.uint8))


def test_rtdetr_modules_use_relative_imports_for_standalone_script(monkeypatch):
    """Standalone run_hand_detector.py imports rtdetr with __package__='rtdetr'."""
    hand_detector_dir = Path(onnx_model_module.__file__).resolve().parent.parent
    monkeypatch.syspath_prepend(str(hand_detector_dir))
    for name in list(sys.modules):
        if name == "rtdetr" or name.startswith("rtdetr."):
            monkeypatch.delitem(sys.modules, name)

    standalone_onnx = importlib.import_module("rtdetr.onnx_model")
    standalone_exact = importlib.import_module("rtdetr.pillow_exact_cuda")
    standalone_detector = importlib.import_module("rtdetr.detector")

    assert standalone_onnx.__package__ == "rtdetr"
    assert standalone_exact.__package__ == "rtdetr"
    assert standalone_detector.__package__ == "rtdetr"


# ---------------------------------------------------------------------------
# RTDetrHandBBoxDetector 2-slot CUDA pipeline, persistent executor & lazy lock
# ---------------------------------------------------------------------------


def test_rtdetr_passes_cuda_batch_size_and_keeps_preprocess_threads(monkeypatch):
    captured = {}

    class FakeHandDetector:
        def __init__(self, **kwargs):
            self.providers = ["CUDAExecutionProvider"]
            captured.update(kwargs)

    monkeypatch.setattr(onnx_model_module, "HandDetector", FakeHandDetector)
    wrapper = RTDetrHandBBoxDetector(
        weights="model.onnx", batch_size=7, preprocess_threads=3
    )

    assert captured["cuda_batch_size"] == 7
    assert wrapper.preprocess_threads == 3


def _cuda_wrapper(batch_size=2, *, omit_init_attrs=False):
    calls = []
    worker_threads = []

    @dataclass
    class Prepared:
        values: list[int]
        slot_index: int | None
        orig_target_sizes_cpu: np.ndarray

    class FakeDetector:
        cuda_input_enabled = True

        def initialize_cuda_slots(self, size, image_shape):
            calls.append(("initialize", size, image_shape))

        def prepare_bgr_batch_async(self, batch, slot_index):
            values = [int(image[0, 0, 0]) for image in batch]
            calls.append(("prepare", tuple(values), slot_index))
            return Prepared(
                values,
                slot_index,
                np.zeros((len(values), 2), dtype=np.int64),
            )

        def run_onnx_prepared(self, prepared):
            worker_threads.append(threading.get_ident())
            calls.append(("infer", tuple(prepared.values), prepared.slot_index))
            return prepared.values, None, None

        def postprocess(self, labels, _boxes, _scores, _sizes):
            return [[value] for value in labels]

    wrapper = object.__new__(RTDetrHandBBoxDetector)
    wrapper.batch_size = batch_size
    wrapper.detector = FakeDetector()
    if not omit_init_attrs:
        wrapper._pipeline_lock = threading.Lock()
        wrapper._cuda_executor = None
    wrapper._detect_per_frame_legacy = lambda _batch: pytest.fail(
        "CUDA execution must not use the CPU input path"
    )
    return wrapper, calls, worker_threads


def test_cuda_detection_uses_two_slots_and_persistent_executor():
    wrapper, calls, worker_threads = _cuda_wrapper(batch_size=2, omit_init_attrs=True)
    try:
        images = [np.full((3, 4, 3), value, dtype=np.uint8) for value in range(5)]

        assert wrapper._detect_per_frame(images) == [[0], [1], [2], [3], [4]]
        assert [call for call in calls if call[0] == "prepare"] == [
            ("prepare", (0, 1), 0),
            ("prepare", (2, 3), 1),
            ("prepare", (4,), 0),
        ]
        # Second clip reuses the same persistent single-worker thread.
        assert wrapper._detect_per_frame(images[:2]) == [[0], [1]]
        assert len(set(worker_threads)) == 1
    finally:
        wrapper.close()


def test_cuda_detection_routes_short_and_mixed_batches():
    wrapper, calls, _ = _cuda_wrapper(batch_size=4)
    try:
        images = [np.full((3, 4, 3), value, dtype=np.uint8) for value in range(3)]
        assert wrapper._detect_per_frame(images) == [[0], [1], [2]]
        assert ("prepare", (0, 1, 2), 0) in calls

        calls.clear()
        mixed = [
            np.zeros((3, 4, 3), dtype=np.uint8),
            np.ones((5, 6, 3), dtype=np.uint8),
        ]
        assert wrapper._detect_per_frame(mixed) == [[0], [1]]
        assert not [call for call in calls if call[0] == "initialize"]
        assert ("prepare", (0, 1), None) in calls
    finally:
        wrapper.close()


def test_concurrent_resolution_changes_are_serialized_with_lazy_lock():
    wrapper, _calls, _ = _cuda_wrapper(batch_size=2, omit_init_attrs=True)
    detector = wrapper.detector
    original_initialize = detector.initialize_cuda_slots
    original_prepare = detector.prepare_bgr_batch_async
    active_shape = {"value": None}

    def initialize(size, image_shape):
        active_shape["value"] = image_shape
        original_initialize(size, image_shape)
        time.sleep(0.01)

    def prepare(batch, slot_index):
        if slot_index is not None:
            assert all(tuple(image.shape) == active_shape["value"] for image in batch)
        time.sleep(0.005)
        return original_prepare(batch, slot_index)

    detector.initialize_cuda_slots = initialize
    detector.prepare_bgr_batch_async = prepare
    barrier = threading.Barrier(2)
    errors = []

    def run(shape):
        images = [np.zeros(shape, dtype=np.uint8) for _ in range(4)]
        try:
            barrier.wait(timeout=2.0)
            wrapper._detect_per_frame(images)
        except BaseException as error:
            errors.append(error)

    try:
        threads = [
            threading.Thread(target=run, args=((3, 4, 3),)),
            threading.Thread(target=run, args=((5, 6, 3),)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=3.0)

        assert not any(thread.is_alive() for thread in threads)
        assert errors == []
    finally:
        wrapper.close()


# ---------------------------------------------------------------------------
# crop_uint8 & crop_and_preprocess bit-exactness (BGR warp then BGR2RGB)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "height,width,bbx",
    [
        (1456, 1920, [960.0, 728.0, 420.0]),  # interior landscape
        (1456, 1920, [15.5, 22.3, 310.5]),  # top-left border crossing
        (1456, 1920, [1910.2, 1445.8, 512.0]),  # bottom-right border crossing
        (1920, 1080, [540.25, 960.75, 256.0]),  # portrait 1:1 scale
        (480, 640, [320.0, 240.0, 128.0]),  # upscaling crop
    ],
)
def test_crop_uint8_is_bit_exact_with_cvtcolor_before_warp(height, width, bbx):
    cv2 = pytest.importorskip("cv2")
    from egohand.utils.crop_transform import get_transform
    from inference.preprocessing.crop import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        IMG_SIZE,
        crop_and_preprocess,
        crop_uint8,
    )

    rng = np.random.default_rng(height * 1000 + width + int(bbx[0]))
    img_bgr = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)

    for variant in (img_bgr, img_bgr[:, ::-1]):
        cx, cy, size = float(bbx[0]), float(bbx[1]), float(bbx[2])
        trans = get_transform(
            center=np.array([cx, cy]), scale=size, res=(IMG_SIZE, IMG_SIZE), rot=0
        )
        legacy_rgb = cv2.warpAffine(
            cv2.cvtColor(variant, cv2.COLOR_BGR2RGB),
            trans,
            (IMG_SIZE, IMG_SIZE),
            flags=cv2.INTER_LINEAR,
        )
        actual_rgb = crop_uint8(variant, bbx)
        assert actual_rgb.dtype == np.uint8
        assert actual_rgb.shape == (IMG_SIZE, IMG_SIZE, 3)
        assert np.array_equal(actual_rgb, legacy_rgb)

        tensor, crop_rgb = crop_and_preprocess(variant, bbx)
        assert np.array_equal(crop_rgb, legacy_rgb)
        legacy_f = (
            legacy_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN
        ) / IMAGENET_STD
        assert torch.equal(tensor, torch.from_numpy(legacy_f.transpose(2, 0, 1)))


# ---------------------------------------------------------------------------
# CUDA execution tests (run when GPU is available)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("height,width", [(1456, 1920), (1920, 1080), (641, 639)])
def test_compiled_cuda_matches_pillow_13_on_landscape_and_portrait(height, width):
    rng = np.random.default_rng(height * 1000 + width)
    raw_numpy = rng.integers(0, 256, (2, height, width, 3), dtype=np.uint8)
    raw_cuda = torch.from_numpy(raw_numpy).cuda()
    preprocessor = PillowExactCudaPreprocessor(full_batch_size=2)

    for batch_size in (2, 1):
        actual = preprocessor(raw_cuda[:batch_size].contiguous())
        torch.cuda.synchronize()
        expected = torch.from_numpy(_pillow_reference(raw_numpy[:batch_size])).cuda()
        assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_release_profile_runs_eager_cuda_without_compiling(monkeypatch):
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", "release")

    def fail_compile(*_args, **_kwargs):
        raise AssertionError("release profile must not call torch.compile")

    monkeypatch.setattr(torch, "compile", fail_compile)
    rng = np.random.default_rng(99)
    raw_numpy = rng.integers(0, 256, (2, 17, 23, 3), dtype=np.uint8)
    preprocessor = PillowExactCudaPreprocessor(full_batch_size=2)

    actual = preprocessor(torch.from_numpy(raw_numpy).cuda())
    torch.cuda.synchronize()
    expected = torch.from_numpy(_pillow_reference(raw_numpy)).cuda()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prepare_cuda_tensor_avoids_second_h2d_copy(monkeypatch, tmp_path):
    import onnxruntime as ort

    class FakeSession:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    weights = tmp_path / "model.onnx"
    weights.write_bytes(b"test")
    monkeypatch.setattr(ort, "InferenceSession", lambda _path, providers: FakeSession())
    monkeypatch.setattr(onnx_model_module, "_preload_cuda_libs", lambda: None)

    detector = HandDetector(
        weights,
        providers=[("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
        cuda_batch_size=2,
    )
    raw_cuda = torch.zeros(2, 16, 24, 3, dtype=torch.uint8, device="cuda:0")
    prepared = detector.prepare_cuda_tensor(raw_cuda)
    prepared.wait()

    assert prepared.raw_images.data_ptr() == raw_cuda.data_ptr()
    assert prepared.orig_target_sizes_cpu.tolist() == [[24, 16], [24, 16]]
    assert prepared.orig_target_sizes.is_cuda
    assert prepared.orig_target_sizes.cpu().tolist() == [[24, 16], [24, 16]]


def test_cuda_detection_drains_inflight_future_on_prepare_error():
    wrapper, _calls, _ = _cuda_wrapper(batch_size=2)
    infer_finished = threading.Event()
    original_run = wrapper.detector.run_onnx_prepared
    original_prepare = wrapper.detector.prepare_bgr_batch_async
    prepare_count = {"n": 0}

    def slow_run(prepared):
        time.sleep(0.05)
        result = original_run(prepared)
        infer_finished.set()
        return result

    def failing_second_prepare(batch, slot_index):
        prepare_count["n"] += 1
        if prepare_count["n"] == 2:
            raise ValueError("simulated prepare failure")
        return original_prepare(batch, slot_index)

    wrapper.detector.run_onnx_prepared = slow_run
    wrapper.detector.prepare_bgr_batch_async = failing_second_prepare
    images = [np.zeros((3, 4, 3), dtype=np.uint8) for _ in range(4)]

    try:
        with pytest.raises(ValueError, match="simulated prepare failure"):
            wrapper._detect_per_frame(images)
        assert infer_finished.is_set()
    finally:
        wrapper.close()
