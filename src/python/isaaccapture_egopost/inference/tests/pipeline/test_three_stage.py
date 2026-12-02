# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Three-stage pipeline hand-off: same crops, batches, order and results as
``EgoHandPredictor.run``; failed crops dropped as before; one video's failure
does not touch the others. Fake model and detector; CPU except the CUDA
stream hand-off test."""

import os
import threading

import numpy as np
import pytest
import torch

pytest.importorskip("cv2")

from inference.camera.intrinsics import resolve_K  # noqa: E402
from inference.camera.perspective_crop import perspective_crop  # noqa: E402
from inference.pipeline import three_stage as ts  # noqa: E402
from inference.pipeline.predictor import EgoHandPredictor  # noqa: E402
from inference.preprocessing.crop import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    crop_and_preprocess,
    normalize_crop,
)
from inference.preprocessing.mirroring import (  # noqa: E402
    mirror_full_image_camera_horizontal,
    prepare_right_hand_model_input,
)
from inference.tests.pipeline.test_soma_batching import (  # noqa: E402
    _fake_mirror,
    _FakeSplitModel,
)

H, W = 72, 96
_K = np.array([[80.0, 0.0, W / 2], [0.0, 80.0, H / 2], [0.0, 0.0, 1.0]], np.float32)
_PINHOLE_JSON = {
    "model": "PINHOLE",
    "image_width": W,
    "image_height": H,
    "camera_matrix": {"matrix_3x3": _K.tolist()},
    "distortion_coefficients": [],
}


def _camera():
    camera, _ = resolve_K(W, H, _PINHOLE_JSON, perspective_cropping=True)
    return camera


# ----------------------------------------------------------------- video input


def test_stage_one_decodes_through_the_video_backend(monkeypatch):
    """Stage 1 reads videos through inference.video_io (the backend of the
    runtime profile), like run_egohand_inference_pipeline.py."""
    import inference.video_io as video_io

    frames = [np.full((H, W, 3), i, np.uint8) for i in range(5)]
    calls = []

    def fake_read(path, batch_size, max_frames=None):
        calls.append((path, batch_size, max_frames))
        stop = len(frames) if max_frames is None else min(max_frames, len(frames))
        for start in range(0, stop, batch_size):
            yield [(i, frames[i]) for i in range(start, min(start + batch_size, stop))]

    monkeypatch.setattr(video_io, "read_video_frames_batched", fake_read)
    monkeypatch.setattr(
        video_io,
        "get_video_meta",
        lambda path: {"fps": 0.0, "width": W, "height": H, "num_frames": 5},
    )
    decoded = ts.decode_all_frames("clip.mp4")
    assert [int(f[0, 0, 0]) for f in decoded] == list(range(5))
    assert ts.video_meta("clip.mp4")["num_frames"] == 5
    ts.check_video_decodable("clip.mp4", {"width": W, "height": H})
    assert calls[-1] == ("clip.mp4", 1, 1)
    frames.clear()
    with pytest.raises(RuntimeError, match="no decodable video stream"):
        ts.check_video_decodable("clip.mp4", {"width": W, "height": H})


# ----------------------------------------------------------------- fakes


class _RecordingModel(_FakeSplitModel):
    """Records every batch the head sees; the fake outputs depend on many pixels."""

    def __init__(self):
        super().__init__()
        self.images = []
        self.inputs = []
        self.fail_head = None  # callable(batch) -> bool

    def forward_step_head(self, batch, train=False):
        img = batch["img"]
        if self.fail_head is not None and self.fail_head(batch):
            raise ValueError("injected head failure")
        if "bbx_xys" in batch:
            self.images.append(img.clone())
            self.inputs.append(
                {k: batch[k].clone() for k in ("bbx_xys", "K_fullimg", "img_size")}
            )
        probe = img.reshape(img.shape[0], -1)[:, ::101].sum(dim=1) * 1e-4
        fake = probe[:, None, None, None].contiguous()
        return super().forward_step_head({"img": fake}, train)


def _predictor(perspective, soma_batch_size=0, batch_size=3):
    predictor = EgoHandPredictor.__new__(EgoHandPredictor)
    predictor.batch_size = batch_size
    predictor.soma_batch_size = soma_batch_size
    predictor.device = "cpu"
    predictor.dtype = torch.float32
    predictor.smooth = False
    predictor.perf_reporter = None
    predictor.model = _RecordingModel()
    predictor._pose_mirror = None
    predictor._use_perspective_cropping = perspective
    predictor._model_wrist_orients = (
        {"left": np.eye(3), "right": np.eye(3)} if perspective else None
    )
    return predictor


def _frames(clip, count):
    rng = np.random.default_rng(1000 + clip)
    return [rng.integers(0, 256, (H, W, 3), dtype=np.uint8) for _ in range(count)]


def _boxes(clip, frame_index, frame, hands, perspective):
    """Deterministic boxes; some frames miss a hand; some perspective crops fail."""
    boxes = {}
    shift = float(frame[0, 0, 0] % 7)
    if "left" in hands and frame_index % 4 != 3:
        boxes["left"] = np.array([30.0 + shift, 35.0, 24.0 + clip], np.float32)
    if "right" in hands and frame_index % 3 != 1:
        if perspective and frame_index % 5 == 2:
            # Perimeter rays reach behind the virtual camera: perspective_crop fails.
            boxes["right"] = np.array([0.9 * W, 0.5 * H, 1.0e6], np.float32)
        else:
            boxes["right"] = np.array([60.0, 30.0 + shift, 20.0 + 2 * clip], np.float32)
    return boxes


class _FakeDetector:
    writes_bbox_json = False
    requires_full_clip = False

    def __init__(self, clip_of, hands, perspective, fail_names=()):
        self.clip_of = clip_of  # id(first frame) -> (clip number, name)
        self.hands = hands
        self.perspective = perspective
        self.fail_names = set(fail_names)
        self.calls = []

    def run(self, image_ids, images_bgr, hands, output_paths_per_hand=None, **_):
        clip, name = self.clip_of[id(images_bgr[0])]
        self.calls.append(name)
        if name in self.fail_names:
            raise RuntimeError("injected detector failure")
        return {
            image_id: _boxes(clip, i, frame, hands, self.perspective)
            for i, (image_id, frame) in enumerate(zip(image_ids, images_bgr))
        }


def _setup(tmp_path, perspective, clips, *, soma_batch_size=0, fail_names=()):
    hands = ["left", "right"]
    camera = _camera() if perspective else _K
    requests, frames_of, clip_of = [], {}, {}
    for index, (clip, count, name) in enumerate(clips):
        frames = _frames(clip, count)
        frames_of[name] = (clip, frames)
        clip_of[id(frames[0])] = (clip, name)
        requests.append(
            ts.ClipRequest(
                index=index,
                name=name,
                video=f"/nonexistent/{name}.mp4",
                intrinsics=None,
                out_root=str(tmp_path / "out"),
                frames=frames,
                camera=camera,
                fps=30.0,
            )
        )
    predictor = _predictor(perspective, soma_batch_size)
    config = ts.StageConfig(
        hands=hands,
        use_perspective_cropping=perspective,
        camera_mode=predictor.model.camera_mode,
        batch_size=predictor.batch_size,
        smooth=False,
        crop_workers=3,
        norm_workers=2,
    )
    detector = _FakeDetector(clip_of, hands, perspective, fail_names)
    results = {}

    def writer(clip, results_per_hand, hands_):
        results[clip.request.name] = results_per_hand
        return {h: len(results_per_hand[h]) for h in hands_}

    prepare = ts.PrepareStage(detector, config)
    head = ts.HeadStage(predictor, config)
    soma = ts.SomaStage(predictor, config, writer=writer)
    return requests, frames_of, camera, predictor, prepare, head, soma, results


def _reference(frames_of, camera, perspective, soma_batch_size=0):
    """``EgoHandPredictor.run`` (the single-video path) per clip."""
    out = {}
    for name, (clip, frames) in frames_of.items():
        predictor = _predictor(perspective, soma_batch_size)
        ids = [f"{i:06d}" for i in range(len(frames))]
        boxes = {
            image_id: _boxes(clip, i, frame, ["left", "right"], perspective)
            for i, (image_id, frame) in enumerate(zip(ids, frames))
        }
        results = predictor.run(
            images_bgr=frames,
            image_ids=ids,
            bboxes_per_image=boxes,
            hands=["left", "right"],
            intrinsics_per_image=dict.fromkeys(ids, camera),
        )
        out[name] = (results, predictor.model.images, predictor.model.inputs)
    return out


def _assert_results_equal(got, want):
    assert list(got) == list(want)
    for hand in want:
        assert list(got[hand]) == list(want[hand]), hand
        for image_id, result in want[hand].items():
            other = got[hand][image_id]
            assert list(other) == list(result), (hand, image_id)
            for key, value in result.items():
                if isinstance(value, np.ndarray):
                    assert other[key].dtype == value.dtype, key
                    np.testing.assert_array_equal(other[key], value, err_msg=key)
                else:
                    assert other[key] == value or (
                        other[key] is None and value is None
                    ), key


@pytest.fixture(autouse=True)
def _fake_mirror_patch(monkeypatch):
    _fake_mirror.calls = []
    for module in ("predictor", "soma_batching"):
        monkeypatch.setattr(
            f"inference.pipeline.{module}.mirror_left_prediction_to_right", _fake_mirror
        )


# ----------------------------------------------------------------- crops


@pytest.mark.parametrize("hand", ["left", "right"])
@pytest.mark.parametrize("camera_mode", ["sam3db_perspective", "weak_perspective"])
def test_uint8_pinhole_crop_normalizes_to_original_input(hand, camera_mode):
    frame = _frames(3, 1)[0]
    bbox = np.array([41.3, 30.7, 27.9], np.float32)
    _, _, record = ts.build_crop_record(
        ("000000", hand, frame, bbox, _K),
        use_perspective_cropping=False,
        camera_mode=camera_mode,
    )
    if hand == "left":
        want, want_bbox, want_K = crop_and_preprocess(frame, bbox)[0], bbox, _K
    else:
        want, want_bbox, want_K = prepare_right_hand_model_input(
            frame,
            bbox.copy(),
            _K.copy(),
            calibrated_full_image=camera_mode == "sam3db_perspective",
        )
    got = normalize_crop(record["crop_u8"])
    assert record["crop_u8"].dtype == np.uint8
    assert got.dtype == want.dtype and got.shape == want.shape
    assert torch.equal(got, want)
    np.testing.assert_array_equal(record["model_bbx_xys"], want_bbox)
    np.testing.assert_array_equal(record["model_K"], want_K)


@pytest.mark.parametrize("hand", ["left", "right"])
def test_uint8_perspective_crop_normalizes_to_original_input(hand):
    frame = _frames(4, 1)[0]
    camera = _camera()
    bbox = np.array([30.5, 40.25, 22.0], np.float32)
    _, _, record = ts.build_crop_record(
        ("000000", hand, frame, bbox, camera),
        use_perspective_cropping=True,
        camera_mode="sam3db_perspective",
    )
    # predictor.run's perspective branch, verbatim.
    crop_rgb, K_virtual, bbox_virtual, rotation = perspective_crop(
        frame, bbox, camera, IMG_SIZE
    )
    model_bbx_xys, model_K = bbox_virtual, K_virtual
    if hand == "right":
        crop_rgb = np.ascontiguousarray(crop_rgb[:, ::-1])
        model_bbx_xys, model_K = mirror_full_image_camera_horizontal(
            model_bbx_xys, model_K, crop_rgb.shape[1]
        )
    normalized = (crop_rgb - IMAGENET_MEAN) / IMAGENET_STD
    want = torch.from_numpy(normalized.transpose(2, 0, 1))
    assert torch.equal(normalize_crop(record["crop_u8"]), want)
    np.testing.assert_array_equal(record["model_bbx_xys"], model_bbx_xys)
    np.testing.assert_array_equal(record["model_K"], model_K)
    np.testing.assert_array_equal(record["crop_to_source_camera_rotation"], rotation)


def test_failed_perspective_crop_is_dropped_with_none():
    frame = _frames(5, 1)[0]
    bbox = np.array([0.9 * W, 0.5 * H, 1.0e6], np.float32)
    with pytest.raises(ValueError):
        perspective_crop(frame, bbox, _camera(), IMG_SIZE)
    assert ts.build_crop_record(
        ("000002", "right", frame, bbox, _camera()),
        use_perspective_cropping=True,
        camera_mode="sam3db_perspective",
    ) == ("000002", "right", None)


# ----------------------------------------------------------------- end to end

_CLIPS = [(0, 7, "clip_a"), (1, 1, "clip_b"), (2, 11, "clip_c"), (3, 4, "clip_d")]


@pytest.mark.parametrize("perspective", [False, True])
@pytest.mark.parametrize("soma_batch_size", [0, 6])
@pytest.mark.parametrize("mode", ["serial", "threaded"])
def test_three_stage_equals_predictor_run(tmp_path, perspective, soma_batch_size, mode):
    requests, frames_of, camera, predictor, prepare, head, soma, results = _setup(
        tmp_path, perspective, _CLIPS, soma_batch_size=soma_batch_size
    )
    records = []
    if mode == "serial":
        ts.run_serial(prepare, head, soma, requests, records.append)
    else:
        runner = ts.ThreadedThreeStage(prepare, head, soma, soma_videos=2)
        runner.run(iter(requests), records.append)
        assert runner.fatal is None
    reference = _reference(frames_of, camera, perspective, soma_batch_size)

    assert [r["name"] for r in records] == [name for _, _, name in _CLIPS]
    assert all(r["status"] == "ok" for r in records), records
    # Same forward batches, in the same order, with the same bytes.
    want_images = [img for name in results for img in reference[name][1]]
    want_inputs = [x for name in results for x in reference[name][2]]
    got_images = predictor.model.images
    assert [i.shape[0] for i in got_images] == [i.shape[0] for i in want_images]
    assert any(
        i.shape[0] < predictor.batch_size for i in got_images
    )  # partial last batches
    for got, want in zip(got_images, want_images):
        assert torch.equal(got, want)
    for got, want in zip(predictor.model.inputs, want_inputs):
        for key in want:
            assert torch.equal(got[key], want[key]), key
    for name in results:
        _assert_results_equal(results[name], reference[name][0])
    if perspective:
        failed = sum(r["failed_crops"] for r in records)
        assert failed > 0
        for record in records:
            assert record["crops"] + record["failed_crops"] == record["crop_jobs"]
    # perf.json per clip
    for _, _, name in _CLIPS:
        assert os.path.exists(tmp_path / "out" / name / "perf.json")


def test_failures_stay_with_their_video(tmp_path, monkeypatch):
    clips = [
        (0, 7, "ok_1"),
        (1, 5, "bad_detect"),
        (2, 8, "bad_head"),
        (3, 6, "bad_soma"),
        (4, 9, "ok_2"),
    ]
    requests, frames_of, camera, _, prepare, head, soma, results = _setup(
        tmp_path, False, clips, fail_names=("bad_detect",)
    )
    real_head_run = head.run

    head_failures = {"n": 0}

    def head_run(clip, emit, crops=None):
        if clip.request.name != "bad_head":
            return real_head_run(clip, emit, crops)

        def emit_then_fail(batch):
            emit(batch)  # stage 3 already has one batch of this clip
            head_failures["n"] += 1
            raise RuntimeError("injected head failure after one batch")

        return real_head_run(clip, emit_then_fail, crops)

    real_finish = soma.finish

    def finish(clip):
        if clip.request.name == "bad_soma":
            raise ValueError("injected smoothing failure")
        return real_finish(clip)

    monkeypatch.setattr(head, "run", head_run)
    monkeypatch.setattr(soma, "finish", finish)
    records = []
    runner = ts.ThreadedThreeStage(prepare, head, soma)
    runner.run(iter(requests), records.append)
    assert runner.fatal is None
    assert head_failures["n"] == 1
    status = {r["name"]: (r["status"], r.get("error_stage")) for r in records}
    assert status == {
        "ok_1": ("ok", None),
        "bad_detect": ("error", "prepare"),
        "bad_head": ("error", "head"),
        "bad_soma": ("error", "soma"),
        "ok_2": ("ok", None),
    }
    reference = _reference(
        {k: v for k, v in frames_of.items() if k.startswith("ok_")}, camera, False
    )
    assert sorted(results) == ["ok_1", "ok_2"]
    for name in results:
        _assert_results_equal(results[name], reference[name][0])


def test_cuda_error_stops_the_run_and_reports_in_flight(tmp_path, monkeypatch):
    clips = [(0, 7, "first"), (1, 5, "broken"), (2, 8, "never")]
    requests, _, _, _, prepare, head, soma, results = _setup(tmp_path, False, clips)
    real_head_run = head.run

    def head_run(clip, emit, crops=None):
        if clip.request.name == "broken":
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return real_head_run(clip, emit, crops)

    monkeypatch.setattr(head, "run", head_run)
    records = []
    runner = ts.ThreadedThreeStage(prepare, head, soma, poll_s=0.01)
    done = threading.Event()

    def target():
        runner.run(iter(requests), records.append)
        done.set()

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    assert done.wait(60), "run did not stop after a fatal error"
    assert runner.fatal is not None
    by_name = {r["name"]: r["status"] for r in records}
    # The CUDA context is gone: whatever was still in flight is aborted, not
    # finished (stage 3 may or may not have finished "first" before the stop).
    assert by_name["first"] in ("ok", "aborted")
    assert (by_name["first"] == "ok") == ("first" in results)
    assert by_name["broken"] in ("error", "aborted")
    assert by_name.get("never", "aborted") == "aborted"
    assert "never" not in results
    assert len(records) == len({r["name"] for r in records})


class _HeadValues:
    """``forward_step_head`` returning values computed from the images; on CUDA
    it first spins the current stream (stage 2's), so the outputs are written
    late."""

    camera_mode = "sam3db_perspective"

    def __init__(self, spin_cycles=0):
        self.spin_cycles = spin_cycles

    def forward_step_head(self, batch, train=False):
        img = batch["img"]
        if self.spin_cycles:
            torch.cuda._sleep(self.spin_cycles)
        value = img.reshape(img.shape[0], -1)[:, ::101].sum(dim=1)
        return {"value": value, "scaled": value * 2.0}


class _ReadOnCallerStream:
    """Stands in for SOMA: reads the head outputs on the caller's stream,
    optionally after spinning that stream (so stage 2 is ahead of it)."""

    def __init__(self, delay_cycles=0):
        self.delay_cycles = delay_cycles
        self.values = []

    def add(self, batch, hand_data, head):
        if self.delay_cycles:
            torch.cuda._sleep(self.delay_cycles)
        self.values.append(head["value"].clone())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("reader_behind", [False, True], ids=["event", "record_stream"])
def test_cuda_handoff_from_stage_two_stream_to_stage_three(tmp_path, reader_behind):
    """thr mode: stage 2 runs on its own stream; stage 3 (another thread, its
    default stream) must wait for each batch's event before reading, and the
    allocator must not hand stage 2 the memory of a batch stage 3 has not read
    yet (record_stream). Without the wait, ``event`` reads values before the
    spinning head wrote them; without record_stream, ``record_stream`` reads
    blocks stage 2 already reused."""
    import queue as queue_module

    clips = [(0, 30, "cuda_a"), (1, 20, "cuda_b")]
    requests, _, _, predictor, prepare, head_cpu, _, _ = _setup(tmp_path, False, clips)
    config = head_cpu.config
    prepared = [prepare.run(request) for request in requests]
    assert all(clip.error is None for clip in prepared)

    predictor.model = _HeadValues()
    want = []
    for clip in prepared:
        ts.HeadStage(predictor, config).run(
            clip, lambda b: want.append(b.head["value"].clone())
        )

    predictor.device = "cuda"
    # GPU clock cycles: roughly 5 ms per head batch, 40 ms per delayed read.
    predictor.model = _HeadValues(spin_cycles=10_000_000)
    head = ts.HeadStage(predictor, config, own_stream=True)
    soma = ts.SomaStage(predictor, config)
    reader = _ReadOnCallerStream(delay_cycles=80_000_000 if reader_behind else 0)
    soma._batcher = reader
    handoff: queue_module.Queue = queue_module.Queue()

    def stage_two():
        try:
            for clip in prepared:
                head.run(clip, handoff.put)
        finally:
            handoff.put(None)

    worker = threading.Thread(target=stage_two, daemon=True)
    worker.start()
    while (head_batch := handoff.get(timeout=120)) is not None:
        soma.add(head_batch)
        del head_batch  # stage 3 drops its references right away
    worker.join()
    torch.cuda.synchronize()
    assert len(reader.values) == len(want) > 10
    for got, expected in zip(reader.values, want):
        torch.testing.assert_close(got.cpu(), expected, rtol=1e-4, atol=1e-3)


def test_claims_split_one_queue(tmp_path):
    requests = [
        ts.ClipRequest(index=i, name=f"v{i}", video="", intrinsics=None, out_root="")
        for i in range(9)
    ]
    claim_dir = str(tmp_path / "claims")
    os.makedirs(claim_dir)
    a = ts.claim_requests(requests, claim_dir)
    b = ts.claim_requests(requests, claim_dir)
    got_a, got_b = [], []
    for step in range(9):
        target, source = (got_a, a) if step % 3 else (got_b, b)
        item = next(source, None)
        if item is not None:
            target.append(item.index)
    got_a += [r.index for r in a]
    got_b += [r.index for r in b]
    assert sorted(got_a + got_b) == list(range(9))
    assert not set(got_a) & set(got_b)
    assert got_a == sorted(got_a) and got_b == sorted(got_b)
    assert [r.index for r in ts.claim_requests(requests, None)] == list(range(9))


def test_head_batch_round_trip_keeps_values_dtypes_strides():
    base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    head = {
        "output": {
            "a": base.t(),  # non-contiguous
            "b": base.to(torch.bfloat16),
            "flag": False,
            "nested": [base[:, :2], (base[1:, 3],)],
        },
        "batch_size": 4,
        "device": torch.device("cpu"),
    }
    batch = {"bbx_xys": base[:, :3].contiguous(), "hand_type": ["left"] * 4}
    records = [{"image_id": f"{i:06d}"} for i in range(10)]
    packed = ts.pack_head_batch(ts.HeadBatch(4, records[4:8], batch, head))
    got = ts.unpack_head_batch(packed, records, "cpu")
    assert got.start == 4 and got.hand_data == records[4:8]
    assert got.batch["hand_type"] == ["left"] * 4
    for key in ("a", "b"):
        assert got.head["output"][key].dtype == head["output"][key].dtype
        assert got.head["output"][key].stride() == head["output"][key].stride()
        assert torch.equal(got.head["output"][key], head["output"][key])
    assert torch.equal(got.head["output"]["nested"][1][0], base[1:, 3])
    assert got.head["output"]["flag"] is False and got.head["device"] == torch.device(
        "cpu"
    )


# ----------------------------------------------------------------- proc mode (spawned processes)

_PROC_CLIPS = [(0, 7, "p_a"), (1, 1, "p_b"), (2, 5, "p_c")]


def _patch_mirror_in_process():
    import inference.pipeline.predictor as predictor_module
    import inference.pipeline.soma_batching as soma_batching_module

    _fake_mirror.calls = []
    predictor_module.mirror_left_prediction_to_right = _fake_mirror
    soma_batching_module.mirror_left_prediction_to_right = _fake_mirror


class _ContentDetector(_FakeDetector):
    """``_FakeDetector`` that finds the clip by the first frame's bytes (frames are
    copies in another process)."""

    def run(self, image_ids, images_bgr, hands, output_paths_per_hand=None, **_):
        clip, _name = self.clip_of[images_bgr[0].tobytes()]
        return {
            image_id: _boxes(clip, i, frame, hands, self.perspective)
            for i, (image_id, frame) in enumerate(zip(image_ids, images_bgr))
        }


def proc_fake_detector(settings):
    """proc-mode factory (P1): the fake detector."""
    _patch_mirror_in_process()
    clip_of = {
        _frames(clip, count)[0].tobytes(): (clip, name)
        for clip, count, name in settings["test_clips"]
    }
    return _ContentDetector(
        clip_of, settings["hands"], settings["use_perspective_cropping"]
    )


def proc_fake_predictor(settings):
    """proc-mode factory (P2, P3): the fake predictor."""
    _patch_mirror_in_process()
    pred = _predictor(settings["use_perspective_cropping"], settings["soma_batch_size"])
    pred.mhr_presort = {"patched": ["hand_left", "hand_right"], "skipped": {}}
    return pred, 0.0


def proc_failing_predictor(settings):
    """proc-mode factory that fails during startup."""
    raise RuntimeError("injected startup failure")


@pytest.mark.parametrize("perspective", [False, True])
def test_process_pipeline_equals_predictor_run(tmp_path, perspective):
    requests, frames_of, camera, *_ = _setup(tmp_path, perspective, _PROC_CLIPS)
    module = "inference.tests.pipeline.test_three_stage"
    settings = {
        "hands": ["left", "right"],
        "use_perspective_cropping": perspective,
        "batch_size": 3,
        "smooth": False,
        "soma_batch_size": 0,
        "device": "cpu",
        "crop_workers": 2,
        "norm_workers": 2,
        "prepare_ahead": 1,
        "soma_videos": 2,
        "trim_models": True,
        "warm_detector": False,
        "shm_dir": str(tmp_path / "shm"),
        "detector_cfg": None,
        "factories": {
            "detector": f"{module}:proc_fake_detector",
            "predictor": f"{module}:proc_fake_predictor",
        },
        "test_clips": _PROC_CLIPS,
    }
    records = []
    info = ts.run_process_pipeline(
        settings, requests, records.append, ready_timeout_s=600
    )
    assert "abort" not in info, info
    assert info["exitcodes"] == {"soma": 0, "head": 0, "prepare": 0}
    assert info["ready"]["soma"]["mhr_presort"] == {
        "patched": ["hand_left", "hand_right"],
        "skipped": {},
    }
    assert [r["name"] for r in records] == [name for _, _, name in _PROC_CLIPS]
    assert all(r["status"] == "ok" for r in records), records
    assert not os.path.exists(tmp_path / "shm")  # crops removed
    reference = _reference(frames_of, camera, perspective)
    for name, (results, _, _) in reference.items():
        ref_clip = ts.PreparedClip(
            request=next(r for r in requests if r.name == name),
            out_dir=tmp_path / "ref" / name,
            image_ids=[f"{i:06d}" for i in range(len(frames_of[name][1]))],
        )
        ref_clip.out_dir.mkdir(parents=True)
        ts.save_clip_outputs(ref_clip, results, ["left", "right"])
        for hand in ("left", "right"):
            got = np.load(tmp_path / "out" / name / f"{hand}_results.npz")
            want = np.load(ref_clip.out_dir / f"{hand}_results.npz")
            assert sorted(got.files) == sorted(want.files)
            for key in want.files:
                assert got[key].dtype == want[key].dtype, (name, hand, key)
                np.testing.assert_array_equal(
                    got[key], want[key], err_msg=f"{name} {hand} {key}"
                )


def test_proc_startup_abort_with_claim_dir_does_not_abort_other_workers(tmp_path):
    requests, *_ = _setup(tmp_path, False, [(0, 4, "other_worker_clip")])
    claim_dir = tmp_path / "claims"
    claim_dir.mkdir()
    # Claim owned by a different worker PID.
    (claim_dir / "00000.claim").write_text("999999 other_worker_clip\n")
    module = "inference.tests.pipeline.test_three_stage"
    settings = {
        "hands": ["left", "right"],
        "use_perspective_cropping": False,
        "batch_size": 3,
        "smooth": False,
        "soma_batch_size": 0,
        "device": "cpu",
        "crop_workers": 2,
        "norm_workers": 2,
        "prepare_ahead": 1,
        "soma_videos": 2,
        "trim_models": True,
        "warm_detector": False,
        "claim_dir": str(claim_dir),
        "shm_dir": str(tmp_path / "shm_abort"),
        "detector_cfg": None,
        "factories": {
            "detector": f"{module}:proc_fake_detector",
            "predictor": f"{module}:proc_failing_predictor",
        },
        "test_clips": [(0, 4, "other_worker_clip")],
    }
    records = []
    info = ts.run_process_pipeline(
        settings, requests, records.append, ready_timeout_s=60
    )
    assert "abort" in info
    assert records == []
    assert not os.path.exists(tmp_path / "shm_abort")


def test_run_serial_fatal_cuda_error_records_aborted(tmp_path, monkeypatch):
    requests, _, _, _, prepare, head, soma, _ = _setup(tmp_path, False, [(0, 4, "c0")])

    def boom_prepare(_request):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(prepare, "run", boom_prepare)
    records = []
    with pytest.raises(RuntimeError, match="illegal memory access"):
        ts.run_serial(prepare, head, soma, iter(requests), records.append)
    assert len(records) == 1
    assert records[0]["status"] == "aborted"
    assert records[0]["error_stage"] == "prepare"


# ------------------------------------------------------- Track A/B/C wiring tests


def test_soma_stage_begin_passes_defer_geometry_from_smooth(tmp_path):
    """SomaStage.begin forwards defer_geometry=bool(config.smooth) to SomaBatcher."""
    for smooth in (False, True):
        predictor = _predictor(perspective=False, soma_batch_size=0, batch_size=3)
        config = ts.StageConfig(
            hands=["left", "right"],
            use_perspective_cropping=False,
            camera_mode="sam3db_perspective",
            batch_size=3,
            smooth=smooth,
        )
        soma = ts.SomaStage(predictor, config)
        clip = ts.PreparedClip(
            request=ts.ClipRequest(0, "c", str(tmp_path / "c.mp4"), None, str(tmp_path))
        )
        soma.begin(clip)
        assert soma._batcher is not None
        assert soma._batcher.defer_geometry is smooth
        soma.discard()


def test_warm_detector_cuda_iobinding_and_cpu_paths(monkeypatch):
    """warm_detector warms _run_onnx_cuda on cuda_device_id when cuda_input_enabled."""
    cuda_calls = []

    class _FakeCudaInner:
        cuda_input_enabled = True
        cuda_device_id = 2

        def _run_onnx_cuda(self, images, sizes):
            cuda_calls.append((tuple(images.shape), tuple(sizes.shape), images.device))

        def _run(self, images, sizes):
            raise AssertionError("CPU _run must not be called when cuda_input_enabled")

    class _FakeDetectorWrap:
        batch_size = 3
        detector = _FakeCudaInner()

    # Stub torch.zeros / torch.full to return CPU tensors tagged with the requested device.
    class _TaggedTensor:
        def __init__(self, shape, device):
            self.shape = shape
            self.device = device

    monkeypatch.setattr(
        ts.torch,
        "zeros",
        lambda shape, dtype=None, device=None: _TaggedTensor(shape, device),
    )
    monkeypatch.setattr(
        ts.torch,
        "full",
        lambda shape, fill, dtype=None, device=None: _TaggedTensor(shape, device),
    )

    warm = ts.warm_detector(_FakeDetectorWrap())
    assert [w["batch"] for w in warm] == [1, 2, 3]
    assert cuda_calls == [
        ((1, 3, 640, 640), (1, 2), torch.device("cuda", 2)),
        ((2, 3, 640, 640), (2, 2), torch.device("cuda", 2)),
        ((3, 3, 640, 640), (3, 2), torch.device("cuda", 2)),
    ]

    cpu_calls = []

    class _FakeCpuInner:
        cuda_input_enabled = False

        def _run(self, images, sizes):
            cpu_calls.append((images.shape, sizes.shape))

    class _FakeCpuWrap:
        batch_size = 2
        detector = _FakeCpuInner()

    warm_cpu = ts.warm_detector(_FakeCpuWrap())
    assert [w["batch"] for w in warm_cpu] == [1, 2]
    assert cpu_calls == [
        ((1, 3, 640, 640), (1, 2)),
        ((2, 3, 640, 640), (2, 2)),
    ]


def test_detect_chunk_cuda_shared_slices_without_second_h2d():
    """_detect_chunk_cuda_shared passes sub-batches directly to prepare_cuda_tensor."""
    seen_batches = []

    class _FakeInner:
        inference_stream = None

        def prepare_cuda_tensor(
            self, raw_bgr, orig_target_sizes=None, *, ready_event=None
        ):
            seen_batches.append((tuple(raw_bgr.shape), ready_event))
            sizes_cpu = np.full(
                (raw_bgr.shape[0], 2), [raw_bgr.shape[2], raw_bgr.shape[1]], np.int64
            )
            return type(
                "_Prepared",
                (),
                {"raw_images": raw_bgr, "orig_target_sizes_cpu": sizes_cpu},
            )()

        def run_onnx_prepared(self, prepared):
            return (prepared.raw_images.shape[0],)

        def postprocess(self, count, sizes_cpu):
            return [[("det", i, int(sizes_cpu[i, 0]))] for i in range(count)]

    class _FakeDet:
        batch_size = 4
        detector = _FakeInner()

    chunk_gpu = torch.zeros((10, 32, 48, 3), dtype=torch.uint8)
    sentinel_event = object()
    dets = ts._detect_chunk_cuda_shared(_FakeDet(), chunk_gpu, sentinel_event)
    assert len(dets) == 10
    assert seen_batches == [
        ((4, 32, 48, 3), sentinel_event),
        ((4, 32, 48, 3), sentinel_event),
        ((2, 32, 48, 3), sentinel_event),
    ]


def _write_test_video(path, count=9, height=72, width=96, fps=10.0):
    import cv2

    rng = np.random.default_rng(2026)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened()
    for i in range(count):
        frame = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        frame[0, 0] = (i * 17) % 256
        writer.write(frame)
    writer.release()


def _make_rtdetr_detection(
    label_id: int, cx: float, cy: float, size: float, score: float = 0.9
):
    from inference.hand_detector_2d.rtdetr.onnx_model import Detection

    half = size / 2.0
    label = "left_hand" if label_id == 0 else "right_hand"
    return Detection(
        label, label_id, score, (cx - half, cy - half, cx + half, cy + half)
    )


class _FakeStreamRTDetr:
    """Minimal RT-DETR-like detector supporting detect_frames + optional tracking/cleanup."""

    writes_bbox_json = True
    batch_size = 4
    enforce_lr_order = True
    drop_gap_filled = False
    smoothing = None

    def __init__(self, *, use_tracker: bool, with_cleanup_mediapipe: bool = False):
        self.use_tracker = use_tracker
        self.requires_full_clip = with_cleanup_mediapipe
        self.verifier = object() if with_cleanup_mediapipe else None
        self.track_images_types: list[type] = []
        self.verified_pixels: list[tuple[int, int]] = []
        self._frame_counter = 0

    def detect_frames(self, images_bgr):
        out = []
        for frame in images_bgr:
            idx = self._frame_counter
            self._frame_counter += 1
            shift = float(int(frame[0, 0, 0]) % 5)
            dets = [_make_rtdetr_detection(0, 32.0 + shift, 36.0, 22.0, 0.92)]
            if idx % 3 != 1:
                dets.append(_make_rtdetr_detection(1, 64.0, 34.0 + shift, 20.0, 0.88))
            out.append(dets)
        return out

    def track_boxes(
        self, image_ids, detections, hands, image_size, *, frame_times, images_bgr=None
    ):
        assert len(detections) == len(image_ids)
        assert len(frame_times) == len(image_ids)
        self.track_images_types.append(type(images_bgr))
        if self.verifier is not None:
            assert images_bgr is not None
            # Exercise random-access indexing (as MediaPipe LazyVerifier does).
            for idx in (len(image_ids) - 1, 0, len(image_ids) // 2):
                self.verified_pixels.append((idx, int(images_bgr[idx][0, 0, 0])))
        from inference.hand_detector_2d.rtdetr.detector import boxes_from_tracks

        return boxes_from_tracks(
            image_ids,
            detections,
            hands,
            image_width=image_size[0],
            enforce_lr_order=self.enforce_lr_order,
            drop_gap_filled=self.drop_gap_filled,
            smoothing=None,
            frame_times=None,
        )

    @staticmethod
    def log_tracking(info, hands):
        _ = (info, hands)


@pytest.mark.parametrize("use_gpu_crop_path", [False, True])
def test_prepare_stage_regime_a_streaming_parity(
    tmp_path, monkeypatch, use_gpu_crop_path
):
    """Regime A (non-tracker RT-DETR) matches CPU reference on both CPU and GPU crop paths."""
    import json

    video_path = tmp_path / "clip_a.mp4"
    _write_test_video(video_path, count=8)
    intr_path = tmp_path / "intr.json"
    intr_path.write_text(json.dumps(_PINHOLE_JSON))

    config = ts.StageConfig(
        hands=["left", "right"],
        use_perspective_cropping=True,
        camera_mode="sam3db_perspective",
        batch_size=3,
        smooth=False,
        crop_workers=2,
    )
    det = _FakeStreamRTDetr(use_tracker=False)
    prepare = ts.PrepareStage(det, config, device="cpu")
    prepare.stream_chunk_size = 3
    prepare.pyav_threads = 2
    if use_gpu_crop_path:
        monkeypatch.setattr(prepare, "_use_gpu_perspective_crop", lambda _cam: True)

    req = ts.ClipRequest(
        0, "clip_a", str(video_path), str(intr_path), str(tmp_path / "out_a")
    )
    clip = prepare.run(req)
    assert clip.error is None, clip.error_traceback
    assert clip.frame_regime == "A"
    assert len(clip.image_ids) == 8
    assert len(clip.records) == len(clip.crops) > 0
    assert (clip.out_dir / "clip_a_left_bbox.json").is_file()
    assert (clip.out_dir / "clip_a_right_bbox.json").is_file()

    # Compare crops bit-for-bit against direct CPU perspective_crop_uint8 on decoded frames.
    frames = ts.decode_all_frames(str(video_path))
    camera = _camera()
    rec_iter = iter(zip(clip.records, clip.crops))
    for i, img_id in enumerate(clip.image_ids):
        for hand in config.hands:
            bbox = clip.bboxes_per_image[img_id].get(hand)
            if bbox is None:
                continue
            rec, got_crop = next(rec_iter)
            _, _, ref = ts.build_crop_record(
                (img_id, hand, frames[i], bbox, camera),
                use_perspective_cropping=True,
                camera_mode=config.camera_mode,
            )
            assert rec["image_id"] == ref["image_id"]
            assert rec["real_hand_side"] == ref["real_hand_side"]
            np.testing.assert_array_equal(got_crop, ref["crop_u8"])


@pytest.mark.parametrize("use_gpu_crop_path", [False, True])
def test_prepare_stage_regime_b_vs_c_and_seekable_mediapipe(
    tmp_path, monkeypatch, use_gpu_crop_path
):
    """Regime B (RAM-cached) and Regime C (2-pass PyAV + SeekablePyAVFrames) produce identical outputs."""
    import json

    from inference.media._pyav_video import SeekablePyAVFrames

    video_path = tmp_path / "clip_bc.mp4"
    _write_test_video(video_path, count=9)
    intr_path = tmp_path / "intr.json"
    intr_path.write_text(json.dumps(_PINHOLE_JSON))

    config = ts.StageConfig(
        hands=["left", "right"],
        use_perspective_cropping=True,
        camera_mode="sam3db_perspective",
        batch_size=3,
        smooth=False,
        crop_workers=2,
    )

    # Regime B: ample RAM budget.
    det_b = _FakeStreamRTDetr(use_tracker=True, with_cleanup_mediapipe=True)
    prep_b = ts.PrepareStage(det_b, config, device="cpu")
    prep_b.ram_cache_budget_bytes = 64 * 1024**2
    prep_b.stream_chunk_size = 3
    prep_b.pyav_threads = 2
    if use_gpu_crop_path:
        monkeypatch.setattr(prep_b, "_use_gpu_perspective_crop", lambda _cam: True)
    clip_b = prep_b.run(
        ts.ClipRequest(
            0, "clip_bc", str(video_path), str(intr_path), str(tmp_path / "out_b")
        )
    )
    assert clip_b.error is None, clip_b.error_traceback
    assert clip_b.frame_regime == "B"
    assert det_b.track_images_types == [list]

    # Regime C: tiny RAM budget forces 2-pass streaming + SeekablePyAVFrames for MediaPipe.
    det_c = _FakeStreamRTDetr(use_tracker=True, with_cleanup_mediapipe=True)
    prep_c = ts.PrepareStage(det_c, config, device="cpu")
    prep_c.ram_cache_budget_bytes = 1
    prep_c.stream_chunk_size = 3
    prep_c.pyav_threads = 2
    if use_gpu_crop_path:
        monkeypatch.setattr(prep_c, "_use_gpu_perspective_crop", lambda _cam: True)
    clip_c = prep_c.run(
        ts.ClipRequest(
            0, "clip_bc", str(video_path), str(intr_path), str(tmp_path / "out_c")
        )
    )
    assert clip_c.error is None, clip_c.error_traceback
    assert clip_c.frame_regime == "C"
    assert det_c.track_images_types == [SeekablePyAVFrames]
    assert det_c.verified_pixels == det_b.verified_pixels

    # Regime B->C mid-stream spill when metadata underestimates num_frames.
    orig_meta = ts.video_meta
    monkeypatch.setattr(
        ts,
        "video_meta",
        lambda path: {**orig_meta(path), "num_frames": 1},
    )
    det_spill = _FakeStreamRTDetr(use_tracker=True, with_cleanup_mediapipe=True)
    prep_spill = ts.PrepareStage(det_spill, config, device="cpu")
    # Budget fits 1 frame (72*96*3 = 20736 B) so it enters Regime B, then spills on chunk 1 (3 frames).
    prep_spill.ram_cache_budget_bytes = 30_000
    prep_spill.stream_chunk_size = 3
    prep_spill.pyav_threads = 2
    if use_gpu_crop_path:
        monkeypatch.setattr(prep_spill, "_use_gpu_perspective_crop", lambda _cam: True)
    clip_spill = prep_spill.run(
        ts.ClipRequest(
            0, "clip_bc", str(video_path), str(intr_path), str(tmp_path / "out_s")
        )
    )
    assert clip_spill.error is None, clip_spill.error_traceback
    assert clip_spill.frame_regime == "C"
    assert det_spill.track_images_types == [SeekablePyAVFrames]

    # All three regimes produce bit-identical crops and metadata.
    for other in (clip_c, clip_spill):
        assert other.image_ids == clip_b.image_ids
        assert len(other.crops) == len(clip_b.crops)
        for c_got, c_ref in zip(other.crops, clip_b.crops):
            np.testing.assert_array_equal(c_got, c_ref)
        for r_got, r_ref in zip(other.records, clip_b.records):
            assert r_got["image_id"] == r_ref["image_id"]
            assert r_got["real_hand_side"] == r_ref["real_hand_side"]
            np.testing.assert_allclose(r_got["model_K"], r_ref["model_K"], atol=1e-6)
            np.testing.assert_allclose(
                r_got["model_bbx_xys"], r_ref["model_bbx_xys"], atol=1e-6
            )
