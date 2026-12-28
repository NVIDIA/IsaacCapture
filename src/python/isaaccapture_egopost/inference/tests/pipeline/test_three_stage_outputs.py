# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Three-stage exports and clip lifetimes with a CPU-only split model."""

import errno
import gc
import json
import weakref
from functools import partial

import numpy as np
import pytest

pytest.importorskip("cv2")

from inference.pipeline import pipeline_three_stage as ts  # noqa: E402
from inference.tests.pipeline.test_soma_batching import _K, _predictor  # noqa: E402


class _SparseDetector:
    writes_bbox_json = False

    def run(self, image_ids, **_):
        return {key: {"left": [32, 32, 16]} for key in image_ids[1::2]}


def _request(tmp_path, index, count):
    name = f"clip{index}"
    return ts.ClipRequest(
        index,
        name,
        f"{name}.mp4",
        None,
        str(tmp_path),
        frames=[np.full((64, 64, 3), 128, np.uint8) for _ in range(count)],
        camera=_K,
        fps=24.0,
    )


def _stages(*, writer=None, **options):
    predictor = _predictor(soma_batch_size=0)
    predictor.smooth = False
    predictor._use_perspective_cropping = False
    config = ts.StageConfig(
        hands=["left", "right"],
        use_perspective_cropping=False,
        camera_mode=predictor.model.camera_mode,
        batch_size=predictor.batch_size,
        smooth=False,
        **options,
    )
    return (
        ts.PrepareStage(_SparseDetector(), config),
        ts.HeadStage(predictor, config),
        ts.SomaStage(predictor, config, writer=writer),
    )


def _finish(stages, request):
    prepare, head, soma = stages
    clip = prepare.run(request)
    assert clip.error is None, clip.error_traceback
    soma.begin(clip)
    head.run(clip, soma.add)
    return soma.finish(clip)


@pytest.mark.parametrize("per_frame", [False, True])
@pytest.mark.parametrize("save_npzs", [False, True])
def test_qc_drop_preserves_finalized_sparse_predictions(tmp_path, per_frame, save_npzs):
    stages = _stages(
        per_frame_results=per_frame,
        save_npzs=save_npzs,
        postprocessing_qc=True,
        qc_max_bad_frac=1.0,
    )

    def invalidate_joint(results_per_hand, *args, **kwargs):
        results_per_hand["left"]["000003"]["pred_keypoints_3d"][0, 0] = np.nan
        return results_per_hand

    def save_results(results_per_hand, output_paths_per_hand):
        for hand, results in results_per_hand.items():
            for key, result in results.items():
                path = output_paths_per_hand[hand][key]
                np.savez(path, joints=result["pred_keypoints_3d"])

    predictor = stages[-1].predictor
    predictor.postprocess_results = invalidate_joint
    predictor.save_results = save_results
    assert _finish(stages, _request(tmp_path, 0, 5)) == {"left": 2, "right": 0}

    out = tmp_path / "clip0"
    report = json.loads((out / "quality_control.json").read_text())
    assert report["drop"] is True
    assert report["missing_frames"] == {"left": [0, 2, 3, 4], "right": list(range(5))}
    ids = ["000001", "000003"]
    if per_frame:
        expected = {f"left/results/{key}.npz" for key in ids}
        with np.load(out / "left/results/000003.npz") as data:
            assert np.isnan(data["joints"][0, 0])
    else:
        expected = {"left_results.npz", "right_results.npz"}
        with np.load(out / "left_results.npz") as data:
            assert data["frame_names"].tolist() == ids
            assert np.isnan(data["joints"][1, 0, 0])
        with np.load(out / "right_results.npz") as data:
            assert data["num_frames"] == 0 and data["frame_names"].size == 0
    if save_npzs:
        expected.update(f"frame{key}_left_soma.npz" for key in ids)
        with np.load(out / "frame000003_left_soma.npz") as data:
            assert np.isnan(data["joints"][0, 0])
    assert {str(p.relative_to(out)) for p in out.rglob("*.npz")} == expected


def test_no_detections_reports_qc_before_failing(tmp_path):
    with pytest.raises(RuntimeError, match="0/1 frames inferred"):
        _finish(_stages(postprocessing_qc=True), _request(tmp_path, 0, 1))
    report = json.loads((tmp_path / "clip0/quality_control.json").read_text())
    assert report["drop"] is True
    assert report["missing_frames"] == {"left": [0], "right": [0]}


def test_shared_crops_publish_only_complete_clips(tmp_path, monkeypatch):
    prepare, *_ = _stages()
    store = partial(ts._write_shared_crops, str(tmp_path))
    write_header = np.lib.format.write_array_header_1_0

    def out_of_space(output, header):
        write_header(output, header)
        output.write(b"partial crop")
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as m:
        m.setattr(np.lib.format, "write_array_header_1_0", out_of_space)
        failed = prepare.run(_request(tmp_path, 0, 4), crops_out=store)
    assert failed.error_stage == "prepare" and "No space left" in failed.error
    assert failed.crops_path is None
    empty = prepare.run(_request(tmp_path, 1, 1), crops_out=store)
    assert empty.error is None and empty.crops_path is None
    assert not list(tmp_path.glob("*.npy"))

    request = _request(tmp_path, 2, 4)
    request.frames[3].fill(42)
    expected = prepare.run(request).crops
    clip = prepare.run(request, crops_out=store)
    assert clip.error is None and clip.crops is None
    pixels = np.load(clip.crops_path, mmap_mode="r")
    assert pixels.dtype == np.uint8 and len(pixels) == len(clip.records) == 2
    np.testing.assert_array_equal(pixels, expected)


def test_writer_failure_releases_geometry_and_stage_is_reusable(tmp_path):
    meshes = []

    def writer(clip, results, hands):
        meshes.append(weakref.ref(results["left"]["000001"]["pred_vertices"]))
        if clip.request.index == 0:
            raise OSError("disk full")
        return {hand: len(results[hand]) for hand in hands}

    stages = _stages(writer=writer)
    with pytest.raises(OSError, match="disk full"):
        _finish(stages, _request(tmp_path, 0, 5))
    gc.collect()
    assert meshes[0]() is None
    for index, count in ((1, 2), (2, 4)):
        counts = _finish(stages, _request(tmp_path, index, count))
        assert counts == {"left": count // 2, "right": 0}
        gc.collect()
        assert meshes[index]() is None


def test_perf_output_aggregates_decoded_frame_counts_in_order(tmp_path):
    path = tmp_path / "metrics" / "run.json"
    requests = [_request(tmp_path, 0, 5), _request(tmp_path, 1, 2)]
    records = []
    ts.run_serial(*_stages(perf_output=str(path)), requests, records.append)
    assert [r["status"] for r in records] == ["ok", "ok"], records
    perf = json.loads(path.read_text())
    assert perf["frames"] == [5, 2]
    assert perf["stages"]["total_wall"]["count"] == 2


def test_serial_releases_crops_before_export_and_excludes_failed_items(tmp_path):
    def writer(clip, results, hands):
        assert clip.crops is None
        if clip.request.index == 1:
            raise OSError("injected disk error")
        return {hand: len(results[hand]) for hand in hands}

    output = tmp_path / "combined.json"
    stages = _stages(perf_output=str(output), writer=writer)
    requests = [_request(tmp_path, i, n) for i, n in enumerate([2, 3, 4])]
    records = []
    ts.run_serial(*stages, requests, records.append)
    assert [r["status"] for r in records] == ["ok", "error", "ok"]
    assert json.loads(output.read_text())["frames"] == [2, 4]


def test_second_hand_write_failure_preserves_previous_pair(tmp_path, monkeypatch):
    from inference.pipeline import results_io

    stages = _stages()
    first = _request(tmp_path, 0, 5)
    _finish(stages, first)
    folder = tmp_path / "clip0"
    old = {p.name: p.read_bytes() for p in folder.glob("*_results.npz")}
    original = results_io.save_hand_results_clip

    def fail_right(path, names, results):
        if path.name == "right_results.npz":
            raise OSError("injected disk error")
        original(path, names, results)

    monkeypatch.setattr(results_io, "save_hand_results_clip", fail_right)
    with pytest.raises(OSError, match="disk error"):
        _finish(stages, _request(tmp_path, 0, 2))
    assert {p.name: p.read_bytes() for p in folder.glob("*_results.npz")} == old
    assert not list(folder.glob(".egohand-*"))


def test_reusing_partial_frame_output_requires_fresh_root(tmp_path):
    stages = _stages(per_frame_results=True)
    _finish(stages, _request(tmp_path, 0, 5))
    prior = tmp_path / "clip0/left/results/000003.npz"
    saved = prior.read_bytes()
    clip = stages[0].run(_request(tmp_path, 0, 2))
    assert clip.error_stage == "prepare" and "fresh out_root" in clip.error
    assert prior.read_bytes() == saved


@pytest.mark.parametrize("failure", ["render", "publish"])
def test_failed_rerun_preserves_prior_quality_and_geometry(
    tmp_path, monkeypatch, failure
):
    from inference.visualization import three_stage as rendering

    stages = _stages(postprocessing_qc=True)
    _finish(stages, _request(tmp_path, 0, 5))
    folder = tmp_path / "clip0"
    files = ["quality_control.json", "left_results.npz", "right_results.npz"]
    previous = {name: (folder / name).read_bytes() for name in files}
    if failure == "render":
        stages[-1].config.save_images = True

        def fail_render(*args):
            raise OSError("injected render error")

        monkeypatch.setattr(rendering, "render_prepared_clip", fail_render)
    else:
        replace = type(folder).replace
        published = []

        def fail_publish(path, target):
            if target.parent == folder and path.parent.name == "new":
                published.append(path.name)
                if len(published) == 2:
                    raise OSError("injected publish error")
            return replace(path, target)

        monkeypatch.setattr(type(folder), "replace", fail_publish)
    with pytest.raises(OSError, match=f"injected {failure} error"):
        _finish(stages, _request(tmp_path, 0, 2))
    assert {name: (folder / name).read_bytes() for name in files} == previous
    assert not list(folder.glob(".egohand-*"))
