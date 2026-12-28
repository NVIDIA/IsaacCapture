# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Tests for ``inference.pipeline.mhr_presort`` and its predictor/CLI wiring.

Real-model tests require ``py-soma-x`` with its MHR asset (skipped otherwise);
the CUDA kernel-count check requires a GPU.
"""

import logging
import sys

import pytest
import torch
from torch import nn

from inference.cli import parse_args
from inference.pipeline import mhr_presort
from inference.pipeline import predictor as predictor_module
from inference.pipeline.mhr_presort import (
    PresortedMHR,
    apply_mhr_presort,
    check_mhr_torchscript,
    presort_mhr_sparse,
    presort_required,
)


class _Wrapper(nn.Module):
    """Same shape as py-soma-x's NonPersistentModuleWrapper."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class MHRDemo(nn.Module):  # same original_name as the real model, other code
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1


def test_unknown_code_is_left_alone():
    holder = nn.Module()
    holder.mhr = _Wrapper(torch.jit.script(MHRDemo()))
    holder.other = _Wrapper(torch.jit.script(nn.ReLU()))
    before_mhr, before_other = holder.mhr.module, holder.other.module
    info = presort_mhr_sparse(holder)
    assert info["patched"] == []
    assert list(info["skipped"]) == ["mhr"]
    assert holder.mhr.module is before_mhr
    assert holder.other.module is before_other


def _load_mhr(device):
    soma = pytest.importorskip("soma")
    try:
        path = soma.get_assets_dir() / "MHR" / "mhr_model_lod1.pt"
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no soma assets: {exc}")
    if not path.exists():
        pytest.skip(f"no MHR asset at {path}")
    return torch.jit.load(str(path), map_location=device)


def _inputs(batch, device, pose_scale):
    """MHRHandIdentityModel passes a zero pose (pose_scale=0); a pose makes the
    sparse product non-zero, where cuSPARSE itself is not bitwise repeatable."""
    g = torch.Generator().manual_seed(5)
    identity = torch.randn(batch, 45, generator=g) * 0.5
    params = torch.zeros(batch, 204)
    params[:, 136:] = torch.randn(batch, 68, generator=g) * 0.1  # scales
    params[:, 130:136] = torch.randn(batch, 6, generator=g) * 0.1
    params[:, :130] = torch.randn(batch, 130, generator=g) * pose_scale
    face = torch.zeros(batch, 72)
    return identity.to(device), params.to(device), face.to(device)


def _max_diff(a, b):
    return float((a - b).abs().max())


def _check_against_torchscript(device):
    ts = _load_mhr(device)
    assert check_mhr_torchscript(ts) is None
    holder = nn.Module()
    holder.mhr = _Wrapper(ts)
    info = presort_mhr_sparse(holder)
    assert info == {"patched": ["mhr"], "skipped": {}}
    assert isinstance(holder.mhr.module, PresortedMHR)
    assert presort_mhr_sparse(holder)["patched"] == []  # idempotent
    pc = ts.pose_correctives_model
    sparse_ts = getattr(pc.pose_dirs_predictor, "0")
    for pose_scale in (0.0, 0.2):
        identity, params, face = _inputs(8, device, pose_scale)
        with torch.no_grad():
            jp = ts.character_torch.model_parameters_to_joint_parameters(
                torch.cat([params, torch.zeros_like(identity)], 1)
            )
            feats = pc._pose_features_from_joint_params(jp)
            a, a2 = sparse_ts(feats), sparse_ts(feats)
            b = torch.matmul(holder.mhr.module._sparse_matrix(), feats.T).T
            verts_ts, skel_ts = ts(identity, params, face)
            verts_new, skel_new = holder.mhr(identity, params, face)
            verts_ts2, _ = ts(identity, params, face)
        assert torch.equal(skel_ts, skel_new)
        if pose_scale == 0.0 or device == "cpu":
            assert torch.equal(a, b)
        else:  # cuSPARSE SpMM differs run to run by a few ulp
            assert _max_diff(a, b) <= max(_max_diff(a, a2), 1e-6)
        # skin_points itself is not bitwise repeatable on CUDA (3e-5 cm run to run)
        noise = _max_diff(verts_ts, verts_ts2)
        tol = 1e-6 if device == "cpu" else 1e-4
        assert _max_diff(verts_ts, verts_new) <= max(noise, tol)

    # Verify apply_correctives=False matches TorchScript too.
    identity, params, face = _inputs(4, device, 0.2)
    with torch.no_grad():
        verts_ts, skel_ts = ts(identity, params, face, apply_correctives=False)
        verts_new, skel_new = holder.mhr(
            identity, params, face, apply_correctives=False
        )
    assert torch.equal(skel_ts, skel_new)
    tol = 1e-6 if device == "cpu" else 1e-4
    assert _max_diff(verts_ts, verts_new) <= tol

    # Verify outer autocast does not alter eager sparse precision.
    if device in ("cpu", "cuda"):
        with torch.no_grad(), torch.amp.autocast(device, dtype=torch.bfloat16):
            verts_ac, skel_ac = holder.mhr(identity, params, face)
        with torch.no_grad():
            verts_ref, skel_ref = ts(identity, params, face)
        assert torch.equal(skel_ref, skel_ac)
        assert _max_diff(verts_ref, verts_ac) <= tol
    return ts, holder


def test_same_outputs_cpu():
    _check_against_torchscript("cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_no_merge_sort_kernels_cuda():
    ts, holder = _check_against_torchscript("cuda")
    identity, params, face = _inputs(512, "cuda", 0.0)

    def merge_sort_kernels(fn):
        with torch.no_grad():
            fn(identity, params, face)  # warm up
            torch.cuda.synchronize()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                fn(identity, params, face)
                torch.cuda.synchronize()
        return sum(e.count for e in prof.key_averages() if "DeviceMergeSort" in e.key)

    assert merge_sort_kernels(ts) > 0  # the TorchScript forward sorts every call
    assert merge_sort_kernels(holder.mhr) == 0


def test_cache_follows_parameters_cpu():
    ts = _load_mhr("cpu")
    holder = nn.Module()
    holder.mhr = _Wrapper(ts)
    assert presort_mhr_sparse(holder)["patched"] == ["mhr"]
    first = holder.mhr.module._sparse_matrix()
    assert holder.mhr.module._sparse_matrix() is first  # reused while unchanged
    holder.double()  # _apply drops the old cache immediately; next call rebuilds
    assert holder.mhr.module._cache is None
    second = holder.mhr.module._sparse_matrix()
    assert second is not first and second.dtype == torch.float64
    weight = getattr(ts.pose_correctives_model.pose_dirs_predictor, "0").sparse_weight
    assert torch.equal(second.values(), weight.detach())


def test_presorted_mhr_rejects_1d_inputs():
    wrapped = PresortedMHR(torch.jit.script(MHRDemo()))
    with pytest.raises(AssertionError, match="identity coeffs"):
        wrapped(torch.zeros(45), torch.zeros(1, 204), torch.zeros(1, 72))
    with pytest.raises(AssertionError, match="face expressions coeffs"):
        wrapped(torch.zeros(1, 45), torch.zeros(1, 204), torch.zeros(72))


class _FakeSparse(nn.Module):
    def __init__(self, idx, weight, shape):
        super().__init__()
        self.register_buffer("sparse_indices", idx)
        self.register_buffer("sparse_weight", weight)
        self.sparse_shape = shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FakePoseCorrectives(nn.Module):
    def __init__(self, sparse):
        super().__init__()
        self.pose_dirs_predictor = nn.Sequential(sparse, nn.ReLU(), nn.Linear(2, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FakeMHRTree(nn.Module):
    def __init__(self, idx, weight, shape):
        super().__init__()
        self.pose_correctives_model = _FakePoseCorrectives(
            _FakeSparse(idx, weight, shape)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _script_fake_mhr(idx, weight, shape, monkeypatch):
    ts = torch.jit.script(_FakeMHRTree(idx, weight, shape))
    digests = {
        name: mhr_presort._code_digest(mhr_presort._get(ts, name))
        for name in mhr_presort._KNOWN_CODE
    }
    monkeypatch.setattr(mhr_presort, "_KNOWN_CODE", digests)
    return ts


def test_check_mhr_torchscript_missing_submodule(monkeypatch):
    assert check_mhr_torchscript(nn.Linear(2, 2)) == "not a TorchScript module"
    bare = torch.jit.script(MHRDemo())
    monkeypatch.setattr(
        mhr_presort,
        "_KNOWN_CODE",
        {"": mhr_presort._code_digest(bare), "missing_sub": "0" * 16},
    )
    assert "no submodule 'missing_sub'" in check_mhr_torchscript(bare)


def test_check_mhr_torchscript_invariants(monkeypatch):
    valid_idx = torch.tensor([[0, 0, 1], [0, 2, 1]], dtype=torch.int64)
    valid_w = torch.tensor([1.0, 2.0, 3.0])
    assert (
        check_mhr_torchscript(_script_fake_mhr(valid_idx, valid_w, [2, 3], monkeypatch))
        is None
    )

    # Bad sparse_shape length or non-positive dims
    bad_shape = _script_fake_mhr(valid_idx, valid_w, [2], monkeypatch)
    assert "unexpected sparse shape" in check_mhr_torchscript(bad_shape)

    # Mismatched weight length
    bad_len = _script_fake_mhr(valid_idx, torch.tensor([1.0, 2.0]), [2, 3], monkeypatch)
    assert "unexpected sparse layout" in check_mhr_torchscript(bad_len)

    # Floating-point indices
    bad_dtype = _script_fake_mhr(valid_idx.float(), valid_w, [2, 3], monkeypatch)
    assert "unexpected sparse layout" in check_mhr_torchscript(bad_dtype)

    # Negative index
    neg_idx = torch.tensor([[-1, 0, 1], [0, 2, 1]], dtype=torch.int64)
    assert "strictly increasing" in check_mhr_torchscript(
        _script_fake_mhr(neg_idx, valid_w, [2, 3], monkeypatch)
    )

    # Out-of-bounds index
    oob_idx = torch.tensor([[0, 0, 2], [0, 2, 1]], dtype=torch.int64)
    assert "strictly increasing" in check_mhr_torchscript(
        _script_fake_mhr(oob_idx, valid_w, [2, 3], monkeypatch)
    )

    # Duplicate / unsorted indices
    dup_idx = torch.tensor([[0, 0, 1], [1, 1, 0]], dtype=torch.int64)
    assert "strictly increasing" in check_mhr_torchscript(
        _script_fake_mhr(dup_idx, valid_w, [2, 3], monkeypatch)
    )


def _unknown_mhr_holder():
    holder = nn.Module()
    holder.mhr = _Wrapper(torch.jit.script(MHRDemo()))
    return holder


def test_unpatched_mhr_raises_where_the_sort_can_fault(monkeypatch):
    monkeypatch.setattr(mhr_presort, "presort_required", lambda device: "exposed")
    with pytest.raises(RuntimeError, match="no-mhr_presorted_sparse"):
        apply_mhr_presort(_unknown_mhr_holder(), "cuda")


def test_partial_unpatched_mhr_is_detected(monkeypatch):
    monkeypatch.setattr(mhr_presort, "presort_required", lambda device: "exposed")
    valid_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    valid_w = torch.tensor([1.0, 2.0])
    good_ts = _script_fake_mhr(valid_idx, valid_w, [2, 2], monkeypatch)

    holder = nn.Module()
    holder.patched = _Wrapper(PresortedMHR(good_ts))
    # A second MHRDemo attached directly without a wrapper must still trigger failure.
    holder.unwrapped = torch.jit.script(MHRDemo())
    with pytest.raises(RuntimeError, match="could not be coalesced"):
        apply_mhr_presort(holder, "cuda")


def test_shared_mhr_instance_unwrapped_path_is_detected(monkeypatch):
    monkeypatch.setattr(mhr_presort, "presort_required", lambda device: "exposed")
    shared_ts = torch.jit.script(MHRDemo())

    holder = nn.Module()
    holder.patched = _Wrapper(PresortedMHR(shared_ts))
    # Same MHRDemo instance reachable via another unwrapped attribute must still be caught.
    holder.unwrapped = shared_ts
    with pytest.raises(RuntimeError, match="could not be coalesced"):
        apply_mhr_presort(holder, "cuda")


def test_cache_build_failure_leaves_model_unmodified_for_retry(monkeypatch):
    valid_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    valid_w = torch.tensor([1.0, 2.0])

    class _NamedMHRDemo(_FakeMHRTree):
        pass

    _NamedMHRDemo.__name__ = "MHRDemo"

    def make_mhr():
        ts = torch.jit.script(_NamedMHRDemo(valid_idx, valid_w, [2, 2]))
        digests = {
            name: mhr_presort._code_digest(mhr_presort._get(ts, name))
            for name in mhr_presort._KNOWN_CODE
        }
        monkeypatch.setattr(mhr_presort, "_KNOWN_CODE", digests)
        return ts

    ts_left, ts_right = make_mhr(), make_mhr()
    holder = nn.Module()
    holder.left = _Wrapper(ts_left)
    holder.right = _Wrapper(ts_right)

    real_build = PresortedMHR._sparse_matrix
    calls = 0

    def fail_on_second(self):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("transient OOM during sparse build")
        return real_build(self)

    monkeypatch.setattr(PresortedMHR, "_sparse_matrix", fail_on_second)
    with pytest.raises(RuntimeError, match="transient OOM"):
        apply_mhr_presort(holder, "cpu")

    # Neither wrapper may be left partially replaced after a failed build.
    assert holder.left.module is ts_left
    assert holder.right.module is ts_right

    # Retrying after the transient failure succeeds and warms both caches.
    monkeypatch.setattr(PresortedMHR, "_sparse_matrix", real_build)
    info = apply_mhr_presort(holder, "cpu")
    assert info == {"patched": ["left", "right"], "skipped": {}}
    assert isinstance(holder.left.module, PresortedMHR)
    assert isinstance(holder.right.module, PresortedMHR)
    assert holder.left.module._cache is not None
    assert holder.right.module._cache is not None


def test_unpatched_mhr_only_warns_elsewhere(monkeypatch, caplog):
    monkeypatch.setattr(mhr_presort, "presort_required", lambda device: None)
    holder = _unknown_mhr_holder()
    before = holder.mhr.module
    with caplog.at_level(logging.WARNING):
        info = apply_mhr_presort(holder, "cpu")
    assert list(info["skipped"]) == ["mhr"]
    assert holder.mhr.module is before
    assert "could not be coalesced" in caplog.text


def test_model_without_mhr_is_fine(monkeypatch):
    monkeypatch.setattr(mhr_presort, "presort_required", lambda device: "exposed")
    holder = nn.Module()
    holder.other = _Wrapper(torch.jit.script(nn.ReLU()))
    assert apply_mhr_presort(holder, "cuda") == {"patched": [], "skipped": {}}


@pytest.mark.parametrize(
    "cuda,device,avail,capability,exposed",
    [
        ("13.0", "cuda", True, (9, 0), True),
        ("13.0.1", "cuda:0", True, (12, 0), True),
        ("13.0", "cuda", False, (12, 0), False),
        ("13.0", "cuda", True, (8, 9), False),
        ("12.8", "cuda", True, (12, 0), False),
        (None, "cuda", True, (12, 0), False),
        ("13.0", "cpu", True, (12, 0), False),
    ],
)
def test_presort_required(monkeypatch, cuda, device, avail, capability, exposed):
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: avail)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d=None: capability)
    assert (presort_required(device) is not None) is exposed


@pytest.mark.parametrize("profile", ["full", "release"])
def test_cli_mhr_presorted_sparse_flag(monkeypatch, profile):
    monkeypatch.setenv("EGOHAND_RUNTIME_PROFILE", profile)
    base = [
        "run_egohand_inference_pipeline.py",
        "--input",
        "clip.mp4",
        "--output_dir",
        "out",
    ]
    monkeypatch.setattr(sys, "argv", base)
    assert parse_args().mhr_presorted_sparse is True
    monkeypatch.setattr(sys, "argv", [*base, "--no-mhr_presorted_sparse"])
    assert parse_args().mhr_presorted_sparse is False


def test_from_checkpoint_wiring_without_soma_assets(monkeypatch, caplog):
    model = nn.Module()
    calls: list[tuple[nn.Module, str]] = []

    def fake_apply(mod, dev):
        calls.append((mod, dev))
        return {"patched": ["hand_left", "hand_right"], "skipped": {}}

    monkeypatch.setattr(mhr_presort, "apply_mhr_presort", fake_apply)
    monkeypatch.setattr(
        predictor_module,
        "load_egohand_model",
        lambda *args, **kwargs: (model, "egohand.EgoHand"),
    )

    def init(self, model, batch_size, device="cuda", **kwargs):
        self.model = model
        self.mhr_presort = None

    monkeypatch.setattr(predictor_module.EgoHandPredictor, "__init__", init)

    off = predictor_module.EgoHandPredictor.from_checkpoint(
        "x.ckpt", "assets", batch_size=1, device="cpu", mhr_presorted_sparse=False
    )
    assert off.mhr_presort is None
    assert calls == []

    with caplog.at_level(logging.WARNING):
        on = predictor_module.EgoHandPredictor.from_checkpoint(
            "x.ckpt", "assets", batch_size=1, device="cpu"
        )
    assert calls == [(model, "cpu")]
    assert on.mhr_presort == {"patched": ["hand_left", "hand_right"], "skipped": {}}
    assert "MHR sparse layer coalesced at load: 2 model(s)" in caplog.text


def test_from_checkpoint_presorts_both_hand_models(monkeypatch, caplog):
    model = nn.Module()
    model.hand_left = _Wrapper(_load_mhr("cpu"))
    model.hand_right = _Wrapper(_load_mhr("cpu"))
    monkeypatch.setattr(
        predictor_module,
        "load_egohand_model",
        lambda *args, **kwargs: (model, "egohand.EgoHand"),
    )

    def init(self, model, batch_size, device="cuda", **kwargs):
        self.model = model
        self.mhr_presort = None

    monkeypatch.setattr(predictor_module.EgoHandPredictor, "__init__", init)

    off = predictor_module.EgoHandPredictor.from_checkpoint(
        "x.ckpt", "assets", batch_size=1, device="cpu", mhr_presorted_sparse=False
    )
    assert off.mhr_presort is None
    assert not isinstance(model.hand_left.module, PresortedMHR)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        predictor = predictor_module.EgoHandPredictor.from_checkpoint(
            "x.ckpt", "assets", batch_size=1, device="cpu"
        )
    # Logged by from_checkpoint, so callers need not read predictor.mhr_presort.
    assert "MHR sparse layer coalesced at load: 2 model(s)" in caplog.text
    assert predictor.mhr_presort == {
        "patched": ["hand_left", "hand_right"],
        "skipped": {},
    }
    left, right = model.hand_left.module, model.hand_right.module
    assert isinstance(left, PresortedMHR) and isinstance(right, PresortedMHR)
    # A second call (e.g. a caller that also patches) leaves them as they are.
    assert apply_mhr_presort(model, "cpu") == {"patched": [], "skipped": {}}
    assert model.hand_left.module is left and model.hand_right.module is right
