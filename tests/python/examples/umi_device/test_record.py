# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from isaaccapture_examples.umi_device import __main__ as recorder


@pytest.fixture
def recording(tmp_path):
    config = tmp_path / "gripper.yaml"
    config.write_bytes(
        b"gripper_serial: 0102030405060708\ndistance_zero_angle: 95\n"
        b'directions: "-"\ngear_radius: 26\n'
    )
    args = argparse.Namespace(
        config=config, mcap=tmp_path / "run.mcap", collection_id="left", port=None
    )
    return args, tmp_path / "run.mcap.json"


@pytest.mark.parametrize("existing", ["mcap", "sidecar"])
def test_existing_output_is_untouched(recording, monkeypatch, existing):
    args, sidecar = recording
    output = args.mcap if existing == "mcap" else sidecar
    output.write_bytes(b"previous run")
    capture = Mock()
    monkeypatch.setattr(recorder, "_capture", capture)
    with pytest.raises(FileExistsError):
        recorder.record(args)
    capture.assert_not_called()
    assert output.read_bytes() == b"previous run"
    assert args.mcap.exists() != sidecar.exists()


def test_failed_startup_allows_retry_with_exact_calibration(recording, monkeypatch):
    args, sidecar = recording
    original = args.config.read_bytes()
    configs = []

    def capture(args, config, serial):
        configs.append(Path(config))
        if len(configs) == 1:
            raise RuntimeError("startup failed")
        args.config.write_bytes(original.replace(b"95", b"85"))
        assert Path(config).read_bytes() == original
        args.mcap.touch()
        return serial

    monkeypatch.setattr(recorder, "_capture", capture)
    monkeypatch.setattr(recorder, "sample_counts", lambda *_: (10, 9))
    with pytest.raises(RuntimeError, match="startup failed"):
        recorder.record(args)
    assert not sidecar.exists()
    assert not configs[0].exists()

    recorder.record(args)
    assert not configs[1].exists()
    metadata = json.loads(sidecar.read_text())
    assert metadata["complete"]
    assert metadata["device_id"] == "0102030405060708"
    assert metadata["calibration"]["distance_zero_angle"] == "95"
    assert metadata["calibration_sha256"] == hashlib.sha256(original).hexdigest()


def test_partial_capture_keeps_incomplete_metadata(recording, monkeypatch):
    args, sidecar = recording

    def interrupt(*_):
        args.mcap.touch()
        raise KeyboardInterrupt

    monkeypatch.setattr(recorder, "_capture", interrupt)
    with pytest.raises(KeyboardInterrupt):
        recorder.record(args)
    assert json.loads(sidecar.read_text())["complete"] is False


def test_startup_failure_preserves_replacement_sidecar(recording, monkeypatch):
    args, sidecar = recording

    def replace(*_):
        sidecar.unlink()
        sidecar.write_bytes(b"another recording")
        raise RuntimeError("startup failed")

    monkeypatch.setattr(recorder, "_capture", replace)
    with pytest.raises(RuntimeError, match="startup failed"):
        recorder.record(args)
    assert sidecar.read_bytes() == b"another recording"
