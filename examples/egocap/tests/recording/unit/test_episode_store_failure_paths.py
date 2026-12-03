# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""EpisodeStore and layout failure paths, driven through the production backend.

Encoder release failures are injected by wrapping the real writer (it really finishes the file, then reports
failure); no store, writer or filesystem operation is replaced.
"""

import os
import threading

import numpy as np
import pytest
import zarr

import egocap.recording.episode_store as store_module
from egocap.recording.episode_layout import (
    EpisodeManifest,
    episode_dir_names,
    finalize_episode_dir,
    next_episode_index,
    remove_owned_episode,
    scan_manifests,
    write_manifest,
)
from egocap.recording.episode_store import FLUSH_ROWS, EpisodeStore, FieldSpec, NumericSourceSpec, VideoSourceSpec

NUMERIC = NumericSourceSpec("n", (FieldSpec("v", "float64", (2,)),))
CAMERA = VideoSourceSpec("cam", 32, 24, 30.0)
BARE = VideoSourceSpec("bare", 32, 24, 30.0, intrinsics=False)
FRAME = np.zeros((24, 32, 3), dtype=np.uint8)


class FailingRelease:
    """Wraps a real writer: release finishes the file, then reports an encoder failure."""

    def __init__(self, real_writer):
        self._real = real_writer

    def write(self, frame):
        self._real.write(frame)

    def release(self):
        self._real.release()
        raise RuntimeError("encoder exited abnormally")

    def abandon(self):
        """However the encoder ended, it has ended: the real writer says whether anything is left."""
        return self._real.abandon()


class CannotBeStopped(FailingRelease):
    """An encoder that is still there after it was killed, until the test says it is gone."""

    still_running = True

    def abandon(self):
        return False if CannotBeStopped.still_running else self._real.abandon()


class AbandonRaises(FailingRelease):
    """An encoder whose stopping itself fails; the real writer is stopped all the same, so none is leaked."""

    def abandon(self):
        self._real.abandon()
        raise OSError("stopping failed")


def _manifest(index=0, phase="WRITING") -> EpisodeManifest:
    pending, final = episode_dir_names(index)
    return EpisodeManifest("s", f"s/e{index}", index, "d", "t", "o", [], pending, final, phase)


def test_rows_beyond_the_flush_size_are_all_stored_in_order(tmp_path):
    """More rows than one in-memory chunk survive the chunked append in order."""
    store = EpisodeStore(tmp_path / "p", (NUMERIC,), ())
    store.start_encoders()
    total = FLUSH_ROWS + 10
    for i in range(total):
        store.append_numeric("n", float(i), float(i), {"v": np.array([i, -i], dtype=np.float64)})
    assert store.seal() == {"n": total}
    out = zarr.open_group(str(tmp_path / "p"), mode="r")["n"]
    assert out["v"].shape == (total, 2) and out["v"][total - 1][0] == total - 1


def test_encoder_startup_failure_is_reported_and_the_owner_can_still_abort(tmp_path):
    """An unknown encoder fails startup with the original reason; the already-constructed store stays abortable."""
    store = EpisodeStore(tmp_path / "p", (NUMERIC,), (VideoSourceSpec("c", 8, 8, 30.0, "no_such_encoder"),))
    with pytest.raises(RuntimeError, match="startup failed: Unknown video encoder"):
        store.start_encoders()
    assert store.abort() is True and (tmp_path / "p").is_dir()


def _second_camera_fails(monkeypatch, first_encoder):
    """Make the first camera's encoder a ``first_encoder`` around the real one, and the second fail to open."""
    real_create, calls = store_module.create_video_writer, {"n": 0}

    def first_ok_second_fails(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("second camera failed")
        return first_encoder(real_create(*args, **kwargs))

    monkeypatch.setattr(store_module, "create_video_writer", first_ok_second_fails)


def test_later_camera_failure_stops_the_first_cameras_encoder_however_it_ends(tmp_path, monkeypatch):
    """If camera 2 fails to start, nothing of the take is kept: camera 1's encoder is stopped, not finished,
    and one that would fail its release is over all the same."""
    _second_camera_fails(monkeypatch, FailingRelease)
    store = EpisodeStore(tmp_path / "p", (), (CAMERA, BARE))
    with pytest.raises(RuntimeError, match="second camera failed$"):
        store.start_encoders()
    # Stopped already, and confirmed: the owner is told so whichever way it asks.
    assert store.abort() is True and store.abandon() is True
    with pytest.raises(RuntimeError, match="closed to new samples"):
        store.append_video("cam", FRAME, 1.0, 1.0, np.eye(3))


def test_later_camera_failure_says_when_the_first_cameras_encoder_could_not_be_stopped(tmp_path, monkeypatch):
    """If camera 2 fails to start and camera 1's encoder is still there after a kill, the owner is told, by
    the failure and by abort, until a later abandon finds it gone."""
    _second_camera_fails(monkeypatch, CannotBeStopped)
    monkeypatch.setattr(CannotBeStopped, "still_running", True)
    store = EpisodeStore(tmp_path / "p", (), (CAMERA, BARE))
    with pytest.raises(RuntimeError, match="second camera failed; an encoder that was already started could not"):
        store.start_encoders()
    assert store.abort() is False and store.abandon() is False
    monkeypatch.setattr(CannotBeStopped, "still_running", False)
    assert store.abandon() is True and store.abort() is True


def test_video_intrinsics_contract_and_closed_store_rules(tmp_path):
    """Intrinsics must match their declaration; a sealed store refuses appends; seal is repeatable."""
    store = EpisodeStore(tmp_path / "p", (), (CAMERA, BARE))
    store.start_encoders()
    with pytest.raises(ValueError, match="declared but missing"):
        store.append_video("cam", FRAME, 1.0, 1.0, None)
    with pytest.raises(ValueError, match="not declared"):
        store.append_video("bare", FRAME, 1.0, 1.0, np.eye(3))
    assert store.counts() == {"cam": 0, "bare": 0}
    store.write_attributes({"k": "v"})
    assert store.seal() == {"cam": 0, "bare": 0} and store.seal() == {"cam": 0, "bare": 0}
    with pytest.raises(RuntimeError, match="closed to new samples"):
        store.write_attributes({"k": "w"})
    assert dict(zarr.open_group(str(tmp_path / "p"), mode="r").attrs) == {"k": "v"}


def test_failed_release_is_permanent_for_seal_and_abort(tmp_path, monkeypatch):
    """A failed encoder release makes every later seal raise and abort report unconfirmed release."""
    real_create = store_module.create_video_writer
    monkeypatch.setattr(store_module, "create_video_writer", lambda *a, **k: FailingRelease(real_create(*a, **k)))
    store = EpisodeStore(tmp_path / "p", (), (CAMERA,))
    store.start_encoders()
    store.append_video("cam", FRAME, 1.0, 1.0, np.eye(3))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="encoder exited abnormally"):
            store.seal()
    assert store.abort() is False


def test_abandon_ends_a_store_whose_release_failed_and_never_makes_it_sealable(tmp_path, monkeypatch):
    """A failed release stands for a take that is kept. For one whose data is going, the encoder that ended
    badly is over; the video is still not complete, so the store stays unsealable."""
    real_create = store_module.create_video_writer
    monkeypatch.setattr(store_module, "create_video_writer", lambda *a, **k: FailingRelease(real_create(*a, **k)))
    store = EpisodeStore(tmp_path / "p", (), (CAMERA,))
    store.start_encoders()
    store.append_video("cam", FRAME, 1.0, 1.0, np.eye(3))
    with pytest.raises(RuntimeError, match="encoder exited abnormally"):
        store.seal()
    assert store.abort() is False
    assert store.abandon() is True
    assert store.abort() is True
    with pytest.raises(RuntimeError, match="abandoned: the encoders were stopped, not finished"):
        store.seal()


def test_abandon_stops_healthy_encoders_and_the_store_can_no_longer_be_sealed(tmp_path):
    """Abandoning leaves the pending directory in place and its video unfinished: a seal after it refuses."""
    store = EpisodeStore(tmp_path / "p", (NUMERIC,), (CAMERA, BARE))
    store.start_encoders()
    store.append_video("cam", FRAME, 1.0, 1.0, np.eye(3))
    assert store.abandon() is True and (tmp_path / "p").is_dir()
    with pytest.raises(RuntimeError, match="closed to new samples"):
        store.append_video("cam", FRAME, 2.0, 2.0, np.eye(3))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="abandoned: the encoders were stopped, not finished"):
            store.seal()


def test_abandon_of_a_sealed_store_finds_nothing_left_and_the_seal_stands(tmp_path):
    """A sealed store's encoders finished; abandoning it changes nothing about what was sealed."""
    store = EpisodeStore(tmp_path / "p", (), (CAMERA,))
    store.start_encoders()
    store.append_video("cam", FRAME, 1.0, 1.0, np.eye(3))
    assert store.seal() == {"cam": 1}
    assert store.abandon() is True and store.seal() == {"cam": 1}


def test_abandon_stops_every_encoder_even_when_stopping_one_fails(tmp_path, monkeypatch, caplog):
    """One encoder whose stopping raises is reported as not confirmed, and the others are stopped all the same."""
    real_create, made = store_module.create_video_writer, []

    def create(*args, **kwargs):
        made.append(real_create(*args, **kwargs))
        return AbandonRaises(made[-1]) if len(made) == 1 else made[-1]

    monkeypatch.setattr(store_module, "create_video_writer", create)
    store = EpisodeStore(tmp_path / "p", (), (CAMERA, BARE))
    store.start_encoders()
    assert store.abandon() is False and store.abort() is False
    assert "stopping the encoder of cam failed" in caplog.text
    # The second camera's encoder was not skipped because the first one's stopping failed.
    assert all(writer.encoder_pid is None for writer in made)


def test_abort_without_failures_confirms_release(tmp_path):
    """Aborting a healthy store confirms release and leaves the pending directory in place."""
    store = EpisodeStore(tmp_path / "p", (NUMERIC,), (CAMERA,))
    store.start_encoders()
    assert store.abort() is True and (tmp_path / "p").is_dir()


def test_layout_edges(tmp_path, monkeypatch):
    """Missing-session index, scan without sidecar, failed-checkpoint cleanup, finalize/remove edges."""
    assert next_episode_index(tmp_path / "nope") == 0
    assert scan_manifests(tmp_path) == ([], [])

    manifest = _manifest()
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("replace failed")))
    with pytest.raises(OSError, match="replace failed"):
        write_manifest(tmp_path, manifest)
    monkeypatch.undo()
    assert not list((tmp_path / ".recording").glob("*.tmp"))

    for name in (manifest.pending_path, manifest.final_path):
        (tmp_path / name).mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        finalize_episode_dir(tmp_path, manifest)
    other = _manifest(3)
    remove_owned_episode(tmp_path, other)  # nothing pending: a no-op, never an error


def test_starting_encoders_twice_is_refused_without_opening_anything(tmp_path):
    """A second start_encoders call raises before touching the first call's encoders."""
    store = EpisodeStore(tmp_path / "p", (), (CAMERA,))
    store.start_encoders()
    handle = store._writers["cam"]
    try:
        with pytest.raises(RuntimeError, match="already started"):
            store.start_encoders()
        assert store._writers["cam"] is handle
    finally:
        handle.release()  # the first encoder is released even if a defect replaced or lost it
        assert store.abort() is True


class ReleasedWithTheOthers(FailingRelease):
    """A real writer whose release goes through only once every camera's release is under way."""

    def __init__(self, real_writer, together):
        super().__init__(real_writer)
        self._together = together

    def release(self):
        # Released one after another, the first would wait here for the others until the barrier gives up.
        self._together.wait()
        self._real.release()


def test_the_cameras_encoders_are_released_together_not_one_after_another(tmp_path):
    cameras = tuple(VideoSourceSpec(name, 32, 24, 30.0, intrinsics=False) for name in ("a", "b", "c"))
    store = EpisodeStore(tmp_path / "p", (), cameras)
    store.start_encoders()
    together = threading.Barrier(len(cameras), timeout=5.0)
    for camera in cameras:
        store.append_video(camera.name, FRAME, 0.0, 0.0)
        store._writers[camera.name] = ReleasedWithTheOthers(store._writers[camera.name], together)

    assert store.seal() == {"a": 1, "b": 1, "c": 1}
    assert not together.broken


def test_a_failed_release_is_reported_for_its_camera_beside_the_ones_that_finished(tmp_path):
    cameras = tuple(VideoSourceSpec(name, 32, 24, 30.0, intrinsics=False) for name in ("a", "b", "c"))
    store = EpisodeStore(tmp_path / "p", (), cameras)
    store.start_encoders()
    for camera in cameras:
        store.append_video(camera.name, FRAME, 0.0, 0.0)
    store._writers["b"] = FailingRelease(store._writers["b"])

    with pytest.raises(RuntimeError, match="video encoding failed: b: encoder exited abnormally$"):
        store.seal()
    # The other two were finished all the same, and every file is whole.
    assert all((tmp_path / "p" / f"{name}.mp4").stat().st_size > 0 for name in ("a", "b", "c"))
    assert store.abort() is False
