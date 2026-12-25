# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""EpisodeStore and episode layout, exercised with a real recorded episode.

The round-trip tests read actual Zarr arrays and decode an actual MP4 from a previously recorded
episode named by ``EGOCAP_REAL_EPISODE`` and write through the real Zarr/ffmpeg backend.
Without that environment variable they are SKIPPED (reported, never passed). The validation and
layout tests use no fixture.
"""

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import zarr

from egocap.recording.episode_layout import (
    FINALIZATION_KEEP,
    FINALIZATION_REMOVE,
    FINALIZATION_RETAIN,
    IDENTITY_ATTR,
    MANIFEST_SCHEMA_VERSION,
    READABLE_SCHEMA_VERSIONS,
    EpisodeManifest,
    ManifestError,
    episode_dir_names,
    finalize_episode_dir,
    locate_episode,
    manifest_path,
    next_episode_index,
    read_manifest,
    remove_owned_episode,
    scan_manifests,
    write_manifest,
)
from egocap.recording.episode_store import (
    EpisodeStore,
    FieldSpec,
    NumericSourceSpec,
    VideoSourceSpec,
    validate_source_specs,
)

_FIXTURE = os.environ.get("EGOCAP_REAL_EPISODE")
needs_real_episode = pytest.mark.skipif(
    not _FIXTURE, reason="EGOCAP_REAL_EPISODE not set (real-data test SKIPPED)"
)
ROWS = 40
PICO_FIELDS = ("head_pose", "a_button", "left_trigger")


def _manifest(index: int = 0, phase: str = "WRITING") -> EpisodeManifest:
    pending, final = episode_dir_names(index)
    return EpisodeManifest(
        session_id="s",
        episode_id=f"e{index}",
        episode_index=index,
        config_digest="d",
        task="t",
        operator="o",
        sources=[],
        pending_path=pending,
        final_path=final,
        storage_phase=phase,
    )


@needs_real_episode
def test_real_numeric_and_video_round_trip(tmp_path: Path) -> None:
    """Real rows and frames written through the store read back identical (numeric) and complete (video)."""
    src = Path(_FIXTURE)
    group = zarr.open_group(str(src), mode="r")
    pico, cam = group["pico_controller"], group["head_human_camera"]
    capture = cv2.VideoCapture(str(src / "head_human_camera.mp4"))
    ok, first = capture.read()
    assert ok
    height, width = first.shape[:2]
    fields = tuple(FieldSpec(k, str(pico[k].dtype), tuple(pico[k].shape[1:])) for k in PICO_FIELDS)
    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    store = EpisodeStore(
        tmp_path / "episode_0.pending",
        (NumericSourceSpec("pico_controller", fields),),
        (VideoSourceSpec("head_human_camera", width, height, 30.0),),
    )
    store.start_encoders()
    for i in range(ROWS):
        row = {k: pico[k][i] for k in PICO_FIELDS}
        store.append_numeric(
            "pico_controller", float(pico["capture_time"][i]), float(pico["receive_time"][i]), row
        )
        ok, frame = capture.read()
        assert ok
        store.append_video(
            "head_human_camera",
            frame,
            float(cam["capture_time"][i]),
            float(cam["receive_time"][i]),
            cam["intrinsics"][i],
        )
    assert store.seal() == {"pico_controller": ROWS, "head_human_camera": ROWS}

    out = zarr.open_group(str(tmp_path / "episode_0.pending"), mode="r")
    for name in PICO_FIELDS + ("capture_time", "receive_time"):
        assert out["pico_controller"][name].dtype == pico[name].dtype
        assert np.array_equal(out["pico_controller"][name][:], pico[name][:ROWS]), name
    for name in ("capture_time", "receive_time", "intrinsics"):
        assert np.array_equal(out["head_human_camera"][name][:], cam[name][:ROWS]), name
    decoded = cv2.VideoCapture(str(tmp_path / "episode_0.pending" / "head_human_camera.mp4"))
    assert int(decoded.get(cv2.CAP_PROP_FRAME_COUNT)) == ROWS
    assert (int(decoded.get(cv2.CAP_PROP_FRAME_WIDTH)), int(decoded.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (
        width,
        height,
    )


@needs_real_episode
def test_real_numeric_rows_cross_the_flush_boundary(tmp_path: Path) -> None:
    """More rows than the in-memory flush size still read back in order with none lost."""
    pico = zarr.open_group(_FIXTURE, mode="r")["pico_controller"]
    total = pico["capture_time"].shape[0]
    assert total > 256, "fixture must exceed the flush size to exercise chunked appends"
    spec = NumericSourceSpec("pico_controller", (FieldSpec("head_pose", "float64", (4, 4)),))
    store = EpisodeStore(tmp_path / "p", (spec,), ())
    store.start_encoders()
    for i in range(total):
        store.append_numeric(
            "pico_controller", float(pico["capture_time"][i]), 0.0, {"head_pose": pico["head_pose"][i]}
        )
    assert store.seal() == {"pico_controller": total}
    out = zarr.open_group(str(tmp_path / "p"), mode="r")["pico_controller"]
    assert np.array_equal(out["head_pose"][:], pico["head_pose"][:])
    assert np.array_equal(out["capture_time"][:], pico["capture_time"][:])


def test_rows_with_wrong_shape_dtype_or_fields_are_rejected_and_not_counted(tmp_path: Path) -> None:
    """A bad row raises before anything is stored, so the count only reflects valid rows."""
    spec = NumericSourceSpec("s", (FieldSpec("v", "float64", (2,)),))
    store = EpisodeStore(tmp_path / "p", (spec,), ())
    store.start_encoders()
    good = {"v": np.zeros(2)}
    store.append_numeric("s", 1.0, 1.0, good)
    with pytest.raises(ValueError, match="shape"):
        store.append_numeric("s", 2.0, 2.0, {"v": np.zeros(3)})
    with pytest.raises(ValueError, match="dtype"):
        store.append_numeric("s", 2.0, 2.0, {"v": np.zeros(2, dtype=np.float32)})
    with pytest.raises(ValueError, match="fields"):
        store.append_numeric("s", 2.0, 2.0, {"w": np.zeros(2)})
    assert store.counts() == {"s": 1}
    assert store.seal() == {"s": 1}


def test_duplicate_source_names_and_existing_pending_dir_are_refused(tmp_path: Path) -> None:
    """Sources must be uniquely named, and an existing pending directory is never overwritten."""
    spec = NumericSourceSpec("s", (FieldSpec("v", "float64"),))
    with pytest.raises(ValueError, match="duplicate"):
        EpisodeStore(tmp_path / "a", (spec, spec), ())
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        EpisodeStore(tmp_path / "taken", (spec,), ())


def test_manifest_round_trip_atomic_and_unsupported_version_reported(tmp_path: Path) -> None:
    """A checkpoint reads back equal with no temp file left; an unknown schema version is reported, not guessed."""
    manifest = _manifest(3)
    tmp_path = tmp_path / manifest.session_id  # a record is read only in the directory of its own session
    tmp_path.mkdir()
    write_manifest(tmp_path, manifest)
    assert read_manifest(manifest_path(tmp_path, 3)) == manifest
    assert not list((tmp_path / ".recording").glob("*.tmp"))
    manifest.storage_phase = "SEALED"
    write_manifest(tmp_path, manifest)
    assert read_manifest(manifest_path(tmp_path, 3)).storage_phase == "SEALED"

    bad = json.loads(manifest_path(tmp_path, 3).read_text())
    bad["schema_version"] = 99
    # The manifest path stays inside this test's private tmp_path.
    manifest_path(tmp_path, 4).write_text(json.dumps(bad))  # NOSONAR
    found, problems = scan_manifests(tmp_path)
    assert [m.episode_index for m in found] == [3]
    assert len(problems) == 1 and "schema_version" in problems[0]


@pytest.mark.parametrize("content", ["[]", "null", "7", '"text"', "{", ""])
def test_a_take_record_that_is_no_object_is_listed_as_unreadable_not_raised(tmp_path: Path, content: str) -> None:
    """A record that is JSON and no object, or no JSON at all, must not fail the scan with an error of its own."""
    tmp_path = tmp_path / _manifest(1).session_id  # a record is read only in the directory of its own session
    tmp_path.mkdir()
    write_manifest(tmp_path, _manifest(1))
    manifest_path(tmp_path, 9).write_text(content)
    found, problems = scan_manifests(tmp_path)
    assert [m.episode_index for m in found] == [1]
    assert problems == ["episode_9.json: not a take record"]


def test_a_take_record_or_a_sidecar_that_cannot_be_read_is_a_problem_and_never_no_take(tmp_path: Path) -> None:
    """A sidecar that cannot be listed says nothing of the takes in it; read as empty, a waiting take is missed."""
    tmp_path = tmp_path / _manifest(1).session_id  # a record is read only in the directory of its own session
    tmp_path.mkdir()
    write_manifest(tmp_path, _manifest(1))
    write_manifest(tmp_path, _manifest(2))
    sidecar = tmp_path / ".recording"
    record = manifest_path(tmp_path, 2)
    record.chmod(0)
    try:
        if os.access(record, os.R_OK):
            pytest.skip("this account reads a file whatever its mode")
        found, problems = scan_manifests(tmp_path)
        assert [m.episode_index for m in found] == [1]
        # Said by the record's name alone and in fixed words: the report shows these lines, and neither a path
        # nor what the system said is an operator's to read.
        assert problems == ["episode_2.json: the file cannot be read"]
        sidecar.chmod(0)
        found, problems = scan_manifests(tmp_path)
        assert found == [] and problems == ["the take records cannot be listed"]
    finally:
        sidecar.chmod(0o755)
        record.chmod(0o644)
    assert [m.episode_index for m in scan_manifests(tmp_path)[0]] == [1, 2]


def test_a_damaged_older_record_is_listed_as_unreadable_not_raised(tmp_path: Path) -> None:
    """A checked older record whose results are missing or damaged must not fail the whole scan."""
    tmp_path = tmp_path / _manifest(1).session_id  # a record is read only in the directory of its own session
    tmp_path.mkdir()
    write_manifest(tmp_path, _manifest(1))
    good = json.loads(manifest_path(tmp_path, 1).read_text())
    older = {**good, "schema_version": 2, "storage_phase": "CHECKED"}
    del older["finalization"]  # older records have no finalization intent: it is derived from the outcome
    no_outcome = {**older, "quality": {"issues": []}}
    not_a_report = {**older, "quality": "oops"}
    manifest_path(tmp_path, 2).write_text(json.dumps(no_outcome))
    manifest_path(tmp_path, 3).write_text(json.dumps(not_a_report))
    found, problems = scan_manifests(tmp_path)
    assert [m.episode_index for m in found] == [1]
    assert len(problems) == 2 and all("missing or damaged" in p for p in problems)


def test_next_episode_index_skips_pending_final_and_manifest_only_episodes(tmp_path: Path) -> None:
    """Indices are never reused, whether the episode survives as a directory or only as a manifest."""
    assert next_episode_index(tmp_path) == 0
    (tmp_path / "episode_0.pending").mkdir()
    (tmp_path / "episode_1").mkdir()
    write_manifest(tmp_path, _manifest(5))
    assert next_episode_index(tmp_path) == 6


def test_finalize_is_retry_safe_and_discard_never_deletes_final_output(tmp_path: Path) -> None:
    """A repeated finalize after the rename is a no-op; discard refuses finalized data but removes pending data."""
    manifest = _manifest(0)
    zarr.open_group(str(tmp_path / manifest.pending_path), mode="w", zarr_format=3).attrs[IDENTITY_ATTR] = (
        manifest.episode_id
    )
    (tmp_path / manifest.pending_path / "x").write_text("payload")
    final = finalize_episode_dir(tmp_path, manifest)
    assert (final / "x").read_text() == "payload"
    assert finalize_episode_dir(tmp_path, manifest) == final
    manifest.storage_phase = "FINALIZED"
    with pytest.raises(PermissionError):
        remove_owned_episode(tmp_path, manifest)
    assert (final / "x").exists()

    other = _manifest(1)
    (tmp_path / other.pending_path).mkdir()
    remove_owned_episode(tmp_path, other)
    assert not (tmp_path / other.pending_path).exists()
    assert final.exists()


def test_manifest_paths_are_validated_before_any_rename_or_delete(tmp_path: Path) -> None:
    """Traversal, absolute, non-canonical and symlinked manifest paths are refused; nothing outside is touched."""
    outside = tmp_path / "outside"
    outside.mkdir()
    session = tmp_path / "session"
    session.mkdir()
    for bad_pending in ("../outside", str(outside), "episode_0.pending/../..", "other.pending"):
        manifest = _manifest(0)
        manifest.pending_path = bad_pending
        with pytest.raises(ValueError):
            finalize_episode_dir(session, manifest)
        with pytest.raises(ValueError):
            remove_owned_episode(session, manifest)
    (session / "episode_1.pending").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        remove_owned_episode(session, _manifest(1))
    assert outside.is_dir()


def test_repeat_finalize_requires_the_final_directory_to_be_owned_by_the_same_episode(tmp_path: Path) -> None:
    """An existing final directory is accepted only when stamped with this episode's identity."""
    manifest = _manifest(0)
    final = tmp_path / manifest.final_path
    group = zarr.open_group(str(final), mode="w", zarr_format=3)
    with pytest.raises(FileExistsError, match="not owned"):
        finalize_episode_dir(tmp_path, manifest)
    group.attrs[IDENTITY_ATTR] = "someone-else"
    with pytest.raises(FileExistsError, match="not owned"):
        finalize_episode_dir(tmp_path, manifest)
    group.attrs[IDENTITY_ATTR] = manifest.episode_id
    assert finalize_episode_dir(tmp_path, manifest) == final


def _stamped(path: Path, identity: str | None) -> None:
    """Create a Zarr directory, stamped with an owning episode id (or left unstamped)."""
    group = zarr.open_group(str(path), mode="w", zarr_format=3)
    if identity is not None:
        group.attrs[IDENTITY_ATTR] = identity


def test_locate_episode_decides_ownership_before_anything_is_touched(tmp_path: Path) -> None:
    """Pending/final location requires canonical names, matching identity and no ambiguity."""
    manifest = _manifest(0, "CHECKED")
    with pytest.raises(FileNotFoundError):
        locate_episode(tmp_path, manifest)

    _stamped(tmp_path / manifest.pending_path, manifest.episode_id)
    assert locate_episode(tmp_path, manifest) == "pending"
    _stamped(tmp_path / manifest.final_path, manifest.episode_id)
    with pytest.raises(FileExistsError, match="both"):
        locate_episode(tmp_path, manifest)
    shutil.rmtree(tmp_path / manifest.pending_path)
    assert locate_episode(tmp_path, manifest) == "final"
    _stamped(tmp_path / manifest.final_path, "someone-else")
    with pytest.raises(FileExistsError, match="not owned"):
        locate_episode(tmp_path, manifest)


def test_unstamped_pending_is_accepted_only_while_writing_and_foreign_pending_is_never_deleted(
    tmp_path: Path,
) -> None:
    """An unstamped pending directory can exist only before the stamp is written; it must not be adopted later."""
    _stamped(tmp_path / "episode_0.pending", None)
    assert locate_episode(tmp_path, _manifest(0, "WRITING")) == "pending"
    with pytest.raises(PermissionError, match="not owned"):
        locate_episode(tmp_path, _manifest(0, "CHECKED"))
    with pytest.raises(PermissionError, match="not owned"):
        remove_owned_episode(tmp_path, _manifest(0, "CHECKED"))
    assert (tmp_path / "episode_0.pending").is_dir()
    remove_owned_episode(tmp_path, _manifest(0, "WRITING"))  # the interrupted-start case may be discarded
    assert not (tmp_path / "episode_0.pending").exists()


def test_read_manifest_rejects_noncanonical_paths_and_indices(tmp_path: Path) -> None:
    """A manifest whose paths or index are not canonical is unreadable, so nothing can be redirected by it."""
    write_manifest(tmp_path, _manifest(2))
    path = manifest_path(tmp_path, 2)
    good = json.loads(path.read_text())
    patches = (
        {"pending_path": "../x"},
        {"final_path": "/abs"},
        {"episode_index": -1},
        {"episode_index": "2"},
        {"storage_phase": "SEALEDD"},
    )
    for patch in patches:
        path.write_text(json.dumps({**good, **patch}))
        with pytest.raises(ValueError):
            read_manifest(path)
    # The manifest path stays inside this test's private tmp_path.
    path.write_text(json.dumps(good))  # NOSONAR
    assert read_manifest(path).episode_index == 2


@pytest.mark.parametrize(
    "numeric,video,message",
    [
        (NumericSourceSpec("s", (FieldSpec("v", "float64"), FieldSpec("v", "int8"))), None, "duplicate field"),
        (NumericSourceSpec("s", (FieldSpec("", "float64"),)), None, "safe array name"),
        (NumericSourceSpec("s", (FieldSpec("a/b", "float64"),)), None, "safe array name"),
        (NumericSourceSpec("s", (FieldSpec(".v", "float64"),)), None, "safe array name"),
        (NumericSourceSpec("s", (FieldSpec("receive_time", "float64"),)), None, "timestamp"),
        (NumericSourceSpec("s", (FieldSpec("source_sequence", "int64"),)), None, "collides"),
        (NumericSourceSpec("s", (FieldSpec("v", "not-a-dtype"),)), None, "invalid dtype"),
        (NumericSourceSpec("s", (FieldSpec("v", "U4"),)), None, "bool, integer or float"),
        (NumericSourceSpec("s", (FieldSpec("v", "float64", (2, -1)),)), None, "invalid shape"),
        (NumericSourceSpec("s", (FieldSpec("v", "float64", (True,)),)), None, "invalid shape"),
        (None, VideoSourceSpec("c", 8, 8, 30.0, "ffmpeg_h264", True, {"crf": 99}), "crf"),
        (None, VideoSourceSpec("c", 8, 8, 30.0, "opencv_mp4v", True, {"crf": 18}), "only supported"),
    ],
)
def test_validate_source_specs_refuses_schemas_the_store_cannot_write(numeric, video, message) -> None:
    """Bad field names, dtypes, shapes and encoder options are named before any episode is started."""
    with pytest.raises(ValueError, match=message):
        validate_source_specs((numeric,) if numeric else (), (video,) if video else ())


def test_validate_source_specs_accepts_the_real_schema_shapes() -> None:
    """Typical pose, flag and camera specs, with and without encoder options, are accepted."""
    numeric = NumericSourceSpec("t", (FieldSpec("pose", "float64", (4, 4)), FieldSpec("flag", "bool")))
    validate_source_specs(
        (numeric,),
        (VideoSourceSpec("c", 8, 8, 30.0), VideoSourceSpec("d", 8, 8, 30.0, "ffmpeg_h264", False, {"crf": 18})),
    )


def test_removal_deletes_the_ownership_stamp_last_so_an_interrupted_removal_can_be_retried(
    tmp_path: Path, monkeypatch
) -> None:
    """Contents (files and directories) go first; if that stops midway the stamp remains and a retry finishes."""
    manifest = _manifest(0)
    pending = tmp_path / manifest.pending_path
    zarr.open_group(str(pending), mode="w", zarr_format=3).attrs[IDENTITY_ATTR] = manifest.episode_id
    (pending / "video.mp4").write_text("frames")
    (pending / "data").mkdir()
    (pending / "data" / "chunk").write_text("rows")

    def interrupted(path, *args, **kwargs):
        raise OSError("stopped midway")

    monkeypatch.setattr("egocap.recording.episode_layout.shutil.rmtree", interrupted)
    with pytest.raises(OSError, match="stopped midway"):
        remove_owned_episode(tmp_path, manifest)
    assert (pending / "zarr.json").is_file()  # still provably this episode's, so the removal is retryable
    monkeypatch.undo()
    remove_owned_episode(tmp_path, manifest)
    assert not pending.exists()


def test_an_empty_unstamped_pending_directory_is_accepted_only_for_a_removal_in_progress(tmp_path: Path) -> None:
    """Empty residue of an interrupted removal is finished only when the manifest durably intends to remove it."""
    manifest = _manifest(0)
    manifest.storage_phase = "CHECKED"
    pending = tmp_path / manifest.pending_path
    pending.mkdir()
    for intent in (None, FINALIZATION_KEEP, FINALIZATION_RETAIN):  # an emptied directory of another take
        manifest.finalization = intent
        with pytest.raises(PermissionError):
            locate_episode(tmp_path, manifest)
    manifest.finalization = FINALIZATION_REMOVE
    assert locate_episode(tmp_path, manifest) == "pending"
    remove_owned_episode(tmp_path, manifest)
    assert not pending.exists()
    pending.mkdir()
    (pending / "stranger.txt").write_text("not ours")
    with pytest.raises(PermissionError):  # a non-empty unstamped directory is never accepted
        locate_episode(tmp_path, manifest)
    with pytest.raises(PermissionError):
        remove_owned_episode(tmp_path, manifest)
    assert (pending / "stranger.txt").exists()
    manifest.storage_phase = "SEALED"  # nor is an emptied one before the take was checked
    (pending / "stranger.txt").unlink()
    with pytest.raises(PermissionError):
        locate_episode(tmp_path, manifest)


def test_an_older_record_without_a_destination_is_decoded_as_unrouted(tmp_path: Path) -> None:
    """Records from before routing carry no studio or assignment; they read back at the current version."""
    manifest = _manifest(0)
    write_manifest(tmp_path, manifest)
    file = manifest_path(tmp_path, 0)
    data = json.loads(file.read_text())
    for current in ("studio", "assignment", "finalization"):
        del data[current]
    data["schema_version"] = 2
    # The manifest path stays inside this test's private tmp_path.
    file.write_text(json.dumps(data))  # NOSONAR
    decoded = read_manifest(file)
    assert decoded.studio is None and decoded.assignment is None
    assert decoded.schema_version == MANIFEST_SCHEMA_VERSION


def _checked_record(tmp_path: Path, **changes) -> Path:
    """A written manifest for a checked take, adjusted to look like an older or damaged record."""
    manifest = _manifest(0)
    manifest.storage_phase = "CHECKED"
    manifest.quality = {"outcome": "PASSED", "issues": [], "warnings": [], "check_results": []}
    manifest.finalization = FINALIZATION_KEEP
    write_manifest(tmp_path, manifest)
    file = manifest_path(tmp_path, 0)
    data = json.loads(file.read_text())
    data.update(changes)
    data = {k: v for k, v in data.items() if v != "__drop__"}
    file.write_text(json.dumps(data))
    return file


def test_an_older_checked_record_gets_the_intent_its_results_imply(tmp_path: Path) -> None:
    """Normalized once when read, so storage and recovery only ever see the current intent."""
    legacy = {"schema_version": 2, "finalization": "__drop__"}
    assert read_manifest(_checked_record(tmp_path, **legacy)).finalization == FINALIZATION_KEEP
    failed = {"outcome": "FAILED", "issues": ["x"], "warnings": [], "check_results": []}
    assert read_manifest(_checked_record(tmp_path, quality=failed, **legacy)).finalization == FINALIZATION_RETAIN
    rejected = read_manifest(_checked_record(tmp_path, qc_decision="REJECTED_CAMERA", **legacy))
    assert rejected.finalization == FINALIZATION_REMOVE


def test_an_interrupted_older_camera_rejection_cleanup_is_still_recoverable(tmp_path: Path) -> None:
    """Stamp deleted, directory not yet removed, in a record from before intents: the empty residue is finished."""
    file = _checked_record(tmp_path, schema_version=2, finalization="__drop__", qc_decision="REJECTED_CAMERA")
    manifest = read_manifest(file)
    pending = tmp_path / manifest.pending_path
    pending.mkdir()
    assert locate_episode(tmp_path, manifest) == "pending"
    remove_owned_episode(tmp_path, manifest)
    assert not pending.exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"finalization": "DELETE"},  # unknown value
        {"finalization": "__drop__"},  # a current-version checked record must carry its intent
        {"route": {"studio": "K", "task": "t"}},  # a field the current record does not have is refused
    ],
)
def test_current_records_are_validated_strictly(tmp_path: Path, changes) -> None:
    with pytest.raises((ValueError, TypeError)):
        read_manifest(_checked_record(tmp_path, **changes))


def test_the_current_schema_version_is_written_and_every_earlier_one_is_still_readable(tmp_path: Path) -> None:
    write_manifest(tmp_path, _manifest(0))
    assert json.loads(manifest_path(tmp_path, 0).read_text())["schema_version"] == 7 == MANIFEST_SCHEMA_VERSION
    assert set(READABLE_SCHEMA_VERSIONS) == {1, 2, 3, 4, 5, 6, 7}


def test_a_practice_take_says_so_in_its_record_and_an_older_record_reads_as_not_practice(tmp_path: Path) -> None:
    for index, given in enumerate((True, False)):
        manifest = _manifest(index)
        manifest.practice = given
        write_manifest(tmp_path, manifest)
        assert json.loads(manifest_path(tmp_path, index).read_text())["practice"] is given
        assert read_manifest(manifest_path(tmp_path, index)).practice is given
    # A take that is not said to be practice is not one.
    assert _manifest(2).practice is False
    # A record written before the mark existed, at the version before it, says nothing: not a practice take.
    older = json.loads(manifest_path(tmp_path, 0).read_text())
    del older["practice"]
    older["schema_version"] = 6
    manifest_path(tmp_path, 0).write_text(json.dumps(older))
    read = read_manifest(manifest_path(tmp_path, 0))
    assert read.practice is False and read.schema_version == MANIFEST_SCHEMA_VERSION
    # A record of the current version always says: one that does not is refused, never read as a real take.
    current = json.loads(manifest_path(tmp_path, 1).read_text())
    del current["practice"]
    manifest_path(tmp_path, 1).write_text(json.dumps(current))
    with pytest.raises(ManifestError, match="does not say whether the take is a practice take"):
        read_manifest(manifest_path(tmp_path, 1))
    # Saved again it is written at the current version, still not a practice take.
    write_manifest(tmp_path, read)
    again = json.loads(manifest_path(tmp_path, 0).read_text())
    assert (again["practice"], again["schema_version"]) == (False, 7)


def test_whether_a_takes_capture_was_synthetic_is_kept_as_it_was_given_and_unknown_when_never_said(
    tmp_path: Path,
) -> None:
    for index, given in enumerate((True, False, None)):
        manifest = _manifest(index)
        manifest.synthetic_capture = given
        write_manifest(tmp_path, manifest)
        assert read_manifest(manifest_path(tmp_path, index)).synthetic_capture is given
    # A record written before the field existed says nothing either way.
    older = json.loads(manifest_path(tmp_path, 0).read_text())
    del older["synthetic_capture"]
    older["schema_version"] = 5
    manifest_path(tmp_path, 0).write_text(json.dumps(older))
    read = read_manifest(manifest_path(tmp_path, 0))
    assert read.synthetic_capture is None and read.schema_version == MANIFEST_SCHEMA_VERSION


def test_the_sources_that_made_a_capture_synthetic_are_kept_and_unknown_in_an_older_manifest(
    tmp_path: Path,
) -> None:
    for index, given in enumerate((["cam", "tracker"], [], None)):
        manifest = _manifest(index)
        manifest.synthetic_sources = given
        write_manifest(tmp_path, manifest)
        assert read_manifest(manifest_path(tmp_path, index)).synthetic_sources == given
    older = json.loads(manifest_path(tmp_path, 0).read_text())
    del older["synthetic_sources"]
    manifest_path(tmp_path, 0).write_text(json.dumps(older))
    assert read_manifest(manifest_path(tmp_path, 0)).synthetic_sources is None


def test_a_version_three_manifest_without_continuity_reads_as_no_evidence(tmp_path: Path) -> None:
    """Absence is not a claim of continuity: the field decodes to None, never to an empty or clean record."""
    write_manifest(tmp_path, _manifest(0))
    file = manifest_path(tmp_path, 0)
    data = json.loads(file.read_text())
    del data["continuity"]
    data["schema_version"] = 3
    # The manifest path stays inside this test's private tmp_path.
    file.write_text(json.dumps(data))  # NOSONAR
    decoded = read_manifest(file)
    assert decoded.continuity is None and decoded.schema_version == MANIFEST_SCHEMA_VERSION


def test_a_manifest_with_no_evidence_round_trips_as_none(tmp_path: Path) -> None:
    write_manifest(tmp_path, _manifest(0))
    assert read_manifest(manifest_path(tmp_path, 0)).continuity is None


def test_continuity_evidence_round_trips_through_json_with_int_and_str_identities(tmp_path: Path) -> None:
    manifest = _manifest(0)
    manifest.continuity = {
        "cam": {"scope": "clock_mapping", "identity": 7, "breaks": [3, 8], "known": True},
        "arm": {"scope": "capture_session", "identity": "session-a", "breaks": [], "known": True},
        "idle": {"scope": None, "identity": None, "breaks": [], "known": False},
    }
    write_manifest(tmp_path, manifest)
    assert read_manifest(manifest_path(tmp_path, 0)).continuity == manifest.continuity


def test_a_version_newer_than_this_reader_is_still_refused(tmp_path: Path) -> None:
    tmp_path = tmp_path / _manifest(0).session_id  # a record is read only in the directory of its own session
    tmp_path.mkdir()
    write_manifest(tmp_path, _manifest(0))
    data = json.loads(manifest_path(tmp_path, 0).read_text())
    data["schema_version"] = MANIFEST_SCHEMA_VERSION + 1
    # The manifest path stays inside this test's private tmp_path.
    manifest_path(tmp_path, 1).write_text(json.dumps(data))  # NOSONAR
    found, problems = scan_manifests(tmp_path)
    assert [m.episode_index for m in found] == [0] and "schema_version" in problems[0]


def test_evidence_that_is_not_an_object_reads_as_none_and_a_damaged_block_is_dropped(tmp_path: Path) -> None:
    manifest = _manifest(0)
    manifest.evidence = {"timing": {"a": 1}, "capture_session": {"b": 2}}
    write_manifest(tmp_path, manifest)
    file = manifest_path(tmp_path, 0)
    assert read_manifest(file).evidence == manifest.evidence
    data = json.loads(file.read_text())
    for evidence, expected in [
        ("damaged", None),
        ({"timing": [1], "capture_session": {"b": 2}}, {"capture_session": {"b": 2}}),
    ]:
        file.write_text(json.dumps({**data, "evidence": evidence}))
        assert read_manifest(file).evidence == expected


def test_a_calibration_evidence_block_is_kept_when_an_object_and_dropped_when_damaged(tmp_path: Path) -> None:
    manifest = _manifest(0)
    manifest.evidence = {"timing": {"a": 1}, "calibration": {"calibration_sha256": {"f.json": "ab"}}}
    write_manifest(tmp_path, manifest)
    file = manifest_path(tmp_path, 0)
    assert read_manifest(file).evidence == manifest.evidence
    data = json.loads(file.read_text())
    for damaged in ("damaged", [1], None):
        file.write_text(json.dumps({**data, "evidence": {"timing": {"a": 1}, "calibration": damaged}}))
        assert read_manifest(file).evidence == {"timing": {"a": 1}}
    file.write_text(json.dumps({**data, "evidence": {"calibration": "damaged"}}))
    assert read_manifest(file).evidence is None


def test_a_version_five_record_reads_whichever_of_its_two_writers_wrote_it(tmp_path: Path) -> None:
    """Version 5 was reached twice, by the capture checks and by the interruption evidence, each adding fields
    the other did not have. Every such field is optional, so a record of either reads here with the other's
    fields at their defaults."""
    manifest = _manifest(0)
    manifest.evidence = {"timing": {"a": 1}}
    manifest.capture_checks_exempt = True
    write_manifest(tmp_path, manifest)
    file = manifest_path(tmp_path, 0)
    data = json.loads(file.read_text())
    # A later version may be the one written here; the record under test is one that says 5.
    data["schema_version"] = 5
    # Written with the capture checks and without the evidence.
    file.write_text(json.dumps({key: value for key, value in data.items() if key != "evidence"}))
    read = read_manifest(file)
    assert (read.evidence, read.capture_checks_exempt, read.discard_requested) == (None, True, False)
    # Written with the evidence and without the capture checks' fields.
    without = {
        key: value for key, value in data.items() if key not in ("capture_checks_exempt", "discard_requested")
    }
    file.write_text(json.dumps(without))
    read = read_manifest(file)
    assert (read.evidence, read.capture_checks_exempt, read.discard_requested) == (
        {"timing": {"a": 1}},
        False,
        False,
    )


# --- a write of the take's data that fails names where it was writing ----------------------------


def _no_room(*_args, **_kwargs):
    """What the system raises when a write or a sync finds the disk full: an error that names no file."""
    raise OSError(28, "No space left on device")


def test_rows_that_cannot_be_written_name_the_directory_of_their_source(tmp_path, monkeypatch):
    spec = NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (3,)),))
    pending = tmp_path / "episode_0.pending"
    store = EpisodeStore(pending, (spec,), ())
    store.append_numeric("tracker", 1.0, 1.0, {"pose": np.zeros(3)})
    monkeypatch.setattr(zarr.Array, "append", _no_room)
    with pytest.raises(OSError) as raised:
        store.seal()  # the buffered row is written here
    assert raised.value.errno == 28
    assert Path(raised.value.filename).parent == pending / "tracker"


def test_a_take_that_cannot_be_synced_names_its_own_directory(tmp_path, monkeypatch):
    from egocap.recording import episode_store

    pending = tmp_path / "episode_0.pending"
    store = EpisodeStore(pending, (NumericSourceSpec("tracker", (FieldSpec("pose", "float64", (3,)),)),), ())
    monkeypatch.setattr(episode_store, "fsync_tree", _no_room)
    with pytest.raises(OSError) as raised:
        store.seal()
    assert raised.value.filename == str(pending)
