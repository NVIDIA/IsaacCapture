# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A service writes one format, and a session belongs to the format that first created it.

A non-native session carries a marker; a session without one is native. A new session is claimed by the first
non-native service, an existing one never is except an empty markerless one (what a crash between creating the
directory and writing the marker leaves), and every refusal happens before the session is touched. A take whose
format lacks its inputs is refused at the start. Both go through the real service and recorders.
"""

import asyncio
import dataclasses
import json
import signal
from pathlib import Path

import numpy as np
import pytest
from real import kept_episode, needs_real_episode, run_child
from real import make_config as real_config
from synthetic import make_config, record, take_samples, tree
from test_human1m_recorder import (
    MANUS,
    PICO,
    ROWS,
    full_inputs,
    glove_spec,
    pico_spec,
    real_writer,
    samples,
    video_specs,
)

from egocap.recording.capture_qc import CaptureQcConfig
from egocap.recording.episode_layout import MANIFEST_DIR
from recording_service import (
    Disposition,
    QcConfig,
    RecordingPhase,
    RecordingService,
    ServiceConfig,
    StateError,
    VideoSample,
)
from recording_service.human1m_fields import Human1MInputs
from recording_service.human1m_recorder import SHARD_DIR, Human1MFormat
from recording_service.native_recorder import NativeFormat
from recording_service.recorder import FormatInputsError
from recording_service.recording_service import FORMAT_MARKER

MISSING = [
    "head_camera_extrinsics",
    "controller_to_glove_offsets",
    "joint_basis",
    "hand_visibility_and_confidence",
]


class FakeFormat(NativeFormat):
    """The native layout under another kind, so only the session rule is exercised."""

    kind = "fake"


def _h1m_config(root) -> ServiceConfig:
    return ServiceConfig(
        root,
        (pico_spec(), glove_spec()),
        video_specs(),
        qc=QcConfig(required_sources=(PICO, MANUS, "head", "side")),
    )


def _marker(session_path: Path) -> Path:
    return session_path / MANIFEST_DIR / FORMAT_MARKER


def _h1m_service(own, root, inputs=None) -> RecordingService:
    fmt = Human1MFormat(lambda m: inputs) if inputs is not None else Human1MFormat()
    return own(RecordingService(_h1m_config(root), episode_format=fmt))


# -- the marker and who may claim a session --
async def test_native_service_writes_no_marker_and_its_session_reopens(tmp_path, own):
    first = own(RecordingService(make_config(tmp_path)))
    session = await first.open_session()
    await record(first)
    assert not _marker(session.session_path).exists()
    closed = await first.close()
    assert closed.released
    again = own(RecordingService(make_config(tmp_path)))
    reopened = await again.open_session(session.session_id)
    assert reopened.session_path == session.session_path
    assert not _marker(session.session_path).exists()


@needs_real_episode
async def test_native_service_recovers_the_pending_take_of_an_old_session(tmp_path, own):
    config = real_config(tmp_path / "out")
    session, _ = await kept_episode(config)
    child = run_child(tmp_path / "out", "writing", session.session_id)
    try:
        assert child.stdout.readline().strip() == session.session_id
        assert await asyncio.to_thread(child.stdout.readline) == "READY\n"
        child.send_signal(signal.SIGKILL)
    finally:
        child.wait(timeout=30)
    again = own(RecordingService(config))
    await again.open_session(session.session_id)
    (pending,) = again.pending_episodes()
    assert pending.storage_phase == "WRITING"
    assert not _marker(session.session_path).exists()
    result = await again.discard_pending(pending.episode_id)
    assert result.disposition is Disposition.DISCARDED


async def test_new_session_is_claimed_once_and_reopens_with_the_same_format(tmp_path, own):
    first = _h1m_service(own, tmp_path, full_inputs())
    session = await first.open_session()
    assert json.loads(_marker(session.session_path).read_text()) == {"format": "human1m"}
    before = tree(tmp_path)
    closed = await first.close()
    assert closed.released
    again = _h1m_service(own, tmp_path, full_inputs())
    reopened = await again.open_session(session.session_id)
    assert reopened.session_path == session.session_path
    assert tree(tmp_path) == before


# -- refusals, all before the session is touched --
async def test_existing_unmarked_session_is_not_claimed_by_a_non_native_service(tmp_path, own):
    plain = own(RecordingService(make_config(tmp_path)))
    session = await plain.open_session()
    await record(plain, take_samples())
    await plain.close()
    before = tree(tmp_path)
    other = _h1m_service(own, tmp_path)
    with pytest.raises(StateError, match="'egocap'.*'human1m'"):
        await other.open_session(session.session_id)
    assert tree(tmp_path) == before
    assert not _marker(session.session_path).exists()


async def test_empty_unmarked_session_left_by_a_crash_is_claimed_and_set_up_like_a_new_one(tmp_path, own):
    leftover = tmp_path / "session_20260101-000000_abcdef"
    leftover.mkdir()  # the directory exists, the marker was never written
    service = _h1m_service(own, tmp_path)
    info = await service.open_session(leftover.name)
    assert info.session_path == leftover
    assert json.loads(_marker(leftover).read_text()) == {"format": "human1m"}
    await service.close()
    again = _h1m_service(own, tmp_path)
    await again.open_session(leftover.name)  # now a marked session of this format


async def test_empty_unmarked_session_stays_native_for_a_native_service(tmp_path, own):
    leftover = tmp_path / "session_20260101-000000_abcdef"
    leftover.mkdir()
    service = own(RecordingService(make_config(tmp_path)))
    await service.open_session(leftover.name)
    assert not _marker(leftover).exists()


async def test_unmarked_session_with_any_content_is_never_claimed(tmp_path, own):
    leftover = tmp_path / "session_20260101-000000_abcdef"
    (leftover / MANIFEST_DIR).mkdir(parents=True)
    (leftover / MANIFEST_DIR / "anything.json").write_text("{}")
    other = _h1m_service(own, tmp_path)
    with pytest.raises(StateError, match="'egocap'.*'human1m'"):
        await other.open_session(leftover.name)
    assert not _marker(leftover).exists()


@pytest.mark.parametrize(
    ("make_service", "pattern"),
    [
        (lambda own, root: own(RecordingService(make_config(root))), "'human1m'.*'egocap'"),
        (
            lambda own, root: own(RecordingService(make_config(root), episode_format=FakeFormat())),
            "'human1m'.*'fake'",
        ),
    ],
    ids=["native", "other_kind"],
)
async def test_marked_session_is_refused_by_a_service_of_another_format(tmp_path, own, make_service, pattern):
    first = _h1m_service(own, tmp_path, full_inputs())
    session = await first.open_session()
    await first.close()
    before = tree(tmp_path)
    with pytest.raises(StateError, match=pattern):
        await make_service(own, tmp_path).open_session(session.session_id)
    assert tree(tmp_path) == before


async def test_marker_of_another_kind_is_refused_by_a_native_service_naming_both(tmp_path, own):
    first = own(RecordingService(make_config(tmp_path), episode_format=FakeFormat()))
    session = await first.open_session()
    await first.close()
    assert json.loads(_marker(session.session_path).read_text()) == {"format": "fake"}
    with pytest.raises(StateError, match="'fake'.*'egocap'"):
        await own(RecordingService(make_config(tmp_path))).open_session(session.session_id)


@pytest.mark.parametrize("content", ["not json", "[]", '{"format": 3}', ""])
async def test_malformed_marker_is_refused(tmp_path, own, content):
    first = _h1m_service(own, tmp_path, full_inputs())
    session = await first.open_session()
    await first.close()
    _marker(session.session_path).write_text(content)
    before = tree(tmp_path)
    with pytest.raises(StateError, match="marker|format"):
        await _h1m_service(own, tmp_path, full_inputs()).open_session(session.session_id)
    assert tree(tmp_path) == before


async def test_unreadable_marker_is_refused(tmp_path, own):
    first = _h1m_service(own, tmp_path, full_inputs())
    session = await first.open_session()
    await first.close()
    _marker(session.session_path).unlink()
    _marker(session.session_path).mkdir()
    with pytest.raises(StateError, match="cannot be read"):
        await _h1m_service(own, tmp_path, full_inputs()).open_session(session.session_id)


# -- a format lacking its inputs refuses the start --
async def test_missing_inputs_refuse_the_start_and_leave_nothing(tmp_path, own):
    service = _h1m_service(own, tmp_path)
    session = await service.open_session()
    before = tree(tmp_path)
    with pytest.raises(StateError) as failure:
        await service.start_episode("t", "op")
    assert str(failure.value) == f"the human1m format cannot record: missing {', '.join(MISSING)}"

    assert tree(tmp_path) == before
    assert not list(session.session_path.glob(f"{MANIFEST_DIR}/episode_*.json"))
    assert not list(session.session_path.glob("episode_*"))
    names = {p.name for p in tmp_path.rglob("*")}
    assert not names & {"zarr.json", SHARD_DIR, "delivery.json", "identity.json"}
    assert service.snapshot().phase is RecordingPhase.IDLE and not service.pending_episodes()
    closed = await service.close()
    assert closed.released


async def test_a_format_refusal_surfaces_as_an_operator_facing_state_error(tmp_path, own):
    def provider(m):
        raise FormatInputsError("head_extrinsics.json is stale; calibrate again")

    service = own(RecordingService(_h1m_config(tmp_path), episode_format=Human1MFormat(provider)))
    await service.open_session()
    before = tree(tmp_path)
    with pytest.raises(StateError) as failure:
        await service.start_episode("t", "op")
    assert str(failure.value) == "the human1m format cannot record: head_extrinsics.json is stale; calibrate again"
    assert tree(tmp_path) == before
    assert service.snapshot().phase is RecordingPhase.IDLE and not service.pending_episodes()


async def test_a_manifest_lacking_a_needed_source_refuses_the_start_and_names_it(tmp_path, own):
    # The service records no tracking glove, so admission names the source the take lacks.
    config = ServiceConfig(
        tmp_path, (pico_spec(),), video_specs(), qc=QcConfig(required_sources=(PICO, "head", "side"))
    )
    service = own(RecordingService(config, episode_format=Human1MFormat(lambda m: full_inputs())))
    await service.open_session()
    with pytest.raises(StateError) as failure:
        await service.start_episode("t", "op")
    assert str(failure.value) == "the human1m format cannot record: missing manus_glove source"
    assert service.snapshot().phase is RecordingPhase.IDLE and not service.pending_episodes()


@real_writer
async def test_a_start_after_a_refused_one_works_once_the_inputs_exist(tmp_path, own):
    inputs = [Human1MInputs()]
    service = own(RecordingService(_h1m_config(tmp_path), episode_format=Human1MFormat(lambda m: inputs[0])))
    await service.open_session()
    with pytest.raises(StateError):
        await service.start_episode("t", "op")
    inputs[0] = full_inputs()
    episode = await service.start_episode("t", "op")
    assert episode.episode_index == 0
    assert service.snapshot().phase is RecordingPhase.RECORDING
    await service.discard_episode(episode.episode_id)


# -- the one format's actual output --
@real_writer
async def test_human1m_service_writes_only_human1m_output(tmp_path, own):
    service = _h1m_service(own, tmp_path, full_inputs())
    session = await service.open_session()
    episode = await service.start_episode("t", "op")
    intrinsics = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]])
    for sample in samples(ROWS):
        if isinstance(sample, VideoSample):
            sample = dataclasses.replace(sample, intrinsics=intrinsics)
        while service.submit_sample(episode.episode_id, sample).status.name == "FULL":
            pass
    result = await service.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.KEPT, result.issues
    assert {c.source_name: c.written for c in result.counts}["head"] == ROWS
    assert (result.final_path / "data").is_dir() and (result.final_path / "meta" / "info.json").is_file()
    assert not (result.final_path / "zarr.json").exists()
    assert json.loads(_marker(session.session_path).read_text()) == {"format": "human1m"}


async def test_native_service_writes_only_native_output(tmp_path, own):
    service = own(RecordingService(make_config(tmp_path)))
    session = await service.open_session()
    result = await record(service, take_samples())
    assert result.disposition is Disposition.KEPT, result.issues
    assert (result.final_path / "zarr.json").exists()
    assert not (result.final_path / "meta").exists()
    assert not _marker(session.session_path).exists()


@real_writer
async def test_unmeasurable_human1m_gate_retains_a_discardable_take(tmp_path, own):
    config = dataclasses.replace(
        _h1m_config(tmp_path),
        qc=QcConfig(
            required_sources=(PICO, MANUS, "head", "side"),
            capture=CaptureQcConfig(camera_expected_fps=(("head", 30.0),)),
        ),
    )
    service = own(RecordingService(config, episode_format=Human1MFormat(lambda m: full_inputs())))
    session = await service.open_session()
    episode = await service.start_episode("t", "op")
    for sample in samples(ROWS):
        if isinstance(sample, VideoSample):
            sample = dataclasses.replace(sample, intrinsics=np.eye(3))
        assert service.submit_sample(episode.episode_id, sample).status.name == "ACCEPTED"
    result = await service.stop_episode(episode.episode_id)
    assert result.disposition is Disposition.RECOVERY_REQUIRED, result.issues
    assert service.pending_episodes()[0].storage_phase == "SEALED"
    assert not list(session.session_path.glob("episode_0"))
    discarded = await service.discard_pending(episode.episode_id)
    assert discarded.disposition is Disposition.DISCARDED, discarded.issues
    assert not (session.session_path / "episode_0.pending").exists()


async def test_an_unrelated_value_error_from_a_format_is_not_reworded_and_leaves_nothing(tmp_path, own):
    def provider(m):
        raise ValueError("a bug, not an operator problem")

    service = own(RecordingService(_h1m_config(tmp_path), episode_format=Human1MFormat(provider)))
    await service.open_session()
    before = tree(tmp_path)
    with pytest.raises(ValueError, match="a bug, not an operator problem") as failure:
        await service.start_episode("t", "op")
    assert not isinstance(failure.value, StateError)
    assert tree(tmp_path) == before
    assert service.snapshot().phase is RecordingPhase.IDLE and not service.pending_episodes()
