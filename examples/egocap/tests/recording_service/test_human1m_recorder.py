# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The Human-1M recorder and take-format operations, against the real shard writer and against a scripted one.

Tests marked ``real_writer`` need ``data_quality_toolkit.human1m`` (pyarrow, OpenCV, ``ffprobe``, ``ffmpeg``) and
are skipped with the reason when it cannot be imported. The rest drive the recorder through its constructor hooks.
"""

import dataclasses
import importlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from egocap.recording.capture_qc import CaptureQcConfig, QcDecision, decide
from egocap.recording.dataset_check import Outcome
from egocap.recording.episode_layout import (
    IDENTITY_ATTR,
    EpisodeManifest,
    episode_dir_names,
    write_json_atomic,
)
from egocap.recording.episode_store import FieldSpec, NumericSourceSpec, VideoSourceSpec
from recording_service import NumericSample, PixelFormat, VideoSample
from recording_service import human1m_recorder as rec
from recording_service.human1m_fields import (
    HAND_LABEL_FIELDS,
    MANUS,
    PICO,
    HandEvidence,
    Human1MInputs,
    ViewIntrinsics,
    source_gaps,
)
from recording_service.human1m_recorder import (
    DELIVERY_FILE,
    IDENTITY_FILE,
    SHARD_DIR,
    Human1MDataRecorder,
    Human1MError,
    Human1MFormat,
)
from recording_service.recorder import TakeContext

try:
    importlib.import_module("data_quality_toolkit.human1m.writer")
    importlib.import_module("pyarrow")

    _REAL_WRITER_REASON = None
except ImportError as exc:  # pragma: no cover - depends on the environment
    _REAL_WRITER_REASON = f"the Human-1M writer is not importable: {exc}"
real_writer = pytest.mark.skipif(
    _REAL_WRITER_REASON is not None or shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None,
    reason=_REAL_WRITER_REASON or "ffprobe/ffmpeg are not on PATH",
)

WIDTH, HEIGHT, FPS = 64, 48, 30.0
ROWS = 6
EPISODE_ID = "ep-0"
INDEX = 0


_TRACKED = np.eye(4)


def _eye25() -> np.ndarray:
    return np.stack([np.eye(4)] * 25)


def pico_spec() -> NumericSourceSpec:
    return NumericSourceSpec(
        PICO, tuple(FieldSpec(k, "float64", (4, 4)) for k in ("head_pose", "left_pose", "right_pose"))
    )


def glove_spec() -> NumericSourceSpec:
    fields = []
    for side in ("left", "right"):
        fields += [
            FieldSpec(f"{side}_hand_pose", "float64", (25, 4, 4)),
            FieldSpec(f"{side}_hand_joint_valid", "bool", (25,)),
        ]
    return NumericSourceSpec(MANUS, tuple(fields))


def glove_fields() -> dict:
    out = {}
    for side in ("left", "right"):
        out[f"{side}_hand_pose"] = _eye25()
        out[f"{side}_hand_joint_valid"] = np.ones(25, bool)
    return out


def video_specs() -> tuple[VideoSourceSpec, ...]:
    return (
        VideoSourceSpec("head", WIDTH, HEIGHT, FPS),
        VideoSourceSpec("side", WIDTH, HEIGHT, FPS),
    )


def full_inputs() -> Human1MInputs:
    evidence = HandEvidence({"left": 1, "right": 0}, {"left": 0.9, "right": 0.0})
    keys = ("rig_id", "collector_id", "scene_id", "scene", "environment", "country", "capture_privacy")
    pinhole = {
        "model": "pinhole",
        "parameter_names": ["fx", "fy", "cx", "cy"],
        "intrinsics": [50.0, 50.0, 32.0, 24.0],
    }
    return Human1MInputs(
        metadata={**dict.fromkeys(keys), "task_diversity_id": None},
        calibration={
            "views": {"observation.images.main": pinhole, "observation.images.side": pinhole},
            "extrinsics": {},
        },
        head_T_camera=np.eye(4),
        controller_T_glove={"left": np.eye(4), "right": np.eye(4)},
        joint_basis=np.stack([np.eye(4)] * 21),
        hand_evidence=lambda view, continuity, sequence: evidence,
    )


def declared_sources(*, drop: str | None = None) -> list[dict]:
    """The manifest's source declarations for the take's own specs, without the source named ``drop``."""
    declared = [{"kind": "numeric", **dataclasses.asdict(s)} for s in (pico_spec(), glove_spec())]
    declared += [{"kind": "video", **dataclasses.asdict(s)} for s in video_specs()]
    return [d for d in declared if d["name"] != drop]


def manifest(**overrides) -> EpisodeManifest:
    pending, final = episode_dir_names(INDEX)
    fields = {
        "session_id": "s",
        "episode_id": EPISODE_ID,
        "episode_index": INDEX,
        "config_digest": "d",
        "task": "wipe",
        "operator": "o",
        "sources": declared_sources(),
        "pending_path": pending,
        "final_path": final,
    }
    fields.update(overrides)
    return EpisodeManifest(**fields)


def context(session: Path, **overrides) -> TakeContext:
    m = manifest(**overrides)
    return TakeContext(session / m.pending_path, m, (pico_spec(), glove_spec()), video_specs())


def frame_image(k: int) -> np.ndarray:
    image = np.full((HEIGHT, WIDTH, 3), 20 * (k % 10), np.uint8)
    return image


def samples(rows: int = ROWS) -> list:
    """Two cameras at the reference rate and both trackers at 100 Hz, in capture order, with margin after."""
    out: list = []
    last = (rows - 1) / FPS
    for k in range(rows):
        t = 10.0 + k / FPS
        out.append(VideoSample("head", frame_image(k), PixelFormat.RGB8, t, t, source_sequence=k))
        out.append(VideoSample("side", frame_image(k), PixelFormat.BGR8, t, t, source_sequence=k))
    for j in range(int((last + 0.2) * 100) + 1):
        t = 10.0 + j / 100.0
        out.append(
            NumericSample(PICO, t, t, {k: _TRACKED for k in ("head_pose", "left_pose", "right_pose")}, ("test", 1))
        )
        out.append(NumericSample(MANUS, t, t, glove_fields(), ("test", 1)))
    out.sort(key=lambda s: s.capture_time)
    return out


def feed(recorder, rows: int = ROWS) -> None:
    for sample in samples(rows):
        recorder.append(sample)


class CountingEncoder:
    """An encoder that only counts; ``release``/``abandon`` record the call."""

    instances: list = []

    def __init__(self, encoder, path, width, height, fps, source_config=None):
        self.path, self.writes, self.released, self.abandoned = path, 0, 0, 0
        CountingEncoder.instances.append(self)

    def write(self, frame):
        assert frame.shape == (HEIGHT, WIDTH, 3)
        self.writes += 1

    def release(self):
        self.released += 1
        return True

    def abandon(self):
        self.abandoned += 1
        return True


@pytest.fixture(autouse=True)
def _reset_encoders():
    CountingEncoder.instances = []


# -- a scripted shard --
REFUSALS = SimpleNamespace(code="input.bad", effect="input_rejected", message="the value is not acceptable")


class FakeFrame:
    def __init__(self, episode, index):
        self.episode, self.index, self.fields, self.state = episode, index, {}, "open"

    def write(self, name, value):
        if "write" in self.episode.refuse:
            self.episode.shard.reject()
            return False
        self.fields[name] = value
        return True

    def end(self):
        if "end" in self.episode.refuse:
            self.episode.shard.reject()
            return False
        self.state = "ended"
        self.episode.frames.append(self)
        return True

    def discard(self):
        self.state = "discarded"


class FakeEpisode:
    def __init__(self, shard, blocked_attempts):
        self.shard, self.frames, self.blocked, self.attempts = shard, [], blocked_attempts, 0
        self.submitted, self.ended, self.opened = {}, False, []

    @property
    def refuse(self):
        return self.shard.refuse

    def reserve_video_path(self, video_id):
        return self.shard.destination / f"{video_id}.mp4"

    def begin_frame(self, index, time):
        self.attempts += 1
        if self.blocked is None or self.attempts <= self.blocked:
            raise BlockingIOError("no capacity")
        if "frame" in self.refuse:
            self.shard.reject()
            return None
        frame = FakeFrame(self, index)
        self.opened.append(frame)
        return frame

    def submit_video_file(self, video_id, frame_count=None, failure_reason=None):
        if "submit" in self.refuse:
            self.shard.reject()
            return False
        self.submitted[video_id] = frame_count
        return True

    def end_episode(self, wait_for_validation=False):
        self.ended = True
        return "end_episode" not in self.refuse


class FakeShard:
    """A scripted shard: ``refuse`` names calls that return None/False after an input_rejected finding."""

    def __init__(self, destination, config, on_validation, blocked_attempts=0, findings=(), refuse=frozenset()):
        self.destination, self.config, self.on_validation = destination, config, on_validation
        self.refuse = refuse
        self.episode = FakeEpisode(self, blocked_attempts)
        self.findings, self.ended, self.discarded = findings, False, False
        self.discard_script, self.discard_calls, self.end_shard_calls = [], 0, 0
        self.declared = None

    def reject(self):
        """Deliver the finding of a refused call, unless the script says none has arrived yet."""
        if "silent" not in self.refuse:
            self.on_validation(REFUSALS)

    def begin_episode(self, metadata, calibration, unavailable_fields=()):
        self.metadata, self.calibration = metadata, calibration
        self.unavailable_fields = unavailable_fields
        if "episode" in self.refuse:
            self.reject()
            return None
        return self.episode

    def end_shard(self, **declared):
        self.ended = True
        self.declared = declared
        self.end_shard_calls += 1
        for finding in self.findings:
            self.on_validation(finding)
        if "end_shard" in self.refuse:
            return False
        return not any(f.effect == "publication_blocked" for f in self.findings)

    def discard(self):
        """Pops a scripted outcome (a bool, or an exception to raise); succeeds once the script is spent."""
        self.discard_calls += 1
        outcome = self.discard_script.pop(0) if self.discard_script else True
        if isinstance(outcome, Exception):
            raise outcome
        self.discarded = bool(outcome)
        return outcome

    def emit(self, code, message, *, effect=None, **where):
        self.on_validation(SimpleNamespace(code=code, message=message, effect=effect, **where))


def scripted(session: Path, *, blocked_attempts=0, findings=(), inputs=None, refuse=(), **overrides):
    """A recorder over a scripted shard; returns (recorder, the shard once started)."""
    ctx = context(session, **overrides)
    ctx.pending_dir.mkdir(parents=True)
    holder = SimpleNamespace(shard=None)
    refuse = frozenset(refuse)

    def begin(destination, config, on_validation):
        holder.shard = FakeShard(destination, config, on_validation, blocked_attempts, findings, refuse)
        if "shard" in refuse:
            holder.shard.reject()
            return None
        return holder.shard

    recorder = Human1MDataRecorder(ctx, inputs or full_inputs(), make_encoder=CountingEncoder, begin_shard=begin)
    return recorder, holder


# -- (1) open_recorder --
def test_open_recorder_creates_the_container_with_its_identity(tmp_path):
    fmt = Human1MFormat(lambda m: full_inputs())
    recorder = fmt.open_recorder(context(tmp_path))
    assert isinstance(recorder, Human1MDataRecorder)
    container = tmp_path / "episode_0.pending"
    assert recorder.container == container
    assert json.loads((container / IDENTITY_FILE).read_text()) == {IDENTITY_ATTR: EPISODE_ID}
    assert not (container / SHARD_DIR).exists()


def test_the_reference_view_must_be_a_recorded_camera(tmp_path):
    ctx = context(tmp_path)
    with pytest.raises(Human1MError, match="reference view"):
        Human1MDataRecorder(ctx, Human1MInputs(reference_view="wrist"))


# -- (2) recorder, scripted --
def test_scripted_take_delivers_rows_and_writes_each_encoder_once_per_row(tmp_path):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    feed(recorder)
    consumed = recorder.seal()
    episode = holder.shard.episode
    assert len(episode.frames) == ROWS
    assert [f.index for f in episode.frames] == list(range(ROWS))
    assert all(len(f.fields) == 10 for f in episode.frames)
    assert [e.writes for e in CountingEncoder.instances] == [ROWS, ROWS]
    assert [e.released for e in CountingEncoder.instances] == [1, 1]
    assert episode.submitted == {"observation.images.main": ROWS, "observation.images.side": ROWS}
    assert episode.ended and holder.shard.ended
    assert consumed == {"head": ROWS, "side": ROWS, PICO: consumed[PICO], MANUS: consumed[MANUS]}
    assert consumed[PICO] > 0 and consumed[MANUS] > 0
    delivery = json.loads((recorder.container / DELIVERY_FILE).read_text())
    assert delivery["rows"] == ROWS and delivery["reference"] == "head"
    assert delivery["frames"] == {"head": ROWS, "side": ROWS}
    assert {n: e["consumed"] for n, e in delivery["ledger"].items()} == consumed
    assert delivery["ledger"]["head"]["selected"] == ROWS
    assert holder.shard.config["views"] == ["observation.images.main", "observation.images.side"]
    assert holder.shard.metadata["episode_id"] == EPISODE_ID


def test_missing_evidence_stops_the_take_before_any_writer_or_encoder_exists(tmp_path):
    recorder, holder = scripted(tmp_path, inputs=Human1MInputs())
    with pytest.raises(Human1MError) as caught:
        recorder.start()
    assert "head_camera_extrinsics" in str(caught.value)
    assert "hand_visibility_and_confidence" in str(caught.value)
    assert holder.shard is None and CountingEncoder.instances == []
    assert not (recorder.container / SHARD_DIR).exists()
    assert not (recorder.container / DELIVERY_FILE).exists()


def test_a_hand_the_glove_half_lost_is_reported_through_the_writer_callback_and_stops_the_take(tmp_path):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    partial = glove_fields()
    partial["left_hand_joint_valid"] = np.ones(25, bool)
    partial["left_hand_joint_valid"][1] = False
    stream = [s for s in samples() if s.source != MANUS] + [
        NumericSample(MANUS, 10.0 + j / 100.0, 10.0 + j / 100.0, partial, ("test", 1)) for j in range(60)
    ]
    stream.sort(key=lambda s: s.capture_time)
    with pytest.raises(Human1MError, match="not valid"):
        for sample in stream:
            recorder.append(sample)
    (finding,) = recorder.findings
    assert (finding.code, finding.effect, finding.source_id) == (
        "observation.tracking",
        "publication_blocked",
        MANUS,
    )
    assert holder.shard.episode.frames == [] and not holder.shard.ended
    assert recorder.abort() and holder.shard.discarded
    assert all(e.released == 1 for e in CountingEncoder.instances)


def test_a_blocked_writer_is_retried_until_it_accepts_the_row(tmp_path):
    recorder, holder = scripted(tmp_path, blocked_attempts=3)
    recorder.start()
    feed(recorder, rows=1)
    recorder.seal()
    assert holder.shard.episode.attempts == 4
    assert len(holder.shard.episode.frames) == 1


def test_a_writer_that_never_has_capacity_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "FRAME_WAIT_S", 0.05)
    recorder, holder = scripted(tmp_path, blocked_attempts=None)
    recorder.start()
    feed(recorder, rows=1)
    with pytest.raises(Human1MError, match="accepted no row 0"):
        recorder.seal()
    assert holder.shard.episode.attempts > 1
    assert holder.shard.episode.frames == []


def test_a_publication_blocking_finding_fails_the_seal(tmp_path):
    blocking = SimpleNamespace(code="video.bad", effect="publication_blocked", message="frames disagree")
    advisory = SimpleNamespace(code="x.note", effect="advisory", message="fine")
    recorder, _ = scripted(tmp_path, findings=(advisory, blocking))
    recorder.start()
    feed(recorder, rows=2)
    with pytest.raises(Human1MError, match="video.bad: frames disagree"):
        recorder.seal()
    assert not (recorder.container / DELIVERY_FILE).exists()
    assert [f.code for f in recorder.findings] == ["x.note", "video.bad"]


def test_the_shard_config_names_exactly_the_video_ids_and_no_sizes(tmp_path):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    config = holder.shard.config
    assert config["views"] == ["observation.images.main", "observation.images.side"]
    assert all(isinstance(v, str) for v in config["views"])
    assert config["layout"] == "collection" and config["fps"] == int(FPS)
    assert set(config) == {"layout", "fps", "views"}


def test_a_take_with_no_refusal_seals_and_publishes_with_no_input_finding(tmp_path):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    feed(recorder)
    recorder.seal()
    assert holder.shard.ended and not holder.shard.discarded
    assert recorder.findings == []
    assert (recorder.container / DELIVERY_FILE).exists()


@pytest.mark.parametrize("delivered", [True, False])
def test_a_refused_shard_raises_with_the_finding_and_opens_nothing(tmp_path, delivered):
    recorder, holder = scripted(tmp_path, refuse=("shard",) + (() if delivered else ("silent",)))
    with pytest.raises(Human1MError, match="the writer refused the shard") as caught:
        recorder.start()
    expected = "input.bad: the value is not acceptable" if delivered else "no finding was delivered yet"
    assert expected in str(caught.value)
    assert CountingEncoder.instances == []
    assert recorder.abort() is True


@pytest.mark.parametrize("delivered", [True, False])
def test_a_refused_episode_discards_the_shard_and_opens_no_encoder(tmp_path, delivered):
    recorder, holder = scripted(tmp_path, refuse=("episode",) + (() if delivered else ("silent",)))
    with pytest.raises(Human1MError, match="the writer refused the episode") as caught:
        recorder.start()
    expected = "input.bad: the value is not acceptable" if delivered else "no finding was delivered yet"
    assert expected in str(caught.value)
    assert holder.shard.discarded
    assert CountingEncoder.instances == []


def test_a_refused_frame_raises_with_the_finding_and_releases_every_encoder_on_abort(tmp_path):
    recorder, holder = scripted(tmp_path, blocked_attempts=1, refuse=("frame",))
    recorder.start()
    with pytest.raises(Human1MError, match="the writer refused row 0: input.bad: the value is not acceptable"):
        feed(recorder, rows=1)
        recorder.seal()
    assert holder.shard.episode.frames == [] and holder.shard.episode.attempts == 2
    assert [e.writes for e in CountingEncoder.instances] == [0, 0]
    assert recorder.abort() is True
    assert [e.released for e in CountingEncoder.instances] == [1, 1]
    assert holder.shard.discarded


def test_a_refused_field_write_discards_the_frame_and_names_the_field(tmp_path):
    recorder, holder = scripted(tmp_path, refuse=("write",))
    recorder.start()
    with pytest.raises(Human1MError, match=r"the writer refused \S+ of row 0: input.bad: the value is not"):
        feed(recorder, rows=1)
        recorder.seal()
    (frame,) = holder.shard.episode.opened
    assert frame.state == "discarded" and holder.shard.episode.frames == []
    assert [e.writes for e in CountingEncoder.instances] == [0, 0]
    assert recorder.abort() is True
    assert [e.released for e in CountingEncoder.instances] == [1, 1]


@pytest.mark.parametrize("delivered", [True, False])
def test_a_refused_frame_end_discards_the_frame(tmp_path, delivered):
    recorder, holder = scripted(tmp_path, refuse=("end",) + (() if delivered else ("silent",)))
    recorder.start()
    with pytest.raises(Human1MError, match="the writer refused row 0") as caught:
        feed(recorder, rows=1)
        recorder.seal()
    expected = "input.bad: the value is not acceptable" if delivered else "no finding was delivered yet"
    assert expected in str(caught.value)
    (frame,) = holder.shard.episode.opened
    assert frame.state == "discarded" and holder.shard.episode.frames == []
    assert recorder.abort() is True
    assert [e.released for e in CountingEncoder.instances] == [1, 1]


def test_a_refused_video_submission_fails_the_seal_and_publishes_nothing(tmp_path):
    recorder, holder = scripted(tmp_path, refuse=("submit",))
    recorder.start()
    feed(recorder, rows=2)
    with pytest.raises(Human1MError, match="the writer refused the video of head: input.bad: the value is not"):
        recorder.seal()
    assert not holder.shard.ended and not holder.shard.episode.ended
    assert not (recorder.container / DELIVERY_FILE).exists()
    assert [e.released for e in CountingEncoder.instances] == [1, 1]
    assert recorder.abort() is True
    assert holder.shard.discarded


def test_an_unpublished_shard_without_a_blocking_finding_fails_the_seal(tmp_path):
    recorder, holder = scripted(tmp_path, refuse=("end_shard",))
    recorder.start()
    feed(recorder, rows=2)
    with pytest.raises(Human1MError, match="the writer blocked publication: no verified shard was published"):
        recorder.seal()
    assert holder.shard.ended
    assert not (recorder.container / DELIVERY_FILE).exists()


def test_a_blocking_finding_with_a_true_end_shard_still_fails_the_seal(tmp_path):
    blocking = SimpleNamespace(code="video.bad", effect="publication_blocked", message="frames disagree")
    recorder, holder = scripted(tmp_path, findings=(blocking,))
    recorder.start()
    feed(recorder, rows=2)
    holder.shard.end_shard = lambda **_: (holder.shard.on_validation(blocking), True)[1]
    with pytest.raises(Human1MError, match="video.bad: frames disagree"):
        recorder.seal()
    assert not (recorder.container / DELIVERY_FILE).exists()


def test_a_refused_end_episode_without_a_blocking_finding_fails_the_seal(tmp_path):
    recorder, holder = scripted(tmp_path, refuse=("end_episode",))
    recorder.start()
    feed(recorder, rows=2)
    with pytest.raises(Human1MError, match="the writer did not accept the episode"):
        recorder.seal()
    assert holder.shard.end_shard_calls == 1
    assert not (recorder.container / DELIVERY_FILE).exists()


def test_a_refused_end_episode_with_a_blocking_finding_reports_the_blocked_publication(tmp_path):
    blocking = SimpleNamespace(code="video.bad", effect="publication_blocked", message="frames disagree")
    recorder, holder = scripted(tmp_path, findings=(blocking,), refuse=("end_episode",))
    recorder.start()
    feed(recorder, rows=2)
    with pytest.raises(Human1MError, match="video.bad: frames disagree") as raised:
        recorder.seal()
    assert "did not accept the episode" not in str(raised.value)
    assert holder.shard.end_shard_calls == 1
    assert not (recorder.container / DELIVERY_FILE).exists()


@pytest.mark.parametrize("method", ["abort", "abandon"])
@pytest.mark.parametrize("failure", [False, RuntimeError("disk gone")])
def test_a_failed_discard_returns_false_and_a_second_call_retries_it(tmp_path, method, failure):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    feed(recorder, rows=2)
    holder.shard.discard_script = [failure]
    assert getattr(recorder, method)() is False
    assert not holder.shard.discarded
    assert getattr(recorder, method)() is True
    assert holder.shard.discarded
    assert holder.shard.discard_calls == 2


def test_abort_releases_the_encoders_and_discards_the_staging_without_a_record(tmp_path):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    feed(recorder, rows=3)
    assert recorder.abort() is True
    assert holder.shard.discarded
    assert [e.released for e in CountingEncoder.instances] == [1, 1]
    assert not [p for p in recorder.container.iterdir() if p.name != IDENTITY_FILE]


def test_abandon_stops_encoders_and_discards_the_staging(tmp_path):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    assert recorder.abandon() is True
    assert holder.shard.discarded
    assert [e.abandoned for e in CountingEncoder.instances] == [1, 1]
    assert [e.released for e in CountingEncoder.instances] == [0, 0]


# -- (2) the real writer --
@pytest.fixture
def real_take(tmp_path, request):
    """A started take on the real writer; its encoders are always released, so a failure cannot hang the run."""
    fmt = Human1MFormat(lambda m: full_inputs())
    recorder = fmt.open_recorder(context(tmp_path))
    recorder.start()
    request.addfinalizer(recorder.abandon)
    return fmt, recorder


@real_writer
def test_full_take_with_the_real_writer_passes_integrity(tmp_path, real_take):
    fmt, recorder = real_take
    feed(recorder)
    consumed = recorder.seal()
    container = recorder.container
    assert (consumed["head"], consumed["side"]) == (ROWS, ROWS)
    assert consumed[PICO] > 0 and consumed[MANUS] > 0
    assert (container / SHARD_DIR).is_dir() and not (container / "shard.partial").exists()
    delivery = json.loads((container / DELIVERY_FILE).read_text())
    assert delivery["rows"] == ROWS
    assert {n: e["consumed"] for n, e in delivery["ledger"].items()} == consumed
    report = fmt.check_integrity(container, (pico_spec(), glove_spec()), video_specs(), (PICO, MANUS), consumed)
    assert report.outcome is Outcome.PASSED, report.issues
    # A wrong expected count and an unreached required source are named.
    bad = fmt.check_integrity(container, (), video_specs(), ("nope",), {"head": ROWS + 1})
    assert bad.outcome is Outcome.FAILED
    assert any("head: consumed" in i for i in bad.issues) and any("nope" in i for i in bad.issues)


@real_writer
def test_missing_evidence_with_the_real_writer_publishes_nothing(tmp_path):
    ctx = context(tmp_path)
    with pytest.raises(Human1MError, match="^missing: head_camera_extrinsics"):
        Human1MFormat(lambda m: Human1MInputs()).open_recorder(ctx)
    assert not ctx.pending_dir.exists()


@real_writer
def test_finalize_publishes_only_the_shard_after_a_real_take(tmp_path, real_take):
    fmt, recorder = real_take
    feed(recorder)
    recorder.seal()
    m = manifest()
    assert fmt.locate(tmp_path, m) == "pending"
    final = fmt.finalize(tmp_path, m)
    assert final == tmp_path / "episode_0"
    assert (final / "data").is_dir() and not (final / IDENTITY_FILE).exists()
    assert not (tmp_path / "episode_0.pending").exists()
    assert fmt.locate(tmp_path, m) == "final"


@real_writer
def test_finalize_repeated_after_it_completed_returns_final(tmp_path, real_take):
    fmt, recorder = real_take
    feed(recorder)
    recorder.seal()
    final = fmt.finalize(tmp_path, manifest())
    assert fmt.finalize(tmp_path, manifest()) == final


@real_writer
def test_locate_and_finalize_recover_after_a_crash_behind_the_rename(tmp_path, real_take):
    fmt, recorder = real_take
    feed(recorder)
    recorder.seal()
    m = manifest()
    container = recorder.container
    (container / SHARD_DIR).rename(tmp_path / "episode_0")
    assert container.exists()
    assert fmt.locate(tmp_path, m) == "final"
    assert fmt.finalize(tmp_path, m) == tmp_path / "episode_0"
    assert not container.exists()


@real_writer
def test_a_published_shard_of_another_episode_is_foreign(tmp_path, real_take):
    fmt, recorder = real_take
    feed(recorder)
    recorder.seal()
    (recorder.container / SHARD_DIR).rename(tmp_path / "episode_0")
    shutil.rmtree(recorder.container)
    other = manifest(episode_id="someone-else")
    with pytest.raises(FileExistsError, match="not owned"):
        fmt.locate(tmp_path, other)


@real_writer
def test_remove_refuses_a_published_take_and_a_pending_take_of_another_owner(tmp_path, real_take):
    fmt, recorder = real_take
    feed(recorder)
    recorder.seal()
    final = fmt.finalize(tmp_path, manifest())
    with pytest.raises(PermissionError, match="never deleted"):
        fmt.remove(tmp_path, manifest())
    assert final.is_dir()
    fmt.remove(tmp_path, manifest(storage_phase="DISCARDED"))
    assert final.is_dir()


# -- (3) format operations, without the writer --
def fmt() -> Human1MFormat:
    return Human1MFormat(lambda m: full_inputs())


def make_container(session: Path, identity: str | None = EPISODE_ID) -> Path:
    pending = session / "episode_0.pending"
    pending.mkdir(parents=True)
    if identity is not None:
        write_json_atomic(pending / IDENTITY_FILE, {IDENTITY_ATTR: identity})
    return pending


def test_locate_pending_with_matching_identity(tmp_path):
    make_container(tmp_path)
    assert fmt().locate(tmp_path, manifest()) == "pending"


def test_locate_refuses_a_container_of_another_episode(tmp_path):
    make_container(tmp_path, identity="other")
    with pytest.raises(PermissionError, match="not owned"):
        fmt().locate(tmp_path, manifest())


def test_locate_adopts_an_unstamped_container_only_while_writing(tmp_path):
    make_container(tmp_path, identity=None)
    assert fmt().locate(tmp_path, manifest(storage_phase="WRITING")) == "pending"
    with pytest.raises(PermissionError):
        fmt().locate(tmp_path, manifest(storage_phase="CHECKED"))


def test_locate_with_both_directories_refuses_to_choose(tmp_path):
    pending = make_container(tmp_path)
    (pending / SHARD_DIR).mkdir()
    (tmp_path / "episode_0").mkdir()
    with pytest.raises(FileExistsError, match="refusing to choose"):
        fmt().locate(tmp_path, manifest())


def test_locate_with_neither_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        fmt().locate(tmp_path, manifest())


def test_locate_final_without_a_readable_owner_is_foreign(tmp_path):
    (tmp_path / "episode_0").mkdir()
    with pytest.raises(FileExistsError, match="not owned"):
        fmt().locate(tmp_path, manifest())


def test_a_non_canonical_manifest_path_is_refused(tmp_path):
    with pytest.raises(ValueError, match="canonical"):
        fmt().locate(tmp_path, manifest(pending_path="episode_9.pending"))


def test_finalize_without_a_shard_or_final_output_raises(tmp_path):
    make_container(tmp_path)
    with pytest.raises(FileNotFoundError, match="not published"):
        fmt().finalize(tmp_path, manifest())


# --- finalize is retryable after a crash at any step, and never deletes what it does not own ---


@pytest.fixture
def staged(tmp_path, monkeypatch):
    """A pending container holding a published-looking shard plus leftovers, with shard identity stubbed."""
    pending = make_container(tmp_path)
    (pending / SHARD_DIR).mkdir()
    (pending / SHARD_DIR / "data.bin").write_text("x")
    (pending / "delivery.json").write_text("{}")
    (pending / "left_over").mkdir()
    (pending / "left_over" / "f").write_text("y")
    monkeypatch.setattr(rec, "shard_identity", lambda shard: EPISODE_ID)
    return tmp_path, pending


def _fail_once(monkeypatch, target, name, when=lambda *a: True):
    """Make ``target.name`` raise OSError on its first matching call, then behave normally."""
    real = getattr(target, name)
    state = {"armed": True}

    def wrapper(*args, **kwargs):
        if state["armed"] and when(*args):
            state["armed"] = False
            raise OSError("simulated crash")
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, wrapper)


def test_finalize_publishes_the_shard_and_clears_the_container(staged):
    session, pending = staged
    assert fmt().finalize(session, manifest()) == session / "episode_0"
    assert (session / "episode_0" / "data.bin").exists() and not pending.exists()


def test_finalize_retries_after_the_rename_failed(staged, monkeypatch):
    session, pending = staged
    _fail_once(monkeypatch, Path, "rename")
    with pytest.raises(OSError):
        fmt().finalize(session, manifest())
    assert (pending / SHARD_DIR).exists()
    assert fmt().finalize(session, manifest()) == session / "episode_0"
    assert not pending.exists()


@pytest.mark.parametrize("step", ["rmtree", "unlink", "rmdir"])
def test_finalize_retries_after_a_failure_during_cleanup(staged, monkeypatch, step):
    session, pending = staged
    if step == "rmtree":
        _fail_once(monkeypatch, rec.shutil, "rmtree")
    elif step == "unlink":
        # The ownership marker is deleted last; a failure there leaves it in place.
        _fail_once(monkeypatch, Path, "unlink", lambda self, *a: self.name == IDENTITY_FILE)
    else:
        _fail_once(monkeypatch, Path, "rmdir", lambda self, *a: self.name == "episode_0.pending")
    with pytest.raises(OSError):
        fmt().finalize(session, manifest())
    assert (session / "episode_0").exists()
    assert fmt().finalize(session, manifest()) == session / "episode_0"
    assert not pending.exists()


def test_finalize_finishes_an_empty_container_left_after_the_marker_went(staged):
    session, pending = staged
    fmt().finalize(session, manifest())
    pending.mkdir()
    assert fmt().finalize(session, manifest()) == session / "episode_0"
    assert not pending.exists()


def test_finalize_stops_when_the_marker_changes_between_cleanup_steps(staged, monkeypatch):
    session, pending = staged
    real = rec.shutil.rmtree
    held = []

    def rmtree_then_hand_over(path, *args, **kwargs):
        real(path, *args, **kwargs)
        write_json_atomic(pending / IDENTITY_FILE, {IDENTITY_ATTR: "someone-else"})
        held.extend(pending.iterdir())

    monkeypatch.setattr(rec.shutil, "rmtree", rmtree_then_hand_over)
    with pytest.raises(PermissionError, match="not owned"):
        fmt().finalize(session, manifest())
    # Directory enumeration order differs by filesystem; preserve everything held at the ownership change.
    assert held and all(path.exists() for path in held)


def test_finalize_never_deletes_a_container_without_its_marker(staged):
    session, pending = staged
    (pending / IDENTITY_FILE).unlink()
    with pytest.raises(PermissionError):
        fmt().finalize(session, manifest())
    assert (pending / SHARD_DIR).exists() and not (session / "episode_0").exists()


def test_finalize_after_the_rename_refuses_a_foreign_container(staged):
    session, pending = staged
    (pending / SHARD_DIR).rename(session / "episode_0")
    write_json_atomic(pending / IDENTITY_FILE, {IDENTITY_ATTR: "other"})
    with pytest.raises(PermissionError):
        fmt().finalize(session, manifest())
    assert (pending / "delivery.json").exists()


def test_finalize_after_the_rename_keeps_the_container_if_the_shard_is_not_the_takes(staged, monkeypatch):
    session, pending = staged
    (pending / SHARD_DIR).rename(session / "episode_0")
    monkeypatch.setattr(rec, "shard_identity", lambda shard: None)
    with pytest.raises(FileNotFoundError):
        fmt().finalize(session, manifest())
    assert (pending / "delivery.json").exists()


def test_finalize_refuses_when_the_final_directory_appears(staged):
    session, pending = staged
    (session / "episode_0").mkdir()
    with pytest.raises(FileExistsError):
        fmt().finalize(session, manifest())
    assert (pending / SHARD_DIR).exists()


def test_finalize_refuses_a_shard_of_another_episode(staged, monkeypatch):
    session, pending = staged
    monkeypatch.setattr(rec, "shard_identity", lambda shard: "other")
    with pytest.raises(PermissionError):
        fmt().finalize(session, manifest())
    assert (pending / SHARD_DIR).exists()


def test_finalize_unlinks_a_symlink_leftover_without_following_it(staged):
    session, pending = staged
    outside = session / "outside"
    outside.mkdir()
    (outside / "keep").write_text("k")
    (pending / "link").symlink_to(outside, target_is_directory=True)
    fmt().finalize(session, manifest())
    assert (outside / "keep").exists() and not pending.exists()


def test_remove_deletes_an_owned_container(tmp_path):
    pending = make_container(tmp_path)
    (pending / "shard.partial").mkdir()
    fmt().remove(tmp_path, manifest())
    assert not pending.exists()


def test_remove_refuses_a_foreign_container(tmp_path):
    pending = make_container(tmp_path, identity="other")
    with pytest.raises(PermissionError):
        fmt().remove(tmp_path, manifest())
    assert pending.exists()


def test_remove_with_nothing_left_is_a_no_op(tmp_path):
    fmt().remove(tmp_path, manifest())


def test_write_attributes_writes_nothing(tmp_path):
    pending = make_container(tmp_path)
    fmt().write_attributes(pending, {"a": 1})
    assert [p.name for p in pending.iterdir()] == [IDENTITY_FILE]


def test_unavailable_is_the_missing_inputs_and_defaults_to_empty_inputs(tmp_path):
    assert fmt().unavailable(manifest()) == []
    assert Human1MFormat().unavailable(manifest()) == Human1MInputs().missing()
    assert Human1MFormat(lambda m: Human1MInputs()).unavailable(manifest()) == Human1MInputs().missing()


def test_check_capture_is_skipped_for_an_empty_policy(tmp_path):
    report = fmt().check_capture(tmp_path, CaptureQcConfig())
    assert report.outcome is Outcome.PASSED
    assert report.issues == () and all(r.outcome is not Outcome.ERROR for r in report.check_results)


@pytest.mark.parametrize(
    "policy",
    [
        CaptureQcConfig(pose_streams=((PICO, "head_pose"),)),
        CaptureQcConfig(camera_expected_fps=(("head", None),)),
        CaptureQcConfig(camera_parity=("head", "side")),
        CaptureQcConfig(tracking_gap_sources=(PICO,)),
    ],
)
def test_check_capture_is_an_error_when_a_raw_stream_check_is_enabled(tmp_path, policy):
    report = fmt().check_capture(tmp_path, policy)
    assert report.outcome is Outcome.ERROR
    assert "cannot be measured" in report.issues[0]


def test_check_integrity_names_a_missing_delivery_record_and_shard(tmp_path):
    pending = make_container(tmp_path)
    report = fmt().check_integrity(pending, (), (), (), {})
    assert report.outcome is Outcome.FAILED
    assert any("delivery record" in i for i in report.issues)
    assert any("not published" in i for i in report.issues)


def test_check_capture_keeps_a_take_whose_camera_rate_check_is_disabled(tmp_path):
    policy = CaptureQcConfig(camera_expected_fps=(("head", None),), camera_min_fps_enabled=False)
    assert fmt().check_capture(tmp_path, policy).outcome is not Outcome.ERROR


@real_writer
def test_check_integrity_does_not_carry_the_exception_text_of_an_unreadable_table(tmp_path):
    (tmp_path / SHARD_DIR).mkdir()
    (tmp_path / rec.DELIVERY_FILE).write_text("{}")
    report = fmt().check_integrity(tmp_path, (), (), (), {})
    assert report.issues[0] == "the observation table cannot be read"


@pytest.mark.parametrize("failure", [False, RuntimeError("release failed")])
def test_a_failed_release_stays_unconfirmed_until_abandon_succeeds(tmp_path, monkeypatch, failure):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    encoder = CountingEncoder.instances[0]
    calls = []

    def release():
        calls.append(1)
        if len(calls) == 1:
            if isinstance(failure, Exception):
                raise failure
            return failure
        return None

    monkeypatch.setattr(encoder, "release", release)
    assert recorder.abort() is False
    assert recorder.abort() is False
    assert not holder.shard.discarded
    assert len(calls) == 1
    assert recorder.abandon() is True
    assert recorder.abort() is True
    assert encoder.abandoned == 1


def test_delivery_write_failure_after_publication_does_not_discard_the_shard(tmp_path, monkeypatch):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    feed(recorder)

    def fail_delivery(ledger):
        raise OSError("delivery write failed")

    monkeypatch.setattr(recorder, "_write_delivery", fail_delivery)
    with pytest.raises(OSError, match="delivery write failed"):
        recorder.seal()
    assert holder.shard.ended
    assert recorder.abort() is True
    assert recorder.abandon() is True
    assert not holder.shard.discarded
    assert [encoder.released for encoder in CountingEncoder.instances] == [1, 1]


@pytest.mark.parametrize(
    "policy",
    [
        CaptureQcConfig(camera_expected_fps=(("head", 30),)),
        CaptureQcConfig(camera_parity=("head", "side")),
        CaptureQcConfig(pose_streams=((PICO, "head_pose"),)),
        CaptureQcConfig(avatar_hand_sources=(MANUS,)),
        CaptureQcConfig(tracking_gap_sources=(PICO,), tracking_gap_marks_bad=True),
    ],
)
def test_unmeasurable_capture_gates_are_errors_for_the_service_decision(tmp_path, policy):
    report = fmt().check_capture(tmp_path, policy)
    assert report.outcome is Outcome.ERROR
    assert decide(report) is QcDecision.ERROR


def test_an_unmeasurable_advisory_does_not_hold_the_take(tmp_path):
    policy = CaptureQcConfig(tracking_gap_sources=(PICO,), tracking_gap_marks_bad=False)
    assert decide(fmt().check_capture(tmp_path, policy)) is QcDecision.PASSED


def test_a_sealed_container_can_be_validated_and_discarded(tmp_path):
    pending = make_container(tmp_path)
    sealed = manifest(storage_phase="SEALED")
    assert fmt().discardable_pending(tmp_path, sealed) == pending
    fmt().remove(tmp_path, sealed)
    assert not pending.exists()


def test_an_interrupted_discard_keeps_identity_until_the_data_is_gone(tmp_path, monkeypatch):
    pending = make_container(tmp_path)
    (pending / "data").mkdir()
    (pending / "data" / "row").write_text("recorded")
    removing = manifest(storage_phase="SEALED", discard_requested=True)
    _fail_once(monkeypatch, rec.shutil, "rmtree")
    with pytest.raises(OSError):
        fmt().remove(tmp_path, removing)
    assert (pending / IDENTITY_FILE).is_file()
    assert fmt().discardable_pending(tmp_path, removing) == pending
    fmt().remove(tmp_path, removing)
    assert not pending.exists()


def test_discard_never_follows_or_depends_on_an_unusable_final_destination(tmp_path):
    pending = make_container(tmp_path)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep").write_text("untouched")
    (tmp_path / "episode_0").symlink_to(foreign, target_is_directory=True)
    fmt().remove(tmp_path, manifest(storage_phase="SEALED"))
    assert not pending.exists()
    assert (foreign / "keep").read_text() == "untouched"


def test_a_disabled_freeze_gate_does_not_hold_a_human1m_take(tmp_path):
    policy = CaptureQcConfig(pose_streams=((PICO, "head_pose"),), freeze_enabled=False)
    report = fmt().check_capture(tmp_path, policy)
    assert report.outcome is Outcome.PASSED
    assert decide(report) is QcDecision.PASSED


# -- admission and open: one read per take, sources and inputs judged before anything is written --
def test_inputs_are_prepared_once_across_admission_and_open(tmp_path):
    calls = []

    def provider(m):
        calls.append(m.episode_id)
        return full_inputs()

    format_ = Human1MFormat(provider)
    assert format_.unavailable(manifest()) == []
    format_.open_recorder(context(tmp_path))
    assert calls == [EPISODE_ID]


def test_admitted_inputs_survive_a_file_replacement_and_the_next_take_rereads(tmp_path):
    source = tmp_path / "inputs.txt"
    source.write_text("head")

    def provider(m):
        return dataclasses.replace(full_inputs(), reference_view=source.read_text())

    format_ = Human1MFormat(provider)
    assert format_.unavailable(manifest()) == []
    source.write_text("side")
    # Same take: the recorder gets what admission read, not the replaced file.
    assert format_.open_recorder(context(tmp_path))._inputs.reference_view == "head"
    next_root = tmp_path / "next"
    next_root.mkdir()
    # Next take, a different episode: admission reads the replaced file.
    assert format_.unavailable(manifest(episode_id="ep-1")) == []
    assert format_.open_recorder(context(next_root, episode_id="ep-1"))._inputs.reference_view == "side"


def test_open_recorder_without_admission_still_prepares_inputs(tmp_path):
    calls = []

    def provider(m):
        calls.append(m.episode_id)
        return full_inputs()

    Human1MFormat(provider).open_recorder(context(tmp_path))
    assert calls == [EPISODE_ID]


def test_an_admission_for_another_episode_is_not_used_to_open_this_one(tmp_path):
    calls = []

    def provider(m):
        calls.append(m.episode_id)
        return full_inputs()

    format_ = Human1MFormat(provider)
    assert format_.unavailable(manifest(episode_id="ep-other")) == []
    format_.open_recorder(context(tmp_path))
    assert calls == ["ep-other", EPISODE_ID]


def test_a_refused_admission_leaves_nothing_for_a_retry_to_pick_up(tmp_path):
    inputs = [Human1MInputs()]
    calls = []

    def provider(m):
        calls.append(m.episode_id)
        return inputs[0]

    format_ = Human1MFormat(provider)
    assert format_.unavailable(manifest()) != []
    inputs[0] = full_inputs()
    # Nothing was admitted, so opening prepares afresh rather than using the refused read.
    assert isinstance(format_.open_recorder(context(tmp_path)), Human1MDataRecorder)
    assert calls == [EPISODE_ID, EPISODE_ID]


def test_a_failed_preparation_clears_the_previous_admission(tmp_path):
    outcomes = [full_inputs(), ValueError("calibration unreadable")]

    def provider(m):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    format_ = Human1MFormat(provider)
    assert format_.unavailable(manifest()) == []
    with pytest.raises(ValueError, match="unreadable"):
        format_.unavailable(manifest())
    outcomes.append(dataclasses.replace(full_inputs(), reference_view="side"))
    # The stale admission is gone, so the open reads again instead of reusing it.
    assert format_.open_recorder(context(tmp_path))._inputs.reference_view == "side"


def test_a_provider_failure_in_open_recorder_writes_nothing(tmp_path):
    def provider(m):
        raise ValueError("calibration unreadable")

    ctx = context(tmp_path)
    with pytest.raises(ValueError, match="unreadable"):
        Human1MFormat(provider).open_recorder(ctx)
    assert not ctx.pending_dir.exists()


@pytest.mark.parametrize(
    ("drop", "named"),
    [(PICO, "pico_controller source"), (MANUS, "manus_glove source"), ("head", "reference camera 'head'")],
)
def test_admission_refuses_a_manifest_lacking_a_needed_source_and_admits_nothing(tmp_path, drop, named):
    calls = []

    def provider(m):
        calls.append(m.episode_id)
        return full_inputs()

    format_ = Human1MFormat(provider)
    assert format_.unavailable(manifest(sources=declared_sources(drop=drop))) == [named]
    # Nothing was admitted, so opening the take prepares afresh.
    format_.open_recorder(context(tmp_path))
    assert calls == [EPISODE_ID, EPISODE_ID]


def test_a_directly_started_recorder_refuses_missing_sources_and_inputs_in_one_message(tmp_path):
    ctx = TakeContext(tmp_path / "p", manifest(), (glove_spec(),), video_specs())
    with pytest.raises(Human1MError, match="^missing: pico_controller source$"):
        Human1MDataRecorder(ctx, full_inputs()).start()


def test_a_directly_started_recorder_lists_input_gaps_before_source_gaps(tmp_path):
    ctx = TakeContext(tmp_path / "p", manifest(), (glove_spec(),), video_specs())
    with pytest.raises(Human1MError) as caught:
        Human1MDataRecorder(ctx, Human1MInputs()).start()
    assert str(caught.value).endswith("hand_visibility_and_confidence, pico_controller source")


def test_source_gaps_names_each_lack_in_order():
    assert source_gaps([], [], "head") == [
        "pico_controller source",
        "manus_glove source",
        "reference camera 'head'",
    ]
    assert source_gaps([PICO, MANUS], ["head"], "head") == []


def test_open_recorder_with_incomplete_inputs_writes_nothing(tmp_path):
    ctx = context(tmp_path)
    with pytest.raises(Human1MError) as caught:
        Human1MFormat(lambda m: Human1MInputs()).open_recorder(ctx)
    assert "head_camera_extrinsics" in str(caught.value)
    assert not ctx.pending_dir.exists()


def test_open_recorder_with_an_unrecorded_reference_view_writes_nothing(tmp_path):
    ctx = context(tmp_path)
    inputs = dataclasses.replace(full_inputs(), reference_view="wrist")
    with pytest.raises(Human1MError, match="reference view"):
        Human1MFormat(lambda m: inputs).open_recorder(ctx)
    assert not ctx.pending_dir.exists()


def test_admission_reads_the_manifest_sources_by_kind(tmp_path):
    # Numeric declarations count as tracking sources and video declarations as cameras, not the other way round.
    swapped = [{**d, "kind": "video" if d["kind"] == "numeric" else "numeric"} for d in declared_sources()]
    assert Human1MFormat(lambda m: full_inputs()).unavailable(manifest(sources=swapped)) == [
        "pico_controller source",
        "manus_glove source",
        "reference camera 'head'",
    ]


# -- calibration evidence, intrinsics and unavailable fields reach the service and the writer --
def test_calibration_property_is_the_inputs_provenance_for_the_service_to_keep(tmp_path):
    provenance = {"calibration_sha256": {"a.json": "ab"}, "camera_lag_taken_off_s": 0.0}
    recorder, _ = scripted(tmp_path, inputs=dataclasses.replace(full_inputs(), provenance=provenance))
    assert recorder.calibration == provenance
    # A copy, so the service cannot alter what the inputs state.
    assert recorder.calibration is not provenance


def test_calibration_property_is_none_without_provenance(tmp_path):
    recorder, _ = scripted(tmp_path)
    assert recorder.calibration is None


def test_delivery_record_no_longer_carries_provenance(tmp_path):
    provenance = {"calibration_sha256": {"a.json": "ab"}}
    recorder, _ = scripted(tmp_path, inputs=dataclasses.replace(full_inputs(), provenance=provenance))
    recorder.start()
    feed(recorder)
    recorder.seal()
    assert "provenance" not in json.loads((recorder.container / DELIVERY_FILE).read_text())


def _ego_intrinsics(**changes) -> ViewIntrinsics:
    fields = {
        "model": "pinhole",
        "parameter_names": ("fx", "fy", "cx", "cy"),
        "values": (50.0, 51.0, 32.0, 24.0),
        "width": WIDTH,
        "height": HEIGHT,
    }
    fields.update(changes)
    return ViewIntrinsics(**fields)


def _bare_inputs(**changes) -> Human1MInputs:
    """Full inputs with the calibration's own view entries removed, so the intrinsics are the only source."""
    return dataclasses.replace(full_inputs(), calibration={"extrinsics": {}}, **changes)


def test_intrinsics_become_the_views_calibration_and_a_frame_bound_feature(tmp_path):
    recorder, holder = scripted(tmp_path, inputs=_bare_inputs(intrinsics={"head": _ego_intrinsics()}))
    recorder.start()
    assert holder.shard.calibration["views"] == {
        "observation.images.main": {
            "model": "pinhole",
            "parameter_names": ["fx", "fy", "cx", "cy"],
            "intrinsics": [50.0, 51.0, 32.0, 24.0],
        },
        "observation.images.side": None,
    }
    assert holder.shard.config["calibration_features"] == {
        "camera_intrinsics/main": {"shape": [4], "frame": {"width": WIDTH, "height": HEIGHT}}
    }


def test_cameras_without_intrinsics_get_an_explicit_null_and_no_feature(tmp_path):
    recorder, holder = scripted(tmp_path, inputs=_bare_inputs())
    recorder.start()
    assert holder.shard.calibration["views"] == {"observation.images.main": None, "observation.images.side": None}
    assert "calibration_features" not in holder.shard.config
    assert holder.shard.calibration["extrinsics"] == {}


def test_intrinsics_given_both_typed_and_raw_are_refused_before_anything_is_written(tmp_path):
    inputs = _bare_inputs(intrinsics={"head": _ego_intrinsics()})
    inputs = dataclasses.replace(
        inputs, calibration={"views": {"observation.images.main": {"model": "given"}}, "extrinsics": {}}
    )
    recorder, holder = scripted(tmp_path, inputs=inputs)
    with pytest.raises(
        Human1MError, match="head: intrinsics are given both typed and in the raw calibration views"
    ):
        recorder.start()
    assert holder.shard is None and CountingEncoder.instances == []
    assert not (recorder.container / SHARD_DIR).exists()


def test_raw_calibration_views_alone_are_kept_with_their_extrinsics(tmp_path):
    raw = {"observation.images.main": {"model": "given"}, "observation.images.side": {"model": "other"}}
    inputs = dataclasses.replace(_bare_inputs(), calibration={"views": raw, "extrinsics": {"x": 1}})
    recorder, holder = scripted(tmp_path, inputs=inputs)
    recorder.start()
    assert holder.shard.calibration["views"] == raw
    assert holder.shard.calibration["extrinsics"] == {"x": 1}
    assert "calibration_features" not in holder.shard.config


def test_typed_intrinsics_and_a_raw_entry_for_another_camera_are_both_kept(tmp_path):
    inputs = _bare_inputs(intrinsics={"head": _ego_intrinsics()})
    inputs = dataclasses.replace(inputs, calibration={"views": {"observation.images.side": {"model": "raw"}}})
    recorder, holder = scripted(tmp_path, inputs=inputs)
    recorder.start()
    views = holder.shard.calibration["views"]
    assert views["observation.images.main"]["intrinsics"] == [50.0, 51.0, 32.0, 24.0]
    assert views["observation.images.side"] == {"model": "raw"}
    assert list(holder.shard.config["calibration_features"]) == ["camera_intrinsics/main"]


def test_a_raw_entry_replaces_the_null_placeholder_of_a_camera_without_typed_intrinsics(tmp_path):
    inputs = dataclasses.replace(
        _bare_inputs(), calibration={"views": {"observation.images.side": {"model": "raw"}}, "extrinsics": {}}
    )
    recorder, holder = scripted(tmp_path, inputs=inputs)
    recorder.start()
    assert holder.shard.calibration["views"] == {
        "observation.images.main": None,
        "observation.images.side": {"model": "raw"},
    }


def test_an_empty_calibration_still_gets_empty_extrinsics(tmp_path):
    recorder, holder = scripted(tmp_path, inputs=dataclasses.replace(_bare_inputs(), calibration=None))
    recorder.start()
    assert holder.shard.calibration["extrinsics"] == {}


@pytest.mark.parametrize("size", [(WIDTH + 1, HEIGHT), (WIDTH, HEIGHT + 1)])
def test_intrinsics_for_another_size_are_refused_before_anything_is_written(tmp_path, size):
    inputs = _bare_inputs(intrinsics={"head": _ego_intrinsics(width=size[0], height=size[1])})
    recorder, holder = scripted(tmp_path, inputs=inputs)
    with pytest.raises(Human1MError, match=rf"head: the intrinsics describe {size[0]}x{size[1]} pixels, .*64x48"):
        recorder.start()
    assert holder.shard is None and CountingEncoder.instances == []
    assert not (recorder.container / SHARD_DIR).exists()


def test_the_writer_is_told_which_fields_are_unavailable_in_a_stable_order(tmp_path):
    inputs = dataclasses.replace(full_inputs(), unavailable_fields=HAND_LABEL_FIELDS, hand_evidence=None)
    recorder, holder = scripted(tmp_path, inputs=inputs)
    recorder.start()
    assert holder.shard.unavailable_fields == sorted(HAND_LABEL_FIELDS)


def test_no_unavailable_fields_is_an_empty_declaration(tmp_path):
    recorder, holder = scripted(tmp_path)
    recorder.start()
    assert holder.shard.unavailable_fields == []


def test_a_take_with_unavailable_labels_delivers_rows_without_label_fields(tmp_path):
    inputs = dataclasses.replace(full_inputs(), unavailable_fields=HAND_LABEL_FIELDS, hand_evidence=None)
    recorder, holder = scripted(tmp_path, inputs=inputs)
    recorder.start()
    feed(recorder)
    recorder.seal()
    frames = holder.shard.episode.frames
    assert len(frames) == ROWS
    for frame in frames:
        assert len(frame.fields) == 6
        assert not HAND_LABEL_FIELDS & set(frame.fields)


# -- a partial declaration of the label fields is refused before anything is written --
def _partial_label_inputs() -> Human1MInputs:
    return dataclasses.replace(full_inputs(), unavailable_fields=frozenset({"left_hand_mask"}))


def test_admission_refuses_a_partial_label_declaration_even_with_evidence_supplied(tmp_path):
    format_ = Human1MFormat(lambda m: _partial_label_inputs())
    assert format_.unavailable(manifest()) == ["hand_label_fields (declare all four unavailable or none)"]
    # Nothing was admitted, so opening prepares afresh and is refused too, with nothing written.
    ctx = context(tmp_path)
    with pytest.raises(Human1MError, match="^missing: hand_label_fields"):
        format_.open_recorder(ctx)
    assert not ctx.pending_dir.exists()


def test_a_directly_started_recorder_refuses_a_partial_label_declaration_and_writes_nothing(tmp_path):
    recorder, holder = scripted(tmp_path, inputs=_partial_label_inputs())
    with pytest.raises(Human1MError, match="^missing: hand_label_fields"):
        recorder.start()
    assert holder.shard is None and CountingEncoder.instances == []
    assert not (recorder.container / SHARD_DIR).exists()


@real_writer
def test_the_take_ledger_has_a_header_and_a_legacy_ledger_is_still_read(tmp_path, real_take):
    fmt, recorder = real_take
    feed(recorder)
    consumed = recorder.seal()
    path = recorder.container / DELIVERY_FILE
    ledger = json.loads(path.read_text())
    assert (ledger["record_kind"], ledger["schema_version"]) == ("take_ledger", 1)
    assert all(isinstance(f["rule_version"], int) for f in ledger["findings"])
    ledger.pop("record_kind"), ledger.pop("schema_version")
    path.write_text(json.dumps(ledger))
    check = fmt.check_integrity(
        recorder.container, (pico_spec(), glove_spec()), video_specs(), (PICO, MANUS), consumed
    )
    assert check.outcome is Outcome.PASSED, check.issues


@real_writer
@pytest.mark.parametrize(
    "change",
    [
        {"record_kind": "converter_delivery"},
        {"schema_version": 2},
        {"schema_version": True},
        {"record_kind": None},
        {"schema_version": None},
        {"record_kind": None, "schema_version": None},
        {"record_kind": "converter_delivery", "schema_version": 2},
        {"__drop__": "record_kind"},
        {"__drop__": "schema_version"},
    ],
)
def test_a_ledger_of_another_kind_or_version_fails_integrity(tmp_path, real_take, change):
    fmt, recorder = real_take
    feed(recorder)
    consumed = recorder.seal()
    path = recorder.container / DELIVERY_FILE
    ledger = json.loads(path.read_text())
    if "__drop__" in change:
        ledger.pop(change["__drop__"])
    else:
        ledger.update(change)
    path.write_text(json.dumps(ledger))
    check = fmt.check_integrity(
        recorder.container, (pico_spec(), glove_spec()), video_specs(), (PICO, MANUS), consumed
    )
    assert check.outcome is Outcome.FAILED and any("delivery record" in i for i in check.issues)


def test_the_camera_inverse_is_computed_once_per_row_for_both_hands(tmp_path, monkeypatch):
    calls = []
    real = np.linalg.inv
    monkeypatch.setattr(np.linalg, "inv", lambda a: calls.append(1) or real(a))
    recorder, holder = scripted(tmp_path)
    recorder.start()
    feed(recorder)
    recorder.seal()
    assert len(holder.shard.episode.frames) == ROWS
    assert len(calls) == ROWS


def _glove(side: str) -> dict:
    return {"type": "glove", "manufacturer": "Manus", "side": side}


def _controller(side: str) -> dict:
    return {"type": "controller", "manufacturer": "PICO", "side": side}


def _sealed_declaration(tmp_path, confidence: dict[str, float]) -> dict:
    """What the take declared at end_shard when the label carried these per-side confidences."""
    evidence = HandEvidence({"left": 1, "right": 1}, confidence)
    inputs = dataclasses.replace(full_inputs(), hand_evidence=lambda view, continuity, sequence: evidence)
    recorder, holder = scripted(tmp_path, inputs=inputs)
    recorder.start()
    feed(recorder)
    recorder.seal()
    return holder.shard.declared["data_sources"]


@pytest.mark.parametrize(
    ("confidence", "sides"),
    [
        ({"left": 0.9, "right": 0.8}, ("left", "right")),
        ({"left": 0.0, "right": 0.8}, ("right",)),
        ({"left": 0.9, "right": 0.0}, ("left",)),
    ],
)
def test_the_hardware_is_declared_for_exactly_the_sides_that_had_joints(tmp_path, confidence, sides):
    devices = [d for s in sides for d in (_glove(s), _controller(s))]
    hands = {"type": "hardware", "devices": devices}
    assert _sealed_declaration(tmp_path, confidence) == {"hands": hands}


def test_no_declaration_is_made_when_no_hand_was_tracked(tmp_path):
    assert _sealed_declaration(tmp_path, {"left": 0.0, "right": 0.0}) is None


def _info_with(tmp_path, extensions: dict) -> Path:
    meta = tmp_path / SHARD_DIR / "meta"
    meta.mkdir(parents=True)
    path = meta / "info.json"
    path.write_text(json.dumps({"isaac_capture_extensions": extensions, "fps": 30}))
    return path


def test_a_synthetic_take_marks_each_declared_device_by_its_own_source_and_keeps_the_mock_marker(tmp_path):
    hands = {"version": 1, "hands": {"type": "hardware", "devices": [_glove("left"), _controller("left")]}}
    path = _info_with(tmp_path, {"recorded_with_mock_data": True, "data_sources": hands, "other": 1})
    attributes = {"synthetic_capture": True, "synthetic_sources": [MANUS, PICO]}
    fmt().write_attributes(tmp_path, attributes)
    once = path.read_bytes()
    marked = [{**_glove("left"), "mock": True}, {**_controller("left"), "mock": True}]
    assert json.loads(once)["isaac_capture_extensions"] == {
        "recorded_with_mock_data": True,
        "data_sources": {"version": 1, "hands": {"type": "hardware", "devices": marked}},
        "other": 1,
    }
    fmt().write_attributes(tmp_path, attributes)
    assert path.read_bytes() == once


@pytest.mark.parametrize(
    ("attributes", "glove_mock", "controller_mock"),
    [
        ({"synthetic_capture": True, "synthetic_sources": [PICO]}, False, True),
        ({"synthetic_capture": True, "synthetic_sources": [MANUS]}, True, False),
        ({"synthetic_capture": True, "synthetic_sources": ["cam"]}, False, False),
    ],
)
def test_a_device_is_marked_mock_only_when_its_own_source_was_generated(
    tmp_path, attributes, glove_mock, controller_mock
):
    hands = {"version": 1, "hands": {"type": "hardware", "devices": [_glove("left"), _controller("left")]}}
    path = _info_with(tmp_path, {"data_sources": hands})
    fmt().write_attributes(tmp_path, attributes)
    extensions = json.loads(path.read_text())["isaac_capture_extensions"]
    glove, controller = extensions["data_sources"]["hands"]["devices"]
    assert (glove["mock"], controller["mock"]) == (glove_mock, controller_mock)
    assert extensions["recorded_with_mock_data"] is True


def test_a_synthetic_take_that_names_no_sources_leaves_the_devices_unspecified(tmp_path):
    hands = {"version": 1, "hands": {"type": "hardware", "devices": [_glove("left"), _controller("left")]}}
    path = _info_with(tmp_path, {"data_sources": hands})
    fmt().write_attributes(tmp_path, {"synthetic_capture": True})
    extensions = json.loads(path.read_text())["isaac_capture_extensions"]
    assert extensions["data_sources"] == hands
    assert extensions["recorded_with_mock_data"] is True


@pytest.mark.parametrize("attributes", [{"synthetic_capture": False}, {}])
def test_a_take_not_marked_synthetic_leaves_its_declaration_unmarked(tmp_path, attributes):
    path = _info_with(tmp_path, {"data_sources": {"version": 1, "hands": {"type": "unknown"}}})
    before = path.read_bytes()
    fmt().write_attributes(tmp_path, attributes)
    assert path.read_bytes() == before


VIEW_IDS = {"head": "observation.images.main", "side": "observation.images.side"}


def _delivery(tmp_path, video_ids=VIEW_IDS) -> None:
    (tmp_path / DELIVERY_FILE).write_text(json.dumps({"video_ids": video_ids} if video_ids is not None else {}))


def _cameras(path: Path) -> dict | None:
    sources = json.loads(path.read_text())["isaac_capture_extensions"].get("data_sources") or {}
    return sources.get("cameras")


def test_a_generated_source_marks_its_camera_view_mock_and_the_others_not_mock(tmp_path):
    path = _info_with(tmp_path, {})
    _delivery(tmp_path)
    fmt().write_attributes(tmp_path, {"synthetic_capture": True, "synthetic_sources": ["side"]})
    assert _cameras(path) == {
        "observation.images.main": {"mock": False},
        "observation.images.side": {"mock": True},
    }


def test_a_take_with_no_hands_declaration_still_gets_cameras_at_version_one(tmp_path):
    path = _info_with(tmp_path, {})
    _delivery(tmp_path)
    fmt().write_attributes(tmp_path, {"synthetic_capture": True, "synthetic_sources": ["head"]})
    extensions = json.loads(path.read_text())["isaac_capture_extensions"]
    assert extensions["data_sources"] == {
        "version": 1,
        "cameras": {"observation.images.main": {"mock": True}, "observation.images.side": {"mock": False}},
    }
    assert extensions["recorded_with_mock_data"] is True


def test_cameras_join_a_hands_declaration_without_changing_it(tmp_path):
    hands = {"type": "hardware", "devices": [_glove("left")]}
    path = _info_with(tmp_path, {"data_sources": {"version": 1, "hands": hands}})
    _delivery(tmp_path)
    fmt().write_attributes(tmp_path, {"synthetic_capture": True, "synthetic_sources": [MANUS]})
    sources = json.loads(path.read_text())["isaac_capture_extensions"]["data_sources"]
    assert sources["hands"] == {"type": "hardware", "devices": [{**_glove("left"), "mock": True}]}
    assert sources["cameras"] == {
        "observation.images.main": {"mock": False},
        "observation.images.side": {"mock": False},
    }


@pytest.mark.parametrize("video_ids", [None, {}, ["head"]])
def test_no_cameras_are_written_when_the_delivery_record_maps_no_views(tmp_path, video_ids):
    path = _info_with(tmp_path, {})
    _delivery(tmp_path, video_ids)
    fmt().write_attributes(tmp_path, {"synthetic_capture": True, "synthetic_sources": ["head"]})
    assert _cameras(path) is None


def test_no_cameras_are_written_without_a_delivery_record(tmp_path):
    path = _info_with(tmp_path, {})
    fmt().write_attributes(tmp_path, {"synthetic_capture": True, "synthetic_sources": ["head"]})
    assert _cameras(path) is None


@pytest.mark.parametrize(
    "attributes", [{"synthetic_capture": True}, {"synthetic_capture": True, "synthetic_sources": "head"}]
)
def test_no_cameras_are_written_when_the_take_names_no_generated_sources(tmp_path, attributes):
    path = _info_with(tmp_path, {})
    _delivery(tmp_path)
    fmt().write_attributes(tmp_path, attributes)
    assert _cameras(path) is None


@pytest.mark.parametrize("attributes", [{"synthetic_capture": False, "synthetic_sources": ["head"]}, {}])
def test_a_take_not_marked_synthetic_gets_no_cameras(tmp_path, attributes):
    path = _info_with(tmp_path, {})
    _delivery(tmp_path)
    before = path.read_bytes()
    fmt().write_attributes(tmp_path, attributes)
    assert path.read_bytes() == before


def test_marking_cameras_again_changes_nothing(tmp_path):
    path = _info_with(tmp_path, {})
    _delivery(tmp_path)
    attributes = {"synthetic_capture": True, "synthetic_sources": ["head"]}
    fmt().write_attributes(tmp_path, attributes)
    once = path.read_bytes()
    fmt().write_attributes(tmp_path, attributes)
    assert path.read_bytes() == once
