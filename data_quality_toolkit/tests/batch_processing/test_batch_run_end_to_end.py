# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
import os
import pathlib
import re
import shutil
import threading
from concurrent.futures import Future

import pytest
from batch_support import FakeStream, Recorder, make_episode, make_registry, quiet_progress
from data_quality_toolkit.batch_processing import runner as runner_module
from data_quality_toolkit.batch_processing.app import (
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_PROBLEMS,
    EXIT_USAGE,
    RunSettings,
    exit_code,
    new_run_id,
    resume_run,
    saved_profile,
    start_run,
)
from data_quality_toolkit.batch_processing.artifacts import ArtifactStore
from data_quality_toolkit.batch_processing.episodes import scan
from data_quality_toolkit.batch_processing.planner import build_plan
from data_quality_toolkit.batch_processing.progress import Progress
from data_quality_toolkit.batch_processing.registry import ProcessUnavailable, Registry
from data_quality_toolkit.batch_processing.runner import JobState, Runner
from data_quality_toolkit.batch_processing.runstate import EVENT_LOG, EventLog, run_dir, run_lock
from data_quality_toolkit.batch_processing.summary import _result_of, build_summary
from sdk_support import Ep, write_shard

OUTCOMES = ("produced", "reused", "unavailable", "failed")


class InterruptWhen(Progress):
    """A progress display that raises KeyboardInterrupt once, the first time its condition holds."""

    def __init__(self, condition, before=None):
        super().__init__(FakeStream(False), interval=0)
        self.condition = condition
        self.before = before
        self.fired = False

    def run(self, counts, *, final=False):
        super().run(counts, final=final)
        if not final and not self.fired and self.condition(counts):
            self.fired = True
            if self.before is not None:
                self.before()
            raise KeyboardInterrupt


def summary_of(work, run_id):
    return json.loads((run_dir(work, run_id) / "summary.json").read_text())


def tree(tmp_path, names=("e1", "e2", "e3"), **kwargs):
    root = tmp_path / "recordings"
    for name in names:
        make_episode(root / name, **kwargs)
    return root


def go(tmp_path, root, targets, recorder=None, registry=None, run_id="r1", **kwargs):
    recorder = recorder or Recorder()
    registry = registry or make_registry(recorder)
    kwargs.setdefault("progress", quiet_progress())
    code, message = start_run(root, tmp_path / "work", targets, registry, run_id=run_id, **kwargs)
    return code, message, recorder


def test_dependencies_run_once_and_a_second_run_reuses_everything(tmp_path):
    root = tree(tmp_path)
    code, message, recorder = go(tmp_path, root, ["top"], settings=RunSettings(workers=3))
    assert code == EXIT_OK and "complete" in message
    for process in ("base", "mid", "top"):
        assert recorder.count(process) == 3
    summary = summary_of(tmp_path / "work", "r1")
    assert summary["outcomes"] == {"produced": 9, "reused": 0, "unavailable": 0, "failed": 0, "unsettled": 0}
    assert summary["targets"] == ["top"] and sorted(summary["episodes"]) == ["e1", "e2", "e3"]
    assert summary["episodes"]["e1"]["jobs"]["top"]["requested"] is True
    assert summary["episodes"]["e1"]["jobs"]["base"]["requested"] is False
    assert summary["processes"]["mid"]["jobs"] == 3 and summary["processes"]["mid"]["bytes_published"] > 0

    code, _, _ = go(tmp_path, root, ["top"], recorder=recorder, run_id="r2")
    assert code == EXIT_OK and len(recorder.calls) == 9
    again = summary_of(tmp_path / "work", "r2")
    assert again["outcomes"]["reused"] == 9 and again["processes"]["base"]["reused"] == 3


def test_changing_a_downstream_option_reruns_only_that_process_and_its_dependents(tmp_path):
    root = tree(tmp_path, ("e1", "e2"))
    _, _, recorder = go(tmp_path, root, ["top"])
    go(tmp_path, root, ["top"], recorder=recorder, run_id="r2", overrides={"mid": {"mode": "z"}})
    assert recorder.count("base") == 2 and recorder.count("mid") == 4 and recorder.count("top") == 4
    outcomes = summary_of(tmp_path / "work", "r2")["episodes"]["e1"]["jobs"]
    assert [outcomes[p]["outcome"] for p in ("base", "mid", "top")] == ["reused", "produced", "produced"]


def test_acceptance_missing_evidence_interrupt_resume_and_reuse(tmp_path):
    root = tmp_path / "recordings"
    make_episode(root / "e1", video=True)
    make_episode(root / "e2")  # no video: the dependent cannot run
    make_episode(root / "e3", video=True)
    recorder = Recorder()
    registry = make_registry(recorder)
    stop = InterruptWhen(lambda c: c.jobs_settled >= 3)
    code, message, _ = go(
        tmp_path, root, ["after_video", "top"], recorder, registry, progress=stop, settings=RunSettings(workers=1)
    )
    assert code == EXIT_INTERRUPTED and "interrupted" in message
    interrupted = summary_of(tmp_path / "work", "r1")
    assert interrupted["status"] == "interrupted" and interrupted["outcomes"]["unsettled"] > 0
    assert set(interrupted["scan"]) == {"folders_visited", "episodes", "unreadable", "conflicts"}

    code, _ = resume_run("r1", tmp_path / "work", registry, progress=quiet_progress(), settings=RunSettings(1))
    assert code == EXIT_OK
    done = summary_of(tmp_path / "work", "r1")
    assert sorted(done["episodes"]) == ["e1", "e2", "e3"] and done["outcomes"]["unsettled"] == 0
    e2 = done["episodes"]["e2"]["jobs"]
    assert e2["video"]["outcome"] == "unavailable" and e2["video"]["reason"] == "no video recorded"
    assert e2["after_video"]["outcome"] == "unavailable" and "prerequisite video" in e2["after_video"]["reason"]
    # The upstream product of the episode lacking evidence survives, and no job ran twice.
    assert e2["top"]["outcome"] == "produced"
    assert len(recorder.calls) == len(set(recorder.calls))
    assert ("after_video", "e2") not in recorder.calls and ("video", "e2") not in recorder.calls

    ran = len(recorder.calls)
    code, _, _ = go(tmp_path, root, ["after_video", "top"], recorder, registry, run_id="r2")
    assert code == EXIT_OK and len(recorder.calls) == ran
    assert summary_of(tmp_path / "work", "r2")["outcomes"]["produced"] == 0


def test_a_raising_job_fails_alone_and_its_dependents_are_unavailable_without_running(tmp_path):
    root = tree(tmp_path)
    recorder = Recorder()

    def boom(context):
        if context.episode.episode_id == "e2":
            raise RuntimeError("boom")

    recorder.hooks["mid"] = boom
    code, _, _ = go(tmp_path, root, ["top"], recorder, settings=RunSettings(workers=2))
    assert code == EXIT_PROBLEMS
    summary = summary_of(tmp_path / "work", "r1")
    assert summary["status"] == "failed"
    jobs = summary["episodes"]["e2"]["jobs"]
    assert jobs["mid"]["outcome"] == "failed" and "RuntimeError: boom" in jobs["mid"]["reason"]
    assert jobs["top"]["outcome"] == "unavailable" and jobs["top"]["reason"] == "prerequisite mid failed"
    assert ("top", "e2") not in recorder.calls
    for other in ("e1", "e3"):
        assert summary["episodes"][other]["jobs"]["top"]["outcome"] == "produced"


def test_resume_keeps_a_recorded_failure_and_ignores_events_for_other_keys(tmp_path):
    root = tree(tmp_path, ("e1",))
    recorder = Recorder()
    recorder.hooks["base"] = lambda c: (_ for _ in ()).throw(RuntimeError("once"))
    go(tmp_path, root, ["mid"], recorder)
    before = len(recorder.calls)
    log = run_dir(tmp_path / "work", "r1") / EVENT_LOG
    with log.open("a") as handle:  # noise a resume must ignore: a start record and a record for a stale key
        handle.write(json.dumps({"type": "job_start", "episode": "e1", "process": "base"}) + "\n")
        handle.write(
            json.dumps(
                {"type": "job_end", "episode": "e1", "process": "mid", "key": "stale", "outcome": "produced"}
            )
            + "\n"
        )
    code, _ = resume_run("r1", tmp_path / "work", make_registry(recorder), progress=quiet_progress())
    assert code == EXIT_PROBLEMS and len(recorder.calls) == before
    jobs = summary_of(tmp_path / "work", "r1")["episodes"]["e1"]["jobs"]
    assert jobs["base"]["outcome"] == "failed" and "once" in jobs["base"]["reason"]
    assert jobs["mid"]["outcome"] == "unavailable"


def test_retries_are_recorded_and_not_counted_in_the_denominator(tmp_path):
    root = tree(tmp_path, ("e1", "e2"))
    recorder = Recorder()
    attempts = {"n": 0}

    def flaky(context):
        if context.episode.episode_id == "e1":
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RuntimeError("transient")

    recorder.hooks["base"] = flaky
    stream = FakeStream(False)
    code, _, _ = go(
        tmp_path, root, ["base"], recorder, progress=Progress(stream, interval=0), settings=RunSettings(1, 2)
    )
    assert code == EXIT_OK
    summary = summary_of(tmp_path / "work", "r1")
    assert summary["episodes"]["e1"]["jobs"]["base"]["attempts"] == 3
    assert recorder.count("base") == 4
    final = [line for line in stream.getvalue().splitlines() if "Processing" in line][-1]
    assert "2/2 jobs settled" in final and "2 produced" in final


def test_a_retries_budget_is_exhausted_into_a_failure(tmp_path):
    root = tree(tmp_path, ("e1",))
    recorder = Recorder()
    recorder.hooks["solo"] = lambda c: (_ for _ in ()).throw(ValueError("always"))
    code, _, _ = go(tmp_path, root, ["solo"], recorder, settings=RunSettings(1, 1))
    assert code == EXIT_PROBLEMS and recorder.count("solo") == 2
    job = summary_of(tmp_path / "work", "r1")["episodes"]["e1"]["jobs"]["solo"]
    assert job["outcome"] == "failed" and job["attempts"] == 2


def test_process_unavailable_is_not_a_failure(tmp_path):
    root = tree(tmp_path, ("e1",))
    recorder = Recorder()

    def missing(context):
        raise ProcessUnavailable("no gyro")

    recorder.hooks["solo"] = missing
    code, _, _ = go(tmp_path, root, ["solo"], recorder)
    assert code == EXIT_OK
    job = summary_of(tmp_path / "work", "r1")["episodes"]["e1"]["jobs"]["solo"]
    assert job["outcome"] == "unavailable" and job["reason"] == "no gyro"


def test_a_process_that_publishes_a_missing_payload_fails(tmp_path):
    from data_quality_toolkit.batch_processing.registry import Payload, ProcessDefinition, ProcessResult

    registry = Registry(
        (ProcessDefinition("liar", "1", "s", lambda c: ProcessResult((Payload("absent.txt", "text"),))),)
    )
    code, _, _ = go(tmp_path, tree(tmp_path, ("e1",)), ["liar"], registry=registry)
    assert code == EXIT_PROBLEMS
    reason = summary_of(tmp_path / "work", "r1")["episodes"]["e1"]["jobs"]["liar"]["reason"]
    assert "was not written" in reason
    assert list((tmp_path / "work" / "staging").iterdir()) == []


def interrupted_run(tmp_path, recorder):
    root = tree(tmp_path)
    stop = InterruptWhen(lambda c: c.jobs_settled >= 2)
    code, _, _ = go(tmp_path, root, ["mid"], recorder, progress=stop, settings=RunSettings(workers=1))
    assert code == EXIT_INTERRUPTED
    return root


def test_resume_after_an_interrupt_finishes_only_outstanding_jobs(tmp_path):
    recorder = Recorder()
    interrupted_run(tmp_path, recorder)
    first = len(recorder.calls)
    assert 0 < first < 6
    code, message = resume_run("r1", tmp_path / "work", make_registry(recorder), progress=quiet_progress())
    assert code == EXIT_OK and "complete" in message
    assert len(recorder.calls) == 6 and len(set(recorder.calls)) == 6
    assert summary_of(tmp_path / "work", "r1")["outcomes"]["produced"] == 6


def test_resume_after_a_deleted_artifact_requeues_it(tmp_path):
    root = tree(tmp_path, ("e1",))
    recorder = Recorder()
    go(tmp_path, root, ["mid"], recorder)
    summary = summary_of(tmp_path / "work", "r1")
    shutil.rmtree(summary["episodes"]["e1"]["jobs"]["base"]["artifact"])
    code, _ = resume_run("r1", tmp_path / "work", make_registry(recorder), progress=quiet_progress())
    assert code == EXIT_OK
    assert recorder.count("base") == 2 and recorder.count("mid") == 1


def touch_data(shard):
    """Change the shard's data file as far as its revision is concerned (a later modification time)."""
    data = next((shard / "data").rglob("*.parquet"))
    stat = data.stat()
    os.utime(data, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))


@pytest.mark.parametrize("damage", ["modify", "remove"])
def test_resume_with_a_changed_shard_fails_the_episodes_jobs_with_the_reason(tmp_path, damage):
    recorder = Recorder()
    root = interrupted_run(tmp_path, recorder)
    done_before = set(recorder.calls)
    if damage == "modify":
        touch_data(root / "e3")
    else:
        shutil.move(root / "e3", tmp_path / "moved")
    code, _ = resume_run("r1", tmp_path / "work", make_registry(recorder), progress=quiet_progress())
    assert code == EXIT_PROBLEMS
    jobs = summary_of(tmp_path / "work", "r1")["episodes"]["e3"]["jobs"]
    assert jobs["base"]["outcome"] == "failed"
    assert jobs["base"]["reason"].startswith("source changed since the run was planned: ")
    assert not any(e == "e3" for _, e in set(recorder.calls) - done_before)


def test_resume_with_a_changed_process_revision_is_refused(tmp_path):
    root = tree(tmp_path, ("e1",))
    recorder = Recorder()
    go(tmp_path, root, ["mid"], recorder)
    code, message = resume_run(
        "r1", tmp_path / "work", make_registry(recorder, {"mid": "mid-2"}), progress=quiet_progress()
    )
    assert code == EXIT_USAGE and "other revisions of: mid" in message
    gone = Registry((make_registry(recorder).get("base"),))
    code, message = resume_run("r1", tmp_path / "work", gone, progress=quiet_progress())
    assert code == EXIT_USAGE and "mid" in message


def test_resume_refuses_a_missing_run_and_a_tampered_manifest_and_a_locked_run(tmp_path):
    recorder = Recorder()
    registry = make_registry(recorder)
    code, message = resume_run("nope", tmp_path / "work", registry, progress=quiet_progress())
    assert code == EXIT_USAGE and "cannot be resumed" in message
    go(tmp_path, tree(tmp_path, ("e1",)), ["base"], recorder)
    manifest_path = run_dir(tmp_path / "work", "r1") / "run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_path.write_text(json.dumps({**manifest, "targets": ["ghost"]}))
    code, message = resume_run("r1", tmp_path / "work", registry, progress=quiet_progress())
    assert code == EXIT_USAGE and "ghost" in message
    for malformed in ([], {key: value for key, value in manifest.items() if key != "targets"}):
        manifest_path.write_text(json.dumps(malformed))
        code, message = resume_run("r1", tmp_path / "work", registry, progress=quiet_progress())
        assert code == EXIT_USAGE and "cannot be resumed" in message
    manifest_path.write_text(json.dumps(manifest))
    root = tmp_path / "recordings"
    with run_lock(run_dir(tmp_path / "work", "r1")):
        code, message = resume_run("r1", tmp_path / "work", registry, progress=quiet_progress())
        assert code == EXIT_USAGE and "already in progress" in message
        code, message, _ = go(tmp_path, root, ["base"], recorder)
        assert code == EXIT_USAGE and "already in progress" in message


def test_start_run_rejects_bad_requests_before_scanning(tmp_path):
    root = tree(tmp_path, ("e1",))
    recorder = Recorder()
    code, message, _ = go(tmp_path, root, ["nope"], recorder)
    assert code == EXIT_USAGE and "unknown process" in message
    code, message, _ = go(tmp_path, root, ["base"], recorder, overrides={"base": {"scale": "x"}})
    assert code == EXIT_USAGE and "must be int" in message
    code, message, _ = go(tmp_path, root, ["base"], recorder, overrides={"mid": {}})
    assert code == EXIT_USAGE and "not part of this run" in message
    assert not (tmp_path / "work").exists()


def test_start_run_empty_scan_and_existing_run_id(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    code, message, _ = go(tmp_path, empty, ["base"])
    assert code == EXIT_USAGE and "no episodes found" in message and "egocap-to-human1m" in message
    code, message, _ = go(tmp_path, tmp_path / "missing", ["base"])
    assert code == EXIT_USAGE and "not a directory" in message
    root = tree(tmp_path, ("e1",))
    assert go(tmp_path, root, ["base"])[0] == EXIT_OK
    code, message, _ = go(tmp_path, root, ["base"])
    assert code == EXIT_USAGE and "already exists" in message


def test_an_unreadable_shard_makes_the_run_incomplete_discovery(tmp_path):
    root = tmp_path / "recordings"
    make_episode(root / "good")
    make_episode(root / "zbad")
    (root / "zbad" / "meta" / "info.json").write_text("{")
    code, _, _ = go(tmp_path, root, ["base"])
    assert code == EXIT_PROBLEMS
    summary = summary_of(tmp_path / "work", "r1")
    assert summary["status"] == "incomplete_discovery" and summary["outcomes"]["produced"] == 1
    assert [u["path"] for u in summary["scan"]["unreadable"]] == [str(root / "zbad")]


def test_the_work_directory_inside_the_tree_is_not_ingested(tmp_path):
    root = tree(tmp_path, ("e1",))
    work = root / "work"
    code, _ = start_run(root, work, ["base"], make_registry(Recorder()), run_id="r1", progress=quiet_progress())
    assert code == EXIT_OK
    make_episode(work / "copy")
    found = start_run(root, work, ["base"], make_registry(Recorder()), run_id="r2", progress=quiet_progress())
    assert found[0] == EXIT_OK
    assert list(summary_of(work, "r2")["episodes"]) == ["e1"]


def test_exit_codes_and_run_ids():
    assert exit_code({"status": "complete"}) == EXIT_OK
    for status in ("failed", "unsettled", "incomplete_discovery"):
        assert exit_code({"status": status}) == EXIT_PROBLEMS
    assert exit_code({"status": "interrupted"}) == EXIT_INTERRUPTED
    assert re.fullmatch(r"run-\d{8}-\d{6}", new_run_id())


def test_start_run_without_a_run_id_uses_the_start_time(tmp_path):
    code, message = start_run(
        tree(tmp_path, ("e1",)), tmp_path / "work", ["base"], make_registry(Recorder()), progress=quiet_progress()
    )
    assert code == EXIT_OK and "run-" in message


def test_summary_status_precedence_and_per_process_stats(tmp_path):
    make_episode(tmp_path / "d" / "e1")
    plan = build_plan(scan(tmp_path / "d").episodes, make_registry(Recorder()), ["mid"])
    base, mid = plan.jobs["e1"]
    states = {base.ident: JobState("produced", 1, None, base.key, "a", 1.5, 10)}
    unsettled = build_summary("x", plan, states, {}, interrupted=False)
    assert unsettled["status"] == "unsettled" and unsettled["outcomes"]["unsettled"] == 1
    assert unsettled["episodes"]["e1"]["jobs"]["mid"]["outcome"] == "unsettled"
    states[mid.ident] = JobState("failed", 1, "r", mid.key)
    assert (
        build_summary("x", plan, states, {"unreadable": [{"path": "p"}]}, interrupted=False)["status"] == "failed"
    )
    states[mid.ident] = JobState("reused", 0, None, mid.key, "b", 0.25, 5)
    scanned = build_summary("x", plan, states, {"unreadable": [{"path": "p"}]}, interrupted=False)
    assert scanned["status"] == "incomplete_discovery"
    assert build_summary("x", plan, states, {}, interrupted=True)["status"] == "interrupted"
    complete = build_summary("x", plan, states, {}, interrupted=False)
    assert complete["status"] == "complete"
    assert complete["processes"]["base"]["wall_seconds"] == 1.5
    assert complete["processes"]["mid"]["reused"] == 1 and complete["processes"]["mid"]["bytes_published"] == 5


def plan_for(tmp_path, targets, recorder=None):
    root = tree(tmp_path, ("e1",))
    registry = make_registry(recorder or Recorder())
    return build_plan(scan(root).episodes, registry, targets), registry


def runner_for(tmp_path, registry, **kwargs):
    log = EventLog(tmp_path / "w" / "events.jsonl")
    return Runner(registry, ArtifactStore(tmp_path / "w"), log, quiet_progress(), **kwargs), log


def test_a_job_whose_prerequisite_never_settles_stays_unsettled(tmp_path):
    plan, registry = plan_for(tmp_path, ["solo"])
    job = plan.jobs["e1"][0]
    ghost = dataclasses.replace(job, requires=("ghost",))
    plan = dataclasses.replace(plan, jobs={"e1": (ghost,)})
    runner, log = runner_for(tmp_path, registry)
    result = runner.run(plan)
    log.close()
    assert result.states == {} and not result.interrupted


def test_a_settled_product_that_no_longer_verifies_is_run_again(tmp_path):
    recorder = Recorder()
    plan, registry = plan_for(tmp_path, ["mid"], recorder)
    base = plan.jobs["e1"][0]
    runner, log = runner_for(tmp_path, registry)
    result = runner.run(plan, {base.ident: JobState("produced", 1, None, base.key)})
    log.close()
    assert recorder.calls == [("base", "e1"), ("mid", "e1")]
    assert {s.outcome for s in result.states.values()} == {"produced"}


def test_interrupt_cancels_work_that_never_started(tmp_path, monkeypatch):
    class StuckPool:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, *args):
            return Future()

        def shutdown(self, wait=True):
            pass

    monkeypatch.setattr(runner_module, "ThreadPoolExecutor", StuckPool)
    plan, registry = plan_for(tmp_path, ["solo"])
    runner, log = runner_for(tmp_path, registry)
    runner.progress = InterruptWhen(lambda c: True)
    result = runner.run(plan)
    log.close()
    assert result.interrupted and result.states == {}


def test_a_job_running_at_interrupt_that_then_fails_is_not_retried(tmp_path):
    root = tree(tmp_path, ("e1",))
    recorder = Recorder()
    release = threading.Event()

    def wait_then_fail(context):
        release.wait(5)
        raise RuntimeError("late failure")

    recorder.hooks["solo"] = wait_then_fail
    stop = InterruptWhen(lambda c: bool(c.active), before=release.set)
    code, _, _ = go(tmp_path, root, ["solo"], recorder, progress=stop, settings=RunSettings(1, 2))
    assert code == EXIT_INTERRUPTED and recorder.count("solo") == 1
    job = summary_of(tmp_path / "work", "r1")["episodes"]["e1"]["jobs"]["solo"]
    assert job["outcome"] == "failed" and job["attempts"] == 1


def test_progress_denominators_are_fixed_and_the_final_line_matches_the_summary(tmp_path):
    root = tree(tmp_path)
    recorder = Recorder()
    recorder.hooks["mid"] = lambda c: (
        (_ for _ in ()).throw(RuntimeError("x")) if c.episode.episode_id == "e2" else None
    )
    stream = FakeStream(False)
    go(tmp_path, root, ["top"], recorder, progress=Progress(stream, interval=0), settings=RunSettings(2))
    lines = [line for line in stream.getvalue().splitlines() if "Processing" in line]
    assert len({re.search(r"/(\d+) episodes", ln).group(1) for ln in lines}) == 1
    assert len({re.search(r"/(\d+) jobs", ln).group(1) for ln in lines}) == 1
    summary = summary_of(tmp_path / "work", "r1")
    final = lines[-1]
    assert f"{sum(summary['outcomes'][o] for o in OUTCOMES)}/9 jobs settled" in final
    for outcome in OUTCOMES:
        assert f"{summary['outcomes'][outcome]} {outcome}" in final
    assert "Plan  base → mid → top" in stream.getvalue()


def duplicate_delivery(tmp_path):
    """Two shards whose episodes both carry the id ``dup``."""
    root = tmp_path / "pool"
    first = write_shard(root / "one", [Ep("dup")])
    second = write_shard(root / "two", [Ep("dup"), Ep("fine")])
    return root, first, second


def test_duplicate_episode_ids_are_refused_before_anything_runs(tmp_path):
    root, first, second = duplicate_delivery(tmp_path)
    code, message, recorder = go(tmp_path, root, ["base"])
    assert code == EXIT_USAGE and "ambiguous episode ids" in message and "dup" in message
    assert str(first) in message and str(second) in message and "--delivery-version" in message
    assert recorder.calls == []
    assert not run_dir(tmp_path / "work", "r1").exists()


def test_build_plan_rejects_episodes_sharing_an_id(tmp_path):
    root, _, _ = duplicate_delivery(tmp_path)
    refs = scan(root).episodes
    with pytest.raises(ValueError, match="ambiguous episode ids: dup$"):
        build_plan(refs, make_registry(Recorder()), ["base"])


def test_resume_refuses_a_hand_edited_manifest_with_duplicate_ids(tmp_path):
    recorder = Recorder()
    registry = make_registry(recorder)
    go(tmp_path, tree(tmp_path, ("e1", "e2")), ["base"], recorder)
    manifest_path = run_dir(tmp_path / "work", "r1") / "run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["episodes"][1]["locator"]["episode_id"] = manifest["episodes"][0]["episode_id"]
    manifest_path.write_text(json.dumps(manifest))
    code, message = resume_run("r1", tmp_path / "work", registry, progress=quiet_progress())
    assert code == EXIT_USAGE and "ambiguous episode ids: e1" in message
    assert recorder.count("base") == 2


def edit_chunk(episode):
    """Rewrite the shard's data file with other content, as a producer replacing the delivery would."""
    data = next((episode / "data").rglob("*.parquet"))
    data.write_bytes(data.read_bytes() + b"\0")


def test_an_edited_data_file_reruns_that_episode_and_reuses_the_untouched_one(tmp_path):
    root = tree(tmp_path, ("e1", "e2"))
    revision = scan(root).episodes[0].revision
    _, _, recorder = go(tmp_path, root, ["mid"])
    edit_chunk(root / "e1")
    assert scan(root).episodes[0].revision != revision
    code, _, _ = go(tmp_path, root, ["mid"], recorder=recorder, run_id="r2")
    assert code == EXIT_OK
    assert recorder.count("base") == 3 and recorder.count("mid") == 3
    jobs = summary_of(tmp_path / "work", "r2")["episodes"]
    assert [jobs["e1"]["jobs"][p]["outcome"] for p in ("base", "mid")] == ["produced", "produced"]
    assert [jobs["e2"]["jobs"][p]["outcome"] for p in ("base", "mid")] == ["reused", "reused"]


def test_resume_after_a_data_edit_fails_outstanding_jobs_with_the_source_changed_reason(tmp_path):
    recorder = Recorder()
    root = interrupted_run(tmp_path, recorder)
    edit_chunk(root / "e3")
    code, _ = resume_run("r1", tmp_path / "work", make_registry(recorder), progress=quiet_progress())
    assert code == EXIT_PROBLEMS
    jobs = summary_of(tmp_path / "work", "r1")["episodes"]["e3"]["jobs"]
    assert jobs["base"]["outcome"] == "failed"
    assert jobs["base"]["reason"].startswith("source changed since the run was planned: ")
    assert ("base", "e3") not in recorder.calls


def liar_registry(omit):
    from data_quality_toolkit.batch_processing.registry import Payload, ProcessDefinition, ProcessResult

    def body(context):
        (context.output_dir / "a.txt").write_text("a")
        return ProcessResult((Payload("a.txt", "text"),))

    return Registry((ProcessDefinition("liar", "1", "s", body, outputs=("text", omit)),))


def test_a_process_that_omits_a_declared_output_fails_and_publishes_nothing(tmp_path):
    code, _, _ = go(tmp_path, tree(tmp_path, ("e1",)), ["liar"], registry=liar_registry("table"))
    assert code == EXIT_PROBLEMS
    job = summary_of(tmp_path / "work", "r1")["episodes"]["e1"]["jobs"]["liar"]
    assert job["outcome"] == "failed" and "declared outputs: table" in job["reason"]
    assert list((tmp_path / "work" / "artifacts").rglob("manifest.json")) == []
    assert list((tmp_path / "work" / "staging").iterdir()) == []


def test_a_same_size_corrupted_artifact_is_rerun_and_republished(tmp_path):
    root = tree(tmp_path, ("e1",))
    _, _, recorder = go(tmp_path, root, ["base"])
    artifact = summary_of(tmp_path / "work", "r1")["episodes"]["e1"]["jobs"]["base"]["artifact"]
    payload = pathlib.Path(artifact) / "base.txt"
    good = payload.read_bytes()
    payload.write_bytes(bytes([good[0] ^ 1]) + good[1:])
    code, _, _ = go(tmp_path, root, ["base"], recorder=recorder, run_id="r2")
    assert code == EXIT_OK and recorder.count("base") == 2
    assert summary_of(tmp_path / "work", "r2")["episodes"]["e1"]["jobs"]["base"]["outcome"] == "produced"
    assert payload.read_bytes() == good


class Watch(InterruptWhen):
    """An interrupting progress display that remembers the episode counts it was shown."""

    def __init__(self, condition=lambda c: False):
        super().__init__(condition)
        self.seen = []

    def run(self, counts, *, final=False):
        self.seen.append(counts.episodes_settled)
        super().run(counts, final=final)


def episodes_settled_in(summary):
    return sum(all(j["outcome"] != "unsettled" for j in e["jobs"].values()) for e in summary["episodes"].values())


def test_episodes_settled_matches_the_summary_on_mixed_outcomes(tmp_path):
    root = tree(tmp_path, video=())
    recorder = Recorder()
    recorder.hooks["mid"] = lambda c: (
        (_ for _ in ()).throw(RuntimeError("x")) if c.episode.episode_id == "e2" else None
    )
    watch = Watch()
    go(tmp_path, root, ["top", "after_video"], recorder, progress=watch, settings=RunSettings(2))
    summary = summary_of(tmp_path / "work", "r1")
    outcomes = {j["outcome"] for e in summary["episodes"].values() for j in e["jobs"].values()}
    assert {"produced", "failed", "unavailable"} <= outcomes
    assert watch.seen[-1] == episodes_settled_in(summary) == 3
    assert watch.seen == sorted(watch.seen) and max(watch.seen) <= 3


def test_episodes_settled_matches_the_summary_after_an_interrupt_and_on_resume(tmp_path):
    root = tree(tmp_path)
    recorder = Recorder()
    watch = Watch(lambda c: c.jobs_settled >= 4)
    go(tmp_path, root, ["top"], recorder, progress=watch, settings=RunSettings(1))
    partial = summary_of(tmp_path / "work", "r1")
    assert partial["status"] == "interrupted" and 0 < episodes_settled_in(partial) < 3
    assert watch.seen[-1] == episodes_settled_in(partial)
    resumed = Watch()
    code, _ = resume_run("r1", tmp_path / "work", make_registry(recorder), progress=resumed)
    assert code == EXIT_OK
    # The first display already counts the episodes settled before the resume; the last counts all of them.
    assert resumed.seen[0] == episodes_settled_in(partial)
    assert resumed.seen[-1] == episodes_settled_in(summary_of(tmp_path / "work", "r1")) == 3


def test_unfinished_jobs_are_tracked_per_episode(tmp_path):
    plan, registry = plan_for(tmp_path, ["solo"])
    runner, log = runner_for(tmp_path, registry)
    assert runner.run(plan).unfinished == {}
    job = plan.jobs["e1"][0]
    ghost = dataclasses.replace(job, process="late", requires=("ghost",))
    stuck = dataclasses.replace(plan, jobs={"e1": (ghost, job)})
    result = runner.run(stuck, {})
    log.close()
    assert result.unfinished == {"e1": 1} and list(result.states) == [job.ident]


@pytest.mark.parametrize("where", ["inside", "equal", "around"])
def test_a_work_directory_overlapping_a_delivered_shard_is_refused_and_nothing_is_written(tmp_path, where):
    root = tree(tmp_path, ("e1",))
    episode = root / "e1"
    work = {"inside": episode / "work", "equal": episode, "around": tmp_path}[where]
    before = sorted(p for p in tmp_path.rglob("*"))
    code, message = start_run(root, work, ["base"], make_registry(Recorder()), progress=quiet_progress())
    assert code == EXIT_USAGE
    # A work dir equal to the shard prunes it from the scan, so that case reports an empty scan instead.
    expected = {
        "around": "is, or contains, the delivery",
        "inside": "overlaps a delivered shard",
        "equal": "no episodes found",
    }
    assert expected[where] in message
    assert sorted(p for p in tmp_path.rglob("*")) == before


def test_resume_from_another_working_directory_finds_episodes_given_relative_paths(tmp_path, monkeypatch):
    recorder = Recorder()
    root = tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    stop = InterruptWhen(lambda c: c.jobs_settled >= 2)
    code, _ = start_run(
        pathlib.Path("recordings"),
        pathlib.Path("work"),
        ["mid"],
        make_registry(recorder),
        run_id="r1",
        progress=stop,
        settings=RunSettings(workers=1),
    )
    assert code == EXIT_INTERRUPTED
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    code, _ = resume_run("r1", pathlib.Path("..") / "work", make_registry(recorder), progress=quiet_progress())
    assert code == EXIT_OK
    assert summary_of(tmp_path / "work", "r1")["outcomes"]["produced"] == 6
    assert root.is_dir()


@pytest.mark.parametrize("text", ["[]", "3", "null", '{"profile": 3}'])
def test_saved_profile_is_none_when_the_run_manifest_is_not_an_object_with_a_profile(tmp_path, text):
    directory = run_dir(tmp_path, "r1")
    directory.mkdir(parents=True)
    (directory / "run.json").write_text(text)
    assert saved_profile("r1", tmp_path) is None


@pytest.mark.parametrize(
    "text", ["[]", '{"metadata": null}', '{"metadata": [1]}', '{"metadata": {"status": "ok", "x": 1}}']
)
def test_result_of_tolerates_a_manifest_or_metadata_of_the_wrong_shape(tmp_path, text):
    (tmp_path / "manifest.json").write_text(text)
    expected = {"status": "ok"} if "ok" in text else {}
    assert _result_of(str(tmp_path)) == expected


def _failed_stale(work, episode, processes):
    jobs = summary_of(work, "r1")["episodes"][episode]["jobs"]
    for process in processes:
        assert jobs[process]["outcome"] == "failed"
        assert "source changed while the run was running" in jobs[process]["reason"]
    last = {}
    for line in (run_dir(work, "r1") / EVENT_LOG).read_text().splitlines():
        record = json.loads(line)
        if record.get("type") == "job_end" and record["episode"] == episode:
            last[record["process"]] = record["outcome"]
    assert {last[p] for p in processes} == {"failed"}  # the demotion is logged as a new terminal event


def test_a_restored_success_fails_when_its_episode_changes_while_an_outstanding_job_runs(tmp_path):
    from data_quality_toolkit.sdk.readers import human1m

    root = tree(tmp_path, ("e1",))
    recorder = Recorder()
    go(tmp_path, root, ["mid"], recorder)
    shutil.rmtree(summary_of(tmp_path / "work", "r1")["episodes"]["e1"]["jobs"]["mid"]["artifact"])

    def read_then_change(context):
        with human1m.open_episode(context.episode, context.shards):
            pass
        touch_data(root / "e1")

    recorder.hooks["mid"] = read_then_change
    code, _ = resume_run("r1", tmp_path / "work", make_registry(recorder), progress=quiet_progress())
    assert code == EXIT_PROBLEMS
    _failed_stale(tmp_path / "work", "e1", ("base", "mid"))
    assert summary_of(tmp_path / "work", "r1")["outcomes"]["produced"] == 0


def test_fully_restored_episodes_fail_when_their_shard_changes_during_the_resume(tmp_path, monkeypatch):
    root = tree(tmp_path, ("e1", "e2"))
    recorder = Recorder()
    go(tmp_path, root, ["mid"], recorder)
    real = Runner._restore_handles

    def restoring_then_changing(self, *args):
        restored = real(self, *args)
        touch_data(root / "e1")
        return restored

    monkeypatch.setattr(Runner, "_restore_handles", restoring_then_changing)
    code, _ = resume_run("r1", tmp_path / "work", make_registry(recorder), progress=quiet_progress())
    assert code == EXIT_PROBLEMS
    _failed_stale(tmp_path / "work", "e1", ("base", "mid"))
    jobs = summary_of(tmp_path / "work", "r1")["episodes"]["e2"]["jobs"]
    assert {j["outcome"] for j in jobs.values()} == {"produced"}
    assert len(recorder.calls) == 4  # nothing ran again
