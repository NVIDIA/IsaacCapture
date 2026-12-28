# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import pytest
from batch_support import Recorder, make_episode, make_registry
from data_quality_toolkit.batch_processing.artifacts import ArtifactStore, job_key
from data_quality_toolkit.batch_processing.episodes import scan
from data_quality_toolkit.batch_processing.planner import build_plan, inputs_for, plan_counts
from data_quality_toolkit.batch_processing.registry import (
    ArtifactHandle,
    Payload,
    ProcessDefinition,
    ProcessResult,
    Registry,
    RegistryError,
)


def noop(context):
    return ProcessResult(())


def test_unknown_process_lists_the_known_names():
    registry = make_registry(Recorder())
    with pytest.raises(RegistryError, match="unknown process 'nope'; known: after_video, base"):
        registry.order(["nope"])
    assert registry.names()[0] == "after_video"


def test_unknown_prerequisite_is_an_error():
    registry = Registry((ProcessDefinition("a", "1", "s", noop, requires=("ghost",)),))
    with pytest.raises(RegistryError, match="ghost"):
        registry.order(["a"])


def test_dependency_cycle_is_reported_with_its_path():
    registry = Registry(
        (
            ProcessDefinition("a", "1", "s", noop, requires=("b",)),
            ProcessDefinition("b", "1", "s", noop, requires=("a",)),
        )
    )
    with pytest.raises(RegistryError, match="dependency cycle: a -> b -> a"):
        registry.order(["a"])


def test_order_visits_each_prerequisite_once_prerequisites_first():
    registry = make_registry(Recorder())
    assert registry.order(["top", "mid", "base"]) == ["base", "mid", "top"]


def test_duplicate_registration_is_refused():
    registry = make_registry(Recorder())
    with pytest.raises(RegistryError, match="already registered"):
        registry.register(ProcessDefinition("base", "1", "s", noop))


def test_option_overrides_are_validated_and_parsed_from_strings():
    registry = make_registry(Recorder())
    assert registry.effective_options("mid", {}) == {"mode": "a", "flag": False, "ratio": 1.0}
    got = registry.effective_options("mid", {"mode": "b", "flag": "yes", "ratio": "2.5"})
    assert got == {"mode": "b", "flag": True, "ratio": 2.5}
    assert registry.effective_options("mid", {"flag": "No"})["flag"] is False
    assert registry.effective_options("mid", {"flag": "0"})["flag"] is False
    assert registry.effective_options("base", {"scale": "7"}) == {"scale": 7}
    assert registry.effective_options("mid", {"flag": True})["flag"] is True


@pytest.mark.parametrize(
    "process, overrides, message",
    [
        ("mid", {"nope": 1}, "has no option 'nope'"),
        ("mid", {"flag": "maybe"}, "must be bool"),
        ("base", {"scale": "x"}, "must be int"),
        ("base", {"scale": True}, "must be int, got True"),
        ("mid", {"ratio": [1]}, "must be float"),
        ("mid", {"mode": 3}, "must be str"),
    ],
)
def test_bad_option_values_are_rejected(process, overrides, message):
    with pytest.raises(RegistryError, match=message):
        make_registry(Recorder()).effective_options(process, overrides)


def episodes_for(tmp_path, names=("e1", "e2"), **kwargs):
    for n in names:
        make_episode(tmp_path / "delivery" / n, **kwargs)
    return scan(tmp_path / "delivery").episodes


def with_revision(episode, revision):
    """The same episode as a reference to a shard revision that no longer matches."""
    return dataclasses.replace(episode, locator=dataclasses.replace(episode.locator, revision=revision))


def test_prerequisites_are_expanded_once_per_episode(tmp_path):
    plan = build_plan(episodes_for(tmp_path), make_registry(Recorder()), ["top", "mid"])
    assert plan.order == ("base", "mid", "top")
    assert plan.targets == ("top", "mid")
    for jobs in plan.jobs.values():
        assert [j.process for j in jobs] == ["base", "mid", "top"]
    assert len(plan.all_jobs()) == 6
    job = plan.jobs["e1"][2]
    assert job.ident == ("e1", "top")
    assert job.input_keys == {"mid": plan.jobs["e1"][1].key}


def keys_of(plan, episode="e1"):
    return {j.process: j.key for j in plan.jobs[episode]}


def test_keys_change_with_options_revisions_source_and_prerequisite_keys(tmp_path):
    eps = episodes_for(tmp_path)
    base = keys_of(build_plan(eps, make_registry(Recorder()), ["top"]))

    mid_option = keys_of(build_plan(eps, make_registry(Recorder()), ["top"], {"mid": {"mode": "z"}}))
    assert mid_option["base"] == base["base"]
    assert mid_option["mid"] != base["mid"] and mid_option["top"] != base["top"]

    base_option = keys_of(build_plan(eps, make_registry(Recorder()), ["top"], {"base": {"scale": 3}}))
    assert all(base_option[n] != base[n] for n in base)

    revised = keys_of(build_plan(eps, make_registry(Recorder(), {"mid": "mid-2"}), ["top"]))
    assert revised["base"] == base["base"] and revised["mid"] != base["mid"] and revised["top"] != base["top"]

    moved = [with_revision(eps[0], "other"), eps[1]]
    changed_source = keys_of(build_plan(moved, make_registry(Recorder()), ["top"]))
    assert all(changed_source[n] != base[n] for n in base)
    # The other episode is untouched.
    assert keys_of(build_plan(moved, make_registry(Recorder()), ["top"]), "e2") == keys_of(
        build_plan(eps, make_registry(Recorder()), ["top"]), "e2"
    )


def test_job_key_is_independent_of_dict_order():
    a = job_key("p", "r", "s", {"x": 1, "y": 2}, "src", {"a": "1", "b": "2"})
    b = job_key("p", "r", "s", {"y": 2, "x": 1}, "src", {"b": "2", "a": "1"})
    assert a == b


def test_options_for_a_process_outside_the_run_are_refused(tmp_path):
    registry = make_registry(Recorder())
    eps = episodes_for(tmp_path)
    with pytest.raises(ValueError, match="not part of this run"):
        build_plan(eps, registry, ["base"], {"mid": {"mode": "a"}})
    with pytest.raises(RegistryError, match="unknown process"):
        build_plan(eps, registry, ["base"], {"ghost": {}})


def test_plan_counts_ready_cached_and_missing_inputs(tmp_path):
    make_episode(tmp_path / "d" / "with", video=True)
    make_episode(tmp_path / "d" / "without")
    episodes = scan(tmp_path / "d").episodes
    registry = make_registry(Recorder())
    plan = build_plan(episodes, registry, ["after_video", "solo"])
    assert plan.jobs["without"][0].unavailable == "no video recorded"
    store = ArtifactStore(tmp_path / "work")
    assert plan_counts(plan, store)["video"] == {"ready": 1, "cached": 0, "missing_inputs": 1}

    cached = plan.jobs["with"][0]
    staged = store.stage()
    (staged / "video.txt").write_text("x")
    store.publish(
        staged,
        episode_id="with",
        process="video",
        key=cached.key,
        result=ProcessResult((Payload("video.txt", "text"),)),
        details={},
    )
    counts = plan_counts(plan, store)
    assert counts["video"] == {"ready": 0, "cached": 1, "missing_inputs": 1}
    assert counts["solo"] == {"ready": 2, "cached": 0, "missing_inputs": 0}


def test_inputs_for_picks_only_the_declared_prerequisites(tmp_path):
    plan = build_plan(episodes_for(tmp_path, ("e1",)), make_registry(Recorder()), ["top"])
    handles = {n: ArtifactHandle(n, "k", tmp_path, {}) for n in ("base", "mid")}
    assert set(inputs_for(plan.jobs["e1"][2], handles)) == {"mid"}
    assert handles["base"].payload("f") == tmp_path / "f"
