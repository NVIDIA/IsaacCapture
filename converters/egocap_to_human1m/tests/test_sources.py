# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from collections import UserDict

import pytest
import synth
import yaml
from data_quality_toolkit.human1m import reader

from egocap_to_human1m import convert, sources

MODEL = {"hands": {"type": "model", "name": " HaMeR ", "version": "v2.0-rc1 "}}
DECLARED = MODEL
EXT = "isaac_capture_extensions"


@pytest.fixture
def run(repo_root):
    def go(*args):
        return subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "egocap_to_human1m.cli", *map(str, args)],
            capture_output=True,
            text=True,
            env=synth.env_for_cli(repo_root),
            check=False,
        )

    return go


@pytest.fixture
def delivery_file(tmp_path, delivery):
    path = tmp_path / "delivery.yaml"
    path.write_text(yaml.safe_dump(delivery))
    return path


def _declared(shard):
    with reader.open_shard(shard) as opened:
        return opened.data_sources


def _write_info(shard, mutate):
    path = shard / "meta" / "info.json"
    info = json.loads(path.read_text())
    mutate(info)
    path.write_text(json.dumps(info, indent=2, sort_keys=True))


def _without_info(shard):
    return {k: v for k, v in synth.sha_tree(shard).items() if k != "meta/info.json"}


@pytest.fixture
def shard(take, out_dir, delivery):
    assert convert(take, out_dir, metadata=delivery).ok
    return out_dir / "shard-0000"


@pytest.fixture
def labeled(shard):
    """The shard carrying an unrelated marker and an unknown sibling category beside a hand declaration."""

    def add(info):
        info.setdefault(EXT, {})["mock_data"] = {"synthetic_capture": True}
        info[EXT]["data_sources"] = {"version": 1, "hands": {"type": "unknown"}, "objects": {"type": "x"}}

    _write_info(shard, add)
    return shard


def test_convert_declares_the_model_on_every_shard(make_take, out_dir, delivery):
    make_take(synth.Spec(episode_id="a"), session="s1")
    make_take(synth.Spec(episode_id="b", head_size=(96, 72)), session="s2")
    sources_arg = sources.hands_model(" HaMeR ", "v2.0-rc1 ")
    assert sources_arg == MODEL
    assert convert(make_take.archive, out_dir, metadata=delivery, data_sources=sources_arg).ok
    shards = sorted(out_dir.glob("shard-*"))
    assert len(shards) == 2
    for path in shards:
        assert _declared(path) == DECLARED


def test_convert_without_an_option_declares_nothing(shard):
    assert _declared(shard) is None
    assert EXT not in synth.read_info(shard) or "data_sources" not in synth.read_info(shard)[EXT]


def test_unpaired_name_or_version_is_refused():
    for args in (("name", None), (None, "1")):
        with pytest.raises(ValueError):
            sources.hands_model(*args)


def test_convert_refuses_a_malformed_declaration_before_writing(take, out_dir, delivery):
    with pytest.raises(ValueError):
        convert(take, out_dir, metadata=delivery, data_sources={"hands": {"type": "model", "name": ""}})
    assert not out_dir.exists()


def test_cli_convert_declares_and_refuses_bad_options(run, take, delivery_file, out_dir, tmp_path):
    done = run(
        "convert", take, "--metadata", delivery_file, "--output", out_dir,
        "--hand-model-name", " HaMeR ", "--hand-model-version", "v2.0-rc1 ",
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    assert _declared(out_dir / "shard-0000") == DECLARED
    bad = tmp_path / "bad"
    unpaired = run("convert", take, "--metadata", delivery_file, "--output", bad, "--hand-model-name", "x")
    assert unpaired.returncode == 2 and not bad.exists()
    both = run(
        "convert", take, "--metadata", delivery_file, "--output", bad,
        "--hand-model-name", "x", "--hand-model-version", "1", "--hand-unknown",
    )  # fmt: skip
    assert both.returncode == 2 and not bad.exists()
    unknown = run("convert", take, "--metadata", delivery_file, "--output", bad, "--hand-unknown")
    assert unknown.returncode == 0, unknown.stderr
    assert _declared(bad / "shard-0000") == sources.hands_unknown()


def _action(report):
    plan = next(f for f in report.findings if f.code == "edit.plan")
    return plan.detail["action"], plan.detail["changed"]


def _no_staging(parent):
    return [p for p in parent.iterdir() if p.name.endswith(".partial")] == []


def test_edit_dry_run_writes_nothing_and_reports_only_the_action(shard, tmp_path):
    output = tmp_path / "labeled"
    before = synth.sha_tree(shard)
    report = sources.edit(shard, output, MODEL)
    assert report.ok and not output.exists()
    assert synth.sha_tree(shard) == before
    assert _no_staging(tmp_path)
    assert _action(report) == ("set", True)
    assert "HaMeR" not in report.to_json() and "v2.0-rc1" not in report.to_json()


def test_cli_edit_is_a_dry_run_until_apply(run, shard, tmp_path):
    output = tmp_path / "labeled"
    dry = run("edit", shard, "--output", output, "--hand-unknown")
    assert dry.returncode == 0, dry.stderr
    assert not output.exists()
    applied = run("edit", shard, "--output", output, "--hand-unknown", "--apply")
    assert applied.returncode == 0, applied.stderr
    assert _declared(output) == sources.hands_unknown()
    for args in ((), ("--remove-hand-source", "--hand-unknown")):
        assert run("edit", shard, "--output", tmp_path / "x", *args).returncode == 2


def test_cli_edit_refuses_a_bad_stored_declaration_with_exit_two(run, shard, tmp_path):
    _write_info(shard, lambda info: info.update({EXT: {"data_sources": {"version": 9}}}))
    for args in (("--hand-unknown",), ("--remove-hand-source",), ("--hand-unknown", "--apply")):
        done = run("edit", shard, "--output", tmp_path / "o", *args)
        assert done.returncode == 2 and "Traceback" not in done.stderr and done.stdout == ""
    assert not (tmp_path / "o").exists()


def test_set_changes_only_hands_and_keeps_the_rest(labeled, tmp_path):
    output = tmp_path / "labeled"
    before_info = synth.read_info(labeled)
    report = sources.edit(labeled, output, MODEL, apply=True)
    assert report.ok, [(f.code, f.message) for f in report.findings]
    assert _declared(output) == {**DECLARED, "objects": {"type": "x"}}
    assert _without_info(output) == _without_info(labeled)
    after_info = synth.read_info(output)
    assert after_info[EXT]["mock_data"] == {"synthetic_capture": True}
    assert after_info[EXT]["data_sources"] == {"version": 1, **MODEL, "objects": {"type": "x"}}
    before_info[EXT]["data_sources"] = after_info[EXT]["data_sources"]
    assert after_info == before_info
    assert _no_staging(tmp_path)


def test_edit_never_touches_the_source(labeled, tmp_path):
    before = synth.sha_tree(labeled)
    sources.edit(labeled, tmp_path / "a", MODEL, apply=True)
    sources.edit(labeled, tmp_path / "b", sources.REMOVE, apply=True)
    assert synth.sha_tree(labeled) == before


def test_identical_assignment_and_removing_nothing_write_nothing(shard, tmp_path):
    labeled = tmp_path / "labeled"
    assert sources.edit(shard, labeled, MODEL, apply=True).ok
    again = tmp_path / "again"
    report = sources.edit(labeled, again, MODEL, apply=True)
    assert report.ok and not again.exists() and _action(report)[1] is False
    assert any(f.code == "edit.unchanged" for f in report.findings)
    nothing = tmp_path / "nothing"
    assert _action(sources.edit(shard, nothing, sources.REMOVE, apply=True)) == ("none", False)
    assert not nothing.exists()


def test_remove_drops_only_hands(labeled, tmp_path):
    output = tmp_path / "removed"
    assert sources.edit(labeled, output, sources.REMOVE, apply=True).ok
    info = synth.read_info(output)
    assert info[EXT]["data_sources"] == {"version": 1, "objects": {"type": "x"}}
    assert info[EXT]["mock_data"] == {"synthetic_capture": True}
    assert "hands" not in (_declared(output) or {})
    assert _without_info(output) == _without_info(labeled)


def test_remove_with_no_hands_keeps_the_other_categories(labeled, tmp_path):
    _write_info(labeled, lambda info: info[EXT]["data_sources"].pop("hands"))
    report = sources.edit(labeled, tmp_path / "o", sources.REMOVE, apply=True)
    assert _action(report) == ("none", False) and not (tmp_path / "o").exists()


def test_remove_with_a_declaration_that_has_no_hands_changes_nothing(shard, tmp_path):
    _write_info(shard, lambda info: info.setdefault(EXT, {}).__setitem__("data_sources", {"version": 1}))
    before = synth.sha_tree(shard)
    for apply in (False, True):
        output = tmp_path / f"o{apply}"
        report = sources.edit(shard, output, sources.REMOVE, apply=apply)
        assert report.ok and _action(report) == ("none", False) and not output.exists()
    assert synth.sha_tree(shard) == before


def test_remove_deletes_an_emptied_container_and_extension_object(shard, tmp_path):
    labeled, output = tmp_path / "labeled", tmp_path / "removed"
    assert sources.edit(shard, labeled, MODEL, apply=True).ok
    assert sources.edit(labeled, output, sources.REMOVE, apply=True).ok
    assert EXT not in synth.read_info(output) and _declared(output) is None


def test_round_trip_convert_then_edit_reads_back(take, out_dir, delivery, tmp_path):
    assert convert(take, out_dir, metadata=delivery, data_sources=sources.hands_unknown()).ok
    src = out_dir / "shard-0000"
    first = tmp_path / "model"
    assert sources.edit(src, first, MODEL, apply=True).ok
    assert _declared(first) == MODEL
    second = tmp_path / "gone"
    assert sources.edit(first, second, sources.REMOVE, apply=True).ok
    assert _declared(second) is None
    assert _without_info(second) == _without_info(src)


@pytest.mark.parametrize(
    "stored",
    [None, "junk", [], {"hands": {"type": "model"}}, {"version": 9}, {"version": 1, "hands": {"type": "bogus"}}],
)
@pytest.mark.parametrize("assignment", [MODEL, sources.REMOVE])
@pytest.mark.parametrize("apply", [False, True])
def test_invalid_stored_declaration_is_refused(shard, tmp_path, stored, assignment, apply):
    _write_info(shard, lambda info: info.update({EXT: {"data_sources": stored}}))
    before = synth.sha_tree(shard)
    with pytest.raises(ValueError):
        sources.edit(shard, tmp_path / "o", assignment, apply=apply)
    assert not (tmp_path / "o").exists() and synth.sha_tree(shard) == before and _no_staging(tmp_path)


def test_unsafe_paths_are_refused(shard, tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        sources.edit(shard, existing, MODEL, apply=True)
    link = tmp_path / "link"
    link.symlink_to(existing)
    with pytest.raises(FileExistsError):
        sources.edit(shard, link, MODEL, apply=True)
    with pytest.raises(ValueError, match="inside"):
        sources.edit(shard, shard / "copy", MODEL, apply=True)
    with pytest.raises(ValueError, match="inside"):
        sources.edit(shard, shard / "meta" / "x", MODEL, apply=True)
    with pytest.raises(FileNotFoundError):
        sources.edit(shard, tmp_path / "no-parent" / "o", MODEL, apply=True)
    assert not (shard / "copy").exists() and _no_staging(tmp_path)


def test_symlinked_metadata_is_refused(shard, tmp_path):
    real = tmp_path / "real-info.json"
    info = shard / "meta" / "info.json"
    real.write_text(info.read_text())
    info.unlink()
    info.symlink_to(real)
    with pytest.raises(ValueError, match="links"):
        sources.edit(shard, tmp_path / "o", MODEL, apply=True)
    assert not (tmp_path / "o").exists()


def test_not_a_shard_and_bad_assignment_are_refused(shard, tmp_path):
    with pytest.raises(FileNotFoundError):
        sources.edit(tmp_path / "missing", tmp_path / "o", MODEL, apply=True)
    with pytest.raises(FileNotFoundError):
        sources.edit(tmp_path, tmp_path / "o", MODEL, apply=True)
    with pytest.raises(ValueError):
        sources.edit(shard, tmp_path / "o", {"hands": {"type": "model", "name": "x"}}, apply=True)
    assert not (tmp_path / "o").exists()


def test_failed_read_back_publishes_nothing_and_leaks_no_values(shard, tmp_path, monkeypatch):
    def refuse(path):
        raise RuntimeError("secret-model-name")

    monkeypatch.setattr(reader, "open_shard", refuse)
    output = tmp_path / "o"
    report = sources.edit(shard, output, MODEL, apply=True)
    assert not report.ok and not output.exists() and _no_staging(tmp_path)
    assert "secret-model-name" not in report.to_json() and "HaMeR" not in report.to_json()


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores file modes, so read-only cannot be exercised"
)
def test_edit_copes_with_a_read_only_info_file(shard, tmp_path):
    info = shard / "meta" / "info.json"
    info.chmod(0o444)
    before_bytes, before_tree = info.read_bytes(), synth.sha_tree(shard)
    output = tmp_path / "o"
    assert sources.edit(shard, output, MODEL, apply=True).ok
    assert _declared(output) == DECLARED
    assert (output / "meta" / "info.json").stat().st_mode & 0o777 == 0o444
    assert info.stat().st_mode & 0o777 == 0o444 and info.read_bytes() == before_bytes
    assert synth.sha_tree(shard) == before_tree and _no_staging(tmp_path)


def test_edit_refuses_a_staging_directory_inside_the_source(shard, tmp_path, monkeypatch):
    staging = shard / ".inside.partial"
    staging.mkdir()
    before = synth.sha_tree(shard)
    monkeypatch.setattr(sources.tempfile, "mkdtemp", lambda **_: str(staging))
    output = tmp_path / "o"
    with pytest.raises(ValueError, match="the staging directory must not be inside the source shard"):
        sources.edit(shard, output, MODEL, apply=True)
    assert synth.sha_tree(shard) == before
    assert not output.exists() and _no_staging(tmp_path)
    assert not staging.exists()


def _all_plain(value):
    if isinstance(value, dict):
        return all(_all_plain(v) for v in value.values())
    if isinstance(value, list):
        return all(_all_plain(v) for v in value)
    return type(value) in (str, int, float, bool, type(None))


def test_edit_accepts_a_userdict_assignment_in_dry_run_and_apply(labeled, tmp_path):
    _write_info(labeled, lambda info: info[EXT]["data_sources"].update(MODEL))
    assignment = {"hands": UserDict({"type": "unknown"})}
    assert sources.edit(labeled, tmp_path / "dry", assignment).ok and not (tmp_path / "dry").exists()
    output = tmp_path / "applied"
    assert sources.edit(labeled, output, assignment, apply=True).ok
    assert _declared(output) == {"hands": {"type": "unknown"}, "objects": {"type": "x"}}
    assert synth.read_info(output)[EXT]["data_sources"]["version"] == 1


def test_edit_userdict_assignment_on_a_shard_without_a_declaration(shard, tmp_path):
    output = tmp_path / "o"
    assert sources.edit(shard, output, {"hands": UserDict({"type": "unknown"})}, apply=True).ok
    assert _declared(output) == {"hands": {"type": "unknown"}}
    assert synth.read_info(output)[EXT]["data_sources"]["version"] == 1


def test_edit_accepts_a_tuple_of_hardware_devices(shard, tmp_path):
    devices = ({"type": "glove", "side": "left"}, UserDict({"type": "glove", "side": "right"}))
    assignment = {"hands": {"type": "hardware", "devices": devices}}
    assert sources.edit(shard, tmp_path / "dry", assignment).ok and not (tmp_path / "dry").exists()
    output = tmp_path / "applied"
    assert sources.edit(shard, output, assignment, apply=True).ok
    assert _declared(output) == {
        "hands": {
            "type": "hardware",
            "devices": [{"type": "glove", "side": "left"}, {"type": "glove", "side": "right"}],
        }
    }


def test_check_returns_plain_dicts_and_lists():
    value = {"hands": UserDict({"type": "hardware", "devices": ({"type": "glove"}, UserDict({"type": "tracker"}))})}
    checked = sources.check(value)
    assert type(checked) is dict and _all_plain(checked)
    assert type(checked["hands"]) is dict and type(checked["hands"]["devices"]) is list
    assert all(type(d) is dict for d in checked["hands"]["devices"])
    json.dumps(checked)


def test_check_refuses_an_invalid_assignment_with_the_data_sources_prefix():
    with pytest.raises(ValueError, match="^data_sources: "):
        sources.check({"hands": {"type": "model", "name": "x"}})
    with pytest.raises(ValueError, match="^data_sources: "):
        sources.check({"hands": {"type": "hardware", "devices": ()}})
