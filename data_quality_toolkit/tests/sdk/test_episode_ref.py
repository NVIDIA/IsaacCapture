# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``EpisodeRef``: the frozen locator plus shard id, its derived fields and its manifest record."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import pytest
from data_quality_toolkit import sdk
from data_quality_toolkit.sdk.refs import HUMAN1M, EpisodeRef
from sdk_support import Ep, write_shard

CONVERT = "egocap-to-human1m"


@pytest.fixture
def refs(tmp_path):
    """The three references of one packed shard (the middle one stores no episode id)."""
    shard = write_shard(tmp_path / "shard-a", [Ep("ep-1", 4), Ep(None, 3), Ep("ep-3", 5)])
    return sdk.open_dataset(shard).episodes


def test_round_trip_through_json_text_is_exact(refs):
    for ref in refs:
        again = EpisodeRef.from_json(json.loads(json.dumps(ref.to_json())))
        assert again == ref and hash(again) == hash(ref) and again.revision == ref.revision


def test_the_record_names_the_reader_shard_and_locator_and_the_derived_fields(refs):
    ref = refs[0]
    record = ref.to_json()
    assert record["reader"] == HUMAN1M == ref.reader
    assert record["shard_id"] == "shard-a" and record["locator"] == ref.locator.to_dict()
    assert (record["episode_id"], record["path"], record["revision"]) == ("ep-1", str(ref.path), ref.revision)


def test_references_are_immutable_and_hashable_and_distinct_within_one_shard(refs):
    with pytest.raises(dataclasses.FrozenInstanceError):
        refs[0].shard_id = "other"  # type: ignore[misc]
    assert len(set(refs)) == 3 and {refs[0]: 1}[refs[0]] == 1
    assert len({r.path for r in refs}) == 1 and len({r.revision for r in refs}) == 3


def test_derived_fields_follow_the_locator(refs):
    ref = refs[0]
    assert ref.path == Path(ref.locator.shard) and re.fullmatch(r"[0-9a-f]{16}", ref.revision)
    moved = dataclasses.replace(
        ref, locator=dataclasses.replace(ref.locator, dataset_to=ref.locator.dataset_to - 1)
    )
    other_shard_revision = dataclasses.replace(ref.locator, revision="0" * 64)
    assert moved.revision != ref.revision
    assert dataclasses.replace(ref, locator=other_shard_revision).revision != ref.revision
    assert dataclasses.replace(ref, shard_id="renamed").revision == ref.revision


def test_a_shard_without_an_episode_id_falls_back_to_its_shard_id_and_index(refs):
    missing = refs[1]
    assert missing.locator.episode_id is None
    assert missing.episode_id == f"shard-a#{missing.locator.episode_index}"
    assert missing.to_json()["episode_id"] == missing.episode_id


def _record(ref):
    return json.loads(json.dumps(ref.to_json()))


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r.update(reader="native") or r.pop("locator"),
        lambda r: r.pop("reader"),
        lambda r: r.pop("locator"),
        lambda r: r.update(locator=None),
        lambda r: r.update(locator="not an object"),
        lambda r: r.pop("shard_id"),
        lambda r: r.update(shard_id=3),
    ],
    ids=["native", "no-reader", "no-locator", "null-locator", "locator-not-object", "no-shard-id", "shard-id-int"],
)
def test_from_json_refuses_records_that_are_not_human1m_with_conversion_guidance(refs, edit):
    record = _record(refs[0])
    edit(record)
    with pytest.raises(ValueError, match=CONVERT) as caught:
        EpisodeRef.from_json(record)
    assert "ep-1" in str(caught.value)


def test_from_json_refuses_a_legacy_native_record():
    legacy = {"episode_id": "e", "path": "/x/e", "revision": "abc", "reader": "native"}
    with pytest.raises(ValueError, match=CONVERT):
        EpisodeRef.from_json(legacy)


def test_from_json_refuses_a_locator_missing_a_field(refs):
    record = _record(refs[0])
    del record["locator"]["dataset_from"]
    with pytest.raises(ValueError, match="unusable locator.*dataset_from"):
        EpisodeRef.from_json(record)


def test_from_json_refuses_a_locator_with_wrongly_typed_fields(refs):
    record = _record(refs[0])
    record["locator"]["shard"] = 5
    record["locator"]["episode_index"] = "x"
    with pytest.raises(ValueError):
        EpisodeRef.from_json(record)
