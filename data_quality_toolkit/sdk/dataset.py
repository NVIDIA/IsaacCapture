# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An opened dataset: its frozen episode list, and the criteria and gates that run against it."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import jsonschema

from .criteria import CRITERIA
from .descriptors import CriterionDescriptor, GateDescriptor, validate_result
from .discovery import ScanResult, scan, source_revision
from .errors import EvidenceUnavailable, ValidationError
from .gates import GATES
from .profile import Profile
from .readers import READERS
from .refs import EpisodeRef
from .results import criterion_result

#: Episodes a shard run evaluates at once.
_SHARD_WORKERS = 4


def _reader(ref: EpisodeRef):
    """The reader a reference names, or a validation error for a format this SDK does not ship."""
    try:
        return READERS[ref.reader]
    except KeyError:
        raise ValidationError(
            f"episode {ref.episode_id!r} needs reader {ref.reader!r}, which is not available"
        ) from None


def evaluate_criterion(
    descriptor: CriterionDescriptor, compute: Any, ref: EpisodeRef, profile: Profile
) -> dict[str, Any]:
    """One criterion on one episode, synchronously: the single code path every entry point uses.

    Never raises. Missing evidence gives an ``unavailable`` result and any other failure an ``error`` result, each
    with a diagnostic. Every returned result, whatever its status, is validated against the descriptor's schema.
    """
    reader = _reader(ref)

    def result(**fields: Any) -> dict[str, Any]:
        """The envelope for this episode with the given outcome fields."""
        return criterion_result(descriptor, ref, profile, (reader.id, reader.revision), **fields)

    try:
        out = result(**compute(reader.open(ref), profile))
    except EvidenceUnavailable as exc:
        out = result(status="unavailable", diagnostic={"reason": str(exc)})
    except Exception as exc:  # noqa: BLE001 -- a failure while reading or computing is reported on the result
        out = result(status="error", diagnostic={"reason": f"criterion failed: {exc}"})
    try:
        validate_result(descriptor, out)
    except (jsonschema.ValidationError, ValueError) as exc:
        out = result(
            status="error", diagnostic={"reason": f"result failed validation: {getattr(exc, 'message', exc)}"}
        )
    return out


def apply_gate_rule(
    descriptor: GateDescriptor, gate_rule: Any, members: dict[str, dict[str, Any]], profile: Profile
) -> dict[str, Any]:
    """A gate's result from its member results, which must be the pinned criteria's results for one episode.

    Raises ``ValidationError`` unless the members are exactly the pinned criteria at their pinned versions, are
    valid results of those criteria, and share one episode, episode revision, reader and profile.
    """
    expected = descriptor.members
    if set(members) != set(expected):
        raise ValidationError(f"gate {descriptor.id} needs exactly {sorted(expected)}, got {sorted(members)}")
    for criterion_id, version in expected.items():
        member = members[criterion_id]
        if member["criterion"] != {"id": criterion_id, "version": version}:
            raise ValidationError(f"gate {descriptor.id} pins {criterion_id} {version}, got {member['criterion']}")
        try:
            validate_result(CRITERIA[criterion_id][0], member)
        except (jsonschema.ValidationError, ValueError) as exc:
            raise ValidationError(
                f"member {criterion_id} is not a valid result: {getattr(exc, 'message', exc)}"
            ) from exc
    first = next(iter(members.values()))
    for criterion_id, member in members.items():
        if (member["episode_id"], member["source"], member["profile"], member["profile_digest"]) != (
            first["episode_id"],
            first["source"],
            first["profile"],
            first["profile_digest"],
        ):
            raise ValidationError(
                f"member {criterion_id} is from a different episode, revision, reader or profile"
            )
    if first["profile"] != profile.profile_id:
        raise ValidationError(
            f"members were judged against profile {first['profile']!r}, not {profile.profile_id!r}"
        )
    if first["profile_digest"] != profile.digest:
        raise ValidationError(
            f"members were judged under different settings than profile {profile.profile_id!r} now has "
            f"(digest {first['profile_digest']}, not {profile.digest})"
        )
    out = gate_rule(members, profile)
    try:
        validate_result(descriptor, out)
    except (jsonschema.ValidationError, ValueError) as exc:
        raise ValidationError(
            f"gate {descriptor.id} produced an invalid result: {getattr(exc, 'message', exc)}"
        ) from exc
    return out


def validate_minimum_levels(profile: Profile) -> None:
    """Raise ``ValidationError`` for a must-have that names no registered criterion or exceeds its top level."""
    for criterion_id, minimum in profile.minimum_levels.items():
        if criterion_id not in CRITERIA:
            raise ValidationError(f"minimum_levels names unknown criterion {criterion_id!r}")
        top = CRITERIA[criterion_id][0].max_level
        if minimum > top:
            raise ValidationError(f"minimum_levels: {criterion_id} has top level {top}, cannot require {minimum}")


class Dataset:
    """A resolved dataset revision: a frozen episode list plus the profile its results are judged against."""

    def __init__(self, scan_result: ScanResult, profile: Profile) -> None:
        """Freeze the scan's episodes (in discovery order) and derive the dataset revision from them."""
        validate_minimum_levels(profile)
        self.profile = profile
        self.episodes: list[EpisodeRef] = list(scan_result.episodes)
        self.shards: dict[str, list[str]] = {k: list(v) for k, v in scan_result.shards.items()}
        self.unreadable = list(scan_result.unreadable)
        digest = hashlib.sha256()
        for ref in sorted(self.episodes, key=lambda r: r.episode_id):
            digest.update(f"{ref.episode_id}\0{ref.revision}\0{ref.shard_id}\n".encode())
        self.revision = digest.hexdigest()[:16]

    def get_criterion(self, criterion_id: str) -> Criterion:
        """The criterion called ``criterion_id``, or a validation error listing the known ids."""
        try:
            descriptor, compute = CRITERIA[criterion_id]
        except KeyError:
            raise ValidationError(
                f"unknown criterion {criterion_id!r}; known: {', '.join(sorted(CRITERIA))}"
            ) from None
        return Criterion(self, descriptor, compute)

    def get_gate(self, gate_id: str) -> Gate:
        """The gate called ``gate_id``, or a validation error listing the known ids."""
        try:
            descriptor, gate_rule = GATES[gate_id]
        except KeyError:
            raise ValidationError(f"unknown gate {gate_id!r}; known: {', '.join(sorted(GATES))}") from None
        return Gate(self, descriptor, gate_rule)

    def select(self, episode_id: str | None = None, shard_id: str | None = None) -> EpisodeRef | list[EpisodeRef]:
        """Resolve the identifiers of a run: one episode, or every episode of a shard in manifest order.

        Raises ``ValidationError`` before any evaluation for no identifier, an unknown or ambiguous episode, an
        episode outside the named shard, or a shard selection on a dataset that has no shards.
        """
        if episode_id is None and shard_id is None:
            raise ValidationError("provide an episode_id, a shard_id, or both")
        if shard_id is not None and not self.shards:
            raise ValidationError(
                f"shard selection is not supported: dataset has no shards (shard_id={shard_id!r})"
            )
        if shard_id is not None and shard_id not in self.shards:
            raise ValidationError(f"unknown shard {shard_id!r}; known: {', '.join(sorted(self.shards))}")
        if episode_id is None:
            by_id = {ref.episode_id: ref for ref in self.episodes}
            return [by_id[i] for i in self.shards[shard_id]]
        matches = [ref for ref in self.episodes if ref.episode_id == episode_id]
        if not matches:
            raise ValidationError(f"unknown episode {episode_id!r}")
        if len(matches) > 1:
            raise ValidationError(f"ambiguous episode {episode_id!r}: {len(matches)} episodes share that id")
        if shard_id is not None and matches[0].shard_id != shard_id:
            raise ValidationError(f"episode {episode_id!r} is not in shard {shard_id!r}")
        return matches[0]


def _require_unchanged(ref: EpisodeRef) -> None:
    """Refuse a reference whose source changed since it was frozen; the caller reopens the dataset."""
    try:
        current = source_revision(ref.path)
    except OSError as exc:
        raise ValidationError(
            f"episode {ref.episode_id!r} can no longer be read: {exc}; reopen the dataset"
        ) from exc
    if current != ref.revision:
        raise ValidationError(
            f"episode {ref.episode_id!r} changed since the dataset was opened "
            f"(revision {ref.revision} -> {current}); reopen the dataset"
        )


class _Runner:
    """What criteria and gates share: selection, bounded concurrency and the shard envelope."""

    def __init__(self, dataset: Dataset) -> None:
        """Bind to a dataset."""
        self.dataset = dataset

    def _one(self, ref: EpisodeRef) -> dict[str, Any]:
        """Evaluate one episode synchronously; supplied by the subclass."""
        raise NotImplementedError

    async def run(
        self,
        episode_id: str | None = None,
        shard_id: str | None = None,
    ) -> dict[str, Any]:
        """Run on one episode, or on every episode of a shard.

        One episode returns its result. A shard returns the dataset revision, the shard id and the episodes in
        manifest order with their individual results, errors and unavailable outcomes included; an empty shard
        returns an empty list. Work runs in threads, so calls can overlap without blocking the event loop, and
        cancellation propagates to the caller.
        """
        selected = self.dataset.select(episode_id, shard_id)
        for ref in [selected] if isinstance(selected, EpisodeRef) else selected:
            _require_unchanged(ref)
        if isinstance(selected, EpisodeRef):
            return await asyncio.to_thread(self._one, selected)
        limit = asyncio.Semaphore(_SHARD_WORKERS)

        async def bounded(ref: EpisodeRef) -> dict[str, Any]:
            """One episode, holding a concurrency slot while it runs."""
            async with limit:
                return {"episode_id": ref.episode_id, "result": await asyncio.to_thread(self._one, ref)}

        # gather keeps the input order, so the report preserves manifest order whatever finishes first.
        entries = await asyncio.gather(*(bounded(ref) for ref in selected))
        return {"dataset_revision": self.dataset.revision, "shard_id": shard_id, "episodes": list(entries)}


class Criterion(_Runner):
    """One criterion, bound to a dataset."""

    def __init__(self, dataset: Dataset, descriptor: CriterionDescriptor, compute: Any) -> None:
        """Bind the descriptor and its pure compute function."""
        super().__init__(dataset)
        self.descriptor, self._compute = descriptor, compute

    def _one(self, ref: EpisodeRef) -> dict[str, Any]:
        """The criterion's result on one episode."""
        return evaluate_criterion(self.descriptor, self._compute, ref, self.dataset.profile)


class Gate(_Runner):
    """One gate, bound to a dataset: it runs each member criterion once and passes the results to its gate rule."""

    def __init__(self, dataset: Dataset, descriptor: GateDescriptor, gate_rule: Any) -> None:
        """Bind the descriptor and gate rule; members are looked up from the criterion catalog by id."""
        super().__init__(dataset)
        self.descriptor, self._gate_rule = descriptor, gate_rule

    def _one(self, ref: EpisodeRef) -> dict[str, Any]:
        """The gate report on one episode: each member once, then the gate rule."""
        members = {
            criterion_id: self.dataset.get_criterion(criterion_id)._one(ref)
            for criterion_id in self.descriptor.members
        }
        return apply_gate_rule(self.descriptor, self._gate_rule, members, self.dataset.profile)


def open_dataset(source: str | Path, profile: Profile | dict[str, Any] | str | Path | None = None) -> Dataset:
    """Discover the episodes at ``source`` (tree, episode, collection or dataset manifest) and freeze them.

    ``profile`` may be a ``Profile``, its JSON form, a path to a JSON file, or None for the default profile.
    """
    if profile is None:
        resolved = Profile()
    elif isinstance(profile, Profile):
        profile.validate()
        resolved = profile
    elif isinstance(profile, dict):
        resolved = Profile.from_json(profile)
    else:
        resolved = Profile.load(Path(profile))
    path = Path(source)
    found = scan(path)
    if not found.episodes and not found.shards:
        raise ValidationError(f"no episodes found at {path}")
    return Dataset(found, resolved)
