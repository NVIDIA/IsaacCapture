# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An opened dataset: its frozen episode list, and the criteria and gates that run against it."""

from __future__ import annotations

import asyncio
import hashlib
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import jsonschema

from .config import Configuration, criterion_owner, resolve_configuration
from .criteria import CRITERIA
from .descriptors import CriterionDescriptor, GateDescriptor, validate_result
from .discovery import ScanResult, scan
from .errors import EvidenceUnavailable, StaleReference, ValidationError
from .gates import GATES
from .preparation import PreparationCache
from .profile import Profile
from .readers import human1m
from .refs import EpisodeRef
from .results import criterion_result

#: Episodes a shard run evaluates at once.
_SHARD_WORKERS = 4


class _Once:
    """A zero-argument call evaluated at most once, its outcome (value or exception) shared by every caller."""

    def __init__(self, call: Callable[[], Any]) -> None:
        self._call = call
        self._lock = threading.Lock()
        self._done = False
        self._value: Any = None
        self._error: BaseException | None = None

    def __call__(self) -> Any:
        with self._lock:
            if not self._done:
                try:
                    self._value = self._call()
                except Exception as exc:  # noqa: BLE001 -- re-raised to every caller below
                    self._error = exc
                self._done = True
        if self._error is not None:
            raise self._error
        return self._value


def evaluate_criterion(
    descriptor: CriterionDescriptor,
    compute: Any,
    ref: EpisodeRef,
    profile: Profile,
    prepare: Callable[[], Any] | None = None,
    scope: human1m.ShardScope | None = None,
) -> dict[str, Any]:
    """One criterion on one episode, synchronously: the single code path every entry point uses.

    ``prepare`` returns what the criterion reads; without it that is the episode read from its Human-1M shard,
    through the scope's open shard when there is a ``scope``. A failure to prepare is reported like a failure to
    compute. Never raises. Missing evidence gives an ``unavailable`` result and any other failure an ``error``
    result, each with a diagnostic. Every returned result, whatever its status, is validated against the
    descriptor's schema.
    """

    def result(**fields: Any) -> dict[str, Any]:
        """The envelope for this episode with the given outcome fields."""
        return criterion_result(descriptor, ref, profile, (ref.reader, human1m.REVISION), **fields)

    try:
        if prepare is not None:
            data = prepare()
        else:
            data = human1m.read(
                ref,
                scope,
                times=descriptor.reads_delivered_times,
                camera_timing=descriptor.reads_camera_timing,
            )
        out = result(**compute(data, profile))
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
    """A resolved dataset revision: a frozen episode list plus the configuration its results are judged against."""

    def __init__(
        self, scan_result: ScanResult, profile: Profile | Configuration, work_dir: Path | None = None
    ) -> None:
        """Freeze the scan's episodes (in discovery order) and derive the dataset revision from them.

        ``work_dir`` is where gate preparations are kept between calls; without it they live in a temporary
        directory that is removed with the dataset.
        """
        self.configuration = resolve_configuration(profile)
        #: The profile for criteria outside any gate; for a legacy profile, the profile itself.
        self.profile = self.configuration.base_profile
        validate_minimum_levels(self.profile)
        self.preparations = PreparationCache(None if work_dir is None else Path(work_dir) / "preparations")
        self.episodes: list[EpisodeRef] = list(scan_result.episodes)
        self._reindex()
        self.shards: dict[str, list[str]] = {k: list(v) for k, v in scan_result.shards.items()}
        self.unreadable = list(scan_result.unreadable)
        self.conflicts = list(scan_result.conflicts)
        digest = hashlib.sha256()
        for ref in sorted(self.episodes, key=lambda r: r.episode_id):
            digest.update(f"{ref.episode_id}\0{ref.revision}\0{ref.shard_id}\n".encode())
        self.revision = digest.hexdigest()[:16]

    def _reindex(self) -> None:
        """Rebuild the episode-id lookup from ``episodes``."""
        self._by_id: dict[str, list[EpisodeRef]] = {}
        self._by_shard_id: dict[tuple[str, str], EpisodeRef] = {}
        for ref in self.episodes:
            self._by_id.setdefault(ref.episode_id, []).append(ref)
            self._by_shard_id[(ref.shard_id, ref.episode_id)] = ref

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

    def _preparer(self, gate_id: str | None, ref: EpisodeRef) -> Callable[[], Any] | None:
        """A shared call that prepares ``ref`` for a gate, or None when the gate reads the shard directly."""
        preparation = self.configuration.preparation_for(gate_id)
        if preparation is None:
            return None
        return _Once(lambda: self.preparations.get(preparation, ref))

    def _evaluate(
        self,
        descriptor: CriterionDescriptor,
        compute: Any,
        ref: EpisodeRef,
        gate_id: str | None,
        prepare: Callable[[], Any] | None = None,
        scope: human1m.ShardScope | None = None,
    ) -> dict[str, Any]:
        """One criterion under ``gate_id``'s configuration; unavailable if the benchmark does not enable it."""
        configuration = self.configuration
        if not configuration.configures(gate_id):
            reason = f"gate {gate_id!r} is not configured by profile {configuration.profile_id!r}"

            def unconfigured() -> Any:
                raise EvidenceUnavailable(reason)

            # Preparing raises before the episode is opened, so an unconfigured gate never reads the source.
            return evaluate_criterion(descriptor, compute, ref, configuration.base_profile, unconfigured, scope)
        prepare = prepare or self._preparer(gate_id, ref)
        if prepare is not None and scope is not None:
            # A cached preparation never opens the shard, so note the ref for the release-time staleness check.
            scope.note(ref)
        return evaluate_criterion(descriptor, compute, ref, configuration.profile_for(gate_id), prepare, scope)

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
            return [self._by_shard_id[(shard_id, i)] for i in self.shards[shard_id]]
        matches = self._by_id.get(episode_id, [])
        if not matches:
            raise ValidationError(f"unknown episode {episode_id!r}")
        if len(matches) > 1:
            raise ValidationError(f"ambiguous episode {episode_id!r}: {len(matches)} episodes share that id")
        if shard_id is not None and matches[0].shard_id != shard_id:
            raise ValidationError(f"episode {episode_id!r} is not in shard {shard_id!r}")
        return matches[0]


class _Runner:
    """What criteria and gates share: selection, bounded concurrency and the shard envelope."""

    def __init__(self, dataset: Dataset) -> None:
        """Bind to a dataset."""
        self.dataset = dataset

    def _one(self, ref: EpisodeRef, scope: human1m.ShardScope) -> dict[str, Any]:
        """Evaluate one episode synchronously, reading through ``scope``; supplied by the subclass."""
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
        cancellation propagates to the caller. Each shard is opened once for the whole call and checked against
        the references afterwards; ``StaleReference`` if its files changed meanwhile.
        """
        selected = self.dataset.select(episode_id, shard_id)
        # One thread owns the scope and joins its workers before releasing it, so a cancelled caller cannot
        # release a shard a worker is still reading.
        report, stale = await asyncio.to_thread(self._run_scoped, selected, shard_id)
        if stale:
            detail = "; ".join(f"{i}: {r}" for i, r in sorted(stale.items()))
            raise StaleReference(f"the source changed while the results were computed: {detail}")
        return report

    def _run_scoped(
        self, selected: EpisodeRef | list[EpisodeRef], shard_id: str | None
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """The report for ``selected`` and the episodes found stale afterwards."""
        scope = human1m.ShardScope()
        try:
            if isinstance(selected, EpisodeRef):
                report = self._one(selected, scope)
            else:
                with ThreadPoolExecutor(max_workers=_SHARD_WORKERS) as pool:
                    # map keeps the input order, so the report preserves manifest order whatever finishes first.
                    results = list(pool.map(lambda ref: self._one(ref, scope), selected))
                entries = [
                    {"episode_id": ref.episode_id, "result": r} for ref, r in zip(selected, results, strict=True)
                ]
                report = {"dataset_revision": self.dataset.revision, "shard_id": shard_id, "episodes": entries}
        finally:
            stale = scope.release_all()
        return report, stale


class Criterion(_Runner):
    """One criterion, bound to a dataset."""

    def __init__(self, dataset: Dataset, descriptor: CriterionDescriptor, compute: Any) -> None:
        """Bind the descriptor and its pure compute function."""
        super().__init__(dataset)
        self.descriptor, self._compute = descriptor, compute

    def _one(self, ref: EpisodeRef, scope: human1m.ShardScope) -> dict[str, Any]:
        """The criterion's result on one episode, under the configuration of the gate that owns it."""
        owner = criterion_owner(self.descriptor.id)
        return self.dataset._evaluate(self.descriptor, self._compute, ref, owner, scope=scope)


class Gate(_Runner):
    """One gate, bound to a dataset: it runs each member criterion once and passes the results to its gate rule."""

    def __init__(self, dataset: Dataset, descriptor: GateDescriptor, gate_rule: Any) -> None:
        """Bind the descriptor and gate rule; members are looked up from the criterion catalog by id."""
        super().__init__(dataset)
        self.descriptor, self._gate_rule = descriptor, gate_rule

    def _one(self, ref: EpisodeRef, scope: human1m.ShardScope) -> dict[str, Any]:
        """The gate report on one episode: prepare once, each member once, then the gate rule."""
        gate_id = self.descriptor.id
        prepare = self.dataset._preparer(gate_id, ref)
        members = {
            criterion_id: self.dataset._evaluate(*CRITERIA[criterion_id], ref, gate_id, prepare, scope)
            for criterion_id in self.descriptor.members
        }
        return apply_gate_rule(
            self.descriptor, self._gate_rule, members, self.dataset.configuration.profile_for(gate_id)
        )


def open_dataset(
    source: str | Path,
    profile: Profile | Configuration | dict[str, Any] | str | Path | None = None,
    work_dir: Path | None = None,
    version: str | None = None,
) -> Dataset:
    """Discover the Human-1M episodes at ``source`` (a delivery or one shard) and freeze them.

    ``profile`` may be a ``Profile``, its JSON form, a ``Configuration``, a path to a legacy profile file, a path
    to a per-gate benchmark directory or its ``profile.json``, or None for the default profile. ``work_dir``
    keeps gate preparations between runs. ``version`` selects a delivery's version directory
    (``latest_complete`` or a name). Native recordings are not read: convert them with ``egocap-to-human1m``
    first. An episode id claimed by two shards raises ``ValidationError``.
    """
    resolved = resolve_configuration(profile)
    path = Path(source)
    found = scan(path, version=version)
    if not found.episodes and not found.shards:
        reasons = "; ".join(f"{u['path']}: {u['reason']}" for u in found.unreadable) or "no Human-1M shard found"
        raise ValidationError(
            f"no Human-1M episodes found at {path} ({reasons}); native recordings must be converted with "
            "egocap-to-human1m first"
        )
    if found.conflicts:
        raise ValidationError(
            "ambiguous episode ids: "
            + "; ".join(f"{c['episode_id']} in {', '.join(c['paths'])}" for c in found.conflicts)
        )
    return Dataset(found, resolved, work_dir)
