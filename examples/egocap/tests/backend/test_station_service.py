# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station service: when the station in use may change, and what a change does to the live session."""

from __future__ import annotations

import json

import pytest

from egocap_web.station_service import STATION_CHANGING, TAKE_IN_PROGRESS, StationService, session_adapter
from egocap_web.stations import StationError, StationNotFoundError, StationStore

BENCH = {"name": "Bench A", "camera_roles": {"ego": "cam_head", "wrist_left": "cam_left"}}
CART = {"name": "Cart B", "camera_roles": {"ego": "cam_top"}}


class _Session:
    """A stand-in live session that records what the service asked of it."""

    def __init__(self):
        self.offered: frozenset[str] | None = frozenset({"cam_head", "cam_left", "cam_top"})
        self.blocked: str | None = None
        self.rotation_refusal: str | None = None
        self.rename_failure: OSError | None = None
        self.events: list[tuple[str, str]] = []
        #: The tracking devices the capture session reports; None while it has said nothing yet.
        self.reported: frozenset[str] | None = None

    def adapter(self):
        return session_adapter(
            offered_cameras=lambda: self.offered,
            change_blocked=lambda: self.blocked,
            show_label=lambda label: self.events.append(("show", label)),
            rotate_batch=self._rotate,
            renamed=self._renamed,
            reported_devices=lambda: self.reported,
        )

    def _renamed(self, previous: str, name: str) -> None:
        if self.rename_failure is not None:
            raise self.rename_failure
        self.events.append(("renamed", f"{previous} -> {name}"))

    async def _rotate(self) -> None:
        if self.rotation_refusal is not None:
            raise StationError(self.rotation_refusal)
        self.events.append(("rotate", ""))


def _service(tmp_path, session: _Session | None = None) -> tuple[StationService, _Session]:
    session = session or _Session()
    return StationService(StationStore(tmp_path / "stations.json"), session.adapter(), "Deployment"), session


async def _with_two_stations(tmp_path) -> tuple[StationService, _Session, str, str]:
    service, session = _service(tmp_path)
    bench = await service.add(BENCH)
    cart = await service.add(CART)
    return service, session, bench.station_id, cart.station_id


async def test_an_empty_registry_keeps_the_deployment_label_and_blocks_nothing(tmp_path):
    service, session = _service(tmp_path)
    assert service.label() == "Deployment" and service.block_reason() is None
    assert service.listing(private=False) == {
        "stations": [],
        "selected": None,
        "roles": ["ego", "wrist_left", "wrist_right"],
        "camera_types": ["sensing_gmsl", "oak_d"],
        "tracking_devices": [
            {"id": "headset", "name": "Headset"},
            {"id": "controller_left", "name": "Left controller"},
            {"id": "controller_right", "name": "Right controller"},
            {"id": "glove_left", "name": "Left glove"},
            {"id": "glove_right", "name": "Right glove"},
        ],
        "label": "Deployment",
        "locked_reason": None,
    }
    assert session.events == []


async def test_adding_stations_changes_nothing_about_the_session_but_then_one_must_be_selected(tmp_path):
    service, session, bench_id, _ = await _with_two_stations(tmp_path)
    assert session.events == [] and service.label() == "Deployment"
    assert service.block_reason() == "select a station before recording"
    await service.select(bench_id)
    assert service.block_reason() is None


async def test_selecting_a_station_relabels_the_session_and_rotates_the_batch(tmp_path):
    service, session, bench_id, cart_id = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    assert service.label() == "Bench A"
    # Rotated first: a session still open under the old label must never receive a take for the new one.
    assert session.events == [("rotate", ""), ("show", "Bench A")]
    session.events.clear()
    await service.select(cart_id)
    assert session.events == [("rotate", ""), ("show", "Cart B")]  # another station: nothing is carried over
    session.events.clear()
    await service.select(cart_id)  # no change of label, so nothing to apply
    assert session.events == []
    await service.select(None)
    assert service.label() == "Deployment" and session.events[-1] == ("show", "Deployment")


async def test_switching_is_blocked_during_a_take_and_allowed_afterwards(tmp_path):
    service, session, bench_id, cart_id = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    session.events.clear()
    session.blocked = TAKE_IN_PROGRESS
    for change in (
        lambda: service.select(cart_id),
        lambda: service.select(None),
        lambda: service.update(bench_id, {"name": "Bench Z"}),
        lambda: service.update(bench_id, {"camera_type": "oak_d"}),
        lambda: service.remove(bench_id),
    ):
        with pytest.raises(StationError) as refused:
            await change()
        assert refused.value.public_message == TAKE_IN_PROGRESS
    assert service.registry.selected_id == bench_id and service.label() == "Bench A" and session.events == []
    assert service.listing(private=False)["locked_reason"] == TAKE_IN_PROGRESS
    # A station that is not in use is unaffected by the take, so it can still be edited, added or deleted.
    await service.update(cart_id, {"name": "Cart C"})
    await service.remove(cart_id)
    cart_id = (await service.add(CART)).station_id
    session.blocked = None
    await service.select(cart_id)
    assert service.label() == "Cart B"


async def test_a_take_is_held_for_the_moment_the_station_in_use_is_being_changed(tmp_path, monkeypatch):
    service, session, bench_id, cart_id = await _with_two_stations(tmp_path)
    during: list[tuple[str | None, str]] = []
    change = StationStore.change

    def writing(self, apply):
        # What a take admitted while the registry file is being written would be told, and labelled with.
        during.append((service.block_reason(), service.label()))
        return change(self, apply)

    monkeypatch.setattr(StationStore, "change", writing)
    await service.select(bench_id)
    assert during == [(STATION_CHANGING, "Deployment")]
    assert service.block_reason() is None and service.label() == "Bench A"
    # A change of the station in use that leaves the label alone holds a take too: one admitted while the
    # file is written would record against the camera assignments being replaced.
    session.events.clear()
    await service.update(bench_id, {"camera_roles": {"wrist_left": None}})
    assert during[-1] == (STATION_CHANGING, "Bench A") and service.block_reason() is None
    # The batch ends with the roles in effect as with the label: a session keeps the calibration files and
    # the record of the roles it opened with. The label itself did not change.
    assert session.events == [("rotate", "")]
    # A change that does not touch the station in use holds nothing.
    await service.update(cart_id, {"camera_roles": {"wrist_left": None}})
    assert during[-1] == (None, "Bench A")
    await service.remember_headset_address(bench_id, None, "10.0.0.42")
    assert during[-1] == (None, "Bench A")
    # A refused change releases the hold as well.
    session.rotation_refusal = "an episode is active"
    with pytest.raises(StationError):
        await service.select(cart_id)
    assert service.block_reason() is None


async def test_renaming_the_station_in_use_carries_its_day_to_the_new_name(tmp_path):
    service, session, bench_id, _ = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    session.events.clear()
    await service.update(bench_id, {"name": "Bench Z"})
    assert service.label() == "Bench Z"
    # The same station under a new name: the batch rotates, the label changes, and its day follows it.
    assert session.events == [("rotate", ""), ("show", "Bench Z"), ("renamed", "Bench A -> Bench Z")]
    session.events.clear()
    await service.update(bench_id, {"camera_roles": {"wrist_left": None}})
    assert service.registry.selected.camera_roles == {"ego": "cam_head", "wrist_left": None, "wrist_right": None}
    assert session.events == [("rotate", "")]  # the label did not change; the roles in effect did


async def test_a_station_that_is_not_in_use_has_its_rename_recorded_too(tmp_path):
    service, session, bench_id, other_id = await _with_two_stations(tmp_path)
    other_name = next(s.name for s in service.registry.stations if s.station_id == other_id)
    await service.select(bench_id)
    session.events.clear()
    session.blocked = TAKE_IN_PROGRESS  # a take is being recorded on the station in use: this is still allowed
    await service.update(other_id, {"name": "Cart Y"})
    # The station in use is untouched: no rotation, no new label. The other station's old name is remembered.
    assert service.label() == "Bench A" and session.events == [("renamed", f"{other_name} -> Cart Y")]
    session.events.clear()
    # With no station in use at all, a rename is recorded as well.
    session.blocked = None
    await service.select(None)
    session.events.clear()
    await service.update(bench_id, {"name": "Bench Z"})
    assert session.events == [("renamed", "Bench A -> Bench Z")]


async def test_a_rename_is_kept_even_when_its_day_cannot_be_carried_over(tmp_path, caplog):
    service, session, bench_id, _ = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    session.rename_failure = OSError("disk full")
    await service.update(bench_id, {"name": "Bench Z"})
    # The rename is saved and live; failing it now would leave the page and the registry disagreeing.
    assert (
        service.label() == "Bench Z" and StationStore(tmp_path / "stations.json").load().selected.name == "Bench Z"
    )
    assert "Could not carry the day's timeline" in caplog.text


async def test_the_headset_address_is_remembered_even_during_a_take(tmp_path):
    service, session, bench_id, _ = await _with_two_stations(tmp_path)
    await service.remember_headset_address(bench_id, None, "10.0.0.42")  # nothing in use: nothing to remember
    assert all(station.headset_address is None for station in service.registry.stations)
    await service.select(bench_id)
    session.events.clear()
    session.blocked = TAKE_IN_PROGRESS
    await service.remember_headset_address(bench_id, None, "10.0.0.42")
    assert service.registry.selected.headset_address == "10.0.0.42"
    assert StationStore(tmp_path / "stations.json").load().selected.headset_address == "10.0.0.42"
    assert session.events == []  # nothing about what is recorded changed


async def test_deleting_the_station_in_use_returns_to_the_deployment_label(tmp_path):
    service, session, bench_id, _ = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    await service.remove(bench_id)
    assert service.registry.selected is None and service.label() == "Deployment"
    assert session.events[-2:] == [("rotate", ""), ("show", "Deployment")]
    assert service.block_reason() == "select a station before recording"


async def test_a_refused_rotation_refuses_the_whole_change(tmp_path):
    service, session, bench_id, _ = await _with_two_stations(tmp_path)
    session.rotation_refusal = "an episode is active"
    with pytest.raises(StationError):
        await service.select(bench_id)
    assert service.registry.selected is None and service.label() == "Deployment"
    assert StationStore(tmp_path / "stations.json").load().selected is None
    assert session.events == []


async def test_a_refused_change_never_rotates_the_batch(tmp_path):
    service, session, bench_id, _ = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    session.events.clear()
    with pytest.raises(StationError):
        await service.update(bench_id, {"name": "Cart B"})
    with pytest.raises(StationNotFoundError):
        await service.select("st_missing")
    assert session.events == [] and service.label() == "Bench A"


async def test_the_station_in_use_blocks_recording_until_it_can_record(tmp_path):
    service, session, bench_id, _ = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    session.offered = frozenset({"cam_head"})
    assert service.block_reason() == (
        "station 'Bench A': camera 'cam_left' (left wrist) is not offered by the capture session"
    )
    await service.update(bench_id, {"camera_roles": {"ego": None, "wrist_left": None}})
    assert service.block_reason() == "station 'Bench A': no camera is assigned to the ego (head) role"
    session.offered = None  # before a capture session is accepted only the assignment itself is judged
    await service.update(bench_id, {"camera_roles": {"ego": "cam_elsewhere"}})
    assert service.block_reason() is None


async def test_the_listing_shows_each_stations_problems_and_keeps_the_headset_address_private(tmp_path):
    service, session, bench_id, cart_id = await _with_two_stations(tmp_path)
    await service.update(cart_id, {"headset_address": "192.168.4.20", "camera_roles": {"ego": "cam_gone"}})
    await service.select(bench_id)
    public = service.listing(private=False)
    assert public["selected"] == bench_id and public["label"] == "Bench A"
    assert [station["problems"] for station in public["stations"]] == [
        [],
        ["camera 'cam_gone' (ego (head)) is not offered by the capture session"],
    ]
    assert all("headset_address" not in station for station in public["stations"])
    private = service.listing(private=True)
    assert [station["headset_address"] for station in private["stations"]] == [None, "192.168.4.20"]


async def test_the_registry_survives_a_restart(tmp_path):
    service, _, bench_id, _ = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    restarted, session = _service(tmp_path)
    assert restarted.label() == "Bench A" and restarted.registry == service.registry
    assert session.events == []  # startup publishes the label itself; nothing is rotated


async def test_an_unreadable_registry_starts_empty_with_a_warning_until_it_is_replaced(tmp_path):
    (tmp_path / "stations.json").write_text("not json")
    service, _ = _service(tmp_path)
    unreadable = "Saved stations are unreadable. Adding a station replaces them."
    assert service.registry.stations == ()
    assert service.listing(private=False)["warning"] == unreadable
    # Whatever the file held of stations and what they require is not known here: nothing is recorded on it.
    # The reason is the warning's words, without the full stop each place that prints a reason adds.
    assert service.block_reason() == "Saved stations are unreadable. Adding a station replaces them"
    await service.add(BENCH)
    assert "warning" not in service.listing(private=False)
    assert service.block_reason() == "select a station before recording"
    assert (tmp_path / "stations.json.invalid").read_text() == "not json"


async def test_a_registry_that_cannot_be_read_starts_empty_with_a_warning_and_is_not_set_aside(
    tmp_path, monkeypatch
):
    path = tmp_path / "stations.json"
    path.write_text('{"stations": [{"id": "st_1", "name": "Bench A"}]}')

    def denied(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(StationStore, "load", denied)
    service, _ = _service(tmp_path)
    denied_sentence = "Saved stations cannot be read. Check the registry file's permissions."
    assert service.registry.stations == ()
    assert service.listing(private=False)["warning"] == denied_sentence
    # Held with the same words: the file may hold stations that require devices.
    assert service.block_reason() == "Saved stations cannot be read. Check the registry file's permissions"
    assert path.exists() and not (tmp_path / "stations.json.invalid").exists()


async def test_an_address_decided_for_another_station_or_another_saved_address_is_not_written(tmp_path):
    service, session, bench_id, cart_id = await _with_two_stations(tmp_path)
    await service.update(cart_id, {"headset_address": "10.0.0.9"})
    # Decided while Bench A was in use; Cart B was put in use before the write. Its own address stays.
    await service.select(cart_id)
    await service.remember_headset_address(bench_id, None, "10.0.0.42")
    assert service.registry.selected.headset_address == "10.0.0.9"
    # Decided for an address the operator has replaced since: the operator's entry stays.
    await service.remember_headset_address(cart_id, "10.0.0.7", "10.0.0.42")
    assert service.registry.selected.headset_address == "10.0.0.9"
    assert StationStore(tmp_path / "stations.json").load().selected.headset_address == "10.0.0.9"
    await service.remember_headset_address(cart_id, "10.0.0.9", "10.0.0.42")
    assert service.registry.selected.headset_address == "10.0.0.42"


async def test_the_listing_says_what_each_station_requires_and_what_a_station_can_require(tmp_path):
    service, session, bench_id, cart_id = await _with_two_stations(tmp_path)
    await service.update(cart_id, {"required_devices": ["glove_right", "headset"]})
    listing = service.listing(private=False)
    assert [station["required_devices"] for station in listing["stations"]] == [[], ["headset", "glove_right"]]
    assert [device["id"] for device in listing["tracking_devices"]] == [
        "headset",
        "controller_left",
        "controller_right",
        "glove_left",
        "glove_right",
    ]
    assert StationStore(tmp_path / "stations.json").load().find(cart_id).required_devices == (
        "headset",
        "glove_right",
    )
    # While the capture session has said nothing of its devices, nothing is said of what it lacks.
    assert [station["unreported_devices"] for station in listing["stations"]] == [[], []]
    # A device a station requires that the capture session here does not report can never be connected here:
    # the listing says so, so the Station tab can, before anybody presses Record.
    session.reported = frozenset({"headset", "controller_left", "controller_right"})
    assert [station["unreported_devices"] for station in service.listing(private=False)["stations"]] == [
        [],
        ["glove_right"],
    ]
    session.reported = frozenset({"headset", "glove_right"})
    assert service.listing(private=False)["stations"][1]["unreported_devices"] == []
    # Nothing recorded changes with a requirement: no rotation and no new label, even for the station in use.
    await service.select(cart_id)
    session.events.clear()
    await service.update(cart_id, {"required_devices": []})
    assert session.events == [] and service.registry.selected.required_devices == ()


async def test_what_the_station_in_use_requires_cannot_change_during_a_take(tmp_path):
    service, session, bench_id, cart_id = await _with_two_stations(tmp_path)
    await service.select(bench_id)
    session.blocked = TAKE_IN_PROGRESS
    with pytest.raises(StationError) as refused:
        await service.update(bench_id, {"required_devices": ["headset"]})
    assert refused.value.public_message == TAKE_IN_PROGRESS
    assert service.registry.selected.required_devices == ()
    # A station that is not in use can be changed at any time.
    await service.update(cart_id, {"required_devices": ["headset"]})
    assert service.registry.find(cart_id).required_devices == ("headset",)


async def test_a_requirement_read_from_the_file_that_names_no_known_device_is_listed_as_one_nothing_reports(
    tmp_path,
):
    bench = {"id": "st_a", "name": "Bench A", "required_devices": ["headset", "tracker_waist"]}
    (tmp_path / "stations.json").write_text(json.dumps({"selected": "st_a", "stations": [bench]}))
    service, session = _service(tmp_path)
    session.reported = frozenset({"headset"})
    listed = service.listing(private=False)["stations"][0]
    assert listed["required_devices"] == ["headset", "tracker_waist"]
    assert listed["unreported_devices"] == ["tracker_waist"]
    # An adapter built without the session's devices says nothing of them.
    quiet = session_adapter(
        offered_cameras=lambda: None,
        change_blocked=lambda: None,
        show_label=lambda label: None,
        rotate_batch=session._rotate,
        renamed=lambda previous, name: None,
    )
    assert quiet.reported_devices() is None
