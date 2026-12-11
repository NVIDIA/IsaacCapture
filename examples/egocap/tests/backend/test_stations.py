# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The station registry: its validation, its changes, and the file that keeps it."""

from __future__ import annotations

import json

import pytest

from egocap_web.stations import (
    MAX_STATION_NAME_CHARS,
    MAX_STATIONS,
    TRACKING_DEVICES,
    Station,
    StationError,
    StationNotFoundError,
    StationRegistry,
    StationStore,
    parse_registry,
    station_store_path,
)

BENCH = {
    "name": "Bench A",
    "camera_type": "sensing_gmsl",
    "camera_roles": {"ego": "cam_head", "wrist_left": "cam_left"},
}
CART = {"name": "Cart B", "camera_roles": {"ego": "cam_top", "wrist_right": "cam_grip"}}


def _ids():
    counter = iter(range(1000))
    return lambda: f"st_{next(counter)}"


def _two_stations() -> StationRegistry:
    new_id = _ids()
    return StationRegistry().added(BENCH, new_id).added(CART, new_id)


def _refusal(action) -> str:
    with pytest.raises(StationError) as refused:
        action()
    return refused.value.public_message


def test_two_stations_with_different_cameras_round_trip_through_the_file(tmp_path):
    store = StationStore(tmp_path / "nested" / "stations.json")
    assert store.load() == StationRegistry()
    registry = _two_stations().selecting("st_1")
    store.save(registry)
    assert store.load() == registry
    assert registry.selected.name == "Cart B"
    assert registry.find("st_0").camera_roles == {"ego": "cam_head", "wrist_left": "cam_left", "wrist_right": None}
    assert json.loads(store.path.read_text())["stations"][1] == {
        "id": "st_1",
        "name": "Cart B",
        "camera_type": None,
        "camera_roles": {"ego": "cam_top", "wrist_left": None, "wrist_right": "cam_grip"},
        "headset_address": None,
    }
    assert sorted(path.name for path in store.path.parent.iterdir()) == ["stations.json"]


def test_a_camera_in_two_roles_is_refused_naming_the_camera_and_both_roles():
    duplicate = {"name": "Bench C", "camera_roles": {"ego": "cam_head", "wrist_left": "cam_head"}}
    assert _refusal(lambda: StationRegistry().added(duplicate)) == (
        "camera 'cam_head' cannot fill both ego and wrist_left"
    )
    # The same rule holds when an edit of one role collides with a role already saved.
    registry = _two_stations()
    assert "cannot fill both ego and wrist_right" in _refusal(
        lambda: registry.updated("st_1", {"camera_roles": {"ego": "cam_grip"}})
    )
    assert registry.find("st_1").camera_roles["ego"] == "cam_top"


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"name": "bench a"}, "a station named 'Bench A' already exists"),
        ({"name": "  Bench   A "}, "a station named 'Bench A' already exists"),
        # Punctuation is dropped from the daily log's file name, so this would share Bench A's log.
        ({"name": "Bench_A"}, "a station named 'Bench A' already exists"),
        ({"name": "bench.a!"}, "a station named 'Bench A' already exists"),
        ({"name": "   "}, "station name cannot be empty"),
        ({}, "station name must be text"),
        ({"name": 7}, "station name must be text"),
        ({"name": "x" * (MAX_STATION_NAME_CHARS + 1)}, f"limited to {MAX_STATION_NAME_CHARS} characters"),
        ({"name": "Bay\x071"}, "control characters"),
        ({"name": "New", "camera_type": "webcam"}, "camera_type must be one of"),
        ({"name": "New", "camera_type": "oak_d"}, "camera_type must be one of"),
        ({"name": "New", "camera_roles": {"overhead": "cam"}}, "unknown camera role(s): overhead"),
        ({"name": "New", "camera_roles": {"ego": ""}}, "camera_roles.ego must be a camera name or null"),
        ({"name": "New", "camera_roles": ["cam"]}, "camera_roles must be an object"),
        ({"name": "New", "headset_address": "headset.local"}, "'headset.local' is not an IP address"),
        ({"name": "New", "headset_address": 7}, "headset_address must be an IP address or null"),
        ({"name": "New", "colour": "red", "size": 1}, "unknown station field(s): 'colour', 'size'"),
    ],
)
def test_an_invalid_new_station_is_refused_with_a_specific_reason(fields, reason):
    assert reason in _refusal(lambda: _two_stations().added(fields))


def test_a_change_that_is_not_an_object_is_refused():
    assert _refusal(lambda: StationRegistry().added(["Bench"])) == "a station change must be an object"
    assert _refusal(lambda: _two_stations().updated("st_0", "Bench")) == "a station change must be an object"


def test_a_name_is_tidied_and_a_legacy_body_token_is_ignored():
    registry = StationRegistry().added({"name": "  Bay \t 1 ", "control_token": "secret"}, _ids())
    assert registry.stations[0] == Station(station_id="st_0", name="Bay 1")


def test_a_new_id_that_is_taken_is_drawn_again():
    draws = iter(["st_0", "st_0", "st_9"])
    registry = StationRegistry().added(BENCH, lambda: next(draws)).added(CART, lambda: next(draws))
    assert [station.station_id for station in registry.stations] == ["st_0", "st_9"]


def test_a_real_id_is_generated_when_none_is_supplied():
    station_id = StationRegistry().added(BENCH).stations[0].station_id
    assert station_id.startswith("st_") and len(station_id) == 11


def test_the_registry_is_bounded():
    registry, new_id = StationRegistry(), _ids()
    for index in range(MAX_STATIONS):
        registry = registry.added({"name": f"Station {index}"}, new_id)
    assert f"at most {MAX_STATIONS} stations" in _refusal(lambda: registry.added({"name": "One more"}, new_id))


def test_a_stored_station_of_a_retired_camera_type_reads_as_none_and_the_others_and_its_fields_are_kept():
    stored = {
        "stations": [
            {"id": "st_a", "name": "Old", "camera_type": "oak_d", "camera_roles": {"ego": "cam_head"}},
            {"id": "st_b", "name": "Kept", "camera_type": "sensing_gmsl", "headset_address": "192.168.4.20"},
        ],
    }
    registry = parse_registry(stored)
    old, kept = registry.find("st_a"), registry.find("st_b")
    assert (old.name, old.camera_type, old.camera_roles["ego"]) == ("Old", None, "cam_head")
    assert (kept.camera_type, kept.headset_address) == ("sensing_gmsl", "192.168.4.20")


def test_an_update_of_a_station_to_a_retired_camera_type_is_refused_and_changes_nothing():
    registry = _two_stations()
    assert "camera_type must be one of" in _refusal(lambda: registry.updated("st_0", {"camera_type": "oak_d"}))
    assert registry.find("st_0").camera_type == "sensing_gmsl"


def test_an_update_changes_only_the_fields_it_names():
    registry = _two_stations().updated(
        "st_0", {"name": "Bench Z", "camera_type": None, "headset_address": " 192.168.004.20 ".replace("004", "4")}
    )
    station = registry.find("st_0")
    assert (station.name, station.camera_type, station.headset_address) == ("Bench Z", None, "192.168.4.20")
    assert station.camera_roles == {"ego": "cam_head", "wrist_left": "cam_left", "wrist_right": None}
    cleared = registry.updated("st_0", {"camera_roles": {"wrist_left": None}, "headset_address": None})
    assert cleared.find("st_0").camera_roles["wrist_left"] is None
    assert cleared.find("st_0").headset_address is None
    # Renaming a station to its own name, in another case, is not a duplicate of itself.
    assert registry.updated("st_0", {"name": "bench z"}).find("st_0").name == "bench z"
    assert registry.find("st_1") == _two_stations().find("st_1")


def test_a_station_names_the_tracking_devices_it_requires_and_one_that_names_none_stores_what_it_always_did(
    tmp_path,
):
    store = StationStore(tmp_path / "stations.json")
    # Named in any order, with a repeat: kept once each, in the order the operator is shown them.
    asked = {**CART, "required_devices": ["glove_right", "headset", "glove_right", "glove_left"]}
    registry = StationRegistry().added(BENCH, _ids()).added(asked, lambda: "st_cart")
    assert registry.find("st_0").required_devices == ()
    assert registry.find("st_cart").required_devices == ("headset", "glove_left", "glove_right")
    store.save(registry)
    bench, cart = json.loads(store.path.read_text())["stations"]
    assert "required_devices" not in bench
    assert cart["required_devices"] == ["headset", "glove_left", "glove_right"]
    assert store.load() == registry
    # A file written before stations could require anything reads as requiring nothing.
    assert parse_registry({"stations": [{"id": "st_old", "name": "Old"}]}).find("st_old").required_devices == ()
    # An edit replaces the whole list, leaves every other field alone, and an empty or null list clears it.
    edited = registry.updated("st_cart", {"required_devices": ["controller_left"]})
    assert edited.find("st_cart").required_devices == ("controller_left",)
    assert edited.find("st_cart").camera_roles == registry.find("st_cart").camera_roles
    assert registry.updated("st_cart", {"name": "Cart C"}).find("st_cart").required_devices == (
        "headset",
        "glove_left",
        "glove_right",
    )
    for nothing in ([], None):
        assert registry.updated("st_cart", {"required_devices": nothing}).find("st_cart").required_devices == ()


@pytest.mark.parametrize(
    ("named", "reason"),
    [
        ("headset", "required_devices must be a list of tracking device names"),
        (["headset", 7], "required_devices must be a list of tracking device names"),
        (
            ["headset", "pedal", "elbow"],
            "unknown tracking device(s): 'elbow', 'pedal'; a station can require "
            "headset, controller_left, controller_right, glove_left, glove_right",
        ),
    ],
)
def test_a_requirement_sent_that_names_no_known_tracking_device_is_refused_and_changes_nothing(named, reason):
    registry = _two_stations()
    assert _refusal(lambda: registry.added({"name": "New", "required_devices": named})) == reason
    assert _refusal(lambda: registry.updated("st_0", {"required_devices": named})) == reason


def test_a_refused_requirement_echoes_a_few_short_names_and_never_fails_on_one_that_cannot_be_encoded():
    registry = _two_stations()
    # A name no reply could be encoded with, and far more text than a sentence should carry back.
    unencodable = _refusal(lambda: registry.updated("st_0", {"required_devices": ["\ud800"]}))
    assert unencodable.startswith("unknown tracking device(s): '\\ud800'; a station can require headset")
    unencodable.encode("utf-8")
    many = [f"device_{index}_" + "x" * 5000 for index in range(40)]
    echoed = _refusal(lambda: registry.updated("st_0", {"required_devices": many}))
    assert len(echoed) < 400 and echoed.count("device_") == 5 and "and 35 more" in echoed
    # The same for a field no station has.
    field = _refusal(lambda: registry.updated("st_0", {"\ud800": 1, **{f"f{index}": 1 for index in range(30)}}))
    assert field.startswith("unknown station field(s): ") and len(field) < 400
    field.encode("utf-8")


@pytest.mark.parametrize(
    ("stored", "kept"),
    [
        # A name a newer build wrote: the devices this build knows first, then what it does not know, as written.
        (["tracker_waist", "headset"], ("headset", "tracker_waist")),
        # Edits by hand. A name is the device's id exactly; anything else is a requirement nothing can meet.
        (["Headset"], ("Headset",)),
        (["headset "], ("headset",)),
        ("headset", ("headset",)),
        ([["headset"]], ("['headset']",)),
        ({"headset": True}, ("{'headset': True}",)),
        (1, ("1",)),
        (False, ("False",)),
        ([""], ("''",)),
        (["glove_right", "headset", "headset"], ("headset", "glove_right")),
        (["x" * 500], ("x" * 40,)),
        (["\ud800"], ("'\\ud800'",)),
        (None, ()),
        ([], ()),
    ],
)
def test_a_requirement_read_from_the_file_is_never_dropped_whatever_it_holds(stored, kept, tmp_path):
    bench = {"id": "st_a", "name": "Bench A", "required_devices": stored}
    registry = parse_registry({"selected": "st_a", "stations": [bench, {"id": "st_b", "name": "Cart B"}]})
    # Every station is kept and the one in use stays in use: a file this build cannot fully read must not
    # turn into "no stations", which requires nothing.
    assert [station.name for station in registry.stations] == ["Bench A", "Cart B"]
    assert registry.selected_id == "st_a"
    assert registry.find("st_a").required_devices == kept
    # What is written back keeps a name this build does not know, for the build that does.
    path = tmp_path / "stations.json"
    StationStore(path).save(registry)
    again = StationStore(path).load()
    assert again.find("st_a").required_devices == kept
    # Changing another field keeps the requirement; the wire still refuses to be sent one it does not know.
    assert registry.updated("st_a", {"name": "Bench Z"}).find("st_a").required_devices == kept
    if any(name not in TRACKING_DEVICES for name in kept):
        assert _refusal(lambda: registry.updated("st_a", {"required_devices": list(kept)})).startswith(
            "unknown tracking device(s): "
        )


@pytest.mark.parametrize(
    "planted",
    [
        # A name of a newer build, longer than this build shows; a known name a hand left spaces around; a
        # newer build's richer form; a bare string; and the list this build writes itself.
        ["headset", "tracker_" + "w" * 52],
        [" headset "],
        [{"device": "headset", "min_battery": 20}, {"device": "glove_left"}],
        "headset",
        ["headset", "\ud800"],
        [],
        ["headset", "glove_left"],
    ],
    ids=["a long name", "spaces", "objects", "a bare string", "half a surrogate pair", "empty", "this build's"],
)
def test_a_stored_requirement_is_written_back_as_it_was_read_until_the_requirement_itself_is_edited(
    tmp_path, planted
):
    path = tmp_path / "stations.json"
    bench = {"id": "st_a", "name": "Bench A", "required_devices": planted}
    path.write_text(json.dumps({"selected": "st_a", "stations": [bench, {"id": "st_b", "name": "Cart B"}]}))
    store = StationStore(path)

    def stored() -> object:
        return json.loads(path.read_text())["stations"][0].get("required_devices", "<key gone>")

    # Every save that is not an edit of the requirement: the other station, this station's other fields,
    # the selection, a station added and removed.
    for change in (
        lambda registry: registry.updated("st_b", {"name": "Cart B2"}),
        lambda registry: registry.updated("st_a", {"name": "Bench A1", "camera_roles": {"ego": "cam_head"}}),
        lambda registry: registry.selecting(None),
        lambda registry: registry.selecting("st_a"),
        lambda registry: registry.added({"name": "Third"}, lambda: "st_c"),
        lambda registry: registry.removed("st_c"),
    ):
        _before, after = store.change(change)
        assert stored() == planted
        # What this build makes of it is the same before and after: the requirement is neither lost nor grown.
        assert after.find("st_a").required_devices == store.load().find("st_a").required_devices
    # The requirement edited from the Station tab is what this build writes from then on.
    store.change(lambda registry: registry.updated("st_a", {"required_devices": ["glove_left", "headset"]}))
    assert stored() == ["headset", "glove_left"]
    store.change(lambda registry: registry.updated("st_a", {"required_devices": []}))
    assert stored() == "<key gone>"


@pytest.mark.parametrize(
    "stored",
    [
        [f"device_{index}" for index in range(100_000)],
        ["headset"] * 100_000,
        ["headset"] * 33,
        "x" * 10_000_000,
        ["y" * 10_000_000],
        [{"device": "headset", "notes": "n" * 5000}],
    ],
    ids=["100000 names", "100000 copies", "33 entries", "a 10 MB string", "a 10 MB name", "a 5 KB object"],
)
def test_a_stored_requirement_larger_than_any_station_could_have_makes_the_file_unreadable(stored):
    bench = {"id": "st_a", "name": "Bench A", "required_devices": stored}
    with pytest.raises(StationError) as refused:
        parse_registry({"selected": "st_a", "stations": [bench]})
    assert refused.value.public_message == "required_devices holds more than a station can require"


def test_the_largest_stored_requirement_is_kept_whole_and_stays_small_in_memory():
    names = [f"tracker_{index:02d}_" + "w" * 80 for index in range(32)]
    registry = parse_registry({"stations": [{"id": "st_a", "name": "Bench A", "required_devices": names}]})
    kept = registry.find("st_a").required_devices
    # Every one is a requirement nothing here can meet; each is shown cut short.
    assert len(kept) == 32 and {len(name) for name in kept} == {40}
    assert registry.stored()["stations"][0]["required_devices"] == names


def test_an_update_is_refused_for_a_taken_name_or_bad_roles():
    registry = _two_stations()
    assert _refusal(lambda: registry.updated("st_0", {"name": "CART B"})) == (
        "a station named 'Cart B' already exists"
    )
    assert "camera_roles must be an object" in _refusal(lambda: registry.updated("st_0", {"camera_roles": "cam"}))


def test_an_unknown_station_is_not_found_for_every_change():
    registry = _two_stations()
    for action in (
        lambda: registry.updated("st_7", {"name": "X"}),
        lambda: registry.removed("st_7"),
        lambda: registry.selecting("st_7"),
    ):
        with pytest.raises(StationNotFoundError):
            action()


def test_selection_follows_removal():
    registry = _two_stations().selecting("st_0")
    assert registry.removed("st_1").selected_id == "st_0"
    emptied = registry.removed("st_0")
    assert emptied.selected is None and [station.name for station in emptied.stations] == ["Cart B"]
    assert registry.selecting(None).selected is None


def test_a_station_reports_why_it_cannot_record():
    bench = _two_stations().find("st_0")
    assert bench.problems(None) == []
    assert bench.problems(frozenset({"cam_head", "cam_left"})) == []
    assert bench.problems(frozenset({"cam_head"})) == [
        "camera 'cam_left' (left wrist) is not offered by the capture session"
    ]
    bare = Station(station_id="st_9", name="Bare")
    assert bare.problems(None) == ["no camera is assigned to the ego (head) role"]
    assert bare.problems(frozenset()) == ["no camera is assigned to the ego (head) role"]


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ([], "the station registry must be an object"),
        ({"stations": {}}, "stations must be a list"),
        ({"stations": [{"name": "A"}] * (MAX_STATIONS + 1)}, "stations must be a list"),
        ({"stations": ["Bench"]}, "each station must be an object"),
        ({"stations": [{"name": "A"}]}, "each station needs an id"),
        ({"stations": [{"id": "", "name": "A"}]}, "each station needs an id"),
        ({"stations": [{"id": "a", "name": "A"}, {"id": "a", "name": "B"}]}, "station id 'a' appears twice"),
        ({"stations": [{"id": "a", "name": "A"}, {"id": "b", "name": "a"}]}, "a station named 'A' already exists"),
        ({"stations": [{"id": "a", "name": "A"}], "selected": "b"}, "selected station is not in the registry"),
        ({"stations": [{"id": "a", "name": "A"}], "selected": 1}, "selected station is not in the registry"),
    ],
)
def test_a_hand_edited_registry_must_hold_to_the_same_rules(raw, reason):
    assert reason in _refusal(lambda: parse_registry(raw))


def test_an_empty_object_is_an_empty_registry():
    assert parse_registry({}) == StationRegistry()


@pytest.mark.parametrize("content", [b"not json", b"\xff\xfe", b"[1, 2]"])
def test_an_unusable_file_is_refused_on_load_and_set_aside_on_the_next_change(tmp_path, content):
    store = StationStore(tmp_path / "stations.json")
    store.path.write_bytes(content)
    with pytest.raises(StationError):
        store.load()
    before, after = store.change(lambda registry: registry.added(BENCH, _ids()))
    assert before == StationRegistry() and store.load() == after
    assert (tmp_path / "stations.json.invalid").read_bytes() == content


def test_a_refused_change_leaves_the_file_as_it_was(tmp_path):
    store = StationStore(tmp_path / "stations.json")
    store.save(_two_stations())
    saved = store.path.read_text()
    with pytest.raises(StationError):
        store.change(lambda registry: registry.added({"name": "Bench A"}))
    assert store.path.read_text() == saved
    assert sorted(path.name for path in tmp_path.iterdir()) == ["stations.json"]


def test_the_registry_sits_beside_the_operator_settings(tmp_path):
    assert station_store_path(tmp_path / ".egocap" / "operator_settings.json") == (
        tmp_path / ".egocap" / "stations.json"
    )
