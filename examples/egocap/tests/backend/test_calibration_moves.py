# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The lens files follow their camera when the roles change: every change of three cameras over three roles,
every point a move can stop at, and what a start then makes of the directory."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import threading
from datetime import datetime
from pathlib import Path

import pytest

from egocap.calibration import station_store
from egocap.calibration.files import HEAD_EXTRINSICS, ROLE_INTRINSICS, WRIST_OFFSETS
from egocap_web import calibration_moves as cm

ROLES = tuple(ROLE_INTRINSICS)
CAMERAS = ("cam_a", "cam_b", "cam_c")
BEFORE = dict(zip(ROLES, CAMERAS, strict=True))
HEAD, LEFT, RIGHT = (ROLE_INTRINSICS[role] for role in ROLES)
NOON = datetime(2026, 3, 4, 12, 0, 0)
STAMPED, UNSTAMPED, MISSING = "stamped", "unstamped", "missing"


class Killed(BaseException):
    """The process stopping between two file operations: nothing catches it, as nothing catches a power cut."""


def _put(directory: Path, name: str, camera: str | None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    record = {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "made_under": name}
    (directory / name).write_text(json.dumps(record if camera is None else {**record, "camera": camera}))


def _station(tmp_path: Path, states: dict[str, str] | None = None, roles: dict | None = None) -> Path:
    """A calibration directory whose lens files are each stamped for the camera in their role, unstamped or
    missing, beside the two files that never move and a recordings tree nothing may touch."""
    directory = tmp_path / "calibration"
    directory.mkdir(parents=True)
    for role, camera in (roles or BEFORE).items():
        state = (states or {}).get(role, STAMPED)
        if state != MISSING and camera is not None:
            _put(directory, ROLE_INTRINSICS[role], camera if state == STAMPED else None)
    _put(directory, HEAD_EXTRINSICS, (roles or BEFORE)["ego"])
    (directory / WRIST_OFFSETS).write_text("{}")
    session = tmp_path / "recordings" / "session_1"
    session.mkdir(parents=True)
    for name in (HEAD, LEFT, RIGHT, "camera_roles.json"):
        (session / name).write_text(json.dumps({"session": name}))
    return directory


def _hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _live(directory: Path) -> dict[str, str]:
    """Every file directly in the calibration directory, by name: what a reader of the station's files sees."""
    return {name: digest for name, digest in _hashes(directory).items() if "/" not in name}


def _kept(directory: Path) -> set[str]:
    return {digest for name, digest in _hashes(directory).items() if name.startswith("history/")}


class Saved:
    """Stands for the registry: counts each save of the roles and keeps what a start was handed."""

    def __init__(self) -> None:
        self.times = 0
        self.handed: list = []

    def __call__(self, journal_roles=None) -> None:
        self.times += 1
        self.handed.append(journal_roles)


def _assignments():
    """Every way of giving three cameras to three roles with any number of roles left empty."""
    for cameras in itertools.product((*CAMERAS, None), repeat=3):
        named = [camera for camera in cameras if camera is not None]
        if len(set(named)) == len(named):
            yield dict(zip(ROLES, cameras, strict=True))


def _recorded_bytes(content: bytes, camera: str) -> bytes:
    """A file that names no camera once it is recorded as a camera's, stated a second time: the same record
    with the one key, in the form every calibration file is written in."""
    return json.dumps({**json.loads(content), "camera": camera}, indent=2, sort_keys=True).encode()


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _following(directory: Path, before: dict, after: dict, labels: dict | None = None) -> cm.MovePlan:
    """The plan of a change whose every question is answered "follow": the operator says each file that names
    no camera was made with the camera that had its role."""
    asked = cm.plan_moves(directory, before, after, labels).asks
    return cm.plan_moves(directory, before, after, labels, {ask.file: "follow" for ask in asked})


def _expected(directory: Path, states: dict[str, str], after: dict, follow: frozenset[str]):
    """The rule, stated a second time, for files that each lie under the role of the camera they were made
    with: what each role's file name holds afterwards, the steps by source and destination, what the history
    holds, and the file in whose way the change is refused (None when it is made). A file that names no camera
    is recorded as its role's camera's only where the role changes hands and ``follow`` names the file; from
    there every file that names a camera follows it, is set aside, or stays, and none moves over a file that
    names none."""
    content = {role: (directory / ROLE_INTRINSICS[role]).read_bytes() for role in ROLES if states[role] != MISSING}
    untouched = {ROLE_INTRINSICS[role]: _sha(held) for role, held in content.items()}
    steps, history, names = set(), set(), {}
    for role in content:
        if states[role] == STAMPED:
            names[role] = BEFORE[role]
        elif after[role] != BEFORE[role] and ROLE_INTRINSICS[role] in follow:
            history.add(_sha(content[role]))
            content[role] = _recorded_bytes(content[role], BEFORE[role])
            names[role] = BEFORE[role]
            steps.add((ROLE_INTRINSICS[role], ROLE_INTRINSICS[role]))
    role_after = {camera: role for role, camera in after.items() if camera is not None}
    final = dict(content)
    arrivals = {}
    for role, camera in names.items():
        target = role_after.get(camera)
        if target == role or (target is None and after[role] is None):
            continue
        if target is not None and target in content and target not in names:
            # A file that names no camera stands where this lens would arrive, and stays: nothing is done.
            return untouched, set(), set(), ROLE_INTRINSICS[target]
        history.add(_sha(content[role]))
        steps.add((ROLE_INTRINSICS[role], None if target is None else ROLE_INTRINSICS[target]))
        del final[role]
        if target is not None:
            arrivals[target] = content[role]
    final.update(arrivals)
    return {ROLE_INTRINSICS[role]: _sha(held) for role, held in final.items()}, steps, history, None


CHANGES = [
    pytest.param(
        dict(zip(ROLES, states, strict=True)),
        after,
        id=f"{'-'.join(states)}:{'-'.join(str(c) for c in after.values())}",
    )
    for states in itertools.product((STAMPED, UNSTAMPED, MISSING), repeat=3)
    for after in _assignments()
]


def _subsets(names: list[str]):
    """Every choice of files to answer "follow" for; the first is none of them, the default."""
    for size in range(len(names) + 1):
        yield from (frozenset(chosen) for chosen in itertools.combinations(names, size))


@pytest.mark.parametrize(("states", "after"), CHANGES)
def test_every_change_of_three_cameras_with_every_answer_stamps_no_file_but_one_answered_to_follow(
    tmp_path, states, after
):
    asked = [ROLE_INTRINSICS[role] for role in ROLES if states[role] == UNSTAMPED and after[role] != BEFORE[role]]
    for number, follow in enumerate(_subsets(asked)):
        root = tmp_path / str(number)
        directory = _station(root, states)
        before_all, before_live = _hashes(root), _live(directory)
        final, steps, history, in_the_way = _expected(directory, states, after, follow)
        answers = {name: "follow" if name in follow else "stay" for name in asked}
        # No answer at all is the answer "stay" for every file.
        plan = cm.plan_moves(directory, BEFORE, after, None, answers if follow else None)
        # Planning reads: nothing on disk differs for it.
        assert _hashes(root) == before_all
        # Each file that names no camera under a role that changes hands is asked about, and no other.
        assert [(ask.file, ask.camera, ask.answer) for ask in plan.asks] == [
            (name, BEFORE[cm._role_of_file(name)], answers[name]) for name in asked
        ]
        saved = Saved()
        if in_the_way is not None:
            # A stamped lens would have to arrive where a file that names none stays: refused, nothing done.
            assert plan.refusal.startswith(f"{in_the_way} names no camera and stays where it is")
            assert plan.steps == () and plan.will == ()
            with pytest.raises(cm.MoveRefused):
                cm.apply_moves(directory, plan, saved, {"roles": after}, now=NOON)
            assert saved.times == 0 and _hashes(root) == before_all
            continue
        assert plan.refusal is None
        assert {(step.source, step.destination) for step in plan.steps} == steps
        # A file is recorded only by the answer "follow", and before anything is done about where it then goes.
        assert {step.source for step in plan.steps if step.stamps} == set(follow)
        kinds = [step.stamps for step in plan.steps]
        assert kinds == sorted(kinds, reverse=True)
        # Every step and every file asked about is spoken of.
        assert len(plan.will) == len(plan.did) and bool(plan.will) == bool(plan.steps or asked)
        cm.apply_moves(directory, plan, saved, {"roles": after}, now=NOON)
        assert saved.times == 1
        live = _live(directory)
        # Each file that names a camera is under the role of its camera or gone from the role names; one that
        # names none is where it was; the head camera's position and the wrist offsets are where and what they
        # were; nothing else is there.
        others = {name: digest for name, digest in before_live.items() if name not in ROLE_INTRINSICS.values()}
        assert live == {**others, **final}
        # Every file removed from or replaced under a role's name is in the history, byte for byte, and so is
        # each file as it was before it named a camera.
        assert _kept(directory) == history
        for role, camera in after.items():
            name = ROLE_INTRINSICS[role]
            if states[role] == UNSTAMPED and name not in follow:
                # Not answered to follow: the same bytes under the same name, and no copy in the history.
                assert live[name] == before_live[name] and before_live[name] not in _kept(directory)
            named = json.loads((directory / name).read_text()).get("camera") if name in live else None
            # No role holds another camera's file.
            assert named is None or camera is None or named == camera
        # No file anywhere holds a camera's name it did not hold before, but one answered to follow.
        stamped_now = {
            digest for digest in (*live.values(), *_kept(directory)) if digest not in before_all.values()
        }
        assert len(stamped_now) <= len(follow)
        # Nothing outside the calibration directory is touched: no session, no file beside it.
        outside = {name: digest for name, digest in _hashes(root).items() if not name.startswith("calibration/")}
        assert outside == {
            name: digest for name, digest in before_all.items() if not name.startswith("calibration/")
        }


@pytest.mark.parametrize("after", list(_assignments()), ids=lambda after: "-".join(map(str, after.values())))
def test_a_head_position_that_names_no_camera_is_recorded_by_no_change_but_one_answered_to_follow(tmp_path, after):
    for number, (state, follow) in enumerate(itertools.product((STAMPED, UNSTAMPED), (False, True))):
        root = tmp_path / str(number)
        directory = _station(root, dict.fromkeys(ROLES, state))
        position = _unstamp_position(directory)
        lenses = {name: (directory / name).read_bytes() for name in ROLE_INTRINSICS.values()}
        asked = after["ego"] != BEFORE["ego"]
        plan = cm.plan_moves(
            directory, BEFORE, after, None, {HEAD_EXTRINSICS: "follow"} if follow and asked else None
        )
        # Asked about exactly when the head role changes hands; it never refuses a change, since it never moves.
        assert (HEAD_EXTRINSICS in [ask.file for ask in plan.asks]) == asked and plan.refusal is None
        cm.apply_moves(directory, plan, Saved(), {"roles": after}, now=NOON)
        if follow and asked:
            assert (directory / HEAD_EXTRINSICS).read_bytes() == _recorded_bytes(position, "cam_a")
            assert _sha(position) in _kept(directory)
        else:
            # The same bytes, and no copy of it anywhere: nothing was recorded in it.
            assert (directory / HEAD_EXTRINSICS).read_bytes() == position and _sha(position) not in _kept(
                directory
            )
        if state == UNSTAMPED:
            # Lens files that name no camera, with no answer given for them, are as they were.
            assert {name: (directory / name).read_bytes() for name in lenses} == lenses


# --- the sentences ---------------------------------------------------------------------------------------------


def test_a_swap_of_the_wrists_says_what_it_will_do_and_afterwards_what_it_did(tmp_path):
    directory = _station(tmp_path)
    after = {"ego": "cam_a", "wrist_left": "cam_c", "wrist_right": "cam_b"}
    plan = cm.plan_moves(directory, BEFORE, after)
    assert plan.will == (
        "left_wrist_camera_intrinsics.json (camera 'cam_b') moves to right_wrist_camera_intrinsics.json",
        "right_wrist_camera_intrinsics.json (camera 'cam_c') moves to left_wrist_camera_intrinsics.json",
    )
    assert plan.did == (
        "left_wrist_camera_intrinsics.json (camera 'cam_b') moved to right_wrist_camera_intrinsics.json",
        "right_wrist_camera_intrinsics.json (camera 'cam_c') moved to left_wrist_camera_intrinsics.json",
    )
    assert [(step.source, step.camera, step.destination) for step in plan.steps] == [
        (LEFT, "cam_b", RIGHT),
        (RIGHT, "cam_c", LEFT),
    ]


def test_a_camera_that_leaves_every_role_has_its_lens_set_aside_and_a_role_left_without_one_says_so(tmp_path):
    directory = _station(tmp_path)
    after = {"ego": "cam_a", "wrist_left": "cam_c", "wrist_right": "cam_d"}
    plan = cm.plan_moves(directory, BEFORE, after, {"cam_d": "J4", "cam_b": "J2"})
    assert plan.will == (
        "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') is set aside in the calibration "
        "history: 'cam_b' fills no role",
        "right_wrist_camera_intrinsics.json (camera 'cam_c') moves to left_wrist_camera_intrinsics.json",
        "the right wrist role will have no lens file: calibrate the lens of 'cam_d' (port label 'J4')",
    )
    assert plan.did == (
        "left_wrist_camera_intrinsics.json (camera 'cam_b', port label 'J2') was set aside in the calibration "
        "history: 'cam_b' fills no role",
        "right_wrist_camera_intrinsics.json (camera 'cam_c') moved to left_wrist_camera_intrinsics.json",
        "the right wrist role has no lens file: calibrate the lens of 'cam_d' (port label 'J4')",
    )


def test_the_head_cameras_position_stays_and_the_plan_says_what_the_new_head_camera_needs(tmp_path):
    directory = _station(tmp_path)
    after = {"ego": "cam_c", "wrist_left": "cam_b", "wrist_right": "cam_a"}
    plan = cm.plan_moves(directory, BEFORE, after)
    assert plan.will == (
        "head_camera_intrinsics.json (camera 'cam_a') moves to right_wrist_camera_intrinsics.json",
        "right_wrist_camera_intrinsics.json (camera 'cam_c') moves to head_camera_intrinsics.json",
        "head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_c' before recording",
    )
    assert plan.did[-1] == (
        "head_camera_extrinsics.json stayed: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_c' before recording"
    )
    before = _hashes(directory)[HEAD_EXTRINSICS]
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert _hashes(directory)[HEAD_EXTRINSICS] == before and _hashes(directory)[WRIST_OFFSETS]


@pytest.mark.parametrize("position", ["{", None])
def test_a_head_position_that_cannot_be_read_or_is_not_there_is_not_spoken_of(tmp_path, position):
    directory = _station(tmp_path)
    (directory / HEAD_EXTRINSICS).unlink()
    if position is not None:
        (directory / HEAD_EXTRINSICS).write_text(position)
    plan = cm.plan_moves(directory, BEFORE, {"ego": "cam_c", "wrist_left": "cam_b", "wrist_right": "cam_a"})
    assert len(plan.will) == 2 and not any("extrinsics" in sentence for sentence in plan.will)
    assert not any(step.stamps for step in plan.steps)


# --- a file that names no camera, under a role that changes hands ---------------------------------------------


HEAD_GOES = {"ego": "cam_c", "wrist_left": "cam_b", "wrist_right": "cam_a"}


def _unstamp_position(directory: Path) -> bytes:
    (directory / HEAD_EXTRINSICS).write_text(json.dumps({"pose_source": "openxr", "T": [[1, 0], [0, 1]]}))
    return (directory / HEAD_EXTRINSICS).read_bytes()


def test_a_swap_answered_to_follow_first_records_each_unnamed_lens_file_and_says_so_before_it_moves(tmp_path):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED, "wrist_right": UNSTAMPED})
    left, right = (directory / LEFT).read_bytes(), (directory / RIGHT).read_bytes()
    plan = cm.plan_moves(directory, BEFORE, SWAP, {"cam_c": "J3"}, {LEFT: "follow", RIGHT: "follow"})
    assert [(ask.file, ask.answer) for ask in plan.asks] == [(LEFT, "follow"), (RIGHT, "follow")]
    assert plan.will == (
        "left_wrist_camera_intrinsics.json names no camera: it is recorded as the lens of 'cam_b', which fills "
        "the left wrist role now",
        "right_wrist_camera_intrinsics.json names no camera: it is recorded as the lens of 'cam_c' (port label "
        "'J3'), which fills the right wrist role now",
        "left_wrist_camera_intrinsics.json (camera 'cam_b') moves to right_wrist_camera_intrinsics.json",
        "right_wrist_camera_intrinsics.json (camera 'cam_c', port label 'J3') moves to "
        "left_wrist_camera_intrinsics.json",
    )
    assert plan.did == (
        "left_wrist_camera_intrinsics.json named no camera: it was recorded as the lens of 'cam_b', which filled "
        "the left wrist role until this change",
        "right_wrist_camera_intrinsics.json named no camera: it was recorded as the lens of 'cam_c' (port label "
        "'J3'), which filled the right wrist role until this change",
        "left_wrist_camera_intrinsics.json (camera 'cam_b') moved to right_wrist_camera_intrinsics.json",
        "right_wrist_camera_intrinsics.json (camera 'cam_c', port label 'J3') moved to "
        "left_wrist_camera_intrinsics.json",
    )
    assert [(step.source, step.camera, step.destination, step.stamps) for step in plan.steps] == [
        (LEFT, "cam_b", LEFT, True),
        (RIGHT, "cam_c", RIGHT, True),
        (LEFT, "cam_b", RIGHT, False),
        (RIGHT, "cam_c", LEFT, False),
    ]
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    # Each camera's lens is under its new role, naming its camera and otherwise as it was.
    assert (directory / RIGHT).read_bytes() == _recorded_bytes(left, "cam_b")
    assert (directory / LEFT).read_bytes() == _recorded_bytes(right, "cam_c")
    # The history holds each file as it was before it named a camera, and as it left its name.
    assert _kept(directory) == {
        _sha(left),
        _sha(right),
        _sha(_recorded_bytes(left, "cam_b")),
        _sha(_recorded_bytes(right, "cam_c")),
    }


def test_a_role_that_loses_its_camera_has_its_unnamed_lens_recorded_on_follow_and_the_file_stays(tmp_path):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    left = (directory / LEFT).read_bytes()
    plan = cm.plan_moves(directory, BEFORE, {**BEFORE, "wrist_left": None}, None, {LEFT: "follow"})
    assert plan.will == (
        "left_wrist_camera_intrinsics.json names no camera: it is recorded as the lens of 'cam_b', which fills "
        "the left wrist role now",
    )
    assert [(step.source, step.destination, step.stamps) for step in plan.steps] == [(LEFT, LEFT, True)]
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert (directory / LEFT).read_bytes() == _recorded_bytes(left, "cam_b") and _kept(directory) == {_sha(left)}
    # Cleared, then given to another camera: the file is cam_b's by now and makes way.
    later = cm.plan_moves(directory, {**BEFORE, "wrist_left": None}, {**BEFORE, "wrist_left": "cam_d"})
    assert later.will == (
        "left_wrist_camera_intrinsics.json (camera 'cam_b') is set aside in the calibration history: 'cam_b' "
        "fills no role",
        "the left wrist role will have no lens file: calibrate the lens of 'cam_d'",
    )


def test_an_unnamed_lens_answered_to_follow_a_camera_that_leaves_every_role_is_recorded_then_set_aside(tmp_path):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    left = (directory / LEFT).read_bytes()
    plan = cm.plan_moves(directory, BEFORE, {**BEFORE, "wrist_left": "cam_d"}, None, {LEFT: "follow"})
    assert plan.did == (
        "left_wrist_camera_intrinsics.json named no camera: it was recorded as the lens of 'cam_b', which filled "
        "the left wrist role until this change",
        "left_wrist_camera_intrinsics.json (camera 'cam_b') was set aside in the calibration history: 'cam_b' "
        "fills no role",
        "the left wrist role has no lens file: calibrate the lens of 'cam_d'",
    )
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    # Gone from the role's name, and the history holds it both as it was and as cam_b's.
    assert not (directory / LEFT).exists()
    assert _kept(directory) == {_sha(left), _sha(_recorded_bytes(left, "cam_b"))}


def test_a_swap_over_lens_files_that_name_no_camera_asks_and_unanswered_changes_no_file(tmp_path):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED, "wrist_right": UNSTAMPED})
    before = _hashes(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP, {"cam_c": "J3"})
    assert [ask.to_json() for ask in plan.asks] == [
        {
            "file": LEFT,
            "role": "wrist_left",
            "camera": "cam_b",
            "kind": "lens",
            "answer": "stay",
            "question": (
                "Was left_wrist_camera_intrinsics.json made with 'cam_b', the camera in the left wrist role "
                "until now? Then let it follow that camera: it is recorded as that camera's lens and goes where "
                "the camera goes. If the cameras were only assigned the wrong way round and the file was right "
                "for the left wrist role all along, leave it where it is"
            ),
        },
        {
            "file": RIGHT,
            "role": "wrist_right",
            "camera": "cam_c",
            "kind": "lens",
            "answer": "stay",
            "question": (
                "Was right_wrist_camera_intrinsics.json made with 'cam_c' (port label 'J3'), the camera in the "
                "right wrist role until now? Then let it follow that camera: it is recorded as that camera's "
                "lens and goes where the camera goes. If the cameras were only assigned the wrong way round and "
                "the file was right for the right wrist role all along, leave it where it is"
            ),
        },
    ]
    assert plan.will == (
        "left_wrist_camera_intrinsics.json names no camera: it stays under the left wrist role, with no camera "
        "recorded in it, and keeps its warning",
        "right_wrist_camera_intrinsics.json names no camera: it stays under the right wrist role, with no "
        "camera recorded in it, and keeps its warning",
    )
    assert plan.did == (
        "left_wrist_camera_intrinsics.json named no camera: it stayed under the left wrist role, with no camera "
        "recorded in it, and keeps its warning",
        "right_wrist_camera_intrinsics.json named no camera: it stayed under the right wrist role, with no "
        "camera recorded in it, and keeps its warning",
    )
    assert plan.steps == () and plan.refusal is None
    # The answer "stay", said aloud, is the same plan.
    assert cm.plan_moves(directory, BEFORE, SWAP, {"cam_c": "J3"}, {LEFT: "stay", RIGHT: "stay"}) == plan
    assert cm.plan_moves(directory, BEFORE, SWAP, {"cam_c": "J3"}, {}) == plan
    saved = Saved()
    cm.apply_moves(directory, plan, saved, {"roles": SWAP}, now=NOON)
    # Saved, and not a byte of the directory differs: no stamp, no move, no journal, no history.
    assert saved.times == 1 and _hashes(tmp_path) == before


def test_one_file_may_follow_while_the_other_stays_only_where_no_lens_must_arrive_over_it(tmp_path):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED, "wrist_right": UNSTAMPED})
    left = (directory / LEFT).read_bytes()
    # The left file follows cam_b to the right wrist, where the right file stays: nothing may go over it.
    plan = cm.plan_moves(directory, BEFORE, SWAP, None, {LEFT: "follow"})
    assert plan.refusal == (
        "right_wrist_camera_intrinsics.json names no camera and stays where it is, so the lens of 'cam_b' cannot "
        "move to its name; either answer that right_wrist_camera_intrinsics.json was made with 'cam_c' and let "
        "it follow that camera, or confirm on Settings, Station whose lens it is, and then make this change"
    )
    # A refused plan still states its questions, with the answers given: another answer clears the refusal.
    assert [(ask.file, ask.answer) for ask in plan.asks] == [(LEFT, "follow"), (RIGHT, "stay")]
    assert plan.steps == () and plan.will == ()
    # Where cam_b leaves every role nothing arrives at the right wrist: the one follows, the other stays.
    apart = {"ego": "cam_a", "wrist_left": "cam_c", "wrist_right": "cam_d"}
    mixed = cm.plan_moves(directory, BEFORE, apart, None, {LEFT: "follow"})
    assert mixed.will == (
        "left_wrist_camera_intrinsics.json names no camera: it is recorded as the lens of 'cam_b', which fills "
        "the left wrist role now",
        "right_wrist_camera_intrinsics.json names no camera: it stays under the right wrist role, with no "
        "camera recorded in it, and keeps its warning",
        "left_wrist_camera_intrinsics.json (camera 'cam_b') is set aside in the calibration history: 'cam_b' "
        "fills no role",
        "the left wrist role will have no lens file: calibrate the lens of 'cam_c'",
    )
    right = (directory / RIGHT).read_bytes()
    cm.apply_moves(directory, mixed, Saved(), {}, now=NOON)
    assert (directory / RIGHT).read_bytes() == right and not (directory / LEFT).exists()
    assert _kept(directory) == {_sha(left), _sha(_recorded_bytes(left, "cam_b"))}


def test_a_stamped_lens_that_must_arrive_where_an_unnamed_file_stays_is_refused_until_it_follows(tmp_path):
    directory = _station(tmp_path, {"wrist_right": UNSTAMPED})
    before = _hashes(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    assert plan.refusal.startswith(
        "right_wrist_camera_intrinsics.json names no camera and stays where it is, so the lens of 'cam_b' cannot "
        "move to its name; either answer that right_wrist_camera_intrinsics.json was made with 'cam_c'"
    )
    assert [ask.file for ask in plan.asks] == [RIGHT]
    with pytest.raises(cm.MoveRefused):
        cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert _hashes(tmp_path) == before
    followed = cm.plan_moves(directory, BEFORE, SWAP, None, {RIGHT: "follow"})
    assert followed.refusal is None and [step.stamps for step in followed.steps] == [True, False, False]


def test_a_role_left_empty_over_an_unnamed_file_says_it_stays_and_promises_no_warning(tmp_path):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    plan = cm.plan_moves(directory, BEFORE, {**BEFORE, "wrist_left": None})
    assert plan.will == (
        "left_wrist_camera_intrinsics.json names no camera: it stays under the left wrist role, with no camera "
        "recorded in it",
    )
    assert plan.did == (
        "left_wrist_camera_intrinsics.json named no camera: it stayed under the left wrist role, with no camera "
        "recorded in it",
    )
    assert plan.steps == () and [ask.camera for ask in plan.asks] == ["cam_b"]


def test_a_head_position_that_names_no_camera_is_asked_about_and_unanswered_stays_as_it_is(tmp_path):
    directory = _station(tmp_path)
    position = _unstamp_position(directory)
    plan = cm.plan_moves(directory, BEFORE, HEAD_GOES, {"cam_a": "J1"})
    assert [ask.to_json() for ask in plan.asks] == [
        {
            "file": HEAD_EXTRINSICS,
            "role": "ego",
            "camera": "cam_a",
            "kind": "head_position",
            "answer": "stay",
            "question": (
                "Was head_camera_extrinsics.json made with 'cam_a' (port label 'J1'), the camera in the head "
                "role until now? Then let it follow that camera: it is recorded as where that camera sits on "
                "the headset, and takes are held until the headset calibration is run again for the new head "
                "camera. If the cameras were only assigned the wrong way round and the file was right for the "
                "head role all along, leave it as it is"
            ),
        }
    ]
    # The lens files name their cameras and move; the position is not recorded, and is not said to be cam_a's.
    assert plan.will == (
        "head_camera_extrinsics.json names no camera: it stays where it is, with no camera recorded in it, and "
        "keeps its warning",
        "head_camera_intrinsics.json (camera 'cam_a', port label 'J1') moves to "
        "right_wrist_camera_intrinsics.json",
        "right_wrist_camera_intrinsics.json (camera 'cam_c') moves to head_camera_intrinsics.json",
    )
    assert plan.did[0] == (
        "head_camera_extrinsics.json named no camera: it stayed where it is, with no camera recorded in it, and "
        "keeps its warning"
    )
    assert not any(step.stamps for step in plan.steps)
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert (directory / HEAD_EXTRINSICS).read_bytes() == position and _sha(position) not in _kept(directory)
    # A head role left with no camera: the question promises no hold, and the sentence no warning.
    _station(tmp_path / "emptied")
    emptied = tmp_path / "emptied" / "calibration"
    _unstamp_position(emptied)
    left_empty = cm.plan_moves(emptied, BEFORE, {**BEFORE, "ego": None})
    assert left_empty.asks[0].question == (
        "Was head_camera_extrinsics.json made with 'cam_a', the camera in the head role until now? Then let it "
        "follow that camera: it is recorded as where that camera sits on the headset. If the cameras were only "
        "assigned the wrong way round and the file was right for the head role all along, leave it as it is"
    )
    assert left_empty.will == (
        "head_camera_extrinsics.json names no camera: it stays where it is, with no camera recorded in it",
    )
    assert left_empty.steps == ()


def test_a_change_that_only_leaves_files_as_they_are_still_says_what_the_new_cameras_need(tmp_path):
    directory = _station(tmp_path, {"ego": UNSTAMPED, "wrist_right": MISSING})
    plan = cm.plan_moves(directory, BEFORE, {"ego": "cam_c", "wrist_left": "cam_b", "wrist_right": "cam_a"})
    assert plan.steps == ()
    assert plan.will == (
        "head_camera_intrinsics.json names no camera: it stays under the head role, with no camera recorded in "
        "it, and keeps its warning",
        "the right wrist role will have no lens file: calibrate the lens of 'cam_a'",
        "head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_c' before recording",
    )


@pytest.mark.parametrize("unnamed", [[LEFT], "follow", {LEFT: "maybe"}, {LEFT: None}, {LEFT: ["follow"]}, 7])
def test_answers_of_another_shape_refuse_the_change(tmp_path, unnamed):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    with pytest.raises(cm.MoveRefused) as refused:
        cm.plan_moves(directory, BEFORE, SWAP, None, unnamed)
    assert str(refused.value) == 'unnamed must be an object of calibration file name to "stay" or "follow"'
    with pytest.raises(cm.MoveRefused):
        cm.refuse_answers(unnamed)


@pytest.mark.parametrize("answer", ["follow", "stay"])
def test_an_answer_for_a_file_the_change_does_not_ask_about_refuses_it(tmp_path, answer):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED, "ego": UNSTAMPED})

    def refusal(after: dict, file: str) -> str:
        with pytest.raises(cm.MoveRefused) as refused:
            cm.plan_moves(directory, BEFORE, after, None, {file: answer})
        return str(refused.value)

    said = (
        " is not asked about by this change, so the answer given for it does not apply; nothing was changed. "
        "Look again at what the change does"
    )
    # A file that names its camera, one whose role keeps its camera, any file while the roles stay as they are,
    # the file that is no lens, and a name that is no calibration file's, which is not repeated.
    assert refusal(SWAP, RIGHT) == RIGHT + said
    assert refusal(SWAP, HEAD) == HEAD + said
    assert refusal(dict(BEFORE), LEFT) == LEFT + said
    assert refusal(SWAP, HEAD_EXTRINSICS) == HEAD_EXTRINSICS + said
    assert refusal(SWAP, "../../etc/passwd") == "that file" + said
    assert refusal(SWAP, WRIST_OFFSETS) == "that file" + said
    # No answer, and an empty one, ask nothing of a change that asks nothing.
    cm.refuse_answers(None)
    cm.refuse_answers({})


# --- a "camera" entry that is not a camera's name ---------------------------------------------------------------

ODD = pytest.mark.parametrize("entry", [7, None, ["cam_b"], {"name": "cam_b"}, "\ud800"])


def _odd(directory: Path, name: str, entry) -> bytes:
    (directory / name).write_text(json.dumps({"K": [[1, 0, 0]], "camera": entry}))
    return (directory / name).read_bytes()


@ODD
def test_a_camera_entry_that_is_no_name_is_never_asked_about_and_never_written_over(tmp_path, entry):
    directory = _station(tmp_path)
    left = _odd(directory, LEFT, entry)
    apart = {**BEFORE, "wrist_left": "cam_d"}
    plan = cm.plan_moves(directory, BEFORE, apart)
    assert plan.asks == () and plan.steps == () and plan.refusal is None
    assert plan.will == (
        'left_wrist_camera_intrinsics.json has a "camera" entry that is not a camera\'s name: it stays under the '
        "left wrist role, unchanged, and keeps its warning",
    )
    assert plan.did == (
        'left_wrist_camera_intrinsics.json has a "camera" entry that is not a camera\'s name: it stayed under '
        "the left wrist role, unchanged, and keeps its warning",
    )
    # "follow" cannot be said for it: it is not asked about.
    with pytest.raises(cm.MoveRefused, match="left_wrist_camera_intrinsics.json is not asked about"):
        cm.plan_moves(directory, BEFORE, apart, None, {LEFT: "follow"})
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert (directory / LEFT).read_bytes() == left and _kept(directory) == set()
    # Nor does a confirmation write over it.
    before = _hashes(tmp_path)
    with pytest.raises(cm.MoveRefused) as refused:
        cm.confirm_lens(directory, LEFT, "cam_b", now=NOON)
    assert str(refused.value) == (
        'left_wrist_camera_intrinsics.json has a "camera" entry that is not a camera\'s name; nothing was '
        "recorded in it. Calibrate again to replace the file"
    )
    assert _hashes(tmp_path) == before


@ODD
def test_a_camera_entry_that_is_no_name_in_the_way_of_a_lens_refuses_the_change(tmp_path, entry):
    directory = _station(tmp_path)
    _odd(directory, RIGHT, entry)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    assert plan.refusal == (
        'right_wrist_camera_intrinsics.json has a "camera" entry that is not a camera\'s name, so it cannot make '
        "way for the lens of 'cam_b'; calibrate the lens of the camera now in its role to replace it, then save "
        "again"
    )
    assert plan.asks == ()


def test_a_head_position_whose_camera_entry_is_no_name_stays_and_is_not_asked_about(tmp_path):
    directory = _station(tmp_path, {"ego": MISSING})
    position = _odd(directory, HEAD_EXTRINSICS, 7)
    plan = cm.plan_moves(directory, BEFORE, {**BEFORE, "ego": None})
    assert plan.asks == () and plan.steps == ()
    assert plan.will == (
        'head_camera_extrinsics.json has a "camera" entry that is not a camera\'s name: it stays where it is, '
        "unchanged",
    )
    with pytest.raises(cm.MoveRefused, match='has a "camera" entry that is not a camera\'s name; nothing was'):
        cm.confirm_lens(directory, HEAD_EXTRINSICS, "cam_a")
    assert (directory / HEAD_EXTRINSICS).read_bytes() == position


def test_a_role_that_had_no_camera_records_nothing_and_its_unnamed_file_stays_as_it_is(tmp_path):
    before = {**BEFORE, "wrist_left": None}
    directory = _station(tmp_path)
    _put(directory, LEFT, None)
    assert cm.plan_moves(directory, before, {**before, "wrist_left": "cam_d"}) == cm.MovePlan()
    # Nor does a role that keeps its camera while others change hands.
    kept = cm.plan_moves(directory, BEFORE, {**BEFORE, "wrist_right": None})
    assert kept == cm.MovePlan()


def test_a_head_position_that_names_no_camera_is_recorded_on_follow_when_the_head_role_changes_hands(tmp_path):
    directory = _station(tmp_path)
    position = _unstamp_position(directory)
    plan = cm.plan_moves(directory, BEFORE, HEAD_GOES, {"cam_a": "J1"}, {HEAD_EXTRINSICS: "follow"})
    assert plan.will == (
        "head_camera_extrinsics.json names no camera: it is recorded as the head position of 'cam_a' (port label "
        "'J1'), which fills the head role now",
        "head_camera_intrinsics.json (camera 'cam_a', port label 'J1') moves to "
        "right_wrist_camera_intrinsics.json",
        "right_wrist_camera_intrinsics.json (camera 'cam_c') moves to head_camera_intrinsics.json",
        "head_camera_extrinsics.json stays: it is where camera 'cam_a' sits on the headset. Run the headset "
        "calibration again for 'cam_c' before recording",
    )
    assert plan.did[0] == (
        "head_camera_extrinsics.json named no camera: it was recorded as the head position of 'cam_a' (port "
        "label 'J1'), which filled the head role until this change"
    )
    assert plan.did[-1].startswith("head_camera_extrinsics.json stayed: it is where camera 'cam_a' sits")
    assert [(step.source, step.destination, step.stamps) for step in plan.steps][0] == (
        HEAD_EXTRINSICS,
        HEAD_EXTRINSICS,
        True,
    )
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    # It never moves: it names the camera it was made with from now on, which is what holds it against another.
    assert (directory / HEAD_EXTRINSICS).read_bytes() == _recorded_bytes(position, "cam_a")
    assert _sha(position) in _kept(directory)


def test_a_head_role_left_empty_records_the_position_on_follow_and_says_nothing_more_of_it(tmp_path):
    directory = _station(tmp_path, {"ego": MISSING})
    position = _unstamp_position(directory)
    plan = cm.plan_moves(directory, BEFORE, {**BEFORE, "ego": None}, None, {HEAD_EXTRINSICS: "follow"})
    assert plan.will == (
        "head_camera_extrinsics.json names no camera: it is recorded as the head position of 'cam_a', which "
        "fills the head role now",
    )
    assert [(step.source, step.stamps) for step in plan.steps] == [(HEAD_EXTRINSICS, True)]
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert (directory / HEAD_EXTRINSICS).read_bytes() == _recorded_bytes(position, "cam_a")
    # A head role that had no camera, or keeps its own, records nothing.
    _unstamp_position(directory)
    assert cm.plan_moves(directory, {**BEFORE, "ego": None}, BEFORE) == cm.MovePlan()
    assert cm.plan_moves(directory, BEFORE, {**BEFORE, "wrist_left": None}) == cm.MovePlan()


def test_a_file_is_recorded_in_the_form_every_calibration_file_is_written_in(tmp_path):
    from egocap.calibration.files import write_json

    record = {"b": [1.5, 2], "a": "é", "K": [[1, 0, 0]]}
    write_json(tmp_path / "written.json", {**record, "camera": "cam_b"})
    assert cm._stamped_bytes(record, "cam_b") == (tmp_path / "written.json").read_bytes()


def test_a_role_given_to_a_camera_with_no_lens_file_while_nothing_is_in_the_way_plans_nothing(tmp_path):
    directory = _station(tmp_path, {"wrist_right": MISSING})
    after = {**BEFORE, "wrist_right": "cam_d"}
    assert cm.plan_moves(directory, {**BEFORE, "wrist_right": None}, after) == cm.MovePlan()
    # The same roles again, in any spelling of "none": nothing to do, whatever the files say.
    assert cm.plan_moves(directory, BEFORE, dict(BEFORE)) == cm.MovePlan()
    assert cm.plan_moves(directory, {"ego": "cam_a"}, {"ego": "cam_a", "wrist_left": None}) == cm.MovePlan()
    assert cm.plan_moves(tmp_path / "no-such-directory", {}, BEFORE) == cm.MovePlan()


def test_a_destination_that_names_no_camera_under_a_role_no_camera_fills_refuses_the_whole_change(tmp_path):
    before = {**BEFORE, "wrist_right": None}
    directory = _station(tmp_path)
    _put(directory, RIGHT, None)
    plan = cm.plan_moves(directory, before, {"ego": "cam_a", "wrist_left": None, "wrist_right": "cam_b"})
    assert plan.refusal == (
        "right_wrist_camera_intrinsics.json names no camera and no camera fills its role, so it cannot make way "
        "for the lens of 'cam_b'; first give the right wrist role to the camera that file was made with and "
        "save, then make this change"
    )
    assert plan.steps == () and plan.will == () and plan.did == ()


def test_a_destination_that_names_no_camera_under_its_own_camera_refuses_the_change_and_says_to_confirm(tmp_path):
    # cam_b is the right wrist and stays it; a file stamped for cam_b lies under the left wrist, which cam_c
    # fills, and would have to follow cam_b to a name where a file that names no camera stands.
    before = {"ego": "cam_a", "wrist_left": "cam_c", "wrist_right": "cam_b"}
    directory = _station(tmp_path)
    _put(directory, RIGHT, None)
    plan = cm.plan_moves(directory, before, {**before, "ego": None})
    assert plan.refusal == (
        "right_wrist_camera_intrinsics.json names no camera, so it cannot make way for the lens of 'cam_b'; "
        "confirm whose lens that file is on Settings, Station, or calibrate the lens of the camera now in its "
        "role, then save again"
    )
    assert plan.steps == ()


def test_a_file_that_would_be_recorded_for_a_camera_another_file_already_names_refuses_the_change(tmp_path):
    # The left wrist's file names no camera and cam_b fills that role; the right wrist's file names cam_b.
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    _put(directory, RIGHT, "cam_b")
    both_leave = {"ego": "cam_b", "wrist_left": None, "wrist_right": None}
    plan = cm.plan_moves(directory, BEFORE, both_leave, None, {LEFT: "follow"})
    assert plan.refusal == (
        "left_wrist_camera_intrinsics.json names no camera and would be recorded as the lens of 'cam_b', which "
        "right_wrist_camera_intrinsics.json already names, so neither can follow it; calibrate the lens of the "
        "camera in one of those roles, then save again"
    )
    # The same with the files the other way round.
    _put(directory, LEFT, "cam_c")
    _put(directory, RIGHT, None)
    other = _following(directory, BEFORE, {"ego": "cam_c", "wrist_left": None, "wrist_right": None})
    assert other.refusal.startswith(
        "right_wrist_camera_intrinsics.json names no camera and would be recorded as the lens of 'cam_c', which "
        "left_wrist_camera_intrinsics.json already names"
    )


@pytest.mark.parametrize("content", ["{", "[1]", b"\xff\xfe"])
def test_a_destination_that_cannot_be_read_refuses_the_change_too(tmp_path, content):
    directory = _station(tmp_path)
    (directory / RIGHT).write_bytes(content if isinstance(content, bytes) else content.encode())
    plan = cm.plan_moves(directory, BEFORE, {"ego": "cam_a", "wrist_left": None, "wrist_right": "cam_b"})
    assert plan.refusal == (
        "right_wrist_camera_intrinsics.json cannot be read, so it cannot make way for the lens of 'cam_b'; "
        "calibrate the lens of the camera now in its role, then save again"
    )


def test_two_files_that_name_one_camera_cannot_both_follow_it(tmp_path):
    directory = _station(tmp_path)
    _put(directory, RIGHT, "cam_b")
    plan = cm.plan_moves(directory, BEFORE, {"ego": "cam_b", "wrist_left": None, "wrist_right": None})
    assert plan.refusal == (
        "left_wrist_camera_intrinsics.json and right_wrist_camera_intrinsics.json both name camera 'cam_b', so "
        "neither can follow it; calibrate the lens of the camera in one of those roles, then save again"
    )


def test_a_spare_file_of_a_camera_whose_role_already_holds_its_lens_is_set_aside_or_stays(tmp_path):
    directory = _station(tmp_path)
    # Both wrists' files name cam_b, and cam_b stays the left wrist.
    _put(directory, RIGHT, "cam_b")
    filled = cm.plan_moves(directory, BEFORE, {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": "cam_d"})
    assert [(step.source, step.destination) for step in filled.steps] == [(RIGHT, None)]
    emptied = cm.plan_moves(directory, BEFORE, {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": None})
    assert emptied == cm.MovePlan()


def test_a_spare_copy_that_is_set_aside_says_where_its_cameras_lens_is_and_not_that_it_fills_no_role(tmp_path):
    directory = _station(tmp_path)
    # The right wrist's file is a copy of cam_b's lens; cam_b stays the left wrist, and cam_d takes the right.
    _put(directory, RIGHT, "cam_b")
    plan = cm.plan_moves(directory, BEFORE, {"ego": "cam_a", "wrist_left": "cam_b", "wrist_right": "cam_d"})
    assert plan.will == (
        "right_wrist_camera_intrinsics.json (camera 'cam_b') is set aside in the calibration history: 'cam_b' "
        "has its lens under left_wrist_camera_intrinsics.json",
        "the right wrist role will have no lens file: calibrate the lens of 'cam_d'",
    )
    assert plan.did == (
        "right_wrist_camera_intrinsics.json (camera 'cam_b') was set aside in the calibration history: 'cam_b' "
        "has its lens under left_wrist_camera_intrinsics.json",
        "the right wrist role has no lens file: calibrate the lens of 'cam_d'",
    )
    # A camera that really leaves every role is said to fill none, as before.
    gone = cm.plan_moves(directory, BEFORE, {"ego": "cam_a", "wrist_left": "cam_d", "wrist_right": None})
    assert gone.will[0].endswith("is set aside in the calibration history: 'cam_b' fills no role")


def test_a_camera_name_read_from_a_file_is_quoted_and_cut_short(tmp_path):
    directory = _station(tmp_path)
    _put(directory, LEFT, "c" * 500)
    plan = cm.plan_moves(directory, BEFORE, {**BEFORE, "wrist_left": "cam_d"})
    assert len(plan.will[0]) < 300 and "…" in plan.will[0]


# --- failures that change nothing ------------------------------------------------------------------------------


SWAP = {"ego": "cam_a", "wrist_left": "cam_c", "wrist_right": "cam_b"}
ROTATION = {"ego": "cam_c", "wrist_left": "cam_a", "wrist_right": "cam_b"}


def test_a_destination_that_cannot_be_written_changes_nothing_and_says_which_file(tmp_path):
    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    before, saved = _hashes(tmp_path), Saved()
    os.chmod(directory, 0o555)
    try:
        with pytest.raises(cm.MoveRefused) as refusal:
            cm.apply_moves(directory, plan, saved, {}, now=NOON)
    finally:
        os.chmod(directory, 0o755)
    assert str(refusal.value) == (
        "right_wrist_camera_intrinsics.json could not be written (Permission denied); nothing was changed"
    )
    assert _hashes(tmp_path) == before and saved.times == 0 and cm.move_in_progress(directory) is None


def test_an_archive_that_cannot_be_written_changes_nothing_and_says_which_file(tmp_path):
    directory = _station(tmp_path)
    # A file where the history's folder should be.
    (directory / station_store.HISTORY_DIR).write_text("in the way")
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    before, saved = _hashes(tmp_path), Saved()
    with pytest.raises(cm.MoveRefused) as refusal:
        cm.apply_moves(directory, plan, saved, {}, now=NOON)
    assert str(refusal.value) in {
        f"left_wrist_camera_intrinsics.json could not be archived ({reason}); nothing was changed"
        for reason in ("Not a directory", "File exists")
    }
    assert _hashes(tmp_path) == before and saved.times == 0 and cm.move_in_progress(directory) is None


def test_an_archive_that_fails_at_its_second_file_takes_back_the_first_copy(tmp_path, monkeypatch):
    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    before, keep, calls = _hashes(tmp_path), station_store.keep_copy, []

    def failing(directory, name, now=None):
        calls.append(name)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return keep(directory, name, now)

    monkeypatch.setattr(station_store, "keep_copy", failing)
    with pytest.raises(
        cm.MoveRefused, match=r"right_wrist_camera_intrinsics.json could not be archived \(No space"
    ):
        cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert _hashes(tmp_path) == before and not (directory / station_store.HISTORY_DIR).exists()


def test_a_file_that_changed_since_the_plan_was_made_refuses_the_move(tmp_path):
    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    _put(directory, RIGHT, "cam_d")
    before = _hashes(tmp_path)
    with pytest.raises(cm.MoveRefused) as refusal:
        cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert str(refusal.value) == (
        "right_wrist_camera_intrinsics.json changed while the move was prepared; nothing was changed"
    )
    assert _hashes(tmp_path) == before
    (directory / LEFT).unlink()
    with pytest.raises(cm.MoveRefused, match="left_wrist_camera_intrinsics.json could not be read"):
        cm.apply_moves(directory, plan, Saved(), {}, now=NOON)


def test_a_directory_that_cannot_be_synced_after_the_copies_were_prepared_changes_nothing(tmp_path, monkeypatch):
    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    before, saved = _hashes(tmp_path), Saved()
    monkeypatch.setattr(cm, "fsync_dir", lambda path: (_ for _ in ()).throw(OSError(30, "Read-only file system")))
    with pytest.raises(cm.MoveRefused) as refusal:
        cm.apply_moves(directory, plan, saved, {}, now=NOON)
    assert str(refusal.value) == ("the lens files could not be moved (Read-only file system); nothing was changed")
    assert _hashes(tmp_path) == before and saved.times == 0 and cm.move_in_progress(directory) is None


def test_a_journal_that_cannot_be_written_changes_nothing(tmp_path, monkeypatch):
    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    before = _hashes(tmp_path)

    def failing(path, record):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cm, "write_json", failing)
    with pytest.raises(cm.MoveRefused) as refusal:
        cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    assert str(refusal.value) == (
        "the lens files could not be moved (No space left on device); nothing was changed"
    )
    assert _hashes(tmp_path) == before


def test_a_journal_that_went_in_and_cannot_be_taken_back_holds_the_move_as_half_done(tmp_path, monkeypatch):
    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    write, remove = cm.write_json, cm._remove

    def synced_late(path, record):
        write(path, record)
        raise OSError(5, "Input/output error")

    def stuck(path):
        if path.name == cm.JOURNAL_NAME:
            raise OSError(13, "Permission denied")
        remove(path)

    monkeypatch.setattr(cm, "write_json", synced_late)
    monkeypatch.setattr(cm, "_remove", stuck)
    saved = Saved()
    with pytest.raises(cm.MoveUnfinished) as unfinished:
        cm.apply_moves(directory, plan, saved, {"roles": SWAP}, now=NOON)
    assert str(unfinished.value) == cm.HALF_DONE and cm.move_in_progress(directory) == cm.HALF_DONE
    monkeypatch.undo()
    # The staged copies were left for the start that finishes it.
    assert cm.recover(directory, saved) == plan.did and saved.handed == [{"roles": SWAP}]


def test_a_refused_plan_and_a_plan_with_nothing_to_move(tmp_path):
    directory = _station(tmp_path)
    (directory / RIGHT).write_text("{")
    saved = Saved()
    with pytest.raises(cm.MoveRefused, match="cannot be read, so it cannot make way"):
        cm.apply_moves(directory, cm.plan_moves(directory, BEFORE, SWAP), saved, {})
    assert saved.times == 0
    # Nothing to move: the roles are saved and no journal or history is made.
    before = _hashes(tmp_path)
    cm.apply_moves(directory, cm.MovePlan(), saved, {})
    assert saved.times == 1 and _hashes(tmp_path) == before


def test_no_move_is_begun_while_another_is_half_done(tmp_path):
    directory, _plan, saved = _journalled(tmp_path)
    before = _hashes(tmp_path)
    with pytest.raises(cm.MoveUnfinished) as unfinished:
        cm.apply_moves(directory, cm.plan_moves(directory, BEFORE, ROTATION), saved, {}, now=NOON)
    assert str(unfinished.value) == cm.HALF_DONE
    assert _hashes(tmp_path) == before and saved.times == 0


# --- stopping between any two file operations ------------------------------------------------------------------


#: Every operation of the engine that touches a file or saves the roles, by the name the engine calls it through.
OPERATIONS = ("_write_staged", "write_json", "_remove", "_rename")


def _kill_at(monkeypatch, count: int, saved: Saved) -> tuple[Saved, list[int]]:
    """Stop the process before its ``count``-th file operation; an operation is one staged copy, one journal
    write, one archived copy, one removal, one rename or the save of the roles. Answers with the save to hand
    the engine and the running count of operations."""
    done = [0]

    def boundary() -> None:
        done[0] += 1
        if done[0] == count:
            raise Killed()

    def counted(real):
        def run(*args, **kwargs):
            boundary()
            return real(*args, **kwargs)

        return run

    for name in OPERATIONS:
        monkeypatch.setattr(cm, name, counted(getattr(cm, name)))
    monkeypatch.setattr(station_store, "keep_copy", counted(station_store.keep_copy))

    class Counted(Saved):
        def __call__(self, journal_roles=None) -> None:
            boundary()
            saved(journal_roles)

    return Counted(), done


#: One camera leaves every role and its lens is set aside, while another's lens moves into the role it leaves.
MAKES_WAY = {"ego": "cam_a", "wrist_left": "cam_c", "wrist_right": "cam_d"}
#: What a move is stopped in: the files' states, whether the head camera's position names no camera, the change.
SCENES = {
    "swap": ({}, False, SWAP),
    "rotation": ({}, False, ROTATION),
    "set aside": ({}, False, MAKES_WAY),
    "swap of lens files that name no camera": ({"wrist_left": UNSTAMPED, "wrist_right": UNSTAMPED}, False, SWAP),
    "head role changes hands and no file of it names a camera": ({"ego": UNSTAMPED}, True, HEAD_GOES),
    "unnamed lens set aside, unnamed position kept": (
        {"ego": UNSTAMPED, "wrist_left": UNSTAMPED},
        True,
        {"ego": "cam_d", "wrist_left": None, "wrist_right": "cam_c"},
    ),
}
STOPPED = pytest.mark.parametrize("scene", list(SCENES))


def _scene(root: Path, scene: str) -> tuple[Path, dict]:
    """The station a scene starts from, and the roles it changes to."""
    states, unnamed_position, after = SCENES[scene]
    directory = _station(root, states)
    if unnamed_position:
        _unstamp_position(directory)
    return directory, after


def _files(directory: Path) -> dict[str, str]:
    """The station's own files as a reader sees them: nothing of the engine's, which is hidden."""
    return {name: digest for name, digest in _live(directory).items() if not name.startswith(".")}


def _undisturbed(tmp_path: Path, scene: str) -> tuple[int, dict[str, str], set[str]]:
    """A whole, undisturbed move of a scene: how many file operations it makes, the station's files after it,
    and what the history then holds."""
    directory, after = _scene(tmp_path / "whole", scene)
    patch = pytest.MonkeyPatch()
    try:
        save, done = _kill_at(patch, 10**9, Saved())
        cm.apply_moves(directory, _following(directory, BEFORE, after), save, {}, now=NOON)
    finally:
        patch.undo()
    return done[0], _files(directory), _kept(directory)


def _recorded_digests(directory: Path, plan: cm.MovePlan) -> dict[str, str]:
    """What each file a plan records holds once recorded, by name."""
    return {
        step.source: _sha(_recorded_bytes((directory / step.source).read_bytes(), step.camera))
        for step in plan.steps
        if step.stamps
    }


@STOPPED
def test_stopped_between_any_two_file_operations_the_next_start_leaves_all_before_or_all_after(tmp_path, scene):
    total, whole, whole_kept = _undisturbed(tmp_path, scene)
    assert total >= 9
    outcomes = set()
    # One past the last operation stops nothing: the whole move, as the last case.
    for count in range(1, total + 2):
        root = tmp_path / f"stop-{count}"
        directory, after = _scene(root, scene)
        before_live, before_outside = _files(directory), _hashes(root / "recordings")
        plan = _following(directory, BEFORE, after)
        recorded = _recorded_digests(directory, plan)
        saved = Saved()
        patch = pytest.MonkeyPatch()
        try:
            with pytest.raises(Killed) if count <= total else _nothing():
                cm.apply_moves(directory, plan, _kill_at(patch, count, saved)[0], {"roles": after}, now=NOON)
        finally:
            patch.undo()
        # Wherever it stopped, no reader of the station's files is misled: each holds what it held before the
        # change, the same recorded as its camera's, what it holds after it, or is not there, and no lens
        # stands under two roles.
        stopped = {name: digest for name, digest in _files(directory).items() if name != cm.JOURNAL_NAME}
        allowed = {name: {before_live.get(name), recorded.get(name), whole.get(name)} for name in stopped}
        assert all(digest in allowed[name] for name, digest in stopped.items())
        lenses = [stopped[name] for name in ROLE_INTRINSICS.values() if name in stopped]
        assert len(set(lenses)) == len(lenses)
        # The backend starts again.
        finished = cm.recover(directory, saved)
        live = _files(directory)
        if live == before_live:
            # All before: no file names a camera it did not name, the roles were never saved, the history
            # holds nothing, and nothing says a move was finished.
            assert saved.times == 0 and finished == () and _kept(directory) == set()
            outcomes.add("before")
        else:
            # All after, the recorded files included, and never a mix of the two.
            assert live == whole
            # The history holds every file as it was before it named a camera, and as it left its name.
            assert _kept(directory) == whole_kept
            assert all(before_live[step.source] in whole_kept for step in plan.steps if step.stamps)
            # Saved by the move itself, by the start that finished it, or by both when the stop fell between
            # the save and the journal's removal: the same roles again.
            assert saved.times in (1, 2) and set(map(str, saved.handed)) <= {"None", str({"roles": after})}
            assert finished == (plan.did if {"roles": after} in saved.handed else ())
            outcomes.add("after")
        assert cm.move_in_progress(directory) is None
        assert [path.name for path in directory.iterdir() if path.name.startswith(".")] == []
        assert _hashes(root / "recordings") == before_outside
        # A second start finds nothing to do.
        assert cm.recover(directory, saved) == () and _files(directory) == live
    assert outcomes == {"before", "after"}


class _nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc) -> bool:
        return False


@STOPPED
def test_a_start_that_is_itself_stopped_while_finishing_a_move_is_finished_by_the_next(tmp_path, scene):
    total, whole, whole_kept = _undisturbed(tmp_path, scene)
    cases = 0
    for first in range(1, total + 1):
        for second in range(1, total + 1):
            root = tmp_path / f"stop-{first}-{second}"
            directory, after = _scene(root, scene)
            plan = _following(directory, BEFORE, after)
            saved = Saved()
            patch = pytest.MonkeyPatch()
            try:
                with pytest.raises(Killed):
                    cm.apply_moves(directory, plan, _kill_at(patch, first, saved)[0], {"roles": after}, now=NOON)
            finally:
                patch.undo()
            if cm.move_in_progress(directory) is None:
                # Stopped before the journal: the second loop has nothing new to show.
                break
            patch = pytest.MonkeyPatch()
            try:
                cm.recover(directory, _kill_at(patch, second, saved)[0])
            except Killed:
                cases += 1
            finally:
                patch.undo()
            cm.recover(directory, saved)
            assert _files(directory) == whole and _kept(directory) == whole_kept
            assert saved.times >= 1 and cm.move_in_progress(directory) is None
            assert [path.name for path in directory.iterdir() if path.name.startswith(".")] == []
    assert cases > 10


def test_a_start_with_no_journal_removes_the_engines_stray_temporaries_and_nothing_else(tmp_path):
    directory = _station(tmp_path)
    strays = [
        directory / f".{RIGHT}.{'a' * 32}.role_change",
        directory / f".{cm.JOURNAL_NAME}.{'b' * 32}.tmp",
    ]
    for stray in strays:
        stray.write_text("half")
    others = [
        directory / ".calibration_log.json",
        directory / f".{RIGHT}.{'c' * 32}.tmp",
        directory / ".board.json",
    ]
    for other in others:
        other.write_text("{}")
    before = _live(directory)
    saved = Saved()
    assert cm.recover(directory, saved) == () and saved.times == 0
    assert not any(stray.exists() for stray in strays) and all(other.exists() for other in others)
    assert _live(directory) == {
        name: digest
        for name, digest in before.items()
        if not Path(name).name.endswith(("role_change", f"{'b' * 32}.tmp"))
    }
    # A directory that is not there yet has nothing to recover.
    assert cm.recover(tmp_path / "no-such-directory", saved) == ()


# --- a move that cannot be finished ----------------------------------------------------------------------------


def _half_done(tmp_path: Path, monkeypatch, stop_at: str = "_rename") -> tuple[Path, cm.MovePlan, Saved]:
    """A swap that failed, not stopped, after its journal went in."""
    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)

    def failing(*args, **kwargs):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(cm, stop_at, failing)
    saved = Saved()
    with pytest.raises(cm.MoveUnfinished) as unfinished:
        cm.apply_moves(directory, plan, saved, {"roles": SWAP}, now=NOON)
    assert str(unfinished.value) == cm.HALF_DONE
    monkeypatch.undo()
    return directory, plan, saved


def _journalled(tmp_path: Path, states: dict[str, str] | None = None, after: dict | None = None):
    """A change stopped right after its journal was written: every copy is prepared and no file is touched."""
    directory = _station(tmp_path, states)
    plan = _following(directory, BEFORE, after or SWAP)
    saved = Saved()
    patch = pytest.MonkeyPatch()
    try:
        staged = sum(step.destination is not None for step in plan.steps)
        with pytest.raises(Killed):
            # One operation for each staged copy, one for the journal, and the stop before the next.
            cm.apply_moves(
                directory, plan, _kill_at(patch, staged + 2, saved)[0], {"roles": after or SWAP}, now=NOON
            )
    finally:
        patch.undo()
    assert (directory / cm.JOURNAL_NAME).exists()
    return directory, plan, saved


def test_each_sentence_of_a_journal_that_stands_says_why_no_take_is_recorded_and_what_ends_it():
    removal = (
        "the saved camera roles stay as they are, every file the move took from its place is in the calibration "
        "history, and a file that names another camera than the one in its role holds takes until that camera is "
        "calibrated again"
    )
    assert cm.JOURNAL_UNREADABLE == (
        "a change of the camera roles left role_change_journal.json in the calibration directory, and it cannot "
        "be read, so the move of the lens files cannot be finished; no take is recorded. Remove that file and "
        f"start the backend again: {removal}"
    )
    assert cm.JOURNAL_NEWER == (
        "a change of the camera roles left role_change_journal.json in the calibration directory, written by a "
        "newer version of this software; no take is recorded. Start that version's backend once, which finishes "
        "the move of the lens files"
    )
    assert cm.COPIES_LOST == (
        "the lens files were being moved to follow a change of the camera roles, and the copies prepared for the "
        "move are gone, so it cannot be finished; no take is recorded. Remove role_change_journal.json from the "
        f"calibration directory and start the backend again: {removal}"
    )


def test_a_failure_after_the_journal_leaves_it_and_the_next_start_finishes_the_move(tmp_path, monkeypatch):
    directory, plan, saved = _half_done(tmp_path, monkeypatch)
    assert (
        cm.move_in_progress(directory)
        == cm.HALF_DONE
        == (
            "the lens files were being moved to follow a change of the camera roles and the move is not finished; "
            "no take is recorded until the backend has finished it"
        )
    )
    assert cm.standing_move(directory) == cm.StandingMove(cm.HALF_DONE, True)
    assert saved.times == 0
    # In that state no role holds a lens: the safe one.
    assert not (directory / LEFT).exists() and not (directory / RIGHT).exists()
    assert cm.recover(directory, saved) == plan.did
    assert saved.handed == [{"roles": SWAP}] and cm.move_in_progress(directory) is None
    assert json.loads((directory / LEFT).read_text())["camera"] == "cam_c"
    assert json.loads((directory / RIGHT).read_text())["camera"] == "cam_b"


def test_an_install_between_the_journal_and_the_start_that_ends_it_is_refused_and_undoes_nothing(
    tmp_path, monkeypatch
):
    directory, plan, saved = _half_done(tmp_path, monkeypatch)
    assert cm.JOURNAL_NAME == station_store.ROLE_CHANGE_JOURNAL
    before = _hashes(directory)
    # The command line installs through the library alone: for every file, the library refuses.
    for name in station_store.CALIBRATION_FILES:
        with pytest.raises(station_store.StationStoreError) as refused:
            station_store.install(directory, name, {"camera": "cam_b", "n": 2}, kind="headset", operator="Alex")
        assert str(refused.value) == station_store.INSTALL_HELD
    assert _hashes(directory) == before
    # So the start finishes the move it journalled, and the install then goes in over the moved file.
    assert cm.recover(directory, saved) == plan.did
    assert json.loads((directory / LEFT).read_text())["camera"] == "cam_c"
    station_store.install(directory, LEFT, {"camera": "cam_c", "n": 2}, kind="wrist_left_camera", operator="Alex")
    assert json.loads((directory / LEFT).read_text())["n"] == 2


def test_roles_the_disk_cannot_take_leave_the_move_half_done_until_a_start_saves_them(tmp_path):
    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)

    def failing() -> None:
        raise OSError(28, "No space left on device")

    with pytest.raises(cm.MoveUnfinished):
        cm.apply_moves(directory, plan, failing, {"roles": SWAP}, now=NOON)
    assert cm.standing_move(directory) == cm.StandingMove(cm.HALF_DONE, True)
    # A start whose save fails the same way leaves the journal for the one after it.
    with pytest.raises(cm.MoveUnfinished) as unfinished:
        cm.recover(directory, lambda roles: failing())
    assert str(unfinished.value) == cm.HALF_DONE and cm.move_in_progress(directory) == cm.HALF_DONE
    saved = Saved()
    assert cm.recover(directory, saved) == plan.did and saved.handed == [{"roles": SWAP}]


def test_roles_that_are_refused_end_the_move_with_its_files_in_place_and_say_what_to_do(tmp_path, caplog):
    directory, plan, _saved = _journalled(tmp_path)

    def refusing(roles) -> None:
        raise ValueError("no such station")

    said = cm.recover(directory, refusing, now=NOON)
    assert said == (*plan.did, cm.ROLES_NOT_SAVED)
    assert cm.ROLES_NOT_SAVED == (
        "the camera roles of that change could not be saved, so the files now lie where that change put them and "
        "the roles are as they were: assign the cameras again on Settings, Station; a file that names another "
        "camera than the one in its role holds takes until then"
    )
    # The journal is gone, nothing is left of the move, and each file names the camera it was moved for.
    assert cm.standing_move(directory) is None
    assert [path.name for path in directory.iterdir() if path.name.startswith(".")] == []
    assert json.loads((directory / LEFT).read_text())["camera"] == "cam_c"
    assert json.loads((directory / RIGHT).read_text())["camera"] == "cam_b"
    assert any("were refused" in entry.getMessage() for entry in caplog.records)


def test_a_start_checks_every_prepared_copy_before_it_archives_or_removes_anything(tmp_path, monkeypatch):
    # Files were already changed when the copies went missing: one lens is on its way out, the other in place.
    directory, _plan, saved = _half_done(tmp_path, monkeypatch)
    for staged in directory.glob(".*.role_change"):
        staged.unlink()
    before = _hashes(tmp_path)
    assert cm.standing_move(directory) == cm.StandingMove(cm.COPIES_LOST, False)
    with pytest.raises(cm.MoveUnfinished) as unfinished:
        cm.recover(directory, saved, now=NOON)
    assert str(unfinished.value) == cm.COPIES_LOST
    # Nothing was touched by that start, and the roles were not saved.
    assert _hashes(tmp_path) == before and saved.times == 0


@pytest.mark.parametrize("lost", ["every copy", "one copy", "a copy cut short"])
def test_a_move_that_lost_a_prepared_copy_before_any_file_changed_is_dropped_by_the_next_start(tmp_path, lost):
    directory, _plan, saved = _journalled(tmp_path, {"wrist_left": UNSTAMPED})
    before_live = {name: digest for name, digest in _live(directory).items() if not name.startswith(".")}
    before_live.pop(cm.JOURNAL_NAME)
    copies = sorted(directory.glob(".*.role_change"))
    assert len(copies) == 3
    if lost == "a copy cut short":
        copies[0].write_bytes(copies[0].read_bytes()[:10])
    else:
        for copy in copies if lost == "every copy" else copies[:1]:
            copy.unlink()
    assert cm.standing_move(directory) == cm.StandingMove(cm.WILL_DROP, True)
    assert cm.WILL_DROP == (
        "a change of the camera roles stopped before any calibration file was changed and can no longer be "
        "finished; no take is recorded until the backend is started again, which drops the change and leaves the "
        "files and the roles as they were"
    )
    assert cm.recover(directory, saved, now=NOON) == (cm.DROPPED,)
    assert cm.DROPPED == (
        "a change of the camera roles that stopped before any calibration file was changed could not be finished "
        "and was dropped: the files and the roles are as they were; make the change again on Settings, Station"
    )
    # All before: the files as they were, the unnamed one still unnamed, no journal, no copy, no roles saved.
    assert _live(directory) == before_live and saved.times == 0
    assert cm.standing_move(directory) is None
    # The change can be made again.
    plan = _following(directory, BEFORE, SWAP)
    cm.apply_moves(directory, plan, saved, {"roles": SWAP}, now=NOON)
    assert json.loads((directory / RIGHT).read_text())["camera"] == "cam_b"


def test_a_move_stopped_after_a_file_was_recorded_in_place_is_finished_by_the_next_start(tmp_path):
    # Stopped after the unnamed file was recorded in place and before the lenses left their names.
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    plan = _following(directory, BEFORE, SWAP)
    saved = Saved()
    patch = pytest.MonkeyPatch()
    try:
        with pytest.raises(Killed):
            # Three staged copies, the journal, the move's own archive of three files, then the recording's
            # archive and rename: stopped before the eleventh operation.
            cm.apply_moves(directory, plan, _kill_at(patch, 11, saved)[0], {"roles": SWAP}, now=NOON)
    finally:
        patch.undo()
    assert json.loads((directory / LEFT).read_text())["camera"] == "cam_b"
    assert cm.standing_move(directory) == cm.StandingMove(cm.HALF_DONE, True)
    assert cm.recover(directory, saved, now=NOON) == plan.did
    assert json.loads((directory / RIGHT).read_text())["camera"] == "cam_b"


def test_a_file_to_be_recorded_that_is_gone_is_put_in_place_from_its_prepared_copy(tmp_path):
    directory, plan, saved = _journalled(tmp_path, {"wrist_left": UNSTAMPED}, {**BEFORE, "wrist_left": None})
    # Somebody removed the file between the stop and the start.
    (directory / LEFT).unlink()
    assert cm.recover(directory, saved, now=NOON) == plan.did
    assert json.loads((directory / LEFT).read_text())["camera"] == "cam_b"


def _step(**changes) -> dict:
    """One well-formed step of a journal, with what a case changes about it."""
    step = {
        "source": LEFT,
        "camera": "cam_b",
        "destination": RIGHT,
        "sha256": "0" * 64,
        "stamps": False,
        "staged": f".{RIGHT}.{'a' * 32}.role_change",
        "arrives": "0" * 64,
    }
    return {**step, **changes}


def _journal(*steps, **changes) -> str:
    return json.dumps({"version": 1, "steps": list(steps), "roles": {}, "did": [], **changes})


NOT_OURS = [
    "{",
    "{}",
    "[]",
    _journal(steps="no list"),
    # A change that moves nothing writes no journal: one with no step would only save roles.
    _journal(),
    _journal(did=[1]),
    json.dumps({"version": 1, "steps": [_step()], "did": []}),
    _journal([]),
    _journal(_step(stamps="no")),
    _journal({key: value for key, value in _step().items() if key != "stamps"}),
    # A name outside the directory, where a file stands and where none does.
    _journal(_step(source="../outside.json", destination=None, staged=None, arrives=None)),
    _journal(_step(source="../nothing-there.json", destination=None, staged=None, arrives=None)),
    _journal(_step(source=HEAD_EXTRINSICS, destination=None, staged=None, arrives=None)),
    _journal(_step(sha256=5)),
    _journal(_step(destination="../x")),
    _journal(_step(staged="../../outside")),
    _journal(_step(staged=None)),
    _journal(_step(destination=None)),
    _journal(_step(arrives=None)),
    _journal(_step(arrives=5)),
    _journal(_step(staged=f".{LEFT}.{'a' * 32}.role_change")),
    # A file is recorded under its own name, and nothing is recorded without a prepared copy.
    _journal(_step(stamps=True)),
    _journal(_step(stamps=True, destination=None, staged=None, arrives=None)),
    _journal(version=0),
    _journal(version="1"),
    _journal(version=True),
    _journal(version=None),
    _journal(version=1.0),
]


@pytest.mark.parametrize("journal", NOT_OURS)
def test_a_journal_that_is_not_one_the_engine_wrote_moves_nothing_and_holds_the_station(tmp_path, journal):
    directory = _station(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (directory / cm.JOURNAL_NAME).write_text(journal)
    before, saved = _hashes(tmp_path), Saved()
    assert cm.standing_move(directory) == cm.StandingMove(cm.JOURNAL_UNREADABLE, False)
    with pytest.raises(cm.MoveUnfinished) as unfinished:
        cm.recover(directory, saved)
    assert str(unfinished.value) == cm.JOURNAL_UNREADABLE
    assert _hashes(tmp_path) == before and saved.times == 0
    # No other move is begun over it.
    with pytest.raises(cm.MoveUnfinished) as second:
        cm.apply_moves(directory, cm.plan_moves(directory, BEFORE, SWAP), saved, {}, now=NOON)
    assert str(second.value) == cm.JOURNAL_UNREADABLE and _hashes(tmp_path) == before


def test_a_well_formed_journal_of_each_kind_of_step_is_taken_for_one_the_engine_wrote(tmp_path):
    directory = _station(tmp_path)
    aside = _step(destination=None, staged=None, arrives=None)
    recorded = _step(source=HEAD_EXTRINSICS, destination=HEAD_EXTRINSICS, stamps=True)
    recorded["staged"] = f".{HEAD_EXTRINSICS}.{'b' * 32}.role_change"
    (directory / cm.JOURNAL_NAME).write_text(_journal(_step(), aside, recorded))
    # None of its copies is there and files differ from what it states: neither finished nor dropped.
    assert cm.standing_move(directory) == cm.StandingMove(cm.COPIES_LOST, False)


def test_a_journal_of_a_newer_layout_is_left_whole_for_the_version_that_wrote_it(tmp_path):
    directory, _plan, saved = _journalled(tmp_path)
    path = directory / cm.JOURNAL_NAME
    path.write_text(json.dumps({**json.loads(path.read_text()), "version": 99}))
    before = _hashes(tmp_path)
    assert cm.standing_move(directory) == cm.StandingMove(cm.JOURNAL_NEWER, False)
    with pytest.raises(cm.MoveUnfinished) as unfinished:
        cm.recover(directory, saved, now=NOON)
    assert str(unfinished.value) == cm.JOURNAL_NEWER
    assert _hashes(tmp_path) == before and saved.times == 0
    # The journal the engine writes states the version it is carried out as.
    assert json.loads(path.read_text())["version"] == 99 and cm.JOURNAL_VERSION == 1


def test_what_stands_is_told_by_reading_only_and_never_raises(tmp_path, monkeypatch):
    directory = _station(tmp_path)
    assert cm.standing_move(directory) is None and cm.move_in_progress(directory) is None
    assert cm.standing_move(tmp_path / "none") is None
    # A journal nobody can open still holds the station, and says that it cannot be read.
    (directory / cm.JOURNAL_NAME).mkdir()
    assert cm.move_in_progress(directory) == cm.JOURNAL_UNREADABLE
    # A journal whose files cannot be looked at is told from what can be: no copy counts as prepared.
    held, _plan, _saved = _journalled(tmp_path / "held")
    before = _hashes(tmp_path)
    monkeypatch.setattr(cm, "_sha256", lambda path: (_ for _ in ()).throw(OSError(13, "Permission denied")))
    assert cm.standing_move(held) == cm.StandingMove(cm.COPIES_LOST, False)
    assert _hashes(tmp_path) == before


def test_a_drop_that_cannot_remove_the_journal_keeps_the_prepared_copies_for_the_next_start(tmp_path, monkeypatch):
    directory, _plan, saved = _journalled(tmp_path)
    copies = sorted(directory.glob(".*.role_change"))
    copies[0].unlink()
    remove = cm._remove

    def stuck(path):
        if path.name == cm.JOURNAL_NAME:
            raise OSError(13, "Permission denied")
        remove(path)

    monkeypatch.setattr(cm, "_remove", stuck)
    with pytest.raises(cm.MoveUnfinished) as unfinished:
        cm.recover(directory, saved, now=NOON)
    assert str(unfinished.value) == cm.HALF_DONE and copies[1].exists()
    monkeypatch.undo()
    assert cm.recover(directory, saved, now=NOON) == (cm.DROPPED,)


# --- two at once -----------------------------------------------------------------------------------------------


def test_a_move_holds_the_directory_against_an_install_until_it_is_whole(tmp_path):
    import threading

    directory = _station(tmp_path)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    seen: list[dict] = []
    installer: list[threading.Thread] = []

    def save() -> None:
        # An install asked for in the middle of the move waits for the whole of it.
        thread = threading.Thread(
            target=lambda: seen.append(
                station_store.install(
                    directory, RIGHT, {"camera": "cam_b", "n": 2}, kind="wrist_right_camera", operator="Alex"
                )
            )
        )
        installer.append(thread)
        thread.start()
        thread.join(timeout=0.2)
        assert thread.is_alive() and seen == []

    cm.apply_moves(directory, plan, save, {}, now=NOON)
    installer[0].join(timeout=10)
    assert len(seen) == 1 and json.loads((directory / RIGHT).read_text())["n"] == 2
    # What the install replaced is the moved file, and the history holds it.
    assert cm.move_in_progress(directory) is None


# --- confirming a file that names no camera --------------------------------------------------------------------


def test_confirming_stamps_the_file_for_the_camera_keeps_the_rest_and_archives_what_it_replaced(tmp_path):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    before = (directory / LEFT).read_bytes()
    said = cm.confirm_lens(directory, LEFT, "cam_b", now=NOON)
    assert said == "left_wrist_camera_intrinsics.json is confirmed as the lens of camera 'cam_b'"
    after = json.loads((directory / LEFT).read_text())
    assert after == {**json.loads(before), "camera": "cam_b"}
    # The very bytes a change of hands records the file as, and no copy of the engine's is left beside it.
    assert (directory / LEFT).read_bytes() == _recorded_bytes(before, "cam_b")
    assert [path.name for path in directory.iterdir() if path.name.startswith(".")] == []
    kept = directory / "history" / "2026-03-04" / f"120000_replaced_{LEFT}"
    assert kept.read_bytes() == before
    # Nothing else of the directory changed, and the port label a station states is said with the camera.
    _put(directory, HEAD, None)
    assert cm.confirm_lens(directory, HEAD, "cam_a", {"cam_a": "J1"}).endswith("camera 'cam_a' (port label 'J1')")
    assert json.loads((directory / RIGHT).read_text())["camera"] == "cam_c"


def test_the_head_cameras_position_is_confirmed_as_a_lens_file_is(tmp_path):
    directory = _station(tmp_path)
    before = _unstamp_position(directory)
    said = cm.confirm_lens(directory, HEAD_EXTRINSICS, "cam_a", now=NOON)
    assert said == "head_camera_extrinsics.json is confirmed as the head position of camera 'cam_a'"
    assert (directory / HEAD_EXTRINSICS).read_bytes() == _recorded_bytes(before, "cam_a")
    assert (directory / "history" / "2026-03-04" / f"120000_replaced_{HEAD_EXTRINSICS}").read_bytes() == before


@pytest.mark.parametrize(
    ("name", "content", "refusal"),
    [
        ("wrist_calibration_offsets.json", "{}", "that is not a calibration file that names a camera"),
        ("../other.json", "{}", "that is not a calibration file that names a camera"),
        (HEAD_EXTRINSICS, "{}", "head_camera_extrinsics.json already names camera 'cam_a'"),
        (LEFT, None, "left_wrist_camera_intrinsics.json could not be read"),
        (LEFT, "{", "left_wrist_camera_intrinsics.json is not valid JSON"),
        (LEFT, json.dumps({"camera": "cam_c"}), "left_wrist_camera_intrinsics.json already names camera 'cam_c'"),
    ],
)
def test_a_file_that_is_no_unstamped_file_of_a_camera_is_not_confirmed(tmp_path, name, content, refusal):
    directory = _station(tmp_path)
    (directory / LEFT).unlink()
    if content is not None and name == LEFT:
        (directory / LEFT).write_text(content)
    before = _hashes(tmp_path)
    with pytest.raises(cm.MoveRefused) as refused:
        cm.confirm_lens(directory, name, "cam_b", now=NOON)
    assert str(refused.value) == refusal and _hashes(tmp_path) == before
    with pytest.raises(cm.MoveRefused, match="could not be read"):
        cm.confirm_lens(tmp_path / "no-such-directory", LEFT, "cam_b")


@pytest.mark.parametrize(
    ("failing", "refusal"),
    [
        ("_write_staged", "could not be written (No space left on device); nothing was changed"),
        ("_rename", "could not be written (No space left on device); nothing was changed"),
    ],
)
def test_a_confirmation_that_cannot_be_written_changes_nothing(tmp_path, monkeypatch, failing, refusal):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    before = _hashes(tmp_path)

    def fails(*args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cm, failing, fails)
    with pytest.raises(cm.MoveRefused) as refused:
        cm.confirm_lens(directory, LEFT, "cam_b", now=NOON)
    assert str(refused.value) == f"left_wrist_camera_intrinsics.json {refusal}"
    # Neither the prepared copy nor the history copy made for it is left behind.
    assert _hashes(tmp_path) == before


def test_a_confirmation_that_cannot_be_archived_changes_nothing_and_one_that_cannot_be_synced_stands(
    tmp_path, monkeypatch
):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED})
    (directory / "history").write_text("in the way")
    before = _hashes(tmp_path)
    with pytest.raises(cm.MoveRefused, match=r"left_wrist_camera_intrinsics.json could not be archived \("):
        cm.confirm_lens(directory, LEFT, "cam_b", now=NOON)
    assert _hashes(tmp_path) == before
    (directory / "history").unlink()
    # The file is in place by the time its directory is synced: a sync that fails takes nothing back.
    monkeypatch.setattr(cm, "fsync_dir", lambda path: (_ for _ in ()).throw(OSError(5, "Input/output error")))
    assert cm.confirm_lens(directory, LEFT, "cam_b", now=NOON).endswith("camera 'cam_b'")
    assert json.loads((directory / LEFT).read_text())["camera"] == "cam_b"


@pytest.mark.parametrize("failing", ["_write_staged", "keep_copy"])
def test_several_files_are_all_prepared_before_one_is_confirmed_so_a_later_failure_confirms_none(
    tmp_path, monkeypatch, failing
):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED, "wrist_right": UNSTAMPED})
    before = _hashes(tmp_path)
    target = cm if failing == "_write_staged" else station_store
    real, calls = getattr(target, failing), []

    def fails_on_the_second(*args):
        calls.append(args)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return real(*args)

    monkeypatch.setattr(target, failing, fails_on_the_second)
    with pytest.raises(cm.MoveRefused) as refused:
        cm.confirm_lenses(directory, [(LEFT, "cam_b"), (RIGHT, "cam_c")], now=NOON)
    assert str(refused.value).startswith("right_wrist_camera_intrinsics.json could not be ")
    assert str(refused.value).endswith("(No space left on device); nothing was changed")
    # The first file is not stamped, and neither its prepared copy nor its history copy is left.
    assert _hashes(tmp_path) == before
    monkeypatch.undo()
    with pytest.raises(cm.MoveRefused, match="already names camera 'cam_a'"):
        cm.confirm_lenses(directory, [(LEFT, "cam_b"), (HEAD, "cam_a")], now=NOON)
    assert _hashes(tmp_path) == before
    assert cm.confirm_lenses(directory, [(LEFT, "cam_b"), (RIGHT, "cam_c")], now=NOON) == (
        "left_wrist_camera_intrinsics.json is confirmed as the lens of camera 'cam_b'",
        "right_wrist_camera_intrinsics.json is confirmed as the lens of camera 'cam_c'",
    )


def test_a_rename_that_fails_after_another_was_made_says_which_files_were_confirmed(tmp_path, monkeypatch):
    directory = _station(tmp_path, {"wrist_left": UNSTAMPED, "wrist_right": UNSTAMPED})
    right = (directory / RIGHT).read_bytes()
    real, calls = cm._rename, []

    def fails_on_the_second(staged, destination):
        calls.append(destination)
        if len(calls) == 2:
            raise OSError(5, "Input/output error")
        real(staged, destination)

    monkeypatch.setattr(cm, "_rename", fails_on_the_second)
    with pytest.raises(cm.MoveRefused) as refused:
        cm.confirm_lenses(directory, [(LEFT, "cam_b"), (RIGHT, "cam_c")], now=NOON)
    assert str(refused.value) == (
        "right_wrist_camera_intrinsics.json could not be written (Input/output error); confirmed before it: "
        "left_wrist_camera_intrinsics.json"
    )
    assert json.loads((directory / LEFT).read_text())["camera"] == "cam_b"
    # The file that was not confirmed is as it was, with no prepared copy and no history copy saying otherwise.
    assert (directory / RIGHT).read_bytes() == right
    assert [path.name for path in directory.iterdir() if path.name.startswith(".")] == []
    assert [path.name for path in (directory / "history").rglob("*.json")] == [f"120000_replaced_{LEFT}"]


def test_a_file_an_install_already_archived_is_not_archived_a_second_time_when_it_moves(tmp_path):
    directory = tmp_path / "calibration"
    station_store.install(
        directory, LEFT, {"camera": "cam_b"}, kind="wrist_left_camera", operator="Alex", now=NOON
    )
    _put(directory, RIGHT, "cam_c")
    history = _kept(directory)
    plan = cm.plan_moves(directory, BEFORE, SWAP)
    cm.apply_moves(directory, plan, Saved(), {}, now=NOON)
    # Only the file the history did not hold yet was added to it.
    assert len(_kept(directory) - history) == 1
    assert json.loads((directory / RIGHT).read_text())["camera"] == "cam_b"


# --- the directory's hold ----------------------------------------------------------------------------------------


def test_a_plan_waits_for_whoever_holds_the_directory_and_reads_it_whole(tmp_path):
    directory = _station(tmp_path)
    after = dict(zip(ROLES, ("cam_a", "cam_c", "cam_b"), strict=True))
    planned: list[cm.MovePlan] = []
    reader = threading.Thread(target=lambda: planned.append(cm.plan_moves(directory, BEFORE, after)))
    with station_store.holding(directory):
        reader.start()
        reader.join(0.3)
        # An install is half made: the plan is not made of what it has written so far.
        assert reader.is_alive() and planned == []
        (directory / LEFT).unlink()
    reader.join(10)
    assert not reader.is_alive()
    assert planned == [cm.plan_moves(directory, BEFORE, after)]
    assert [step.source for step in planned[0].steps] == [RIGHT]


def test_a_plan_that_no_longer_comes_out_the_same_is_refused_inside_the_hold_and_nothing_is_saved(tmp_path):
    directory = _station(tmp_path)
    after = dict(zip(ROLES, ("cam_a", "cam_c", "cam_b"), strict=True))
    plan = cm.plan_moves(directory, BEFORE, after)
    (directory / LEFT).unlink()
    before, saves, held = _hashes(directory), [], []

    def again() -> cm.MovePlan:
        held.append(station_store._INSTALL_LOCK.locked())
        return cm.plan_moves_in_hold(directory, BEFORE, after)

    with pytest.raises(cm.MoveRefused, match=cm.CHANGED_SINCE_PLAN):
        cm.apply_moves(directory, plan, lambda: saves.append(1), {}, again=again)
    assert held == [True] and saves == [] and _hashes(directory) == before

    # A plan with no step saves its roles in the same hold.
    cm.apply_moves(directory, cm.MovePlan(), lambda: saves.append(station_store._INSTALL_LOCK.locked()), {})
    assert saves == [True]


def test_a_directory_that_is_not_there_is_planned_for_and_saved_without_a_hold(tmp_path):
    missing = tmp_path / "nowhere"
    after = dict(zip(ROLES, ("cam_a", "cam_c", "cam_b"), strict=True))
    plan = cm.plan_moves(missing, BEFORE, after)
    saves: list[int] = []
    cm.apply_moves(
        missing, plan, lambda: saves.append(1), {}, again=lambda: cm.plan_moves_in_hold(missing, BEFORE, after)
    )
    assert plan.steps == () and saves == [1]
