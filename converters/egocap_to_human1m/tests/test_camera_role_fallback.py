# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Camera roles inferred from stream names, only for roles neither the session nor the delivery binds."""

import synth

import egocap_to_human1m as converter
from egocap_to_human1m.native import Take

meta = converter.metadata

HEAD, WRIST_L, WRIST_R = "head_human_camera", "wrist_human_camera_left", "wrist_human_camera_right"


def _take(make_take, cameras, role_map=None, **kwargs):
    """A take with the given camera streams; a session records roles only when ``role_map`` is given."""
    spec = synth.Spec(cameras=cameras, roles=role_map is not None, role_map=role_map, **kwargs)
    return make_take(spec)


def _roles(delivery, take, **kwargs):
    return meta.camera_roles(meta.load(delivery), Take(take), **kwargs)


def _no_views(delivery):
    delivery["cameras"] = {}
    return delivery


def test_fallback_applies_when_no_roles_are_recorded_or_declared(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L, WRIST_R))
    roles, by_camera, problems = _roles(_no_views(delivery), take)
    assert roles == {"ego": HEAD, "wrist_left": WRIST_L, "wrist_right": WRIST_R}
    assert by_camera == {HEAD: "ego", WRIST_L: "wrist_left", WRIST_R: "wrist_right"}
    assert problems == []


def test_fallback_can_be_switched_off(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L))
    assert _roles(_no_views(delivery), take, fallback=False)[0] == {}


def test_a_recorded_role_wins(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L, "other_cam"), role_map={"ego": "other_cam"})
    roles = _roles(_no_views(delivery), take)[0]
    assert roles["ego"] == "other_cam"
    assert roles["wrist_left"] == WRIST_L
    assert HEAD not in roles.values()


def test_a_delivery_declared_role_wins(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L, "other_cam"))
    _no_views(delivery)["cameras"]["roles"] = {"other_cam": "ego"}
    roles, _, problems = _roles(delivery, take)
    assert roles["ego"] == "other_cam"
    assert roles["wrist_left"] == WRIST_L
    assert problems == []


def test_a_stream_already_bound_to_another_role_is_not_reused(make_take, delivery):
    recorded = _take(make_take, (HEAD, WRIST_L), role_map={"wrist_right": HEAD})
    roles = _roles(_no_views(delivery), recorded)[0]
    assert roles == {"wrist_right": HEAD, "wrist_left": WRIST_L}


def test_a_stream_declared_for_another_role_by_the_delivery_is_not_reused(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L))
    _no_views(delivery)["cameras"]["roles"] = {WRIST_L: "wrist_right"}
    roles = _roles(delivery, take)[0]
    assert roles == {"wrist_right": WRIST_L, "ego": HEAD}


def test_a_missing_stream_leaves_the_role_unknown(make_take, delivery):
    take = _take(make_take, (HEAD,))
    roles = _roles(_no_views(delivery), take)[0]
    assert roles == {"ego": HEAD}
    assert "wrist_left" not in roles
    assert "wrist_right" not in roles


def test_an_unrelated_stream_name_is_never_guessed(make_take, delivery):
    take = _take(make_take, ("head_camera", "left_cam"))
    assert _roles(_no_views(delivery), take)[0] == {}


def test_the_reference_becomes_the_head_camera(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L))
    cameras, reference, problems = meta.expected_cameras(meta.load(_no_views(delivery)), Take(take))
    assert cameras == [HEAD, WRIST_L]
    assert reference == HEAD
    assert problems == []


def test_the_finding_appears_in_the_report(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L))
    report = converter.inspect(take, metadata=_no_views(delivery))
    found = [f for f in report.takes[0].findings if f.code == "camera_roles.fallback"]
    assert {f.detail["role"]: f.detail["camera"] for f in found} == {"ego": HEAD, "wrist_left": WRIST_L}
    assert {f.severity for f in found} == {"info"}
    assert "camera_roles.fallback" in report.to_json()


def test_no_finding_when_the_session_records_the_roles(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L), role_map={"ego": HEAD, "wrist_left": WRIST_L})
    report = converter.inspect(take, metadata=_no_views(delivery))
    assert "camera_roles.fallback" not in synth.codes(report)


def test_only_the_unbound_roles_get_a_finding(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L), role_map={"ego": HEAD})
    report = converter.inspect(take, metadata=_no_views(delivery))
    found = [f.detail["role"] for f in report.takes[0].findings if f.code == "camera_roles.fallback"]
    assert found == ["wrist_left"]


def test_a_view_declared_for_the_stream_by_the_delivery_blocks_the_fallback(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L))
    delivery["cameras"] = {"views": {HEAD: "wrist_right", WRIST_L: "main"}}
    assert _roles(delivery, take)[0] == {}


def test_a_view_that_agrees_with_the_inferred_role_keeps_the_fallback(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L))
    delivery["cameras"] = {"views": {HEAD: "observation.images.main", WRIST_L: "wrist_left"}}
    assert _roles(delivery, take)[0] == {"ego": HEAD, "wrist_left": WRIST_L}


def test_a_different_reference_camera_blocks_only_the_ego_fallback(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L, "other_cam"))
    delivery["cameras"] = {"reference": "other_cam"}
    assert _roles(delivery, take)[0] == {"wrist_left": WRIST_L}


def test_the_same_reference_camera_keeps_the_ego_fallback(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L))
    delivery["cameras"] = {"reference": HEAD}
    assert _roles(delivery, take)[0]["ego"] == HEAD


def test_a_camera_the_delivery_views_leave_out_gets_no_fallback_role(make_take, delivery):
    take = _take(make_take, (HEAD, "other_cam"))
    delivery["cameras"] = {"views": {"other_cam": "main"}}
    roles, _, _ = _roles(delivery, take)
    assert HEAD not in roles.values()
    cameras, reference, _ = meta.expected_cameras(meta.load(delivery), Take(take))
    assert cameras == ["other_cam"]
    assert reference != HEAD


def test_a_camera_the_delivery_views_leave_out_gets_no_finding(make_take, delivery):
    take = _take(make_take, (HEAD, "other_cam"))
    delivery["cameras"] = {"views": {"other_cam": "main"}}
    report = converter.inspect(take, metadata=delivery)
    found = [f.detail["camera"] for f in report.takes[0].findings if f.code == "camera_roles.fallback"]
    assert HEAD not in found


def _corrupt_roles(take):
    synth.set_writable(take.parent)
    (take.parent / "camera_roles.json").write_text("{not json")


def test_an_unreadable_role_record_is_reported_and_never_triggers_the_fallback(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L), role_map={"ego": HEAD})
    _corrupt_roles(take)
    roles, _, problems = _roles(_no_views(delivery), take)
    assert roles == {}
    assert any("camera_roles.json is unreadable" in p for p in problems)
    report = converter.inspect(take, metadata=_no_views(delivery))
    assert "camera_roles.fallback" not in synth.codes(report)
    assert any("camera_roles.json is unreadable" in f.message for f in report.takes[0].findings)


def test_an_absent_role_record_still_falls_back_without_a_problem(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L))
    roles, _, problems = _roles(_no_views(delivery), take)
    assert roles == {"ego": HEAD, "wrist_left": WRIST_L}
    assert problems == []


def test_a_valid_role_record_is_no_problem(make_take, delivery):
    take = _take(make_take, (HEAD, WRIST_L), role_map={"ego": HEAD})
    assert _roles(_no_views(delivery), take)[2] == []
