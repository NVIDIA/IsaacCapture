# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import numpy as np
import pytest
from calibration_synthetic import (
    FISHEYE_K,
    K_TRUE,
    PINHOLE_CAMERA,
    SIZE,
    SPEC,
    T_HEADSET_CAMERA,
    T_OPENXR_FROM_FLU,
    T_WORLD_BOARD,
    board_pose,
    exact_view,
    fisheye_project,
    fisheye_rays,
    fisheye_solver_poses,
    fisheye_view,
    head_pose_for,
    solver_poses,
)
from scipy.spatial.transform import Rotation

from egocap.calibration.board import CalibrationError
from egocap.calibration.camera_model import project
from egocap.calibration.extrinsics import solve_with_head_direction_check
from egocap.calibration.files import FISHEYE, PINHOLE, intrinsics_from_record
from egocap.calibration.frames import homogeneous, invert_pose
from egocap.calibration.grading import (
    ACCEPTABLE,
    BAD,
    EXCELLENT,
    EXTRINSICS_DROPPED_SHARE,
    EXTRINSICS_UNCERTAINTY_M,
    EXTRINSICS_VIEWS,
    INTRINSICS_COVERAGE,
    INTRINSICS_FOCAL_UNCERTAINTY,
    INTRINSICS_REACH,
    INTRINSICS_TILT_SPREAD,
    INTRINSICS_VIEWS,
    field_of_view_line,
    grade_calibration,
    grade_extrinsics,
    grade_intrinsics,
    worst_grade,
)
from egocap.calibration.intrinsics import solve_intrinsics


def _intrinsics(rms_px, **extra):
    """An intrinsics record that carries its error and nothing about its views."""
    return {"rms_calibrate_camera": rms_px, **extra}


def _extrinsics(spread_m, pnp_rms_px, **extra):
    """An extrinsics record that carries its residuals and nothing about its views."""
    return {
        "best_method": "PARK",
        "methods": {"PARK": {"board_position_std_norm_m": spread_m}, "TSAI": {"board_position_std_norm_m": 9.0}},
        "mean_pnp_reproj_rms_px": pnp_rms_px,
        **extra,
    }


def _pinned_intrinsics(rms_px=0.2, **changes):
    """An intrinsics record as the solve returns it, with views that pin the camera well unless changed."""
    evidence = {"num_views_used": 30, "corner_coverage": 0.9, "tilt_spread": 0.045, "focal_uncertainty": 0.002}
    return _intrinsics(rms_px, **(evidence | changes))


#: The two angles of a solve whose corners stopped well short of the picture's own, and of one whose lens
#: model does not reach its own picture's corners at all.
SHORT_OF_THE_CORNERS = {"max_field_angle_deg": 30.0, "picture_corner_angle_deg": 42.0}
CORNERS_NOT_REACHED = {"max_field_angle_deg": 30.0, "picture_corner_angle_deg": None}


def _angles(record):
    return {"seen_deg": record.get("max_field_angle_deg"), "corner_deg": record.get("picture_corner_angle_deg")}


def _pinned_extrinsics(spread_m=0.002, pnp_rms_px=0.4, **changes):
    """An extrinsics record as the solve returns it, with views that pin the position well unless changed."""
    evidence = {
        "position_uncertainty_m": 0.003,
        "head_turn_spread_deg": [11.0, 8.0, 5.0],
        "n_views": 30,
        "num_views_outlier_removed": 0,
    }
    return _extrinsics(spread_m, pnp_rms_px, **(evidence | changes))


@pytest.mark.parametrize(
    "rms_px, grade",
    [
        (0.0, EXCELLENT),
        (0.499, EXCELLENT),
        (0.5, ACCEPTABLE),
        (0.999, ACCEPTABLE),
        (1.0, BAD),
        (float("nan"), BAD),
    ],
)
def test_intrinsics_are_graded_by_reprojection_error_at_half_a_pixel_and_one_pixel(rms_px, grade):
    assert grade_intrinsics(rms_px) == grade


@pytest.mark.parametrize(
    "spread_m, pnp_rms_px, grade",
    [
        (0.0049, 0.99, EXCELLENT),
        (0.005, 0.5, ACCEPTABLE),
        (0.004, 1.0, ACCEPTABLE),
        (0.0099, 1.99, ACCEPTABLE),
        (0.010, 0.5, BAD),
        (0.004, 2.0, BAD),
        (float("nan"), 0.1, BAD),
    ],
)
def test_extrinsics_need_both_a_still_board_and_a_good_pose_fit_for_each_grade(spread_m, pnp_rms_px, grade):
    assert grade_extrinsics(spread_m, pnp_rms_px) == grade


def test_the_worst_of_several_grades_is_the_overall_one_and_none_have_none():
    assert worst_grade([EXCELLENT, ACCEPTABLE]) == ACCEPTABLE and worst_grade([BAD, EXCELLENT]) == BAD
    assert worst_grade([EXCELLENT]) == EXCELLENT and worst_grade([]) is None


def test_the_field_of_view_line_says_how_far_out_corners_were_seen_and_where_the_pictures_corners_lie():
    assert field_of_view_line(61.4, 68.2) == (
        "Corners seen out to 61 degrees from the axis; the picture's corners lie at 68 degrees."
    )
    # A model that stops short of its own picture's corners has no angle to give for them.
    assert field_of_view_line(61.4, None) == (
        "Corners seen out to 61 degrees from the axis; the lens model does not reach the picture's corners."
    )
    assert field_of_view_line(61.4) == field_of_view_line(61.4, None)
    # Nothing was assessed where no intrinsics were solved, or where their record says nothing of it.
    assert field_of_view_line(None) == field_of_view_line(None, 68.2) == "Field of view: not assessed."


def test_the_part_carries_the_two_angles_as_numbers_and_the_sentence_made_of_them():
    part = grade_calibration(_intrinsics(0.2, max_field_angle_deg=61.4, picture_corner_angle_deg=68.2), None)[
        "intrinsics"
    ]
    assert part["field_angle_deg"] == {"seen": 61.4, "picture_corner": 68.2}
    assert part["field_of_view"] == field_of_view_line(61.4, 68.2)
    unreached = grade_calibration(_intrinsics(0.2, max_field_angle_deg=61.4, picture_corner_angle_deg=None), None)
    assert unreached["intrinsics"]["field_angle_deg"] == {"seen": 61.4, "picture_corner": None}
    assert unreached["intrinsics"]["field_of_view"].endswith("does not reach the picture's corners.")
    # A record that never carried the angles was not assessed, and draws no advice about them.
    unassessed = grade_calibration(_intrinsics(0.2), None)
    assert unassessed["intrinsics"]["field_angle_deg"] == {"seen": None, "picture_corner": None}
    assert unassessed["intrinsics"]["field_of_view"] == "Field of view: not assessed."
    assert unassessed["feedback"] == [] and "max_usable_alpha" not in unassessed["intrinsics"]


def test_nothing_solved_has_no_grade_no_parts_and_no_advice():
    assert grade_calibration(None, None) == {
        "overall": None,
        "intrinsics": None,
        "extrinsics": None,
        "feedback": [],
    }


@pytest.mark.parametrize(
    "intrinsics, extrinsics",
    [
        (_intrinsics(0.2), _extrinsics(0.002, 0.4)),
        (_pinned_intrinsics(), _pinned_extrinsics()),
        (_pinned_intrinsics(max_field_angle_deg=40.0, picture_corner_angle_deg=42.0), _pinned_extrinsics()),
    ],
)
def test_excellent_results_are_installable_and_come_with_no_advice(intrinsics, extrinsics):
    graded = grade_calibration(intrinsics, extrinsics)
    assert graded["overall"] == EXCELLENT and graded["feedback"] == []
    part = graded["intrinsics"]
    assert list(part) == [
        "grade",
        "rms_px",
        "field_angle_deg",
        "field_of_view",
        "installable",
        "not_installable_reason",
        "install_rule",
    ]
    assert (part["grade"], part["rms_px"], part["installable"], part["not_installable_reason"]) == (
        EXCELLENT,
        0.2,
        True,
        None,
    )
    # The rule is stated whether or not the solve met it, for the file an install writes to carry.
    assert part["install_rule"] == "Intrinsics are installed only when excellent."
    assert part["field_of_view"] == field_of_view_line(**_angles(intrinsics))
    assert graded["extrinsics"] == {
        "grade": EXCELLENT,
        "board_position_spread_m": 0.002,
        "mean_pnp_reproj_rms_px": 0.4,
        "installable": True,
        "not_installable_reason": None,
        "install_rule": (
            "Extrinsics are installed unless graded bad, and only with the intrinsics they were solved with "
            "when those may be installed."
        ),
        "with_intrinsics": True,
    }
    assert json.loads(json.dumps(graded)) == graded


@pytest.mark.parametrize("record", [_intrinsics, _pinned_intrinsics])
@pytest.mark.parametrize("rms_px, grade", [(0.7, ACCEPTABLE), (1.4, BAD)])
def test_intrinsics_are_installable_only_when_excellent(record, rms_px, grade):
    graded = grade_calibration(record(rms_px), None)
    part = graded["intrinsics"]
    assert graded["overall"] == part["grade"] == grade and graded["extrinsics"] is None
    assert part["installable"] is False
    assert part["not_installable_reason"] == (
        f"Intrinsics are installed only when excellent, and this solve is {grade} at {rms_px:.2f} px."
    )
    # Intrinsics whose record says nothing of how far out the lens was seen carry no figure for it.
    assert part["field_angle_deg"] == {"seen": None, "picture_corner": None}
    assert part["field_of_view"] == "Field of view: not assessed."
    assert graded["feedback"] == [
        f"Intrinsics error is {rms_px:.2f} px (excellent is under 0.5): record again moving more slowly so the "
        "board stays sharp, tilting the camera and changing its distance to the board."
    ]


WANDERS = "the board wanders {:.1f} mm where the limit is 10 mm"
FITS = "the board's poses fit the picture to {:.2f} px where the limit is 2 px"


@pytest.mark.parametrize(
    "spread_m, pnp_rms_px, grade, advice, refused_for",
    [
        (0.007, 0.5, ACCEPTABLE, ["The board wanders 7.0 mm"], None),
        (0.003, 1.5, ACCEPTABLE, ["The board's poses fit the picture to 1.50 px"], None),
        (
            0.008,
            1.2,
            ACCEPTABLE,
            ["The board wanders 8.0 mm", "The board's poses fit the picture to 1.20 px"],
            None,
        ),
        # A refusal names the number that crossed its limit: the wander, the pose fit, or both.
        (0.020, 0.5, BAD, ["The board wanders 20.0 mm"], WANDERS.format(20.0)),
        (0.003, 2.5, BAD, ["The board's poses fit the picture to 2.50 px"], FITS.format(2.5)),
        (
            0.030,
            3.0,
            BAD,
            ["The board wanders 30.0 mm", "The board's poses fit the picture to 3.00 px"],
            f"{WANDERS.format(30.0)}; {FITS.format(3.0)}",
        ),
        # A number that is only not excellent draws advice, and is not given as the reason.
        (
            0.007,
            2.5,
            BAD,
            ["The board wanders 7.0 mm", "The board's poses fit the picture to 2.50 px"],
            FITS.format(2.5),
        ),
        (
            0.020,
            1.5,
            BAD,
            ["The board wanders 20.0 mm", "The board's poses fit the picture to 1.50 px"],
            WANDERS.format(20.0),
        ),
    ],
)
@pytest.mark.parametrize("record", [_extrinsics, _pinned_extrinsics])
def test_extrinsics_are_installable_unless_bad_and_each_weak_number_draws_its_own_advice(
    record, spread_m, pnp_rms_px, grade, advice, refused_for
):
    graded = grade_calibration(None, record(spread_m, pnp_rms_px))
    part = graded["extrinsics"]
    assert graded["overall"] == part["grade"] == grade and graded["intrinsics"] is None
    assert part["installable"] is (grade != BAD)
    reason = None if refused_for is None else f"Extrinsics graded bad are not installed: {refused_for}."
    assert part["not_installable_reason"] == reason
    assert len(graded["feedback"]) == len(advice)
    assert all(line.startswith(start) for line, start in zip(graded["feedback"], advice))


def test_the_advice_for_a_wandering_board_is_about_the_board_and_the_pace_and_not_about_turning():
    (line,) = grade_calibration(None, _pinned_extrinsics(0.007))["feedback"]
    assert line == (
        "The board wanders 7.0 mm under the solved camera pose (excellent is under 5): record again with the "
        "board perfectly still, moving your head slowly."
    )


def test_the_overall_grade_is_the_worse_part_and_advice_lists_intrinsics_first():
    graded = grade_calibration(_pinned_intrinsics(0.6, **CORNERS_NOT_REACHED), _extrinsics(0.03, 3.0))
    assert graded["overall"] == BAD and graded["intrinsics"]["grade"] == ACCEPTABLE
    assert [line.split()[0:3] for line in graded["feedback"]] == [
        ["Intrinsics", "error", "is"],
        ["The", "lens", "model"],
        ["The", "board", "wanders"],
        ["The", "board's", "poses"],
    ]
    assert grade_calibration(_intrinsics(0.2), _extrinsics(0.007, 0.5))["overall"] == ACCEPTABLE


def test_a_position_solved_with_intrinsics_that_cannot_be_installed_is_not_installed_either():
    # Good extrinsics, but under a camera matrix that will not replace the station's: they would not fit it.
    graded = grade_calibration(_intrinsics(0.7), _extrinsics(0.002, 0.4))
    part = graded["extrinsics"]
    assert part["grade"] == EXCELLENT and part["installable"] is False and part["with_intrinsics"] is True
    assert part["not_installable_reason"].startswith("The camera's position was solved with this run's intrinsics")
    # Extrinsics that are bad on their own keep their own reason.
    bad = grade_calibration(_intrinsics(0.7), _extrinsics(0.03, 0.4))["extrinsics"]
    assert bad["installable"] is False and bad["not_installable_reason"].startswith("Extrinsics graded")
    # Intrinsics whose views do not pin them are as little to install a position under as ones that fit badly.
    thin = grade_calibration(_pinned_intrinsics(num_views_used=5), _pinned_extrinsics())["extrinsics"]
    assert thin["grade"] == EXCELLENT and thin["installable"] is False
    assert thin["not_installable_reason"].startswith("The camera's position was solved with this run's intrinsics")


def test_a_position_solved_under_the_installed_intrinsics_stands_on_its_own():
    part = grade_calibration(None, _extrinsics(0.002, 0.4))["extrinsics"]
    assert part["installable"] is True and "with_intrinsics" not in part
    # Its rule names no intrinsics to be installed with, and is stated whether or not the solve met it.
    assert part["install_rule"] == "Extrinsics are installed unless graded bad."
    refused = grade_calibration(None, _extrinsics(0.02, 0.4))["extrinsics"]
    assert refused["installable"] is False and refused["install_rule"] == part["install_rule"]


# --- whether the views pin the answer ---------------------------------------------------------------------------

ONLY_EXCELLENT = "Intrinsics are installed only when excellent, and this solve is "
#: The rule as a fisheye solve is told it: reach is the one measure that may stop at acceptable.
FISHEYE_RULE = (
    "Intrinsics are installed only when excellent, or acceptable in nothing but how far out the corners were "
    "seen, and this solve is "
)


@pytest.mark.parametrize(
    "change, grade, clause, advice",
    [
        ({"num_views_used": 10}, EXCELLENT, None, None),
        (
            {"num_views_used": 9},
            ACCEPTABLE,
            "it rests on 9 views where at least 10 are needed",
            "The intrinsics rest on only 9 views of the board (excellent is at least 10): record for longer, "
            "keeping the board in view.",
        ),
        ({"num_views_used": 6}, ACCEPTABLE, "it rests on 6 views where at least 10 are needed", None),
        ({"num_views_used": 5}, BAD, "it rests on 5 views where at least 10 are needed", None),
        ({"corner_coverage": 0.5}, EXCELLENT, None, None),
        (
            {"corner_coverage": 0.49},
            ACCEPTABLE,
            "its corners reached 49% of the picture where at least 50% is needed",
            "The board's corners reached only 49% of the picture (excellent is at least 50%): record again "
            "pointing the camera so that the board passes through every part of the picture.",
        ),
        (
            {"corner_coverage": 0.25},
            ACCEPTABLE,
            "its corners reached 25% of the picture where at least 50% is needed",
            None,
        ),
        (
            {"corner_coverage": 0.24},
            BAD,
            "its corners reached 24% of the picture where at least 50% is needed",
            None,
        ),
        ({"tilt_spread": 0.02}, EXCELLENT, None, None),
        (
            {"tilt_spread": 0.0199},
            ACCEPTABLE,
            "its views hardly differ in tilt",
            "The views of the board hardly differ in tilt (a spread of 0.020, excellent is at least 0.02): "
            "record again tilting the camera up, down and to each side between views.",
        ),
        ({"tilt_spread": 0.01}, ACCEPTABLE, "its views hardly differ in tilt", None),
        ({"tilt_spread": 0.0099}, BAD, "its views hardly differ in tilt", None),
        ({"tilt_spread": 0.0}, BAD, "its views hardly differ in tilt", None),
        ({"focal_uncertainty": 0.0049}, EXCELLENT, None, None),
        (
            {"focal_uncertainty": 0.005},
            ACCEPTABLE,
            "its focal length is pinned only to 0.5%",
            "The focal length is pinned only to 0.5% (excellent is under 0.5%): record again from nearer and "
            "further, tilting the camera between views.",
        ),
        ({"focal_uncertainty": 0.0099}, ACCEPTABLE, "its focal length is pinned only to 1.0%", None),
        ({"focal_uncertainty": 0.01}, BAD, "its focal length is pinned only to 1.0%", None),
        ({"focal_uncertainty": 0.234}, BAD, "its focal length is pinned only to 23.4%", None),
        ({"focal_uncertainty": float("nan")}, BAD, "its focal length is pinned only to nan%", None),
        (
            {"focal_uncertainty": None},
            BAD,
            "its focal length is not pinned by the views",
            "The focal length is not pinned by the views (excellent is under 0.5%): record again from nearer and "
            "further, tilting the camera between views.",
        ),
    ],
)
def test_intrinsics_whose_views_do_not_pin_the_camera_are_not_installed_however_well_they_fit(
    change, grade, clause, advice
):
    assert (INTRINSICS_VIEWS[PINHOLE], INTRINSICS_COVERAGE) == ((10, 6), (0.5, 0.25))
    assert (INTRINSICS_TILT_SPREAD, INTRINSICS_FOCAL_UNCERTAINTY) == ((0.02, 0.01), (0.005, 0.01))
    graded = grade_calibration(_pinned_intrinsics(0.2, **change), None)
    part = graded["intrinsics"]
    assert graded["overall"] == part["grade"] == grade and part["rms_px"] == 0.2
    assert part["installable"] is (grade == EXCELLENT)
    # The error is not what fell short, so it is not quoted: the reason names what did.
    reason = None if clause is None else f"{ONLY_EXCELLENT}{grade}: {clause}."
    assert part["not_installable_reason"] == reason
    assert len(graded["feedback"]) == (0 if clause is None else 1)
    if advice is not None:
        assert graded["feedback"] == [advice]
    assert json.loads(json.dumps(graded, allow_nan=True)) is not None


def test_every_shortfall_of_an_intrinsics_solve_is_named_and_advised_on_error_first():
    record = _pinned_intrinsics(
        0.7,
        num_views_used=8,
        corner_coverage=0.2,
        tilt_spread=0.004,
        focal_uncertainty=0.03,
        **CORNERS_NOT_REACHED,
    )
    graded = grade_calibration(record, None)
    assert graded["intrinsics"]["grade"] == BAD
    assert graded["intrinsics"]["not_installable_reason"] == (
        f"{ONLY_EXCELLENT}bad at 0.70 px: it rests on 8 views where at least 10 are needed; its corners reached "
        "20% of the picture where at least 50% is needed; its views hardly differ in tilt; its focal length is "
        "pinned only to 3.0%."
    )
    assert [line.split(" (")[0].split(",")[0] for line in graded["feedback"]] == [
        "Intrinsics error is 0.70 px",
        "The intrinsics rest on only 8 views of the board",
        "The board's corners reached only 20% of the picture",
        "The views of the board hardly differ in tilt",
        "The focal length is pinned only to 3.0%",
        "The lens model does not reach the picture's corners: it folds the picture back over itself short of "
        "them. If the board was not taken into each of them",
    ]
    # Each sentence is for the operator: short, and with no path in it.
    assert all(len(line) < 300 and "/" not in line for line in graded["feedback"])


NOT_REACHED = "its lens model does not reach the picture's corners"
SEEN_TO = "its corners were seen out to {} degrees where the picture's corners lie at 80"


@pytest.mark.parametrize(
    "seen, corner, grade, clause",
    [
        (79.0, 80.0, EXCELLENT, None),
        (68.0, 80.0, EXCELLENT, None),
        # Acceptable, and nothing else short: named in no refusal, because there is none.
        (67.9, 80.0, ACCEPTABLE, None),
        (60.0, 80.0, ACCEPTABLE, None),
        (59.9, 80.0, BAD, SEEN_TO.format(60)),
        (20.0, 80.0, BAD, SEEN_TO.format(20)),
        # A model whose curve turns short of its own picture's corners, or that gives its corners no direction.
        (68.0, None, BAD, NOT_REACHED),
        (None, 80.0, BAD, NOT_REACHED),
        (None, None, BAD, NOT_REACHED),
    ],
)
def test_a_fisheye_solve_is_graded_on_how_near_the_pictures_corners_its_own_corners_were_seen(
    seen, corner, grade, clause
):
    assert INTRINSICS_REACH == (0.85, 0.75)
    record = _pinned_intrinsics(model=FISHEYE, max_field_angle_deg=seen, picture_corner_angle_deg=corner)
    graded = grade_calibration(record, None)
    part = graded["intrinsics"]
    # The grade shown is the reach's own; what it refuses is only a reach that is bad.
    assert part["grade"] == grade and part["installable"] is (grade != BAD)
    assert part["field_angle_deg"] == {"seen": seen, "picture_corner": corner}
    reason = None if clause is None else f"{FISHEYE_RULE}{grade}: {clause}."
    assert part["not_installable_reason"] == reason and len(graded["feedback"]) == (0 if grade == EXCELLENT else 1)
    assert json.loads(json.dumps(graded)) == graded


def test_a_fisheye_solve_short_of_excellent_in_its_reach_alone_is_installed_and_told_what_it_is_good_for():
    record = _pinned_intrinsics(model=FISHEYE, max_field_angle_deg=65.4, picture_corner_angle_deg=80.6)
    graded = grade_calibration(record, None)
    part = graded["intrinsics"]
    assert part["grade"] == ACCEPTABLE and graded["overall"] == ACCEPTABLE
    assert part["installable"] is True and part["not_installable_reason"] is None
    assert graded["feedback"] == [
        "Corners were seen out to 65 degrees from the axis and the picture's corners lie at 81 (excellent is at "
        "least 85% of the way). These intrinsics can be installed: the lens model is trustworthy out to the 65 "
        "degrees that were seen and a guess beyond, and the Rectification tool warns when a corrected picture "
        "looks further out than that."
    ]
    # It does not send the operator to record again: the hardware may not show the board any further out.
    assert "Record again" not in graded["feedback"][0]


@pytest.mark.parametrize(
    "change, grade, reason, advised",
    [
        (
            {"num_views_used": 14},
            ACCEPTABLE,
            "acceptable: it rests on 14 views where at least 15 are needed.",
            "The intrinsics rest on only 14 views of the board",
        ),
        (
            {"focal_uncertainty": 0.03},
            BAD,
            "bad: its focal length is pinned only to 3.0%.",
            "The focal length is pinned only to 3.0%",
        ),
        (
            {"tilt_spread": 0.015},
            ACCEPTABLE,
            "acceptable: its views hardly differ in tilt.",
            "The views of the board",
        ),
        (
            {"corner_coverage": 0.4},
            ACCEPTABLE,
            "acceptable: its corners reached 40% of the picture where at least 50% is needed.",
            "The board's corners reached only 40% of the picture",
        ),
    ],
)
def test_an_acceptable_reach_beside_any_other_shortfall_is_not_installed_and_is_not_the_reason(
    change, grade, reason, advised
):
    record = _pinned_intrinsics(model=FISHEYE, max_field_angle_deg=65.4, picture_corner_angle_deg=80.6, **change)
    graded = grade_calibration(record, None)
    part = graded["intrinsics"]
    assert part["grade"] == grade and part["installable"] is False
    # The refusal names what refuses; the reach, which alone would not, is advised on beside it.
    assert part["not_installable_reason"] == f"{FISHEYE_RULE}{reason}"
    first, second = graded["feedback"]
    assert first.startswith(advised)
    assert second == (
        "Corners were seen out to 65 degrees from the axis and the picture's corners lie at 81 (excellent is at "
        "least 85% of the way): beyond what was seen the lens model is a guess. Record again taking the board "
        "into every corner of the picture, partly out of frame if need be."
    )


def test_an_acceptable_reach_beside_a_fit_that_is_not_excellent_is_not_installed():
    record = _pinned_intrinsics(0.7, model=FISHEYE, max_field_angle_deg=65.4, picture_corner_angle_deg=80.6)
    graded = grade_calibration(record, None)
    part = graded["intrinsics"]
    assert part["grade"] == ACCEPTABLE and part["installable"] is False
    assert part["not_installable_reason"] == f"{FISHEYE_RULE}acceptable at 0.70 px."
    assert [line.split(" ")[0] for line in graded["feedback"]] == ["Intrinsics", "Corners"]
    assert "can be installed" not in graded["feedback"][1] and "Record again" in graded["feedback"][1]


def test_a_position_solved_with_intrinsics_follows_whether_those_may_be_installed_whatever_their_grade():
    reach_alone = _pinned_intrinsics(model=FISHEYE, max_field_angle_deg=65.4, picture_corner_angle_deg=80.6)
    graded = grade_calibration(reach_alone, _pinned_extrinsics())
    assert graded["intrinsics"]["grade"] == ACCEPTABLE and graded["intrinsics"]["installable"] is True
    assert graded["extrinsics"]["installable"] is True and graded["extrinsics"]["with_intrinsics"] is True
    assert graded["extrinsics"]["not_installable_reason"] is None and graded["overall"] == ACCEPTABLE
    # Seen too little of the way, the intrinsics are refused and the position with them.
    too_short = {**reach_alone, "max_field_angle_deg": 50.0}
    graded = grade_calibration(too_short, _pinned_extrinsics())
    assert graded["intrinsics"]["installable"] is False and graded["extrinsics"]["installable"] is False
    assert graded["extrinsics"]["not_installable_reason"].startswith(
        "The camera's position was solved with this run's intrinsics"
    )


def test_the_advice_for_corners_seen_short_of_the_pictures_own_says_both_angles_and_what_to_do():
    short = _pinned_intrinsics(model=FISHEYE, max_field_angle_deg=56.2, picture_corner_angle_deg=80.4)
    assert grade_calibration(short, None)["feedback"] == [
        "Corners were seen out to 56 degrees from the axis and the picture's corners lie at 80 (excellent is at "
        "least 85% of the way): beyond what was seen the lens model is a guess. Record again taking the board "
        "into every corner of the picture, partly out of frame if need be."
    ]
    unreached = _pinned_intrinsics(model=FISHEYE, max_field_angle_deg=56.2, picture_corner_angle_deg=None)
    assert grade_calibration(unreached, None)["feedback"] == [
        "The lens model does not reach the picture's corners: the board was not seen far enough out to say how "
        "the lens bends there. Record again taking the board into every corner of the picture, partly out of "
        "frame if need be."
    ]


@pytest.mark.parametrize("named", [{"model": PINHOLE}, {}])
def test_under_the_pinhole_model_the_same_angles_are_said_and_change_no_grade(named):
    # Seen two thirds of the way to the picture's corners: what a fisheye solve is refused for.
    record = _pinned_intrinsics(max_field_angle_deg=28.0, picture_corner_angle_deg=42.0, **named)
    graded = grade_calibration(record, None)
    part = graded["intrinsics"]
    assert part["grade"] == EXCELLENT and part["installable"] is True and graded["feedback"] == []
    assert (
        part["field_of_view"]
        == "Corners seen out to 28 degrees from the axis; the picture's corners lie at 42 degrees."
    )
    assert grade_calibration({**record, "model": FISHEYE}, None)["intrinsics"]["grade"] == BAD
    # A model that stops short of its own picture's corners is said, and is advice only.
    unreached = grade_calibration({**record, "picture_corner_angle_deg": None}, None)
    assert unreached["intrinsics"]["grade"] == EXCELLENT and unreached["intrinsics"]["installable"] is True
    assert len(unreached["feedback"]) == 1
    assert unreached["feedback"][0].startswith("The lens model does not reach the picture's corners")


def test_the_rule_a_refusal_opens_with_is_the_rule_as_it_stands_for_the_records_lens_model():
    # A pinhole solve is not held to how far out its corners were seen, so it has no exception to be told of.
    for named in ({"model": PINHOLE}, {}):
        part = grade_calibration(_pinned_intrinsics(num_views_used=8, **named), None)["intrinsics"]
        assert part["not_installable_reason"] == (
            "Intrinsics are installed only when excellent, and this solve is acceptable: it rests on 8 views "
            "where at least 10 are needed."
        )
    # A fisheye solve is, and one that is acceptable in that alone is installed: its refusals say so.
    reach = {"max_field_angle_deg": 65.4, "picture_corner_angle_deg": 80.6}
    part = grade_calibration(_pinned_intrinsics(model=FISHEYE, num_views_used=12, **reach), None)["intrinsics"]
    assert part["grade"] == ACCEPTABLE and part["installable"] is False
    assert part["not_installable_reason"] == (
        "Intrinsics are installed only when excellent, or acceptable in nothing but how far out the corners "
        "were seen, and this solve is acceptable: it rests on 12 views where at least 15 are needed."
    )
    assert grade_calibration(_pinned_intrinsics(model=FISHEYE, **reach), None)["intrinsics"]["installable"] is True


#: A fisheye solve of a picture whose corners look 90 degrees or more off the lens's axis: the model gives them
#: no direction, and its curve rises all the way to the 90 degrees it can describe.
PAST_THE_MODEL = {"model": FISHEYE, "picture_corner_angle_deg": None, "field_limit_deg": 90.0}
PAST_LINE = (
    "Corners seen out to {} degrees from the axis; the picture's corners lie beyond the 90 degrees this lens "
    "model reaches."
)


@pytest.mark.parametrize(
    "seen, grade, installable",
    [
        (89.7, EXCELLENT, True),
        (76.5, EXCELLENT, True),
        (76.4, ACCEPTABLE, True),
        (67.5, ACCEPTABLE, True),
        (67.4, BAD, False),
        (30.0, BAD, False),
    ],
)
def test_a_fisheye_picture_whose_corners_lie_past_the_model_is_judged_against_the_ninety_degrees_it_describes(
    seen, grade, installable
):
    graded = grade_calibration(_pinned_intrinsics(max_field_angle_deg=seen, **PAST_THE_MODEL), None)
    part = graded["intrinsics"]
    assert part["grade"] == grade and part["installable"] is installable
    # The line says which it is: these corners are beyond any solve, not short of this one.
    assert part["field_of_view"] == PAST_LINE.format(round(seen))
    assert part["field_angle_deg"] == {"seen": seen, "picture_corner": None}
    assert len(graded["feedback"]) == (0 if grade == EXCELLENT else 1)
    if grade == BAD:
        assert part["not_installable_reason"] == (
            f"{FISHEYE_RULE}bad: its corners were seen out to {seen:.0f} degrees where the lens model reaches 90."
        )


def test_the_advice_for_a_picture_past_the_model_names_what_the_model_reaches_and_never_its_corners_angle():
    alone = grade_calibration(_pinned_intrinsics(max_field_angle_deg=70.2, **PAST_THE_MODEL), None)
    assert alone["feedback"] == [
        "Corners were seen out to 70 degrees from the axis and this lens model reaches 90, short of the picture's "
        "corners (excellent is at least 85% of the way). These intrinsics can be installed: the lens model is "
        "trustworthy out to the 70 degrees that were seen and a guess beyond, and the Rectification tool warns "
        "when a corrected picture looks further out than that."
    ]
    short = grade_calibration(_pinned_intrinsics(max_field_angle_deg=52.0, **PAST_THE_MODEL), None)
    assert short["feedback"] == [
        "Corners were seen out to 52 degrees from the axis and this lens model reaches 90, short of the picture's "
        "corners (excellent is at least 85% of the way): beyond what was seen the lens model is a guess. Record "
        "again taking the board into every corner of the picture, partly out of frame if need be."
    ]
    # Beside another shortfall an acceptable reach is advised on and refuses nothing, as for any picture.
    record = _pinned_intrinsics(max_field_angle_deg=70.2, num_views_used=12, **PAST_THE_MODEL)
    part = grade_calibration(record, None)["intrinsics"]
    assert part["not_installable_reason"] == (
        f"{FISHEYE_RULE}acceptable: it rests on 12 views where at least 15 are needed."
    )


@pytest.mark.parametrize("limit", [{"field_limit_deg": 71.3}, {"field_limit_deg": 89.9}, {}])
def test_a_fisheye_model_whose_curve_turns_short_of_the_pictures_corners_is_refused_as_before(limit):
    record = _pinned_intrinsics(model=FISHEYE, max_field_angle_deg=68.0, picture_corner_angle_deg=None, **limit)
    graded = grade_calibration(record, None)
    part = graded["intrinsics"]
    assert part["grade"] == BAD and part["installable"] is False
    assert part["not_installable_reason"] == f"{FISHEYE_RULE}bad: {NOT_REACHED}."
    assert part["field_of_view"] == field_of_view_line(68.0, None)
    assert graded["feedback"] == [
        "The lens model does not reach the picture's corners: the board was not seen far enough out to say how "
        "the lens bends there. Record again taking the board into every corner of the picture, partly out of "
        "frame if need be."
    ]


def test_a_solve_that_gives_its_own_corners_no_direction_is_not_taken_for_a_picture_past_the_model():
    record = _pinned_intrinsics(max_field_angle_deg=None, **PAST_THE_MODEL)
    part = grade_calibration(record, None)["intrinsics"]
    assert part["grade"] == BAD and part["field_of_view"] == "Field of view: not assessed."
    assert part["not_installable_reason"] == f"{FISHEYE_RULE}bad: {NOT_REACHED}."


@pytest.mark.parametrize(
    "limit, turns",
    [
        ({"field_limit_deg": 57.1}, "past 57 degrees from the axis it folds the picture back over itself"),
        # A record from before the limit was kept, and one whose limit and corners do not go together.
        ({}, "it folds the picture back over itself short of them"),
        ({"field_limit_deg": 90.0}, "it folds the picture back over itself short of them"),
    ],
)
def test_a_pinhole_model_that_stops_short_of_the_pictures_corners_is_told_both_things_that_cause_it(limit, turns):
    record = _pinned_intrinsics(max_field_angle_deg=53.4, picture_corner_angle_deg=None, **limit)
    graded = grade_calibration(record, None)
    part = graded["intrinsics"]
    # Said, and no grade lost for it: the pinhole model is not held to how far out it was seen.
    assert part["grade"] == EXCELLENT and part["installable"] is True
    assert part["field_of_view"] == field_of_view_line(53.4, None)
    assert graded["feedback"] == [
        f"The lens model does not reach the picture's corners: {turns}. If the board was not taken into each of "
        "them, record again taking it there. If it was, this lens is too wide for the pinhole model: solve it "
        "under the fisheye model."
    ]
    assert len(graded["feedback"][0]) < 300


@pytest.mark.parametrize(
    "views, grade",
    [(30, EXCELLENT), (15, EXCELLENT), (14, ACCEPTABLE), (10, ACCEPTABLE), (9, BAD), (8, BAD)],
)
def test_a_fisheye_solve_needs_fifteen_views_to_be_installed_where_a_pinhole_one_needs_ten(views, grade):
    assert INTRINSICS_VIEWS == {PINHOLE: (10, 6), FISHEYE: (15, 10)}
    graded = grade_calibration(_pinned_intrinsics(model=FISHEYE, num_views_used=views), None)
    part = graded["intrinsics"]
    assert part["grade"] == grade and part["installable"] is (grade == EXCELLENT)
    if grade != EXCELLENT:
        assert part["not_installable_reason"] == (
            f"{FISHEYE_RULE}{grade}: it rests on {views} views where at least 15 are needed."
        )
        assert graded["feedback"] == [
            f"The intrinsics rest on only {views} views of the board (excellent is at least 15): record for "
            "longer, keeping the board in view."
        ]
    # The same count under the pinhole model, named or not, is held to that model's limits.
    for named in ({"model": PINHOLE}, {}):
        pinhole = grade_calibration(_pinned_intrinsics(num_views_used=views, **named), None)["intrinsics"]
        assert pinhole["grade"] == (EXCELLENT if views >= 10 else ACCEPTABLE)


def test_a_record_that_carries_no_evidence_is_graded_on_its_residuals_alone():
    # The same residuals, with and without what the solve says about its views.
    thin = {"num_views_used": 4, "corner_coverage": 0.1, "tilt_spread": 0.0, "focal_uncertainty": None}
    assert grade_calibration(_intrinsics(0.2, **thin), None)["intrinsics"]["grade"] == BAD
    assert grade_calibration(_intrinsics(0.2), None)["intrinsics"]["installable"] is True
    loose = {
        "position_uncertainty_m": None,
        "head_turn_spread_deg": [12.0, 0.2, 0.1],
        "n_views": 3,
        "num_views_outlier_removed": 2,
    }
    assert grade_calibration(None, _extrinsics(0.002, 0.4, **loose))["extrinsics"]["grade"] == BAD
    assert grade_calibration(None, _extrinsics(0.002, 0.4))["extrinsics"]["installable"] is True


PINNED_TO = "the camera's position is pinned only to about {:.1f} mm where the limit is 10 mm"


@pytest.mark.parametrize(
    "spread_m, uncertainty_m, grade, refused_for, lines",
    [
        (0.002, 0.0049, EXCELLENT, None, []),
        (0.002, 0.005, ACCEPTABLE, None, ["The camera's position is pinned only to about 5.0 mm"]),
        (0.002, 0.0099, ACCEPTABLE, None, ["The camera's position is pinned only to about 9.9 mm"]),
        (0.002, 0.010, BAD, PINNED_TO.format(10.0), ["The camera's position is pinned only to about 10.0 mm"]),
        (0.002, 0.094, BAD, PINNED_TO.format(94.0), ["The camera's position is pinned only to about 94.0 mm"]),
        (0.002, float("nan"), BAD, PINNED_TO.format(float("nan")), ["The camera's position is pinned only to"]),
        (
            0.002,
            None,
            BAD,
            "the camera's position is not pinned along one direction",
            ["The camera's position is not pinned along one direction"],
        ),
        # Where the uncertainty grades no worse than the wander, the wander's own line says it all.
        (0.007, 0.008, ACCEPTABLE, None, ["The board wanders 7.0 mm"]),
        (0.012, 0.013, BAD, WANDERS.format(12.0), ["The board wanders 12.0 mm"]),
        # Where it grades worse, the turning is what fell short: it is advised on, and it is the reason.
        (
            0.007,
            0.012,
            BAD,
            PINNED_TO.format(12.0),
            ["The board wanders 7.0 mm", "The camera's position is pinned only to about 12.0 mm"],
        ),
    ],
)
def test_a_position_its_views_do_not_pin_is_graded_down_however_still_the_board_stands(
    spread_m, uncertainty_m, grade, refused_for, lines
):
    assert EXTRINSICS_UNCERTAINTY_M == (0.005, 0.010)
    graded = grade_calibration(None, _pinned_extrinsics(spread_m, position_uncertainty_m=uncertainty_m))
    part = graded["extrinsics"]
    assert graded["overall"] == part["grade"] == grade and part["installable"] is (grade != BAD)
    reason = None if refused_for is None else f"Extrinsics graded bad are not installed: {refused_for}."
    assert part["not_installable_reason"] == reason
    assert len(graded["feedback"]) == len(lines)
    assert all(line.startswith(start) for line, start in zip(graded["feedback"], lines))


def test_the_advice_for_a_loosely_pinned_position_says_how_the_head_turned_and_what_was_missing():
    # Turned mostly one way: the turns about the other axes are what is missing.
    one_way = _pinned_extrinsics(position_uncertainty_m=0.0074, head_turn_spread_deg=[11.2, 3.1, 1.0])
    assert grade_calibration(None, one_way)["feedback"] == [
        "The camera's position is pinned only to about 7.4 mm (excellent is under 5 mm): over the views used "
        "your head turned 11 degrees about one axis and 3 about the next. Record again, nodding and tilting "
        "your head as well as turning it."
    ]
    # Turned evenly, and too little: more of the same is what is missing.
    little = _pinned_extrinsics(position_uncertainty_m=0.0074, head_turn_spread_deg=[3.4, 2.9, 2.0])
    assert grade_calibration(None, little)["feedback"] == [
        "The camera's position is pinned only to about 7.4 mm (excellent is under 5 mm): over the views used "
        "your head turned 3 degrees about one axis and 3 about the next. Record again, turning your head "
        "further in every direction."
    ]
    loose = _pinned_extrinsics(position_uncertainty_m=None, head_turn_spread_deg=[12.0, 0.0, 0.0])
    (line,) = grade_calibration(None, loose)["feedback"]
    assert line.startswith("The camera's position is not pinned along one direction (excellent is under 5 mm): ")
    assert line.endswith("Record again, nodding and tilting your head as well as turning it.")


@pytest.mark.parametrize(
    "views, grade, advised",
    [(15, EXCELLENT, False), (14, ACCEPTABLE, True), (8, ACCEPTABLE, True), (7, BAD, True), (3, BAD, True)],
)
def test_a_position_resting_on_few_views_is_never_excellent_and_under_eight_is_not_installed(
    views, grade, advised
):
    assert EXTRINSICS_VIEWS == (15, 8)
    graded = grade_calibration(None, _pinned_extrinsics(n_views=views))
    part = graded["extrinsics"]
    assert part["grade"] == grade and part["installable"] is (grade != BAD)
    assert part["not_installable_reason"] == (
        f"Extrinsics graded bad are not installed: it rests on {views} views of the board where at least 8 are "
        "needed."
        if grade == BAD
        else None
    )
    assert graded["feedback"] == (
        [
            f"The position rests on only {views} views of the board (excellent is at least 15): record again "
            "keeping the board in view for the whole take."
        ]
        if advised
        else []
    )


def test_many_dropped_views_are_said_and_cost_the_excellent_grade_without_refusing_the_install():
    assert EXTRINSICS_DROPPED_SHARE == 0.25
    # A quarter of forty posed views dropped is still within the limit; one more is over it.
    assert (
        grade_calibration(None, _pinned_extrinsics(num_views_outlier_removed=10))["extrinsics"]["grade"]
        == EXCELLENT
    )
    graded = grade_calibration(None, _pinned_extrinsics(num_views_outlier_removed=11))
    part = graded["extrinsics"]
    assert part["grade"] == ACCEPTABLE and part["installable"] is True and part["not_installable_reason"] is None
    assert graded["feedback"] == [
        "11 of 41 views of the board disagreed with the rest about where it stands and were left out: check "
        "that the board stood still and the headset stayed tracked throughout."
    ]
    # Drops are never the reason for a refusal: what else fell short is.
    few = grade_calibration(None, _pinned_extrinsics(n_views=5, num_views_outlier_removed=4))["extrinsics"]
    assert few["not_installable_reason"] == (
        "Extrinsics graded bad are not installed: it rests on 5 views of the board where at least 8 are needed."
    )


def _search(at_range_end, best_s=0.2):
    return {"best_s": best_s, "adopted": True, "at_range_end": at_range_end}


def test_a_camera_lag_found_at_the_end_of_the_range_searched_draws_a_warning_and_changes_no_grade():
    graded = grade_calibration(None, _pinned_extrinsics(camera_latency_search=_search(True)))
    # Not "at the end": the lag taken can lie a step or two inside the range with its end no worse.
    assert graded["feedback"] == [
        "The camera lag found, 200 ms, lies at or next to the end of the range searched, so the true lag may be "
        "beyond it: solve the take again from the command line with a wider --latency-search-ms."
    ]
    assert graded["extrinsics"]["grade"] == EXCELLENT and graded["extrinsics"]["installable"] is True
    early = grade_calibration(None, _extrinsics(0.002, 0.4, camera_latency_search=_search(True, best_s=-0.05)))
    assert early["feedback"][0].startswith(
        "The camera lag found, -50 ms, lies at or next to the end of the range searched"
    )
    # A lag inside the range, a run that searched nothing, and a search that does not say, draw none.
    for search in (_search(False), None, {"best_s": 0.2, "adopted": True}):
        assert grade_calibration(None, _pinned_extrinsics(camera_latency_search=search))["feedback"] == []


def test_a_position_solved_after_the_headset_lost_its_position_says_so_and_changes_no_grade():
    why = (
        "Stand about a meter from the board with part of the room in the headset's view: close up, with the board "
        "filling its view, the headset loses its position."
    )
    # Lost and found again where it was: what was recorded meanwhile is all that the loss cost.
    lost = {"lost": 2, "first_lost_s": 12.4, "tracked_s": 58.0, "sound_s": 49.3, "lost_s": 8.7, "stretches": 1}
    graded = grade_calibration(None, _pinned_extrinsics(head_tracking=lost))
    assert graded["feedback"] == [
        "Head tracking lost its position during the take, first 12 s in, for 9 s in all: what was recorded "
        f"meanwhile was left out, and the camera's position was solved from the other 49 s. {why}"
    ]
    # What was solved from sound tracking is judged as any other solve is.
    assert graded["extrinsics"]["grade"] == EXCELLENT and graded["extrinsics"]["installable"] is True
    # Found again in another place, the take is split, and the longest stretch is what was solved from.
    split = {**lost, "sound_s": 31.6, "stretches": 3}
    assert grade_calibration(None, _pinned_extrinsics(head_tracking=split))["feedback"] == [
        "Head tracking lost its position during the take, first 12 s in, and found it again somewhere else: the "
        f"camera's position was solved from the longest stretch of sound tracking, 32 s. {why}"
    ]
    # Said after what the solve itself fell short in, and after a lag at the end of its range.
    both = grade_calibration(None, _pinned_extrinsics(head_tracking=lost, camera_latency_search=_search(True)))
    assert [line.split(",")[0] for line in both["feedback"]] == [
        "The camera lag found",
        "Head tracking lost its position during the take",
    ]
    # Tracking that held, a record that does not say, and one that says nothing of it, draw none.
    kept = {"lost": 0, "first_lost_s": None, "tracked_s": 58.0, "sound_s": 58.0, "lost_s": 0.0, "stretches": 1}
    for record in (_pinned_extrinsics(head_tracking=kept), _pinned_extrinsics(head_tracking=None)):
        assert grade_calibration(None, record)["feedback"] == []
    assert (
        "head_tracking" not in _pinned_extrinsics()
        and grade_calibration(None, _pinned_extrinsics())["feedback"] == []
    )


# --- solves that fit well and are wrong -------------------------------------------------------------------------

#: The head, forward-left-up in the world, when the camera faces the board squarely from 0.6 m.
_FACING = T_WORLD_BOARD @ invert_pose(board_pose(0, 0, 0, (0.0, 0.0, 0.6))) @ invert_pose(T_HEADSET_CAMERA)


def _tracked(pose, rng):
    """A head pose as a tracker stores it: a millimeter and a tenth of a degree off, per axis."""
    jitter = homogeneous(
        Rotation.from_rotvec(np.radians(rng.normal(0.0, 0.1, 3))).as_matrix(), rng.normal(0.0, 0.001, 3)
    )
    return pose @ jitter


def _position_take(turns_deg, moves_m, seed):
    """Noisy views and tracked head poses for a head turned (about up, left, forward) and moved while it
    looks at the board."""
    rng = np.random.default_rng(seed)
    views, heads = [], []
    for i, (turn, move) in enumerate(zip(turns_deg, moves_m)):
        head = _FACING @ homogeneous(Rotation.from_euler("ZYX", turn, degrees=True).as_matrix(), move)
        views.append(exact_view(i, invert_pose(head @ T_HEADSET_CAMERA) @ T_WORLD_BOARD, noise_px=0.2, seed=seed))
        heads.append(_tracked(head, rng) @ invert_pose(T_OPENXR_FROM_FLU))
    return views, np.stack(heads)


def _position_error_mm(record):
    return 1000 * float(np.linalg.norm(np.asarray(record["T_headset_camera"])[:3, 3] - T_HEADSET_CAMERA[:3, 3]))


def _grade_position(views, heads):
    record = solve_with_head_direction_check(views, heads, PINHOLE_CAMERA, SPEC)
    return record, grade_calibration(None, record)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_well_moved_take_of_thirty_views_grades_excellent_and_is_right(seed):
    rng = np.random.default_rng(100 + seed)
    turns = np.column_stack([rng.uniform(-20, 20, 30), rng.uniform(-15, 15, 30), rng.uniform(-15, 15, 30)])
    record, graded = _grade_position(*_position_take(turns, rng.uniform(-0.1, 0.1, (30, 3)), seed))
    assert graded["extrinsics"]["grade"] == EXCELLENT and graded["feedback"] == []
    assert _position_error_mm(record) < 8.0 and record["position_uncertainty_m"] < 0.005


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_head_turned_side_to_side_with_a_slight_nod_solves_to_a_still_board_and_is_not_installed(seed):
    # Walking about in front of the board and turning to look at it, the nod and tilt within two degrees.
    rng = np.random.default_rng(200 + seed)
    turns = np.column_stack([rng.uniform(-20, 20, 30), rng.uniform(-2, 2, 30), rng.uniform(-2, 2, 30)])
    moves = np.column_stack([rng.uniform(-0.15, 0.15, 30), rng.uniform(-0.2, 0.2, 30), np.zeros(30)])
    record, graded = _grade_position(*_position_take(turns, moves, seed))
    part = graded["extrinsics"]
    # The residuals alone call it excellent: the board stands as still as in a sound take.
    assert grade_extrinsics(part["board_position_spread_m"], part["mean_pnp_reproj_rms_px"]) == EXCELLENT
    assert part["grade"] == BAD and part["installable"] is False
    assert part["not_installable_reason"].startswith(
        "Extrinsics graded bad are not installed: the camera's position is pinned only to about "
    )
    (line,) = graded["feedback"]
    assert line.endswith("Record again, nodding and tilting your head as well as turning it.")
    assert record["head_turn_spread_deg"][0] > 9 and record["head_turn_spread_deg"][1] < 1.6


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_head_turned_three_degrees_while_walking_about_is_refused_or_not_installed(seed):
    rng = np.random.default_rng(300 + seed)
    try:
        _, graded = _grade_position(
            *_position_take(rng.uniform(-3, 3, (30, 3)), rng.uniform(-0.18, 0.18, (30, 3)), seed)
        )
    except CalibrationError as refused:
        assert str(refused).startswith("The headset hardly turned while the board was in view")
    else:
        assert graded["extrinsics"]["installable"] is False and graded["extrinsics"]["grade"] == BAD


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_three_views_of_a_well_moved_head_fit_almost_anything_and_are_not_installed(seed):
    rng = np.random.default_rng(400 + seed)
    turns = np.column_stack([rng.uniform(-20, 20, 3), rng.uniform(-15, 15, 3), rng.uniform(-15, 15, 3)])
    _, graded = _grade_position(*_position_take(turns, rng.uniform(-0.1, 0.1, (3, 3)), seed))
    part = graded["extrinsics"]
    assert part["grade"] == BAD and part["installable"] is False
    assert "it rests on 3 views of the board where at least 8 are needed" in part["not_installable_reason"]


def _noisy(poses, seed, **options):
    return [exact_view(i, pose, noise_px=0.2, seed=seed, **options) for i, pose in enumerate(poses)]


def _grade_camera(views):
    record = solve_intrinsics(views, SIZE, SPEC)
    return record, grade_calibration(record, None)


def _focal_error(record):
    return abs(record["K"][0][0] - K_TRUE[0, 0]) / K_TRUE[0, 0]


@pytest.mark.parametrize("count", [12, 30])
def test_a_sweep_that_tilts_the_board_every_way_grades_excellent_and_is_right(count):
    record, graded = _grade_camera(_noisy(solver_poses(count), seed=5))
    assert graded["intrinsics"]["grade"] == EXCELLENT and graded["intrinsics"]["installable"] is True
    assert graded["feedback"] == [] and _focal_error(record) < 0.01


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_board_slid_about_facing_the_camera_fits_to_a_fraction_of_a_pixel_and_is_not_installed(seed):
    rng = np.random.default_rng(500 + seed)
    poses = [
        board_pose(
            *rng.uniform(-2, 2, 2),
            rng.uniform(-10, 10),
            (rng.uniform(-0.45, 0.45) * z, rng.uniform(-0.3, 0.3) * z, z),
        )
        for z in rng.uniform(0.45, 0.9, 30)
    ]
    record, graded = _grade_camera(_noisy(poses, seed))
    part = graded["intrinsics"]
    assert part["rms_px"] < 0.5 and grade_intrinsics(part["rms_px"]) == EXCELLENT
    assert part["grade"] == BAD and part["installable"] is False
    assert "its views hardly differ in tilt" in part["not_installable_reason"]
    assert "its focal length is pinned only to" in part["not_installable_reason"]
    assert record["corner_coverage"] > 0.8


@pytest.mark.parametrize("tilted", [(0, 0, 0), (8, -6, 3), (25, -20, 5)])
def test_copies_of_one_view_fit_well_and_are_not_installed(tilted):
    record, graded = _grade_camera(_noisy([board_pose(*tilted, (0.02, 0.01, 0.6))] * 30, seed=7))
    part = graded["intrinsics"]
    assert part["rms_px"] < 0.5 and part["grade"] == BAD and part["installable"] is False
    assert "its views hardly differ in tilt" in part["not_installable_reason"] and record["tilt_spread"] < 0.002


def test_views_that_each_show_four_corners_fit_best_of_all_and_are_not_installed():
    rng = np.random.default_rng(8)
    poses = [
        board_pose(
            *rng.uniform(-30, 30, 2),
            rng.uniform(-10, 10),
            (rng.uniform(-0.3, 0.3) * z, rng.uniform(-0.2, 0.2) * z, z),
        )
        for z in rng.uniform(0.45, 0.9, 30)
    ]
    corners = [
        [r * 7 + c, r * 7 + c + 1, (r + 1) * 7 + c, (r + 1) * 7 + c + 1] for r, c in rng.integers(0, 4, (30, 2))
    ]
    views = [
        exact_view(i, pose, noise_px=0.2, seed=8, ids=ids) for i, (pose, ids) in enumerate(zip(poses, corners))
    ]
    record, graded = _grade_camera(views)
    part = graded["intrinsics"]
    assert part["rms_px"] < 0.25 and part["grade"] == BAD and part["installable"] is False
    assert (
        record["focal_uncertainty"] > 0.02
        and "its focal length is pinned only to" in part["not_installable_reason"]
    )


def test_a_well_tilted_board_kept_in_the_middle_of_the_picture_is_not_installed():
    rng = np.random.default_rng(9)
    poses = [
        board_pose(
            *rng.uniform(-30, 30, 2),
            rng.uniform(-20, 20),
            (rng.uniform(-0.03, 0.03) * z, rng.uniform(-0.03, 0.03) * z, z),
        )
        for z in rng.uniform(1.1, 1.5, 30)
    ]
    record, graded = _grade_camera(_noisy(poses, seed=9))
    part = graded["intrinsics"]
    assert part["rms_px"] < 0.5 and part["installable"] is False and record["corner_coverage"] < 0.25
    assert "of the picture where at least 50% is needed" in part["not_installable_reason"]


@pytest.mark.parametrize("count", [4, 5, 6])
def test_a_handful_of_views_is_not_installed_however_well_tilted(count):
    rng = np.random.default_rng(10 + count)
    poses = [
        board_pose(
            *rng.uniform(-30, 30, 2),
            rng.uniform(-10, 10),
            (rng.uniform(-0.2, 0.2) * z, rng.uniform(-0.15, 0.15) * z, z),
        )
        for z in rng.uniform(0.5, 0.9, count)
    ]
    _, graded = _grade_camera(_noisy(poses, seed=count))
    part = graded["intrinsics"]
    assert part["rms_px"] < 0.5 and part["installable"] is False
    assert f"it rests on {count} views where at least 10 are needed" in part["not_installable_reason"]


def test_head_poses_from_the_shared_sweep_grade_as_the_views_they_come_with():
    # The solver tests' own take: fourteen views, so sound and yet short of the count excellent asks for.
    poses = solver_poses()
    views = _noisy(poses, seed=4)
    rng = np.random.default_rng(4)
    heads = np.stack([_tracked(head_pose_for(pose), rng) for pose in poses])
    record, graded = _grade_position(views, heads)
    assert graded["extrinsics"]["grade"] == ACCEPTABLE and graded["extrinsics"]["installable"] is True
    assert [line.split(" (")[0] for line in graded["feedback"]] == [
        "The position rests on only 14 views of the board"
    ]
    assert _position_error_mm(record) < 8.0


# --- fisheye solves ----------------------------------------------------------------------------------------------


def _grade_fisheye(views):
    record = solve_intrinsics(views, SIZE, SPEC, model=FISHEYE)
    return record, grade_calibration(record, None)


def _fisheye_take(count=30, reach=1.0, seed=1):
    poses = fisheye_solver_poses(count, reach)
    return [fisheye_view(i, pose, noise_px=0.2, seed=seed) for i, pose in enumerate(poses)]


def _off_at_the_pictures_corners_px(record):
    """How far the solved fisheye model puts what the true lens shows at the picture's corners from them."""
    corners = np.array([[0.0, 0.0], [SIZE[0] - 1.0, 0.0], [0.0, SIZE[1] - 1.0], [SIZE[0] - 1.0, SIZE[1] - 1.0]])
    solved = intrinsics_from_record(record, "intrinsics.json")
    return np.linalg.norm(project(fisheye_rays(corners), solved) - corners, axis=1)


@pytest.mark.parametrize("seed", [1, 2])
def test_a_fisheye_sweep_that_reaches_the_rim_and_tilts_every_way_grades_excellent_and_is_right(seed):
    record, graded = _grade_fisheye(_fisheye_take(seed=seed))
    part = graded["intrinsics"]
    assert part["grade"] == EXCELLENT and part["installable"] is True and graded["feedback"] == []
    assert abs(record["K"][0][0] - FISHEYE_K[0, 0]) < 0.005 * FISHEYE_K[0, 0] and record["model"] == "fisheye"
    assert _off_at_the_pictures_corners_px(record).max() < 2.0
    assert (
        part["field_of_view"]
        == "Corners seen out to 76 degrees from the axis; the picture's corners lie at 80 degrees."
    )
    assert part["field_angle_deg"] == {
        "seen": record["max_field_angle_deg"],
        "picture_corner": record["picture_corner_angle_deg"],
    }


def test_fourteen_views_of_a_sound_fisheye_sweep_are_one_short_of_what_is_installed():
    _, graded = _grade_fisheye(_fisheye_take(count=14))
    part = graded["intrinsics"]
    assert part["grade"] == ACCEPTABLE and part["installable"] is False
    assert (
        part["not_installable_reason"]
        == f"{FISHEYE_RULE}acceptable: it rests on 14 views where at least 15 are needed."
    )
    # Solved as a pinhole camera, fourteen views would be enough: the limit is the lens model's.
    assert (
        grade_calibration({**solve_intrinsics(_pinhole_take(), SIZE, SPEC)}, None)["intrinsics"]["grade"]
        == EXCELLENT
    )


def _pinhole_take():
    return [exact_view(i, pose, noise_px=0.2, seed=4) for i, pose in enumerate(solver_poses())]


@pytest.mark.parametrize("seed", [1, 2])
def test_a_fisheye_sweep_that_stops_a_fifth_short_of_the_pictures_corners_is_acceptable_and_installed(seed):
    record, graded = _grade_fisheye(_fisheye_take(reach=0.55, seed=seed))
    part = graded["intrinsics"]
    # Seen to 65 degrees of 80: nothing else is short, and where it was seen the model is right.
    assert 0.75 <= record["max_field_angle_deg"] / record["picture_corner_angle_deg"] < 0.85
    assert abs(record["K"][0][0] - FISHEYE_K[0, 0]) < 0.005 * FISHEYE_K[0, 0]
    assert part["grade"] == ACCEPTABLE and part["installable"] is True and part["not_installable_reason"] is None
    (line,) = graded["feedback"]
    assert line.startswith("Corners were seen out to 65 degrees from the axis and the picture's corners lie at ")
    assert "These intrinsics can be installed: the lens model is trustworthy out to the 65 degrees" in line
    assert line.endswith("the Rectification tool warns when a corrected picture looks further out than that.")


@pytest.mark.parametrize("seed", [1, 2])
def test_a_fisheye_board_kept_short_of_the_rim_passes_every_other_limit_and_is_wrong_at_the_pictures_corners(seed):
    record, graded = _grade_fisheye(_fisheye_take(reach=0.25, seed=seed))
    part = graded["intrinsics"]
    # The fit, the focal length, the tilt, the uncertainty and the share of the picture reached are all those
    # of a sound take...
    assert part["rms_px"] < 0.5 and abs(record["K"][0][0] - FISHEYE_K[0, 0]) < 0.005 * FISHEYE_K[0, 0]
    assert record["corner_coverage"] >= 0.6 and record["tilt_spread"] > 0.1 and record["focal_uncertainty"] < 0.002
    # ...and the lens model, a guess beyond 56 degrees, is pixels off where the picture ends.
    assert _off_at_the_pictures_corners_px(record).max() > 5.0
    assert part["grade"] == BAD and part["installable"] is False
    assert part["not_installable_reason"].startswith(
        f"{FISHEYE_RULE}bad: its corners were seen out to 56 degrees where the picture's corners lie at "
    )
    (line,) = graded["feedback"]
    assert (
        line.startswith("Corners were seen out to 56 degrees from the axis")
        and "every corner of the picture" in line
    )


#: The same fisheye lens with a shorter focal length, 150 degrees across the picture: its corners look 92
#: degrees off the axis, past anything a fisheye model describes. And the 130-degree lens with its axis well
#: off the picture's middle, which puts one corner there.
WIDER_K = np.array([[232.0, 0.0, 322.0], [0.0, 230.0, 238.0], [0.0, 0.0, 1.0]])
OFF_CENTRE_K = np.array([[282.0, 0.0, 386.0], [0.0, 280.0, 276.0], [0.0, 0.0, 1.0]])


def _take_through(K, reach=1.0, seed=1):
    poses = fisheye_solver_poses(30, reach)
    return [fisheye_view(i, pose, K=K, noise_px=0.3, seed=seed) for i, pose in enumerate(poses)]


def _off_at_the_edge_of_the_model_px(record, K):
    """How far the solved model puts what the true lens shows 88 degrees off its axis, where that circle
    crosses the picture, from where it is."""
    around = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    rise = np.radians(88.0)
    circle = np.column_stack(
        [np.sin(rise) * np.cos(around), np.sin(rise) * np.sin(around), np.full(len(around), np.cos(rise))]
    )
    truth = fisheye_project(circle, K)
    inside = (truth[:, 0] >= 0) & (truth[:, 0] <= SIZE[0] - 1) & (truth[:, 1] >= 0) & (truth[:, 1] <= SIZE[1] - 1)
    solved = intrinsics_from_record(record, "intrinsics.json")
    return np.linalg.norm(project(circle[inside], solved) - truth[inside], axis=1)


@pytest.mark.parametrize("K", [WIDER_K, OFF_CENTRE_K])
@pytest.mark.parametrize("seed", [1, 2])
def test_a_sound_solve_of_a_fisheye_whose_picture_goes_past_ninety_degrees_is_excellent_and_installed(K, seed):
    true_corners = fisheye_rays([[0.0, 0.0], [SIZE[0] - 1.0, 0.0], [0.0, SIZE[1] - 1.0]], K)
    assert np.isnan(true_corners[0]).all()
    record, graded = _grade_fisheye(_take_through(K, seed=seed))
    part = graded["intrinsics"]
    # The model gives the picture's corners no direction, and not for want of a sound solve.
    assert record["picture_corner_angle_deg"] is None and record["field_limit_deg"] == 90.0
    assert np.abs(np.asarray(record["K"]) - K).max() < 1.0 and record["rms_calibrate_camera"] < 0.5
    assert _off_at_the_edge_of_the_model_px(record, K).max() < 2.0
    assert part["grade"] == EXCELLENT and part["installable"] is True and graded["feedback"] == []
    assert part["field_of_view"] == (
        "Corners seen out to 80 degrees from the axis; the picture's corners lie beyond the 90 degrees this lens "
        "model reaches."
    )


def test_such_a_picture_seen_four_fifths_of_the_way_to_ninety_degrees_is_installed_and_told_how_far_to_trust_it():
    record, graded = _grade_fisheye(_take_through(WIDER_K, reach=0.7))
    part = graded["intrinsics"]
    assert record["picture_corner_angle_deg"] is None and 0.75 <= record["max_field_angle_deg"] / 90.0 < 0.85
    # Where the board was not seen the model is pixels off, which is why the grade stops at acceptable.
    assert _off_at_the_edge_of_the_model_px(record, WIDER_K).max() > 5.0
    assert part["grade"] == ACCEPTABLE and part["installable"] is True
    (line,) = graded["feedback"]
    assert line.startswith(
        "Corners were seen out to 71 degrees from the axis and this lens model reaches 90, short of the picture's "
        "corners (excellent is at least 85% of the way). These intrinsics can be installed: the lens model is "
        "trustworthy out to the 71 degrees that were seen"
    )


def test_such_a_picture_seen_under_three_quarters_of_the_way_to_ninety_degrees_is_refused():
    record, graded = _grade_fisheye(_take_through(WIDER_K, reach=0.5))
    part = graded["intrinsics"]
    assert record["picture_corner_angle_deg"] is None and record["field_limit_deg"] == 90.0
    assert _off_at_the_edge_of_the_model_px(record, WIDER_K).max() > 20.0
    assert part["grade"] == BAD and part["installable"] is False
    assert part["not_installable_reason"] == (
        f"{FISHEYE_RULE}bad: its corners were seen out to 65 degrees where the lens model reaches 90."
    )
