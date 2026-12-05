# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Grading a solved calibration for the operator: how good it is, whether it may be installed, what to redo.

A solve is graded on two kinds of number, and its grade is the worst of them. Its residuals say how well it
fits the views it used, and they get smaller, not larger, as those views get fewer or more alike. Its
evidence says whether the views pin the answer: how many there are, how much they differ, and the
uncertainty that follows. The evidence is read from the keys the solvers store beside the solve; a record
without them is graded on its residuals alone.

Everything returned is plain JSON data, because it is shown in a browser.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .extrinsics import board_position_spread_m
from .files import FISHEYE, PINHOLE

EXCELLENT = "excellent"
ACCEPTABLE = "acceptable"
BAD = "bad"
_RANK = {EXCELLENT: 0, ACCEPTABLE: 1, BAD: 2}

#: Each limit pair is (excellent, acceptable): a number that should be small must be under its limit, one
#: that should be large at or over it.
INTRINSICS_RMS_PX = (0.5, 1.0)
EXTRINSICS_SPREAD_M = (0.005, 0.010)
EXTRINSICS_PNP_RMS_PX = (1.0, 2.0)

# The evidence limits were chosen on simulated takes, none on hardware: for the pinhole model a 640x480
# camera with corners found to 0.2 px and head poses to 1 mm and 0.1 degree, for the fisheye model lenses of
# 90 to 135 degrees across with corners found to 0.2 to 0.5 px. Each comment gives what was measured there.

#: Views an intrinsics solve rests on, per lens model. Pinhole: with 5 or 6 well-tilted views the other
#: limits passed lens models 53 to 315 px off at the picture's corners; from 10 views on, none over 5 px.
#: Fisheye, within the other limits: from 10 views on, 1.6% of 1152 solves were over 5 px off there and the
#: worst 15 px; from 15 on, 0.7% of 850 and 8 px.
INTRINSICS_VIEWS = {PINHOLE: (10, 6), FISHEYE: (15, 10)}
#: Share of the picture the used corners reached. Sound takes reached 0.58 to 1.0; a board kept mid-picture
#: reached 0.10 to 0.33 and left the lens model 240 to 340 px off at the picture's corners (median).
INTRINSICS_COVERAGE = (0.5, 0.25)
#: Tilt spread of the used views. Sound takes gave 0.023 to 0.062; a board tilted 8 degrees or less gave
#: 0.006 to 0.018 with the focal length 1.4% to 14% off (median); copies of one view give 0. Under a fisheye
#: lens, read from the solved poses, sound takes gave 0.07 to 0.14. A well-tilted board held 1 to 2 m away
#: reads 0.017 to 0.027 and is at times refused by this limit alone. It is not lowered for that: at 0.01 a
#: pinhole solve of 30 views 22% off (tilts of 8 degrees, RMS 0.47 px, focal uncertainty 0.44%) would pass.
INTRINSICS_TILT_SPREAD = (0.02, 0.01)
#: Relative uncertainty of the focal length. Sound 30-view takes gave 0.04% to 0.4% and were within 1%;
#: 12 degrees of tilt gave 0.5% to 0.9% and up to 1.7% off; 8 degrees gave 1.1% to 2% and up to 3.7% off.
INTRINSICS_FOCAL_UNCERTAINTY = (0.005, 0.01)
#: How far from the optical axis the used corners were seen, as a share of the angle of the picture's own
#: furthest corner under the solved model. A fisheye model is a guess beyond what was seen. Measured on
#: well-tilted takes: seen to 0.95 or more, none of 387 solves was over 5 px off at the picture's corners;
#: 0.85 to 0.9, 9% of 139 (worst 15 px); 0.8 to 0.85, 39% of 110; 0.75 to 0.8, 68% of 101; under 0.7, over
#: 90%, by hundreds of pixels. The share of the picture reached does not show it: at a coverage of 0.6 to 0.7
#: the median solve was 50 px off. A picture whose corners lie past what a fisheye model describes is held to
#: the same shares of ``_MODEL_END_DEG``. Measured on 362 solves of such lenses, of four shapes, at the circle
#: 88 degrees off the axis where it crosses the picture: seen to 0.85 or more, none of 162 was over 5 px off
#: (worst 4 px); 0.75 to 0.85, 60% of 159 (worst 18 px); under 0.75, 56% of 41 (worst 25 px).
INTRINSICS_REACH = (0.85, 0.75)
#: How far from its axis either lens model describes a lens at most, in degrees: a ray across the view or
#: behind the camera has no place in either.
_MODEL_END_DEG = 90.0
#: Uncertainty of the camera's position; it lay between the true error's median and its 90th percentile, so
#: it takes the wander's limits. Of 1536 takes with a still board: under 5 mm, 0.3% were over 10 mm off; from
#: 5 to 10 mm, 6% and none over 19 mm; over 10 mm, 23%. Sound 30-view takes graded excellent in 375 of 391.
EXTRINSICS_UNCERTAINTY_M = (0.005, 0.010)
#: Views a position rests on. Of well-moved takes, 3 to 6 views left 18% to 67% over 10 mm off; 8 views 6%
#: of those the other limits passed and none over 14 mm; 15 views 0.7% and none over 11 mm.
EXTRINSICS_VIEWS = (15, 8)
#: Share of the posed views dropped for disagreeing, over which a position is never excellent. Sound takes
#: dropped over a quarter in 3% of 391; a board moved for 30% to 40% of a take still solved within 8 mm from
#: the rest (151 takes), so drops are said and never refuse on their own.
EXTRINSICS_DROPPED_SHARE = 0.25

#: One number that fell short of excellent: its grade, and the clause that names it in a refusal.
_Shortfall = tuple[str, str]


#: The rule extrinsics are installed under, as a file states it: alone, and solved in one run with intrinsics.
EXTRINSICS_RULE = f"Extrinsics are installed unless graded {BAD}."
EXTRINSICS_RULE_PAIRED = (
    f"Extrinsics are installed unless graded {BAD}, and only with the intrinsics they were solved with when "
    "those may be installed."
)


def _grade_low(value: float, limits: tuple[float, float]) -> str:
    """The grade of a number that should be small; one that is not a number is bad."""
    if value < limits[0]:
        return EXCELLENT
    return ACCEPTABLE if value < limits[1] else BAD


def _grade_high(value: float, limits: tuple[float, float]) -> str:
    """The grade of a number that should be large; one that is not a number is bad."""
    if value >= limits[0]:
        return EXCELLENT
    return ACCEPTABLE if value >= limits[1] else BAD


def grade_under(value: float, limits: tuple[float, float]) -> str:
    """The grade of a number that should be small, against one (excellent, acceptable) pair of limits."""
    return _grade_low(value, limits)


def grade_intrinsics(rms_px: float) -> str:
    """The grade of an intrinsics solve's fit, from its reprojection RMS in pixels."""
    return _grade_low(rms_px, INTRINSICS_RMS_PX)


def grade_extrinsics(spread_m: float, mean_pnp_rms_px: float) -> str:
    """The grade of an extrinsics solve's fit: how far the static board wanders, and how well its poses fit."""
    return worst_grade(
        [_grade_low(spread_m, EXTRINSICS_SPREAD_M), _grade_low(mean_pnp_rms_px, EXTRINSICS_PNP_RMS_PX)]
    )


def worst_grade(grades: Iterable[str]) -> str | None:
    """The worst of some grades; None when there are none."""
    return max(grades, key=_RANK.__getitem__, default=None)


def field_of_view_line(seen_deg: float | None, corner_deg: float | None = None) -> str:
    """One line saying how far out the lens was seen, for the operator.

    ``seen_deg`` is the largest angle from the optical axis at which a corner the solve used was seen: the
    lens model is known out to there and is an extrapolation beyond. ``corner_deg`` is that angle for the
    picture's own furthest corner under the solved model, None when the model does not reach it. With no
    ``seen_deg`` there was nothing to assess: no intrinsics were solved, or their record says nothing of it.
    """
    if seen_deg is None:
        return "Field of view: not assessed."
    if corner_deg is None:
        return (
            f"Corners seen out to {seen_deg:.0f} degrees from the axis; the lens model does not reach the "
            "picture's corners."
        )
    return (
        f"Corners seen out to {seen_deg:.0f} degrees from the axis; the picture's corners lie at "
        f"{corner_deg:.0f} degrees."
    )


def _corners_past_model(record: dict[str, Any], model: str) -> bool:
    """Whether a record's lens model gives the picture's corners no direction because they lie past all it
    can describe, and not because its curve turns short of them.

    A fisheye model describes a lens out to 90 degrees from its axis and no further. A picture whose corners
    look 90 degrees or more off the axis (a lens of about 145 degrees across, or a narrower one whose axis
    is off the picture's middle) therefore has corners no solve can reach, however far the board was seen.
    The record says so by a ``field_limit_deg`` of 90: the curve rises all the way. Under the pinhole model
    a curve that rises all the way reaches every pixel, so there the case does not arise.
    """
    limit = record.get("field_limit_deg")
    return (
        model == FISHEYE
        and record.get("max_field_angle_deg") is not None
        and record.get("picture_corner_angle_deg") is None
        and limit is not None
        and limit >= _MODEL_END_DEG
    )


def _field_of_view(record: dict[str, Any]) -> str:
    """The field-of-view line of an intrinsics record: ``field_of_view_line``, but for a picture whose
    corners lie past the lens model, which is said as that."""
    seen = record.get("max_field_angle_deg")
    if _corners_past_model(record, record.get("model", PINHOLE)):
        return (
            f"Corners seen out to {seen:.0f} degrees from the axis; the picture's corners lie beyond the "
            f"{record['field_limit_deg']:.0f} degrees this lens model reaches."
        )
    return field_of_view_line(seen, record.get("picture_corner_angle_deg"))


def _note(short: list[_Shortfall], feedback: list[str], grade: str, clause: str, advice: str) -> None:
    """Take down a number that is not excellent: its grade and clause to ``short``, its advice to ``feedback``."""
    # An excellent number draws no advice and is never a reason.
    if grade != EXCELLENT:
        short.append((grade, clause))
        feedback.append(advice)


def _intrinsics_evidence(record: dict[str, Any], fit: str, short: list[_Shortfall], feedback: list[str]) -> str:
    """Judge whether an intrinsics record's views pin the camera; what falls short and refuses the install
    goes to ``short``, its advice to ``feedback``. ``fit`` is the grade of the reprojection error.

    Returns the grade of how far out the corners were seen (``_judge_reach``), which is kept apart from
    ``short`` because at acceptable it does not refuse.
    """
    # A record without the evidence keys, an older file or one built by hand, has none to judge.
    if "focal_uncertainty" not in record:
        return EXCELLENT
    # A record that names no model is of the pinhole one, as a file that names none is.
    model = record.get("model", PINHOLE)
    # A handful of views can be fitted by many cameras, however well each view is tilted; a fisheye by more.
    views, wanted = int(record["num_views_used"]), INTRINSICS_VIEWS[model]
    _note(
        short,
        feedback,
        _grade_high(views, wanted),
        f"it rests on {views} views where at least {wanted[0]} are needed",
        f"The intrinsics rest on only {views} views of the board (excellent is at least {wanted[0]}): "
        "record for longer, keeping the board in view.",
    )
    # Where no corner was seen the lens model is an extrapolation.
    coverage = float(record["corner_coverage"])
    _note(
        short,
        feedback,
        _grade_high(coverage, INTRINSICS_COVERAGE),
        f"its corners reached {coverage:.0%} of the picture where at least {INTRINSICS_COVERAGE[0]:.0%} is needed",
        f"The board's corners reached only {coverage:.0%} of the picture (excellent is at least "
        f"{INTRINSICS_COVERAGE[0]:.0%}): record again pointing the camera so that the board passes through "
        "every part of the picture.",
    )
    # Views that are alike fit almost any focal length.
    spread = float(record["tilt_spread"])
    _note(
        short,
        feedback,
        _grade_high(spread, INTRINSICS_TILT_SPREAD),
        "its views hardly differ in tilt",
        f"The views of the board hardly differ in tilt (a spread of {spread:.3f}, excellent is at least "
        f"{INTRINSICS_TILT_SPREAD[0]:g}): record again tilting the camera up, down and to each side between "
        "views.",
    )
    # None is a solve its views do not determine at all, which no limit lets through.
    uncertainty = record["focal_uncertainty"]
    pinned = "is not pinned by the views" if uncertainty is None else f"is pinned only to {uncertainty:.1%}"
    _note(
        short,
        feedback,
        BAD if uncertainty is None else _grade_low(float(uncertainty), INTRINSICS_FOCAL_UNCERTAINTY),
        f"its focal length {pinned}",
        f"The focal length {pinned} (excellent is under {INTRINSICS_FOCAL_UNCERTAINTY[0]:.1%}): record again "
        "from nearer and further, tilting the camera between views.",
    )
    # Judged last, knowing whether anything else fell short: that decides what its advice says.
    return _judge_reach(record, model, fit == EXCELLENT and not short, short, feedback)


def _unreached_corners(record: dict[str, Any], model: str, remedy: str) -> str:
    """What to tell the operator of a lens model that gives the corners of its own picture no direction."""
    limit = record.get("field_limit_deg")
    # Under the fisheye model the curve turned back in the part of the lens the board never showed.
    if model == FISHEYE:
        return (
            "The lens model does not reach the picture's corners: the board was not seen far enough out to "
            f"say how the lens bends there. {remedy}"
        )
    # Under the pinhole model there are two causes, and the record cannot tell them apart: a board kept
    # short of the corners, and a lens too wide for the model, which no further take mends.
    turns = (
        f"past {limit:.0f} degrees from the axis it folds the picture back over itself"
        if limit is not None and limit < _MODEL_END_DEG
        else "it folds the picture back over itself short of them"
    )
    return (
        f"The lens model does not reach the picture's corners: {turns}. If the board was not taken into each "
        "of them, record again taking it there. If it was, this lens is too wide for the pinhole model: solve "
        "it under the fisheye model."
    )


def _judge_reach(
    record: dict[str, Any], model: str, sound_otherwise: bool, short: list[_Shortfall], feedback: list[str]
) -> str:
    """Judge how far out an intrinsics record's corners were seen against how far its picture goes, and
    return its grade; its advice goes to ``feedback``, and what refuses the install to ``short``.

    A model that does not reach its own picture's corners is said of either lens model. How near the corners
    were seen to them is held against a fisheye solve alone: that is where it was measured to go wrong
    (``INTRINSICS_REACH``), where the pinhole model's measured limit is the share of the picture reached.
    A picture whose corners lie past the fisheye model (``_corners_past_model``) is judged against the 90
    degrees the model does describe: that is all of the picture any solve of it can be asked to know.
    ``sound_otherwise`` says nothing else fell short, which is when an acceptable reach leaves the solve
    installable and the advice says so.
    """
    # A record made before the angles were kept has none to judge.
    if "max_field_angle_deg" not in record:
        return EXCELLENT
    seen, corner = record["max_field_angle_deg"], record.get("picture_corner_angle_deg")
    remedy = "Record again taking the board into every corner of the picture, partly out of frame if need be."
    past = _corners_past_model(record, model)
    # Without either angle the solved model does not reach its own picture's corners: its curve turns short
    # of them, or it gives the corners it was solved from no direction. No limit lets that through.
    if seen is None or (corner is None and not past):
        feedback.append(_unreached_corners(record, model, remedy))
        # Under the pinhole model it is said and costs no grade, as the corners' reach does not.
        if model != FISHEYE:
            return EXCELLENT
        short.append((BAD, "its lens model does not reach the picture's corners"))
        return BAD
    # How far the picture goes, as far as the model can say, and that in words for the two sentences below.
    if past:
        far = record["field_limit_deg"]
        beside, against = (
            f"this lens model reaches {far:.0f}, short of the picture's corners",
            "the lens model reaches",
        )
    else:
        far = corner
        beside, against = f"the picture's corners lie at {far:.0f}", "the picture's corners lie at"
    graded = _grade_high(seen / far, INTRINSICS_REACH) if model == FISHEYE else EXCELLENT
    if graded == EXCELLENT:
        return EXCELLENT
    said = (
        f"Corners were seen out to {seen:.0f} degrees from the axis and {beside} (excellent is at least "
        f"{INTRINSICS_REACH[0]:.0%} of the way)"
    )
    # An acceptable reach refuses nothing by itself (see where the install is decided): the operator is told
    # what the solve is good for, and not sent to record a take the hardware may not be able to give.
    if graded == ACCEPTABLE and sound_otherwise:
        feedback.append(
            f"{said}. These intrinsics can be installed: the lens model is trustworthy out to the {seen:.0f} "
            "degrees that were seen and a guess beyond, and the Rectification tool warns when a corrected "
            "picture looks further out than that."
        )
        return graded
    feedback.append(f"{said}: beyond what was seen the lens model is a guess. {remedy}")
    # Only a reach that is bad is a reason for a refusal; an acceptable one beside another shortfall is not.
    if graded == BAD:
        short.append((BAD, f"its corners were seen out to {seen:.0f} degrees where {against} {far:.0f}"))
    return graded


def _grade_intrinsics_record(record: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    """An intrinsics record's grade and install decision; advice for what fell short goes to ``feedback``."""
    rms = float(record["rms_calibrate_camera"])
    seen, corner = record.get("max_field_angle_deg"), record.get("picture_corner_angle_deg")
    fit = grade_intrinsics(rms)
    # The fit first, then whether the views pin it: advice is given in the order it is worth acting on.
    if fit != EXCELLENT:
        feedback.append(
            f"Intrinsics error is {rms:.2f} px (excellent is under {INTRINSICS_RMS_PX[0]:g}): record again "
            "moving more slowly so the board stays sharp, tilting the camera and changing its distance to "
            "the board."
        )
    short: list[_Shortfall] = []
    reach = _intrinsics_evidence(record, fit, short, feedback)
    grade = worst_grade([fit, reach, *(grade for grade, _ in short)])
    # A camera matrix shapes everything computed from the recordings made with it, so only the best solve
    # replaces the installed one. The one exception is a solve short of excellent in its reach alone, and
    # there no worse than acceptable. What ``INTRINSICS_REACH`` was measured on is the error at the picture's
    # corners, which a corrected picture of a wide lens does not contain: whether the part of the lens nobody
    # saw is used at all is known to the rectification planner, and is judged there.
    installable = grade == EXCELLENT or (fit == EXCELLENT and not short and reach == ACCEPTABLE)
    # The error is quoted when it is what fell short, and the evidence named when that did.
    at = f" at {rms:.2f} px" if fit != EXCELLENT else ""
    why = f": {'; '.join(clause for _, clause in short)}" if short else ""
    # The rule as it stands for the record's lens model: reach is held against a fisheye solve alone, so a
    # pinhole solve has no exception to state.
    rule = "Intrinsics are installed only when excellent"
    if record.get("model", PINHOLE) == FISHEYE:
        rule += ", or acceptable in nothing but how far out the corners were seen"
    return {
        "grade": grade,
        "rms_px": rms,
        "field_angle_deg": {"seen": seen, "picture_corner": corner},
        "field_of_view": _field_of_view(record),
        "installable": installable,
        "not_installable_reason": None if installable else f"{rule}, and this solve is {grade}{at}{why}.",
        # The rule by itself, for the file to state whether or not this solve met it.
        "install_rule": f"{rule}.",
    }


def _extrinsics_evidence(
    record: dict[str, Any], wander: str, short: list[_Shortfall], feedback: list[str]
) -> None:
    """Judge whether an extrinsics record's views pin the camera's position; what falls short goes to
    ``short`` and ``feedback``. ``wander`` is the grade of the board's wander."""
    # A record without the evidence keys, an older file or one built by hand, has none to judge.
    if "position_uncertainty_m" not in record:
        return
    # None is a position its views leave loose along some direction, which no limit lets through.
    uncertainty = record["position_uncertainty_m"]
    excellent_mm, limit_mm = (1000 * limit for limit in EXTRINSICS_UNCERTAINTY_M)
    loose = uncertainty is None
    pinned = (
        "is not pinned along one direction" if loose else f"is pinned only to about {1000 * uncertainty:.1f} mm"
    )
    bound = "" if loose else f" where the limit is {limit_mm:g} mm"
    # In whole degrees, as the advice quotes them, so that the cure it names follows from the figures it gives.
    most, second = (round(turn) for turn in record["head_turn_spread_deg"][:2])
    # A head that turned mostly one way needs the other turns; one that turned evenly needs more of them.
    cure = (
        "nodding and tilting your head as well as turning it"
        if most > 2 * second
        else "turning your head further in every direction"
    )
    graded = BAD if loose else _grade_low(float(uncertainty), EXTRINSICS_UNCERTAINTY_M)
    # The uncertainty is the wander seen through how the head turned. Where it grades no worse than the
    # wander, the wander's own line says all there is; where it grades worse, the turning is what fell short.
    if _RANK[graded] > _RANK[wander]:
        _note(
            short,
            feedback,
            graded,
            f"the camera's position {pinned}{bound}",
            f"The camera's position {pinned} (excellent is under {excellent_mm:g} mm): over the views used "
            f"your head turned {most} degrees about one axis and {second} about the next. Record "
            f"again, {cure}.",
        )
    # Few views leave the board still under many poses: the wander is then a fit, not a check.
    views, dropped = int(record["n_views"]), int(record["num_views_outlier_removed"])
    _note(
        short,
        feedback,
        _grade_high(views, EXTRINSICS_VIEWS),
        f"it rests on {views} views of the board where at least {EXTRINSICS_VIEWS[1]} are needed",
        f"The position rests on only {views} views of the board (excellent is at least {EXTRINSICS_VIEWS[0]}): "
        "record again keeping the board in view for the whole take.",
    )
    # Drops never refuse on their own: the views kept are judged by everything above.
    _note(
        short,
        feedback,
        ACCEPTABLE if dropped > EXTRINSICS_DROPPED_SHARE * (views + dropped) else EXCELLENT,
        "views were dropped",
        f"{dropped} of {views + dropped} views of the board disagreed with the rest about where it stands and "
        "were left out: check that the board stood still and the headset stayed tracked throughout.",
    )


def _lag_warning(record: dict[str, Any], feedback: list[str]) -> None:
    """Warn, in ``feedback``, when the camera lag a search adopted lies at, or as good as at, the end of the
    range it looked in."""
    # None when no search was run; a search recorded without the flag is taken not to have reached an end.
    search = record.get("camera_latency_search") or {}
    if search.get("at_range_end"):
        feedback.append(
            f"The camera lag found, {1000 * search['best_s']:.0f} ms, lies at or next to the end of the range "
            "searched, so the true lag may be beyond it: solve the take again from the command line with a "
            "wider --latency-search-ms."
        )


def _tracking_note(record: dict[str, Any], feedback: list[str]) -> None:
    """Say, in ``feedback``, when the headset lost its position during the take and what the solve made of
    that, with what keeps a headset from losing it."""
    # Absent from a record solved without the take's head track.
    tracking = record.get("head_tracking") or {}
    if not tracking.get("lost"):
        return
    lost = f"Head tracking lost its position during the take, first {tracking['first_lost_s']:.0f} s in"
    # A position that leapt left stretches nothing ties together; one that did not cost only its own time.
    if tracking["stretches"] > 1:
        solved = (
            f"{lost}, and found it again somewhere else: the camera's position was solved from the longest "
            f"stretch of sound tracking, {tracking['sound_s']:.0f} s."
        )
    else:
        solved = (
            f"{lost}, for {tracking['lost_s']:.0f} s in all: what was recorded meanwhile was left out, and the "
            f"camera's position was solved from the other {tracking['sound_s']:.0f} s."
        )
    feedback.append(
        f"{solved} Stand about a meter from the board with part of the room in the headset's view: close up, "
        "with the board filling its view, the headset loses its position."
    )


def _grade_extrinsics_record(record: dict[str, Any], feedback: list[str]) -> dict[str, Any]:
    """An extrinsics record's grade and install decision; advice for what fell short goes to ``feedback``."""
    spread = board_position_spread_m(record)
    pnp_rms = float(record["mean_pnp_reproj_rms_px"])
    wander = _grade_low(spread, EXTRINSICS_SPREAD_M)
    short: list[_Shortfall] = []
    # The residuals first: how still the board stands, and how well its poses fit the picture.
    _note(
        short,
        feedback,
        wander,
        f"the board wanders {spread * 1000:.1f} mm where the limit is {EXTRINSICS_SPREAD_M[1] * 1000:g} mm",
        f"The board wanders {spread * 1000:.1f} mm under the solved camera pose (excellent is under "
        f"{EXTRINSICS_SPREAD_M[0] * 1000:g}): record again with the board perfectly still, moving your head "
        "slowly.",
    )
    _note(
        short,
        feedback,
        _grade_low(pnp_rms, EXTRINSICS_PNP_RMS_PX),
        f"the board's poses fit the picture to {pnp_rms:.2f} px where the limit is "
        f"{EXTRINSICS_PNP_RMS_PX[1]:g} px",
        f"The board's poses fit the picture to {pnp_rms:.2f} px (excellent is under "
        f"{EXTRINSICS_PNP_RMS_PX[0]:g}): fix the board to something rigid and move your head more slowly "
        "so the frames stay sharp.",
    )
    # Then whether the views pin the position, and last what the lag search and the head track have to say
    # of themselves.
    _extrinsics_evidence(record, wander, short, feedback)
    _lag_warning(record, feedback)
    _tracking_note(record, feedback)
    grade = worst_grade([EXCELLENT, *(grade for grade, _ in short)])
    installable = grade != BAD
    # Only what crossed its limit is named: a number that is merely not excellent is not why it is refused.
    refused = "; ".join(clause for graded, clause in short if graded == BAD)
    return {
        "grade": grade,
        "board_position_spread_m": spread,
        "mean_pnp_reproj_rms_px": pnp_rms,
        "installable": installable,
        "not_installable_reason": None
        if installable
        else f"Extrinsics graded {BAD} are not installed: {refused}.",
        "install_rule": EXTRINSICS_RULE,
    }


def grade_calibration(intrinsics: dict[str, Any] | None, extrinsics: dict[str, Any] | None) -> dict[str, Any]:
    """Grade what a calibration run solved; either record may be None when that part was not solved.

    Returns ``overall`` (the worse of the parts, None when nothing was solved), a part for ``intrinsics`` and
    for ``extrinsics`` (None when not solved) with its grade, its numbers, ``installable``,
    ``not_installable_reason`` and ``install_rule`` (the rule it is held to, in words), and ``feedback``: one
    sentence of advice per number that is not excellent.
    A part's grade is the worst of its residuals and of the evidence its record carries (see the module).
    Extrinsics solved in the same run as intrinsics are installed with them or not at all (``with_intrinsics``).
    """
    feedback: list[str] = []
    parts = {
        "intrinsics": None if intrinsics is None else _grade_intrinsics_record(intrinsics, feedback),
        "extrinsics": None if extrinsics is None else _grade_extrinsics_record(extrinsics, feedback),
    }
    solved_together = parts["intrinsics"] is not None and parts["extrinsics"] is not None
    if solved_together:
        _pair(parts["intrinsics"], parts["extrinsics"])
    overall = worst_grade(part["grade"] for part in parts.values() if part is not None)
    return {"overall": overall, **parts, "feedback": feedback}


def _pair(intrinsics: dict[str, Any], extrinsics: dict[str, Any]) -> None:
    """Tie the install decision of extrinsics to the intrinsics they were solved with in the same run.

    A camera's place on the headset is only right for the camera matrix it was solved under, so it is never
    installed over a different one: ``with_intrinsics`` tells an installer to write both, and when those
    intrinsics may not be installed the extrinsics may not be either.
    """
    extrinsics["with_intrinsics"] = True
    extrinsics["install_rule"] = EXTRINSICS_RULE_PAIRED
    if extrinsics["installable"] and not intrinsics["installable"]:
        extrinsics["installable"] = False
        extrinsics["not_installable_reason"] = (
            "The camera's position was solved with this run's intrinsics, which are not good enough to "
            "install, and it would not fit the intrinsics the station has."
        )
