# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Posture is judged by how accurately it measures, not by whether it passes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import ClassVar

import pytest

from full_body_cts.checks import Status, build
from full_body_cts.labels import StepTimeline
from full_body_cts.mcap_source import McapFrameSource
from full_body_cts.report import run
from known_deviations import BY_FIXTURE

# Each graded series: the check that measures it, the measurement key, and how to turn
# the index's injected value into that key's units.
SERIES = {
    "cumulative_drift": (
        "posture.cumulative_drift_between_tpose_windows",
        "drift_rad",
        lambda value: value,
    ),
    "contralateral_crosstalk": (
        "posture.contralateral_crosstalk_single_leg_raise",
        "crosstalk_deg",
        lambda value: value,
    ),
    "tpose_arm_droop": ("posture.tpose_arm_droop", "droop_deg", lambda value: value),
    "tpose_left_right_asymmetry": (
        "posture.tpose_left_right_asymmetry",
        "asymmetry_deg",
        lambda value: value,
    ),
}

# Absorbs float32 storage in the MCAP payload.
TOLERANCE = {"rad": 5e-4, "deg": 0.05}


def graded_fixtures(index: dict) -> list[dict]:
    return [f for f in index["fixtures"] if f.get("category") == "graded"]


def measure(fixture_dir: Path, entry: dict, check_name: str) -> dict:
    path = fixture_dir / entry["filename"]
    timeline = StepTimeline.beside(path)
    checks = build([check_name], timeline)
    report = run(McapFrameSource(path), checks, timeline)
    (result,) = report.results
    assert result.status is not Status.INSUFFICIENT_DATA, result.detail
    return result.measurements


def fixture_id(entry: dict) -> str:
    return Path(entry["filename"]).stem


class TestGradedAccuracy:
    def test_every_graded_fixture_is_covered(self, index: dict):
        quantities = {f["injected"]["quantity"] for f in graded_fixtures(index)}
        assert quantities <= set(SERIES), (
            f"unmeasured graded quantities: {quantities - set(SERIES)}"
        )

    def test_measured_value_recovers_the_injected_one(
        self, fixture_dir: Path, index: dict
    ):
        errors = []
        for entry in graded_fixtures(index):
            injected = entry["injected"]
            check_name, key, convert = SERIES[injected["quantity"]]
            measured = measure(fixture_dir, entry, check_name)[key]
            expected = convert(injected["value"])
            if abs(measured - expected) > TOLERANCE[injected["unit"]]:
                errors.append(
                    f"{fixture_id(entry)}: {key} measured {measured:.5f}, "
                    f"injected {expected:.5f}"
                )
        assert not errors, "\n".join(errors)

    @pytest.mark.parametrize("quantity", sorted(SERIES))
    def test_the_series_stays_ordered(
        self, fixture_dir: Path, index: dict, quantity: str
    ):
        check_name, key, convert = SERIES[quantity]
        ladder = sorted(
            (
                (convert(f["injected"]["value"]), fixture_id(f), f)
                for f in graded_fixtures(index)
                if f["injected"]["quantity"] == quantity
            )
        )
        if len(ladder) < 3:
            pytest.skip(f"{quantity} has {len(ladder)} rungs")

        measured = [
            (name, measure(fixture_dir, entry, check_name)[key])
            for _, name, entry in ladder
        ]
        for (earlier, low), (later, high) in zip(measured, measured[1:]):
            assert high > low, (
                f"{quantity} not monotonic: {earlier}={low}, {later}={high}"
            )

    def test_the_zero_rung_reads_zero(self, fixture_dir: Path, index: dict):
        """A measurement with an offset would still be monotonic and still be wrong."""
        for entry in graded_fixtures(index):
            if entry["injected"]["value"] != 0.0:
                continue
            check_name, key, _ = SERIES[entry["injected"]["quantity"]]
            measured = measure(fixture_dir, entry, check_name)[key]
            unit = entry["injected"]["unit"]
            assert abs(measured) <= TOLERANCE[unit], (
                f"{fixture_id(entry)}: {key}={measured}"
            )


class TestGradedStaysAdvisory:
    def test_a_graded_recording_is_not_failed_on_an_uncalibrated_threshold(
        self, fixture_dir: Path, index: dict
    ):
        worst = max(
            (f for f in graded_fixtures(index)),
            key=lambda f: abs(f["injected"]["value"]),
        )
        report = run(McapFrameSource(fixture_dir / worst["filename"]))
        assert report.verdict.value == "pass"
        assert not report.failures


class TestPostureFaults:
    """Device faults must read as fail and sloppy performances as retake, never swapped."""

    def posture_faults(self, index: dict) -> list[dict]:
        return [
            f
            for f in index["fixtures"]
            if f["batch"] == "posture" and f.get("expected_failing_check")
        ]

    def test_each_fault_fixture_fails_its_named_check(
        self, fixture_dir: Path, index: dict
    ):
        errors = []
        for entry in self.posture_faults(index):
            report = run(McapFrameSource(fixture_dir / entry["filename"]))
            failing = {r.name for r in report.failures}
            wanted = entry["expected_failing_check"]
            if wanted not in failing:
                errors.append(
                    f"{fixture_id(entry)}: wanted {wanted}, got {sorted(failing)}"
                )
            deviation = BY_FIXTURE.get(Path(entry["filename"]).name)
            expected = entry["expected_verdict"]
            if deviation is not None:
                assert expected == deviation.index_verdict
                expected = deviation.checker_verdict
            if report.verdict.value != expected:
                errors.append(
                    f"{fixture_id(entry)}: verdict {report.verdict.value}, "
                    f"wanted {expected}"
                )
        assert not errors, "\n".join(errors)

    def test_a_mislabelled_session_is_never_blamed_on_the_device(
        self, fixture_dir: Path, index: dict
    ):
        """The window labelled "right arm raise" holds a leg raise in this fixture."""
        entry = next(
            f
            for f in index["fixtures"]
            if fixture_id(f) == "posture_perf_steps_out_of_order"
        )
        report = run(McapFrameSource(fixture_dir / entry["filename"]))
        assert report.verdict.value == "retake"
        assert all(r.attribution.value == "performance" for r in report.failures)
        declined = {r.name for r in report.unanswered}
        assert "posture.arm_raise_range_of_motion" in declined

    def test_broken_label_windows_suppress_the_measurements_they_would_corrupt(
        self, fixture_dir: Path, index: dict
    ):
        entry = next(
            f for f in index["fixtures"] if fixture_id(f) == "posture_seg_labels_offset"
        )
        report = run(McapFrameSource(fixture_dir / entry["filename"]))
        assert {r.name for r in report.failures} == {"segmentation.label_alignment"}
        posture = [r for r in report.results if r.name.startswith("posture.")]
        assert posture and all(r.status is Status.INSUFFICIENT_DATA for r in posture)


class TestWithoutLabels:
    def test_a_recording_without_labels_still_passes_the_rest(
        self, fixture_dir: Path, index: dict
    ):
        entry = next(
            f for f in index["fixtures"] if fixture_id(f) == "posture_seg_labels_absent"
        )
        path = fixture_dir / entry["filename"]
        assert StepTimeline.beside(path) is None
        report = run(McapFrameSource(path))
        assert report.verdict.value == "pass"

        # Every windowed check declines except the one whose job is to say so.
        fallback = "segmentation.fallback_without_labels"
        windowed = [
            r for r in report.results if r.group == "posture" and r.name != fallback
        ]
        assert windowed and all(r.status is Status.INSUFFICIENT_DATA for r in windowed)

        (reported,) = [r for r in report.results if r.name == fallback]
        assert reported.status is Status.PASS
        assert reported.measurements["labels_present"] is False
        assert any("no motion-step labels" in note for note in report.notes)


class TestLabelTimeline:
    def test_wellformed_labels_report_no_defects(self, fixture_dir: Path):
        timeline = StepTimeline.load(
            fixture_dir / "fixtures/posture/posture_golden_full_script.labels.json"
        )
        assert timeline.defects() == ()
        assert len(timeline.steps) == 11

    def test_an_overlap_is_a_defect_and_a_gap_is_not(self, fixture_dir: Path):
        timeline = StepTimeline.load(
            fixture_dir
            / "fixtures/posture/posture_seg_labels_overlap_and_gaps.labels.json"
        )
        kinds = {defect.kind for defect in timeline.defects()}
        assert "overlap" in kinds
        assert "gap" not in kinds
        assert timeline.unlabelled_between_ns > 0

    def test_a_step_is_found_by_its_own_timestamps(self, fixture_dir: Path):
        timeline = StepTimeline.load(
            fixture_dir / "fixtures/posture/posture_golden_full_script.labels.json"
        )
        step = timeline.one("squat_x2")
        assert step is not None
        assert timeline.step_at(step.start_ns) is step
        assert timeline.step_at(step.end_ns) is not step
        assert timeline.step_at(None) is None


class TestSignedAngles:
    def test_the_axis_projection_keeps_the_sign(self):
        """``2*acos(w)`` would return a magnitude, losing which way a joint turned."""
        from cts_common.vectors import signed_angle_about
        from tests import synth

        for degrees in (-80.0, -12.5, 0.0, 7.0, 95.0):
            q = synth.unit_quaternion(math.radians(degrees), (0.0, 0.0, 1.0))
            measured = math.degrees(signed_angle_about(q, (0.0, 0.0, 1.0)))
            assert measured == pytest.approx(degrees, abs=1e-6)

    def test_a_child_rotation_is_read_relative_to_its_parent(self):
        from cts_common.vectors import multiply, relative, signed_angle_about
        from tests import synth

        parent = synth.unit_quaternion(math.radians(30.0), (0.0, 1.0, 0.0))
        local = synth.unit_quaternion(math.radians(-40.0), (0.0, 0.0, 1.0))
        child = multiply(parent, local)
        recovered = math.degrees(
            signed_angle_about(relative(parent, child), (0.0, 0.0, 1.0))
        )
        assert recovered == pytest.approx(-40.0, abs=1e-6)

    def test_a_negated_quaternion_reads_the_same_angle(self):
        """``q`` and ``-q`` are one orientation, and a tracker may write either."""
        from cts_common.vectors import signed_angle_about
        from tests import synth

        for degrees in (-80.0, -12.5, 0.0, 7.0, 95.0):
            q = synth.unit_quaternion(math.radians(degrees), (0.0, 0.0, 1.0))
            negated = tuple(-component for component in q)
            measured = math.degrees(signed_angle_about(negated, (0.0, 0.0, 1.0)))
            assert measured == pytest.approx(degrees, abs=1e-6)

    @pytest.mark.parametrize("negated", [False, True])
    def test_a_squat_reads_the_same_whichever_sign_a_hip_is_written_with(
        self, negated: bool
    ):
        """A hip written as ``-q`` used to read 360 degrees away and lose both reps."""
        from full_body_cts.labels import Step
        from full_body_cts.profile import FULL_BODY
        from tests import synth

        sagittal = (1.0, 0.0, 0.0)
        left_hip = FULL_BODY.index("LEFT_HIP")
        frames = []
        for i in range(240):
            # Two reps to 60 degrees of hip flexion, standing between them.
            depth = math.radians(60.0) * math.sin(2.0 * math.pi * i / 240.0) ** 2
            hip = synth.unit_quaternion(depth, sagittal)
            knee = synth.unit_quaternion(-1.5 * depth, sagittal)
            item = synth.frame(
                i,
                joints=synth.posed_skeleton(
                    {
                        "LEFT_HIP": hip,
                        "RIGHT_HIP": hip,
                        "LEFT_KNEE": knee,
                        "RIGHT_KNEE": knee,
                    }
                ),
            )
            if negated:
                written = item.joints[left_hip]
                item = synth.with_joint(
                    item,
                    left_hip,
                    synth.joint(
                        written.position,
                        tuple(-component for component in written.orientation),
                    ),
                )
            frames.append(item)
        window = Step(
            index=0,
            label="squat_x2",
            start_ns=frames[0].sample_time_ns,
            end_ns=frames[-1].sample_time_ns + 1,
            is_still_window=False,
        )
        depth_check, repeatability = build(
            ["performance.squat_depth_sufficient", "posture.squat_rep_repeatability"],
            StepTimeline(steps=(window,)),
        )
        for item in frames:
            depth_check.update(item)
            repeatability.update(item)

        measured = depth_check.result()
        assert measured.status is Status.PASS, measured.detail
        assert measured.measurements["depth_deg"] == pytest.approx(60.0, abs=1e-6)
        compared = repeatability.result()
        assert compared.status is Status.PASS, compared.detail
        assert compared.measurements["rep_peaks_deg"] == pytest.approx([60.0, 60.0])


class TestLabelAlignmentAgainstRealCaptures:
    """A real capture is longer than the script; a generated one is exactly the script."""

    PERIOD_NS = 16_666_667
    BASE_NS = 1_000_000_000_000

    def frames_for(self, seconds: float):
        from tests import synth

        count = int(seconds * 1e9 / self.PERIOD_NS)
        return [
            synth.frame(i, sample_ns=self.BASE_NS + i * self.PERIOD_NS)
            for i in range(count)
        ]

    def timeline_over(self, start_s: float, durations: list[float]) -> StepTimeline:
        from full_body_cts.labels import Step

        steps, at = [], start_s
        for index, duration in enumerate(durations):
            steps.append(
                Step(
                    index=index,
                    label=f"step_{index}",
                    start_ns=self.BASE_NS + round(at * 1e9),
                    end_ns=self.BASE_NS + round((at + duration) * 1e9),
                    is_still_window=False,
                )
            )
            at += duration
        return StepTimeline(steps=tuple(steps))

    def align(self, recording_s: float, start_s: float, durations: list[float]):
        (check,) = build(
            ["segmentation.label_alignment"], self.timeline_over(start_s, durations)
        )
        for frame in self.frames_for(recording_s):
            check.update(frame)
        return check.result()

    def test_unlabelled_lead_in_and_tail_are_normal(self):
        outcome = self.align(70.0, start_s=16.6, durations=[5.0] * 6)
        assert outcome.status is Status.PASS
        assert outcome.measurements["lead_in_s"] == pytest.approx(16.6, abs=0.05)
        assert outcome.measurements["tail_s"] == pytest.approx(23.4, abs=0.05)

    def test_a_window_the_recording_ran_out_under_is_a_failure(self):
        # The second window straddles the end of the recording.
        outcome = self.align(20.0, start_s=10.0, durations=[5.0, 7.0])
        assert outcome.status is Status.FAIL
        assert outcome.measurements["windows_partly_outside"]

    def test_labels_belonging_to_another_recording_are_a_failure(self):
        outcome = self.align(20.0, start_s=400.0, durations=[5.0, 5.0])
        assert outcome.status is Status.FAIL
        assert len(outcome.measurements["windows_without_frames"]) == 2


class TestMeasurementsAreNotApprovals:
    """The graded posture checks report a number and never judge it."""

    GRADED: ClassVar[set[str]] = {
        "posture.tpose_arm_droop",
        "posture.tpose_left_right_asymmetry",
        "posture.cumulative_drift_between_tpose_windows",
        "posture.contralateral_crosstalk_single_leg_raise",
    }

    def test_the_graded_measurements_declare_themselves_unjudged(
        self, fixture_dir: Path, index: dict
    ):
        entry = next(
            f
            for f in index["fixtures"]
            if fixture_id(f) == "posture_graded_droop_00deg"
        )
        report = run(McapFrameSource(fixture_dir / entry["filename"]))
        by_name = {r.name: r for r in report.results}
        assert self.GRADED <= set(by_name)
        for name in self.GRADED:
            assert by_name[name].judged is False, name
        judged = [r for r in report.results if r.name not in self.GRADED]
        assert judged and all(r.judged for r in judged)

    def test_an_unjudged_measurement_does_not_read_as_a_pass(
        self, fixture_dir: Path, index: dict
    ):
        entry = next(
            f
            for f in index["fixtures"]
            if fixture_id(f) == "posture_graded_droop_00deg"
        )
        report = run(McapFrameSource(fixture_dir / entry["filename"]))
        for line in report.to_text().splitlines():
            for name in self.GRADED:
                if f" {name} " in line:
                    assert line.strip().startswith("[meas]"), line
