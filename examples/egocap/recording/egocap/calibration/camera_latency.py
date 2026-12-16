# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""How far a camera's recorded frame times lag what the camera saw, measured from a take of a time code.

A display shows the recording clock as a time code (``timecode.py``) and each camera films it in an ordinary
take, so a frame's time is the one every recording carries. A frame that shows one code was exposed while that
code was on screen: its recorded time, less the time the code states, is the camera's latency plus the
display's own lag, plus where in the refresh the exposure fell. Over many frames the last part averages to
half a refresh period, which is taken off.

What is measured is therefore ``latency + display lag``. The display's lag is the same for every camera that
films one display, so the difference between two cameras' figures is free of it, and that difference is the
only thing the time aligner takes from here (``camera_offsets``). CALIBRATION_TOOLS.md, "Camera latency", is
the operator's account, with the reasons for the limits below.
"""

from __future__ import annotations

import logging
import math
import secrets
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from . import provenance, station_store, timecode
from .board import CalibrationError
from .camera_lag import MAX_CAMERA_LAG_S
from .files import CAMERA_LATENCY, HEAD_EXTRINSICS, ROLE_INTRINSICS, CalibrationFileError, absent, read_json_object
from .take import CalibrationTake

__all__ = [
    "HEAD_ROLE",
    "INSTALL_RULE",
    "MAX_UNCERTAINTY_S",
    "MIN_READINGS",
    "NOT_OF_ONE_RUN",
    "NO_HEAD_FIGURE",
    "OUT_OF_LIMITS",
    "ROLE_WORDS",
    "LatencyRefusal",
    "Measurement",
    "camera_offsets",
    "install",
    "measure",
    "measure_take",
    "session_record",
    "unused_roles",
]

logger = logging.getLogger("isaaccapture.egocap.camera_latency")

#: The role whose camera the others are compared with, and what an operator reads for each role.
HEAD_ROLE = "ego"
ROLE_WORDS = {"ego": "head camera", "wrist_left": "left wrist camera", "wrist_right": "right wrist camera"}

#: The fewest frames that each show one code. Readings lie anywhere within one refresh period, so the middle
#: of n of them is known to about the period over twice the root of n: with sixty, one second of a 60 fps
#: camera, that is a millisecond on a 60 Hz display, the step the code itself counts in.
MIN_READINGS = 60
#: How far a reading may lie from the middle of the rest beyond half a refresh period before it is one that
#: no single exposure of one code explains: the code's one-millisecond step and two more for the jitter of a
#: frame's stamp.
_JITTER_S = 0.003
#: The largest share of such readings a measurement is made with. A page that misses a refresh now and then
#: leaves a few; more than one in ten means the display or the stamps are not steady.
_MAX_STRAY_SHARE = 0.1
#: The share of the readings, about their middle, whose width tells how much of a refresh period they cover.
#: The outer tenth on each side is left out so that a few frames stamped late do not pass for coverage.
_MIDDLE_SHARE = 0.8
#: The least share of a refresh period the readings must cover. Sixty exposures that fall anywhere in the
#: period cover nearly all of it (the chance that all land in one half is under 2 to the power of -58), so
#: less than half says the camera runs in step with the display: its exposures then sit at one unknown place
#: in the period, and the figure is off by up to half a period however well the readings agree.
_MIN_COVERED = 0.5
#: The widest a figure's stated uncertainty may be and still be installed or used: what the recorder already
#: allows the mapping of a camera's clock to be uncertain by before it holds a take, since both blur the same
#: pairing.
MAX_UNCERTAINTY_S = 0.005
#: The rule a file states its figures were installed under.
INSTALL_RULE = (
    f"A camera's figure is installed when at least {MIN_READINGS} frames each show one time code, at most "
    f"{_MAX_STRAY_SHARE:.0%} of them lie apart from the rest, they cover at least {_MIN_COVERED:.0%} of the "
    f"display's refresh period, and the figure's stated uncertainty is at most {MAX_UNCERTAINTY_S * 1000:.0f} ms."
)
#: The earliest a frame's time can lie before the code it shows: one refresh period, at the longest period the
#: code states.
_MAX_REFRESH_S = ((1 << timecode.REFRESH_BITS) - 1) * timecode.REFRESH_UNIT_S
#: The share of a picture's height the code's middle should lie within: the middle third. A camera that
#: exposes its rows one after another stamps a frame once, so the figure holds for the rows the code covered.
_MIDDLE_ROWS = (1.0 / 3.0, 2.0 / 3.0)
#: The keys of the installed record this module reads back.
_ROLES_KEY = "roles"
#: Why the time aligner does not use a wrist camera's installed entry (``unused_roles``): the record has no
#: usable figure for the head camera, the entry itself is outside the limits a figure is installed under, or
#: the two were not measured in one run.
NO_HEAD_FIGURE = "no_head_figure"
OUT_OF_LIMITS = "out_of_limits"
NOT_OF_ONE_RUN = "not_of_one_run"


class LatencyRefusal(CalibrationError):
    """A take that gives no latency for a camera; the message says what an operator should change."""


@dataclass(frozen=True)
class Measurement:
    """One camera's latency as a take of the time code gives it."""

    #: Seconds the camera's frame times lag the time code they show: the camera's latency plus the display's
    #: lag.
    measured_s: float
    #: The stated uncertainty of ``measured_s``, in seconds: half the part of a refresh period the readings
    #: did not cover, plus one standard deviation of the middle of those there are. It is no bound, and holds
    #: neither how closely the page placed the clock nor how closely the recorder mapped the camera's.
    uncertainty_s: float
    #: The display's lag as the operator stated it, in seconds; None when none was stated.
    display_lag_s: float | None
    #: The frames that each showed one code and agreed, the frames that showed the code at all, and the
    #: frames looked at.
    readings: int
    seen: int
    pictures: int
    #: The width of a refresh period the readings cover, in seconds, told from their middle four fifths: up
    #: to one period when the camera does not run in step with the display.
    spread_s: float
    #: The display's refresh period as the code stated it, in seconds.
    refresh_s: float
    #: How far down the picture the code lay, as a share of its height.
    row: float

    @property
    def latency_s(self) -> float:
        """The camera's own latency, as far as it is known: what was measured less the display's lag when the
        operator stated one, and with none stated an upper bound that still holds that lag."""
        return self.measured_s - (self.display_lag_s or 0.0)

    @property
    def row_note(self) -> str | None:
        """What to know of a code filmed away from the middle of the picture; None when it lay there."""
        if _MIDDLE_ROWS[0] <= self.row <= _MIDDLE_ROWS[1]:
            return None
        return (
            f"the time code lay {self.row:.0%} of the way down the picture: a camera that exposes its rows one "
            "after another gives a figure for those rows, so film the code in the middle of the picture"
        )


def _too_few(readings: Sequence[timecode.Reading], clean: int) -> str:
    """Why a take with too few clean readings has so few, with what to change."""
    seen = sum(1 for reading in readings if reading.seen)
    need = f"{MIN_READINGS} are needed"
    # Enough pictures show the code, and the display changed under too many of them.
    if seen >= MIN_READINGS:
        return (
            f"The display changed during the exposure in {seen - clean} of the {seen} pictures that show the "
            f"time code, so only {clean} show one time ({need}). Shorten the camera's exposure: a brighter "
            "screen shortens an automatic exposure. A longer take also gives more clean pictures."
        )
    unseen = Counter(reading.reason for reading in readings if not reading.seen)
    most = unseen.most_common(1)[0][0] if unseen else timecode.NOT_FOUND
    found = f"The time code was read in {clean} of {len(readings)} pictures ({need})"
    if most == timecode.TOO_SMALL:
        return f"{found}: it is too small in the picture. Move the camera closer or enlarge the browser window."
    if most == timecode.LOW_CONTRAST:
        return (
            f"{found}: it is too faint in the picture. Raise the screen's brightness, keep lamps and windows "
            "off the screen, and let the camera's exposure settle before filming."
        )
    return (
        f"{found}. Hold the camera so the whole code and its white margin are in the picture, about square to "
        "the screen and close enough that the code fills a quarter of the picture, and keep reflections off it."
    )


def _too_narrow(covered: float, refresh_s: float, clean: int, seen: int) -> str:
    """Why readings that agree cover too little of the display's refresh period, with what to change."""
    known = (
        f"The pictures caught only {covered:.0%} of the display's refresh period, and {_MIN_COVERED:.0%} is the "
        "least a figure is made from"
    )
    # Many pictures spoilt by a change of the display: the exposure is long, and only a narrow part of each
    # refresh period gives a clean picture.
    if seen - clean > seen / 4:
        return (
            f"{known}: the display changed during the exposure in {seen - clean} of {seen} pictures, so the "
            "clean ones all caught the same narrow part of its refresh. Shorten the camera's exposure (a "
            "brighter screen shortens an automatic exposure) and record again."
        )
    return (
        f"{known}: the camera takes its pictures in step with the display, so each caught the same moment of "
        f"its {1.0 / refresh_s:.0f} Hz refresh, and where in the refresh that moment lies cannot be told. Set "
        "the display to a refresh rate that is no multiple of half the camera's frame rate (144 Hz suits "
        "cameras at 30 and at 60 frames a second) and record again; a longer take helps when the two are nearly "
        "in step."
    )


def _too_uncertain(uncertainty_s: float, refresh_s: float) -> str:
    """Why readings that cover enough of a slow refresh still place the latency too loosely, with what to
    change."""
    return (
        f"The latency is uncertain by about {uncertainty_s * 1000:.1f} ms, and "
        f"{MAX_UNCERTAINTY_S * 1000:.0f} ms is the most that is installed: at the display's "
        f"{1.0 / refresh_s:.0f} Hz the part of a refresh the pictures did not cover is that long. Set the "
        "display to a higher refresh rate that is no multiple of half the camera's frame rate (144 Hz suits "
        "cameras at 30 and at 60 frames a second) and record again."
    )


def _lags(times: np.ndarray, ticks: np.ndarray, refresh_s: float) -> np.ndarray:
    """Each clean frame's recorded time less the middle of the time its code was on screen."""
    stated = ticks * timecode.TICK_S
    # The code counts round; a frame's own time says which round, to within half a round either way.
    stated = stated + np.round((times - stated) / timecode.WRAP_S) * timecode.WRAP_S
    # A time floored to a step is half a step early on average, and a code stays up for one refresh period,
    # so the exposures that show it lie about the middle of that period.
    return times - stated - timecode.TICK_S / 2.0 - refresh_s / 2.0


def _another_clock(lag_s: float, refresh_s: float) -> str | None:
    """Why a lag is no camera's latency at all: the code shows another clock than the one the frames are
    stamped with. A frame cannot show a code from more than a refresh ahead of it either. None for a lag a
    camera can have."""
    if math.isfinite(lag_s) and -refresh_s <= lag_s <= MAX_CAMERA_LAG_S:
        return None
    return (
        f"The frames' times and the time code they show are {abs(lag_s):.1f} s apart, which is no camera's "
        "latency: the code must show the clock this station records with. Show it from the measurement tool "
        "running on the station computer, and record again."
    )


def measure(
    times: Sequence[float], readings: Sequence[timecode.Reading], display_lag_s: float | None = None
) -> Measurement:
    """A camera's latency from its frames' recorded ``times`` and what each frame showed of the time code.

    ``display_lag_s`` is the display's own lag when the operator knows it. ``LatencyRefusal`` when the frames
    do not give a figure that may be installed, with what to change.
    """
    clean = [index for index, reading in enumerate(readings) if reading.reason is None]
    if len(clean) < MIN_READINGS:
        raise LatencyRefusal(_too_few(readings, len(clean)))
    refresh_s = float(np.median([readings[index].refresh_s for index in clean]))
    stamps = np.asarray([times[index] for index in clean], dtype=np.float64)
    lags = _lags(stamps, np.asarray([readings[index].tick for index in clean], dtype=np.float64), refresh_s)
    middle = float(np.median(lags))
    # Asked before the readings are sorted into agreeing and stray, which a wrong clock makes meaningless.
    elsewhere = _another_clock(middle, refresh_s)
    if elsewhere is not None:
        raise LatencyRefusal(elsewhere)
    # One exposure of one code lies within half a refresh period of the middle; what lies further out saw a
    # code that stayed up too long or carries a stamp that jumped.
    limit = refresh_s / 2.0 + _JITTER_S
    agreeing = lags[np.abs(lags - middle) <= limit]
    strays = len(lags) - len(agreeing)
    if strays > _MAX_STRAY_SHARE * len(lags) or len(agreeing) < MIN_READINGS:
        raise LatencyRefusal(
            f"The readings do not agree: {strays} of {len(lags)} lie more than {limit * 1000:.0f} ms from the "
            "rest. The page that shows the code missed refreshes, or frames were stamped late. Close other "
            "programs on the display's computer, keep the page in front, and record again."
        )
    # The width the readings cover, from their middle share: stamps that jitter widen the ends, not the middle.
    low, high = np.percentile(agreeing, [50.0 * (1.0 - _MIDDLE_SHARE), 50.0 * (1.0 + _MIDDLE_SHARE)])
    spread = min(refresh_s, float(high - low) / _MIDDLE_SHARE)
    seen = sum(1 for reading in readings if reading.seen)
    # Checked on its own: at a fast refresh the uncertainty below stays small even with nothing covered.
    if spread < _MIN_COVERED * refresh_s:
        raise LatencyRefusal(_too_narrow(spread / refresh_s, refresh_s, len(clean), seen))
    # A clean frame was exposed somewhere within one refresh period. The readings cover ``spread`` of it; the
    # middle may be off by half of what they did not cover, and scatters as a median of this many does.
    uncertainty = (refresh_s - spread) / 2.0 + spread / (2.0 * math.sqrt(len(agreeing)))
    if uncertainty > MAX_UNCERTAINTY_S:
        raise LatencyRefusal(_too_uncertain(uncertainty, refresh_s))
    measured = float(np.median(agreeing))
    # The figure itself, asked again: with the stray readings out it is not the middle that was asked above,
    # and one outside a camera's latency would be installed and then refused by whatever reads the file.
    elsewhere = _another_clock(measured, refresh_s)
    if elsewhere is not None:
        raise LatencyRefusal(elsewhere)
    return Measurement(
        measured_s=measured,
        uncertainty_s=uncertainty,
        display_lag_s=display_lag_s,
        readings=len(agreeing),
        seen=seen,
        pictures=len(readings),
        spread_s=spread,
        refresh_s=refresh_s,
        row=float(np.median([readings[index].row for index in clean])),
    )


def measure_take(
    take: CalibrationTake,
    camera: str,
    *,
    display_lag_s: float | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Measurement:
    """Measure ``camera``'s latency from every frame of a take of the time code.

    ``progress`` is told how many of the frames have been looked at. ``TakeError`` for a camera the take does
    not hold or a video that cannot be read, ``LatencyRefusal`` for frames that give no figure.
    """
    times = take.camera_times(camera)
    readings: list[timecode.Reading] = []
    for index, frame in take.frames(camera, range(len(times))):
        readings.append(timecode.read(frame))
        if progress is not None:
            progress(index + 1, len(times))
    return measure(times, readings, display_lag_s)


def _seconds(value: Any, least: float, most: float) -> float | None:
    """A JSON value as seconds when it is a number from ``least`` to ``most``, else None."""
    # The comparison also refuses NaN; a boolean is no number here.
    usable = type(value) in (int, float) and least <= value <= most
    return float(value) if usable else None


def _entry(measured: Measurement, camera: str, run: str) -> dict[str, Any]:
    """One role's entry of the installed record: the camera it was measured for and the figures."""
    return {
        "camera": camera,
        "measured_s": measured.measured_s,
        "uncertainty_s": measured.uncertainty_s,
        "display_lag_s": measured.display_lag_s,
        "latency_s": measured.latency_s,
        "readings": measured.readings,
        "spread_s": measured.spread_s,
        "refresh_s": measured.refresh_s,
        "picture_row": measured.row,
        "run": run,
    }


def _other_holder(directory: Path, role: str, camera: str) -> str | None:
    """Why ``camera`` is not taken as the station's ``role``: a calibration file of that role is stamped for
    another camera. None when no file says otherwise."""
    names = (ROLE_INTRINSICS[role], HEAD_EXTRINSICS) if role == HEAD_ROLE else (ROLE_INTRINSICS[role],)
    for name in names:
        try:
            stamp = read_json_object(directory / name).get("camera")
        except CalibrationFileError:
            # No file, or one that cannot be read, names no camera to hold this one against.
            continue
        if isinstance(stamp, str) and stamp and stamp != camera:
            return (
                f"{name} names camera {stamp!r} as the station's {ROLE_WORDS[role]}, and the latency was measured "
                f"for {camera!r} in that role, so nothing was installed. Name each camera with the role it fills "
                "now, and record the take again if the roles changed after it."
            )
    return None


def install(
    directory: Path,
    measured: Mapping[str, tuple[str, Measurement]],
    *,
    operator: str,
    now: datetime | None = None,
    run: str | None = None,
) -> dict[str, Any]:
    """Install each role's measured latency into the station's calibration directory; returns the ledger
    entry.

    ``measured`` maps a camera role to the camera measured and its figure. The roles named are replaced in
    the installed file and every other role's entry stays, through the station store, which keeps the file
    replaced. The figures of one call share a ``run``: they were made on one display, which is what makes
    their differences usable. ``StationStoreError``, with nothing written, when a calibration file of a role
    is stamped for another camera than the one measured, or the installed file is of a newer layout.
    """
    moment = now or datetime.now().astimezone()
    run = run or f"{moment:%Y%m%dT%H%M%S}-{secrets.token_hex(4)}"

    def change(current: dict[str, Any] | None) -> dict[str, Any]:
        """The installed record with the measured roles replaced; runs while the directory is held."""
        newer = None if current is None else provenance.layout_problem(current, CAMERA_LATENCY)
        # Its other roles' entries may mean something else than this build would write back.
        if newer is not None:
            raise station_store.StationStoreError(newer)
        kept = current.get(_ROLES_KEY) if current is not None else None
        roles = (
            {role: entry for role, entry in kept.items() if role in ROLE_WORDS} if isinstance(kept, dict) else {}
        )
        for role, (camera, figure) in measured.items():
            problem = _other_holder(directory, role, camera)
            if problem is not None:
                raise station_store.StationStoreError(problem)
            # A camera fills one role: an entry that names this camera under another role is out of date.
            roles = {
                other: entry
                for other, entry in roles.items()
                if not (isinstance(entry, dict) and entry.get("camera") == camera)
            }
            roles[role] = _entry(figure, camera, run)
        record = {"calibrated_at": moment.isoformat(timespec="seconds"), _ROLES_KEY: roles}
        provenance.stamp(record, tool=provenance.CAMERA_LATENCY_MEASUREMENT, install_rule=INSTALL_RULE)
        return record

    # A role this module does not know has no place in the file; refused before the directory is held.
    unknown = sorted(set(measured) - set(ROLE_WORDS))
    if unknown or not measured:
        raise station_store.StationStoreError("a latency is installed for a camera role of the station")
    return station_store.install_changed(
        Path(directory),
        CAMERA_LATENCY,
        change,
        kind=station_store.CAMERA_LATENCY_KIND,
        operator=operator,
        now=moment,
    )


def _usable(entry: Any) -> tuple[str, float, str] | None:
    """An installed entry's camera, measured seconds and run, when it states all three within the limits a
    measurement is installed under. A file can have been edited by hand, so what ``measure`` refuses is
    refused here again: a figure outside a camera's latency, an uncertainty that is absent or over the limit.
    """
    if not isinstance(entry, Mapping):
        return None
    camera, run = entry.get("camera"), entry.get("run")
    measured = _seconds(entry.get("measured_s"), -_MAX_REFRESH_S, MAX_CAMERA_LAG_S)
    uncertainty = _seconds(entry.get("uncertainty_s"), 0.0, MAX_UNCERTAINTY_S)
    named = isinstance(camera, str) and camera and isinstance(run, str) and run
    return (camera, measured, run) if named and measured is not None and uncertainty is not None else None


def _stated_roles(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """The entries of an installed record by role; none for a record that holds no such object."""
    roles = record.get(_ROLES_KEY)
    return roles if isinstance(roles, Mapping) else {}


def unused_roles(record: Mapping[str, Any]) -> dict[str, str]:
    """The wrist roles an installed record holds an entry for that the time aligner does not use, each with
    why: ``NO_HEAD_FIGURE``, ``OUT_OF_LIMITS`` or ``NOT_OF_ONE_RUN``."""
    roles = _stated_roles(record)
    head = _usable(roles.get(HEAD_ROLE))
    unused: dict[str, str] = {}
    for role in ROLE_WORDS:
        if role == HEAD_ROLE or roles.get(role) is None:
            continue
        other = _usable(roles[role])
        # The entry's own fault is said before the head camera's: mending the head's would not make it used.
        if other is None:
            unused[role] = OUT_OF_LIMITS
        elif head is None:
            unused[role] = NO_HEAD_FIGURE
        elif other[2] != head[2]:
            unused[role] = NOT_OF_ONE_RUN
    return unused


def _twice_named(roles: Mapping[str, Any]) -> set[Any]:
    """The cameras an installed record names under more than one role. An install leaves a camera one entry,
    so such a file was edited, and which of the entries is the camera's cannot be told."""
    named = [entry.get("camera") for entry in roles.values() if isinstance(entry, Mapping)]
    return {camera for camera in named if isinstance(camera, str) and named.count(camera) > 1}


def camera_offsets(
    record: Mapping[str, Any], cameras: Iterable[str], session_roles: Mapping[str, str], solved_for: Any = None
) -> dict[str, float]:
    """How much later each of a take's ``cameras`` stamps its frames than the head camera does, in seconds,
    from an installed latency record. Only cameras with a figure are named; the head camera never is.

    A figure is a camera's latency plus the lag of the display it was measured on, so only the difference of
    two figures made in one run is used, and only against the head camera: its own lag against the tracking
    is the headset calibration's to state. ``session_roles`` is the camera that filled each role when the
    take's session was opened, by the session's own record. The record's head camera must be the session's:
    after a change of roles the installed file still names the earlier head camera, and its differences would
    come off the wrong cameras. Only a camera the session had in a wrist role is offset. ``solved_for`` is the
    camera the headset calibration's file is stamped for, when it names one, held against the record likewise.
    """
    recorded = set(cameras)
    roles = _stated_roles(record)
    head = _usable(roles.get(HEAD_ROLE))
    # Without the head camera's own figure, from this take's head camera, there is nothing to compare with.
    if head is None or head[0] not in recorded:
        logger.info("%s states no figure for this take's head camera; no camera is offset from it", CAMERA_LATENCY)
        return {}
    head_then = session_roles.get(HEAD_ROLE)
    # A session that does not say which camera was its head camera cannot show the figures are about it.
    if head_then != head[0]:
        logger.warning(
            "%s was measured with %r as the %s and this session recorded %s in that role; no camera is offset",
            CAMERA_LATENCY,
            head[0],
            ROLE_WORDS[HEAD_ROLE],
            "no camera" if head_then is None else repr(head_then),
        )
        return {}
    if isinstance(solved_for, str) and solved_for and solved_for != head[0]:
        logger.warning(
            "%s was measured with %r as the head camera and %s is stamped for %r; no camera is offset",
            CAMERA_LATENCY,
            head[0],
            HEAD_EXTRINSICS,
            solved_for,
        )
        return {}
    wrists_then = {camera for role, camera in session_roles.items() if role != HEAD_ROLE}
    twice = _twice_named(roles)
    offsets: dict[str, float] = {}
    for role in ROLE_WORDS:
        if role == HEAD_ROLE or roles.get(role) is None:
            continue
        other = _usable(roles[role])
        # Said, since the file looks as if this camera were placed: an entry edited by hand, or one of a build
        # that installed under other limits.
        if other is None:
            logger.warning(
                "%s: the %s's entry states no figure within the limits one is installed under; it is not offset",
                CAMERA_LATENCY,
                ROLE_WORDS[role],
            )
            continue
        if other[0] not in recorded:
            continue
        if other[0] in twice:
            logger.warning(
                "%s names camera %r under more than one role, so which figure is its own cannot be told; it is "
                "not offset",
                CAMERA_LATENCY,
                other[0],
            )
            continue
        # After a change of roles an entry can be for a camera that left its wrist role, or left the station.
        if other[0] not in wrists_then:
            logger.warning(
                "%s: the %s's entry is for camera %r, which this session recorded in no wrist role; it is not "
                "offset",
                CAMERA_LATENCY,
                ROLE_WORDS[role],
                other[0],
            )
            continue
        # Figures of two runs may be of two displays, whose lags do not cancel.
        if other[2] != head[2]:
            logger.warning(
                "%s: the %s was not measured in the same run as the head camera; it is not offset",
                CAMERA_LATENCY,
                ROLE_WORDS[role],
            )
            continue
        difference = other[1] - head[1]
        # Each figure is within a camera's latency; their difference is held to the same, which no two real
        # cameras exceed.
        if abs(difference) > MAX_CAMERA_LAG_S:
            logger.warning(
                "%s: the %s is stated %.3f s from the head camera, which is no difference of two cameras' "
                "latencies; it is not offset",
                CAMERA_LATENCY,
                ROLE_WORDS[role],
                difference,
            )
            continue
        offsets[other[0]] = difference
    return offsets


def session_record(session: Path) -> dict[str, Any] | None:
    """The latency record a recorded session carries; None when it carries none or one that cannot be read.
    A record of a newer layout is returned as it is, for the caller to refuse in its own words."""
    path = Path(session) / CAMERA_LATENCY
    if absent(path):
        return None
    try:
        return read_json_object(path)
    except CalibrationFileError as exc:
        # A recorded session is never mended; a damaged file states no figure, and the log says why.
        logger.warning("%s; no camera is offset from the head camera", exc)
        return None
