# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The controller-glove offset tool's labelling session: frames sampled from one recorded take, the offsets
being fitted to the fingertips an operator clicks in them, and installing the result.

A session is built once from a take and then lives in memory, holding each sampled frame as a JPEG and the
tracking at that frame. The take is read and never written; the one file a session writes is the station's
wrist-offset file, when the operator installs. A session stands for what it was built from: once the head
camera's calibration, the station's wrist-offset file, the take or the calibration directory is no longer what
was read, it refuses to fit or install and says to prepare the frames again. Hands are projected through the
camera as the take saw it: the corrected pinhole camera for a take recorded corrected, else the installed
lens. Every refusal is a ``CalibrationRefusal`` carrying a sentence for the operator, so none of this needs
HTTP to be exercised.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import secrets
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from egocap.calibration import provenance, station_store
from egocap.calibration.board import CalibrationError
from egocap.calibration.camera_lag import CameraLagError, camera_lag_of_take
from egocap.calibration.camera_pipeline import MAX_TRACKING_GAP_S
from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    HEAD_INTRINSICS,
    PINHOLE,
    WRIST_OFFSETS,
    CalibrationFileError,
    Intrinsics,
    file_sha256,
    load_headset_extrinsics_with_record,
    pose_source_problem,
    read_json_object,
)
from egocap.calibration.hand_view import HandViewError, build_samples, joint_order_problems, overlay
from egocap.calibration.rectification_files import TakeCamera, recorded_rectification
from egocap.calibration.take import CalibrationTake
from egocap.calibration.wrist_offset import (
    BONES,
    FINGERS,
    JOINT_COUNT,
    NOT_HELD_OUT_PX,
    QUARTER_TURNS,
    SIDES,
    Click,
    ClickKey,
    FitResult,
    HandSample,
    OtherCorrection,
    WristOffset,
    hands_with_offsets,
    nominal_start,
    offsets_from_record,
    offsets_record,
    optimize,
    turned,
    with_other_keys,
)

from .calibration_common import (
    INSTALLED_UNLOGGED,
    CalibrationRefusal,
    bounded,
    file_holds,
    install_operator,
    other_camera_problem,
)
from .rectification_service import camera_as_recorded, record_size_problem

logger = logging.getLogger("isaaccapture.egocap.glove_offset_session")

#: Frames offered for labelling when the page does not say how many, and the range it may ask for: fewer
#: show too few poses to fit from, and every one is decoded and held in memory.
DEFAULT_SAMPLES = 40
MIN_SAMPLES = 10
MAX_SAMPLES = 80

#: Where a session's fit began: the station's installed offsets, or, with none to build on, the nominal
#: mounting of a controller on a glove (``wrist_offset.nominal_start``), the same every time. The nominal
#: only says how a hand is first drawn: a hand that starts from it is searched for from every way round.
START_INSTALLED = "installed"
START_NOMINAL = "nominal"

#: The ledger kind an installed wrist-offset file is recorded under.
LEDGER_KIND = "wrist"

#: What a search from every way round needs before its answer is taken for the hand's orientation: this many
#: clicks over this many frames. Fewer are matched by a hand turned another way. It is not what a pass needs.
_MIN_FRAMES_TO_SEARCH = 3
_MIN_CLICKS_TO_SEARCH = 8

# What a hand's fit needs to pass, and so to be installed. Every figure was chosen on 40176 synthetic fits with
# known truth: takes of one pose to five and of one pose wandering, clicks 1, 3 and 8 px off, 3 to 40 labelled
# frames, three cameras, and sessions with one frame of misplaced clicks. 5065 of them were more than 1 cm off
# at the fingertips. This rule passes none of those (worst passing 7.2 mm); 8 clicks over 3 frames held within
# 8 mm passed 384.
#: Frames a hand is clicked on. A fit of fewer can match every click and be centimeters off, and a frame left
#: out of fewer leaves too little to predict it from.
MIN_FRAMES_TO_TRUST = 5
#: Clicks a hand has in all: fewer than two a frame hold its six unknowns by a thread.
MIN_CLICKS_TO_TRUST = 8
#: How differently the frames must show the hand turned, in degrees (``FitResult.view_turn_deg``). Takes of one
#: pose stay under 7 and takes of two or more start at 28. Of the fits on five frames or more, 26% were over
#: 1 cm off under 9 degrees, 11% from 9 to 15, 5% from 15 to 28 and 2% above. Unlike the next figure it rests
#: on no model of how far off clicks are.
MIN_VIEW_TURN_DEG = 15.0
#: How loosely a fit's clicks may hold its fingertips, one predicted standard deviation in millimeters
#: (``FitResult.fingertip_sigma_m``). A fit landed up to 3.6 times its figure from the truth: at 3 the worst
#: passing fit is 7.2 mm off; at 3.5 one passes 10.4 mm off, and at 4 two, the worst 13.4 mm.
MAX_FINGERTIP_SIGMA_MM = 3.0
#: How far off a fit may predict the clicks of frames left out of it (``FitResult.held_out_px``), as a share of
#: the picture's longer side: 12.8 px in a picture 1280 wide. Clicks 3 px off were predicted within 6.4 px in 99
#: fits of 100; one frame of misplaced clicks among five or six was predicted further off in 39 to 76 of 100.
_MAX_HELD_OUT_SHARE = 0.01
#: The rule an install is held to (``_unmet``), as the installed file states it. The file keeps the first 300
#: characters of it (``provenance.stamp``), so it is kept shorter than that.
INSTALL_RULE = (
    f"Wrist offsets install once each fitted hand has {MIN_CLICKS_TO_TRUST}+ clicks on {MIN_FRAMES_TO_TRUST}+ "
    f"frames showing it turned {MIN_VIEW_TURN_DEG:g}+ degrees apart (RMS), one answer only, no stop at the "
    f"translation limit, fingertips held within {MAX_FINGERTIP_SIGMA_MM:g} mm (1 sigma), and left-out frames "
    f"predicted and its clicks matched within {_MAX_HELD_OUT_SHARE:.0%} of the picture's longer side."
)
#: The RMS above which an offset is taken not to explain its clicks, as a share of the picture's longer side.
#: In the same measurements a fit left on a wrong orientation kept more than this, and a sound one less.
_POOR_RMS_SHARE = 0.01

#: What a carefully placed click is taken to be off by, as a share of the picture's longer side: about five
#: pixels in a picture 1280 wide. A second answer to a hand's clicks counts as one when it leaves no more than
#: this, or no more than half as much again as the chosen answer. On the mock operator's motion, which shows
#: each hand from one side throughout, the tilted second answer left 11 px against 4 px for the true one, and
#: is not taken for one; clicks on a single frame left their second answer 3 to 5 px, and are.
_CLICK_ERROR_SHARE = 0.004

#: The word a hand's fit is shown with: ``PASS`` for one that meets every requirement and may be installed,
#: ``REVIEW`` for one that does not.
PASS, REVIEW = "pass", "review"
#: What a fit that does not pass still needs, in the order the requirements are looked at: one short sentence
#: each on what to do, with ``{hand}`` where the hand is named. The page shows it under the hand, said of
#: "this hand"; beside Install it names the hand.
_NEEDS_NEARER = (
    "The fit of {hand} stopped at the furthest offset this tool fits: strap the controller nearer the wrist and "
    "record again."
)
_NEEDS_ONE_ANSWER = (
    "Click {hand} on frames where it is turned differently: these clicks fit it turned another way as well."
)
#: Said in its place of a hand that also has fewer frames than a pass needs: over a few frames a second answer
#: is the usual case, and the frames still to click are what cures it, if they show the hand turned differently.
_NEEDS_FRAMES_TURNED = (
    "Click {hand} on {count} more {frames} where it is turned differently: so far these clicks fit it turned "
    "another way as well."
)
_NEEDS_FRAMES = "Click {hand} on {count} more {frames}."
_NEEDS_CLICKS = "Click {count} more {fingertips} of {hand}."
_NEEDS_TURN = "Click {hand} on frames where it is turned differently."
_NEEDS_HOLD = "Click {hand} on more frames where it is held differently (turned, tilted, nearer, farther)."
#: Said in place of the two sentences that ask for other frames, of a hand whose frames differ enough already.
_NEEDS_FINGERTIPS = "Click more fingertips of {hand} on the frames already clicked."
_NEEDS_PREDICTION = (
    "Check the clicks on {hand}, starting with frame {frame}: the other frames put its fingertips elsewhere."
)
_NEEDS_MATCH = (
    "Check for a click on the wrong fingertip of {hand}, and that the controller axes follow the controllers."
)
#: Said of a fit that meets every figure and whose clicks were never searched for a second answer.
_NEEDS_SEARCH = "Fit {hand} again: whether these clicks fit it turned another way as well was not tested."
#: The name of the requirement that holds a fit one of whose figures is not a number: no figure of the fit's.
_NO_FIGURE = "figures"
#: How a sentence names the hand under that hand's own name.
_THIS_HAND = "this hand"

#: Fingertips are clicked on the kept frames, so they are compressed lightly.
_JPEG_QUALITY = 90

_NO_OPERATOR = "Enter an operator name before installing"
#: Why a session that started from the installed offsets and has fitted no hand installs nothing.
_NOTHING_FITTED = "Fit a hand first"
#: Said in the session's warnings of installed offsets the fit does not begin from; ``problem`` is why.
_UNTRUSTED_OFFSETS = "{problem}. The fit does not start from that file, and installing replaces it."
#: Said of a file whose offsets of this tool are there and cannot be read: only they are replaced.
_MALFORMED_OFFSETS = (
    "{problem}. The fit does not start from that file's offsets, and installing replaces them; what else the "
    "file holds is kept."
)
#: Said of a file that holds none of this tool's offsets: another tool's file, which an install adds to.
_NO_OFFSETS_YET = (
    f"{WRIST_OFFSETS} holds no offsets of this tool yet, so the fit starts from the nominal mounting. "
    "Installing adds them and keeps what else the file holds."
)
#: Said of a file that holds this tool's offset for one hand only; ``side`` is that hand.
_ONE_HAND_ONLY = (
    f"{WRIST_OFFSETS} holds this tool's offset for the {{side}} hand only, so the fit starts from the nominal "
    "mounting for both hands. Installing replaces that offset and keeps what else the file holds."
)
#: Said of installed offsets that state another correction between controller and wrist than this software's:
#: a sound file this software would read as other wrists, so nothing of it is taken.
_OTHER_CORRECTION = (
    f"{WRIST_OFFSETS} was made with another correction between the controller and the wrist than this software "
    "uses, so the fit starts from the nominal mounting and not from that file. Installing replaces it, and the "
    "file it replaces is kept in the archive."
)
_UNKEPT_OPERATOR = (
    f"The operator name is longer than {station_store.MAX_OPERATOR_LENGTH} characters or holds a character the "
    "calibration log cannot keep. Enter the name again."
)
_ALREADY_PREPARING = "a session is already being prepared"
_BUSY = "a fit or an install of this session is still running; try again in a moment"
_NO_SUCH_SAMPLE = "there is no such sample in this session"
_NOT_TURNED_INSTALLED = (
    "This hand starts from the offsets installed on this station, which are not turned by hand. Fit it to move it."
)
_NOT_TURNED_FITTED = "This hand has been fitted. Reset to turn it by hand."
_HEADSET_CHANGED = "The headset calibration changed since this session was prepared. Prepare the frames again."
_OFFSETS_CHANGED = "The installed wrist offsets changed since this session was prepared. Prepare the frames again."
_TAKE_CHANGED = (
    "The take this session was prepared from has changed or is gone. Prepare the frames of a take again."
)
_DIRECTORY_CHANGED = "The calibration directory changed since this session was prepared. Prepare the frames again."
#: Said of a preparation and of a fit that stood aside for a take, before it began or part of the way through.
BUILD_STOOD_ASIDE = "A take is starting, so the frames were not prepared. Prepare them again once it has ended."
FIT_STOOD_ASIDE = "A take is starting, so nothing was fitted. Fit again once it has ended."

#: One build at a time in the whole process: the station is one place with one labelling session, and a
#: second decode of a take's video would only slow the first.
_BUILDING = threading.Lock()


@dataclasses.dataclass(frozen=True)
class _HandFit:
    """One hand's last fit in a session, with how many frames its clicks were spread over."""

    result: FitResult
    #: Distinct frames among the hand's clicks, in frames where its glove gave a pose.
    frames: int
    #: Whether these very clicks were searched from many starts for a second answer. A fit from one start
    #: compares its answer with itself, so its ``ambiguous`` says nothing and it is never taken for unique.
    tested: bool = False

    @property
    def searchable(self) -> bool:
        """Whether the fit rests on enough clicks over enough frames for a search to settle the hand's
        orientation. Less than a pass needs: a search that waited for a pass would leave a hand drawn the
        wrong way round through the frames in between."""
        return self.result.n_clicks >= _MIN_CLICKS_TO_SEARCH and self.frames >= _MIN_FRAMES_TO_SEARCH

    @property
    def held_out_px(self) -> float | None:
        """How far off the fit predicts frames left out of it, in pixels; None when none could be left out."""
        return None if self.result.held_out_px >= NOT_HELD_OUT_PX else float(self.result.held_out_px)


def _fit_figures(fit: _HandFit | None) -> dict[str, Any] | None:
    """What one hand's install was held against, for the installed file to state; None for a hand whose
    offset was not fitted in this session and is the one the station already had. Whether the clicks had a
    second answer is not among the figures: a fit that has one is never installed."""
    if fit is None:
        return None
    # Plain numbers: the fit's own may be array scalars, which a JSON file cannot hold. Rounded to what a
    # reader can use: a hundredth of a pixel, a tenth of a millimeter and of a degree.
    return {
        "rms_px": round(float(fit.result.rms_px), 2),
        "clicks": int(fit.result.n_clicks),
        "frames": int(fit.frames),
        "at_translation_limit": bool(fit.result.at_translation_limit),
        "fingertip_sigma_mm": round(1000.0 * float(fit.result.fingertip_sigma_m), 1),
        "view_turn_deg": round(float(fit.result.view_turn_deg), 1),
        "held_out_px": None if fit.held_out_px is None else round(fit.held_out_px, 2),
    }


@dataclasses.dataclass(frozen=True)
class _Settled:
    """What a search from many starts found one answer to. It vouches for a later fit from one start only
    when that fit is given all three: other clicks, other weights or another start were not searched."""

    #: The hand's clicks, pixel included.
    clicks: frozenset[Click]
    #: The ones among them weighed as earlier clicks.
    earlier: frozenset[ClickKey]
    #: Where the search left the hand, which is where a fit it vouches for starts.
    offset: WristOffset

    @classmethod
    def of(cls, side: str, clicks: Sequence[Click], earlier: set[ClickKey], offset: WristOffset) -> "_Settled":
        """One hand's part of a fit's clicks and weights, with the offset the fit starts from or ends at."""
        mine = frozenset(click for click in clicks if click[1] == side)
        return cls(mine, frozenset(key for key in earlier if key[1] == side), offset)


@dataclasses.dataclass(frozen=True)
class _Progress:
    """Where a session's fit stands. Replaced whole, so a reader on another thread never sees half a change."""

    offsets: Mapping[str, WristOffset]
    #: Hand -> its last fit in this session, None before one.
    fits: Mapping[str, _HandFit | None]
    #: The clicks each hand's last fit was given, pixel included; the next fit weighs the ones sent again
    #: unchanged as earlier ones.
    used: frozenset[Click]
    #: Hands whose orientation a search from many starts has settled in this session, over enough clicks and
    #: frames (``_MIN_CLICKS_TO_SEARCH``, ``_MIN_FRAMES_TO_SEARCH``) and with one answer.
    settled: Mapping[str, _Settled]
    #: Whether these offsets are the ones this session wrote to the station's file.
    installed: bool


class InstalledUnlogged(CalibrationRefusal):
    """The session's offsets went in as the station's file and the calibration log could not be updated. They
    are installed, whatever the request came to: the caller ends the batch as after any install."""


def _digest(path: Path) -> str | None:
    """The hash of a file's content, or None when it cannot be read.

    The content and not the modification time: a file put back from the history keeps an old time.
    """
    try:
        return file_sha256(path)
    except OSError:
        return None


def _take_digest(episode_dir: Path, camera: str) -> str | None:
    """What tells one take from another cheaply: the hash of its head camera's frame times and of what its
    own records say was done to that camera's video, which is the camera a corrected take is looked through.
    None when the take, that camera in it or those records cannot be read."""
    try:
        times = CalibrationTake(episode_dir).camera_times(camera)
        applied = recorded_rectification(episode_dir, camera)
    except Exception:
        # A take that is gone or damaged raises whatever its reader met; any of it means the same here.
        logger.info("A take's frame times or its records could not be read to tell it by", exc_info=True)
        return None
    told = hashlib.sha256(times.tobytes())
    # As JSON text with its keys in order: the same record reads the same however its file is laid out.
    told.update(json.dumps(applied, sort_keys=True).encode())
    return told.hexdigest()


@dataclasses.dataclass(frozen=True)
class _Sources:
    """What a session was built from, as it was then, so that a later change to any of it can be told."""

    calibration_dir: Path
    #: Calibration file -> the hash of its content, None for one that was not there. The wrist-offset file
    #: is among them whatever the fit started from: an install replaces it, so one that appeared or changed
    #: since is a calibration the operator was not told this install replaces.
    files: Mapping[str, str | None]
    episode_dir: Path
    camera: str
    take: str | None

    def changed(self) -> str | None:
        """What is no longer as the session read it, as a sentence for the operator, or None. Reads files."""
        # A file that is gone has no hash, which is a change like any other.
        for name, digest in self.files.items():
            if _digest(self.calibration_dir / name) != digest:
                return _OFFSETS_CHANGED if name == WRIST_OFFSETS else _HEADSET_CHANGED
        # A take is written once, so other frame times or another record under its name are another take's.
        if _take_digest(self.episode_dir, self.camera) != self.take:
            return _TAKE_CHANGED
        return None

    def rewritten(self, name: str) -> _Sources:
        """These sources after the session itself replaced the file ``name``, when it is one they hold."""
        # A session that never held the file has nothing to compare it with afterwards either.
        if name not in self.files:
            return self
        return dataclasses.replace(self, files={**self.files, name: _digest(self.calibration_dir / name)})


def sample_count(raw: Any) -> int:
    """How many frames to sample, from a request's ``samples``; absent or null means the default.

    Anything but a whole number in range is refused as malformed (400).
    """
    if raw is None:
        return DEFAULT_SAMPLES
    # A bool is an int to Python, and True frames is not a count.
    if type(raw) is not int or not MIN_SAMPLES <= raw <= MAX_SAMPLES:
        raise CalibrationRefusal(400, f"samples must be a whole number from {MIN_SAMPLES} to {MAX_SAMPLES}")
    return raw


def _whole(value: Any, limit: int) -> bool:
    """Whether a JSON value is a whole number below ``limit`` and not negative; a bool is not a number."""
    return type(value) is int and 0 <= value < limit


def _near_picture(value: Any, extent: int) -> bool:
    """Whether a JSON value is a pixel coordinate on, or within one picture of, an axis ``extent`` long.

    The range also rejects NaN and the infinities, which compare false, and numbers so large that squaring
    their distance to a fingertip would overflow the fit.
    """
    return type(value) in (int, float) and -extent <= value <= 2 * extent


def parse_clicks(raw: Any, n_samples: int, image_size_wh: tuple[int, int]) -> list[Click]:
    """The click list of a fit request as the library's clicks; what is wrong with it is refused (400).

    A click names a sample of the session, a hand, a finger by its index in ``FINGERS`` and the pixel
    ``u, v`` where that fingertip really is. No fingertip may be clicked twice.
    """
    if not isinstance(raw, list):
        raise CalibrationRefusal(400, "clicks must be a list")
    # Each fingertip of each hand in each frame can be clicked once, so a longer list repeats itself; it is
    # refused before any of it is looked at.
    most = n_samples * len(SIDES) * len(FINGERS)
    if len(raw) > most:
        raise CalibrationRefusal(400, f"clicks may hold at most {most} entries, one per fingertip")
    width, height = image_size_wh
    clicks: list[Click] = []
    seen: set[ClickKey] = set()
    for position, entry in enumerate(raw):
        where = f"clicks[{position}]"
        if not isinstance(entry, dict):
            raise CalibrationRefusal(400, f"{where} must be an object")
        sample, side, finger = entry.get("sample"), entry.get("side"), entry.get("finger")
        if not _whole(sample, n_samples):
            raise CalibrationRefusal(400, f"{where}: sample must be a whole number from 0 to {n_samples - 1}")
        # Compared as text: a list or an object here must be refused, not looked up.
        if not isinstance(side, str) or side not in SIDES:
            raise CalibrationRefusal(400, f"{where}: side must be left or right")
        if not _whole(finger, len(FINGERS)):
            raise CalibrationRefusal(400, f"{where}: finger must be a whole number from 0 to {len(FINGERS) - 1}")
        u, v = entry.get("u"), entry.get("v")
        if not (_near_picture(u, width) and _near_picture(v, height)):
            raise CalibrationRefusal(400, f"{where}: u and v must be a pixel in or near the picture")
        # Two answers for one fingertip would both pull on the fit; the page keeps only the latest.
        key = (sample, side, finger)
        if key in seen:
            raise CalibrationRefusal(400, f"{where} repeats an earlier click on the same fingertip")
        seen.add(key)
        clicks.append((sample, side, finger, float(u), float(v)))
    return clicks


def _hands(sides: Sequence[str]) -> str:
    """How a sentence names the hands it is about."""
    return "both hands" if len(sides) == len(SIDES) else f"the {sides[0]} hand"


class GloveOffsetSession:
    """One take's sampled frames and the offsets being fitted to the fingertips clicked in them.

    Reads answer from memory and are safe from any thread; ``stale_reason`` alone looks at files. ``fit``,
    ``turn``, ``reset`` and ``install`` exclude one another: each is refused (409) while another is running.
    """

    def __init__(
        self,
        *,
        take: str,
        samples: Sequence[HandSample],
        frames: Sequence[bytes],
        image_size_wh: tuple[int, int],
        start: str,
        start_offsets: Mapping[str, WristOffset],
        sources: _Sources,
        camera_lag_s: float,
        rectified: bool = False,
        model: str = PINHOLE,
        warnings: Sequence[str] = (),
    ) -> None:
        """A session over ``samples``, each with its frame as JPEG bytes in ``frames``.

        ``take`` is the take as the page names it, ``start`` says where ``start_offsets`` came from,
        ``sources`` is what all of it was read from, the station directory the fitted offsets are installed
        into among it, and ``camera_lag_s`` is the lag of the camera's pictures the samples' tracking was
        read under. ``rectified`` and ``model`` say which camera the samples project with: the corrected
        one of a take recorded corrected, and its lens model. ``warnings`` are sentences the operator reads
        before the first click: what the take or the station's files give reason to doubt.
        """
        # Random, so a page holding the id of a session that was replaced cannot name its successor.
        self._id = secrets.token_hex(8)
        self._take = take
        self._samples = tuple(samples)
        self._frames = tuple(frames)
        self._image_size_wh = image_size_wh
        self._start = start
        self._sources = sources
        self._camera = {"rectified": rectified, "model": model}
        self._warnings = tuple(warnings)
        self._stale: str | None = None
        # The calibration directory as the last request named it; the session belongs to the one it was
        # built from.
        self._directory = sources.calibration_dir
        # Held to look at the sources and to replace one of them, so no look falls between an install's
        # write and the session taking note of it.
        self._looking = threading.Lock()
        self._camera_lag_s = camera_lag_s
        self._poor_rms_px = _POOR_RMS_SHARE * max(image_size_wh)
        self._max_held_out_px = _MAX_HELD_OUT_SHARE * max(image_size_wh)
        self._click_error_px = _CLICK_ERROR_SHARE * max(image_size_wh)
        # Kept as it is, to go back to on a reset.
        self._initial = _Progress(dict(start_offsets), {side: None for side in SIDES}, frozenset(), {}, False)
        self._progress = self._initial
        self._changing = threading.Lock()

    @property
    def id(self) -> str:
        """What tells this session from the one that replaces it; a change that names another is refused."""
        return self._id

    @property
    def camera(self) -> str:
        """The camera the hands were labelled in: the take's head camera, which an install is held to."""
        return self._sources.camera

    def _unmet(self, fit: _HandFit) -> tuple[str, str] | None:
        """The first requirement of a pass that one hand's fit does not meet, or None for a fit that passes: the
        one rule the grade and the install go by. A requirement is given as its name, which is the name of the
        fit's figure it is held against (``_fit_shown``), and a sentence on what to do that has ``{hand}``
        where the hand is named.

        A fit passes when it did not stop at the furthest offset the tool fits, has no second answer, rests on
        enough clicks over enough frames that show the hand turned differently enough, is held by its clicks
        to within ``MAX_FINGERTIP_SIGMA_MM``, predicts frames left out of it within ``_MAX_HELD_OUT_SHARE``,
        leaves its own clicks no further off than a sound fit does, and had these clicks searched for a
        second answer.
        """
        result = fit.result
        # Every test below holds a figure that exceeds its limit, and one that is not a number exceeds nothing:
        # it is held here, as a fit that says nothing of its clicks. No frame to leave out is a figure.
        figures = [result.rms_px, result.fingertip_sigma_m, result.view_turn_deg]
        figures += [] if result.held_out_px == NOT_HELD_OUT_PX else [result.held_out_px]
        if not all(math.isfinite(figure) for figure in figures):
            return _NO_FIGURE, _NEEDS_MATCH
        # The nearest offset allowed, not the one the clicks ask for: nothing clicked here cures it.
        if result.at_translation_limit:
            return "at_translation_limit", _NEEDS_NEARER
        # Frames that differ enough with under two clicks each: one fingertip a frame leaves the hand free to
        # turn about it, and more such frames would not hold it. More fingertips on the same frames do.
        thin = result.view_turn_deg >= MIN_VIEW_TURN_DEG and result.n_clicks < 2 * fit.frames
        # Said ahead of the counts: it names what is wrong with the clicks, and more of the same would not help.
        # The frames a pass still needs, for the two sentences that count them.
        count = MIN_FRAMES_TO_TRUST - fit.frames
        frames = "frame" if count == 1 else "frames"
        if result.ambiguous and thin:
            return "ambiguous", _NEEDS_FINGERTIPS
        if result.ambiguous and count > 0:
            # The same requirement, and the sentence says the count as well: the other hand is told "N more
            # frames" on the same frames, and this one needs as many, turned differently.
            return "ambiguous", _NEEDS_FRAMES_TURNED.format(hand="{hand}", count=count, frames=frames)
        if result.ambiguous:
            return "ambiguous", _NEEDS_ONE_ANSWER
        # An error near zero over a few frames says nothing: a wrong offset matches those too.
        if count > 0:
            return "frames", _NEEDS_FRAMES.format(hand="{hand}", count=count, frames=frames)
        if result.n_clicks < MIN_CLICKS_TO_TRUST:
            count = MIN_CLICKS_TO_TRUST - result.n_clicks
            fingertips = "fingertip" if count == 1 else "fingertips"
            return "clicks", _NEEDS_CLICKS.format(hand="{hand}", count=count, fingertips=fingertips)
        # Frames of one pose leave the wrist free to slide and the hand to roll, however many they are.
        if result.view_turn_deg < MIN_VIEW_TURN_DEG:
            return "view_turn_deg", _NEEDS_TURN
        # A small error over clicks that do not hold the hand says the clicks are matched, not that it is placed.
        if 1000.0 * result.fingertip_sigma_m > MAX_FINGERTIP_SIGMA_MM:
            return "fingertip_sigma_mm", _NEEDS_FINGERTIPS if thin else _NEEDS_HOLD
        # Held by its own clicks and wrong about a frame it was not given: some click is not on its fingertip.
        if result.held_out_px > self._max_held_out_px and result.held_out_frame is not None:
            # The page counts frames from one.
            return "held_out_px", _NEEDS_PREDICTION.format(hand="{hand}", frame=result.held_out_frame + 1)
        # With no frame to name, the same doubt in the words of a fit that does not match its own clicks.
        if result.held_out_px > self._max_held_out_px:
            return "held_out_px", _NEEDS_MATCH
        if result.rms_px > self._poor_rms_px:
            return "rms_px", _NEEDS_MATCH
        # Last: a fit with enough clicks to pass is searched, so this holds only one whose search was declined.
        if not fit.tested:
            return "ambiguous", _NEEDS_SEARCH
        return None

    def _install_blocker(self, progress: _Progress) -> str | None:
        """Why the offsets may not be installed yet, or None when they may: a hand that has no offset to
        install, a session that has fitted nothing over the installed offsets it started from, or what each
        fitted hand still needs to pass."""
        fits = progress.fits
        # Offsets read from the station's file were fitted once already; a hand left at the nominal never was.
        unfitted = [side for side in SIDES if fits[side] is None]
        if self._start == START_NOMINAL and unfitted:
            return f"Fit {_hands(unfitted)} first"
        # Started from the station's file with no hand fitted here: the offsets are that file's own, and an
        # install would write the same file again and log it as a calibration nobody made.
        if len(unfitted) == len(SIDES):
            return _NOTHING_FITTED
        # Each hand that does not pass, with the same sentence that stands under it, naming the hand.
        needed = [(side, self._unmet(fits[side])) for side in SIDES if fits[side] is not None]
        sentences = [unmet[1].format(hand=f"the {side} hand") for side, unmet in needed if unmet is not None]
        return " ".join(sentences) or None

    def _grade(self, fit: _HandFit) -> tuple[str, str | None, str | None]:
        """The word for one hand's fit, and for the word ``REVIEW`` what it still needs, as a sentence, and the
        name of the requirement that holds it."""
        unmet = self._unmet(fit)
        return (PASS, None, None) if unmet is None else (REVIEW, unmet[1].format(hand=_THIS_HAND), unmet[0])

    def _fit_shown(self, fit: _HandFit) -> dict[str, Any]:
        """One hand's fit as the summary carries it: its error, what it rests on, and the word for it."""
        grade, review, held_by = self._grade(fit)
        return {
            "rms_px": fit.result.rms_px,
            "clicks": fit.result.n_clicks,
            "frames": fit.frames,
            "at_translation_limit": fit.result.at_translation_limit,
            # Whether the clicks fit the hand turned another way as well; the review sentence says so in words.
            "ambiguous": fit.result.ambiguous,
            # How far the fingertips may lie from where the fit puts them, in millimeters: how loosely the
            # clicks hold the offset. Shown beside the fit, so the operator sees it fall as clicks are added.
            "fingertip_sigma_mm": round(1000.0 * fit.result.fingertip_sigma_m, 1),
            # How differently the clicked frames show the hand: turned, in degrees, and farthest over nearest.
            "view_turn_deg": round(fit.result.view_turn_deg, 1),
            "view_distance_ratio": round(fit.result.view_distance_ratio, 2),
            # How far off the fit predicts frames left out of it, and the frame to look at first, as the
            # session numbers its samples; null for clicks on one frame, which leave nothing to leave out.
            "held_out_px": None if fit.held_out_px is None else round(fit.held_out_px, 2),
            "held_out_frame": fit.result.held_out_frame,
            "grade": grade,
            # The one sentence on what the fit still needs; None for one that passes.
            "review": review,
            # Which requirement that sentence is about, by the name of the figure above it is held against
            # (``rms_px`` to ``held_out_px``; ``_NO_FIGURE`` for a fit with a figure that is not a number): the
            # page shows that figure on the hand's face. None for a fit that passes.
            "held_by": held_by,
        }

    def summary(self) -> dict[str, Any]:
        """The session as the page and the calibration overview show it, as JSON values; from memory."""
        # Read once: a fit on another thread replaces the progress whole, never in part.
        progress = self._progress
        # A session known to be over offers no install, and says why where the page shows the reason.
        blocker = self._stale or self._install_blocker(progress)
        return {
            "id": self._id,
            "take": self._take,
            "samples": len(self._samples),
            "image_size_wh": list(self._image_size_wh),
            "fingers": list(FINGERS),
            "bones": [list(bone) for bone in BONES],
            "start": self._start,
            # The hands an operator may still turn by hand, and the quarter turns there are (``turn``).
            "turnable": [side for side in SIDES if self._turn_refusal(side, progress) is None],
            "turns": list(QUARTER_TURNS),
            # Rounded to a microsecond, so a lag stored in seconds does not show its binary tail.
            "camera_lag_ms": round(self._camera_lag_s * 1000.0, 3),
            # Which description of the head camera the hands are projected with.
            "camera": dict(self._camera),
            # What the operator should know before clicking; nothing here stops a fit.
            "warnings": list(self._warnings),
            "offsets": {
                side: {"rot_deg": list(offset.rot_deg), "trans_m": list(offset.trans_m)}
                for side, offset in progress.offsets.items()
            },
            "fits": {side: None if fit is None else self._fit_shown(fit) for side, fit in progress.fits.items()},
            # The error above which a fit does not pass, in pixels of this session's pictures.
            "review_above_rms_px": self._poor_rms_px,
            # How loosely a fit's clicks may hold its fingertips and still be installed, in millimeters.
            "install_within_fingertip_mm": MAX_FINGERTIP_SIGMA_MM,
            # Everything a hand's fit needs to pass, for the page to show beside each fit's own figures.
            "pass_needs": {
                "frames": MIN_FRAMES_TO_TRUST,
                "clicks": MIN_CLICKS_TO_TRUST,
                "view_turn_deg": MIN_VIEW_TURN_DEG,
                "fingertip_sigma_mm": MAX_FINGERTIP_SIGMA_MM,
                "held_out_px": self._max_held_out_px,
            },
            "install": {"allowed": blocker is None, "reason": blocker},
            "installed": progress.installed,
            # As last looked at: the files are not read to answer a summary.
            "stale": self._stale,
        }

    def stale_reason(self, calibration_dir: Path | None = None) -> str | None:
        """Why this session can no longer be fitted or installed, or None while it can: the head camera's
        calibration, the station's wrist-offset file, the take or the calibration directory is not what it
        was built from. ``calibration_dir`` is the calibration directory as it is now; without it the directory
        last named stands.

        Reads the files again, so it is for a worker thread; the summary repeats the last answer.
        """
        with self._looking:
            return self._look(calibration_dir)

    def _look(self, calibration_dir: Path | None) -> str | None:
        """Look at what the session was built from and keep the answer; the caller holds ``_looking``."""
        if calibration_dir is not None:
            self._directory = calibration_dir
        # The offsets were fitted through the head-camera calibration in one directory and belong beside it.
        moved = self._directory != self._sources.calibration_dir
        self._stale = _DIRECTORY_CHANGED if moved else self._sources.changed()
        return self._stale

    def _refuse_if_stale(self, calibration_dir: Path | None) -> None:
        """Refuse (409) a change to a session whose sources have changed under it; the caller holds
        ``_looking``."""
        reason = self._look(calibration_dir)
        if reason is not None:
            raise CalibrationRefusal(409, reason)

    def _checked(self, index: int) -> int:
        """``index`` when it names a sample of this session; refused (404) otherwise."""
        if not 0 <= index < len(self._samples):
            raise CalibrationRefusal(404, _NO_SUCH_SAMPLE)
        return index

    def sample(self, index: int) -> dict[str, Any]:
        """One sampled frame for the page: which frame of the take it is, and what to draw over it now."""
        sample = self._samples[self._checked(index)]
        # Drawn under the offsets as they stand, so the page sees a fit by asking again.
        return {
            "index": index,
            "frame_index": sample.frame_index,
            "overlay": overlay(sample, self._progress.offsets),
        }

    def frame(self, index: int) -> bytes:
        """One sampled frame as recorded, as JPEG bytes."""
        return self._frames[self._checked(index)]

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        """Hold the session for one change, or refuse (409) while another change is running."""
        # Never waited for: a fit can take seconds, and a change queued behind it would land on offsets
        # the operator has not seen.
        if not self._changing.acquire(blocking=False):
            raise CalibrationRefusal(409, _BUSY)
        try:
            yield
        finally:
            self._changing.release()

    def _fit_hand(
        self, side: str, clicks: Sequence[Click], progress: _Progress, earlier: set[ClickKey]
    ) -> _HandFit | None:
        """Fit one hand to its clicks from where it stands, or None when the library declines the hand.

        One start cannot cross a half turn, and many starts over a few clicks can turn a good offset to a
        wrong one that suits those clicks. So a hand at the nominal is searched for at every fit until a search has
        settled it; a hand with installed offsets is fitted from them, and searched for once its clicks are
        enough to; and a settled hand is searched for again when the fit is not the one its search vouches
        for (``_Settled``), or when it cannot explain its clicks. At most two fits a hand.
        """
        settled_on = progress.settled.get(side)
        # The nominal says nothing of this station's mounting, so there is no good offset for a search to lose.
        start, searched = progress.offsets[side], settled_on is None and self._start == START_NOMINAL

        def fitted(many_starts: bool) -> FitResult | None:
            """The library's fit of this hand from where it stands, from one start or from many."""
            # A second answer is held against what clicks are off by, not against the error a fit may have.
            return optimize(
                self._samples,
                clicks,
                side,
                start,
                earlier=earlier,
                multi_start=many_starts,
                click_error_px=self._click_error_px,
            )

        result = fitted(searched)
        if result is None:
            return None
        # One start compares its answer with itself: it is known to be the only one just when a search of
        # these very clicks and weights found no other and left the hand where this fit started.
        vouched = _Settled.of(side, clicks, earlier, start) == settled_on
        # The frames are the ones the fit says its clicks lie on: a click it left out brings no frame.
        fit = _HandFit(result, result.n_frames, searched or vouched)
        # Installed offsets may be for another mounting than the take's, a search can settle on a wrong
        # orientation when its frames show one pose, and other clicks than the settled ones may have a second
        # answer: enough clicks say so, and only they may.
        if not searched and fit.searchable and (not fit.tested or result.rms_px > self._poor_rms_px):
            # The search starts from the offset just tried as well, so it is never the worse of the two. One
            # the library declines leaves the fit from one start standing, as untested as it was.
            again = fitted(True)
            if again is not None:
                fit = _HandFit(again, again.n_frames, True)
        return fit

    def fit(
        self,
        raw_clicks: Any,
        calibration_dir: Path | None = None,
        take_coming: Callable[[], bool] = lambda: False,
    ) -> dict[str, Any]:
        """Fit each hand to the clicks sent and return the summary; blocking, for a worker thread.

        ``raw_clicks`` is the request's whole click list, which the page owns, and ``calibration_dir`` the
        calibration directory as it is now. A hand the library declines for having fewer than three usable
        clicks keeps its offset and its earlier fit. Refused (409) once what the session was built from has
        changed, and, leaving the session as it was, once ``take_coming`` says a take is starting: it is
        asked from this thread before each hand.
        """
        clicks = parse_clicks(raw_clicks, len(self._samples), self._image_size_wh)
        with self._exclusive():
            with self._looking:
                self._refuse_if_stale(calibration_dir)
            progress = self._progress
            offsets, fits = dict(progress.offsets), dict(progress.fits)
            used, settled = set(progress.used), dict(progress.settled)
            # Earlier only as the last fit was given it: a click placed again elsewhere, or placed afresh
            # after the page's list was emptied, is a new one and weighs as one.
            earlier = {click[:3] for click in clicks if click in progress.used}
            fitted = False
            for side in SIDES:
                # A fit competes with a take for the processor. Between hands nothing is half done: the
                # progress is replaced whole below, or not at all.
                if take_coming():
                    raise CalibrationRefusal(409, FIT_STOOD_ASIDE)
                fit = self._fit_hand(side, clicks, progress, earlier)
                # Too few usable clicks for this hand: it keeps what it had.
                if fit is None:
                    continue
                offsets[side], fits[side], fitted = fit.result.offset, fit, True
                mine = {click for click in clicks if click[1] == side}
                # A search over enough clicks and frames has found the hand's orientation; over fewer, or
                # over clicks with a second answer, one that suits those clicks, and the next fit looks again.
                # A fit the search vouched for stays vouched for from where it ended.
                if fit.tested and fit.searchable and not fit.result.ambiguous:
                    settled[side] = _Settled.of(side, clicks, earlier, fit.result.offset)
                # Only this hand's remembered clicks are replaced: the other hand's stand until it is
                # fitted again.
                used = {click for click in used if click[1] != side} | mine
            # Offsets that moved are no longer the ones in the station's file.
            self._progress = _Progress(offsets, fits, frozenset(used), settled, progress.installed and not fitted)
        return self.summary()

    def _turn_refusal(self, side: str, progress: _Progress) -> str | None:
        """Why a hand may not be turned by hand, or None while it may: only a hand that starts from no
        installed offsets and has not been fitted is where the nominal, and nothing better, put it."""
        if self._start != START_NOMINAL:
            return _NOT_TURNED_INSTALLED
        return None if progress.fits[side] is None else _NOT_TURNED_FITTED

    def turn(self, side: Any, about: Any) -> dict[str, Any]:
        """Turn one hand a quarter turn in place, for an operator who sees it drawn the wrong way round
        before any fit; the summary. ``about`` is one of ``wrist_offset.QUARTER_TURNS``.

        The turn becomes part of where the session starts, so a reset keeps it. Refused (400) for a hand or
        a turn there is none of, and (409) for a hand that starts from installed offsets or is fitted.
        """
        # Compared as text: a list or an object here must be refused, not looked up.
        if not isinstance(side, str) or side not in SIDES:
            raise CalibrationRefusal(400, "side must be left or right")
        if not isinstance(about, str) or about not in QUARTER_TURNS:
            raise CalibrationRefusal(400, f"about must be one of: {', '.join(QUARTER_TURNS)}")
        with self._exclusive():
            progress = self._progress
            refusal = self._turn_refusal(side, progress)
            if refusal is not None:
                raise CalibrationRefusal(409, refusal)
            offset = turned(progress.offsets[side], about)
            self._progress = dataclasses.replace(progress, offsets={**progress.offsets, side: offset})
            # Where the operator put the hand is where the session starts from: a reset goes back to it.
            self._initial = dataclasses.replace(self._initial, offsets={**self._initial.offsets, side: offset})
        return self.summary()

    def reset(self) -> dict[str, Any]:
        """Go back to the starting offsets, forgetting every fit and the clicks they used; the summary."""
        with self._exclusive():
            self._progress = self._initial
        return self.summary()

    def install(self, operator: Any, calibration_dir: Path) -> dict[str, Any]:
        """Write the offsets as the station's wrist-offset file and return the summary; blocking.

        ``calibration_dir`` is the calibration directory as it is now. Refused (409) when it is not the one
        the session was built from, once what the session was built from has changed, while a hand is not
        fitted well enough to install, and in the store's own words when the store refuses with nothing
        written (a change of the camera roles that is not finished). The operator is named as every install
        names one (400 otherwise).
        ``InstalledUnlogged`` when the file went in and the calibration log could not be updated: the
        session then counts its offsets as installed.
        """
        name = install_operator(operator, _NO_OPERATOR, _UNKEPT_OPERATOR)
        with self._exclusive():
            progress = self._progress
            # One hold from the look at the sources to the note of the file written: no other look of this
            # process falls between them.
            with self._looking:
                self._refuse_if_stale(calibration_dir)
                blocker = self._install_blocker(progress)
                if blocker is not None:
                    raise CalibrationRefusal(409, blocker)
                # The file states how many frames were labelled for the hands fitted: every frame with a click
                # sent to a fit, one the fit left out included. A hand's `evidence.frames` counts those used.
                labelled_frames = len({click[0] for click in progress.used})
                record = with_other_keys(
                    offsets_record(
                        progress.offsets,
                        n_samples=labelled_frames,
                        install_rule=INSTALL_RULE,
                        fits={side: _fit_figures(progress.fits[side]) for side in SIDES},
                    ),
                    # The file is shared: what another tool keeps in it goes into the file that replaces it.
                    _installed_record(calibration_dir),
                )
                logged = True
                try:
                    station_store.install(calibration_dir, WRIST_OFFSETS, record, kind=LEDGER_KIND, operator=name)
                except Exception as failure:
                    # Whatever stopped the store, the file is looked at for what it holds. The store replaces
                    # it before it writes its ledger, so a failed install can have left the session's offsets
                    # as the station's file: installed, and the log not updated.
                    # Any other content there is another program's, put in since the look above, and stays
                    # a change to be found.
                    if not file_holds(calibration_dir / WRIST_OFFSETS, record):
                        if isinstance(failure, station_store.StationStoreError):
                            # The store's own refusals are written for the operator, as the headset tool's
                            # install passes them on: a change of the camera roles that is not finished is one.
                            raise CalibrationRefusal(409, bounded(failure)) from None
                        raise
                    logger.exception("Wrist offsets went in, and the calibration log could not be updated")
                    logged = False
                # The session's own write is not a change under it: its next fit or install must not refuse it.
                self._sources = self._sources.rewritten(WRIST_OFFSETS)
            self._progress = dataclasses.replace(progress, installed=True)
        logger.info("Wrist offsets installed from take %s (%d labelled frames)", self._take, labelled_frames)
        if not logged:
            raise InstalledUnlogged(503, INSTALLED_UNLOGGED.format(name=WRIST_OFFSETS))
        return self.summary()


def _camera_lag_s(extrinsics: Mapping[str, Any], recorded_under_s: float | None) -> float:
    """How far a take's head-camera pictures lag its head tracking, in seconds, by the library's one rule
    (``egocap.calibration.camera_lag``): the lag the head camera's extrinsics record states, moved by what
    the tracking latency has changed by since. ``recorded_under_s`` is the latency the take was recorded
    under, None when it does not say. Refused (409) where the stored lag cannot be carried over to the take.
    """
    try:
        return camera_lag_of_take(extrinsics, recorded_under_s).seconds
    except CameraLagError as exc:
        # The library's message is a sentence for the operator.
        raise CalibrationRefusal(409, str(exc)) from None


def _head_camera_calibration(
    directory: Path, camera: str, episode_dir: Path
) -> tuple[TakeCamera, np.ndarray, dict[str, Any]]:
    """The head camera as the take saw it, its pose on the headset and the extrinsics record that pose was
    read from, which holds the lag of the camera's pictures. Refused (409) without the files the take needs,
    when one of them was solved for another camera than ``camera``, or when the camera's pose does not say
    it was solved with this application's head tracking.

    A take recorded corrected is looked through the corrected camera its own record describes; the installed
    lens file then takes no part, and need not be there.
    """

    def needed(name: str) -> None:
        """Refuse without the installed file ``name``, in the words that send the operator to the headset tool."""
        # os.path answers False for anything it cannot look at, where Path can raise.
        if not os.path.isfile(directory / name):
            raise CalibrationRefusal(409, f"{name} is not installed; calibrate the headset first")

    try:
        try:
            seen = camera_as_recorded(episode_dir, camera, directory)
        except CalibrationFileError:
            # Only the installed lens file is read there; one that is absent is said as the other file's is.
            needed(HEAD_INTRINSICS)
            raise
        needed(HEAD_EXTRINSICS)
        # One read: the stamps and the lag are those of the file the pose came from, whatever replaces it.
        T_headset_camera, extrinsics = load_headset_extrinsics_with_record(directory / HEAD_EXTRINSICS)
    except CalibrationFileError as exc:
        # The library's message names the file and what is wrong with it, and no directory.
        raise CalibrationRefusal(409, f"{exc}; calibrate the headset first") from None
    # A pose solved against another tracking source's head poses reads the same and places the camera
    # elsewhere on the headset: hands projected through it would be fitted to that error.
    untrusted = pose_source_problem(extrinsics, HEAD_EXTRINSICS)
    if untrusted is not None:
        raise CalibrationRefusal(409, untrusted)
    # A role can change hands after a solve; hands projected through another camera's pair land elsewhere.
    # The corrected camera is the take's own record of itself, and carries no stamp to hold against the role.
    stamped = [(HEAD_EXTRINSICS, extrinsics)]
    if not seen.rectified:
        stamped.insert(0, (HEAD_INTRINSICS, seen.intrinsics.record))
    for name, record in stamped:
        problem = other_camera_problem(record, camera, name)
        if problem is not None:
            raise CalibrationRefusal(409, problem)
    return seen, T_headset_camera, extrinsics


def _installed_record(directory: Path) -> dict[str, Any]:
    """The station's wrist-offset file as it is now, for the keys an install carries over; nothing when there
    is no file or it holds no JSON object, since such a file has no keys to keep."""
    try:
        return read_json_object(directory / WRIST_OFFSETS)
    except CalibrationFileError:
        return {}


def _starting_offsets(directory: Path) -> tuple[str, dict[str, WristOffset], str | None]:
    """Where the fit begins: the station's installed offsets when they can be read and say they were made with
    this application's tracking, else the nominal mounting of a controller on a glove; with the sentence for
    the operator when a file that is there is not built on, which says what an install will do to it."""
    nominal = {side: nominal_start() for side in SIDES}
    path = directory / WRIST_OFFSETS
    try:
        record = read_json_object(path)
    except CalibrationFileError as exc:
        logger.info("The wrist-offset fit starts from the nominal mounting: %s", exc)
        # A station that was never fitted has no file. One that is there and holds no JSON object has no key
        # to keep, so the install replaces it whole: said before any click, not only in the log.
        return START_NOMINAL, nominal, _UNTRUSTED_OFFSETS.format(problem=exc) if path.exists() else None
    try:
        # Offsets of a newer layout than this software reads are a calibration the station has, which the
        # install here will replace: said before any click, not only in the log.
        newer = provenance.layout_problem(record, WRIST_OFFSETS)
        if newer is not None:
            logger.info("The wrist-offset fit starts from the nominal mounting: %s", newer)
            return START_NOMINAL, nominal, _UNTRUSTED_OFFSETS.format(problem=newer)
        # A file another tool keeps its own keys in, with none of this tool's or with one hand's: nothing
        # is wrong with it, and it is no start. A hand left unfitted is never installed from one hand's file.
        held = hands_with_offsets(record)
        if len(held) < len(SIDES):
            logger.info("The wrist-offset fit starts from the nominal mounting: offsets of %d hands", len(held))
            return START_NOMINAL, nominal, _ONE_HAND_ONLY.format(side=held[0]) if held else _NO_OFFSETS_YET
        offsets = offsets_from_record(record)
    except OtherCorrection as exc:
        # A calibration the station has and an install here will replace: said before any click.
        logger.info("The wrist-offset fit starts from the nominal mounting: %s", exc)
        return START_NOMINAL, nominal, _OTHER_CORRECTION
    except CalibrationFileError as exc:
        # This tool's offsets are there and damaged: no better a start than none, and the operator is told
        # that the install puts new ones in their place.
        logger.info("The wrist-offset fit starts from the nominal mounting: %s", exc)
        return START_NOMINAL, nominal, _MALFORMED_OFFSETS.format(problem=exc)
    # Offsets fitted to another tracking source's controller poses carry the same keys and other poses: a fit
    # that began from them would begin wrong, and a hand left unfitted would be installed from them.
    untrusted = pose_source_problem(record, WRIST_OFFSETS)
    if untrusted is not None:
        logger.info("The wrist-offset fit starts from the nominal mounting: %s", untrusted)
        return START_NOMINAL, nominal, _UNTRUSTED_OFFSETS.format(problem=untrusted)
    return START_INSTALLED, offsets, None


def _detached(sample: HandSample) -> HandSample:
    """A sample holding arrays of its own.

    The library's samples hold views into the tracking of every frame of the take, which a session kept
    for as long as the operator labels would pin in memory.
    """
    return dataclasses.replace(
        sample,
        controller_world={side: np.array(pose) for side, pose in sample.controller_world.items()},
        hand_local={side: np.array(joints) for side, joints in sample.hand_local.items()},
    )


def _samples_of(
    take: CalibrationTake,
    camera: str,
    intrinsics: Intrinsics,
    T_headset_camera: np.ndarray,
    frame_size_wh: tuple[int, int],
    camera_lag_s: float,
    n_samples: int,
    start_offsets: Mapping[str, WristOffset],
) -> list[HandSample]:
    """The frames of a take to label, with the tracking at each; refused (409) when the take shows too little.

    ``camera_lag_s`` is how much older each picture is than its recorded time says.
    """
    # The head camera's pose was solved with its frames taken this much older; hands projected into the
    # same camera have to be paired with their frames the same way.
    times = take.camera_times(camera, latency_s=camera_lag_s)
    head, head_known = take.head_poses_at(times, max_gap_s=MAX_TRACKING_GAP_S)
    controllers, controllers_known = take.controller_poses_at(times, max_gap_s=MAX_TRACKING_GAP_S)
    hands, gloves_known = take.hand_poses_at(times, max_gap_s=MAX_TRACKING_GAP_S)
    # Head and controllers are read with a mask each: a row can hold one and have a hole in the other.
    tracked = head_known & controllers_known
    # Said apart from "no hand in view": neither is cured by holding the hands differently.
    if not tracked.any():
        raise CalibrationRefusal(
            409,
            "The take's headset and controller tracking covers none of the head camera's frames. "
            "Record it again with the headset and both controllers tracked.",
        )
    if not gloves_known.any():
        raise CalibrationRefusal(
            409,
            "The take holds no glove joints at the head camera's frames. "
            "Put both gloves on, check their connection and record it again.",
        )
    # Glove rows are read in whatever shape they were stored; the fit and the overlay index a 25-joint hand.
    if any(hands[side].shape[1:] != (JOINT_COUNT, 4, 4) for side in SIDES):
        raise CalibrationRefusal(
            409, f"The take's glove rows are not the {JOINT_COUNT}-joint hand this tool fits."
        )
    # The recorder writes a glove row only while both wrists are tracked, so the one mask of the glove rows
    # is each hand's own validity.
    hands_known = {side: gloves_known for side in SIDES}
    samples = build_samples(
        tracked,
        head,
        controllers,
        hands,
        hands_known,
        intrinsics,
        T_headset_camera,
        frame_size_wh,
        n_samples=n_samples,
        start_offsets=start_offsets,
    )
    return [_detached(sample) for sample in samples]


def _jpeg_bytes(frame: np.ndarray) -> bytes:
    """A decoded frame as JPEG bytes, the only form a session keeps a picture in."""
    encoded, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    # OpenCV reports some failures by its return value alone; an empty picture must not be kept as a frame.
    if not encoded:
        raise RuntimeError("a sampled frame could not be encoded as JPEG")
    return data.tobytes()


def _build(
    episode_dir: Path,
    take: str,
    camera: str,
    calibration_dir: Path,
    n_samples: int,
    take_coming: Callable[[], bool],
) -> GloveOffsetSession:
    """Read what a session needs from a take and the station's calibration files; given up (409) at the next
    step once ``take_coming`` says a take is starting."""

    def stand_aside() -> None:
        """Give the preparation up for a take: decoding a video competes with it for the processor."""
        if take_coming():
            raise CalibrationRefusal(409, BUILD_STOOD_ASIDE)

    stand_aside()
    # Hashed before anything is read and compared once the session stands, so a file replaced while the
    # take was being decoded is caught whichever side of its read the change fell on.
    digests = {name: _digest(calibration_dir / name) for name in (HEAD_INTRINSICS, HEAD_EXTRINSICS, WRIST_OFFSETS)}
    take_digest = _take_digest(episode_dir, camera)
    seen, T_headset_camera, extrinsics = _head_camera_calibration(calibration_dir, camera, episode_dir)
    intrinsics = seen.intrinsics
    start, start_offsets, untrusted_offsets = _starting_offsets(calibration_dir)
    # A take recorded corrected takes nothing from the lens file: its camera is in its own record, which the
    # take's digest covers.
    if seen.rectified:
        del digests[HEAD_INTRINSICS]
    stand_aside()
    reader = CalibrationTake(episode_dir)
    # Said in the tool's own words: a take recorded with the head camera off simply has no such video.
    if camera not in reader.cameras():
        raise CalibrationRefusal(
            409,
            f"The take holds no video of the head camera ({camera}). "
            "Record it again with the head camera running.",
        )
    frame_size_wh = reader.image_size(camera)
    # A record of another picture than the video is said as that: the library would say the size alone, and
    # of a camera the operator never chose a size for.
    mismatch = record_size_problem(seen, frame_size_wh)
    if mismatch is not None:
        raise CalibrationRefusal(409, mismatch)
    # The stored lag is against the tracking times of the headset calibration's take; this take's can have
    # been recorded under another latency.
    camera_lag_s = _camera_lag_s(extrinsics, reader.tracking_latency_s())
    stand_aside()
    samples = _samples_of(
        reader, camera, intrinsics, T_headset_camera, frame_size_wh, camera_lag_s, n_samples, start_offsets
    )
    # Samples come in frame order, which is the only order the video is decoded in. Each frame is
    # compressed as it arrives, so no more than one is ever held raw.
    frames = []
    for _, frame in reader.frames(camera, [sample.frame_index for sample in samples]):
        # Asked frame by frame: the decode is most of a preparation, and nothing is kept of one given up.
        stand_aside()
        frames.append(_jpeg_bytes(frame))
    # A skeleton whose joints arrive in another order puts fingertips in other slots: said before a click.
    warnings = [*joint_order_problems(samples).values()]
    if untrusted_offsets is not None:
        warnings.append(untrusted_offsets)
    session = GloveOffsetSession(
        take=take,
        samples=samples,
        frames=frames,
        image_size_wh=frame_size_wh,
        start=start,
        start_offsets=start_offsets,
        sources=_Sources(calibration_dir, digests, episode_dir, camera, take_digest),
        camera_lag_s=camera_lag_s,
        rectified=seen.rectified,
        model=intrinsics.model,
        warnings=warnings,
    )
    changed = session.stale_reason()
    if changed is not None:
        raise CalibrationRefusal(409, changed)
    logger.info(
        "Glove offset session: take %s, %d frames to label, start %s, camera lag %.1f ms",
        take,
        len(samples),
        start,
        camera_lag_s * 1000.0,
    )
    return session


def build_session(
    episode_dir: Path,
    *,
    take: str,
    camera: str,
    calibration_dir: Path,
    n_samples: int = DEFAULT_SAMPLES,
    take_coming: Callable[[], bool] = lambda: False,
) -> GloveOffsetSession:
    """Build a labelling session from a finalized take; blocking, for a worker thread.

    ``take`` is the take as the page names it, ``camera`` the head camera's name and ``calibration_dir`` the
    station's calibration directory, which holds the head camera's calibration (with the lag of its pictures
    behind the tracking, when it was measured) and, when the station has them, the offsets the fit starts
    from. Refused (409) while another build runs, without the head camera's calibration, for a take that
    cannot be read, shows too little of the hands or does not say what a stored lag is to be held against,
    when any of it changed while it was being read, and once ``take_coming``, asked from this thread between
    the steps and the frames of the work, says a take is starting.
    """
    # Never waited for: the page is told at once, and asks again when the first build has answered.
    if not _BUILDING.acquire(blocking=False):
        raise CalibrationRefusal(409, _ALREADY_PREPARING)
    try:
        return _build(episode_dir, take, camera, calibration_dir, n_samples, take_coming)
    except (HandViewError, CalibrationError) as exc:
        # Both are written for the operator: they name a file or a camera at most, never a directory.
        raise CalibrationRefusal(409, str(exc)) from None
    finally:
        _BUILDING.release()
