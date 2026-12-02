# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The controller-glove offset tool's labelling session: frames sampled from one recorded take, the offsets
being fitted to the fingertips an operator clicks in them, and installing the result.

A session is built once from a take and then lives in memory, holding each sampled frame as a JPEG and the
tracking at that frame. The take is read and never written; the one file a session writes is the station's
wrist-offset file, when the operator installs. A session stands for what it was built from: once the head
camera's calibration, the offsets it started from, the take or the calibration directory is no longer what
was read, it refuses to fit or install and says to prepare the frames again. Hands are projected through the
camera as the take saw it: the corrected pinhole camera for a take recorded corrected, else the installed
lens. Every refusal is a ``CalibrationRefusal`` carrying a sentence for the operator, so none of this needs
HTTP to be exercised.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import secrets
import threading
from collections.abc import Iterator, Mapping, Sequence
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
    load_headset_extrinsics,
    pose_source_problem,
    read_json_object,
)
from egocap.calibration.hand_view import HandViewError, build_samples, joint_order_problems, overlay
from egocap.calibration.rectification_files import TakeCamera
from egocap.calibration.take import CalibrationTake
from egocap.calibration.wrist_offset import (
    BONES,
    FINGERS,
    JOINT_COUNT,
    QUARTER_TURNS,
    SIDES,
    UNPINNED_M,
    Click,
    ClickKey,
    FitResult,
    HandSample,
    OtherCorrection,
    WristOffset,
    nominal_start,
    offsets_from_record,
    offsets_record,
    optimize,
    turned,
)

from .calibration_common import (
    INSTALLED_UNLOGGED,
    CalibrationRefusal,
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

#: The least a fit must rest on before it is looked at any further: this many frames and this many clicks.
#: Fewer are matched exactly by offsets that are wrong everywhere else. It is a floor and not a measure: three
#: frames of one pose meet it and leave the wrist free to slide centimeters along the line of sight, which is
#: what ``MAX_FINGERTIP_SIGMA_MM`` is for.
MIN_FRAMES_TO_TRUST = 3
MIN_CLICKS_TO_TRUST = 8
#: How loosely a fit's clicks may hold its offset and still be installed: the predicted spread of an open hand's
#: fingertips, one standard deviation, in millimeters (``FitResult.fingertip_sigma_m``). Chosen on 1607
#: synthetic fits that met the floor above, clicks 1, 3 and 8 px off, takes of one pose to five: none of the
#: 120 whose fingertips were more than 2 cm off passes and 17 of the 277 more than 1 cm off do (worst 17 mm),
#: while 264 of the 1105 within 5 mm are held, nearly all on one pose or on three adjacent frames. At 10 mm
#: two of the 120 pass; at 6 mm 387 of the 1105 are held.
MAX_FINGERTIP_SIGMA_MM = 8.0
#: The rule an install is held to (``_install_blocker``), as the installed file states it. The file keeps the
#: first 300 characters of it (``provenance.stamp``), so it is kept shorter than that.
INSTALL_RULE = (
    f"Wrist offsets install once every hand fitted rests on at least {MIN_CLICKS_TO_TRUST} clicks over "
    f"at least {MIN_FRAMES_TO_TRUST} frames, did not stop at the translation limit, has no second answer "
    f"turned another way, and has its fingertips held by its clicks to within {MAX_FINGERTIP_SIGMA_MM:g} mm "
    "(one predicted standard deviation). The fit's error is not limited."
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

#: The word a hand's fit is shown with beside its error: ``PASS`` for one that can be believed, ``REVIEW`` for
#: one to look at again. It is a word for the operator; what may be installed is decided apart from it.
PASS, REVIEW = "pass", "review"
#: Why a fit is to be reviewed, in the order the reasons are looked for.
_REVIEW_AT_LIMIT = "Stopped at the furthest offset this tool fits."
_REVIEW_AMBIGUOUS = (
    "These clicks fit the hand turned another way as well as this way, so the fit may be the wrong one of the "
    "two. Label more frames that show the hand in other poses."
)
_REVIEW_TOO_FEW = (
    f"Too few clicks or frames to judge it: at least {MIN_CLICKS_TO_TRUST} clicks over "
    f"{MIN_FRAMES_TO_TRUST} frames."
)
#: Said of a fit whose clicks do not hold the offset; ``spread`` is how far the fingertips may be off, in words.
_REVIEW_LOOSE = (
    "These clicks do not pin the hand down: its fingertips could be {spread} from where they are drawn, and an "
    f"install needs {MAX_FINGERTIP_SIGMA_MM:g} mm or less. Click on frames where the hand is held differently "
    "(turned, tilted, nearer, farther), and on fingertips that are not in a line."
)
_REVIEW_POOR = (
    "Does not match the clicks well: check for a click on the wrong fingertip, and that the controller axes "
    "follow the controllers. If they do not, repeat the headset calibration."
)

#: Fingertips are clicked on the kept frames, so they are compressed lightly.
_JPEG_QUALITY = 90

_NO_OPERATOR = "Enter an operator name before installing"
#: Said in the session's warnings of installed offsets the fit does not begin from; ``problem`` is why.
_UNTRUSTED_OFFSETS = "{problem}. The fit does not start from that file, and installing replaces it."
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

#: One build at a time in the whole process: the station is one place with one labelling session, and a
#: second decode of a take's video would only slow the first.
_BUILDING = threading.Lock()


@dataclasses.dataclass(frozen=True)
class _HandFit:
    """One hand's last fit in a session, with how many frames its clicks were spread over."""

    result: FitResult
    #: Distinct frames among the hand's clicks, in frames where its glove gave a pose.
    frames: int

    @property
    def on_enough_clicks(self) -> bool:
        """Whether the fit rests on enough clicks over enough frames to be looked at further."""
        return self.result.n_clicks >= MIN_CLICKS_TO_TRUST and self.frames >= MIN_FRAMES_TO_TRUST

    @property
    def loose(self) -> bool:
        """Whether the clicks hold the offset too loosely to install it, however well it matches them."""
        return 1000.0 * self.result.fingertip_sigma_m > MAX_FINGERTIP_SIGMA_MM

    @property
    def spread_words(self) -> str:
        """How far the fingertips may lie from where the fit puts them, as the operator is told it."""
        # Clicks that leave a direction free have no figure worth reading.
        if self.result.fingertip_sigma_m >= UNPINNED_M:
            return "anywhere"
        return f"about {1000.0 * self.result.fingertip_sigma_m:.0f} mm"


def _fit_figures(fit: _HandFit | None) -> dict[str, Any] | None:
    """What one hand's install was held against, for the installed file to state; None for a hand whose
    offset was not fitted in this session and is the one the station already had. Whether the clicks had a
    second answer is not among the figures: a fit that has one is never installed."""
    if fit is None:
        return None
    # Plain numbers: the fit's own may be array scalars, which a JSON file cannot hold.
    return {
        "rms_px": float(fit.result.rms_px),
        "clicks": int(fit.result.n_clicks),
        "frames": int(fit.frames),
        "at_translation_limit": bool(fit.result.at_translation_limit),
    }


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
    #: frames (``MIN_CLICKS_TO_TRUST``, ``MIN_FRAMES_TO_TRUST``).
    settled: frozenset[str]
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
    """What tells one take from another cheaply: the hash of its head camera's frame times. None when the
    take, or that camera in it, cannot be read."""
    try:
        times = CalibrationTake(episode_dir).camera_times(camera)
    except Exception:
        # A take that is gone or damaged raises whatever its reader met; any of it means the same here.
        logger.info("A take's frame times could not be read to tell it by", exc_info=True)
        return None
    return hashlib.sha256(times.tobytes()).hexdigest()


@dataclasses.dataclass(frozen=True)
class _Sources:
    """What a session was built from, as it was then, so that a later change to any of it can be told."""

    calibration_dir: Path
    #: Calibration file -> the hash of its content. The wrist-offset file is among them only when the fit
    #: started from it: a hand that is not fitted again is installed as that file had it.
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
        # A take is written once, so other frame times under its name are another take's.
        if _take_digest(self.episode_dir, self.camera) != self.take:
            return _TAKE_CHANGED
        return None

    def rewritten(self, name: str) -> _Sources:
        """These sources after the session itself replaced the file ``name``, when it is one they hold."""
        # A session that took nothing from the file has nothing to compare it with afterwards either.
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
        self._click_error_px = _CLICK_ERROR_SHARE * max(image_size_wh)
        # Kept as it is, to go back to on a reset.
        self._initial = _Progress(
            dict(start_offsets), {side: None for side in SIDES}, frozenset(), frozenset(), False
        )
        self._progress = self._initial
        self._changing = threading.Lock()

    @property
    def id(self) -> str:
        """What tells this session from the one that replaces it; a change that names another is refused."""
        return self._id

    def _install_blocker(self, progress: _Progress) -> str | None:
        """Why the offsets may not be installed yet, or None when they may."""
        fits = progress.fits
        # Offsets read from the station's file were fitted once already; a hand left at the nominal never was.
        unfitted = [side for side in SIDES if fits[side] is None]
        if self._start == START_NOMINAL and unfitted:
            return f"Fit {_hands(unfitted)} first"
        fitted = [side for side in SIDES if fits[side] is not None]
        # A fit the translation limit stopped is the nearest offset allowed, not the one the clicks ask for.
        limited = [side for side in fitted if fits[side].result.at_translation_limit]
        if limited:
            return (
                f"The fit of {_hands(limited)} stopped at the furthest offset this tool fits. "
                "Strap the controller nearer the wrist and record again."
            )
        # Clicks that the hand turned another way explains as well do not say which way it is worn.
        undecided = [side for side in fitted if fits[side].result.ambiguous]
        if undecided:
            return (
                f"The clicks on {_hands(undecided)} fit the hand turned another way as well. "
                "Label more frames that show the hand in other poses, and fit again."
            )
        # A few clicks on one frame are matched exactly by offsets that are wrong everywhere else.
        too_few = [side for side in fitted if not fits[side].on_enough_clicks]
        if too_few:
            return (
                f"Label {_hands(too_few)} in more frames before installing: "
                f"at least {MIN_CLICKS_TO_TRUST} clicks over {MIN_FRAMES_TO_TRUST} frames"
            )
        # Enough clicks that all say the same thing: the wrist can slide or the hand roll and still match them.
        loose = [side for side in fitted if fits[side].loose]
        if loose:
            return (
                f"The clicks on {_hands(loose)} do not pin the offset down yet. Click on frames where the "
                "hand is held differently, and on fingertips that are not in a line, and fit again."
            )
        return None

    def _grade(self, fit: _HandFit) -> tuple[str, str | None]:
        """The word for one hand's fit, and why when the word is ``REVIEW``: the one rule the page's label goes
        by. A fit passes when it rests on enough clicks over enough frames, did not stop at the furthest offset
        the tool fits, has no second answer, is held by its clicks to within ``MAX_FINGERTIP_SIGMA_MM``, and
        leaves its clicks no further off than the limit a sound fit keeps within."""
        if fit.result.at_translation_limit:
            return REVIEW, _REVIEW_AT_LIMIT
        # Said ahead of the count of clicks: it names what is wrong with them, and more of the same would not help.
        if fit.result.ambiguous:
            return REVIEW, _REVIEW_AMBIGUOUS
        # An error near zero over a few clicks on one frame says nothing: a wrong offset matches those too.
        if not fit.on_enough_clicks:
            return REVIEW, _REVIEW_TOO_FEW
        # A small error over clicks that do not hold the hand says the clicks are matched, not that it is placed.
        if fit.loose:
            return REVIEW, _REVIEW_LOOSE.format(spread=fit.spread_words)
        if fit.result.rms_px > self._poor_rms_px:
            return REVIEW, _REVIEW_POOR
        return PASS, None

    def _fit_shown(self, fit: _HandFit) -> dict[str, Any]:
        """One hand's fit as the summary carries it: its error, what it rests on, and the word for it."""
        grade, review = self._grade(fit)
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
            "grade": grade,
            # The sentence the page shows under a fit to review; None for one that passes.
            "review": review,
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
            # The error above which a fit is to be reviewed, in pixels of this session's pictures.
            "review_above_rms_px": self._poor_rms_px,
            # How loosely a fit's clicks may hold its fingertips and still be installed, in millimeters.
            "install_within_fingertip_mm": MAX_FINGERTIP_SIGMA_MM,
            "install": {"allowed": blocker is None, "reason": blocker},
            "installed": progress.installed,
            # As last looked at: the files are not read to answer a summary.
            "stale": self._stale,
        }

    def stale_reason(self, calibration_dir: Path | None = None) -> str | None:
        """Why this session can no longer be fitted or installed, or None while it can: the head camera's
        calibration, the offsets it started from, the take or the calibration directory is not what it was
        built from. ``calibration_dir`` is the calibration directory as it is now; without it the directory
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
    ) -> tuple[_HandFit, bool] | None:
        """Fit one hand to its clicks from where it stands: the fit and whether it was searched for from many
        starts, or None when the library declines the hand.

        One start cannot cross a half turn, and many starts over a few clicks can turn a good offset to a
        wrong one that suits those clicks. So a hand at the nominal is searched for at every fit until a search has
        settled it; a hand with installed offsets is fitted from them, and searched for once when its clicks
        are enough to; and a settled hand is searched for again only when it cannot explain enough clicks.
        At most two fits a hand.
        """
        unsettled = side not in progress.settled
        # The nominal says nothing of this station's mounting, so there is no good offset for a search to lose.
        start, searched = progress.offsets[side], unsettled and self._start == START_NOMINAL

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
        # The frames are the ones the fit says its clicks lie on: a click it left out brings no frame.
        fit = _HandFit(result, result.n_frames)
        # Installed offsets may be for another mounting than the take's, and a search can settle on a
        # wrong orientation when its frames show one pose: enough clicks say so, and only they may.
        if not searched and fit.on_enough_clicks and (unsettled or result.rms_px > self._poor_rms_px):
            # The search starts from the offset just tried as well, so it is never the worse of the two.
            again = fitted(True) or result
            fit, searched = _HandFit(again, again.n_frames), True
        return fit, searched

    def fit(self, raw_clicks: Any, calibration_dir: Path | None = None) -> dict[str, Any]:
        """Fit each hand to the clicks sent and return the summary; blocking, for a worker thread.

        ``raw_clicks`` is the request's whole click list, which the page owns, and ``calibration_dir`` the
        calibration directory as it is now. A hand the library declines for having fewer than three usable
        clicks keeps its offset and its earlier fit. Refused (409) once what the session was built from has
        changed.
        """
        clicks = parse_clicks(raw_clicks, len(self._samples), self._image_size_wh)
        with self._exclusive():
            with self._looking:
                self._refuse_if_stale(calibration_dir)
            progress = self._progress
            offsets, fits = dict(progress.offsets), dict(progress.fits)
            used, settled = set(progress.used), set(progress.settled)
            # Earlier only as the last fit was given it: a click placed again elsewhere, or placed afresh
            # after the page's list was emptied, is a new one and weighs as one.
            earlier = {click[:3] for click in clicks if click in progress.used}
            fitted = False
            for side in SIDES:
                outcome = self._fit_hand(side, clicks, progress, earlier)
                # Too few usable clicks for this hand: it keeps what it had.
                if outcome is None:
                    continue
                fit, searched = outcome
                offsets[side], fits[side], fitted = fit.result.offset, fit, True
                # A search over enough clicks and frames has found the hand's orientation; over fewer, or
                # over clicks with a second answer, one that suits those clicks, and the next fit looks again.
                if searched and fit.on_enough_clicks and not fit.result.ambiguous:
                    settled.add(side)
                # Only this hand's remembered clicks are replaced: the other hand's stand until it is
                # fitted again.
                used = {click for click in used if click[1] != side} | {
                    click for click in clicks if click[1] == side
                }
            # Offsets that moved are no longer the ones in the station's file.
            self._progress = _Progress(
                offsets, fits, frozenset(used), frozenset(settled), progress.installed and not fitted
            )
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
        the session was built from, once what the session was built from has changed, and while a hand is
        not fitted well enough to install. The operator is named as every install names one (400 otherwise).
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
                # The file states how many frames it was fitted on: the frames whose clicks the fits used.
                labelled_frames = len({click[0] for click in progress.used})
                record = offsets_record(
                    progress.offsets,
                    n_samples=labelled_frames,
                    install_rule=INSTALL_RULE,
                    fits={side: _fit_figures(progress.fits[side]) for side in SIDES},
                )
                logged = True
                try:
                    station_store.install(calibration_dir, WRIST_OFFSETS, record, kind=LEDGER_KIND, operator=name)
                except Exception:
                    # Whatever stopped the store, the file is looked at for what it holds. The store replaces
                    # it before it writes its ledger, so a failed install can have left the session's offsets
                    # as the station's file: installed, and the log not updated.
                    # Any other content there is another program's, put in since the look above, and stays
                    # a change to be found.
                    if not file_holds(calibration_dir / WRIST_OFFSETS, record):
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
        T_headset_camera = load_headset_extrinsics(directory / HEAD_EXTRINSICS)
        # The loader hands back the pose alone, so the file is read once more for what is stored beside it.
        extrinsics = read_json_object(directory / HEAD_EXTRINSICS)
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


def _starting_offsets(directory: Path) -> tuple[str, dict[str, WristOffset], str | None]:
    """Where the fit begins: the station's installed offsets when they can be read and say they were made with
    this application's tracking, else the nominal mounting of a controller on a glove; with the sentence for
    the operator when offsets that are there are not built on."""
    nominal = {side: nominal_start() for side in SIDES}
    try:
        record = read_json_object(directory / WRIST_OFFSETS)
        # Offsets of a newer layout than this software reads are a calibration the station has, which the
        # install here will replace: said before any click, not only in the log.
        newer = provenance.layout_problem(record, WRIST_OFFSETS)
        if newer is not None:
            logger.info("The wrist-offset fit starts from the nominal mounting: %s", newer)
            return START_NOMINAL, nominal, _UNTRUSTED_OFFSETS.format(problem=newer)
        offsets = offsets_from_record(record)
    except OtherCorrection as exc:
        # A calibration the station has and an install here will replace: said before any click.
        logger.info("The wrist-offset fit starts from the nominal mounting: %s", exc)
        return START_NOMINAL, nominal, _OTHER_CORRECTION
    except CalibrationFileError as exc:
        # A station that was never fitted has no file, and a damaged file is no better a start than none.
        logger.info("The wrist-offset fit starts from the nominal mounting: %s", exc)
        return START_NOMINAL, nominal, None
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


def _build(episode_dir: Path, take: str, camera: str, calibration_dir: Path, n_samples: int) -> GloveOffsetSession:
    """Read what a session needs from a take and the station's calibration files."""
    # Hashed before anything is read and compared once the session stands, so a file replaced while the
    # take was being decoded is caught whichever side of its read the change fell on.
    digests = {name: _digest(calibration_dir / name) for name in (HEAD_INTRINSICS, HEAD_EXTRINSICS, WRIST_OFFSETS)}
    take_digest = _take_digest(episode_dir, camera)
    seen, T_headset_camera, extrinsics = _head_camera_calibration(calibration_dir, camera, episode_dir)
    intrinsics = seen.intrinsics
    start, start_offsets, untrusted_offsets = _starting_offsets(calibration_dir)
    # A fit from the nominal takes nothing from the wrist-offset file: its replacement is nothing to the session.
    if start != START_INSTALLED:
        del digests[WRIST_OFFSETS]
    # Nor does a take recorded corrected take anything from the lens file: its camera is in its own record.
    if seen.rectified:
        del digests[HEAD_INTRINSICS]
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
    samples = _samples_of(
        reader, camera, intrinsics, T_headset_camera, frame_size_wh, camera_lag_s, n_samples, start_offsets
    )
    # Samples come in frame order, which is the only order the video is decoded in. Each frame is
    # compressed as it arrives, so no more than one is ever held raw.
    frames = [_jpeg_bytes(frame) for _, frame in reader.frames(camera, [sample.frame_index for sample in samples])]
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
    episode_dir: Path, *, take: str, camera: str, calibration_dir: Path, n_samples: int = DEFAULT_SAMPLES
) -> GloveOffsetSession:
    """Build a labelling session from a finalized take; blocking, for a worker thread.

    ``take`` is the take as the page names it, ``camera`` the head camera's name and ``calibration_dir`` the
    station's calibration directory, which holds the head camera's calibration (with the lag of its pictures
    behind the tracking, when it was measured) and, when the station has them, the offsets the fit starts
    from. Refused (409) while another build runs, without the head camera's calibration, for a take that
    cannot be read, shows too little of the hands or does not say what a stored lag is to be held against,
    and when any of it changed while it was being read.
    """
    # Never waited for: the page is told at once, and asks again when the first build has answered.
    if not _BUILDING.acquire(blocking=False):
        raise CalibrationRefusal(409, _ALREADY_PREPARING)
    try:
        return _build(episode_dir, take, camera, calibration_dir, n_samples)
    except (HandViewError, CalibrationError) as exc:
        # Both are written for the operator: they name a file or a camera at most, never a directory.
        raise CalibrationRefusal(409, str(exc)) from None
    finally:
        _BUILDING.release()
