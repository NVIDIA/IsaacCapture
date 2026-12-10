# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which form a config file is in, and what runs it.

A file is written in one of two forms, never both:

- This example's: one camera in ``source.camera``, with its ``placement``.
  The camera is tracked and its picture is stabilized.
- The camera package's: a ``cameras`` list with ``display.placements``, as
  the camera package reads it. A single camera that can be tracked is
  tracked. Every other list is shown by the camera package's own viewer.

A camera can be tracked when it is opened here (not received by RTP), is a
stereo camera that stores its calibration, and is shown on a flat plane.

The tracker's sections are this example's in both forms, and a list's are
checked whether or not they come to be used. ``pose.type: none`` switches
tracking off. Any other tracker section in a list asks for tracking: a list
that cannot be tracked is then an error and not a plain picture. ``pipeline``
is about the run, not the tracker, and asks for nothing.
"""

from __future__ import annotations

import difflib
import importlib.util
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .. import cameras
from ..fetch_cuvslam import FETCH_COMMAND
from .config import (
    _SECTIONS,
    VIEWER_LAYOUT,
    AppConfig,
    ConfigError,
    PoseConfig,
    _from_mapping,
    read_mapping,
)

log = logging.getLogger("isaaccapture.televiz.pipeline.plan")

#: This example's sections that a camera list may hold beside the camera
#: package's own keys.
TRACKER_SECTIONS = (
    "pose",
    "corrections",
    "viewpoint",
    "bindings",
    "controls",
    "pipeline",
)

#: Sections that belong to this example's form alone. ``source`` is one
#: when it is a mapping: in a camera list it is the word local or rtp.
_OWN_FORM_ONLY = ("placement", "render")

#: The placement keys the two forms share, as ``display.placements.<name>``
#: spells them.
_PLACEMENT_KEYS = (
    "lock_mode",
    "distance",
    "size",
    "offset_x",
    "offset_y",
    "look_away_angle_deg",
    "reposition_distance",
    "reposition_delay_s",
    "transition_duration_s",
    "stereo_plane_distance_cm",
)

#: The stick settings the two forms share, as ``display.controls`` spells
#: them.
_CONTROL_KEYS = (
    "hud",
    "deadzone",
    "size_rate_m_per_s",
    "offset_rate_m_per_s",
    "plane_distance_rate_cm_per_s",
)

#: Keys of a list's ``display`` that only the camera package's viewer reads.
_VIEWER_ONLY = ("xr", "clear_color", "app_name")


@dataclass(frozen=True)
class RunPlan:
    """What runs a config file."""

    #: The config this example's pipeline runs. None: the camera package's
    #: viewer shows the file as it is.
    tracked: Optional[AppConfig]
    #: One sentence for the log and for ``--check``: which camera is
    #: tracked, or why none is.
    reason: str
    #: A camera list as it was read, for the viewer's own checks.
    listed: Optional[dict] = None
    #: The list's ``pipeline.max_runtime_s``, which also limits a run of
    #: the viewer.
    max_runtime_s: Optional[float] = None


def tracker_installed() -> bool:
    """Whether cuVSLAM can be imported here. Imports nothing."""
    spec = importlib.util.find_spec("cuvslam")
    # A folder named cuvslam on the path is found too, as a namespace with
    # no file of its own: ~/cuvslam holds the downloads of fetch_cuvslam.
    return spec is not None and spec.origin is not None


def plan_run(
    path: str | Path,
    display_mode: Optional[str] = None,
    has_tracker: Optional[Callable[[], bool]] = None,
) -> RunPlan:
    """Read ``path`` and say what runs it. ``display_mode`` replaces the
    file's display mode, as ``--mode`` does. ``has_tracker`` says whether
    cuVSLAM is installed; left out, that is looked up."""
    path = Path(path)
    raw = read_mapping(path)
    if "cameras" in raw:
        return _plan_camera_list(
            raw, path, display_mode, has_tracker or tracker_installed
        )
    config = AppConfig.from_mapping(raw, path, display_mode)
    name = (config.source.camera or {}).get("name")
    if config.pose.camera and config.pose.camera != name:
        raise ConfigError(
            f"{path}: pose.camera names {config.pose.camera!r}, and the camera "
            f"in source.camera is {name!r}: the key is for a `cameras` list"
        )
    if config.pose.type == "none":
        # Allowed without a display only: the camera stage runs alone.
        return RunPlan(
            config, "no view: the camera in source.camera runs alone, with no tracker"
        )
    return RunPlan(config, "stabilized view: the camera in source.camera is tracked")


def _mapping(holder: dict, key: str, where: str, path: Path) -> dict:
    """``holder[key]`` as a mapping, empty when the key is left out. A key
    that is there without a value is refused: the viewer cannot read one."""
    if key not in holder:
        return {}
    value = holder[key]
    if not isinstance(value, dict):
        got = "nothing" if value is None else type(value).__name__
        raise ConfigError(
            f"{path}: {where} must be a mapping, got {got}: give it its keys "
            "or leave it out"
        )
    return value


def _word(holder: dict, key: str, default: str, where: str, path: Path) -> str:
    """``holder[key]`` as a lower-case word. A key without a value is not
    the word "none"."""
    value = holder.get(key, default)
    if not isinstance(value, str):
        got = "nothing" if value is None else repr(value)
        raise ConfigError(f"{path}: {where} must be a word, got {got}")
    return value.lower()


def _camera_sources(path: Path):
    try:
        return cameras.sources()
    except ImportError as exc:
        raise ConfigError(
            f"{path}: a camera list is read with the camera package, which "
            f"cannot be imported here: run `{cameras.INSTALL}` (the guide's "
            f"'Setup'): {exc}"
        ) from exc


def _plan_camera_list(raw: dict, path: Path, display_mode, has_tracker) -> RunPlan:
    mixed = [name for name in _OWN_FORM_ONLY if name in raw]
    if isinstance(raw.get("source"), dict):
        mixed.insert(0, "source")
    if mixed:
        raise ConfigError(
            f"{path}: a file holds a `cameras` list or this example's own "
            f"{', '.join(mixed)}, not both: in a list the camera's placement is "
            "display.placements.<name>, and `source` is local or rtp"
        )
    # The camera package's loader passes over a key it does not know, so a
    # misspelt tracker section would be left out without a word.
    for key in raw:
        near = difflib.get_close_matches(str(key), TRACKER_SECTIONS, n=1, cutoff=0.7)
        if key not in TRACKER_SECTIONS and near:
            raise ConfigError(f"{path}: unknown key {key!r}: did you mean {near[0]!r}?")
    listed = raw["cameras"]
    if not isinstance(listed, list) or not all(isinstance(c, dict) for c in listed):
        raise ConfigError(
            f"{path}: cameras must be a list of camera entries, each a mapping"
        )
    enabled = [camera for camera in listed if camera.get("enabled", True)]
    for camera in enabled:
        if not camera.get("name"):
            raise ConfigError(f"{path}: a camera of the list has no name: {camera}")
    source = _word(raw, "source", "local", "source", path)
    if source not in ("local", "rtp"):
        raise ConfigError(f"{path}: source must be local|rtp, got {source!r}")
    display = _mapping(raw, "display", "display", path)
    _word(display, "mode", "xr", "display.mode", path)
    placements = _mapping(display, "placements", "display.placements", path)
    for name, placement in placements.items():
        if placement is not None:  # an empty entry is the defaults
            where = f"display.placements.{name}"
            _mapping(placements, name, where, path)
            _word(placement, "shape", "quad", f"{where}.shape", path)
    _mapping(display, "controls", "display.controls", path)
    _mapping(display, "window", "display.window", path)

    sections = {}
    for name in TRACKER_SECTIONS:
        if name in raw:
            try:
                sections[name] = _from_mapping(_SECTIONS[name], raw[name], name)
            except ConfigError as exc:
                raise ConfigError(f"{path}: {exc}") from exc
    pose = sections.get("pose", PoseConfig())
    max_runtime_s = getattr(sections.get("pipeline"), "max_runtime_s", None)
    # What makes the file a request for tracking, and not just the default.
    requests = [name for name in sections if name != "pipeline"]
    asked = f"the file's {', '.join(requests)} asks for tracking" if requests else ""

    def plain(reason: str) -> RunPlan:
        return RunPlan(None, reason, listed=raw, max_runtime_s=max_runtime_s)

    if pose.type == "none":
        return plain("tracking is off (pose.type: none)")
    if pose.camera:
        if pose.camera not in [camera["name"] for camera in enabled]:
            raise ConfigError(
                f"{path}: pose.camera names {pose.camera!r}, which is not an "
                f"enabled camera of the list: {[c['name'] for c in enabled]}"
            )
        if len(enabled) > 1:
            raise ConfigError(
                f"{path}: pose.camera picks one of {len(enabled)} cameras to "
                "track, which is not supported yet: the stabilized view shows "
                "the only camera of its list"
            )
    elif len(enabled) != 1:
        if asked:
            raise ConfigError(
                f"{path}: {asked}, and the list has {len(enabled)} enabled "
                "cameras: the stabilized view shows the only camera of its "
                "list (pose.type: none shows them all in the fixed view)"
            )
        return plain(
            f"{len(enabled)} cameras are enabled, and the stabilized view takes one"
        )
    camera = enabled[0]
    name = camera["name"]
    why_not = _why_not_trackable(camera, raw, path)
    if why_not:
        if asked:
            raise ConfigError(f"{path}: {asked}, and {why_not}")
        return plain(why_not)
    if not asked and not has_tracker():
        log.warning(
            "cuVSLAM is not installed, so camera %r is shown in the fixed view: "
            "`%s` installs it (the guide, 'Add the stabilized view')",
            name,
            FETCH_COMMAND,
        )
        return plain("cuVSLAM is not installed")
    _check_as_the_viewer(raw, path)
    try:
        config = AppConfig.from_mapping(
            _own_form(raw, camera, path), path, display_mode
        )
    except ConfigError as exc:
        raise ConfigError(
            f"{exc} (camera {name!r} is shown in the stabilized view, so its entry is read as this "
            "example's own keys: display.placements.<name> is `placement`, "
            "display.controls is `controls`, display.window is `display`)"
        ) from exc
    unused = [f"display.{key}" for key in _VIEWER_ONLY if key in display]
    unused += [
        f"display.controls.{key}"
        for key in display.get("controls") or {}
        if key not in _CONTROL_KEYS and key != "enabled"
    ]
    if unused:
        log.warning(
            "%s: camera %r is shown in the stabilized view, and %s %s read by "
            "the fixed view alone: not used%s",
            path,
            name,
            ", ".join(unused),
            "is" if len(unused) == 1 else "are",
            " (--xr-wait sets the wait for the headset)" if "xr" in display else "",
        )
    return RunPlan(config, f"stabilized view: camera {name!r} is tracked", listed=raw)


def _check_as_the_viewer(raw: dict, path: Path) -> None:
    """What the camera package's viewer checks of a list's ``display``, by
    its own code, for a list whose camera is tracked here: a shape or a
    compositor it does not know and a misspelt ``display.controls`` key are
    refused in its words, and a misspelt placement key gets its warning."""
    try:
        # In the headset mode: the one check that depends on the mode is of
        # shapes a tracked picture does not have.
        cameras.check_display(raw, "xr")
    except ImportError as exc:
        raise ConfigError(
            f"{path}: a camera list is read with the camera package, which "
            f"cannot be imported here: run `{cameras.INSTALL}` (the guide's "
            f"'Setup'): {exc}"
        ) from exc
    except (ValueError, TypeError, SystemExit) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def _placement_of(camera: dict, raw: dict) -> dict:
    display = raw.get("display") or {}
    return (display.get("placements") or {}).get(camera["name"]) or {}


def _why_not_trackable(camera: dict, raw: dict, path: Path) -> str:
    """Why this example cannot track ``camera``, as a sentence that names
    it, or an empty string."""
    who = f"camera {camera['name']!r}"
    source = str(raw.get("source") or "local").lower()
    if source != "local":
        return (
            f"{who} arrives by {source}, and the stabilized view opens its camera here"
        )
    shape = str(_placement_of(camera, raw).get("shape", "quad")).lower()
    if shape != "quad":
        return f"{who} is shown on a {shape}, and the stabilized view's picture is a flat plane"
    sources = _camera_sources(path)
    try:
        traits = sources.describe_stereo_camera(camera)
    except (ValueError, TypeError, KeyError) as exc:
        return str(exc)  # the camera package's sentence names the camera
    if not traits.calibrated:
        return (
            f"{who} stores no stereo calibration; this example's own form "
            "names a calibration file in source.calibration"
        )
    return ""


def _own_form(raw: dict, camera: dict, path: Path) -> dict:
    """The sections of this example's form for the one tracked ``camera`` of
    the camera list ``raw``."""
    display = raw.get("display") or {}
    placement = dict(_placement_of(camera, raw))
    if isinstance(placement.get("lock_mode"), str):
        # As the viewer reads it, in any case.
        placement["lock_mode"] = placement["lock_mode"].lower()
    window = display.get("window") or {}
    # The camera package's viewer gives the runtime its defaults also when
    # the list states none, so a tracked list gets them too.
    own_display = {
        "mode": str(display.get("mode", "xr")).lower(),
        "cloudxr": display.get("cloudxr") or {},
    }
    for key in ("width", "height"):
        if key in window:
            own_display[f"window_{key}"] = window[key]
    compositor = str(placement.get("compositor", "openxr")).lower()
    # The value the built-in compositor went by before it was renamed.
    compositor = {"televiz": "builtin"}.get(compositor, compositor)
    picture = _camera_sources(path).describe_stereo_camera(camera).picture
    own = {
        "display": own_display,
        "source": {"camera": camera},
        "placement": {k: placement[k] for k in _PLACEMENT_KEYS if k in placement},
        "render": {
            # A tracked camera has both eyes; one shown as the picture of
            # its one colour sensor has that image for both.
            "stereo": not picture,
            "composition": compositor,
        },
    }
    for section in TRACKER_SECTIONS:
        if section in raw:
            own[section] = raw[section]
    listed_controls = display.get("controls") or {}
    if "bindings" not in own and listed_controls.get("enabled", True):
        own["bindings"] = dict(VIEWER_LAYOUT)
    # The list's stick settings, and over them the keys of a `controls`
    # section, which is this example's.
    shared = {k: listed_controls[k] for k in _CONTROL_KEYS if k in listed_controls}
    if "controls" not in own:
        own["controls"] = shared
    elif isinstance(own["controls"], dict):
        own["controls"] = {**shared, **own["controls"]}
    return own
