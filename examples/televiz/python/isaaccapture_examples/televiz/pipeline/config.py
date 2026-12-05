# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""YAML to typed config dataclasses.

Strict: an unknown key is an error, so a typo fails at startup instead of
being ignored. The keys inside ``source.camera`` are the exception: that
entry goes to the camera package as it is, and the camera package ignores a key it does not
know. Relative paths resolve against the config file's directory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

import yaml

from .. import cameras
from .actions import CONTROLLER_AXES, CONTROLLER_INPUTS, UNBOUND, Action, Axis

D = TypeVar("D")


class ConfigError(ValueError):
    pass


def _from_mapping(cls: Type[D], data: Any, context: str) -> D:
    """Instantiate dataclass ``cls`` from a YAML mapping, strictly."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{context}: expected a mapping, got {type(data).__name__}")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(
            f"{context}: unknown key(s) {sorted(unknown, key=str)}; "
            f"known: {sorted(known)}"
        )
    # A dataclass checks no types: it would keep a quoted number as text.
    wrong = _wrong_type(cls, data, context)
    if wrong:
        raise ConfigError(wrong)
    return cls(**data)


#: What a key's annotation accepts, and how the message names it.
_TYPES = {
    "float": ((int, float), "a number"),
    "int": (int, "a whole number"),
    "bool": (bool, "true or false"),
    "str": (str, "text"),
}

#: Keys and whole sections the type check leaves alone, because the code
#: that reads them refuses a wrong value in words of its own: resolve_camera,
#: PlacementConfig, DisplayConfig and BindingsConfig.
_OWN_CHECK = ("source.camera", "placement.size", "display.cloudxr", "bindings")


def _wrong_type(cls, data: dict, context: str) -> str:
    """``context.key takes ..., got ...`` for the first value in ``data``
    that is of another type than its key's annotation, or an empty string."""
    for f in fields(cls):
        key = f"{context}.{f.name}"
        if f.name not in data or key in _OWN_CHECK or context in _OWN_CHECK:
            continue
        value, kind = data[f.name], str(f.type)
        if kind.startswith("Optional["):
            if value is None:
                continue
            kind = kind[len("Optional[") : -1]
        accepted, name = _TYPES[kind]
        # True and False are ints to Python, but not numbers to a config,
        # and neither are YAML's .nan and .inf.
        is_flag = isinstance(value, bool) and kind != "bool"
        endless = isinstance(value, float) and not math.isfinite(value)
        if is_flag or endless or not isinstance(value, accepted):
            return f"{key} takes {name}, got {value!r}"
    return ""


@dataclass(frozen=True)
class DisplayConfig:
    # xr: the stabilized stereo view in a headset. window: the same plane
    # in a desktop window, looked at with the mouse. none: no display, to
    # read the stages' rates.
    mode: str = "xr"
    window_width: int = 1280
    window_height: int = 720
    window_fov_deg: float = 70.0  # vertical, of the window's camera
    # xr: variables for the CloudXR runtime this example starts, by name, as
    # the camera package's `display.cloudxr` takes them, over its
    # defaults (no wait for a pose, foveation by the runtime). Left out,
    # the runtime starts with the environment it is given.
    cloudxr: Optional[dict] = None

    def __post_init__(self) -> None:
        if self.mode not in ("xr", "window", "none"):
            raise ConfigError(f"display.mode must be xr|window|none, got {self.mode!r}")
        if self.cloudxr is not None and not isinstance(self.cloudxr, dict):
            raise ConfigError(
                "display.cloudxr must be a mapping of NAME: value, got "
                f"{type(self.cloudxr).__name__}"
            )
        if self.window_width <= 0 or self.window_height <= 0:
            raise ConfigError(
                "display.window_width and window_height must be positive, got "
                f"{self.window_width}x{self.window_height}"
            )
        if not 20.0 <= self.window_fov_deg <= 120.0:
            raise ConfigError(
                "display.window_fov_deg must be within 20..120, got "
                f"{self.window_fov_deg}"
            )


@dataclass(frozen=True)
class SourceConfig:
    # The camera: one camera entry in the camera package's format, handed
    # to the camera package as it is. The guide's Cameras and Streaming page documents the keys.
    camera: Optional[dict] = None
    # Stereo calibration YAML, for a camera that stores none, such as a
    # recording. A camera that stores its own does not use it.
    calibration: str = ""
    # cv2.stereoRectify free scaling, for images this example rectifies; the
    # result is cropped to the rectangle valid in both eyes. 0 zooms in
    # until valid pixels fill the frame: the sensor's resolution, less of
    # the view at the edges. 1 zooms out until every source pixel is
    # inside: all of the valid view in fewer pixels, far fewer with a wide
    # lens. -1 uses the rectification stored in the calibration file.
    rectify_alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.rectify_alpha != -1.0 and not 0.0 <= self.rectify_alpha <= 1.0:
            raise ConfigError(
                "source.rectify_alpha must be -1 (use the stored rectification) "
                f"or in [0, 1], got {self.rectify_alpha}"
            )


@dataclass(frozen=True)
class PoseConfig:
    type: str = "cuvslam"  # cuvslam | none
    # vo: stereo visual odometry, smooth but it drifts. slam: odometry plus
    # loop closure over a small map, whose corrections come back with the
    # tracked pose.
    mode: str = "slam"
    # Box-filter the pair fed to the tracker; the displayed image keeps its
    # resolution. Near-VGA input tracks more stably than high resolution.
    # 0 picks the largest of 4, 2, 1 that keeps the width at 640 or more.
    downsample: int = 0
    # slam only. False runs loop closure on background workers and the
    # correction arrives a few frames later. True runs it on the tracking
    # thread: same-frame corrections, and a longer call when a loop closes.
    sync: bool = False
    # In a file with a `cameras` list: the name of the camera that is
    # tracked. Left out, a single camera that can be tracked is.
    camera: str = ""

    def __post_init__(self) -> None:
        if self.type not in ("cuvslam", "none"):
            raise ConfigError(f"pose.type must be cuvslam|none, got {self.type!r}")
        if self.mode not in ("vo", "slam"):
            raise ConfigError(f"pose.mode must be vo|slam, got {self.mode!r}")
        if isinstance(self.downsample, bool) or self.downsample not in (0, 1, 2, 4):
            raise ConfigError(
                f"pose.downsample must be 0 (auto), 1 (off), 2 or 4, got "
                f"{self.downsample!r}"
            )


@dataclass(frozen=True)
class CorrectionsConfig:
    # What is done to the tracker's pose before it is published. The
    # tracker itself is the pose section.
    #
    # Hold the first pose for this long while averaging the accelerometer,
    # then turn the world so its vertical is true gravity. 0 skips it, and
    # a camera without an IMU skips it with a warning; the world is then
    # level with the camera's first pose.
    gravity_align_s: float = 2.0

    def __post_init__(self) -> None:
        if self.gravity_align_s < 0:
            raise ConfigError(
                f"corrections.gravity_align_s must be >= 0, got {self.gravity_align_s}"
            )


#: What installs the camera package, whose cameras, placements and
#: controls this one uses. The guide's "Setup" gives the same line.
CAMERA_PACKAGE_INSTALL = cameras.INSTALL

#: The camera package's controller layout, with the stabilization on
#: the button that cycles its shapes. A camera list whose camera is tracked
#: gets it unless the file binds its own.
VIEWER_LAYOUT = {
    "recenter": "right_thumbstick",
    "lock_mode": "right_primary",
    "mono_stereo": "right_secondary",
    "reset": "left_secondary",
    "stabilization": "left_primary",
    "size": "left_thumbstick_x",
    "height": "left_thumbstick_y",
    "stereo_gap": "right_thumbstick_x",
}

#: How the picture follows the operator (render/placement.py).
LOCK_MODES = ("world", "head", "gimbal", "lazy")
#: The widest gap between the two eyes' planes, either way, in centimetres:
#: the range of the camera package's stick.
MAX_STEREO_PLANE_DISTANCE_CM = 10.0


@dataclass(frozen=True)
class PlacementConfig:
    # Where the picture sits, in the keys of the camera package's
    # `display.placements` block, which the guide's Cameras and Streaming page describes.
    #
    # gimbal: the picture follows your position and turns with the camera.
    # world: it stays where it was seated and turns with the camera.
    # lazy: as world, and it comes back in front of you once it is no
    # longer there.
    # head: it stays in front of your eyes, and nothing is stabilized.
    lock_mode: str = "gimbal"
    # Metres from the viewer.
    distance: float = 2.0
    # [width, height] in metres. Left out, the picture covers the camera's
    # field of view, at any distance.
    size: Optional[list] = None
    # Metres to the right and up of straight ahead, as the camera sees it
    # (in head mode, as you do).
    offset_x: float = 0.0
    offset_y: float = 0.0
    # lazy: with the picture this many degrees from where you look, or
    # this many metres from where it would be seated now, for the delay,
    # it comes back over the transition. A distance of 0 leaves the
    # angle alone to decide.
    look_away_angle_deg: float = 45.0
    reposition_distance: float = 0.5
    reposition_delay_s: float = 0.5
    transition_duration_s: float = 0.3
    # The gap between the two eyes' planes, in centimetres: a wider one
    # sets the whole scene farther back.
    stereo_plane_distance_cm: float = 0.0

    def __post_init__(self) -> None:
        if self.lock_mode not in LOCK_MODES:
            raise ConfigError(
                f"placement.lock_mode must be {'|'.join(LOCK_MODES)}, got "
                f"{self.lock_mode!r}"
            )
        if self.distance <= 0.0:
            raise ConfigError(f"placement.distance must be > 0, got {self.distance}")
        size = self.size
        if size is not None and not (
            isinstance(size, (list, tuple))
            and len(size) == 2
            and all(
                isinstance(side, (int, float))
                and not isinstance(side, bool)
                and math.isfinite(side)
                and side > 0
                for side in size
            )
        ):
            raise ConfigError(
                "placement.size takes [width, height] in metres, both above 0, "
                f"got {size!r}"
            )
        if abs(self.stereo_plane_distance_cm) > MAX_STEREO_PLANE_DISTANCE_CM:
            raise ConfigError(
                "placement.stereo_plane_distance_cm must be within "
                f"-{MAX_STEREO_PLANE_DISTANCE_CM:g}..{MAX_STEREO_PLANE_DISTANCE_CM:g}, "
                f"got {self.stereo_plane_distance_cm}"
            )
        if not 0.0 <= self.look_away_angle_deg <= 180.0:
            raise ConfigError(
                "placement.look_away_angle_deg must be within 0..180, got "
                f"{self.look_away_angle_deg}"
            )
        for name in (
            "reposition_distance",
            "reposition_delay_s",
            "transition_duration_s",
        ):
            if getattr(self, name) < 0.0:
                raise ConfigError(
                    f"placement.{name} must be 0 or above, got {getattr(self, name)}"
                )


@dataclass(frozen=True)
class RenderConfig:
    # True textures the right eye from the right camera.
    stereo: bool = True
    # openxr: the runtime composites the plane. builtin: Isaac Capture's
    # compositor draws it, for a runtime that shows a native quad black.
    composition: str = "openxr"

    def __post_init__(self) -> None:
        if self.composition not in ("openxr", "builtin"):
            raise ConfigError(
                f"render.composition must be openxr|builtin, got {self.composition!r}"
            )


@dataclass(frozen=True)
class ViewpointConfig:
    # A recenter moves the one transform between the tracker's map and the
    # headset's world (render/viewpoint.py).
    #
    # Recenter onto the first tracked pose, so the view starts in front of
    # the operator.
    recenter_on_first_pose: bool = True
    # Recenter when the headset's own origin jumps, which is what a
    # recenter on the client looks like from here. Off: a pose stream that
    # stalls and catches up while the head moves looks the same, and that
    # recenter moves a picture its lock mode holds in place.
    auto_relatch: bool = False
    # Recenter when the head stays farther than this from the anchor. 0 off.
    auto_recenter_threshold_m: float = 0.0
    # gravity: a recenter changes heading and position only, so it does
    # not tilt the picture against the map. It assumes the map's vertical
    # is true, which corrections.gravity_align_s measures with an IMU.
    # Without one, a new map is level with the camera as it is held at
    # the recenter: hold it level then. 6dof: match the full head and
    # camera attitudes; any disagreement between them tilts the world.
    latch: str = "gravity"
    # The eye placed at the camera's optical centre: left|right|midpoint.
    anchor_eye: str = "left"

    def __post_init__(self) -> None:
        if self.auto_recenter_threshold_m < 0:
            raise ConfigError("viewpoint.auto_recenter_threshold_m must be >= 0")
        if self.latch not in ("gravity", "6dof"):
            raise ConfigError(
                f"viewpoint.latch must be gravity|6dof, got {self.latch!r}"
            )
        if self.anchor_eye not in ("left", "right", "midpoint"):
            raise ConfigError(
                f"viewpoint.anchor_eye must be left|right|midpoint, got "
                f"{self.anchor_eye!r}"
            )


@dataclass(frozen=True)
class BindingsConfig:
    # Which controller input does what (pipeline/actions.py). Nothing is
    # bound by default: controllers worn for teleoperation already give
    # their buttons a meaning. The shipped configs bind the layout of the
    # camera package, and `none` takes a binding away.
    #
    # An action fires on the press of its button: left_ or right_ plus
    # squeeze, trigger, primary, secondary, thumbstick; and left_menu. An
    # axis follows a stick: left_ or right_ plus thumbstick_x or
    # thumbstick_y. With a `hold`, both do so only while that input is
    # held. The space key is fixed.
    hold: str = UNBOUND
    recenter: str = UNBOUND
    lock_mode: str = UNBOUND
    mono_stereo: str = UNBOUND
    reset: str = UNBOUND
    stabilization: str = UNBOUND
    size: str = UNBOUND
    height: str = UNBOUND
    stereo_gap: str = UNBOUND

    @property
    def any_bound(self) -> bool:
        """Whether any action has a controller input. Without one the app
        opens no controller."""
        return any(
            getattr(self, f.name) != UNBOUND for f in fields(self) if f.name != "hold"
        )

    def __post_init__(self) -> None:
        sticks = [axis.value for axis in Axis]
        bindings = [action.value for action in Action] + sticks
        for name in ("hold", *bindings):
            value = getattr(self, name)
            if value == UNBOUND:
                continue
            if value is None or value is False:
                # YAML reads `null`, `~`, `off` and `no` as these.
                raise ConfigError(
                    f"bindings.{name}: write the word {UNBOUND} to leave it "
                    "without a controller input"
                )
            inputs = CONTROLLER_AXES if name in sticks else CONTROLLER_INPUTS
            if not isinstance(value, str) or value not in inputs:
                raise ConfigError(
                    f"bindings.{name}: {value!r} is not a controller "
                    f"{'stick axis' if name in sticks else 'input'}; use one of "
                    f"{sorted(inputs)}, or {UNBOUND}"
                )
        bound = {n: getattr(self, n) for n in bindings if getattr(self, n) != UNBOUND}
        for name, value in bound.items():
            if value == self.hold:
                raise ConfigError(
                    f"bindings.{name}: {value} is the hold input; an action needs "
                    "a button of its own"
                )
            twins = sorted(n for n, v in bound.items() if v == value)
            if len(twins) > 1:
                raise ConfigError(
                    f"bindings: {' and '.join(twins)} are both on {value}; "
                    "one input, one binding"
                )


@dataclass(frozen=True)
class ControlsConfig:
    # How the bound sticks change the view, in the keys of the camera package's
    # `display.controls`.
    hud: bool = True  # show in the headset what a press changed
    deadzone: float = 0.2  # a stick this near its centre is at rest
    # What a stick held all the way changes in a second.
    size_rate_m_per_s: float = 0.5
    offset_rate_m_per_s: float = 0.5
    plane_distance_rate_cm_per_s: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.deadzone < 1.0:
            raise ConfigError(
                f"controls.deadzone must be 0 or above and below 1, got {self.deadzone}"
            )
        for name in (
            "size_rate_m_per_s",
            "offset_rate_m_per_s",
            "plane_distance_rate_cm_per_s",
        ):
            if getattr(self, name) <= 0.0:
                raise ConfigError(
                    f"controls.{name} must be above 0, got {getattr(self, name)}"
                )


@dataclass(frozen=True)
class PipelineRunConfig:
    stats_interval_s: Optional[float] = None
    max_runtime_s: Optional[float] = None
    stop_timeout_s: float = 5.0

    def __post_init__(self) -> None:
        if self.stats_interval_s is not None and not self.stats_interval_s > 0:
            raise ConfigError(
                "pipeline.stats_interval_s must be above 0; leave it out for "
                "no statistics"
            )
        if self.max_runtime_s is not None and not self.max_runtime_s >= 0:
            raise ConfigError("pipeline.max_runtime_s must be 0 or above")
        if not (math.isfinite(self.stop_timeout_s) and self.stop_timeout_s > 0):
            raise ConfigError("pipeline.stop_timeout_s must be a time above 0")


_SECTIONS = {
    "display": DisplayConfig,
    "source": SourceConfig,
    "pose": PoseConfig,
    "corrections": CorrectionsConfig,
    "placement": PlacementConfig,
    "render": RenderConfig,
    "viewpoint": ViewpointConfig,
    "bindings": BindingsConfig,
    "controls": ControlsConfig,
    "pipeline": PipelineRunConfig,
}

# Source keys that name a file, resolved against the config's directory.
_SOURCE_PATHS = ("calibration",)


@dataclass(frozen=True)
class AppConfig:
    display: DisplayConfig = field(default_factory=DisplayConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    corrections: CorrectionsConfig = field(default_factory=CorrectionsConfig)
    placement: PlacementConfig = field(default_factory=PlacementConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    viewpoint: ViewpointConfig = field(default_factory=ViewpointConfig)
    bindings: BindingsConfig = field(default_factory=BindingsConfig)
    controls: ControlsConfig = field(default_factory=ControlsConfig)
    pipeline: PipelineRunConfig = field(default_factory=PipelineRunConfig)

    @staticmethod
    def load(path: str | Path, display_mode: Optional[str] = None) -> "AppConfig":
        """A file in this example's form: one camera, in ``source.camera``.
        ``display_mode`` replaces ``display.mode``, as ``--mode`` on the
        command line does, before the rules that span sections apply."""
        path = Path(path)
        return AppConfig.from_mapping(read_mapping(path), path, display_mode)

    @staticmethod
    def from_mapping(
        raw: dict, path: str | Path, display_mode: Optional[str] = None
    ) -> "AppConfig":
        """The config that ``raw`` holds, the sections of a file read from
        ``path``, which its relative paths are resolved against."""
        path = Path(path)
        unknown = set(raw) - set(_SECTIONS)
        if unknown:
            raise ConfigError(
                f"{path}: unknown top-level key(s) {sorted(unknown, key=str)}; "
                f"known: {sorted(_SECTIONS)}"
            )
        cfg = AppConfig(
            **{
                name: _from_mapping(cls, raw.get(name), name)
                for name, cls in _SECTIONS.items()
            }
        )
        base = path.resolve().parent
        resolved = {
            key: str(_resolve(base, getattr(cfg.source, key)))
            for key in _SOURCE_PATHS
            if getattr(cfg.source, key)
        }
        if cfg.source.camera is not None:
            # Imported late: the sources import this module.
            from ..sources.stereo_camera import resolve_camera

            resolved["camera"] = resolve_camera(cfg.source.camera, base)
        cfg = replace(cfg, source=replace(cfg.source, **resolved))
        context = str(path)
        if display_mode is not None:
            cfg = replace(cfg, display=replace(cfg.display, mode=display_mode))
            context = f"{path} (--mode {display_mode})"
        validate_cross_section(cfg, context)
        return cfg

    def describe(self) -> str:
        """The resolved config, as --check prints it."""
        lines = ["resolved config:"]
        for section_name in (f.name for f in fields(self)):
            section = getattr(self, section_name)
            lines.append(f"  {section_name}:")
            for f in fields(section):
                lines.append(f"    {f.name}: {getattr(section, f.name)}")
        return "\n".join(lines)


def read_mapping(path: Path) -> dict:
    """The mapping at the top of the YAML file ``path``."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config not found: {path}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return raw


def _resolve(base: Path, p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else base / path


def _check_recording(camera: dict) -> None:
    """Raise ConfigError when the camera is a recording whose file is not
    there, which the camera stage would be the first to find, at its start."""
    if camera.get("type") != "video":
        return
    recording = Path(str(camera["path"]))
    if not recording.is_file():
        raise ConfigError(
            f"source.camera: no recording at {recording}: none ships with this "
            "example, so name a side-by-side stereo recording of your own in "
            "the entry's path"
        )


def validate_cross_section(cfg: AppConfig, path) -> None:
    """Rules that span two sections."""
    # Here, so an entry the camera package refuses fails --check and not the first
    # frame. Imported late: the sources import this module.
    from ..sources.stereo_camera import check_camera

    try:
        picture = check_camera(
            cfg.source.camera, cfg.source.calibration, cfg.source.rectify_alpha
        )
        _check_recording(cfg.source.camera)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    # Without a display nothing is shown, in stereo or otherwise.
    if picture and cfg.render.stereo and cfg.display.mode != "none":
        raise ConfigError(
            f"{path}: this camera is shown as the picture of its one colour "
            "sensor, so render.stereo must be false"
        )
    if cfg.display.mode != "none" and cfg.pose.type == "none":
        raise ConfigError(
            f"{path}: display.mode {cfg.display.mode} needs a tracker "
            "(pose.type cuvslam): a frame is shown once it has its pose. To "
            "show a camera without tracking it, write it as a `cameras` list "
            "(the guide, 'Camera lists, and cameras that are not tracked')"
        )
