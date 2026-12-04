# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Deployment station YAML: resolved once at backend startup into one immutable station value.

``EGOCAP_STATION_CONFIG`` points at a YAML file describing this station's identity, operator,
initial task, recording output root, the writer every camera is recorded with (``recording.video_encoder`` and
``recording.video_encoder_options``), its overrides of the capture-QC thresholds (``data_check``) and the cameras
to request from CaptureServer. Unset
preserves the existing configuration-free development workflow (the deployment station label,
freeform task editing, no cameras requested). Set but unreadable or invalid is a hard
recording-configuration failure, never a silent fallback to a development default -- see
:class:`StationConfigError`. ``operator_name`` never auto-commits an active operator; whether it
even prefills the entry field's draft text is controlled separately by ``auto_fill_operator_name``
(default off), so an unconfigured or explicit-false station always starts with an empty draft that
the operator fills in themselves.

Only the fields in :class:`ResolvedStation` are consumed; everything else in the YAML (hardware,
visualization, or any other section) is read by nobody here and never passed downstream. The
``cameras`` field is itself a small ``name``/``type`` projection of ``video_sources`` -- the
fuller per-source declaration (``frame_type``, ``params``) is reference data for other tooling, not consumed
here; the exceptions are the ``alignment`` and ``data_check`` sections.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

import yaml

from capture_server import protocol as p
from egocap.recording.capture_qc_policy import CaptureQcPolicyError, validate_section
from egocap.recording.video_writer_backends import VideoEncoderKind, resolve_video_encoder_options

STATION_CONFIG_ENV = "EGOCAP_STATION_CONFIG"
_DEFAULT_FLAT_STATION_ID = "station_01"
#: Matches capture_server.protocol's own BeginRequest.cameras limit -- checked here too so an
#: over-limit YAML is a configuration error, not a later capture-startup failure.
_MAX_CAMERAS = 3
#: The tracking sources the recorder takes a latency for.
_TRACKING_SOURCES = ("pico_controller", "manus_glove")


#: The writer used when a station names none: software H.264.
DEFAULT_VIDEO_ENCODER = "ffmpeg_h264"

#: Names that can be nothing but a storage credential, wherever they stand. A station file may sit in a source
#: tree, so none belongs in it: the upload key lives in the keychain (upload_keychain.py). Names with other
#: honest uses (an endpoint, a bucket, a session token of a camera or a streaming room) are not refused.
_CREDENTIAL_KEYS = frozenset({"access_key", "access_key_id", "secret_key", "secret_access_key"})
#: The section that could only be an attempt to configure upload here. A plain yes or no under this name is
#: another tool's flag and is left alone, and so is every other name: ``storage`` is an ordinary word for a
#: station's own disk.
_UPLOAD_SECTIONS = frozenset({"upload"})


class StationConfigError(ValueError):
    """Raised for a configured-but-invalid station YAML. Must block new recordings, never be
    silently replaced by a development default -- the caller (app.py's lifespan) surfaces this as
    a readiness-check reason that blocks recording admission, NOT a backend startup crash: capture
    preview has nothing to do with recording configuration and must keep working regardless."""


@dataclass(frozen=True)
class ResolvedStation:
    """The one immutable station value startup resolves from YAML; nothing here is mutated after load."""

    station_id: str
    station_label: str | None
    operator_name: str
    auto_fill_operator_name: bool
    task_description: str | None
    data_dir: Path | None
    cameras: tuple[p.CameraSelection, ...]
    #: Estimated seconds of device-to-host delay per tracking source, from ``alignment.tracking_latency_s``. Only
    #: a source named there is recorded as a qualified estimate; the others cannot be time-aligned.
    latency: dict[str, float]
    #: The camera that sets the timeline for automatic time alignment of kept episodes; None turns it off.
    alignment_index: str | None
    #: The final writer every recorded camera uses (``recording.video_encoder``); the default software H.264 writer
    #: when unset.
    video_encoder: str = DEFAULT_VIDEO_ENCODER
    #: ``recording.video_encoder_options`` (crf, preset, pix_fmt), validated for ``video_encoder``; None keeps the
    #: writer's defaults.
    video_encoder_options: dict[str, Any] | None = None
    #: The station's ``data_check`` section as written: its overrides of the capture-QC defaults, validated key by
    #: key at load. None when the station sets none.
    data_check: dict[str, Any] | None = None


class _DuplicateKeyLoader(yaml.SafeLoader):
    """A ``SafeLoader`` that refuses a mapping with a repeated key, instead of silently keeping the last one."""


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    seen: set[Any] = set()
    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if key in seen:
            raise StationConfigError(f"duplicate key {key!r} in station configuration")
        seen.add(key)
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_DuplicateKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _safe_load_no_duplicates(text: str) -> Any:
    return yaml.load(text, Loader=_DuplicateKeyLoader)


def _str_field(meta: dict, key: str) -> str | None:
    """A ``meta`` field that, if present, must be a string -- never silently coerced from another type."""
    if key not in meta:
        return None
    value = meta[key]
    if not isinstance(value, str):
        raise StationConfigError(f"{key!r} must be a string, got {type(value).__name__}")
    return value


def _bool_field(meta: dict, key: str, default: bool) -> bool:
    """A ``meta`` field that, if present, must be a bool -- never silently coerced from another type."""
    if key not in meta:
        return default
    value = meta[key]
    if not isinstance(value, bool):
        raise StationConfigError(f"{key!r} must be a boolean, got {type(value).__name__}")
    return value


def _resolve_cameras(station_id: str, entry: dict) -> tuple[p.CameraSelection, ...]:
    """The ``name``/``type`` client selection requested from CaptureServer, from ``video_sources``.
    An absent ``video_sources`` key is an explicit empty selection."""
    video_sources = entry.get("video_sources", [])
    if not isinstance(video_sources, list):
        raise StationConfigError(f"station {station_id!r}: 'video_sources' must be a list")
    if len(video_sources) > _MAX_CAMERAS:
        raise StationConfigError(f"station {station_id!r}: video_sources supports at most {_MAX_CAMERAS} entries")
    cameras: list[p.CameraSelection] = []
    seen_names: set[str] = set()
    for i, source in enumerate(video_sources):
        if not isinstance(source, dict):
            raise StationConfigError(f"station {station_id!r}: video_sources[{i}] must be a mapping")
        name = source.get("name")
        if not isinstance(name, str) or not name:
            raise StationConfigError(f"station {station_id!r}: video_sources[{i}].name must be a nonempty string")
        if name in seen_names:
            raise StationConfigError(f"station {station_id!r}: duplicate video source name {name!r}")
        seen_names.add(name)
        source_type = source.get("type")
        if source_type != "oak_camera":
            raise StationConfigError(
                f"station {station_id!r}: video_sources[{i}].type {source_type!r} is not 'oak_camera'"
            )
        cameras.append(p.CameraSelection(name=name, type=p.CameraType.OAK_D_COLOR))
    return tuple(cameras)


def _mapping_or_empty(station_id: str, container: dict, key: str, label: str) -> dict:
    """``container[key]`` as a mapping: absent or null is empty, any other non-mapping is an error."""
    value = container.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise StationConfigError(f"station {station_id!r}: {label} must be a mapping")
    return value


def _resolve_latency(station_id: str, entry: dict) -> dict[str, float]:
    """The finite, non-negative seconds in ``alignment.tracking_latency_s``, keyed by tracking source."""
    section = _mapping_or_empty(station_id, entry, "alignment", "'alignment'")
    configured = _mapping_or_empty(station_id, section, "tracking_latency_s", "alignment.tracking_latency_s")
    latency: dict[str, float] = {}
    for name, seconds in configured.items():
        if name not in _TRACKING_SOURCES:
            raise StationConfigError(f"station {station_id!r}: tracking_latency_s names unknown source {name!r}")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 <= seconds < float("inf"):
            raise StationConfigError(
                f"station {station_id!r}: tracking_latency_s.{name} must be a finite number of seconds >= 0"
            )
        latency[name] = float(seconds)
    return latency


def tracking_without_latency(station: ResolvedStation | None, *, gloves: bool) -> tuple[str, ...]:
    """The tracking sources a station that aligns its takes records and sets no latency for.

    A take is time-aligned only when every source that took part has a qualified time, and a tracking source
    has one only when ``alignment.tracking_latency_s`` names it. So while this is not empty every data take of
    the station is left without an aligned copy. Empty for a station that names no index camera: it aligns
    nothing and needs no latency. ``gloves`` is whether the station records gloves; one that does not is not
    asked for their latency.
    """
    if station is None or station.alignment_index is None:
        return ()
    recorded = _TRACKING_SOURCES if gloves else _TRACKING_SOURCES[:1]
    return tuple(name for name in recorded if name not in station.latency)


def _resolve_alignment_index(station_id: str, entry: dict) -> str | None:
    """The index camera for automatic alignment: ``alignment.index_source``, which has no default.

    None (alignment off) when it is not set or ``alignment.enabled`` is false. It must name a camera the
    station records with a sensor capture time, which is checked each time a session opens.
    """
    section = _mapping_or_empty(station_id, entry, "alignment", "'alignment'")
    if not _bool_field(section, "enabled", default=True):
        return None
    return _str_field(section, "index_source") or None


def _resolve_video_encoder(station_id: str, recording: dict) -> tuple[str, dict[str, Any] | None]:
    """The final recording writer and its options from the ``recording`` section, validated up front.

    A bad value fails station load rather than the first take. Availability is not probed here: a missing or
    failing encoder surfaces through the writer's own start and release errors, with no software fallback.
    """
    # Null means unset, like data_dir and the options: the default writer.
    encoder = recording.get("video_encoder")
    if encoder is None:
        encoder = DEFAULT_VIDEO_ENCODER
    options = recording.get("video_encoder_options")
    if encoder not in get_args(VideoEncoderKind):
        raise StationConfigError(f"station {station_id!r}: recording.video_encoder {encoder!r} is not supported")
    try:
        resolve_video_encoder_options(encoder, options)
    except (TypeError, ValueError) as error:
        # A malformed value (for example a list for preset) can reach the validator as a TypeError.
        raise StationConfigError(f"station {station_id!r}: recording.video_encoder_options: {error}") from error
    return encoder, (dict(options) if options else None)


def _resolve_data_check(station_id: str, entry: dict) -> dict[str, Any] | None:
    """The station's ``data_check`` section, refused whole when one key is unknown, mistyped or out of range.

    A bad threshold fails station load rather than the first take: it would otherwise decide what happens to
    recorded media.
    """
    section = entry.get("data_check")
    if section is None:
        return None
    try:
        validate_section(section, station=True)
    except CaptureQcPolicyError as error:
        raise StationConfigError(f"station {station_id!r}: data_check: {error}") from error
    return section


def _refuse_credentials(node: Any) -> None:
    """Refuse a station file that holds a storage credential's name anywhere in it.

    The name is reported and never its value: the message goes to the backend log.
    """
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and key.lower() in _CREDENTIAL_KEYS:
                raise StationConfigError(
                    f"the station file has the key {key!r}: the upload access key is entered on the page's "
                    "Upload tab and kept in the keychain, never in this file"
                )
            _refuse_credentials(value)
    elif isinstance(node, list):
        for item in node:
            _refuse_credentials(item)


def _refuse_upload_sections(entry: Any) -> None:
    """Refuse an ``upload`` section at the top of a station file or of one station's entry, unless it is a
    plain yes or no: where recordings are uploaded is not configured here."""
    if not isinstance(entry, dict):
        return
    for key, value in entry.items():
        if isinstance(key, str) and key.lower() in _UPLOAD_SECTIONS and not isinstance(value, bool):
            raise StationConfigError(
                f"the station file has a section {key!r}: where recordings are uploaded is entered on the "
                "page's Upload tab, never in this file"
            )


def _refuse_upload_values(data: dict) -> None:
    """Refuse a station file that tries to configure upload or holds a storage credential (see the two
    checks). Looked at before anything is read from the file."""
    _refuse_credentials(data)
    _refuse_upload_sections(data)
    stations = data.get("stations")
    for entry in stations.values() if isinstance(stations, dict) else ():
        _refuse_upload_sections(entry)


def _resolve_one_station(station_id: str, entry: Any, config_dir: Path) -> ResolvedStation:
    """Build a :class:`ResolvedStation` from one station's parsed mapping."""
    if not isinstance(entry, dict):
        raise StationConfigError(f"station {station_id!r} must be a mapping")
    meta = entry.get("meta", {})
    if not isinstance(meta, dict):
        raise StationConfigError(f"station {station_id!r}: 'meta' must be a mapping")
    recording = entry.get("recording", {})
    if not isinstance(recording, dict):
        raise StationConfigError(f"station {station_id!r}: 'recording' must be a mapping")

    data_dir_raw = recording.get("data_dir")
    data_dir: Path | None = None
    if data_dir_raw is not None:
        if not isinstance(data_dir_raw, str) or not data_dir_raw:
            raise StationConfigError(f"station {station_id!r}: recording.data_dir must be a nonempty string")
        candidate = Path(data_dir_raw).expanduser()
        # Relative paths resolve against the configuration file's own directory, not the process cwd.
        data_dir = candidate if candidate.is_absolute() else (config_dir / candidate)

    operator_name = _str_field(meta, "operator_name") or ""
    video_encoder, video_encoder_options = _resolve_video_encoder(station_id, recording)

    return ResolvedStation(
        station_id=station_id,
        station_label=_str_field(meta, "egocap_station_name"),
        operator_name=operator_name,
        # Off by default: an unconfigured or explicit-false station never prefills the operator
        # entry field, so a fresh browser always starts with the operator typing their own name.
        auto_fill_operator_name=_bool_field(meta, "auto_fill_operator_name", default=False),
        task_description=_str_field(meta, "task_description"),
        data_dir=data_dir,
        cameras=_resolve_cameras(station_id, entry),
        latency=_resolve_latency(station_id, entry),
        alignment_index=_resolve_alignment_index(station_id, entry),
        video_encoder=video_encoder,
        video_encoder_options=video_encoder_options,
        data_check=_resolve_data_check(station_id, entry),
    )


def recording_output_root(station_data_dir: Path | None) -> Path:
    """Where recordings are written: the station file's ``recording.data_dir`` when it names one, else the
    fixed development default, ``./recordings``, which is relative to the backend's working directory. One
    rule, for the backend and for the launcher, which starts the backend in the example's directory and finds
    the saved camera roles under that directory before the backend runs."""
    if station_data_dir is not None:
        return station_data_dir
    return Path("./recordings").expanduser()


def load_station_config(path: Path | None) -> ResolvedStation | None:
    """Load and validate the station YAML at *path*.

    Returns ``None`` when *path* is ``None`` (``EGOCAP_STATION_CONFIG`` unset): the caller keeps the
    existing configuration-free development workflow in that case. A configured-but-invalid file
    raises :class:`StationConfigError`, which the caller must treat as a hard recording-configuration
    failure (blocking new recording admission) -- never caught here and silently replaced with a
    default, and never treated as a reason to fail backend startup itself.
    """
    if path is None:
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise StationConfigError(f"cannot read station configuration {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise StationConfigError(f"station configuration {path} is not valid UTF-8: {exc}") from exc
    try:
        data = _safe_load_no_duplicates(text)
    except yaml.YAMLError as exc:
        raise StationConfigError(f"station configuration {path} is not valid YAML: {exc}") from exc
    except (ValueError, TypeError) as exc:
        # Expected read/parse failures PyYAML doesn't wrap as YAMLError itself: an
        # out-of-range date/timestamp scalar (plain ValueError from the stdlib datetime
        # construction) or an unhashable mapping key (TypeError from our own duplicate-key
        # check above) -- both are configuration-content problems, not programming errors, so
        # they belong behind StationConfigError same as any other malformed-file case.
        raise StationConfigError(f"station configuration {path} is not valid: {exc}") from exc
    if not isinstance(data, dict):
        raise StationConfigError(f"station configuration {path} must be a mapping")
    # Before anything is read from it: a file that names a storage is refused whole.
    _refuse_upload_values(data)

    config_dir = path.resolve().parent
    if "stations" in data:
        stations = data["stations"]
        if not isinstance(stations, dict) or not stations:
            raise StationConfigError(f"station configuration {path}: 'stations' must be a nonempty mapping")
        # dict preserves YAML document order (both PyYAML's default loader and ours construct in document
        # order), so the first key is the first entry in file order -- only the first station is read;
        # there is no selector for a file with more than one.
        first_id = next(iter(stations))
        return _resolve_one_station(first_id, stations[first_id], config_dir)

    flat_meta = data.get("meta", {})
    flat_meta = flat_meta if isinstance(flat_meta, dict) else {}
    station_id = _str_field(flat_meta, "egocap_station_name")
    return _resolve_one_station(station_id or _DEFAULT_FLAT_STATION_ID, data, config_dir)


def station_config_path_from_env() -> Path | None:
    """The configured station YAML path, or ``None`` when ``EGOCAP_STATION_CONFIG`` is unset/blank."""
    raw = os.environ.get(STATION_CONFIG_ENV)
    return Path(raw).expanduser() if raw else None
