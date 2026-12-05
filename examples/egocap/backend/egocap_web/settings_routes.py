# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""GET /api/settings: the backend's effective configuration, read-only.

Everything reported here was set before the backend started, through the environment or the station YAML
(see backend/README.md). The page can inspect it so a misconfigured station is visible from the browser instead
of only from the launch shell, but it cannot change it: a restart is the only way to apply a new value, and the
browser is never a configuration source (config.py states the same rule for capture). Secrets are reported as
present or absent, never by value. The application lifespan resolves the snapshot once into
``app.state.settings``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from egocap.recording.capture_qc_policy import CaptureQcPolicy, effective_mapping

from . import recordings
from .config import CaptureStatusConfig, VisualizationConfig
from .preview_protocol import CAMERA_SAMPLE_HZ, TRACKING_SAMPLE_HZ
from .preview_routes import configured_allowed_origins, trusted_hostnames
from .recording_command import control_token_valid
from .station_config import ResolvedStation

router = APIRouter()

_NO_STORE = {"Cache-Control": "no-store"}


def _enum_name(value: Any) -> Any:
    """An enum member as its lower-case name; anything else as it is (the wire form avoids bare numbers)."""
    name = getattr(value, "name", None)
    return name.lower() if isinstance(name, str) else value


def camera_rule_notices(policy: CaptureQcPolicy) -> list[str]:
    """What an operator should know when this station does not run the camera rate rule as it is built in.

    The rule rejects a take whose camera averaged under 0.86 of its expected rate. A station's file, or the
    defaults file of a site, can switch it off, lower the fraction, or replace a camera's expected rate; the
    take is then kept and counted as saved with at most a warning. One sentence per way it was changed, and none
    when the rule runs as built in.
    """
    built_in = CaptureQcPolicy()
    if not policy.enabled:
        return ["Capture checks are switched off for this station: no take is judged, rejected or marked bad."]
    notices = []
    if not policy.camera_min_fps_enabled:
        notices.append(
            "The camera rate rule is switched off for this station: no take is rejected for a low camera rate."
        )
    elif policy.camera_min_fps_ratio < built_in.camera_min_fps_ratio:
        notices.append(
            f"The camera rate rule is relaxed for this station: a camera may fall to "
            f"{policy.camera_min_fps_ratio:g} of its expected rate (built in: {built_in.camera_min_fps_ratio:g})."
        )
    if policy.camera_expected_fps:
        rates = ", ".join(f"{name} at {fps:g} Hz" for name, fps in policy.camera_expected_fps)
        notices.append(
            f"This station sets its own expected camera rate ({rates}): the camera rate rule judges against "
            "that rate, not the camera's declared one."
        )
    return notices


@dataclass(frozen=True)
class EffectiveSettings:
    """What the backend is running with, resolved once at startup by the application lifespan."""

    capture: CaptureStatusConfig
    #: ``EGOCAP_STATION_CONFIG`` as given, or ``None`` when unset; ``station`` is ``None`` when unset or invalid.
    station_path: Path | None
    station: ResolvedStation | None
    #: The public (path-free) reason the station file was rejected, or ``None``.
    station_error: str | None
    recording_output_root: Path
    #: ``None`` when the 3D view settings could not be read; ``visualization_error`` then says why.
    visualization: VisualizationConfig | None
    visualization_error: str | None
    task_file_root: Path
    #: The capture-QC policy takes are judged by; ``None`` when it could not be read, and ``qc_error`` then holds
    #: the public (path-free) reason.
    qc_policy: CaptureQcPolicy | None = None
    qc_error: str | None = None

    def _quality_checks(self) -> dict[str, Any]:
        """The thresholds in force, the defaults file they started from and what the station changed.

        The file is named by base name and digest only: the page shows where the numbers came from, not where
        the file is. ``notices`` says in sentences when this station does not run the camera rate rule as built
        in, since nothing else on the page shows that a take is no longer rejected for a low camera rate.
        """
        policy = self.qc_policy
        if policy is None:
            return {
                "error": self.qc_error,
                "defaults_file": None,
                "defaults_sha256": None,
                "station_overrides": {},
                "effective": None,
                "notices": [],
            }
        overrides = {
            key: dict(value) if isinstance(value, tuple) else value
            for key, value in policy.source.station_overrides
        }
        return {
            "error": self.qc_error,
            "defaults_file": policy.source.defaults_file,
            "defaults_sha256": policy.source.defaults_sha256,
            "station_overrides": overrides,
            "effective": effective_mapping(policy),
            "notices": camera_rule_notices(policy),
        }

    def to_json(self) -> dict[str, Any]:
        """The wire form: plain JSON types, enum names instead of numbers, secrets as booleans."""
        capture, station, viz = self.capture, self.station, self.visualization
        # Origin policy and the recordings flag are read from the environment on every call,
        # the same way their own modules read them, so this view never disagrees with the behaviour it describes.
        trusted = trusted_hostnames()
        return {
            "capture": {
                "server_url": capture.capture_server_url,
                "station_label": capture.station_label,
                "profile_label": capture.profile_label,
                "sources": [_enum_name(source) for source in capture.sources],
                "plugins": [_enum_name(plugin) for plugin in capture.plugins],
                # CameraSelection is a TypedDict, so keys are read by subscript, not attribute.
                "cameras": [
                    {"name": camera["name"], "type": _enum_name(camera["type"])} for camera in capture.cameras
                ],
            },
            "preview": {"camera_sample_hz": CAMERA_SAMPLE_HZ, "tracking_sample_hz": TRACKING_SAMPLE_HZ},
            "station": {
                "path": str(self.station_path) if self.station_path is not None else None,
                "error": self.station_error,
                "id": station.station_id if station is not None else None,
                "operator_name": station.operator_name if station is not None else None,
                "auto_fill_operator_name": station.auto_fill_operator_name if station is not None else False,
                "task_description": station.task_description if station is not None else None,
                "data_dir": str(station.data_dir)
                if station is not None and station.data_dir is not None
                else None,
            },
            "recording": {"output_root": str(self.recording_output_root)},
            "quality_checks": self._quality_checks(),
            "visualization": {
                "error": self.visualization_error,
                "enabled": viz.enabled if viz is not None else False,
                "host": viz.host if viz is not None else None,
                "port": viz.port if viz is not None else None,
                "public_url": viz.public_url if viz is not None else None,
                "device": viz.device if viz is not None else None,
                "head_model": str(viz.head_model) if viz is not None and viz.head_model is not None else None,
                "head_model_scale": viz.head_model_scale if viz is not None else None,
            },
            "recordings_browser": {"enabled": recordings.enabled()},
            "task_files": {"dir": str(self.task_file_root), "available": self.task_file_root.is_dir()},
            "origins": {
                "allowed": sorted(configured_allowed_origins()),
                "trusted_hostnames": sorted(trusted) if trusted is not None else None,
            },
        }


@router.get("/api/settings")
async def read_settings(request: Request) -> JSONResponse:
    """The effective configuration as JSON; 503 until the lifespan has resolved it."""
    # Keep paths, operator identity and security policy behind the operator credential.
    context = getattr(request.app.state, "recording_context", None)
    if context is None:
        return JSONResponse({"detail": "settings are not resolved yet"}, status_code=503, headers=_NO_STORE)
    if not control_token_valid(request.headers.get("x-control-token"), context.control_token):
        return JSONResponse({"detail": "control token rejected"}, status_code=403, headers=_NO_STORE)
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        return JSONResponse({"detail": "settings are not resolved yet"}, status_code=503, headers=_NO_STORE)
    return JSONResponse(settings.to_json(), headers=_NO_STORE)
