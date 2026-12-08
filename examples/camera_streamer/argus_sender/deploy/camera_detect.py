# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Work out which SIPL route a Jetson's single head camera is attached to, from platform files and probe output.

Everything here is a pure function of text, so it is tested without hardware. `deploy_sender.py` reads the platform
files over ssh, runs one bounded vendor RAW capture per candidate route and feeds the output to this module; the
verdict never rests on a tool's exit status, only on completed frames.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

#: Completed RAW frames a probe must show; a teardown notification or a clean exit is not a frame.
MIN_FRAMES = 5
#: Bits one deserializer link occupies in a link mask: link N is `1 << (LINK_STRIDE * N)`.
LINK_STRIDE = 4


class Outcome(Enum):
    """What one probe established. Only DETECTED means the camera is on that route."""

    DETECTED = "detected"
    LOCK_NO_FRAMES = "lock_no_frames"
    INIT_FAILED = "init_failed"
    CONFIG_REJECTED = "config_rejected"
    TOOL_MISSING = "tool_missing"
    BUSY = "busy"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Route:
    """One declared single-module path through a platform file: which config, module, deserializer and link."""

    platform_path: str
    config_name: str
    module_name: str
    transport_index: int
    link_index: int
    #: Platform transport count, which fixes how many masks the sender's `link_masks` list carries.
    transports: int
    #: Position in the config's `cameraModules`; the sender's `device`, which masking does not renumber.
    module_index: int = 0

    def link_masks(self) -> list[int]:
        """The sender's `link_masks`: one mask per deserializer, with this link's bit on its own deserializer only."""
        masks = [0] * self.transports
        masks[self.transport_index] = 1 << (LINK_STRIDE * self.link_index)
        return masks

    def tool_mask(self) -> str:
        """The same masks as the vendor tool's `-m` argument."""
        return " ".join(f"0x{mask:04x}" for mask in self.link_masks())

    def key(self) -> tuple[str, str, int, int]:
        """Identity of the physical path; two files declaring the same one are equivalent."""
        return (
            self.config_name,
            self.module_name,
            self.transport_index,
            self.link_index,
        )


@dataclass
class RawResult:
    """What a RAW capture probe printed, reduced to the facts the verdict needs."""

    frames: int = 0
    fps_samples: list[float] = field(default_factory=list)
    timeouts: int = 0
    started: bool = False
    link_enabled: bool = False
    outcome: Outcome = Outcome.INCONCLUSIVE
    detail: str = ""


def file_digest(text: str) -> str:
    """A short stable fingerprint of a platform file, recorded with the evidence."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def routes_from_platform(path: str, text: str) -> list[Route]:
    """Every config's declared single-module routes in one platform file, or an empty list if it cannot be read.

    A config declaring several modules yields one route per module: the launcher takes one head camera, and a
    wrist or mixed rig must be chosen by the operator, not guessed.
    """
    try:
        data = json.loads(text)
    except ValueError:
        return []
    routes = []
    for config in data.get("cameraConfigs", []) if isinstance(data, dict) else []:
        transports = config.get("transportSettings")
        if not isinstance(transports, list) or not isinstance(
            config.get("cameraModules"), list
        ):
            continue
        for position, module in enumerate(config["cameraModules"]):
            index, link = module.get("transportIndex"), module.get("linkIndex")
            if not (
                isinstance(index, int) and isinstance(link, int)
            ) or not 0 <= index < len(transports):
                continue
            routes.append(
                Route(
                    path,
                    str(config.get("name")),
                    str(module.get("name")),
                    index,
                    link,
                    len(transports),
                    position,
                )
            )
    return routes


def distinct_routes(routes: list[Route]) -> list[Route]:
    """Routes with equivalent physical paths collapsed to the first of each."""
    seen: dict[tuple[str, str, int, int], Route] = {}
    for route in routes:
        seen.setdefault(route.key(), route)
    return list(seen.values())


_FRAMES = re.compile(r"Frame captured:\s*(\d+)")
_FPS = re.compile(r"Frame rate \(fps\):\s*([0-9.]+)")
_TIMEOUT = re.compile(r"NOTIF_WARN_ICP_CAPTURE_TIMEOUT")


def classify_probe(output: str, exit_status: int) -> RawResult:
    """Read a vendor RAW capture's output; completed frames decide, never the exit status."""
    result = RawResult()
    frames = _FRAMES.findall(output)
    result.frames = int(frames[-1]) if frames else 0
    result.fps_samples = [float(value) for value in _FPS.findall(output)]
    result.timeouts = len(_TIMEOUT.findall(output))
    result.started = "StartStreaming" in output
    result.link_enabled = bool(re.search(r"Link \d+ enabled", output))
    lowered = output.lower()
    if "command not found" in lowered or exit_status == 127:
        result.outcome, result.detail = (
            Outcome.TOOL_MISSING,
            "nvsipl_camera is not installed on the target",
        )
    elif result.frames >= MIN_FRAMES:
        result.outcome = Outcome.DETECTED
    elif "no modules left" in lowered or (
        "parse failed" in lowered and "hsb" not in lowered
    ):
        result.outcome, result.detail = (
            Outcome.CONFIG_REJECTED,
            "the platform file or masks were rejected",
        )
    elif "failed to initialize camera module" in lowered or "poll_timeout" in lowered:
        result.outcome, result.detail = (
            Outcome.INIT_FAILED,
            "the link did not lock or the module did not initialise",
        )
    elif "busy" in lowered or "already in use" in lowered:
        result.outcome, result.detail = Outcome.BUSY, "another process holds the camera"
    elif result.started or result.link_enabled:
        result.outcome = Outcome.LOCK_NO_FRAMES
        result.detail = "the link locked and streaming started, but no frame arrived"
    else:
        result.outcome, result.detail = (
            Outcome.INCONCLUSIVE,
            "the output shows neither frames nor a known failure",
        )
    return result


def measured_fps(result: RawResult) -> float | None:
    """The mean of the nonzero fps samples, or None when there were none (unknown is never zero)."""
    live = [value for value in result.fps_samples if value > 0]
    return sum(live) / len(live) if live else None


def merge_template(template: dict[str, Any], route: Route) -> dict[str, Any]:
    """The template with only the detected route's SIPL fields replaced; encoding, network and operator settings stay."""
    merged = json.loads(json.dumps(template))
    sipl = merged.setdefault("sipl", {})
    sipl["platform_config_json"] = route.platform_path
    sipl["platform_config_name"] = route.config_name
    sipl["link_masks"] = route.link_masks()
    cameras = [
        c for stream in merged.get("streams", []) for c in stream.get("cameras", [])
    ]
    if len(cameras) > 1:
        raise ValueError(
            "the template has more than one camera; detection finds one head camera, so write the profile by hand"
        )
    # Masked-out modules keep their position in `cameraModules`, and the sender's `device` is that position.
    for camera in cameras:
        camera["device"] = route.module_index
    return merged


def evidence(
    route: Route, result: RawResult, platform_digest: str, timestamp: str
) -> dict[str, Any]:
    """Machine-readable record of why a route was chosen or refused."""
    return {
        "route": {
            "platform_config_json": route.platform_path,
            "platform_config_name": route.config_name,
            "module": route.module_name,
            "transport_index": route.transport_index,
            "link_index": route.link_index,
            "link_masks": route.link_masks(),
        },
        "platform_file_sha256_12": platform_digest,
        "outcome": result.outcome.value,
        "frames": result.frames,
        "fps": measured_fps(result),
        "capture_timeouts": result.timeouts,
        "detail": result.detail,
        "measured_at": timestamp,
    }


#: What to tell the operator for each outcome that is not a detection.
ADVICE = {
    Outcome.LOCK_NO_FRAMES: "the link locked but no frame arrived: check that the camera board is seated and powered",
    Outcome.INIT_FAILED: "the link did not lock on this route",
    Outcome.CONFIG_REJECTED: "the vendor tool rejected this platform file or mask",
    Outcome.TOOL_MISSING: "install the SIPL sample tools on the target",
    Outcome.BUSY: "stop whatever holds the camera and deploy again",
    Outcome.INCONCLUSIVE: "the probe output was not recognised",
}


def choose(results: list[tuple[Route, RawResult]]) -> Route:
    """The one route that produced frames; refuses when none did and when more than one physical route did."""
    detected = [
        route for route, result in results if result.outcome is Outcome.DETECTED
    ]
    if len(detected) == 1:
        return detected[0]
    if detected:
        names = ", ".join(
            f"{r.config_name} link {r.link_index} on deserializer {r.transport_index}"
            for r in detected
        )
        raise LookupError(
            f"more than one route produced frames ({names}); pass --sender-config to choose one"
        )
    lines = [
        f"{route.config_name} link {route.link_index} on deserializer {route.transport_index}: "
        f"{result.outcome.value}, {result.frames} frames"
        + (f" ({ADVICE[result.outcome]})" if result.outcome in ADVICE else "")
        for route, result in results
    ]
    raise LookupError(
        "no route produced frames:\n  " + "\n  ".join(lines)
        if lines
        else "no candidate routes found"
    )
