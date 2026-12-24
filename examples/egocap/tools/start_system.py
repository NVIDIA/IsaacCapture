# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Starts the whole Ego Capture stack with one command and stops it together on Ctrl-C.

    uv run python tools/start_system.py --orin user@192.0.2.10 --bridge PATH --livekit-server PATH

In order: deploy and start the Orin sender over ssh (for the SIPL backend this first stops nvargus-daemon, which
holds the cameras), a LiveKit server, CaptureServer, the backend (which owns the recorder), the camera receiver
and the camera-to-LiveKit bridge, then time sync through the timesync tool: ``ensure-local`` (which may install
chrony on this PC), an unprivileged follower here that measures the Orin's clock, and ``configure-remote`` on
the Orin. Without ``--orin`` no sender is started, so only the PC side comes up.
The servers, the backend and the receiver are waited on until they are ready before the next one starts, and all
children are stopped, last started first, when this script ends on Ctrl-C, on SIGTERM or after an error. The
Orin sender runs for ``--seconds``; when it ends the whole stack is stopped.

The stop is carried out to its end whatever happens to the terminal and whatever is pressed: a second Ctrl-C
only hurries it (the children still running are killed without their grace). Each child is waited for, the Orin
is asked to stop its sender, and anything not known to have stopped is named with the command that ends it; the
exit status is then 1. What the launcher and its helpers print is also written to ``launcher.log`` in the run
directory, named in its first line. A start is refused, before anything is deployed or started, while a port
the stack listens on is already taken. A start with real capture also says whether a CloudXR service, which
CaptureServer attaches to, is already running, and names the tool that stops or starts one
(``tools/cloudxr_session.py``); the launcher itself starts and stops none. ``--no-cloudxr`` leaves that look
out, for a station whose tracking does not come through CloudXR.

The sender settings come from the checked-in profile ``configs/default-camera-settings.yaml`` (see
CAMERA_SETTINGS.md). CaptureServer runs real acquisition (the installed isaaccapture and tracking hardware)
unless ``--mock DEVICE ...`` names a device to make synthetic: ``pico`` (headset and controllers) and
``manus`` (gloves) from CaptureServer, and the sender profile's camera ids as video from a local mock sender
in place of the Orin (no ``--orin``). Anything not named stays real; the receiver, bridge and page are the same.

A profile holds one mono stream for each station camera. They share one sender on the Orin, one receiver and
one bridge here; each has its own receiver output and its own LiveKit track, ``sensing-<stream id>``.
Which stream fills which camera role is the station's saved assignment, the one the page's Station tab shows and
changes (``egocap_web.camera_assignment``): it is read at each start, and none is guessed. A stream without a
role is bridged and recorded as received, so the page can show it and have it identified; a
profile's only stream is the head camera unless the assignment says otherwise. ``--stream-role STREAM=ROLE``
seeds an assignment that has none yet, and a start is refused when it contradicts the saved one. The seed is
saved once every check of the start has passed, so a refused start leaves the saved roles as they were. A lens
file follows its camera when the roles change, and the page's backend is what moves it
(``egocap_web.calibration_moves``): the launcher moves no file and writes a camera's name into none, refuses a
seed that would need a move, and refuses to start while such a move stands unfinished, with the backend's
sentence of what ends it. A lens file that names another camera than its stream stops the start; one that names
no camera is applied, with a warning, and stays as it is whatever is seeded.

A bridged stream whose camera role the station's rectification plan switches on is corrected by the bridge: the
launcher plans it for the picture the bridge receives, from that role's own calibration, writes the remap table
into its run directory and starts the bridge with the table. A plan with an oversample has the table make a
picture that many times the chosen size a side, and the bridge shrink it by the same number afterwards, so the
published picture is the chosen size either way. A plan that cannot be built for any camera stops the start;
``--no-rectify`` starts with none. The streams state it writes into the run directory tells the backend what
each bridged camera is published as. The plan file and the streams state are the library's to name, read and
write (``egocap.calibration.rectification_files``); the backend asks the same module.

The deploy tool, the timesync tool and the mock sender are in this repository and found from it. The LiveKit server
and the bridge are built separately, so their paths are options (or ``EGOCAP_LIVEKIT_SERVER``, ``EGOCAP_BRIDGE``).
The pure helpers sit above the supervisor so they can be tested without starting anything.

Run it in the project environment (``uv run``), ``--mock`` included: it imports ``egocap.calibration`` to
plan rectification, and with it OpenCV, SciPy and zarr.
"""

from __future__ import annotations

import argparse
import base64
import codecs
import contextlib
import errno
import hashlib
import hmac
import ipaddress
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, NoReturn, TextIO

import yaml

from egocap.calibration.files import (
    HEAD_EXTRINSICS,
    ROLE_INTRINSICS,
    WRIST_OFFSETS,
    CalibrationFileError,
    absent,
    camera_stamp_note,
    load_intrinsics_with_sha256,
    other_camera_problem,
    pose_source_problem,
    read_json_object,
    states_pose_source,
)
from egocap.calibration.rectification_files import (
    STREAMS_STATE_ENV,
    CameraStream,
    PlanFileError,
    declared_divisor,
    plan_path,
    read_plan,
    write_streams_state,
)
from egocap.calibration.rectify import (
    OutputGeometry,
    RectificationError,
    RemapTableError,
    plan_rectification,
    read_remap_table,
    write_remap_table,
)
from egocap.core.data_root import (
    CALIBRATION_DIR_ENV,
    GLOVE_CALIBRATION_DIR_ENV,
    GLOVE_CALIBRATION_SUBDIR,
    calibration_dir,
)
from egocap_web.calibration_moves import JOURNAL_NAME, odd_stamp, plan_moves, standing_move
from egocap_web.camera_assignment import (
    AssignmentUnreadable,
    StoredAssignment,
    assignment_file,
    launch_roles,
    read_assignment,
    write_assignment,
)
from egocap_web.operator_settings import (
    CAMERA_TIMING_ENV,
    EPISODE_WRITER_ENV,
    EPISODE_WRITERS,
    OPERATOR_SETTINGS_FILE_ENV,
)

EGOCAP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EGOCAP_ROOT.parents[1]
LIVEKIT_DEV_KEY = "devkey"
LIVEKIT_DEV_SECRET = "secret"
CONTROL_TOKEN_MARKER = "Recording control token for this run:"
TIMESYNC_TOOL = REPO_ROOT / "src/core/timesync/tools/timesync_tool.py"
DEPLOY_SCRIPT = REPO_ROOT / "examples/integrations/camera_streamer/argus_sender/deploy/deploy_sender.py"
MOCK_SENDER = REPO_ROOT / "examples/integrations/camera_streamer/mock_sender/mock_sender.py"
DEFAULT_SENDER_CONFIG = EGOCAP_ROOT / "configs/default-camera-settings.yaml"
DEFAULT_STATION_CONFIG = EGOCAP_ROOT / "recording/egocap/stations/ego_stations.example.yaml"
# The page reads latency from the sensor's capture time; see CAMERA_SETTINGS.md.
TIMESTAMP_BASIS = "capture_monotonic_us"
# Seconds a child gets to exit after SIGINT before it is killed. The backend closes an in-progress take, which its
# coordinator bounds at 35 s and the aligner bounds again afterwards, so it gets a margin over both.
# A deploy-tool command that only signals or queries the Orin; the deploy itself is not bounded by this.
ORIN_COMMAND_TIMEOUT_S = 60.0
# Installing chrony may download packages, so it gets longer than a query.
ENSURE_LOCAL_TIMEOUT_S = 300.0
DEFAULT_GRACE_S = 15.0
BACKEND_GRACE_S = 90.0
# Signals that mean "stop the stack"; while it is stopping they mean "stop faster".
STOP_SIGNALS = tuple(sig for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)) if sig is not None)
# Seconds a killed child, and whatever is left of its process group, is given to be gone before it is reported.
KILL_WAIT_S = 5.0
# Signals that mean stop and come closer together than this are one request: a terminal's Ctrl-C and the copy a
# wrapper passes on. One that comes later, while nothing has stopped, asks again.
SAME_REQUEST_S = 1.0
# The launcher's own log in the run directory: what it and its helpers print, so its output need not be piped.
LAUNCHER_LOG = "launcher.log"
# Where CaptureServer listens: its own default port, which the backend's default address names too.
CAPTURE_SERVER_PORT = 8082
# What `livekit-server --dev` listens on: signalling, then media over TCP and over UDP.
LIVEKIT_PORT = 7880
LIVEKIT_RTC_TCP_PORT = 7881
LIVEKIT_RTC_UDP_PORT = 7882
# The mock sender sends no capture time, so the bridge stamps the frame-ready time on its own clock instead.
MOCK_TIMESTAMP_BASIS = "monotonic_us"
# The bridge shrinks a picture it does not rectify by this integer factor before encoding, so the descriptor
# declares the shrunken size: the recorder refuses a take whose frames differ from the declared one. A rectified
# picture is shrunk by its plan's oversample instead.
BRIDGE_DOWNSCALE = 2
DEFAULT_SENSOR_WIDTH = 2560
DEFAULT_SENSOR_HEIGHT = 1984
# The backend serves the page from this build output and mounts nothing if it is missing.
FRONTEND_INDEX = EGOCAP_ROOT / "frontend" / "dist" / "index.html"
# The camera role a profile's only stream fills unless the saved assignment says otherwise: the camera on the
# headset.
HEAD_ROLE = "ego"
# How many streams one start bridges at most: what CaptureServer offers of LiveKit camera streams in one session
# (``_MAX_LIVEKIT_STREAMS`` in capture_server/protocol.py). The sender, the receiver and the bridge take more.
MAX_STREAMS = 8
# What the bridge's own flags take, by how the bridge reads them (bridge/main.cpp). Its bitrate maximum becomes
# bits a second in 32 bits: at least a thousand of them, so that the product is not rounded to none, and whole
# megabits below the 4294.967295 that 32 bits end at. Its keyframe period is read into a signed 32-bit number.
BRIDGE_BITRATE_MBPS_MIN = "0.001"
BRIDGE_BITRATE_MBPS_MAX = "4294"
BRIDGE_IDR_PERIOD_MAX = 2**31 - 1
# Where an operator gives the cameras their roles, closing each sentence about a stream that has none. The tab
# lists the cameras and identifies them with a station in use and, with none, in its Camera setup.
_ASSIGN_ON_THE_PAGE = "the page's Settings, Station tab"
# How the page's backend is started alone, in this example's directory, as the root README gives it.
_BACKEND_ALONE = "uv run uvicorn egocap_web.app:app --app-dir backend"
# What a value of a sender profile holds while it stands for one the station has yet to fill in.
PLACEHOLDER_MARK = "PLACEHOLDER"
# The streams state's name in the run directory. The backend is given the whole path in the environment and reads
# the file once, since the bridge takes its arguments only at start.
STREAMS_STATE_FILE = "streams_state.json"
# The ending of a remap table's name in the run directory; the bridge reads only the file's contents.
REMAP_TABLE_SUFFIX = ".icrmap"
# How a start that rectification stops can still be made, closing each such refusal.
_NO_RECTIFY_HINT = "pass --no-rectify to publish the video as received"
_PLAN_WAY_OUT = f"save it again from the Rectification tool, or {_NO_RECTIFY_HINT}"
# What is said after the library's sentence of a lens file that names no camera: it is used, and where its camera
# is settled. Confirming is right only where the file was made with this camera; where the roles are crossed, the
# page's change of them leaves such a file under its role unless the operator answers that it follows its camera.
# The Station tab asks of the files of saved roles only, and the head role a profile's only stream takes by
# default is not saved: hence the words in brackets.
_UNNAMED_LENS_APPLIED = (
    f"and is applied as it is; if it was made with this camera, confirm that on {_ASSIGN_ON_THE_PAGE} (the tab "
    "asks where the camera's role is saved); if the cameras' roles are the wrong way round, change them there, "
    "which leaves the file under its role unless you answer that it follows its camera; or calibrate this "
    "camera's lens from the page"
)
# The same of a lens file whose "camera" entry is not a camera's name: the page records nothing in such a file
# and does not offer it for confirming, so a new calibration is the one way to end the warning.
_UNREADABLE_STAMP_APPLIED = (
    'and is applied as it is; its "camera" entry is not a camera\'s name, which the page does not confirm or '
    "change: calibrate this camera's lens from the page to replace the file"
)


class StartupError(Exception):
    """A step failed in a way the operator should read as is."""


def _b64(data: bytes) -> str:
    """URL-safe base64 without padding, as JWT segments require."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def publisher_token(key: str, secret: str, room: str, identity: str, hours: int = 24) -> str:
    """Sign a LiveKit join token that may publish and subscribe in one room.

    Done here rather than with the LiveKit CLI so the launcher needs nothing installed beyond the server itself.
    """
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    now = int(time.time())
    claims = {
        "iss": key,
        "sub": identity,
        "name": identity,
        "nbf": now,
        "exp": now + hours * 3600,
        "video": {
            "room": room,
            "roomJoin": True,
            "canPublish": True,
            "canSubscribe": True,
            "canPublishData": True,
        },
    }
    body = _b64(json.dumps(claims).encode())
    signature = _b64(hmac.new(secret.encode(), f"{header}.{body}".encode(), hashlib.sha256).digest())
    return f"{header}.{body}.{signature}"


def stream_track(name: str) -> str:
    """The LiveKit track the bridge publishes the sender stream ``name`` on."""
    # Named for the stream and never for its camera role: a role can change hands, and a stream may have none.
    return f"sensing-{name}"


def streams_yaml(
    url: str,
    room: str,
    publisher: str,
    streams: Sequence[tuple[str, int, int]],
    fps: int,
    basis: str,
    network_check: bool = False,
    mock_names: Sequence[str] = (),
) -> str:
    """The CaptureServer ``--livekit-streams`` file: one (name, width, height) per stream the bridge publishes.

    A stream in ``mock_names`` is declared mock, the one thing that tells it from a real stream.

    The size is the one the bridge publishes the stream at; ``fps`` is the one rate it runs every stream at.
    """
    # Dumped from a mapping because the stream name comes from a user-edited profile.
    descriptor = {
        "livekit": {
            "url": url,
            "room": room,
            "publisher": publisher,
            "timestamp_basis": basis,
            "streams": [
                {
                    "name": name,
                    "track": stream_track(name),
                    "width": width,
                    "height": height,
                    "fps": fps,
                    **({"mock": True} if name in mock_names else {}),
                }
                for name, width, height in streams
            ],
        }
    }
    if network_check:
        # An empty mapping asks for the check with its starting limits; they are unvalidated proposals.
        descriptor["livekit"]["network_check"] = {}
    return yaml.safe_dump(descriptor, sort_keys=False)


def receiver_yaml(
    host: str,
    port: int,
    socket_path: str,
    streams: Sequence[tuple[str, int, int]],
    full_range: bool = False,
    color_matrix: str = "bt601",
) -> str:
    """The camera receiver's config: connect to the sender and expose each (name, width, height) mono stream.

    In the sender profile's order: the receiver knows a stream by its place in the sender's list, and names its
    CUDA IPC output after the stream. ``full_range`` and ``color_matrix`` describe the source's NV12 colour, the
    same for every stream since one sender with one capture backend sends them all; the bridge signals them in
    each stream and refuses one without them.
    """
    config = {
        "version": 1,
        "receiver": {
            "host": host,
            "port": port,
            "gpu_id": 0,
            "max_record_bytes": 268435456,
            "stats_log_interval_s": 2,
        },
        "ipc": {"socket_path": socket_path, "owner_name": "egocap_start_system", "queue_size": 1024},
        "streams": [
            {
                "index": index,
                "name": name,
                "type": "mono",
                "width": width,
                "height": height,
                "output_format": "nv12",
                "ring_depth": 6,
                "full_range": full_range,
                "color_matrix": color_matrix,
                "ipc": {"mono": name},
            }
            for index, (name, width, height) in enumerate(streams)
        ],
    }
    return yaml.safe_dump(config, sort_keys=False)


#: The bitrate the sender gives a stream whose profile states none (``bitrateMbps`` in the sender's Config.h).
SENDER_DEFAULT_BITRATE_MBPS = 50


@dataclass(frozen=True)
class SenderSettings:
    """The effective sender values the rest of the stack must agree with."""

    port: int
    fps: int
    total_bitrate_mbps: int
    stream_ids: tuple[str, ...]
    full_range: bool
    sipl: bool
    # Each stream's output size; None leaves the sensor mode's native size, which --width and --height describe.
    sizes: tuple[tuple[int | None, int | None], ...]


def _section(parent: dict, key: str, path: Path) -> dict:
    """The mapping under ``parent[key]``, created when absent or null; another type is a startup error."""
    value = parent.get(key)
    if value is None:
        value = parent[key] = {}
    if not isinstance(value, dict):
        raise StartupError(f"{path}: {key} must be a mapping")
    return value


def placeholders(value: Any, where: str = "") -> list[str]:
    """Where a loaded sender profile still holds a placeholder: the keys, in the file's order, whose value
    carries ``PLACEHOLDER_MARK``. An example profile marks so every value that belongs to one station."""
    if isinstance(value, dict):
        # A key is named the way the guides name it: section.key.
        return [
            found
            for key, inner in value.items()
            for found in placeholders(inner, f"{where}.{key}" if where else str(key))
        ]
    if isinstance(value, list):
        # An item is named by its place, as the launcher's other messages name a stream.
        return [found for index, inner in enumerate(value) for found in placeholders(inner, f"{where}[{index}]")]
    # Only text can carry the mark: a number or a switch is a value somebody chose.
    return [where] if isinstance(value, str) and PLACEHOLDER_MARK in value else []


def load_sender_config(
    path: Path,
    fps: int | None = None,
    bitrate_mbps: int | None = None,
    sender_port: int | None = None,
) -> dict:
    """Read a sender profile and apply the command-line overrides to the loaded mapping.

    The bridge, the receiver and the CaptureServer descriptor are all built from the result, so one value
    cannot differ between the sender and its consumers. A profile holds from one to ``MAX_STREAMS`` mono
    streams; an override of the rate or the bitrate is every stream's.
    """
    try:
        config = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise StartupError(f"cannot read the sender config {path}: {error}; pass --sender-config") from error
    # Asked of the file as it is written: an override on the command line does not make an example a station's.
    unfilled = placeholders(config)
    if unfilled:
        raise StartupError(
            f"{path.name} still holds placeholders ({', '.join(unfilled)}); replace each with this station's "
            "value, which the comment beside it says where to find"
        )
    streams = config.get("streams") if isinstance(config, dict) else None
    # The sender refuses a profile without streams too, but only once it is deployed and started.
    if not isinstance(streams, list) or not streams:
        raise StartupError(f"{path.name} must hold a list of streams, from 1 to {MAX_STREAMS} mono streams")
    # CaptureServer would refuse the streams file, but only once the sender is deployed and the stack half up.
    if len(streams) > MAX_STREAMS:
        raise StartupError(
            f"{path.name} has {len(streams)} streams, and the launcher bridges at most {MAX_STREAMS}, which is "
            "as many camera streams as CaptureServer offers in one session; leave fewer streams in it"
        )
    for index, stream in enumerate(streams):
        if not isinstance(stream, dict):
            raise StartupError(f"{path}: streams[{index}] must be a mapping")
        # The receiver streams the launcher writes are mono, so another type would deploy a sender it cannot
        # receive. Which stream is said only where there is more than one to mean.
        if stream.get("type") != "mono":
            which = f" for streams[{index}]" if len(streams) > 1 else ""
            raise StartupError(
                f"{path}: the launcher supports only a mono stream, got type {stream.get('type')!r}{which}"
            )
    network = _section(config, "network", path)
    for stream in streams:
        output = _section(stream, "output", path)
        # An override replaces the profile's value; the profile stays the source of everything else.
        if fps is not None:
            output["fps"] = fps
        if bitrate_mbps is not None:
            output["bitrate_mbps"] = bitrate_mbps
    if sender_port is not None:
        network["port"] = sender_port
    return config


def sender_settings(config: dict) -> SenderSettings:
    """The values other components need from a loaded sender config, refusing one that cannot give a latency
    or whose streams the chain cannot carry side by side."""
    network = config.get("network", {})
    streams = config["streams"]
    outputs = [stream.get("output", {}) for stream in streams]
    # The deploy builds the SIPL backend only for a SIPL profile, and the bridge's range flag follows the backend,
    # so neither may be guessed from an `auto` or missing value.
    if config.get("capture_backend") not in ("sipl", "argus"):
        raise StartupError("the sender config must set capture_backend to sipl or argus")
    for index, stream in enumerate(streams):
        if not stream.get("id"):
            raise StartupError(f"the sender config must set streams[{index}].id")
        # The id names the stream everywhere after the sender, which itself takes only a single value for it.
        if isinstance(stream["id"], (list, dict)):
            raise StartupError(f"the sender config's streams[{index}].id must be a name, not a list or a mapping")
        # The bridge and the descriptor need a number, and a native-rate profile (fps 0) has none until runtime.
        if not outputs[index].get("fps"):
            raise StartupError(
                f"the sender config must set streams[{index}].output.fps; the bridge and descriptor need a rate"
            )
        stream_device(config, index)
    port = _whole_number(network.get("port", 5000), "network.port", "from 1 to 65535", 1, 65535)
    rates = [
        _whole_number(output["fps"], f"streams[{index}].output.fps", "of frames a second", 1)
        for index, output in enumerate(outputs)
    ]
    bitrates = stream_bitrates(config)
    # The id names the stream's track, its IPC stream and its camera in the streams state, so two streams
    # cannot share one.
    stream_ids = tuple(str(stream["id"]) for stream in streams)
    for name in stream_ids:
        if stream_ids.count(name) > 1:
            raise StartupError(f"the sender config names two streams {name!r}; give each stream its own id")
    # One camera feeds one stream: the sender refuses a device named twice, after the deploy. A profile copied
    # stream by stream keeps the first one's device unless it is changed.
    devices: dict[str, str] = {}
    for index, name in enumerate(stream_ids):
        device = stream_device(config, index).strip()
        if device in devices:
            raise StartupError(
                f"the sender config gives streams {devices[device]!r} and {name!r} the same camera "
                f"(cameras[0].device {device}); give each stream the device of its own camera"
            )
        devices[device] = name
    # The bridge's --fps is one value for all its streams: its encoders and its read deadlines follow it.
    if len(set(rates)) != 1:
        said = ", ".join(f"{name!r} {rate}" for name, rate in zip(stream_ids, rates, strict=True))
        raise StartupError(
            f"the sender config's streams run at different rates ({said} fps) and must share one output.fps, "
            "which the camera bridge runs them all at; set the same output.fps on every stream, or pass --fps"
        )
    return SenderSettings(
        port=port,
        fps=rates[0],
        total_bitrate_mbps=sum(bitrates),
        stream_ids=stream_ids,
        # SIPL produces full-range pictures; the bridge must say so or the encoded stream signals limited range.
        full_range=config["capture_backend"] == "sipl",
        sipl=config["capture_backend"] == "sipl",
        sizes=tuple(
            (_output_dimension(output, "width", index), _output_dimension(output, "height", index))
            for index, output in enumerate(outputs)
        ),
    )


def stream_device(config: dict, index: int) -> str:
    """The camera of one stream of a loaded sender config as the profile names it (``cameras[0].device``); a
    startup error for a stream that does not name exactly one."""
    # The sender refuses a mono stream without exactly one camera, but only once it is deployed and started.
    cameras = config["streams"][index].get("cameras")
    one_camera = isinstance(cameras, list) and len(cameras) == 1 and isinstance(cameras[0], dict)
    if not one_camera or "device" not in cameras[0]:
        raise StartupError(
            f"the sender config must give streams[{index}] exactly one camera: cameras is a list of one entry "
            "that names its device, since a mono stream has one camera"
        )
    return str(cameras[0]["device"])


def stream_bitrates(config: dict) -> tuple[int, ...]:
    """Each stream's HEVC bitrate in megabits a second, in the profile's order: the streams share the one link
    between the Orin and this PC, so a station budgets it stream by stream."""
    # A stream that states no bitrate runs at the sender's own default, not at nothing: counted as 0 it would
    # leave the sum the launcher prints that much too low.
    return tuple(
        _whole_number(
            stream.get("output", {}).get("bitrate_mbps", SENDER_DEFAULT_BITRATE_MBPS),
            f"streams[{index}].output.bitrate_mbps",
            "of megabits a second",
            0,
        )
        for index, stream in enumerate(config["streams"])
    )


def _whole_number(value: Any, key: str, said: str, least: int, most: int | None = None) -> int:
    """A whole number a sender profile states under ``key``, within its bounds; a startup error in a sentence
    for anything else. The sender reads these values as unsigned whole numbers and refuses a fraction or a word,
    but only once it is deployed and started."""
    # Digits written as text are a number to the sender's reader too; a switch and a fraction are not.
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    whole = isinstance(value, int) and not isinstance(value, bool)
    if not whole or value < least or (most is not None and value > most):
        # Said with the sender's own rule, so that the refusal of a profile that used to start reads as what
        # it is: the sender would have refused the same value after the deploy.
        raise StartupError(
            f"the sender config's {key} must be a whole number {said}, got {value!r} "
            "(the sender reads a whole number here and refuses a fraction or a word)"
        )
    return value


def _output_dimension(output: dict, key: str, index: int) -> int | None:
    """A stream's output width or height as the profile states it, None when it states none; a startup error
    for a value that is no picture dimension."""
    value = output.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise StartupError(
            f"the sender config's streams[{index}].output.{key} must be a positive integer, got {value!r}"
        )
    return value


def frame_size(
    profile: tuple[int | None, int | None],
    width: int | None,
    height: int | None,
    scale_div: int = BRIDGE_DOWNSCALE,
) -> tuple[int, int]:
    """The picture size of one stream: the profile's output size when it sets one, else the sensor's.

    The receiver, the bridge and the descriptor all follow this, so a profile that resizes its output cannot
    disagree with them. A --width or --height that contradicts the profile is refused.
    """
    for name, flag in (("--width", width), ("--height", height)):
        if flag is not None and flag <= 0:
            raise StartupError(f"{name} must be positive, got {flag}")
    if (profile[0] is None) != (profile[1] is None):
        raise StartupError("the sender config must set both streams[*].output.width and height, or neither")
    if profile[0] is not None:
        for name, flag, value in (("--width", width, profile[0]), ("--height", height, profile[1])):
            if flag is not None and flag != value:
                raise StartupError(f"{name} {flag} contradicts the sender config's output size {value}")
        size = profile
    else:
        size = (width or DEFAULT_SENSOR_WIDTH, height or DEFAULT_SENSOR_HEIGHT)
    if size[0] % (2 * scale_div) or size[1] % (2 * scale_div):
        raise StartupError(f"the picture size {size[0]}x{size[1]} must divide by {2 * scale_div}")
    return size


def stream_sizes(
    settings: SenderSettings, width: int | None, height: int | None, scale_div: int = BRIDGE_DOWNSCALE
) -> list[tuple[str, int, int]]:
    """Each stream's (name, width, height) as the sender delivers it, by ``frame_size``, in the profile's order.

    The sensor size the launcher assumes for a profile's only stream is one camera's. Among several streams
    none is assumed: each states its size, or --width and --height together give the size of all that do not.
    A stream that states its size keeps it beside one the flags size; only where every stream states one do
    the flags have nothing to size, and one that contradicts a stream is refused as for a single stream.
    """
    for index, size in enumerate(settings.sizes):
        # Said here, where the stream's place is known: ``frame_size`` is given a size alone.
        if (size[0] is None) != (size[1] is None):
            raise StartupError(
                f"the sender config must set both streams[{index}].output.width and height, or neither"
            )
        # One flag alone would leave the other dimension to the head camera's default.
        if len(settings.sizes) > 1 and size == (None, None) and (width is None or height is None):
            raise StartupError(
                f"the sender config must set streams[{index}].output.width and height: with more than one "
                "stream, every stream's output.width and height state the size of its own picture; or pass "
                "--width and --height, the size of every stream that states none"
            )
    several_with_one_unsized = len(settings.sizes) > 1 and (None, None) in settings.sizes
    sizes = []
    for name, size in zip(settings.stream_ids, settings.sizes, strict=True):
        # The flags are the size of the streams that state none: they are not held against one that does.
        flags = (None, None) if several_with_one_unsized and size != (None, None) else (width, height)
        sizes.append((name, *frame_size(size, *flags, scale_div)))
    return sizes


MOCK_TRACKING_DEVICES = ("pico", "manus")


def parse_mock_devices(
    devices: Sequence[str], camera_ids: Sequence[str]
) -> tuple[frozenset[str], tuple[str, ...]]:
    """(synthetic tracking devices, synthetic camera ids in profile order) from the --mock device names.

    ``pico`` is the headset and controllers, ``manus`` the gloves, and any other name is a camera of the sender
    profile. One mock sender stands in for the whole Orin, so cameras are all mock or all real: naming some
    cameras but not every one is refused.
    """
    collisions = [name for name in camera_ids if name in MOCK_TRACKING_DEVICES]
    if collisions:
        raise StartupError(
            f"the sender profile names cameras {collisions}, which --mock reads as tracking devices"
        )
    valid = (*MOCK_TRACKING_DEVICES, *camera_ids)
    for name in devices:
        if devices.count(name) > 1:
            raise StartupError(f"--mock names {name!r} twice")
        if name not in valid:
            raise StartupError(f"--mock names {name!r}, which is not one of: {', '.join(valid)}")
    cameras = tuple(name for name in camera_ids if name in devices)
    if cameras and len(cameras) != len(camera_ids):
        unnamed = [name for name in camera_ids if name not in devices]
        raise StartupError(
            f"--mock names cameras {list(cameras)} but not {unnamed}; mixing mock and real cameras is not "
            "supported, so name every camera of the sender profile or none"
        )
    return frozenset(devices) & set(MOCK_TRACKING_DEVICES), cameras


def backend_plugins_for_mock(mock_tracking: frozenset[str], environ: Mapping[str, str]) -> dict[str, str]:
    """The backend's glove-plugin request for ``--mock manus``: ``manus`` unless the operator already set
    ``EGOCAP_CAPTURE_PLUGINS`` to something."""
    if "manus" in mock_tracking and not environ.get("EGOCAP_CAPTURE_PLUGINS", "").strip():
        return {"EGOCAP_CAPTURE_PLUGINS": "manus"}
    return {}


def mock_sender_command(
    python: str, script: Path, settings: SenderSettings, streams: Sequence[tuple[str, int, int]]
) -> list[str]:
    """The local mock sender that stands in for the Orin: HEVC streams shaped like the real ones."""
    # One --stream for each, in the profile's order: the mock numbers its streams as it is given them, as the
    # sender does, and the receiver config lists them in that order.
    return [
        python,
        str(script),
        "--port",
        str(settings.port),
        *(
            arg
            for name, width, height in streams
            for arg in ("--stream", f"{name}:{width}x{height}@{settings.fps}")
        ),
    ]


def bridge_timing_arguments(
    mock: bool, orin_host: str | None, reference_id: str | None, chrony_port: int
) -> list[str]:
    """The bridge flags that say what the frame timestamps mean and which chrony instances can vouch for them."""
    if mock:
        # No sender clock to qualify.
        return ["--timestamp-basis", MOCK_TIMESTAMP_BASIS]
    return [
        "--timestamp-basis",
        TIMESTAMP_BASIS,
        "--chrony-sender",
        str(orin_host),
        "--chrony-sender-refid",
        str(reference_id),
        "--chrony-pc-port",
        str(chrony_port),
    ]


def bridge_bitrate(text: str) -> str:
    """A bitrate ceiling for the bridge as the operator wrote it, once the bridge reads it as written.

    The bridge reads the text as far as it is a number, multiplies by a million and keeps bits a second in 32
    bits, checking nothing: ``1_0`` is 1 there, a digit of another script is 0, and too large a value wraps.
    So only plain digits with an optional fraction are taken, within what 32 bits of bits a second hold.
    """
    plain = re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", text) is not None
    # Compared as decimals: the bounds are exact, and so is what was written.
    if not plain or not Decimal(BRIDGE_BITRATE_MBPS_MIN) <= Decimal(text) <= Decimal(BRIDGE_BITRATE_MBPS_MAX):
        raise argparse.ArgumentTypeError(
            f"needs a bitrate in Mbit/s written in plain digits, from {BRIDGE_BITRATE_MBPS_MIN} to "
            f"{BRIDGE_BITRATE_MBPS_MAX}, got {text!r}"
        )
    return text


def bridge_idr_period(text: str) -> str:
    """A keyframe period for the bridge as the operator wrote it, once the bridge reads it as written: plain
    digits, and no more than the whole number the bridge reads them into holds."""
    if re.fullmatch(r"[0-9]+", text) is None or not 1 <= int(text) <= BRIDGE_IDR_PERIOD_MAX:
        raise argparse.ArgumentTypeError(
            f"needs a whole number of frames written in plain digits, from 1 to {BRIDGE_IDR_PERIOD_MAX}, "
            f"got {text!r}"
        )
    return text


def bridge_encoder_arguments(bitrate_mbps: str | None, idr_period: str | None) -> list[str]:
    """The bridge's own flags for what its encoder may use and how often it sends a keyframe, for each track.

    Given only for what the operator set: left out, the bridge's defaults stand and its command line is the one
    it has without these settings.
    """
    flags = []
    if bitrate_mbps is not None:
        flags += ["--bitrate-mbps", bitrate_mbps]
    if idr_period is not None:
        flags += ["--idr-period", idr_period]
    return flags


@dataclass(frozen=True)
class BridgedStream:
    """One receiver stream the bridge publishes, and the station camera it is."""

    # What the receiver and the bridge call the stream, and the camera name CaptureServer offers it under.
    name: str
    # The LiveKit track the bridge publishes it as.
    track: str
    # Width and height of the picture the bridge receives.
    source_size_wh: tuple[int, int]
    # The station camera role whose calibration and rectification choice apply to it; None when it fills none.
    role: str | None
    # The port label the station states for the camera, to be held against the cabling; None when it states none.
    label: str | None = None
    # The camera as the sender profile names it (cameras[0].device); None for the mock sender, which has none.
    device: str | None = None


@dataclass(frozen=True)
class StreamRectification:
    """The correction planned for one bridged stream."""

    # The remap table file the bridge's rectify step loads.
    table: Path
    # The size of the corrected picture the bridge publishes, which the descriptor declares.
    output_size_wh: tuple[int, int]
    # How many times that size the table's picture is a side, which the bridge shrinks it by after the step.
    oversample: int
    # What the streams state records of it: the plan's own record and the table file's facts.
    record: dict[str, Any]
    # What an operator should know of a correction that is applied all the same: the planner's warnings, and
    # a lens file that names no camera.
    warnings: tuple[str, ...]


def bridge_stream_name(name: str) -> str:
    """A sender stream's name as the camera bridge can take it on its command line; a startup error otherwise.

    The bridge cuts ``--stream NAME=TRACK`` at the first "=" and ends a ``--gpu-step`` stream before one, so a
    name that holds "=" is read as another stream's, and the bridge stops once everything else is up.
    """
    if "=" in name:
        raise StartupError(
            f'the sender config\'s stream id {name!r} holds "=", which the camera bridge cannot take in a '
            "stream's name; rename the stream in the sender config"
        )
    return name


def stream_roles(pairs: Sequence[str], streams: Sequence[str]) -> dict[str, str]:
    """The station camera role of each bridged stream, from the ``--stream-role STREAM=ROLE`` values.

    With none given a single stream is the head camera. A stream left out has no role here, and is corrected
    as no camera: nobody said which one it is.
    """
    # The default profile's one camera sits on the headset; any other arrangement is said outright.
    if not pairs:
        return {streams[0]: HEAD_ROLE} if len(streams) == 1 else {}
    roles: dict[str, str] = {}
    for pair in pairs:
        # Cut at the first "=": a bridged stream's name holds none, since the bridge could not take one.
        stream, separator, role = pair.partition("=")
        if not separator or not stream or role not in ROLE_INTRINSICS:
            raise StartupError(
                f"--stream-role needs STREAM=ROLE with ROLE one of {', '.join(ROLE_INTRINSICS)}, got {pair!r}"
            )
        # A misspelt stream would leave the real one without its role, and so uncorrected, without a word.
        if stream not in streams:
            raise StartupError(f"--stream-role {pair!r} names a stream that is not bridged ({', '.join(streams)})")
        # One role's calibration describes one camera.
        if stream in roles or role in roles.values():
            raise StartupError(f"--stream-role {pair!r}: each stream and each role may be given once")
        roles[stream] = role
    return roles


def _joined(words: Sequence[str]) -> str:
    """Words as a sentence lists them: a, a and b, a, b and c."""
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _listed(names: Sequence[str]) -> str:
    """Stream names as a sentence lists them: 'a', 'a' and 'b', 'a', 'b' and 'c'."""
    return _joined([repr(name) for name in names])


def _said_roles(roles: Mapping[str, str]) -> str:
    """Stream-to-role pairs as a sentence lists them: 'head' as ego, 'left' as wrist_left."""
    return ", ".join(f"{stream!r} as {role}" for stream, role in roles.items()) or "no stream"


@dataclass(frozen=True)
class RoleSeed:
    """Camera roles a start was told with ``--stream-role`` that are not saved yet: decided while the start is
    checked, and saved by ``save_seed`` once nothing can refuse the start any more."""

    # The whole assignment as it is to be saved, the camera of each role.
    roles: dict[str, str | None]
    # What of it this start adds, the role of each stream, for the line that says it was saved.
    fresh: dict[str, str]
    # The saved assignment the seed was held against, which must still be the saved one when the seed is written.
    checked: StoredAssignment


def station_environment(calibration: Path, settings_file: Path, station_config: Path) -> dict[str, str]:
    """What the backend is told of the station in its environment: the calibration directory this launcher
    reads and the file the camera roles are saved in, both by their whole paths, and the station file."""
    return {
        CALIBRATION_DIR_ENV: str(calibration),
        OPERATOR_SETTINGS_FILE_ENV: str(settings_file),
        "EGOCAP_STATION_CONFIG": str(station_config),
    }


def refuse_half_done_move(calibration: Path, settings_file: Path, station_config: Path) -> None:
    """Refuse the start while a move of the lens files, begun to follow a change of the camera roles, stands
    unfinished.

    Asked before the roles are read or anything is planned from a calibration file: half of a change is no
    state to plan a correction from. What ends such a move is the backend's rule and the backend's sentence
    (``standing_move``), printed as it is. Where a backend start ends it, the refusal adds the command that
    starts the backend alone on this station's files; where the sentence asks for something else, it adds where
    the journal lies.
    """
    standing = standing_move(calibration)
    # The journal is there only while a move is under way.
    if standing is None:
        return
    # What this launcher gives its own backend, quoted so that the line can be pasted into a shell.
    environment = station_environment(calibration, settings_file, station_config)
    given = " ".join(f"{name}={shlex.quote(value)}" for name, value in environment.items())
    if standing.start_ends_it:
        # A start that meets a passing failure, a full disk for one, leaves the move standing and logs why.
        raise StartupError(
            f"{standing.sentence}; the launcher moves no file: start the page's backend alone once, which "
            "finishes the move, or drops it when it had changed no file yet, and says in its log what stopped it "
            f"if it could not; stop it with Ctrl-C and start the stack again. In {EGOCAP_ROOT}:\n"
            f"  {given} {_BACKEND_ALONE}"
        )
    # No backend start ends this one, so none is promised: the sentence says what does, and names the journal
    # without its directory, which a terminal can give.
    raise StartupError(
        f"{standing.sentence}. The launcher moves and removes no file: the file is {calibration / JOURNAL_NAME}, "
        "and once it is gone the stack starts again, backend included. A backend started alone is given this "
        f"station's files so (this version's in {EGOCAP_ROOT}):\n  {given} {_BACKEND_ALONE}"
    )


def assigned_roles(
    pairs: Sequence[str], streams: Sequence[str], settings_file: Path, calibration: Path
) -> tuple[dict[str, str], dict, RoleSeed | None]:
    """The camera role of each bridged stream for this start, by stream, the station's port labels by camera,
    and the roles this start was told that are still to be saved.

    The roles are the saved assignment's, the one the page shows and changes. ``--stream-role`` values
    (``pairs``) are held against it: where they contradict it the start is refused, so that the two never
    differ; where the roles they name are still free they are this start's too, and come back as a seed for
    ``save_seed``. Nothing is written here, so a start refused later leaves the saved roles as they were. An
    assignment that cannot be read gives no stream a role.
    """
    told = stream_roles(pairs, streams) if pairs else {}
    try:
        saved = read_assignment(settings_file)
    except AssignmentUnreadable as unreadable:
        # The page repairs a damaged registry, and it needs the stack up for that.
        if pairs:
            raise StartupError(
                f"{unreadable}, so --stream-role cannot be held against them; start without --stream-role and "
                f"repair the stations on {_ASSIGN_ON_THE_PAGE}"
            ) from None
        print(f"WARNING: {unreadable}; no stream is given a camera role from them")
        return launch_roles({}, streams), {}, None
    # A role held by another camera, or a stream held under another role, is the page's word against the flag's.
    stored = {camera: role for role, camera in saved.roles.items() if camera is not None}
    if any(
        saved.roles.get(role) not in (None, stream) or stored.get(stream, role) != role
        for stream, role in told.items()
    ):
        raise StartupError(
            f"--stream-role says {_said_roles(told)}, and {saved.holder} assigns "
            f"{_said_roles(launch_roles(saved.roles, streams))}; start without --stream-role to use the saved "
            f"roles, or change them on {_ASSIGN_ON_THE_PAGE}"
        )
    # What was told for a role nobody holds yet is this start's, and the page is to show it once it is saved.
    fresh = {stream: role for stream, role in told.items() if saved.roles.get(role) is None}
    if not fresh:
        return launch_roles(saved.roles, streams), dict(saved.labels), None
    seeded = {**saved.roles, **{role: stream for stream, role in fresh.items()}}
    # A lens file stamped for a camera follows it to the role it is given, and only the page's backend moves
    # one, with its journal and its history. The same question the page asks before a save, answered by reading
    # and asked with no answer for a file that names no camera: such a file then stays as it is and gives no
    # step, so every step is a file that names its camera and would have to move or be set aside.
    moves = plan_moves(calibration, saved.roles, seeded)
    if moves.steps or moves.refusal:
        # The files the page would move, or the page's own reason why it could not.
        which = moves.refusal or ", ".join(step.source for step in moves.steps)
        raise StartupError(
            f"--stream-role says {_said_roles(told)}, and saving that would move a lens file ({which}), which "
            f"only the page does; start without --stream-role and assign the cameras on {_ASSIGN_ON_THE_PAGE}, "
            "which says what becomes of each file before it saves"
        )
    return launch_roles(seeded, streams), dict(saved.labels), RoleSeed(seeded, fresh, saved)


def save_seed(settings_file: Path, seed: RoleSeed, calibration: Path) -> None:
    """Save the roles this start was told where the page reads them, and say so.

    Called once every check of the start has passed and before anything is deployed or started, so that a
    start that is refused has saved nothing. The save itself refuses roles a lens file in ``calibration``
    would have to follow.
    """
    try:
        # The lens files were asked about for the assignment read then; a change since was not.
        if read_assignment(settings_file) != seed.checked:
            raise StartupError("the saved camera roles changed while this start was being checked; start again")
        saved = write_assignment(settings_file, seed.roles, calibration)
    except AssignmentUnreadable as failed:
        raise StartupError(
            f"{failed}; start without --stream-role and assign the cameras on {_ASSIGN_ON_THE_PAGE}"
        ) from None
    print(
        f"--stream-role: saved {_said_roles(seed.fresh)} as camera roles of {saved.holder}; "
        f"{_ASSIGN_ON_THE_PAGE} shows and changes them, and --stream-role is not needed at the next start"
    )


def report_streams(streams: Sequence[BridgedStream]) -> None:
    """Print each stream's camera role, picture size and track, to be held against the cabling: streams given
    each other's roles are corrected with each other's lenses."""
    for stream in streams:
        width, height = stream.source_size_wh
        # A label is the station's own word for the port, said only where it stated one, and quoted: typed text
        # could otherwise read as the rest of the line.
        labelled = f" (port label {stream.label!r})" if stream.label else ""
        role = stream.role or "no camera role"
        print(f"stream {stream.name!r}{labelled}: {role}, {width}x{height}, track {stream.track}")
    without = [stream.name for stream in streams if stream.role is None]
    if without:
        have, are = ("has", "is") if len(without) == 1 else ("have", "are")
        said = f"{_listed(without)} {have} no camera role and {are} published as received"
        # Bridged all the same: the page needs the pictures to have the cameras identified. Once every role
        # has its camera, a stream without one is a camera the station has beside them, and nothing is asked.
        if {stream.role for stream in streams} >= set(ROLE_INTRINSICS):
            print(f"{said}, and recorded so, with no correction: every camera role has its camera")
        else:
            print(
                f"{said}: identify the cameras on {_ASSIGN_ON_THE_PAGE}, then start the stack again to apply "
                "the roles"
            )


def report_sender(path: Path, settings: SenderSettings, bitrates: Sequence[int], release: str) -> None:
    """Print the rate and the bitrate the sender runs with, and for several streams what they add up to: they
    share the one link between the Orin and this PC."""
    # A profile's only stream is the whole of what the link carries.
    if len(settings.stream_ids) == 1:
        print(f"sender config {path}: {settings.fps} fps, {settings.total_bitrate_mbps} Mbit/s, release {release}")
        return
    each = ", ".join(f"{name!r} {rate}" for name, rate in zip(settings.stream_ids, bitrates, strict=True))
    print(
        f"sender config {path}: {len(settings.stream_ids)} streams at {settings.fps} fps, "
        f"{settings.total_bitrate_mbps} Mbit/s in all ({each}), release {release}"
    )


def enabled_rectifications(directory: Path) -> dict[str, Mapping[str, Any]]:
    """The entries of the station's rectification plan that are switched on, by camera role.

    A station without a plan file rectifies nothing. A file that is there and cannot be understood is a startup
    error: starting without it would publish, and record, video the operator chose to have corrected.
    """
    try:
        entries = read_plan(directory)
    except PlanFileError as unusable:
        # The library names the file alone; a terminal is where its whole path helps.
        raise StartupError(
            f"the rectification plan {plan_path(directory)} cannot be used: {unusable}; {_PLAN_WAY_OUT}"
        ) from unusable
    return {role: entry for role, entry in entries.items() if entry["enabled"]}


def plan_stream_rectification(
    stream: BridgedStream, entry: Mapping[str, Any], directory: Path, run_dir: Path
) -> StreamRectification:
    """Plan one stream's rectification from its role's installed intrinsics and write its table into ``run_dir``.

    Every refusal, of the calibration, of the geometry or of the table file, is a startup error carrying the
    library's reason: nothing falls back to uncorrected video. A lens file that names another camera is refused;
    one that names none is applied and warned of, however many streams are bridged.
    """
    calibration = ROLE_INTRINSICS[stream.role]
    table = run_dir / f"rectify_{stream.role}{REMAP_TABLE_SUFFIX}"
    what = f"cannot rectify stream {stream.name!r} (role {stream.role}, calibration {calibration})"
    try:
        # Read once: the hash the run records is of the very bytes the table was planned from.
        intrinsics, digest = load_intrinsics_with_sha256(directory / calibration)
        # A solve stamps the camera it was made for, and a role can change hands afterwards. Another camera's
        # lens model corrects without complaint wherever the two pictures are the same size, so it is asked
        # before anything is planned, with the name this stream's camera is reported under.
        elsewhere = other_camera_problem(intrinsics.record, stream.name, calibration)
        if elsewhere is not None:
            raise StartupError(f"{what}: {elsewhere}, or {_NO_RECTIFY_HINT}")
        # A file that names no camera, as another tool's or one placed by hand, gave the check above nothing
        # to compare. That alone stops no start, and nothing but the operator's own word on the page names
        # such a file: it is used, and the operator is told that the correction rests on it being this camera's.
        unnamed = camera_stamp_note(intrinsics.record, calibration)
        # What the page does with the file decides what the operator is told to do about it.
        settled = _UNREADABLE_STAMP_APPLIED if odd_stamp(intrinsics.record) else _UNNAMED_LENS_APPLIED
        # A lens solved on a stream the bridge had shrunk says by how much in its stream stamp. The planner takes
        # that number, or an exact match of the sizes, and guesses no other relation between them.
        plan = plan_rectification(
            intrinsics,
            stream.source_size_wh,
            OutputGeometry.from_record(entry),
            calibration_divisor=declared_divisor(intrinsics),
        )
    except (CalibrationFileError, RectificationError) as refused:
        raise StartupError(
            f"{what}: {refused}; change the plan in the Rectification tool or calibrate the camera again, or "
            f"{_NO_RECTIFY_HINT}"
        ) from refused
    try:
        facts = write_remap_table(table, plan)
        # The bridge reads the file once, at its start, and stops on a damaged one. Read back here, a bad table
        # stops the launcher before any child runs.
        written = read_remap_table(table)
    except RemapTableError as refused:
        # Neither the plan nor the calibration is at fault when the file cannot be put down or picked up again.
        raise StartupError(
            f"cannot rectify stream {stream.name!r} (role {stream.role}): {refused}; make sure {run_dir} can be "
            f"written and has room for the table, or {_NO_RECTIFY_HINT}"
        ) from refused
    # The step refuses a table made for another picture size, and the bridge's downscale one whose picture is
    # not the oversample times the size the descriptor declares.
    planned = (stream.source_size_wh, plan.table_size_wh, facts["fnv1a64"])
    if (written.source_size_wh, written.output_size_wh, written.fnv1a64) != planned:
        raise StartupError(
            f"the remap table {table} does not read back as planned for stream {stream.name!r}: it changed on "
            f"its way to the disk; start again, or {_NO_RECTIFY_HINT}"
        )
    record = {**plan.metadata(calibration_file=calibration, calibration_sha256=digest), "table": facts}
    # Said after the planner's own warnings, with where the file's camera is settled.
    warnings = plan.warnings if unnamed is None else (*plan.warnings, f"{unnamed}, {settled}")
    return StreamRectification(table, plan.size_wh, plan.geometry.oversample, record, warnings)


def refuse_one_lens_for_two_cameras(streams: Sequence[BridgedStream], directory: Path) -> None:
    """Refuse to correct two bridged streams from calibration files that are the same byte for byte: a lens
    file copied under a second role's name describes one of the two cameras and bends the other's picture.

    Asked before any stream is planned, of the files' bytes alone: a copy saved again with other bytes is not
    seen here. A file that cannot be read is left to the
    planning of its own stream, which says so in its own sentence.
    """
    seen: dict[str, BridgedStream] = {}
    for stream in streams:
        try:
            digest = hashlib.sha256((directory / ROLE_INTRINSICS[stream.role]).read_bytes()).hexdigest()
        except OSError:
            continue
        other = seen.setdefault(digest, stream)
        if other is not stream:
            raise StartupError(
                f"cannot rectify streams {other.name!r} and {stream.name!r} (roles {other.role} and "
                f"{stream.role}): {ROLE_INTRINSICS[other.role]} and {ROLE_INTRINSICS[stream.role]} are the same "
                "file, and one lens is not two cameras'; calibrate each camera's own lens from the page, or "
                f"{_NO_RECTIFY_HINT}"
            )


def plan_rectifications(
    streams: Sequence[BridgedStream], directory: Path, run_dir: Path
) -> dict[str, StreamRectification]:
    """Plan the rectification of every bridged stream whose camera role the station's plan switches on.

    Returns the planned ones by stream name, and prints what becomes of each stream. A plan that cannot be built
    is a startup error.
    """
    enabled = enabled_rectifications(directory)
    refuse_one_lens_for_two_cameras([stream for stream in streams if stream.role in enabled], directory)
    planned: dict[str, StreamRectification] = {}
    # Beside a corrected camera an uncorrected one is easy to miss on the page, so its line is a warning.
    mixed = any(stream.role in enabled for stream in streams)
    for stream in streams:
        entry = enabled.get(stream.role)
        # A stream without a role, or whose role has no entry switched on, is published as it arrives.
        if entry is None:
            print(
                f"{'WARNING: ' if mixed else ''}stream {stream.name!r}: published as received; "
                "no rectification is switched on for it"
            )
            continue
        rectification = planned[stream.name] = plan_stream_rectification(stream, entry, directory, run_dir)
        source, output = stream.source_size_wh, rectification.output_size_wh
        across, down = rectification.record["field_of_view_deg"]
        made = rectification.record["table_size_wh"]
        # Said only when the table's picture is not the published one.
        oversampled = (
            f" (corrected at {made[0]}x{made[1]}, then shrunk by {rectification.oversample})"
            if rectification.oversample > 1
            else ""
        )
        print(
            f"stream {stream.name!r}: rectified as {stream.role}, {source[0]}x{source[1]} to "
            f"{output[0]}x{output[1]}{oversampled}, field of view {across:.1f} by {down:.1f} degrees; "
            f"table {rectification.table}"
        )
        for warning in rectification.warnings:
            print(f"WARNING: stream {stream.name!r}: {warning}")
    # Said and not refused: a camera CaptureServer opens itself never passes through the bridge, so a choice saved
    # for it cannot be applied here, and stopping on it would keep the whole station down.
    bridged = {stream.role for stream in streams}
    unfilled = [role for role in enabled if role not in bridged]
    if unfilled and None in bridged:
        # Streams without a role were just named, and any of them may be the camera of such a role: one
        # sentence for all the roles, since each is waiting for the same thing.
        those, them = ("that role", "it") if len(unfilled) == 1 else ("those roles", "them")
        print(
            f"WARNING: the rectification plan switches on {_joined(unfilled)}, and no bridged stream fills "
            f"{those} yet; nothing is rectified for {them} until the cameras are given their roles"
        )
        return planned
    for role in unfilled:
        print(
            f"WARNING: the rectification plan switches on {role}, which no bridged stream fills; that camera "
            "is not rectified"
        )
    return planned


def report_pose_sources(directory: Path) -> None:
    """Say when the station's head-camera position or wrist offsets do not say their poses are the OpenXR ones
    this stack records.

    Said and not refused: recording does not read them, and the tools that do say the same and build nothing
    on such a file. A file that names another tracking source reads without complaint and is wrong here, so
    it is a WARNING. A file that names none is what every station calibrated before the stamp has: it is
    said as a note, so those stations do not start under a warning each time.
    """
    for name in (HEAD_EXTRINSICS, WRIST_OFFSETS):
        path = directory / name
        # A station not yet calibrated has neither, and the page's checklist is what asks for them.
        if absent(path):
            continue
        label = "WARNING"
        try:
            record = read_json_object(path)
            problem = pose_source_problem(record, name)
            if not states_pose_source(record):
                label = "note"
        except CalibrationFileError as unreadable:
            problem = str(unreadable)
        if problem is not None:
            print(f"{label}: {problem}")


def bridge_divisor(rectification: StreamRectification | None, scale_div: int = BRIDGE_DOWNSCALE) -> int:
    """The integer the bridge shrinks a stream by after its steps: for a rectified stream the plan's oversample,
    which is 1 when the table makes the published picture itself; for one published as received, ``scale_div``
    (``--bridge-scale-div``). A rectified stream's size is the plan's, whatever ``scale_div`` says."""
    return rectification.oversample if rectification is not None else scale_div


def published_size(
    stream: BridgedStream, rectification: StreamRectification | None, scale_div: int = BRIDGE_DOWNSCALE
) -> tuple[int, int]:
    """The size of the picture the bridge publishes for a stream, which CaptureServer's descriptor declares."""
    if rectification is not None:
        return rectification.output_size_wh
    return stream.source_size_wh[0] // scale_div, stream.source_size_wh[1] // scale_div


def bridge_stream_arguments(
    stream: BridgedStream, rectification: StreamRectification | None, scale_div: int = BRIDGE_DOWNSCALE
) -> list[str]:
    """The bridge flags that publish one stream, with its rectify step when a table was planned for it."""
    flags = ["--stream", f"{stream.name}={stream.track}:{bridge_divisor(rectification, scale_div)}"]
    if rectification is not None:
        # Named for the stream, since each camera has its own table. Everything after the "=" is the path.
        flags += ["--gpu-step", f"{stream.name}:rectify={rectification.table}"]
    return flags


def published_cameras(
    streams: Sequence[BridgedStream],
    rectifications: Mapping[str, StreamRectification],
    scale_div: int = BRIDGE_DOWNSCALE,
) -> list[CameraStream]:
    """What this run publishes each bridged camera as, for the streams state: stream, role, sizes, rectification.

    Each is named as CaptureServer offers the camera. ``rectification`` is None for one published as received.
    """
    cameras = []
    for stream in streams:
        rectification = rectifications.get(stream.name)
        cameras.append(
            CameraStream(
                camera=stream.name,
                stream=stream.name,
                role=stream.role,
                source_size_wh=stream.source_size_wh,
                divisor=bridge_divisor(rectification, scale_div),
                published_size_wh=published_size(stream, rectification, scale_div),
                rectification=None if rectification is None else rectification.record,
            )
        )
    return cameras


def glove_plugin_requested(environ: Mapping[str, str]) -> bool:
    """Whether this run asks capture for the glove plugin: ``EGOCAP_CAPTURE_PLUGINS``, which the backend
    inherits from this launcher, names ``manus``. A value the backend will refuse is its to report."""
    names = (name.strip().lower() for name in environ.get("EGOCAP_CAPTURE_PLUGINS", "").split(","))
    return "manus" in names


def check_station_cameras(station_config: Path) -> None:
    """Refuse a station file that lists ``video_sources``, which the backend does not accept."""
    try:
        data = yaml.safe_load(station_config.read_text())
        # Match the backend's flat and wrapped station layouts; only the first wrapped station is used.
        station = next(iter(data["stations"].values())) if "stations" in data else data
        requested = [
            source.get("name", source) if isinstance(source, dict) else source
            for source in station.get("video_sources") or []
        ]
    except (OSError, yaml.YAMLError, KeyError, StopIteration, TypeError, AttributeError) as error:
        raise StartupError(f"cannot read the station file {station_config}: {error}") from error
    if requested:
        raise StartupError(
            f"the station file {station_config} lists video_sources {requested}; a station's cameras are the "
            "LiveKit streams from the Orin, so leave video_sources out"
        )


def load_timesync_tool(path: Path):
    """The timesync module's tool, imported so its address and reference-id helpers have one copy."""
    import importlib.util

    if not path.is_file():
        raise StartupError(f"the timesync tool {path} does not exist (--timesync-tool)")
    spec = importlib.util.spec_from_file_location("timesync_tool", path)
    if spec is None or spec.loader is None:
        raise StartupError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # The tool's dataclasses look their module up by name, so it is registered while it runs.
    sys.modules["timesync_tool"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop("timesync_tool", None)
        raise
    return module


def port_open(host: str, port: int) -> bool:
    """Whether something accepts TCP connections at host:port."""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


@dataclass(frozen=True)
class NeededPort:
    """A port of this PC that a program of the stack listens on."""

    number: int
    #: ``tcp`` or ``udp``.
    kind: str
    #: Whose it is, as a refusal says it: "the backend's".
    whose: str
    #: What chooses another port, where something does: an option, or a setting in the environment.
    option: str | None = None
    #: The address the program binds; empty for every address of this PC.
    host: str = "127.0.0.1"


def port_number(text: str) -> int:
    """A port given on the command line, once it is one a program can bind."""
    if not (text.isascii() and text.isdigit() and 1 <= int(text) <= 65535):
        raise argparse.ArgumentTypeError(f"needs a port from 1 to 65535, got {text!r}")
    return int(text)


def viser_endpoint(environ: Mapping[str, str]) -> tuple[str, int] | None:
    """Where the backend's 3D view will listen, read from the environment the backend is started in as the
    backend reads it (``egocap_web.config.visualization_from_env``); None when it is switched off.

    Also None for a setting the backend itself refuses: that refusal is the backend's to make, with its words.
    None as well for a number that is no port: there is nothing to ask the system about, and the question
    would end this launcher in a traceback. The 3D view's own server reports it when it cannot listen there.
    """
    if environ.get("EGOCAP_VISER_ENABLED", "1").strip().lower() not in ("1", "true", "yes"):
        return None
    try:
        port = int(environ.get("EGOCAP_VISER_PORT", "8085"))
    except ValueError:
        return None
    if not 1 <= port <= 65535:
        return None
    return environ.get("EGOCAP_VISER_HOST", "127.0.0.1"), port


def needed_ports(
    backend_port: int,
    livekit: bool,
    mock_sender_port: int | None,
    viser: tuple[str, int] | None = None,
    chrony_cmd_port: int | None = None,
) -> list[NeededPort]:
    """The ports of this PC the programs about to be started listen on, each with the address it is bound on.

    ``livekit`` is whether a LiveKit server is started; ``mock_sender_port`` is the profile's video port when a
    local mock sender listens on it, None when the sender is on the Orin or there is none. ``viser`` is where
    the backend's 3D view listens, None when it is switched off; ``chrony_cmd_port`` is the command port of the
    time-sync follower, None when none is started (no Orin).
    """
    ports = [
        NeededPort(backend_port, "tcp", "the backend's", "--backend-port"),
        NeededPort(CAPTURE_SERVER_PORT, "tcp", "CaptureServer's"),
    ]
    if viser is not None:
        host, port = viser
        ports.append(
            NeededPort(port, "tcp", "the backend's 3D view's", "EGOCAP_VISER_PORT in the environment", host)
        )
    if livekit:
        ports += [
            NeededPort(LIVEKIT_PORT, "tcp", "LiveKit's"),
            # LiveKit listens for media on the addresses of the network interfaces, whatever it is told to bind.
            NeededPort(LIVEKIT_RTC_TCP_PORT, "tcp", "LiveKit's", host=""),
            NeededPort(LIVEKIT_RTC_UDP_PORT, "udp", "LiveKit's", host=""),
        ]
    if mock_sender_port is not None:
        # The mock sender binds loopback unless it is told another address, and the launcher tells it none.
        ports.append(NeededPort(mock_sender_port, "tcp", "the mock sender's", "--sender-port"))
    if chrony_cmd_port is not None:
        ports.append(NeededPort(chrony_cmd_port, "udp", "the time-sync follower's", "--chrony-cmd-port"))
    return ports


def port_taken(kind: str, number: int, host: str = "") -> bool:
    """Whether a program on this PC already holds the port on ``host``, the address a program of the stack
    will bind; an empty ``host`` asks for every address of this PC.

    Asked of the address and not of the number alone: a listener on another address of this PC does not keep
    a program from binding loopback.
    """
    # A listener answers a connection whichever address it bound; a bind alone misses one on some systems.
    if kind == "tcp" and port_open("127.0.0.1" if host in ("", "0.0.0.0") else host, number):
        return True
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM if kind == "tcp" else socket.SOCK_DGRAM) as probe:
        if kind == "tcp":
            # As a server sets it: connections left closing by a run that has just ended hold nothing.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, number))
        except OSError as error:
            # Any other refusal (a port this user may not bind, an address this PC does not have) is the
            # program's own to report.
            return error.errno == errno.EADDRINUSE
    return False


def _said(command: Sequence[str]) -> str:
    """What a short query tool printed; nothing when it is not installed or takes too long."""
    try:
        tool = subprocess.Popen(  # noqa: S603 -- a fixed tool name with a port number
            list(command), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
        )
    except OSError:
        return ""
    with tool:
        try:
            return tool.communicate(timeout=2.0)[0]
        except subprocess.TimeoutExpired:
            # Ended here, so that leaving the block does not wait for it after all.
            tool.kill()
            return ""


def lsof_holder(listing: str, number: int) -> str | None:
    """The process bound to a port, as ``name (pid N)``, from ``lsof -F pcn`` output; None when none is.

    ``lsof -i`` also lists a socket that is only connected to the port, under whichever process has it. Such a
    socket's name is ``local->remote``: the holder is the process with a socket whose local end is the port.
    """
    pid = name = None
    for line in listing.splitlines():
        field, value = line[:1], line[1:]
        if field == "p":
            # A new process: the fields that follow are its own.
            pid, name = value, None
        elif field == "c":
            name = value
        elif field == "n" and pid is not None and value.split("->", 1)[0].rsplit(":", 1)[-1] == str(number):
            return f"{name or 'a process'} (pid {pid})"
    return None


def port_holder(kind: str, number: int) -> str | None:
    """The program that holds a port, as ``name (pid N)``, where a tool of this system tells; None where none
    does. A process of another user is not named to this one."""
    letter = "t" if kind == "tcp" else "u"
    # ``ss`` lists sockets by their local port, so what it names is the holder.
    found = re.search(r'users:\(\("([^"]+)",pid=(\d+)', _said(["ss", "-H", f"-l{letter}np", f"sport = :{number}"]))
    if found is not None:
        return f"{found[1]} (pid {found[2]})"
    listening = ["-sTCP:LISTEN"] if kind == "tcp" else []
    return lsof_holder(_said(["lsof", "-nP", f"-i{kind.upper()}:{number}", *listening, "-Fpcn"]), number)


def refuse_taken_ports(ports: Sequence[NeededPort]) -> None:
    """Stop the start when a port the stack needs is already held, naming each port, whose it is and, where
    the system tells, the program that holds it.

    Asked before anything is deployed or started: a program left by an earlier run would otherwise stop this
    one half way up, with the Orin's sender already running.
    """
    taken = [port for port in ports if port_taken(port.kind, port.number, port.host)]
    if not taken:
        return
    said = []
    for port in taken:
        holder = port_holder(port.kind, port.number)
        kind = port.kind.upper()
        # Where no tool names the holder, the commands that do for whoever may run them.
        how = f"`ss -l{port.kind[0]}np` or `lsof -nP -i{kind}:{port.number}` names the program"
        by = f" by {holder}" if holder is not None else f" ({how})"
        said.append(f"port {port.number} ({port.whose}, {kind}) is already in use{by}")
    # Another port is offered only where one option answers the whole refusal.
    other = f", or choose another port with {taken[0].option}" if len(taken) == 1 and taken[0].option else ""
    programs = "that program" if len(taken) == 1 else "those programs"
    remedy = f"An earlier run may still be up: stop {programs}{other}, then start again."
    raise StartupError(f"{'; '.join(said)}. {remedy}")


def report_cloudxr() -> None:
    """Say, before a start with real capture, whether a CloudXR service is already running, and name the command
    that stops or starts one.

    CaptureServer attaches to the service and fails its capture session without one, so the operator is told
    which of the two it will meet. Only told: a service found here may be the one the operator wants, so the
    launcher never stops it. And only a courtesy: whatever goes wrong while looking is said in one line and
    the start goes on, since CaptureServer reports a missing service itself.
    """
    # The session tool imports this module for its port checks; under the name it asks for it finds this very
    # module, also where the launcher runs as a script, instead of loading a second copy.
    sys.modules.setdefault("start_system", sys.modules[__name__])
    try:
        import cloudxr_session  # noqa: PLC0415 -- a sibling tool that imports this one

        lines = cloudxr_session.launch_lines(cloudxr_session.find_session(cloudxr_session.default_install_dir()))
    except Exception:  # noqa: BLE001 -- no failure of this look may fail a start
        lines = [
            "CloudXR service: could not be looked for; the start goes on. "
            "`uv run python tools/cloudxr_session.py status` says more."
        ]
    for line in lines:
        print(line)


class _Passed:
    """One of the launcher's output streams while a run log is open: what is written to it goes to the stream
    it stands for and into the log."""

    def __init__(self, log: "RunLog", stream: TextIO | None) -> None:
        """Stand for ``stream``, passing what is written on through ``log``. A launcher started with that
        output closed has no stream there: what it prints is then logged and shown nowhere."""
        self._log = log
        self._stream = stream

    def write(self, text: str) -> int:
        """Show and log ``text``; a stream that no longer takes it is not an error of the writer's."""
        self._log.record(text, self._stream)
        return len(text)

    def flush(self) -> None:
        """Nothing is held back: every write is passed on at once."""

    def __getattr__(self, name: str) -> Any:
        """Everything else (whether it is a terminal, its encoding) is the stream's own answer."""
        return getattr(self._stream, name)


class RunLog:
    """What the launcher and its helpers print, kept in a file of the run directory as well as shown.

    While it is open the launcher's own output streams pass every line to the terminal and into the file, and
    a helper started with ``for_helper()`` writes into a pipe that a thread of this log reads the same way. A
    terminal that has gone away (a pipe whose reader ended) stops nothing: the line is still logged, and that
    stream is written to no more.
    """

    def __init__(self, path: Path) -> None:
        """Name the file; nothing is opened or changed until ``open``."""
        self.path = path
        self._file: TextIO | None = None
        self._streams: tuple[TextIO, TextIO] | None = None
        # The streams that refused a write: trying each line again would only fail again.
        self._gone: set[int] = set()
        # The launcher's thread and the helpers' reader write through one door.
        self._guard = threading.Lock()
        self._helper_end: int | None = None
        self._reader: threading.Thread | None = None

    def open(self) -> None:
        """Start logging: take the place of the output streams and start reading the helpers' pipe."""
        self._file = self.path.open("a", encoding="utf-8", errors="replace")
        self._streams = (sys.stdout, sys.stderr)
        sys.stdout, sys.stderr = _Passed(self, sys.stdout), _Passed(self, sys.stderr)
        read_end, self._helper_end = os.pipe()
        # A daemon: a helper's child that keeps the pipe open must not keep the launcher from exiting.
        self._reader = threading.Thread(target=self._relay, args=(read_end,), name="launcher-log", daemon=True)
        self._reader.start()

    def close(self) -> None:
        """Stop logging and give the output streams back. What helpers had written is read to its end, for a
        bounded time."""
        if self._streams is None:
            return
        sys.stdout, sys.stderr = self._streams
        os.close(self._helper_end)
        self._reader.join(timeout=2.0)
        with self._guard:
            self._file.close()
            self._file, self._streams = None, None

    def __enter__(self) -> "RunLog":
        """Open for a block."""
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close at the block's end, however it ended."""
        self.close()

    def for_helper(self) -> dict[str, int]:
        """The output arguments for a helper process, whose lines then reach the terminal and the log through
        this launcher and never a terminal that went away."""
        return {"stdout": self._helper_end, "stderr": self._helper_end}

    def record(self, text: str, stream: TextIO | None) -> None:
        """Write ``text`` into the log and on to ``stream``, which is given up on once it refuses a write.
        None stands for an output the launcher was started without."""
        with self._guard:
            self._keep(text)
            if stream is None or id(stream) in self._gone:
                return
            try:
                stream.write(text)
                stream.flush()
            except (OSError, ValueError):
                # The reader of a pipe ended, or the stream was closed: the stop this may be part of goes on.
                self._gone.add(id(stream))

    def _keep(self, text: str) -> None:
        """Write into the file, while it is open; the caller holds the guard."""
        if self._file is not None:
            self._file.write(text)
            self._file.flush()

    def keep(self, text: str) -> None:
        """Write ``text`` into the log only: for what reaches the terminal by another way, such as the
        traceback the interpreter prints for an error that ends the program, after this log is closed."""
        with self._guard:
            self._keep(text)

    def _relay(self, read_end: int) -> None:
        """Pass on what helpers write until every writer has closed the pipe; the reader thread's work."""
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        with os.fdopen(read_end, "rb", buffering=0) as pipe:
            while chunk := pipe.read(65536):
                self.record(decoder.decode(chunk), self._streams[0] if self._streams is not None else sys.stdout)


@contextlib.contextmanager
def stop_signals_noted(note: Callable[[], None]) -> Iterator[None]:
    """While the block runs, Ctrl-C, SIGTERM and SIGHUP call ``note`` and raise nothing, so no step of a stop
    is cut short by one. The handlers found are put back afterwards."""
    previous: dict[int, Any] = {}

    def noted(signum, frame) -> None:
        """The handler: pass the signal on as a call and raise nothing."""
        note()

    try:
        for sig in (signal.SIGINT, *STOP_SIGNALS):
            previous[sig] = signal.signal(sig, noted)
        yield
    finally:
        for sig, handler in previous.items():
            # None stands for a handler that was not set from Python, which cannot be put back from here.
            if handler is not None:
                signal.signal(sig, handler)


@dataclass
class Managed:
    """One child process and the log file its output goes to."""

    name: str
    process: subprocess.Popen
    log: Path
    grace_s: float = DEFAULT_GRACE_S
    leader_only: bool = False
    # An optional child may exit without stopping the stack; see watch().
    optional: bool = False


def raise_if_a_child_exited(stack: "Stack") -> None:
    """Stop startup when a required child has already exited; an optional one is left to ``watch``.

    A sender that ended cleanly is the requested end of its run, which ``watch`` reports, not a startup failure.
    """
    for child in stack.children:
        if child.optional or child.process.poll() is None:
            continue
        if child.name == "sender" and child.process.returncode == 0:
            continue
        raise StartupError(f"{child.name} exited with {child.process.returncode}; see {child.log}")


def run_supervised(stack: "Stack", command: list[str]) -> int:
    """Run a helper to completion while checking the stack's children once a second.

    A required child that dies meanwhile stops the helper and raises, instead of going unnoticed until it returns.
    """
    process = None
    try:
        # A stop request waits until the helper is one the ``finally`` below ends.
        with stack.creating():
            process = subprocess.Popen(command, **stack.helper_output)
        while process.poll() is None:
            raise_if_a_child_exited(stack)
            time.sleep(1)
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
    return process.returncode


def watch(stack: "Stack") -> Managed:
    """Block until a required child exits and return it.

    An optional child that exits is reported once and the stack keeps running.
    """
    reported: set[str] = set()
    while True:
        for child in stack.children:
            if child.process.poll() is None:
                continue
            if not child.optional:
                return child
            if child.name not in reported:
                reported.add(child.name)
                print(
                    f"WARNING: {child.name} exited with {child.process.returncode}; the preview stays up and "
                    f"capture times are unavailable; see {child.log}"
                )
        time.sleep(1)


class Stack:
    """Starts child processes one at a time and stops every one of them, last first, on exit."""

    def __init__(self, workdir: Path) -> None:
        """Keep each child's log under ``workdir`` so a failed step can point at the file to read."""
        self.workdir = workdir
        self.children: list[Managed] = []
        #: The output arguments of a helper run beside the children (``RunLog.for_helper``); none sends its
        #: output straight to the terminal.
        self.helper_output: Mapping[str, int] = {}
        #: What a process is created under, so that a stop request cannot land between its creation and the
        #: line that makes the stop cover it (``StopRequest.held``); nothing by default.
        self.creating: Callable[[], contextlib.AbstractContextManager[None]] = contextlib.nullcontext

    def start(
        self,
        name: str,
        command: Sequence[str],
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
        grace_s: float = DEFAULT_GRACE_S,
        leader_only: bool = False,
        optional: bool = False,
    ) -> Managed:
        """Launch a child in its own process group so stopping it also stops anything it spawned.

        ``leader_only`` sends the polite SIGINT to the child itself and not to its whole group, for a child that
        closes its own helper processes in an order of its own (the backend's video writers). ``optional`` marks a
        child whose exit is reported but does not stop the stack.
        """
        # Each child writes to its own file so a failed step can point the operator at the output to read.
        log = self.workdir / f"{name}.log"
        # A new session makes the child the leader of its own process group, so a signal to the group reaches
        # anything it spawned and never this script.
        with self.creating(), log.open("w") as handle:
            try:
                process = subprocess.Popen(
                    list(command),
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, **(env or {})},
                    cwd=cwd,
                    start_new_session=True,
                )
            except OSError as error:
                # A wrong tool path is an operator mistake, so say which tool instead of printing a traceback.
                raise StartupError(f"cannot start {name} ({command[0]}): {error}") from error
            # Registering the child here is what makes stop_all() cover it even if a later step fails. Inside
            # the block that holds a stop request back: a child that exists is one the stop knows of.
            child = Managed(name, process, log, grace_s, leader_only, optional)
            self.children.append(child)
        print(f"started {name} (pid {process.pid}); log {log}")
        return child

    def wait_until(self, child: Managed, ready, what: str, timeout_s: float) -> None:
        """Block until ``ready()`` is true, failing early if the child exits first."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if child.process.poll() is not None:
                raise StartupError(
                    f"{child.name} exited with {child.process.returncode} before {what}; see {child.log}"
                )
            if ready():
                print(f"{child.name}: {what}")
                return
            time.sleep(0.5)
        raise StartupError(f"{child.name} was not ready ({what}) within {timeout_s:.0f} s; see {child.log}")

    @staticmethod
    def _signal_group(child: Managed, sig: int) -> bool:
        """Send ``sig`` to the child's process group; False when the group is already gone."""
        try:
            os.killpg(child.process.pid, sig)
        except ProcessLookupError:
            # The last process of the group exited after poll() looked, which is a stop, not an error.
            return False
        except PermissionError:
            # Nothing in the group takes a signal from this user. Some systems answer so for members that were
            # killed and are not collected yet; whether anything is left is asked when the stop ends.
            return False
        return True

    def _kill(self, child: Managed) -> None:
        """Kill the child's group and reap it, so no zombie or orphan outlives this script. One that is still
        there afterwards is found, and reported, by ``stop_all``."""
        self._signal_group(child, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.process.wait(timeout=KILL_WAIT_S)

    @staticmethod
    def _wait(child: Managed, timeout_s: float, hurry: list[bool]) -> bool:
        """Wait for the child to exit; False when its grace ran out or the operator asked to hurry."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not hurry[0]:
            try:
                child.process.wait(timeout=min(0.2, max(0.0, deadline - time.monotonic())))
                return True
            except subprocess.TimeoutExpired:
                continue
        return child.process.poll() is not None

    @staticmethod
    def _gone(child: Managed, timeout_s: float) -> bool:
        """Whether the child and whatever was left of its process group are gone, giving what was killed up to
        ``timeout_s`` to be collected by the system."""
        deadline = time.monotonic() + timeout_s
        while True:
            if child.process.poll() is not None:
                try:
                    # Signal 0 sends nothing; it only asks whether the group still has a member.
                    os.killpg(child.process.pid, 0)
                except ProcessLookupError:
                    return True
                except PermissionError:
                    # A member this user may not signal is a member all the same.
                    pass
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def _stop(self, child: Managed, hurry: list[bool]) -> None:
        """Stop one child: the polite signal and its grace, unless hurried, then the kill for one still there."""
        if child.process.poll() is not None:
            # The leader is gone already; anything it left in the group goes with it.
            self._signal_group(child, signal.SIGKILL)
            return
        if not hurry[0]:
            # SIGINT lets the receiver and sender drain and free the GPU and cameras. A leader-only child gets
            # it alone, so its helper processes are not interrupted behind its back.
            try:
                if child.leader_only:
                    child.process.send_signal(signal.SIGINT)
                else:
                    self._signal_group(child, signal.SIGINT)
            except ProcessLookupError:
                # The leader exited between poll() and the signal, which is a stop and not an error.
                pass
            if self._wait(child, child.grace_s, hurry):
                self._signal_group(child, signal.SIGKILL)
                return
            if not hurry[0]:
                print(f"{child.name} did not exit within {child.grace_s:.0f} s; killing it", file=sys.stderr)
        self._kill(child)

    def stop_all(self) -> list[Managed]:
        """Stop the children last started first, waiting for each to exit before signalling the next, and
        return the ones that are still running afterwards.

        A child later in the start order depends on the ones before it (the backend needs CaptureServer's live
        connection to close a take), so it must be gone before its dependencies are signalled. Each child gets its
        own grace period before it is killed, and whatever is left of its process group once it has exited is
        killed too.

        Nothing ends the stop before every child was dealt with. A second Ctrl-C, or a SIGTERM or SIGHUP,
        while it runs hurries it: the children still running are killed at once, without their grace. Any
        further one changes nothing.
        """
        hurry = [False]
        stopped: set[int] = set()
        with stop_signals_noted(lambda: hurry.__setitem__(0, True)):
            while True:
                try:
                    for child in reversed(self.children):
                        if id(child) not in stopped:
                            self._stop(child, hurry)
                            stopped.add(id(child))
                    return [child for child in self.children if not self._gone(child, KILL_WAIT_S)]
                except KeyboardInterrupt:
                    # One that was already on its way when the handlers were set: it hurries like the rest,
                    # and the child it interrupted is taken up again.
                    hurry[0] = True


def shut_down(stack: Stack, stop_sender: Sequence[str] | None) -> list[str]:
    """Stop everything this run started and say what became of it; returns what is not known to have stopped,
    which is nothing when all of it has.

    ``stop_sender`` is the deploy tool's command that stops the sender on the Orin, None when the Orin was never
    asked for anything. Every step is carried out whatever is pressed meanwhile: Ctrl-C, SIGTERM and SIGHUP
    hurry the children's stop and cut nothing short, the Orin is asked in a session of its own that a Ctrl-C at
    the terminal does not reach, and the wait for its answer is bounded.
    """
    while True:
        try:
            with stop_signals_noted(lambda: None):
                return _shut_down(stack, stop_sender)
        except KeyboardInterrupt:
            # Only one already on its way before the handlers were set gets here, before anything was done.
            continue


def _shut_down(stack: Stack, stop_sender: Sequence[str] | None) -> list[str]:
    """The steps of ``shut_down``, which keeps signals from cutting them short."""
    left = []
    for child in stack.stop_all():
        group = child.process.pid
        left.append(f"{child.name} (process group {group})")
        print(
            f"still running after the stop: {child.name} (process group {group}); end it with "
            f"`kill -KILL -- -{group}`",
            file=sys.stderr,
        )
    if stack.children and not left:
        print("every program this run started has stopped")
    if stop_sender is not None:
        # Ending the local ssh does not end the remote sender; ask it to stop so it frees the cameras. The
        # deploy tool's stop succeeds only when no sender is left running, which is what is then said.
        try:
            stopped = (
                subprocess.run(
                    list(stop_sender),
                    check=False,
                    timeout=ORIN_COMMAND_TIMEOUT_S,
                    start_new_session=True,
                    **stack.helper_output,
                ).returncode
                == 0
            )
        except (OSError, subprocess.SubprocessError):
            stopped = False
        if stopped:
            print("the Orin sender is stopped")
        else:
            left.append("the sender on the Orin")
            check = shlex.join([*stop_sender[:-1], "check"])
            print(
                f"could not confirm that the Orin sender stopped; the cameras stay taken while it runs: "
                f"`{check}` lists it and `{shlex.join(stop_sender)}` stops it",
                file=sys.stderr,
            )
    return left


def leave(status: int) -> NoReturn:
    """Exit with ``status`` whatever became of the terminal and whatever is pressed on the way out. Output the
    interpreter still holds for a reader that ended would otherwise fail its last flush and replace the status."""
    # Everything is stopped by now: a Ctrl-C has nothing left to do but spoil the exit.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for stream in (sys.stdout, sys.stderr):
        # Started with that output closed: there is no stream to flush.
        if stream is None:
            continue
        try:
            stream.flush()
        except (OSError, ValueError):
            # Nothing reads it any more: what is left to flush goes nowhere, and says nothing on the way.
            with contextlib.suppress(OSError, ValueError):
                os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())
    sys.exit(status)


class StopRequest:
    """What ``main`` does on Ctrl-C, SIGTERM and SIGHUP: the first of them takes the Ctrl-C path, so a closed
    terminal stops the stack like Ctrl-C does, and one that comes with it raises nothing.

    Two can arrive together: a terminal's Ctrl-C reaches the launcher and a wrapper that runs it, which may pass
    its own on. The second must not cut the stop off before it has begun; once the stop runs, its own handlers
    take such a signal as a request to hurry.

    A request is held while a child is being created (``held``): raised between the child's creation and its
    registration it would leave a child the stop does not know of. And a request can be lost: what it raises
    inside a finalizer is printed and dropped by the interpreter. So a signal that comes later than
    ``SAME_REQUEST_S`` after the last request, while the stop has not begun, asks again.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Nothing has asked for a stop yet. ``clock`` tells how far apart two signals are."""
        self.asked = False
        self._clock = clock
        self._asked_at = 0.0
        # While a child is being created a request waits; whether one came meanwhile.
        self._held = False
        self._waiting = False
        # Once the stop has begun nothing asks for it again.
        self._begun = False

    def __call__(self, signum, frame) -> None:
        """Ask for the stop, by raising ``KeyboardInterrupt`` where the main thread is, unless the stop has
        begun, this is the request just made, or a child is being created."""
        if self._begun:
            return
        # One that comes with the first is the same request; a later one found the first unanswered.
        if self.asked and self._clock() - self._asked_at < SAME_REQUEST_S:
            return
        if self._held:
            # Asked for once the child is registered, so that the stop finds it.
            self._waiting = True
            return
        self._ask()

    def _ask(self) -> None:
        """Note the request and when it was made, and raise it."""
        self.asked, self._asked_at = True, self._clock()
        raise KeyboardInterrupt

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        """Keep a stop request from raising inside the block; one that came meanwhile is raised when the block
        has ended. For the lines between a child's creation and its registration."""
        self._held = True
        try:
            yield
        finally:
            self._held = False
        if self._waiting:
            self._waiting = False
            self._ask()

    def begun(self) -> None:
        """The stop that was asked for is being carried out: no later signal asks for it again. The stop's own
        handlers take signals from here on, and this one again once they are put back."""
        self._begun = True


def control_token(log: Path) -> str | None:
    """The recording control token the backend prints at startup, once it has."""
    for line in log.read_text(errors="replace").splitlines():
        if CONTROL_TOKEN_MARKER in line:
            return line.split(CONTROL_TOKEN_MARKER, 1)[1].strip()
    return None


def ensure_receiver_environment(output: Mapping[str, int] | None = None) -> None:
    """Run the receiver's own ``setup.sh`` when its venv or its native decoder is missing; it is idempotent.
    ``output`` are the launcher's output arguments for a helper (``RunLog.for_helper``), so that what the setup
    prints is in the launcher's log like every other helper's; without them it goes to the terminal."""
    receiver_dir = REPO_ROOT / "examples/integrations/camera_streamer/camera_receiver"
    has_venv = receiver_venv_python(receiver_dir).is_file()
    has_codec = any((receiver_dir / "codec").glob("_camera_receiver_codec*.so"))
    if has_venv and has_codec:
        return
    print("setting up the camera receiver environment (first run)", flush=True)
    subprocess.run(["bash", str(receiver_dir / "setup.sh")], check=True, **(output or {}))


def receiver_venv_python(receiver_dir: Path) -> Path:
    """The Python of the receiver's own environment, where its ``setup.sh`` put it.

    ``setup.sh`` honours ``CAMERA_RECEIVER_VENV`` and ``run.sh`` ``CAMERA_RECEIVER_PYTHON``, so they decide here
    too.
    """
    explicit = os.environ.get("CAMERA_RECEIVER_PYTHON")
    if explicit:
        return Path(explicit)
    return Path(os.environ.get("CAMERA_RECEIVER_VENV", receiver_dir / ".venv")) / "bin/python"


def default_receiver_command() -> str:
    """Run the receiver with the Python from its own ``setup.sh`` environment, which has CuPy, when it exists."""
    receiver_dir = REPO_ROOT / "examples/integrations/camera_streamer/camera_receiver"
    venv_python = receiver_venv_python(receiver_dir)
    python = str(venv_python) if venv_python.is_file() else "python3"
    return shlex.join([python, str(receiver_dir / "camera_receiver.py")])


class _MockOnce(argparse.Action):
    """A second --mock would silently replace the first, so it is refused."""

    def __call__(self, parser, namespace, values, option_string=None):
        """Store the device names, refusing a repeat of the option."""
        if getattr(namespace, self.dest):
            parser.error(f"{option_string} given twice; name every device in one list")
        setattr(namespace, self.dest, list(values))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line; the LiveKit server and bridge paths may also come from environment variables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--orin", help="user@host of the Jetson; omit to start only the PC side")
    parser.add_argument("--deploy-script", type=Path, default=DEPLOY_SCRIPT, help="the sender's deploy_sender.py")
    parser.add_argument(
        "--livekit-server", default=os.environ.get("EGOCAP_LIVEKIT_SERVER"), help="livekit-server binary"
    )
    parser.add_argument("--bridge", default=os.environ.get("EGOCAP_BRIDGE"), help="camera_livekit_bridge binary")
    parser.add_argument(
        "--receiver",
        default=os.environ.get("EGOCAP_RECEIVER", default_receiver_command()),
        help="command that runs the camera receiver (takes --config FILE)",
    )
    parser.add_argument("--release", default="egocap-start", help="release name for the Orin deploy")
    parser.add_argument(
        "--sender-verbose", action="store_true", help="run the Orin sender with --verbose (per-second frame rates)"
    )
    parser.add_argument(
        "--reboot-orin",
        action="store_true",
        help="reboot the Orin first, to free cameras the driver holds",
    )
    parser.add_argument("--skip-deploy", action="store_true", help="reuse the release named by --release")
    parser.add_argument(
        "--detect",
        action="store_true",
        help="before the start's checks, find which camera route is attached by a bounded capture on the Orin, "
        "deploy the sender with the profile for the route that produced frames, and run that profile "
        "(--sender-config is the template; needs --orin and the SIPL backend)",
    )
    parser.add_argument(
        "--no-cloudxr",
        action="store_true",
        help="this station's tracking does not come through a CloudXR service: do not look for one before the "
        "start, and say nothing of one (by default a start with real capture looks and says what it found)",
    )
    parser.add_argument(
        "--sender-config",
        type=Path,
        default=DEFAULT_SENDER_CONFIG,
        help=f"sender profile uploaded to the Orin: from one to {MAX_STREAMS} mono streams, one for each camera",
    )
    parser.add_argument("--station-config", type=Path, default=DEFAULT_STATION_CONFIG)
    parser.add_argument(
        "--width",
        type=int,
        help="sensor width when the profile sets no output size (default 2560 for a profile's only stream; among "
        "several, of every stream that sets none, and a stream that sets its size keeps it); the receiver expects "
        "it and the descriptor declares it divided by the bridge shrink, or the rectified width",
    )
    parser.add_argument(
        "--height",
        type=int,
        help="sensor height when the profile sets no output size (default 1984 for a profile's only stream; "
        "among several, of every stream that sets none, and a stream that sets its size keeps it); the receiver "
        "expects it and the descriptor declares it divided by the bridge shrink, or the rectified height",
    )
    parser.add_argument(
        "--stream-role",
        action="append",
        default=[],
        metavar="STREAM=ROLE",
        help=f"the station camera role a bridged stream fills ({', '.join(ROLE_INTRINSICS)}), for a station whose "
        "cameras have no saved roles yet: it is saved where the page's Station tab shows and changes the roles "
        "(with the station in use, or with none in its Camera setup), by a start that is not refused, and "
        "every later start reads it there; a start is refused when it contradicts the saved roles, or when "
        "saving it would move a camera's lens file, which only the page does; repeatable "
        f"(default: the saved roles; a profile's only stream is {HEAD_ROLE}; with more than one stream none is "
        "guessed, and a stream without a role is published as received until the page assigns it)",
    )
    parser.add_argument(
        "--no-rectify",
        action="store_true",
        help="publish the video as received even where the station's rectification plan corrects it, as "
        "calibrating a camera's lens needs",
    )
    parser.add_argument("--fps", type=int, help="override output.fps of every stream of the profile")
    parser.add_argument(
        "--bitrate-mbps",
        type=int,
        help="override the HEVC bitrate of every stream of the profile; the streams share the link to this PC",
    )
    parser.add_argument(
        "--bridge-nvenc-preset",
        type=int,
        choices=(1, 4),
        default=4,
        help="NVENC preset for the bridge's H.264 encode: the slower, higher-quality 4 (default) or the faster 1",
    )
    parser.add_argument(
        "--bridge-scale-div",
        type=int,
        choices=(1, 2),
        default=BRIDGE_DOWNSCALE,
        help="LiveKit output size divisor (1 retains the full source resolution); a stream the bridge rectifies "
        "is published at the size its rectification plan sets, whatever this says",
    )
    parser.add_argument("--sender-port", type=int, help="override the profile's TCP video port")
    parser.add_argument(
        "--bridge-bitrate-mbps",
        type=bridge_bitrate,
        metavar="MBPS",
        help="the most the bridge's encoder may use for each LiveKit track, passed to the bridge as "
        "--bitrate-mbps (default: not passed, so the bridge's own maximum stands); the encoder follows LiveKit's "
        "target below it. Not the sender's HEVC bitrate, which --bitrate-mbps sets",
    )
    parser.add_argument(
        "--bridge-idr-period",
        type=bridge_idr_period,
        metavar="FRAMES",
        help="frames between keyframes of each LiveKit track, passed to the bridge as --idr-period (default: not "
        "passed, so the bridge's own period stands, which is a second at 30 fps and half a second at 60)",
    )
    parser.add_argument(
        "--timesync-tool",
        type=Path,
        default=TIMESYNC_TOOL,
        help="the timesync module's timesync_tool.py",
    )
    parser.add_argument(
        "--chrony-cmd-port", type=port_number, default=12301, help="command port of this PC's chronyd"
    )
    parser.add_argument(
        "--chrony-wait",
        type=float,
        default=120.0,
        help="seconds to wait for this PC to settle on the Orin's clock",
    )
    parser.add_argument(
        "--require-chrony", action="store_true", help="stop instead of starting before the clocks have settled"
    )
    parser.add_argument("--host-lan-ip", help="this PC's address toward the Orin (default: found from the route)")
    parser.add_argument(
        "--episode-writer",
        choices=EPISODE_WRITERS,
        default="egocap",
        help="the format the recorder writes each episode in",
    )
    parser.add_argument(
        "--human1m-camera-timing",
        action="store_true",
        help="with --episode-writer human1m, add each camera's timing summary to every shard",
    )
    parser.add_argument(
        "--mock",
        nargs="+",
        action=_MockOnce,
        default=[],
        metavar="DEVICE",
        help="strictly opt-in synthetic devices, in one list; everything not named stays real. pico: headset and "
        "controllers, manus: gloves, and the ids of every sender-profile camera, which come from a local mock "
        "sender (needs --bridge and --livekit-server) and exclude --orin and --detect",
    )
    parser.add_argument(
        "--mock-sender",
        type=Path,
        default=MOCK_SENDER,
        help="camera_streamer's mock_sender.py, used when --mock names the cameras (needs ffmpeg with libx265)",
    )
    parser.add_argument(
        "--glove-calibration-dir",
        type=Path,
        help="folder of the operators' glove calibration files (.mcal), given to CaptureServer and to the backend "
        f"alike (default: {GLOVE_CALIBRATION_SUBDIR}/ under the calibration directory, in a run that asks for "
        "the glove plugin with EGOCAP_CAPTURE_PLUGINS=manus; with no gloves and no folder named, neither is "
        "given one)",
    )
    parser.add_argument("--backend-port", type=port_number, default=8010)
    parser.add_argument(
        "--seconds",
        type=int,
        default=3600,
        help="how long the Orin sender runs; when it ends the whole stack stops, so a take in progress is cut off",
    )
    parser.add_argument(
        "--network-check",
        action="store_true",
        help="have CaptureServer test camera delivery before recording is allowed (starting limits, unvalidated)",
    )
    parser.add_argument("--open", action="store_true", help="open the page in a browser once it is up")
    args = parser.parse_args(argv)
    if args.human1m_camera_timing and args.episode_writer != "human1m":
        parser.error("--human1m-camera-timing needs --episode-writer human1m")
    return args


def deploy_orin(
    args: argparse.Namespace, python: str, helper: dict[str, Any], sipl: bool, detect_into: Path | None = None
) -> None:
    """Stop what an earlier run left, optionally reboot, and deploy a release (never activating a service).

    With ``detect_into`` the deploy also probes the camera routes and writes the profile for the one that
    produced frames there; with ``--skip-deploy`` the release's own detected profile is read back instead.
    """
    deploy = [python, str(args.deploy_script), args.orin]
    # nvargus-daemon returns at boot and holds the cameras, which SIPL capture needs free; a sender left
    # by an earlier run outlives its ssh session.
    subprocess.run([*deploy, "stop"], check=False, timeout=ORIN_COMMAND_TIMEOUT_S, **helper)
    if args.reboot_orin:
        # The reboot command waits for ssh itself, so it gets no short timeout.
        subprocess.run([*deploy, "reboot"], check=True, **helper)
    if sipl:
        subprocess.run([*deploy, "stop-daemon"], check=True, timeout=ORIN_COMMAND_TIMEOUT_S, **helper)
    if not args.skip_deploy:
        print("deploying the sender to", args.orin)
        detection = (
            ["--detect-camera-template", str(args.sender_config), "--detected-out", str(detect_into)]
            if detect_into
            else []
        )
        subprocess.run(
            [
                *deploy,
                "deploy",
                *(["--with-sipl"] if sipl else []),
                "--replace",
                "--name",
                args.release,
                *detection,
            ],
            check=True,
            **helper,
        )
    elif detect_into:
        shown = subprocess.run(
            [*deploy, "show-detected", "--name", args.release],
            check=True,
            capture_output=True,
            text=True,
            timeout=ORIN_COMMAND_TIMEOUT_S,
        )
        detect_into.write_text(shown.stdout)


def main(argv: Sequence[str] | None = None) -> int:
    """Bring the stack up in dependency order, print how to use it, then wait until interrupted."""
    args = parse_args(argv)
    orin_host = args.orin.rsplit("@", 1)[-1] if args.orin else None
    room, publisher = "egocap-room", "egocap-bridge"
    livekit_url = f"ws://127.0.0.1:{LIVEKIT_PORT}"
    workdir = Path(tempfile.mkdtemp(prefix="egocap-start-"))
    ipc_socket = str(workdir / "camera_receiver.sock")
    stack = Stack(workdir)
    orin_contacted = False
    status = 0
    log = RunLog(workdir / LAUNCHER_LOG)
    stop_request = StopRequest()
    # The handlers found, put back when this function returns.
    found: dict[int, Any] = {}
    try:
        # Children run in their own sessions, so a signal to this script reaches none of them; the signals that
        # mean stop take the Ctrl-C path once, so the finally below always runs the stop, and runs it whole.
        for sig in (signal.SIGINT, *STOP_SIGNALS):
            found[sig] = signal.signal(sig, stop_request)
        # From its first line on, what this launcher and its helpers print is also in a file of the run
        # directory, so its output need not be piped to be kept. Opened inside the block that closes it.
        log.open()
        print(f"launcher log: {log.path} (everything printed here is written there too)")
        helper = stack.helper_output = log.for_helper()
        stack.creating = stop_request.held
        # The tools are checked first so a missing one fails before anything is running.
        if args.orin and not args.deploy_script.is_file():
            raise StartupError(f"--orin needs the sender deploy script; {args.deploy_script} is not a file")
        if args.orin and not (args.bridge and args.livekit_server):
            raise StartupError("--orin needs --bridge and --livekit-server to carry the video to the page")
        # Real unless --mock names a device. The names are checked against the profile here, before anything is
        # deployed or started; mock video replaces the Orin, so what it cannot coexist with is refused with them.
        mock_tracking: frozenset[str] = frozenset()
        mock_cameras: tuple[str, ...] = ()
        loaded_config = None
        if args.mock:
            loaded_config = load_sender_config(args.sender_config, args.fps, args.bitrate_mbps, args.sender_port)
            mock_tracking, mock_cameras = parse_mock_devices(args.mock, sender_settings(loaded_config).stream_ids)
        if mock_cameras:
            if args.orin or args.detect:
                raise StartupError("--mock cameras replace the Orin sender; do not pass --orin or --detect")
            if not (args.bridge and args.livekit_server):
                raise StartupError("--mock cameras need --bridge and --livekit-server to carry the video")
            if not args.mock_sender.is_file():
                raise StartupError(f"--mock cameras need the mock sender; {args.mock_sender} is not a file")
        # The camera chain (sender, receiver, bridge, LiveKit) runs for the Orin or for the mock cameras.
        chain = bool(args.orin) or bool(mock_cameras)
        basis = MOCK_TIMESTAMP_BASIS if mock_cameras else TIMESTAMP_BASIS
        # The check needs the LiveKit camera chain; without it no streams file is given to CaptureServer.
        if args.network_check and not chain:
            raise StartupError("--network-check needs the camera chain: use --orin, or --mock with every camera")
        # The backend rejects a station file that lists video_sources for the whole session, so catch it here
        # instead of at the first Begin.
        check_station_cameras(args.station_config)
        sender_path = args.sender_config
        if args.detect:
            # Detection comes before the checks below because the profile it writes is the one they check.
            if not args.orin:
                raise StartupError("--detect needs --orin")
            template = load_sender_config(args.sender_config, args.fps, args.bitrate_mbps, args.sender_port)
            if template.get("capture_backend") != "sipl":
                raise StartupError("--detect needs a sender profile for the SIPL backend")
            orin_contacted = True
            sender_path = workdir / "detected-sender.yaml"
            deploy_orin(args, sys.executable, helper, True, detect_into=sender_path)
        # One loaded profile is the source for the sender, the receiver, the bridge and the descriptor.
        sender_config = loaded_config
        if sender_config is None or sender_path != args.sender_config:
            sender_config = load_sender_config(sender_path, args.fps, args.bitrate_mbps, args.sender_port)
        sender = sender_settings(sender_config)
        sizes = stream_sizes(sender, args.width, args.height, args.bridge_scale_div)
        # The bridge identifies the Orin's chrony by the reference id of its IPv4 address.
        if args.orin:
            try:
                ipaddress.IPv4Address(orin_host)
            except ValueError as error:
                raise StartupError(f"--orin needs an IPv4 address for the Orin, got {orin_host!r}") from error
        # The profile's streams are the ones the chain bridges; without the chain nothing is bridged or
        # rectified. A name the bridge cannot take is refused here, not by the bridge once everything else is up.
        names = list(sender.stream_ids)
        if chain:
            for name in names:
                bridge_stream_name(name)
        # The saved assignment lies under the backend's recordings directory, found here as the backend finds it
        # and named to it below, so both read one file whatever directory each runs in.
        settings_file = assignment_file(args.station_config, EGOCAP_ROOT)
        # Resolved once, here. The backend is started in another directory, where a relative path would name
        # another place: the page would then save a plan this launcher never reads.
        station_calibration = calibration_dir().resolve()
        # Before the roles are read or a correction is planned, and whatever is bridged: the backend this
        # start would bring up is told this directory too.
        refuse_half_done_move(station_calibration, settings_file, args.station_config)
        # Only bridged streams take a role from the saved assignment; without the chain the values are checked
        # as they always were and nothing is read or saved.
        roles, labels, seed = (
            assigned_roles(args.stream_role, names, settings_file, station_calibration)
            if chain
            else (stream_roles(args.stream_role, names), {}, None)
        )
        # The mock sender has no camera behind a stream, so no device is reported for it.
        devices = [None if mock_cameras else stream_device(sender_config, index) for index in range(len(names))]
        streams = [
            BridgedStream(name, stream_track(name), (width, height), roles.get(name), labels.get(name), device)
            for (name, width, height), device in zip(sizes, devices, strict=True)
        ]
        bridged = streams if chain else []
        report_pose_sources(station_calibration)
        # One folder for both: CaptureServer lists and loads the operators' glove calibration files, and the
        # backend saves a new calibration there and copies the files into sessions.
        glove_dir = args.glove_calibration_dir or station_calibration / GLOVE_CALIBRATION_SUBDIR
        glove_calibration = glove_dir.resolve()
        # Given only to a run with gloves, or when the folder was named: the flag also switches on
        # CaptureServer's calibration feature, which a station without gloves has no use for.
        with_gloves = args.glove_calibration_dir is not None or glove_plugin_requested(
            {**os.environ, **backend_plugins_for_mock(mock_tracking, os.environ)}
        )
        # Planned before anything is started, so a plan that cannot be built stops a stack that is not yet up.
        rectifications: dict[str, StreamRectification] = {}
        report_streams(bridged)
        if bridged and args.no_rectify:
            print("rectification is off (--no-rectify): the video is published as received")
        elif bridged:
            rectifications = plan_rectifications(bridged, station_calibration, workdir)
        write_streams_state(
            workdir / STREAMS_STATE_FILE,
            published_cameras(bridged, rectifications, args.bridge_scale_div),
            no_rectify=args.no_rectify,
            capture_backend=None if mock_cameras else sender_config["capture_backend"],
            devices={one.name: one.device for one in bridged if one.device is not None},
        )
        (workdir / "sender.yaml").write_text(yaml.safe_dump(sender_config, sort_keys=False))
        # Each camera is declared at the size the bridge publishes it at, which is the size recorded.
        declared = [
            (one.name, *published_size(one, rectifications.get(one.name), args.bridge_scale_div))
            for one in streams
        ]
        (workdir / "streams.yaml").write_text(
            streams_yaml(
                livekit_url,
                room,
                publisher,
                declared,
                sender.fps,
                basis,
                network_check=args.network_check,
                mock_names=mock_cameras,
            )
        )
        (workdir / "receiver.yaml").write_text(
            receiver_yaml(
                orin_host or "127.0.0.1",
                sender.port,
                ipc_socket,
                sizes,
                # SIPL pictures are full-range BT.709; the mock sender's are limited-range BT.601. Every
                # stream of the profile comes from the one sender, so the same holds for each.
                full_range=sender.full_range and not mock_cameras,
                color_matrix="bt709" if sender.sipl and not mock_cameras else "bt601",
            )
        )
        if mock_cameras:
            # The mock sends every stream of the profile, at the one rate they share.
            said = "stream" if len(names) == 1 else "streams"
            listed = ", ".join(repr(name) for name in names)
            print(f"mock sender: {sender.fps} fps {said} {listed}, timestamps are frame-ready time")
        else:
            report_sender(sender_path, sender, stream_bitrates(sender_config), args.release)
            if args.orin:
                stop_at = time.strftime("%H:%M:%S", time.localtime(time.time() + args.seconds))
                print(f"the Orin sender stops after {args.seconds} s (about {stop_at}), which stops this stack")
        # Without a build the backend serves no page, and announcing a URL that answers 404 would mislead.
        if not FRONTEND_INDEX.is_file():
            raise StartupError(
                f"the frontend is not built ({FRONTEND_INDEX} is missing); run `npm install && npm run build` "
                f"in {EGOCAP_ROOT / 'frontend'}"
            )
        # Before anything is deployed or started: a program an earlier run left on a port would stop this run
        # half way up.
        mock_sender_port = sender.port if mock_cameras else None
        # The backend is started in this environment, so its 3D view listens where this environment says; the
        # follower's command port is bound only when the Orin's clock is followed.
        refuse_taken_ports(
            needed_ports(
                args.backend_port,
                bool(args.livekit_server),
                mock_sender_port,
                viser_endpoint(os.environ),
                args.chrony_cmd_port if args.orin else None,
            )
        )
        if not set(MOCK_TRACKING_DEVICES) <= mock_tracking and not args.no_cloudxr:
            # Any real tracking device (the headset, or the gloves beside it) runs inside a session that attaches
            # to a CloudXR service; the launcher starts and stops none.
            report_cloudxr()
        token_file = workdir / "publisher-token.txt"
        token_file.write_text(publisher_token(LIVEKIT_DEV_KEY, LIVEKIT_DEV_SECRET, room, publisher))
        token_file.chmod(0o600)
        python = sys.executable
        pythonpath = os.pathsep.join(
            [
                *(str(EGOCAP_ROOT / sub) for sub in ("backend", "recording", "capture_server", ".")),
                # The Human-1M shard writer is imported from the repository root, not installed.
                *([str(REPO_ROOT)] if args.episode_writer == "human1m" else []),
            ]
        )

        if chain and args.receiver == default_receiver_command():
            ensure_receiver_environment(helper)
            # The default was resolved before this setup created the receiver's environment, so resolve it again.
            # An explicit --receiver or EGOCAP_RECEIVER is not the default and is never replaced.
            args.receiver = default_receiver_command()
        if args.orin:
            tool = load_timesync_tool(args.timesync_tool)
            lan_ip = args.host_lan_ip or tool.lan_address_toward(orin_host)
        # Every check of the start has passed and nothing is deployed or started yet: only now are the roles
        # this start was told saved, so a start that was refused left the saved roles as they were.
        if seed is not None:
            save_seed(settings_file, seed, station_calibration)
        # 1. The Orin sender: deploy a release (never activating a service), then run it for a bounded time.
        if args.orin:
            orin_contacted = True
            deploy = [python, str(args.deploy_script), args.orin]
            if not args.detect:
                deploy_orin(args, python, helper, sender.sipl)
            stack.start(
                "sender",
                [
                    *deploy,
                    "run",
                    "--name",
                    args.release,
                    "--config",
                    str(workdir / "sender.yaml"),
                    "--seconds",
                    str(args.seconds),
                    *(["--verbose"] if args.sender_verbose else []),
                ],
            )
        # 1b. With --mock a local mock sender stands in for the Orin, so nothing real is started.
        mock_sender = None
        if mock_cameras:
            mock_sender = stack.start("mock-sender", mock_sender_command(python, args.mock_sender, sender, sizes))
        # 2. LiveKit carries the video from the bridge to the browser and the recorder.
        if args.livekit_server:
            server = stack.start("livekit", [args.livekit_server, "--dev", "--bind", "127.0.0.1"])
            stack.wait_until(
                server, lambda: port_open("127.0.0.1", LIVEKIT_PORT), f"listening on {LIVEKIT_PORT}", 30
            )
        # 3. CaptureServer announces the streams and serves tracking.
        capture = stack.start(
            "capture-server",
            [
                python,
                "-m",
                "capture_server",
                *(["--mock", *sorted(mock_tracking)] if mock_tracking else []),
                # The descriptor advertises a LiveKit stream, so it is given only when something publishes one.
                *(["--livekit-streams", str(workdir / "streams.yaml")] if chain else []),
                *(["--manus-calibration-dir", str(glove_calibration)] if with_gloves else []),
            ],
            # The credentials let the delivery check join the LiveKit room as a subscriber.
            env={
                "PYTHONPATH": pythonpath,
                "LIVEKIT_API_KEY": LIVEKIT_DEV_KEY,
                "LIVEKIT_API_SECRET": LIVEKIT_DEV_SECRET,
            },
            cwd=EGOCAP_ROOT,
        )
        stack.wait_until(
            capture,
            lambda: port_open("127.0.0.1", CAPTURE_SERVER_PORT),
            f"listening on {CAPTURE_SERVER_PORT}",
            60,
        )
        # 4. The backend serves the page and runs the recorder.
        backend = stack.start(
            "backend",
            [
                python,
                "-m",
                "uvicorn",
                "egocap_web.app:app",
                "--app-dir",
                "backend",
                "--port",
                str(args.backend_port),
            ],
            env={
                "PYTHONPATH": pythonpath,
                # The calibration directory this launcher planned from, the file the camera roles this start
                # read are saved in, and the station file.
                **station_environment(station_calibration, settings_file, args.station_config),
                EPISODE_WRITER_ENV: args.episode_writer,
                # Set either way: a value inherited from the operator's shell must not decide the run.
                CAMERA_TIMING_ENV: "1" if args.human1m_camera_timing else "0",
                # What each bridged camera is published as in this run, rectification included.
                STREAMS_STATE_ENV: str(workdir / STREAMS_STATE_FILE),
                # The folder CaptureServer was given above, by its whole path.
                **({GLOVE_CALIBRATION_DIR_ENV: str(glove_calibration)} if with_gloves else {}),
                **backend_plugins_for_mock(mock_tracking, os.environ),
                "LIVEKIT_API_KEY": LIVEKIT_DEV_KEY,
                "LIVEKIT_API_SECRET": LIVEKIT_DEV_SECRET,
            },
            cwd=EGOCAP_ROOT,
            grace_s=BACKEND_GRACE_S,
            leader_only=True,
        )
        stack.wait_until(
            backend, lambda: port_open("127.0.0.1", args.backend_port), f"listening on {args.backend_port}", 60
        )
        # 5. The receiver decodes the sender's streams; the bridge republishes each into the LiveKit room.
        if chain:
            if mock_sender is not None:
                # Building the mock's test streams with ffmpeg can take a while on the first run.
                stack.wait_until(
                    mock_sender, lambda: port_open("127.0.0.1", sender.port), f"listening on {sender.port}", 300
                )
            receiver = stack.start(
                "receiver", [*shlex.split(args.receiver), "--config", str(workdir / "receiver.yaml")]
            )
            stack.wait_until(receiver, lambda: Path(ipc_socket).exists(), "IPC socket ready", 60)
            stack.start(
                "bridge",
                [
                    args.bridge,
                    "--livekit-url",
                    livekit_url,
                    "--livekit-token-file",
                    str(token_file),
                    "--socket",
                    ipc_socket,
                    *(
                        flag
                        for one in bridged
                        for flag in bridge_stream_arguments(
                            one, rectifications.get(one.name), args.bridge_scale_div
                        )
                    ),
                    "--fps",
                    str(sender.fps),
                    *bridge_encoder_arguments(args.bridge_bitrate_mbps, args.bridge_idr_period),
                    "--nvenc-preset",
                    str(args.bridge_nvenc_preset),
                    *bridge_timing_arguments(
                        bool(mock_cameras),
                        orin_host,
                        tool.reference_id_for(orin_host) if args.orin else None,
                        args.chrony_cmd_port,
                    ),
                ],
            )
        # The sender and the bridge are not waited on, so one that has exited by now is said here, in place of
        # an announcement that the page is up.
        raise_if_a_child_exited(stack)
        url = f"http://127.0.0.1:{args.backend_port}/"
        token = control_token(backend.log)
        print(f"\nEgo Capture is up at {url}\nrecording control token: {token}\nlogs: {workdir}")
        if args.mock:
            # Everything the page shows and records from the named devices is synthetic.
            print(f"--mock: {', '.join(args.mock)} (synthetic).")
        print("Ctrl-C stops everything.")
        if args.open:
            webbrowser.open(url)
        if args.orin:
            # The page address is already printed and the browser open, so a slow or failed step never holds the
            # preview. Each step has a timeout; a failure only degrades capture times (the bridge refuses
            # unqualified times, so a take cannot start until time sync is up). A child that dies meanwhile is
            # noticed between steps.
            print("setting up time sync; capture times are unavailable until it finishes", flush=True)
            settled = False
            try:
                provisioned = (
                    subprocess.run(
                        [python, str(args.timesync_tool), "ensure-local"],
                        check=False,
                        timeout=ENSURE_LOCAL_TIMEOUT_S,
                        **helper,
                    ).returncode
                    == 0
                )
            except (OSError, subprocess.TimeoutExpired):
                provisioned = False
            raise_if_a_child_exited(stack)
            if provisioned:
                # An unprivileged chronyd on this PC measures the Orin's clock and never adjusts this PC's. Nothing
                # has to reach this PC from the Orin, so a firewall here does not matter.
                stack.start(
                    "timesync-follower",
                    [
                        python,
                        str(args.timesync_tool),
                        "follow",
                        "--server",
                        orin_host,
                        "--cmd-port",
                        str(args.chrony_cmd_port),
                        "--workdir",
                        str(workdir / "chrony"),
                    ],
                    # Without --require-chrony a failed follower leaves the preview up and the bridge refusing
                    # capture times, which is what an unavailable clock measurement means.
                    optional=not args.require_chrony,
                )
                print("configuring the Orin's chrony to serve its clock to", lan_ip, flush=True)
                try:
                    configured = (
                        subprocess.run(
                            [
                                python,
                                str(args.timesync_tool),
                                "configure-remote",
                                args.orin,
                                "--host-lan-ip",
                                lan_ip,
                            ],
                            check=False,
                            timeout=90,
                            **helper,
                        ).returncode
                        == 0
                    )
                except subprocess.TimeoutExpired:
                    configured = False
                raise_if_a_child_exited(stack)
                settled = (
                    configured
                    and run_supervised(
                        stack,
                        [
                            python,
                            str(args.timesync_tool),
                            "status",
                            "--remote",
                            orin_host,
                            "--cmd-port",
                            str(args.chrony_cmd_port),
                            "--wait",
                            str(args.chrony_wait),
                        ],
                    )
                    == 0
                )
            if not settled:
                message = "the clocks have not settled, so the bridge refuses capture times until they do"
                if args.require_chrony:
                    raise StartupError(message)
                print("WARNING:", message)
            else:
                print("time sync: settled", flush=True)
        # Stay up until a child dies or the operator interrupts.
        dead = watch(stack)
        # The sender runs for --seconds and then exits cleanly: that is the requested end, not a failure.
        if dead.name != "sender" or dead.process.returncode != 0:
            raise StartupError(f"{dead.name} exited with {dead.process.returncode}; see {dead.log}")
        print(f"the Orin sender finished its {args.seconds} s run; stopping the stack")
    except KeyboardInterrupt:
        # Ctrl-C, SIGTERM or SIGHUP: the stop that was asked for, carried out below.
        pass
    except (StartupError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        status = 1
    except Exception:
        # An error nobody expected ends the launcher with its traceback, which the interpreter prints once
        # this function has let it go and the log is closed. It is written there now, beside the run it ended.
        log.keep(traceback.format_exc())
        raise
    finally:
        # First of all: from here the stop's own handlers answer a signal, and none asks for the stop again.
        stop_request.begun()
        stop_sender = [sys.executable, str(args.deploy_script), args.orin, "stop"] if orin_contacted else None
        left = shut_down(stack, stop_sender)
        # A remap table is tens of megabytes and nothing reads it once the bridge has stopped. The logs stay.
        for table in workdir.glob(f"*{REMAP_TABLE_SUFFIX}"):
            with contextlib.suppress(OSError):
                table.unlink()
        log.close()
        # Given back last, so that nothing pressed after the stop ends this function before it has returned.
        for sig, handler in found.items():
            if handler is not None:
                signal.signal(sig, handler)
    # A run that left something running did not end well, however it was asked to end.
    return 1 if left else status


if __name__ == "__main__":
    leave(main())
