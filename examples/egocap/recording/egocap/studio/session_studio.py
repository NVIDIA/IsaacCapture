# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The studio a recorded session is labelled with, read from the session's own metadata.

A session may lie in a folder named after a studio (``<output>/<Studio>/<timestamp>``), and a correction of
its label never moves it. A reader therefore takes the studio from the session itself wherever the session
states one, and from the folder's name only for a session that states none. Every reader of a session's
studio goes through :func:`session_studio`, so a corrected label is what each of them shows.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


def _named(value: Any) -> str | None:
    """A studio label when ``value`` is one: non-empty text. Anything else is no label."""
    return value if isinstance(value, str) and value.strip() else None


def _root_attributes(session_dir: Path) -> Mapping[str, Any]:
    """The attributes of a session's root group; empty when it has none or it cannot be read."""
    try:
        attributes = json.loads((session_dir / "zarr.json").read_text()).get("attributes")
    except (OSError, ValueError, AttributeError):
        return {}
    return attributes if isinstance(attributes, dict) else {}


def _config_studio(session_dir: Path) -> str | None:
    """``meta.studio`` of a session's ``config.yaml``, or None when the file or the field is not there."""
    try:
        config = yaml.safe_load((session_dir / "config.yaml").read_text())
    except (OSError, UnicodeError, yaml.YAMLError):
        return None
    meta = config.get("meta") if isinstance(config, dict) else None
    return _named(meta.get("studio")) if isinstance(meta, dict) else None


def session_studio(
    session_dir: Path, *, fallback: str | None = None, attributes: Mapping[str, Any] | None = None
) -> str | None:
    """The studio of the session (or routed group) at ``session_dir``.

    Its root group's ``studio`` attribute, else ``meta.studio`` of its ``config.yaml``, else ``fallback``:
    what the caller knows the session by when the session itself says nothing, such as the name of the
    studio folder it lies in. ``attributes`` are the root group's, for a caller that has read them already.
    """
    root = _root_attributes(session_dir) if attributes is None else attributes
    return _named(root.get("studio")) or _config_studio(session_dir) or _named(fallback)
