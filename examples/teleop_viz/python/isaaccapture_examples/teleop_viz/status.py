# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The status line: what the run is doing, for a person or for a script."""

import json
from typing import Any, TextIO


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "Y" if value else "-"
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, dict):
        return "/".join(_text(item) for item in value.values())
    return str(value)


class StatusLine:
    """Writes ``start``, ``frame`` and ``exit`` events, one per line.

    ``json`` writes each event as a JSON object. ``text`` writes the same fields
    as ``key=value`` pairs, with the view's fields inlined in a frame line.
    """

    def __init__(self, fmt: str, stream: TextIO, every: int) -> None:
        self._json = fmt == "json"
        self._stream = stream
        self._every = every

    def start(
        self,
        *,
        view: str,
        input: str | None,
        mode: str,
        headset: bool,
        viser_port: int,
    ) -> None:
        fields = {
            "view": view,
            "input": input,
            "mode": mode,
            "headset": headset,
            "viser_port": viser_port,
        }
        self._write("start", fields, fields)

    def frame(self, frame: int, elapsed_s: float, view_status: dict[str, Any]) -> None:
        """Report the first frame, then every ``every``-th."""
        if frame != 1 and frame % self._every != 0:
            return
        fields = {"frame": frame, "elapsed_s": round(elapsed_s, 3)}
        self._write("frame", {**fields, "view": view_status}, {**fields, **view_status})

    def exit(self, frames: int, reason: str) -> None:
        fields = {"frames": frames, "reason": reason}
        self._write("exit", fields, fields)

    def _write(self, event: str, fields: dict[str, Any], text: dict[str, Any]) -> None:
        if self._json:
            line = json.dumps({"event": event, **fields})
        else:
            pairs = " ".join(f"{key}={_text(value)}" for key, value in text.items())
            line = f"[teleop_viz] {event} {pairs}"
        print(line, file=self._stream, flush=True)
