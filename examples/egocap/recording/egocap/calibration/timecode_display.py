# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The page that shows the time code, and the small server that hands it out with this machine's clock.

The recorder stamps frames on this machine's monotonic clock, which every process of the machine reads alike.
The page cannot read that clock, so it asks the server for it over and over, takes the answer of the fastest
round trip as the difference between that clock and its own timer, and draws the code for the time each of
its animation frames begins. While no round trip was fast enough to place the clock, the browser's timer is
too coarse to time a round trip, or the refresh period is not yet known, the page shows no code: a camera then
reads nothing, never a wrong time.

The page draws from the layout ``timecode.layout()`` states, which the server writes into it.
"""

from __future__ import annotations

import json
import logging
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import timecode

__all__ = [
    "CLOCK_ASK_MS",
    "CLOCK_DEADLINE_MS",
    "CLOCK_PATH",
    "MAX_CLOCK_AGE_MS",
    "MAX_ROUND_TRIP_MS",
    "MAX_TIMER_STEP_MS",
    "page",
    "serve",
]

logger = logging.getLogger("isaaccapture.egocap.timecode_display")

#: Where the page asks for the clock, beside itself.
CLOCK_PATH = "/clock"
#: The slowest round trip to the clock the page builds on, in milliseconds. The clock is known to within half
#: a round trip; four milliseconds keep that within two, and a browser on the station computer itself takes
#: about one.
MAX_ROUND_TRIP_MS = 4.0
#: The coarsest step of the browser's timer the page builds on, in milliseconds. A timer that moves a
#: millisecond at a time reads a round trip up to a step shorter than it took, so the limit above would pass
#: trips it should refuse; half a millisecond keeps that error under the one the limit already allows.
MAX_TIMER_STEP_MS = 0.5
#: How often the page asks for the clock, how long it waits for one answer, and how old an answer it still
#: builds on, in milliseconds. An answer slower than the round-trip limit is of no use, so a second is ample
#: before a stalled request is given up and asking goes on. Five seconds is ten askings: a page that got no
#: answer in that long no longer knows the clock, and shows no code.
CLOCK_ASK_MS = 500
CLOCK_DEADLINE_MS = 1000
MAX_CLOCK_AGE_MS = 5000

#: The marks round the part of the page's script that turns a time into cells, which is checked against
#: ``timecode.cells`` on its own.
ENCODING_BEGIN = "// encoding:begin"
ENCODING_END = "// encoding:end"
#: The marks round the part that tells how fine the browser's timer is, checked on its own as well.
TIMER_BEGIN = "// timer:begin"
TIMER_END = "// timer:end"
#: The marks round the part that asks for the clock and picks the answer to build on, checked on its own too.
CLOCK_BEGIN = "// clock:begin"
CLOCK_END = "// clock:end"
#: What the page is sent with so that a browser gives it its finer timer: a page isolated from other origins.
#: The page loads nothing from elsewhere, so the isolation costs it nothing.
_ISOLATION_HEADERS = (
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Embedder-Policy", "require-corp"),
)

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Time code</title>
<style>
  html, body { margin: 0; height: 100%; background: #fff; overflow: hidden; }
  canvas { display: block; }
  #note { position: fixed; left: 0; right: 0; bottom: 0; height: 24px; line-height: 24px; text-align: center;
          font: 13px sans-serif; color: #666; background: #fff; }
</style>
</head>
<body>
<canvas id="code"></canvas>
<div id="note"></div>
<script>
"use strict";
const LAYOUT = __LAYOUT__;
const MAX_ROUND_TRIP_MS = __MAX_ROUND_TRIP_MS__;
const MAX_TIMER_STEP_MS = __MAX_TIMER_STEP_MS__;
const CLOCK_ASK_MS = __CLOCK_ASK_MS__;
const CLOCK_DEADLINE_MS = __CLOCK_DEADLINE_MS__;
const MAX_CLOCK_AGE_MS = __MAX_CLOCK_AGE_MS__;
// encoding:begin
function checksum(bytes) {
  let crc = LAYOUT.crc_start;
  for (const byte of bytes) {
    crc ^= byte;
    for (let i = 0; i < 8; i++) {
      crc = (crc & 0x80) ? ((crc << 1) ^ LAYOUT.crc_poly) & 0xff : (crc << 1) & 0xff;
    }
  }
  return crc;
}
// The grid inside the frame, row by row, 1 where a cell is white: a fixed row, the statement, the statement
// inverted, a fixed row.
function cellsFor(tick, refresh) {
  const bytes = [(tick >>> 16) & 0xff, (tick >>> 8) & 0xff, tick & 0xff, refresh & 0xff];
  bytes.push(checksum(bytes));
  const bits = [];
  for (const byte of bytes) {
    for (let i = 7; i >= 0; i--) bits.push((byte >> i) & 1);
  }
  const rows = [LAYOUT.head_row.slice()];
  for (let r = 0; r < LAYOUT.copy_rows; r++) rows.push(bits.slice(r * LAYOUT.columns, (r + 1) * LAYOUT.columns));
  for (let r = 0; r < LAYOUT.copy_rows; r++) rows.push(rows[1 + r].map((bit) => 1 - bit));
  rows.push(LAYOUT.foot_row.slice());
  return rows;
}
// encoding:end
// timer:begin
// The smallest step a timer takes, in milliseconds, from asking it over and over; Infinity when it took none.
// The smallest of several is taken, since a pause between two askings looks like a large step.
function timerStepMs(timer) {
  let smallest = Infinity, last = timer.now(), steps = 0;
  for (let i = 0; i < 200000 && steps < 16; i++) {
    const now = timer.now();
    if (now !== last) {
      smallest = Math.min(smallest, now - last);
      steps++;
      last = now;
    }
  }
  return smallest;
}
// timer:end
// A round trip timed with a coarse timer reads shorter than it was, so nothing is built on one.
const TIMER_STEP_MS = timerStepMs(performance);
const timerFine = TIMER_STEP_MS <= MAX_TIMER_STEP_MS;

const canvas = document.getElementById("code");
const note = document.getElementById("note");
const context = canvas.getContext("2d");
// The lengths of the last animation frames, whose median is the display's refresh period.
let frameLengths = [];
let lastFrame = null;

// clock:begin
// The round trips to the station's clock, newest last: each the trip's length and the clock less this
// page's timer at its middle.
let exchanges = [];

async function askClock() {
  // A request that never answers is given up, so that the next one is sent.
  const deadline = new AbortController();
  const givenUp = setTimeout(() => deadline.abort(), CLOCK_DEADLINE_MS);
  try {
    const sent = performance.now();
    const reply = await fetch("clock", { cache: "no-store", signal: deadline.signal });
    const body = await reply.json();
    const back = performance.now();
    exchanges.push({ trip: back - sent, offset: body.monotonic_ns / 1e6 - (sent + back) / 2, at: back });
  } catch (error) {
    // A server that is gone or stalled leaves the exchanges to age, and the code then goes off the screen.
  } finally {
    clearTimeout(givenUp);
  }
  exchanges = exchanges.slice(-8);
  setTimeout(askClock, CLOCK_ASK_MS);
}

// The fastest round trip that is still young enough to build on at `now`, when it was fast enough. Age is
// asked here, at every picture drawn, and not when an answer arrives: while a request hangs none does.
function clock(now) {
  let best = null;
  for (const exchange of exchanges) {
    if (now - exchange.at >= MAX_CLOCK_AGE_MS) continue;
    if (best === null || exchange.trip < best.trip) best = exchange;
  }
  return best !== null && best.trip <= MAX_ROUND_TRIP_MS ? best : null;
}
// clock:end

function refreshMs() {
  if (frameLengths.length < 30) return null;
  const sorted = frameLengths.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function draw(started) {
  if (lastFrame !== null) {
    frameLengths.push(started - lastFrame);
    if (frameLengths.length > 120) frameLengths.shift();
  }
  lastFrame = started;
  const width = window.innerWidth, height = window.innerHeight - 24;
  const scale = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
  }
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  const known = clock(performance.now());
  const period = refreshMs();
  const refresh = period === null ? 0 : Math.round(period / LAYOUT.refresh_unit_ms);
  const statable = refresh > 0 && refresh < (1 << LAYOUT.refresh_bits);
  if (!timerFine || known === null || !statable) {
    if (!timerFine) {
      note.textContent = "No time code: this browser's timer is too coarse to place the station's clock."
        + " Open the page in a browser whose timer is finer than " + MAX_TIMER_STEP_MS + " ms.";
    } else if (known === null) {
      note.textContent = "No time code: this page cannot place the station's clock closely enough."
        + " Open it on the station computer.";
    } else {
      note.textContent = "No time code yet: measuring the display's refresh rate.";
    }
    requestAnimationFrame(draw);
    return;
  }
  const border = LAYOUT.frame_cells + LAYOUT.margin_cells;
  const rows = 2 * LAYOUT.copy_rows + 2;
  const across = LAYOUT.columns + 2 * border, down = rows + 2 * border;
  const cell = Math.floor(Math.min(canvas.width / across, canvas.height / down));
  const left = Math.floor((canvas.width - cell * across) / 2);
  const top = Math.floor((canvas.height - cell * down) / 2);
  const tick = Math.floor((started + known.offset) / LAYOUT.tick_ms) % Math.pow(2, LAYOUT.time_bits);
  context.fillStyle = "#000";
  context.fillRect(left + LAYOUT.margin_cells * cell, top + LAYOUT.margin_cells * cell,
    (LAYOUT.columns + 2 * LAYOUT.frame_cells) * cell, (rows + 2 * LAYOUT.frame_cells) * cell);
  context.fillStyle = "#fff";
  const grid = cellsFor(tick, refresh);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < LAYOUT.columns; c++) {
      if (grid[r][c]) context.fillRect(left + (border + c) * cell, top + (border + r) * cell, cell, cell);
    }
  }
  note.textContent = (1000 / period).toFixed(0) + " Hz display, station clock within "
    + (known.trip / 2).toFixed(1) + " ms. Press F for full screen.";
  requestAnimationFrame(draw);
}

document.addEventListener("keydown", (event) => {
  if (event.key === "f" || event.key === "F") document.documentElement.requestFullscreen();
});
askClock();
requestAnimationFrame(draw);
</script>
</body>
</html>
"""


def page() -> str:
    """The page's HTML, with the code's layout and the clock's limit written into its script."""
    written = {"__LAYOUT__": timecode.layout(), "__MAX_ROUND_TRIP_MS__": MAX_ROUND_TRIP_MS}
    written["__MAX_TIMER_STEP_MS__"] = MAX_TIMER_STEP_MS
    written.update(
        __CLOCK_ASK_MS__=CLOCK_ASK_MS,
        __CLOCK_DEADLINE_MS__=CLOCK_DEADLINE_MS,
        __MAX_CLOCK_AGE_MS__=MAX_CLOCK_AGE_MS,
    )
    html = _PAGE
    for mark, value in written.items():
        html = html.replace(mark, json.dumps(value))
    return html


class _Handler(BaseHTTPRequestHandler):
    """Answers the page and the clock, and nothing else."""

    def _send(self, status: HTTPStatus, kind: str, body: bytes) -> None:
        """One whole reply that no browser or proxy keeps: a kept clock would be an old time."""
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for name, value in _ISOLATION_HEADERS:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - the name the standard library calls
        """The page at the root, this machine's monotonic clock beside it."""
        path = self.path.split("?", 1)[0]
        if path == CLOCK_PATH:
            # Read as late as possible: what follows is the reply's way out, which the page's round trip covers.
            body = json.dumps({"monotonic_ns": time.monotonic_ns()}).encode("ascii")
            self._send(HTTPStatus.OK, "application/json", body)
        elif path == "/":
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", page().encode("utf-8"))
        else:
            self._send(HTTPStatus.NOT_FOUND, "text/plain; charset=utf-8", b"not found")

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - the base class's name
        """Requests go to the log at debug: the clock is asked for twice a second."""
        logger.debug(format, *args)


def serve(host: str, port: int) -> ThreadingHTTPServer:
    """A server for the page at ``host`` and ``port`` (zero for any free port), bound and not yet serving:
    the caller runs ``serve_forever`` and closes it."""
    return ThreadingHTTPServer((host, port), _Handler)
