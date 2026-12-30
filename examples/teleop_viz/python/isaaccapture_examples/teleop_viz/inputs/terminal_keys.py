# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keys typed into the terminal the viewer runs in, as a ``KeyEventSource``.

Keys count only while that terminal is focused; no window or privilege is
needed and it works over SSH. A terminal with the kitty keyboard protocol
(kitty, WezTerm, foot, Ghostty, recent Alacritty) reports releases. Elsewhere
(GNOME Terminal, xterm, tmux) a key counts as held until its auto-repeat
stops: a tap is a short nudge, and a held key pauses once, for the repeat delay.
"""

import contextlib
import os
import re
import select
import sys
import termios
import time
import tty
from types import SimpleNamespace
from typing import Protocol

from isaaccapture.retargeting_engine.deviceio_source_nodes import (
    KeyEventSource,
    KeyListeners,
)

# kitty keyboard protocol flags: disambiguate (1) | report event types (2) |
# all keys as escapes (8).
_KITTY_FLAGS = 1 | 2 | 8
# CSI [key[:alternates]] [; modifiers[:event]] [; text] final: kitty "u" keys,
# kitty arrows ("CSI 1;1:3A") and legacy arrows ("CSI A").
_KITTY_KEY = re.compile(
    rb"\x1b\[(\d*)(?::\d*)*(?:;(\d+)(?::(\d+))?)?(?:;[\d:]*)?([uABCDEFHPQS~])"
)
# Any complete CSI sequence, to skip the ones _KITTY_KEY does not handle, such
# as a late reply to a terminal query.
_CSI_SEQUENCE = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
_LEGACY_ARROWS = {
    b"A": "ArrowUp",
    b"B": "ArrowDown",
    b"C": "ArrowRight",
    b"D": "ArrowLeft",
}
_KITTY_FUNCTIONAL = {
    27: "Escape",
    13: "Enter",
    9: "Tab",
    127: "Backspace",
    32: "Space",
    57441: "ShiftLeft",
    57447: "ShiftRight",
    57442: "ControlLeft",
    57448: "ControlRight",
    57443: "AltLeft",
    57449: "AltRight",
    **{57399 + digit: f"Numpad{digit}" for digit in range(10)},
}
_CTRL_MODIFIER = 4  # kitty reports modifiers as 1 + bitmask
# How long a lone ESC waits for the rest of a sequence before it is the Escape
# key, on a terminal without the kitty protocol.
_ESCAPE_TIMEOUT_S = 0.1
# How long a keystroke holds its key on such a terminal: longer than the gap
# between two auto-repeats, short enough that a release is not felt.
_LEGACY_HOLD_S = 0.15


def _code_for_char(char: str) -> str | None:
    if "a" <= char.lower() <= "z":
        return f"Key{char.upper()}"
    if "0" <= char <= "9":
        return f"Digit{char}"
    return {" ": "Space", "\r": "Enter", "\n": "Enter", "\t": "Tab"}.get(char)


class PolledKeySource(KeyEventSource, Protocol):
    """A key surface that is opened as a context manager and read by polling."""

    def __enter__(self) -> "PolledKeySource": ...

    def __exit__(self, *exc_info: object) -> None: ...

    def poll(self) -> None: ...


class TerminalKeySource:
    """``KeyEventSource`` over a terminal: a context manager that is polled.

    Reads keys from ``fd`` (stdin by default). Its queries go to ``out_fd``, by
    default the terminal device behind ``fd`` and never stdout, which carries
    the viewer's status line.
    """

    def __init__(self, fd: int | None = None, out_fd: int | None = None) -> None:
        self._fd = sys.stdin.fileno() if fd is None else fd
        self._out_fd = out_fd
        self._owned_out_fd: int | None = None
        self._listeners = KeyListeners()
        self._saved_attrs = None
        self._buffer = b""
        self._lone_escape_since: float | None = None
        self._release_at: dict[str, float] = {}  # legacy keys held, and until when
        self.kitty = False

    def add_key_listener(self, on_key, on_focus_lost):
        return self._listeners.add(on_key, on_focus_lost)

    def capture_keyboard(self):
        # A terminal has no key bindings of its own to yield.
        return SimpleNamespace(close=lambda: None)

    def __enter__(self) -> "TerminalKeySource":
        self._saved_attrs = termios.tcgetattr(self._fd)
        if self._out_fd is None:
            self._owned_out_fd = self._out_fd = os.open(
                os.ttyname(self._fd), os.O_WRONLY | os.O_NOCTTY
            )
        try:
            tty.setcbreak(self._fd)
            self._write(b"\x1b[?1004h")  # focus in/out reports
            # Ask for kitty protocol support; the primary device attributes
            # reply ends the probe.
            self._write(b"\x1b[?u\x1b[c")
            reply = self._read_until(b"c", timeout_s=0.5)
            self.kitty = re.search(rb"\x1b\[\?\d+u", reply) is not None
            if self.kitty:
                self._write(b"\x1b[>%du" % _KITTY_FLAGS)
        except BaseException:
            # __exit__ never runs when __enter__ raises. Settings first, in
            # case the failure was writing to the terminal.
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_attrs)
            self._reset([b"\x1b[?1004l"])
            raise
        return self

    def __exit__(self, *exc_info: object) -> None:
        # The input mode is restored whatever fails first.
        try:
            self._focus_lost()
        finally:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved_attrs)
            self._reset([*([b"\x1b[<u"] if self.kitty else []), b"\x1b[?1004l"])

    def poll(self) -> None:
        """Read pending input and report its key events.

        Ctrl+C raises KeyboardInterrupt: as SIGINT on a legacy terminal (cbreak
        keeps signals on), and from here under the kitty protocol, which
        reports it as a key.
        """
        while select.select([self._fd], [], [], 0)[0]:
            chunk = os.read(self._fd, 1024)
            if not chunk:
                break
            self._buffer += chunk
        if self._buffer != b"\x1b":
            self._lone_escape_since = None
        elif self._lone_escape_since is None:
            self._lone_escape_since = time.monotonic()
        elif (
            not self.kitty
            and time.monotonic() - self._lone_escape_since >= _ESCAPE_TIMEOUT_S
        ):
            # A legacy terminal sends the Escape key as a lone ESC. The kitty
            # protocol sends it as a sequence, so there a lone ESC is a prefix.
            self._buffer = b""
            self._lone_escape_since = None
            self._legacy_key("Escape")
        self._parse()
        now = time.monotonic()
        for code in [code for code, at in self._release_at.items() if at <= now]:
            del self._release_at[code]
            self._listeners.key(code, False)

    def _legacy_key(self, code: str) -> None:
        """A keystroke with no release to come: held from the first of a run."""
        if code not in self._release_at:
            self._listeners.key(code, True)
        self._release_at[code] = time.monotonic() + _LEGACY_HOLD_S

    def _focus_lost(self) -> None:
        self._release_at.clear()
        self._listeners.focus_lost()

    def _parse(self) -> None:
        buf = self._buffer
        while buf:
            if buf == b"\x1b":
                break  # a sequence split across reads, or the Escape key
            if buf.startswith(b"\x1b[I"):  # focus in
                buf = buf[3:]
                continue
            if buf.startswith(b"\x1b[O"):  # focus out
                self._focus_lost()
                buf = buf[3:]
                continue
            if buf.startswith(b"\x1b["):
                match = _KITTY_KEY.match(buf)
                if match is None:
                    other = _CSI_SEQUENCE.match(buf)
                    if other is not None:
                        buf = buf[other.end() :]
                        continue
                    if len(buf) < 32:
                        break  # incomplete; wait for more bytes
                    buf = buf[1:]
                    continue
                self._on_escape(match)
                buf = buf[match.end() :]
                continue
            char, buf = buf[:1].decode("utf-8", "replace"), buf[1:]
            code = _code_for_char(char)
            if code is not None:  # only a legacy terminal sends plain characters
                self._legacy_key(code)
        self._buffer = buf

    def _on_escape(self, match: re.Match) -> None:
        number, mods, event, final = match.groups()
        pressed = event != b"3"  # 1 press, 2 repeat, 3 release
        if final in _LEGACY_ARROWS:
            code = _LEGACY_ARROWS[final]
        elif final == b"u" and number:
            key = int(number)
            if key == ord("c") and mods and (int(mods) - 1) & _CTRL_MODIFIER:
                raise KeyboardInterrupt
            code = _KITTY_FUNCTIONAL.get(key) or (
                _code_for_char(chr(key)) if key < 128 else None
            )
        else:
            code = None
        if code is None:
            return
        if self.kitty:
            self._listeners.key(code, pressed)
        else:
            self._legacy_key(code)

    def _write(self, data: bytes) -> None:
        os.write(self._out_fd, data)

    def _reset(self, sequences: list[bytes]) -> None:
        """Best effort: a closed terminal must not replace an exception in flight."""
        for sequence in sequences:
            with contextlib.suppress(OSError):
                self._write(sequence)
        if self._owned_out_fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._owned_out_fd)
            self._owned_out_fd = self._out_fd = None

    def _read_until(self, terminator: bytes, timeout_s: float) -> bytes:
        data = b""
        deadline = time.monotonic() + timeout_s
        while (remaining := deadline - time.monotonic()) > 0:
            readable, _, _ = select.select([self._fd], [], [], remaining)
            if readable:
                data += os.read(self._fd, 256)
                if re.search(rb"\x1b\[\?[\d;]*" + terminator, data):
                    break
        return data
