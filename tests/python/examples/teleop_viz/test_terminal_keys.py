# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TerminalKeySource against a pseudo-terminal."""

import contextlib
import os
import pty
import select
import termios
import threading
import tty

import pytest

from isaaccapture_examples.teleop_viz.inputs import terminal_keys
from isaaccapture_examples.teleop_viz.inputs.terminal_keys import TerminalKeySource

# Kitty protocol flags, then the primary device attributes.
KITTY_REPLY = b"\x1b[?1u\x1b[?62c"


@pytest.fixture
def terminal():
    """A pseudo-terminal: (master, slave) and the slave's original attributes."""
    master, slave = pty.openpty()
    before = termios.tcgetattr(slave)
    yield master, slave, before
    for fd in (master, slave):
        with contextlib.suppress(OSError):
            os.close(fd)


@contextlib.contextmanager
def answering_probe(master, seen: bytearray):
    """Answer the kitty probe as a kitty-protocol terminal, once the query arrives.

    Answering ahead of time would race the cbreak switch, which flushes pending input.
    """

    def answer():
        while b"\x1b[c" not in seen:
            if not select.select([master], [], [], 5.0)[0]:
                return
            seen.extend(os.read(master, 1024))
        os.write(master, KITTY_REPLY)

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    try:
        yield
    finally:
        thread.join(timeout=5.0)


def recording(source) -> list:
    events = []
    source.add_key_listener(
        lambda code, pressed: events.append((code, pressed)),
        lambda: events.append("focus lost"),
    )
    return events


def feed(source, master, *parts: bytes) -> None:
    """Deliver ``parts`` one read at a time."""
    for part in parts:
        os.write(master, part)
        source.poll()


def test_queries_go_to_the_terminal_and_never_to_stdout(terminal, capfd):
    master, slave, before = terminal
    written = bytearray()

    with answering_probe(master, written), TerminalKeySource(fd=slave) as source:
        assert source.kitty
        assert termios.tcgetattr(slave) != before

    assert termios.tcgetattr(slave) == before
    assert b"\x1b[?u" in written, "the kitty probe reached the terminal"
    assert capfd.readouterr().out == ""


def test_kitty_terminal_reports_press_and_release(terminal):
    master, slave, _ = terminal
    with (
        answering_probe(master, bytearray()),
        TerminalKeySource(fd=slave) as source,
    ):
        events = recording(source)
        feed(source, master, b"\x1b[119;1:1u", b"\x1b[119;1:3u", b"\x1b[9;1:1u")

    # Leaving the terminal releases whatever is still held.
    assert events == [("KeyW", True), ("KeyW", False), ("Tab", True), "focus lost"]


def test_sequence_split_across_reads_is_one_key(terminal):
    master, slave, _ = terminal
    with (
        answering_probe(master, bytearray()),
        TerminalKeySource(fd=slave) as source,
    ):
        events = recording(source)
        feed(source, master, b"\x1b[119", b";1:1u")
        assert events == [("KeyW", True)]


@pytest.fixture
def legacy(terminal, monkeypatch):
    """A source on a terminal with no kitty protocol: (source, master, events, clock)."""
    master, slave, _ = terminal
    clock = [0.0]
    monkeypatch.setattr(terminal_keys.time, "monotonic", lambda: clock[0])
    tty.setcbreak(slave)
    source = TerminalKeySource(fd=slave, out_fd=slave)
    return source, master, recording(source), clock


def test_legacy_keystroke_holds_its_key_for_a_moment(legacy):
    source, master, events, clock = legacy

    feed(source, master, b"w")
    assert events == [("KeyW", True)]

    clock[0] = 0.1
    source.poll()
    assert events == [("KeyW", True)], "still held"

    clock[0] = 0.2
    source.poll()
    assert events == [("KeyW", True), ("KeyW", False)]


def test_legacy_key_stays_held_while_it_repeats(legacy):
    source, master, events, clock = legacy

    # The terminal repeats a held key about every 33 ms.
    for tick in range(30):
        clock[0] = tick / 30
        feed(source, master, b"w")
    assert events == [("KeyW", True)]

    clock[0] += 0.2
    source.poll()
    assert events == [("KeyW", True), ("KeyW", False)]


def test_legacy_keys_are_held_one_by_one(legacy):
    source, master, events, clock = legacy

    feed(source, master, b"w", b"\t")
    clock[0] = 0.1
    feed(source, master, b"K")
    clock[0] = 0.2
    source.poll()

    assert events == [
        ("KeyW", True),
        ("Tab", True),
        ("KeyK", True),
        ("KeyW", False),
        ("Tab", False),
    ]


def test_legacy_focus_loss_releases_once(legacy):
    source, master, events, clock = legacy

    feed(source, master, b"w", b"\x1b[O")
    clock[0] = 1.0
    source.poll()

    assert events == [("KeyW", True), "focus lost"]


def test_losing_focus_releases_the_keys(terminal):
    master, slave, _ = terminal
    with (
        answering_probe(master, bytearray()),
        TerminalKeySource(fd=slave) as source,
    ):
        events = recording(source)
        feed(source, master, b"\x1b[119;1:1u", b"\x1b[O")
        assert events == [("KeyW", True), "focus lost"]


def test_kitty_ctrl_c_interrupts(terminal):
    master, slave, _ = terminal
    with (
        answering_probe(master, bytearray()),
        TerminalKeySource(fd=slave) as source,
        pytest.raises(KeyboardInterrupt),
    ):
        feed(source, master, b"\x1b[99;5u")


def test_failed_setup_restores_the_terminal(terminal):
    _, slave, before = terminal
    read_end, write_end = os.pipe()
    os.close(read_end)  # the first query cannot be written

    with pytest.raises(BrokenPipeError):
        TerminalKeySource(fd=slave, out_fd=write_end).__enter__()
    os.close(write_end)

    assert termios.tcgetattr(slave) == before


def test_failing_listener_still_restores_the_terminal(terminal):
    _, slave, before = terminal
    source = TerminalKeySource(fd=slave, out_fd=slave)

    def fail():
        raise RuntimeError("listener")

    source.add_key_listener(lambda code, pressed: None, fail)

    with pytest.raises(RuntimeError, match="listener"), source:
        pass
    assert termios.tcgetattr(slave) == before
