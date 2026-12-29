# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The renderer, driven without a browser."""

from __future__ import annotations

import io
import json
import socket
import zipfile
from pathlib import Path
from typing import Iterator

import pytest
import synth
from full_body_cts.frames import NUM_JOINTS
from full_body_cts.panel.track import TeeSource
from full_body_cts.report import run

viser = pytest.importorskip("viser")

from full_body_cts.panel import __main__ as panel_main  # noqa: E402  needs viser
from full_body_cts.panel import app as panel_app  # noqa: E402  needs viser
from full_body_cts.panel.app import Panel  # noqa: E402  needs viser


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


@pytest.fixture
def server() -> Iterator["viser.ViserServer"]:
    running = viser.ViserServer(host="127.0.0.1", port=free_port(), verbose=False)
    yield running
    running.stop()


def panel_over(frames: list, server, recording: Path | None = None) -> Panel:
    source = TeeSource(synth.StubSource(frames))
    report = run(source)
    return Panel(server, report, source.track(), recording)


class FakeClient:
    """Stands in for the browser: records the transfer instead of performing it."""

    def __init__(self, panel: Panel | None = None) -> None:
        self.sent: list[tuple[str, bytes]] = []
        self.disabled_mid_transfer: bool | None = None
        self._panel = panel

    def send_file_download(self, filename: str, content: bytes) -> None:
        self.sent.append((filename, content))
        if self._panel is not None:
            self.disabled_mid_transfer = self._panel._package_button.disabled


def test_a_take_plays_from_end_to_end(server):
    """Every sample goes through the draw path, including the joint that drops out."""
    frames = synth.frames(400) + synth.frames(400, valid_joints=NUM_JOINTS - 3)
    panel = panel_over(frames, server)
    panel._playing.value = True

    seen = set()
    for _ in range(2000):
        panel.advance(0.01)
        panel.draw_rate()
        seen.add(panel._index)
    assert len(seen) > 100


def test_a_recording_with_no_frames_still_builds(server):
    panel = panel_over([], server)
    panel._playing.value = True
    panel.advance(1.0)
    panel.draw_rate()


def test_seeking_by_hand_moves_the_playhead(server):
    panel = panel_over(synth.frames(200), server)
    panel._scrub.value = 150
    assert panel._index == 150


def test_packaging_sends_one_archive_and_locks_the_button_until_it_is_done(
    server, tmp_path, monkeypatch
):
    monkeypatch.setattr(panel_app, "REENABLE_DELAY_S", 0.0)
    recording = tmp_path / "take.mcap"
    recording.write_bytes(b"the bundle moves bytes and does not parse them")
    panel = panel_over(synth.frames(60), server, recording)

    client = FakeClient(panel)
    panel.package(client)

    [(name, data)] = client.sent
    assert "take" in name and name.endswith(".zip")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert f"{name[:-4]}/report.json" in archive.namelist()
    assert client.disabled_mid_transfer is True
    assert panel._package_button.disabled is False


@pytest.mark.parametrize("own_path", [False, True], ids=["beside", "--labels"])
@pytest.mark.parametrize("change", ["none", "log", "edited", "removed", "added"])
def test_the_viewer_packs_only_the_files_it_scored(
    server, tmp_path, monkeypatch, change, own_path
):
    """The take is opened as the command line opens it, then changed, then packaged."""
    if own_path and change == "added":
        pytest.skip("--labels names a file that is already there")
    monkeypatch.setattr(panel_app, "REENABLE_DELAY_S", 0.0)
    recording = synth.write_recording(tmp_path / "take-body.mcap", synth.frames(30))
    beside = recording.with_suffix(".labels.json")
    labels = tmp_path / "own.labels.json" if own_path else beside
    if change != "added":
        labels.write_text('{"steps": []}')
    client = FakeClient()
    notes = []

    def package_after_the_change(panel: Panel) -> None:
        if change == "log":
            recording.with_suffix(".log").write_text("capture stopped\n")
        elif change == "removed":
            labels.unlink()
        elif change != "none":
            step = {"index": 0, "label": "squat_x2", "start_ns": 0, "end_ns": 1}
            labels.write_text(json.dumps({"steps": [step]}))
        panel.package(client)
        notes.append(panel._package_note.content)
        raise KeyboardInterrupt

    monkeypatch.setattr(Panel, "run", package_after_the_change)
    monkeypatch.setattr(panel_app.viser, "ViserServer", lambda **_: server)
    argv = [str(recording), *(["--labels", str(labels)] if own_path else [])]
    panel_main.main(argv)

    [note] = notes
    if change in ("none", "log"):
        [(name, data)] = client.sent
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            packed = archive.read(f"{name[:-4]}/{labels.name}")
        assert packed == labels.read_bytes()
    else:
        assert client.sent == []
        assert f"could not package: {labels.name} changed" in note


def test_a_panel_with_no_recording_has_no_package_button(server):
    panel = panel_over(synth.frames(60), server)
    assert not hasattr(panel, "_package_button")
    panel.package(FakeClient())  # and asking anyway is a no-op


def test_the_printed_address_is_the_port_viser_bound(monkeypatch, capsys):
    bound = []

    def stop_at_once(panel: Panel) -> None:
        bound.append(panel._server.get_port())
        raise KeyboardInterrupt

    monkeypatch.setattr(Panel, "run", stop_at_once)
    source = TeeSource(synth.StubSource(synth.frames(10)))
    report = run(source)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        asked = int(taken.getsockname()[1])
        panel_app.serve(report, source.track(), host="127.0.0.1", port=asked)

    [port] = bound
    [line] = [
        text
        for text in capsys.readouterr().out.splitlines()
        if text.startswith("[panel]")
    ]
    assert port != asked
    assert f":{port} " in line


def test_joint_axes_follow_the_toggle_and_the_recorded_orientation(server):
    panel = panel_over(synth.frames(5), server)
    axes = panel._skeleton._axes
    assert len(axes.batched_positions) == 0

    panel._axes.value = True
    panel._draw()
    assert len(axes.batched_positions) == NUM_JOINTS
    # Recorded x,y,z,w identity reaches viser as w,x,y,z.
    assert tuple(axes.batched_wxyzs[0]) == (1.0, 0.0, 0.0, 0.0)

    panel._axes.value = False
    panel._draw()
    assert len(axes.batched_positions) == 0
