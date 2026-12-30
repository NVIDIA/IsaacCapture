# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Stand-ins the upload tests share: a keychain held in a dictionary, and marker values made per run.

No test touches this computer's real keychain, and no value here is one a storage ever issued.
"""

from __future__ import annotations

import secrets

from egocap_web import upload_keychain

#: The real listing of this computer's keychains, kept before the tests' fixture puts an empty one in its place.
REAL_SYSTEM_KEYCHAINS = upload_keychain.system_keychains


class FakeKeychain:
    """A keychain in memory. ``failing`` names the calls that raise, as a locked or missing keychain does."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, str], str] = {}
        self.failing: set[str] = set()
        #: What a read gives back in place of what was stored, for a keychain that garbles.
        self.gives_back: str | None = None

    def _maybe_fail(self, call: str) -> None:
        if call in self.failing:
            raise RuntimeError("the keychain is locked")

    def set_password(self, service: str, account: str, value: str) -> None:
        self._maybe_fail("set")
        self.items[(service, account)] = value

    def get_password(self, service: str, account: str) -> str | None:
        self._maybe_fail("get")
        stored = self.items.get((service, account))
        return self.gives_back if self.gives_back is not None and stored is not None else stored

    def delete_password(self, service: str, account: str) -> None:
        self._maybe_fail("delete")
        del self.items[(service, account)]


def marker(kind: str) -> str:
    """A value no other text contains, to look for afterwards in everything a flow wrote."""
    return f"{kind}Mark{secrets.token_hex(6)}"


# --- Recorded sessions written directly, in the layout the recorder leaves -------------------------------------

import datetime  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from egocap.recording.episode_layout import (  # noqa: E402
    FINALIZATION_KEEP,
    FINALIZATION_QUARANTINE,
    IDENTITY_ATTR,
    ROUTE_ATTR,
    EpisodeManifest,
    quarantine_group,
    route_id,
    write_manifest,
)

STATION = "Bench A"
#: The task every take here has unless a test gives it another, and the folder upload files such a take under:
#: written out, so that the rule under test is not what the tests expect by.
TASK = "Pour water."
FILED = "Pour_water-5ee97523"
TODAY = datetime.date.today()


def session_name(day: datetime.date = TODAY, clock: str = "081500", tail: str = "abc123") -> str:
    return f"session_{day.strftime('%Y%m%d')}-{clock}_{tail}"


def _stamp(directory: Path, attributes: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "zarr.json").write_text(
        json.dumps({"attributes": attributes, "node_type": "group", "zarr_format": 3})
    )


def _episode_files(directory: Path, episode_id: str, size: int, task: str = TASK) -> None:
    """A take's data: its stamp, a video of ``size`` bytes and a nested chunk, each with content of its own."""
    _stamp(directory, {IDENTITY_ATTR: episode_id, "task_description": task})
    seed = episode_id.encode()
    (directory / "head.mp4").write_bytes((seed * (size // len(seed) + 1))[:size])
    (directory / "pico" / "c").mkdir(parents=True)
    (directory / "pico" / "c" / "0").write_bytes(b"chunk of " + seed)


def make_session(root: Path, name: str | None = None, station: str | None = STATION) -> Path:
    """An empty session directory with its sidecar and the station it was recorded by."""
    session = root / (name or session_name())
    (session / ".recording").mkdir(parents=True)
    meta = f"meta:\n  egocap_station_name: {station}\n" if station is not None else "meta: {}\n"
    (session / "config.yaml").write_text(meta)
    return session


def add_take(
    session: Path,
    index: int,
    outcome: str = "kept",
    *,
    size: int = 2048,
    studio: str | None = None,
    group: str = "20261127_081500",
    exempt: bool = False,
    aligned: bool = False,
    mock: bool | None = None,
    practice: bool = False,
    task: str = TASK,
) -> EpisodeManifest:
    """One take of ``outcome`` with its record and, when it has any, its data where the recorder puts it.

    ``outcome`` is kept, flagged, quarantined, rejected, discarded or pending. ``studio`` routes a finalized
    take into ``<studio>/<group>/episode_<index>``; ``aligned`` adds a time-aligned copy beside its group;
    ``mock`` is what the take's record says about its capture (True for the mock, None for nothing);
    ``practice`` whether it says the take was recorded in a practice batch; ``task`` the task it was started
    with, which its data carries too.
    """
    root, session_id = session.parent, session.name
    episode_id = f"{session_id}/episode_{index}"
    phase = {"kept": "FINALIZED", "flagged": "FINALIZED", "pending": "SEALED"}.get(outcome, outcome.upper())
    manifest = EpisodeManifest(
        session_id=session_id,
        episode_id=episode_id,
        episode_index=index,
        config_digest="digest",
        task=task,
        operator="alex",
        sources=[],
        pending_path=f"episode_{index}.pending",
        final_path=f"episode_{index}",
        storage_phase=phase,
        duration_seconds=10.0,
        qc_decision="FLAGGED_BAD" if outcome in ("flagged", "quarantined") else "PASSED",
        finalization=FINALIZATION_QUARANTINE if outcome == "quarantined" else FINALIZATION_KEEP,
        capture_checks_exempt=exempt,
        synthetic_capture=mock,
        practice=practice,
    )
    directory: Path | None = None
    if outcome == "quarantined":
        folder = root / quarantine_group(session_id)
        _stamp(folder, {ROUTE_ATTR: route_id(session_id, quarantine_group(session_id))})
        (folder / "config.yaml").write_text("meta: {}\n")
        directory = folder / f"episode_{index}"
    elif outcome in ("kept", "flagged") and studio is not None:
        manifest.studio = studio
        manifest.assignment = {"group": f"{studio}/{group}", "slot": index}
        folder = root / studio / group
        _stamp(folder, {ROUTE_ATTR: route_id(session_id, f"{studio}/{group}"), "total_episodes": index + 1})
        (folder / "config.yaml").write_text("meta: {}\n")
        directory = folder / f"episode_{index}"
    elif outcome in ("kept", "flagged"):
        directory = session / f"episode_{index}"
    elif outcome == "pending":
        _episode_files(session / f"episode_{index}.pending", episode_id, size, task)
    if directory is not None:
        _episode_files(directory, episode_id, size, task)
        if aligned:
            copy = directory.parent.with_name(f"{directory.parent.name}_aligned") / directory.name
            _episode_files(copy, episode_id, size // 2, task)
            (copy.parent / "config.yaml").write_text("meta: {aligned: true}\n")
    write_manifest(session, manifest)
    return manifest


# --- A station set up for upload against the stand-in storage ---------------------------------------------------

import time  # noqa: E402

from egocap_web import upload_settings  # noqa: E402
from egocap_web.upload_keychain import AccessKey, KeyStore, Secret  # noqa: E402
from egocap_web.upload_service import UploadService  # noqa: E402

FOLDERS = {"kept_folder": "incoming/bench", "aligned_folder": "aligned/bench", "flagged_folder": "set-aside/bench"}


class Station:
    """A recording output, a configuration directory, a keychain stand-in and the uploader over them.

    A megabyte is 1024 bytes here, so the smallest part is 5 KB and a file of a few tens of KB is sent in parts;
    a failed request is tried again at once.
    """

    def __init__(self, tmp_path: Path, store, *, keychain: bool = True, **service_options) -> None:
        self.store = store
        self.out = tmp_path / "recordings"
        self.out.mkdir(parents=True, exist_ok=True)
        self.config = tmp_path / "config" / "egocap" / "upload"
        self.keychain = FakeKeychain()
        self.keys = KeyStore(lambda: [self.keychain] if keychain else [])
        self.options = {"watch_seconds": 0.0, "megabyte": 1024, "backoff": lambda attempt: 0.0, **service_options}
        self.service = self.new_service()

    def new_service(self, keys: KeyStore | None = None) -> UploadService:
        """The uploader as a backend start would build it."""
        store = upload_settings.SettingsStore(self.config, keep_out=(self.out,))
        return UploadService(self.out, store, keys or self.keys, **self.options)

    def settings(self, **changes) -> dict:
        return {
            "endpoint": self.store.url,
            "bucket": "example-bucket",
            "region": self.store.region,
            "part_size_mb": 5,
            **FOLDERS,
            **changes,
        }

    def key(self, key_id: str = "example-key-id", secret: str = "example-secret-value", token: str | None = None):
        return AccessKey(Secret(key_id), Secret(secret), Secret(token) if token is not None else None)

    def set_up(self, test: bool = True, **changes) -> None:
        """Save the settings and the key and, unless told not to, pass the connection test."""
        self.service.save_settings(self.settings(**changes), "alex", merge=False)
        self.service.save_key(self.key(), "alex")
        if test:
            self.service.start_test()
            self.service.round()
            assert self.state() != "test_failed", self.service.describe(True)["headline"]

    def state(self) -> str:
        return self.service.describe(True)["state"]

    def sent(self, prefix: str = "") -> list[str]:
        """The names of what the storage holds, leaving out the connection test's own files."""
        return [name for name in self.store.names("example-bucket", prefix) if "/.upload-check/" not in name]

    def puts(self, *markers: str) -> int:
        """How many times something whose address holds every one of ``markers`` was sent."""
        sent = [path for method, path, _headers in self.store.requests if method == "PUT"]
        return sum(1 for path in sent if all(marker in path for marker in markers))

    def correct_task(self, group: Path, names: list[str], task: str, *, tell: bool = True) -> None:
        """Write another task into takes of a group and their time-aligned copies, and tell the uploader, as
        a correction at End of day does. ``tell=False`` only writes: the correction's route tells the
        uploader after it has written everything, so a send can fall between the two."""
        for holder in (group, group.with_name(f"{group.name}_aligned")):
            for name in names:
                stamp = holder / name / "zarr.json"
                if stamp.is_file():
                    held = json.loads(stamp.read_text())
                    held["attributes"]["task_description"] = task
                    stamp.write_text(json.dumps(held))
        if tell:
            self.service.takes_changed(group, names)

    def wait_for(self, condition, seconds: float = 10.0) -> None:
        deadline = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < deadline, f"still {self.state()!r} after {seconds} s"
            time.sleep(0.02)
