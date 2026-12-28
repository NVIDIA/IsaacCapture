# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared fixture for tests that need a real, built frontend ``dist/`` on
disk (as opposed to the API-only tests, which are the majority and need
nothing here)."""

from __future__ import annotations

import faulthandler
import sys
from pathlib import Path

import pytest
import trustme
from _pytest.faulthandler import fault_handler_stderr_fd_key

from egocap_web import upload_keychain
from tests.backend import upload_fakes  # noqa: F401 - imported here so it keeps the real keychain listing
from tests.support.s3_stand_in import Key, StandIn

# build_support.py lives at egocap/ root, one level above tests/ -- not a
# package, so it needs its directory on sys.path to import by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from build_support import RECORDINGS_FRONTEND_DIR, build_frontends  # noqa: E402

#: The longest a test that starts the aligner's child may take, its setup and teardown included. Such a test
#: waits for a process; one that waits for ever would hold the whole run without a word.
_CHILD_TEST_LIMIT_SECONDS = 300.0
#: The test files whose tests run the aligner's worker: with its stand-in child, or with the real tool.
_ALIGNER_TEST_FILES = ("test_alignment_", "test_auto_align")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item):
    """End the run, with every thread's stack printed, when a test that starts a child process stalls: a
    failure someone can read, where a hang says nothing. Other tests are left as they are."""
    # By file, not by fixture: some of them start the real tool through the worker and use no stand-in.
    if not item.path.name.startswith(_ALIGNER_TEST_FILES):
        return (yield)
    # Onto the stream pytest set aside for its own fault handler before it began to capture: anything written
    # to the captured one is lost when the run ends this way.
    stream = item.config.stash.get(fault_handler_stderr_fd_key, sys.__stderr__)
    faulthandler.dump_traceback_later(_CHILD_TEST_LIMIT_SECONDS, exit=True, file=stream)
    try:
        return (yield)
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.fixture(autouse=True)
def _viser_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 3D view is on by default for a real deployment, but a test that doesn't care about it
    shouldn't pay for a real ViserServer -- set the opt-out unless the test itself overrides this
    env var (e.g. to exercise the view turned on)."""
    monkeypatch.setenv("EGOCAP_VISER_ENABLED", "0")


@pytest.fixture(autouse=True)
def _no_real_calibration_directory(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> None:
    """No test reaches this computer's own calibration files: a change of the camera roles moves lens files in
    the station's calibration directory, and a backend start finishes a move left there. A test that needs a
    directory of its own names it in the same variable."""
    monkeypatch.setenv("EGOCAP_CALIBRATION_DIR", str(tmp_path_factory.mktemp("calibration")))


@pytest.fixture(scope="session")
def built_recordings_frontend_dist() -> Path:
    """Builds only ``recordings_frontend/`` via its real npm scripts once
    per test session, into its real (gitignored) ``dist/`` -- the same path
    ``recordings.py`` already looks for. Deliberately builds just this one
    frontend, not both: the only test that needs it doesn't touch the main
    ``frontend/``, so building that one too would make this test needlessly
    slower and fragile to a build failure in unrelated code. Only tests
    that actually serve a built page should request this; it requires
    Node/npm and costs real wall-clock time, so it must stay opt-in rather
    than running for every backend test."""
    (dist_dir,) = build_frontends((RECORDINGS_FRONTEND_DIR,))
    return dist_dir


@pytest.fixture(autouse=True)
def _no_real_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reaches this computer's keychain: by default there is none, and a test that needs one passes
    its own stand-in to the key store."""
    monkeypatch.setattr(upload_keychain, "system_keychains", lambda: [])


#: The one bucket and key the upload tests' stand-in storage knows; names reserved for documentation.
STAND_IN_BUCKET = "example-bucket"
STAND_IN_KEY_ID = "example-key-id"
STAND_IN_SECRET = "example-secret-value"


def _filled(store: StandIn) -> StandIn:
    store.buckets.add(STAND_IN_BUCKET)
    store.keys[STAND_IN_KEY_ID] = Key(STAND_IN_SECRET)
    return store


@pytest.fixture
def stand_in():
    """An S3-compatible storage on a loopback port, holding its objects in memory."""
    store = _filled(StandIn())
    yield store
    store.close()


@pytest.fixture(scope="session")
def test_authority() -> trustme.CA:
    """A certificate authority made for this test run; its key exists in memory only."""
    return trustme.CA()


@pytest.fixture
def tls_stand_in(test_authority: trustme.CA):
    """The stand-in storage behind TLS, with a certificate only the test's authority vouches for."""
    store = _filled(StandIn(certificate=test_authority.issue_cert("127.0.0.1", "localhost")))
    yield store
    store.close()


@pytest.fixture(autouse=True)
def _own_configuration_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Every test has a configuration directory of its own, so the upload settings of the login that runs the
    tests are neither read nor written."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config")))
