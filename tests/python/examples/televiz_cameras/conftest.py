# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Resolve `isaaccapture_examples.televiz_cameras` against the in-tree source, and with
# it the codec .so built in place by codec/build.sh.
#
# python/, not python/isaaccapture_examples/: that is a PEP 420 namespace. Do not
# add an __init__.py to make an import work -- it breaks the installed wheel's
# ability to share the namespace.

import sys
from pathlib import Path

import pytest

_tests_python = Path(__file__).resolve().parents[2]
if str(_tests_python) not in sys.path:
    sys.path.insert(0, str(_tests_python))

from repo_paths import repo_root  # noqa: E402

sys.path.insert(0, str(repo_root() / "examples" / "televiz" / "cameras" / "python"))


@pytest.fixture(autouse=True)
def not_on_a_jetson_orin(monkeypatch):
    """The viewer refuses some headset runs on a Jetson Orin. The tests give
    the same result on every machine, an Orin among them."""
    try:
        from isaaccapture_examples.televiz_cameras import viewer
    except ImportError:
        # No isaaccapture.viz here: the tests that need the viewer fail on
        # their own import, and the others run.
        return
    monkeypatch.setattr(viewer, "_on_jetson_orin", lambda: False)
