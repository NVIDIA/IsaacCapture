# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the tests share about the example: where it lives and a stand-in
display session."""

from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import isaaccapture_examples.televiz as televiz

#: The example's package directory.
PACKAGE_DIR = Path(televiz.__file__).resolve().parent
#: The example's root: configs/ and test_data/ live here.
EXAMPLE_DIR = Path(__file__).resolve().parents[4] / "examples" / "televiz"
#: The example's guide, which its README points to: the landing page and
#: its sub-pages (setup, and one per view).
GUIDE = EXAMPLE_DIR.parents[1] / "docs/source/references/televiz.rst"
GUIDE_PAGES = (GUIDE, *sorted((GUIDE.parent / "televiz").glob("*.rst")))
#: The page with the install steps.
GUIDE_SETUP = GUIDE.parent / "televiz" / "setup.rst"
#: The reference beside the example that lists every configuration key.
CONFIG_REFERENCE = EXAMPLE_DIR / "stabilized_view.md"


def guide_text() -> str:
    """The text of every page of the guide."""
    return "\n".join(page.read_text(encoding="utf-8") for page in GUIDE_PAGES)


#: The packages that run inside the app.
RUNTIME_PACKAGES = ("pipeline", "stages", "render", "sources")


def runtime_sources() -> list[Path]:
    """Every Python file the running app can import."""
    files = [PACKAGE_DIR / "app.py"]
    for package in RUNTIME_PACKAGES:
        files += sorted((PACKAGE_DIR / package).rglob("*.py"))
    return files


def stand_in_session():
    """Enough of a display session for ``build_pipeline`` to wire the view
    stage. Controller input needs a real session and degrades to "no
    controllers" here, as it does in the app."""
    return SimpleNamespace(is_xr_mode=lambda: True)


def no_runtime():
    """In place of the CloudXR runtime's context: starts and stops nothing."""
    return contextlib.nullcontext(
        SimpleNamespace(owns_runtime=False, wss_log_path=None)
    )


@dataclasses.dataclass(frozen=True)
class Setup:
    """One way the example is started: ``CONFIG ARGS``."""

    config: str  # relative to the example's root
    args: tuple

    @property
    def path(self) -> Path:
        return EXAMPLE_DIR / self.config


#: A ``source`` section for a config a test writes: a ZED, as the camera package
#: describes one.
ZED_SOURCE = (
    "source: {camera: {name: zed, type: zed, stereo: true, width: 1280, height: 720}}\n"
)

#: A ZED on the desk.
ZED = Setup("configs/stabilized/zed.yaml", ("--mode", "xr"))
#: An OAK-D on the desk: the mono colour view.
OAKD = Setup("configs/stabilized/oakd.yaml", ("--mode", "xr"))
#: No camera: the room the camera package draws.
SYNTHETIC = Setup("configs/stabilized/synthetic.yaml", ("--mode", "xr"))
SETUPS = [ZED, OAKD, SYNTHETIC]
SETUP_IDS = ["zed", "oakd", "synthetic"]
