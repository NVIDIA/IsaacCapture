# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The implementation wheel owns both import names; the transition owns no code.

setuptools treats a package-data or `include` key that matches nothing as
contributing nothing, so a renamed key that stopped matching drops files -- or
the whole tree -- from the wheel with no error at all.
"""

from __future__ import annotations

import os
import sys
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from repo_paths import repo_root

DIST = "isaaccapture"
ALIAS = "isaacteleop"  # the shim from src/compat; TODO(1.9): drop it
VENDORED = "robotic_grounding"  # curated V2D package, vendored and not renamed


def _wheel(dist: str = DIST) -> Path:
    wheels_dir = os.environ.get("ISAAC_TELEOP_WHEELS_DIR")
    if not wheels_dir:
        pytest.skip("ISAAC_TELEOP_WHEELS_DIR is unset; run this through ctest")
    found = list(Path(wheels_dir).glob(f"{dist}-*.whl"))
    assert found, f"no {dist} wheel in {wheels_dir}"
    # Newest, not "exactly one": nothing cleans wheels/, so in CI's dev shape --
    # where the version carries the commit count -- every commit leaves another
    # wheel in an incremental build dir.
    return max(found, key=lambda wheel: wheel.stat().st_mtime)


def _top_level_packages(wheel: Path) -> set[str]:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    return {
        name.split("/", 1)[0]
        for name in names
        if "/" in name and not name.split("/", 1)[0].endswith((".dist-info", ".data"))
    }


def test_wheel_ships_exactly_the_expected_packages() -> None:
    wheel = _wheel()
    assert _top_level_packages(wheel) == {DIST, VENDORED}


def test_package_tree_is_not_empty() -> None:
    wheel = _wheel()
    with zipfile.ZipFile(wheel) as archive:
        owned = [n for n in archive.namelist() if n.startswith(f"{DIST}/")]
    assert f"{DIST}/__init__.py" in owned
    assert any(n.endswith((".so", ".pyd")) for n in owned), (
        "no extension module in the wheel: the staged tree or a package-data key "
        "stopped matching"
    )


def test_chromium_notice_ships_beside_the_key_table() -> None:
    """_deviceio_trackers compiles in Chromium's BSD-3-Clause key table; its notice must ship."""
    vendored = (repo_root() / "deps/third_party/chromium/LICENSE").read_bytes()
    with zipfile.ZipFile(_wheel()) as archive:
        shipped = archive.read(f"{DIST}/deviceio_trackers/CHROMIUM_LICENSE")
    assert shipped == vendored


def test_wheel_does_not_ship_cts() -> None:
    wheel = _wheel()
    with zipfile.ZipFile(wheel) as archive:
        shipped = [n for n in archive.namelist() if n.startswith(f"{DIST}/cts/")]
    assert shipped == []


def test_agent_index_and_skills_ship_beside_the_package() -> None:
    """llms.txt links skills/ by relative path, so both ship unchanged and side by side."""
    root = repo_root()
    expected = {f"{DIST}/llms.txt": root / "llms.txt"}
    expected |= {
        f"{DIST}/{path.relative_to(root).as_posix()}": path
        for path in (root / "skills").rglob("*")
        if path.is_file()
    }
    with zipfile.ZipFile(_wheel()) as archive:
        missing = sorted(set(expected) - set(archive.namelist()))
        assert not missing, f"missing from the wheel: {missing}"
        for name, source in expected.items():
            assert archive.read(name) == source.read_bytes(), f"{name} differs"


def test_the_shim_ships_beside_the_real_package() -> None:
    wheel = _wheel()
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
    assert f"{ALIAS}.py" in names
    assert not any(n.startswith(f"{ALIAS}/") for n in names)


def test_transition_replaces_the_legacy_distribution_without_owning_code() -> None:
    metadata = {}
    for name in (DIST, ALIAS):
        with zipfile.ZipFile(_wheel(name)) as archive:
            paths = archive.namelist()
            entry = next(p for p in paths if p.endswith(".dist-info/METADATA"))
            metadata[name] = BytesParser().parsebytes(archive.read(entry))
            if name == ALIAS:
                assert all(".dist-info/" in p for p in paths)

    for name, dependency in ((DIST, ALIAS), (ALIAS, DIST)):
        requirement = next(
            r
            for r in map(Requirement, metadata[name].get_all("Requires-Dist", []))
            if r.name == dependency and r.marker is None
        )
        assert metadata[dependency]["Version"] in requirement.specifier
        assert "1.5.0" not in requirement.specifier
        if name == DIST:
            assert "1.6.999a1" not in requirement.specifier

    assert set(metadata[ALIAS].get_all("Provides-Extra", [])) == set(
        metadata[DIST].get_all("Provides-Extra", [])
    )


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the plugin is Linux only"
)
def test_spacemouse_plugin_ships_runnable_for_teleop_session() -> None:
    """Apps start the bundled plugin from BUNDLED_PLUGINS_DIR; wheel users install its udev rule from there."""
    bundle = f"{DIST}/plugins/spacemouse"
    with zipfile.ZipFile(_wheel()) as archive:
        names = set(archive.namelist())
        executables = [
            archive.getinfo(f"{bundle}/{name}")
            for name in ("spacemouse_plugin", "install_udev_rules.sh")
        ]
    assert {f"{bundle}/plugin.yaml", f"{bundle}/70-spacemouse.rules"} <= names
    for info in executables:
        assert (info.external_attr >> 16) & 0o111, (
            f"{info.filename} lost its executable bit"
        )


def test_capture_license_ships_in_distribution_metadata() -> None:
    with zipfile.ZipFile(_wheel()) as archive:
        metadata_path = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = BytesParser().parsebytes(archive.read(metadata_path))
        assert metadata["License-Expression"] == "Apache-2.0"
        assert "LICENSE.md" in metadata.get_all("License-File", [])
        license_path = metadata_path.removesuffix("METADATA") + "licenses/LICENSE.md"
        assert archive.read(license_path) == (repo_root() / "LICENSE.md").read_bytes()
        assert not any("isaaccapture_egopost/" in name for name in archive.namelist())


def test_wheel_ships_exactly_the_root_license_files() -> None:
    root = repo_root()
    with (root / "pyproject.toml").open("rb") as handle:
        patterns = tomllib.load(handle)["project"]["license-files"]
    expected = {
        path.relative_to(root).as_posix()
        for pattern in patterns
        for path in root.glob(pattern)
        if path.is_file()
    }
    with zipfile.ZipFile(_wheel()) as archive:
        metadata_path = next(
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = BytesParser().parsebytes(archive.read(metadata_path))
        # Third-party texts the SBOM collector appends live under other names.
        own = {
            name
            for name in metadata.get_all("License-File", [])
            if name == "LICENSE.md" or name.startswith("LICENSES/")
        }
        assert own == expected
        licenses_dir = metadata_path.removesuffix("METADATA") + "licenses/"
        for name in own:
            assert archive.read(licenses_dir + name) == (root / name).read_bytes()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the plugin is Linux only"
)
def test_gamepad_plugin_ships_runnable_for_teleop_session() -> None:
    """Apps start the bundled plugin from BUNDLED_PLUGINS_DIR, so it needs its manifest and exec bit."""
    bundle = f"{DIST}/plugins/gamepad"
    with zipfile.ZipFile(_wheel()) as archive:
        names = set(archive.namelist())
        binary = archive.getinfo(f"{bundle}/gamepad_plugin")
    assert f"{bundle}/plugin.yaml" in names
    assert (binary.external_attr >> 16) & 0o111, (
        "gamepad_plugin lost its executable bit"
    )


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the plugin is Linux only"
)
def test_camera_synthetic_plugin_ships_runnable_for_the_plugin_manager() -> None:
    """Apps start the bundled camera plugin from BUNDLED_PLUGINS_DIR, so it needs its manifest and exec bit."""
    bundle = f"{DIST}/plugins/camera_synthetic"
    with zipfile.ZipFile(_wheel()) as archive:
        names = set(archive.namelist())
        binary = archive.getinfo(f"{bundle}/camera_synthetic_plugin")
    assert f"{bundle}/plugin.yaml" in names
    assert (binary.external_attr >> 16) & 0o111, (
        "camera_synthetic_plugin lost its executable bit"
    )
