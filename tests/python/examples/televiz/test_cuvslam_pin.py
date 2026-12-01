# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cuVSLAM release is named in the fetch script and the README."""

from __future__ import annotations

import re

from _app import EXAMPLE_DIR

from isaaccapture_examples.televiz import fetch_cuvslam


def test_the_readme_names_the_release_the_script_fetches():
    readme = (EXAMPLE_DIR / "README.md").read_text()
    assert set(re.findall(r"cuVSLAM/\w+/(?:tag/)?v([\d.]+)", readme)) == {
        fetch_cuvslam.CUVSLAM_VERSION
    }


def test_every_sdk_archive_is_of_the_pinned_release_with_a_sha256():
    prefix = f"cuvslam-cpp-{fetch_cuvslam.CUVSLAM_VERSION}-x86_64-cuda"
    for file, sha256 in fetch_cuvslam.SDK_ARCHIVES.values():
        assert file.startswith(prefix)
        assert re.fullmatch(r"[0-9a-f]{64}", sha256)
    assert re.fullmatch(r"[0-9a-f]{40}", fetch_cuvslam.CUVSLAM_COMMIT)


def test_every_wheel_is_of_the_pinned_release_with_a_sha256():
    assert fetch_cuvslam.WHEELS
    for wheel in fetch_cuvslam.WHEELS:
        name = f"cuvslam-{fetch_cuvslam.CUVSLAM_VERSION}+cu{wheel.cuda}-"
        assert wheel.file.startswith(name) and wheel.file.endswith(".whl")
        assert f"cp3{wheel.python[1]}-abi3" in wheel.file
        assert wheel.last_python is None or wheel.last_python >= wheel.python
        assert (
            f"manylinux_{wheel.glibc[0]}_{wheel.glibc[1]}_{wheel.machine}" in wheel.file
        )
        assert re.fullmatch(r"[0-9a-f]{64}", wheel.sha256)
