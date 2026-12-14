# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(
    0,
    str(
        next(
            p
            for p in Path(__file__).resolve().parents
            if (p / "repo_paths.py").is_file()
        )
    ),
)
from repo_paths import repo_root


def test_exact_stereo_identity(tmp_path):
    root = repo_root()
    header = root / "examples/media_bridge/receiver/stereo_pair.hpp"
    source = tmp_path / "pair.cpp"
    source.write_text(
        f'#include "{header}"\n'
        + r"""
#include <cassert>
#include <cstdint>
using isaaccapture::media_transport::DecodedFrame;
int main() {
    DecodedFrame left, right;
    left.frame_id = right.frame_id = 0;
    left.sender_timestamp_us = right.sender_timestamp_us = 100;
    assert(stereo_match(left, right) == StereoMatch::Pair);
    right.sender_timestamp_us = 101;
    assert(stereo_match(left, right) == StereoMatch::DropLeft);
    left.sender_timestamp_us = 102;
    assert(stereo_match(left, right) == StereoMatch::DropRight);
    right.sender_timestamp_us = 102;
    right.frame_id = 1;
    assert(stereo_match(left, right) == StereoMatch::DropBoth);
    left.frame_id = right.frame_id = UINT32_MAX;
    assert(stereo_match(left, right) == StereoMatch::Pair);
    left.frame_id.reset();
    bool rejected = false;
    try { stereo_match(left, right); } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
    left.frame_id = 1;
    right.sender_timestamp_us.reset();
    rejected = false;
    try { stereo_match(left, right); } catch (const std::runtime_error&) { rejected = true; }
    assert(rejected);
}
"""
    )
    binary = tmp_path / "pair"
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(root / "src/core/media_transport/cpp/inc"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize(
    "args,message",
    [
        (["--track", "left", "--track", "left"], "unique tracks"),
        (["--track", "left", "--stereo", "left,right"], "distinct selected tracks"),
        (["--stereo", "left"], "LEFT,RIGHT"),
        (["--display", "invalid"], "--display must be window or xr"),
        (["--display", "xr"], "requires exactly two tracks"),
        (
            [
                "--display",
                "xr",
                "--track",
                "left",
                "--track",
                "right",
                "--stereo",
                "left,right",
                "--headless",
            ],
            "omit --headless",
        ),
        (
            [
                "--display",
                "xr",
                "--track",
                "left",
                "--track",
                "right",
                "--track",
                "color",
                "--stereo",
                "left,right",
            ],
            "requires exactly two tracks",
        ),
    ],
)
def test_receiver_rejects_invalid_selection(args, message):
    binary = os.environ.get("MEDIA_BRIDGE_RECEIVER_TEST")
    if not binary:
        pytest.skip("Set MEDIA_BRIDGE_RECEIVER_TEST or run through CTest")
    # Negative CLI tests inspect returncode and diagnostics instead of raising on failure.
    result = subprocess.run(
        [binary, *args], capture_output=True, text=True, timeout=10, check=False
    )
    assert result.returncode != 0
    assert message in result.stderr
