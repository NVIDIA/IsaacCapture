# SPDX-FileCopyrightText: Copyright (c) 2026 Wuji Technology. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the SDK gather order against the Wuji plugin without loading vendor SDKs."""

import re

from isaaccapture.hand_landmarks import OPENXR_LANDMARK_INDICES
from isaaccapture.retargeting_engine.tensor_types import HandJointIndex
from repo_paths import repo_root


def test_mapping_tables_agree():
    plugin = repo_root() / "src/plugins/wuji_glove/wuji_glove_plugin.cpp"
    match = re.search(
        r"kMpToXr\[21\]\s*=\s*\{(.*?)\};", plugin.read_text(encoding="utf-8"), re.DOTALL
    )
    assert match, "kMpToXr table not found in wuji_glove_plugin.cpp"
    names = re.findall(r"XR_HAND_JOINT_(\w+?)_EXT", match.group(1))
    assert len(names) == 21
    assert tuple(HandJointIndex[name] for name in names) == OPENXR_LANDMARK_INDICES
