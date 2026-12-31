# SPDX-FileCopyrightText: Copyright (c) 2026 Agibot Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util

import pytest

from repo_paths import repo_root


@pytest.fixture
def exporter():
    path = repo_root() / "src/plugins/omniglove/tools/prepare_tactile.py"
    spec = importlib.util.spec_from_file_location("prepare_tactile", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
