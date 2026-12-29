# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh-process probe for native-capture setup failures."""

import json
import os
import sys


def capture_failure_state(
    retry_after_warning: bool, old_capture_path: str
) -> dict[str, str | None]:
    from isaaccapture.logging_config import _native_fd

    if retry_after_warning:
        assert _native_fd._sink_warned
        os.environ[_native_fd.CAPTURE_FILE_ENV] = old_capture_path
        _native_fd.ensure_sink()
    return {
        "capture": os.environ.get(_native_fd.CAPTURE_FILE_ENV),
        "path": _native_fd.capture_path(),
    }


if __name__ == "__main__":
    print(json.dumps(capture_failure_state(sys.argv[1] == "retry", sys.argv[2])))
