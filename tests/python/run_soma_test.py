# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select the test project's SOMA dependencies at CTest runtime."""

import os
import subprocess
import sys

if __name__ == "__main__":
    command = ["uv", "run", "--python", sys.executable, "--extra", "dev"]
    if os.getenv("SOMA_ASSETS"):
        command.extend(["--extra", "soma"])
    sys.exit(subprocess.call([*command, "pytest", "-v", "--tb=short", *sys.argv[1:]]))
