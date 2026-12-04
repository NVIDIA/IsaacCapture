# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import sys
import traceback

from .camera_viz import main
from .pipeline import SourcesStuckError

try:
    code = main()
except SourcesStuckError:
    # A source's stop() is still running, and interpreter shutdown can run
    # native destructors that wait on it: print what the interpreter would
    # have printed, then exit without that shutdown.
    traceback.print_exc()
    logging.shutdown()
    sys.stdout.flush()
    os._exit(1)
sys.exit(code)
