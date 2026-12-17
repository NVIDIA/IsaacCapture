# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Reclaim cyclic garbage and unused native heap pages between videos."""

import ctypes
import gc
from typing import Callable


class ClipMemoryCleanup:
    """Wrap a serial/thr completion callback; failed videos count toward GC too."""

    def __init__(self, on_record: Callable[[dict], None]):
        self._on_record = on_record
        self._completed = 0
        try:
            self._trim = ctypes.CDLL(None).malloc_trim
        except (AttributeError, OSError):
            self._trim = None  # Optional allocator extension, absent on e.g. musl.
        if self._trim is not None:
            self._trim.argtypes = [ctypes.c_size_t]
            self._trim.restype = ctypes.c_int

    def __call__(self, record: dict) -> None:
        self._completed += 1
        if self._completed % 5 == 0:
            # Collect cycles before trimming: unreachable owners can retain
            # native frame buffers, even when GC alone barely changes RSS.
            gc.collect()
        if self._trim is not None:
            self._trim(0)
        self._on_record(record)
