# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""televiz entry point.

Usage:
    python -m isaaccapture_examples.televiz CONFIG [--check]

``--check`` resolves the config and builds the pipeline without starting
it, which needs neither a camera nor a headset.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
from pathlib import Path
from typing import Optional

from .pipeline.config import AppConfig, ConfigError
from .pipeline.lifecycle import ShutdownWatchdog, StopFlag
from .pipeline.mailbox import Mailbox
from .pipeline.pipeline import Pipeline
from .sources import build_source

log = logging.getLogger("isaaccapture.televiz.app")

#: How many of the newest poses the pose mailbox keeps for the join. The
#: join keeps at most this many unmatched images, so a longer history
#: could not find a partner anyway.
POSE_HISTORY = 16


def build_pipeline(config: AppConfig) -> Pipeline:
    """Wire the mailboxes and stages: camera -> tracker."""
    frames = Mailbox("stereo_frames")
    # The IMU is read for the gravity alignment only.
    imu = config.pose.type != "none" and config.corrections.gravity_align_s > 0
    stages = [build_source(config.source, frames, imu=imu)]

    if config.pose.type != "none":
        from .stages import build_pose_stage

        # Poses are joined to images by exact timestamp, by a consumer that
        # polls. A short history lets it still find a pose that a later one
        # has replaced, as when two frames arrive in a burst.
        pose = Mailbox("pose_samples", history_size=POSE_HISTORY)
        stages.append(
            build_pose_stage(config.pose, frames, pose, corrections=config.corrections)
        )
    return Pipeline(stages, stop_timeout_s=config.pipeline.stop_timeout_s)


def _configure_logging(verbose: bool) -> None:
    from isaaccapture import logging_config
    from isaaccapture.logging_config._core import logging_enabled

    if logging_enabled():
        logging_config.set_console_level("debug" if verbose else "info")
    else:
        # ISAACCAPTURE_LOGGING=off: nothing of the shared system is attached.
        logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m isaaccapture_examples.televiz",
        description="Pose-stabilized stereo camera view for an XR headset.",
    )
    parser.add_argument("config", type=Path, help="YAML config file")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Resolve the config, build the pipeline, print both, and exit.",
    )
    parser.add_argument(
        "--stats",
        type=float,
        default=None,
        metavar="S",
        help="Print per-stage rate and latency every S seconds.",
    )
    parser.add_argument("--max-runtime", type=float, default=None, metavar="S")
    parser.add_argument("--verbose", action="store_true", help="Debug logging.")
    args = parser.parse_args(argv)
    if args.stats is not None and not args.stats > 0:
        parser.error("--stats takes a time above 0")
    if args.max_runtime is not None and not args.max_runtime >= 0:
        parser.error("--max-runtime takes a time of 0 or above")
    _configure_logging(args.verbose)

    try:
        config = AppConfig.load(args.config)
    except ConfigError as exc:
        log.error("%s", exc)
        return 2

    if args.check:
        print(config.describe())
        pipeline = build_pipeline(config)
        print("pipeline stages:", " -> ".join(s.name for s in pipeline.stages))
        print("check ok")
        return 0

    return _run(config, args)


def _run(config: AppConfig, args) -> int:
    pipeline = build_pipeline(config)

    # Ctrl-C and SIGTERM both ask the pipeline to stop by setting a flag.
    # The handler raises nothing into the main thread, so once shutdown is
    # under way a second signal cannot cut it short.
    stop = StopFlag()
    handled = (
        (signal.SIGINT, signal.SIGTERM)
        if threading.current_thread() is threading.main_thread()
        else ()
    )
    previous = {
        signum: signal.signal(signum, lambda signum, frame: stop.set())
        for signum in handled
    }
    # If shutdown hangs in native code, the watchdog ends the process with
    # every thread's stack on stderr.
    watchdog = ShutdownWatchdog(pipeline.stop_timeout_s)
    try:
        try:
            stopped_clean = pipeline.run_until_interrupt(
                # An option that was given wins, a 0 included.
                stats_interval_s=(
                    config.pipeline.stats_interval_s
                    if args.stats is None
                    else args.stats
                ),
                max_runtime_s=(
                    config.pipeline.max_runtime_s
                    if args.max_runtime is None
                    else args.max_runtime
                ),
                stop_event=stop,
                on_shutdown=watchdog.arm,
            )
        except Exception as exc:  # noqa: BLE001
            if pipeline.last_stop_clean is not False:
                raise
            # Raising past a stage that did not stop would end in the
            # interpreter's join on its thread.
            log.error("the run failed, and a stage failed to stop: %s", exc)
            stopped_clean = False

        if not stopped_clean:
            # Stage threads are not daemons, so a normal return would block
            # in the interpreter's join on the wedged one.
            logging.shutdown()
            os._exit(1)
        return 0 if pipeline.failed_stage is None else 1
    finally:
        # Reached when the cleanup returned or raised. A hang is the
        # watchdog's case.
        watchdog.cancel()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
