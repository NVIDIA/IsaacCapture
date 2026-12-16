# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""televiz entry point.

Usage:
    python -m isaaccapture_examples.televiz CONFIG [--mode xr|window|none] [--check]

``--check`` resolves the config and builds the pipeline without starting
it, which needs neither a camera nor a headset. In xr mode the app starts
the CloudXR runtime as the other examples do, and waits for the headset.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

from . import cameras
from .pipeline.config import AppConfig, ConfigError
from .pipeline.lifecycle import ShutdownWatchdog, StopFlag
from .pipeline.mailbox import Mailbox
from .pipeline.pipeline import Pipeline
from .fetch_cuvslam import FETCH_COMMAND
from .pipeline import plan as planner
from .pipeline.plan import RunPlan, plan_run
from .sources import build_source

log = logging.getLogger("isaaccapture.televiz.app")

#: How many of the newest poses the pose mailbox keeps for the join. The
#: join keeps at most this many unmatched images, so a longer history
#: could not find a partner anyway.
POSE_HISTORY = 16

#: Time allowed for destroying the display session, on top of the stages'
#: stop budget, before the shutdown watchdog ends the process.
SESSION_DESTROY_ALLOWANCE_S = 3.0

#: Wait for the headset as long as it takes: the runtime is up well before
#: the operator has the headset on.
WAIT_FOR_HEADSET = -1


def _on_jetson_orin() -> bool:
    """Whether this machine is a Jetson Orin, as the CloudXR runtime tells
    it, which also sees it from inside a container."""
    from isaaccapture.cloudxr.runtime import is_jetson_orin

    return is_jetson_orin()


def _check_composition(
    config: AppConfig, path, setting: str = "render.composition"
) -> None:
    """Refuse a headset run that the CloudXR runtime on a Jetson Orin cannot
    show, before that runtime is started. ``setting`` is the key the file
    sets the compositor with."""
    composition = config.render.composition
    if config.display.mode != "xr" or composition == "builtin":
        return
    if not _on_jetson_orin():
        return
    raise ConfigError(
        f"{path}: {setting} must be builtin on a Jetson Orin in the "
        f"headset mode. With {composition}, the CloudXR runtime there can exit "
        "when the headset connects, or show the plane black. Set "
        f"{setting}: builtin, and select H.264 as Video Codec in the "
        "CloudXR web client before you connect"
    )


def _cloudxr_runtime(args):
    """The CloudXR runtime the headset connects through, as a context:
    started here unless one is already serving or the command line says
    ``--no-launch-cloudxr-runtime``, and stopped on leaving if started."""
    from isaaccapture.cloudxr import CloudXRLauncher

    return CloudXRLauncher.launch_context(args)


def _cloudxr_env(config: AppConfig) -> Optional[dict]:
    """The runtime's variables as the config's ``display.cloudxr`` gives
    them, over the camera package's defaults. None without the key. Raises
    ConfigError for a variable that cannot be set there."""
    if config.display.cloudxr is None:
        return None
    try:
        return cameras.cloudxr_env().env_from_yaml({"cloudxr": config.display.cloudxr})
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _cloudxr_settings(config: AppConfig, args, keep: contextlib.ExitStack) -> None:
    """Hand the config's ``display.cloudxr`` to the runtime this run starts,
    as the file the launcher reads last: that outranks a variable exported
    in the shell. ``keep`` holds the file until the run is over."""
    env = _cloudxr_env(config)
    if env is None:
        return
    settings = cameras.cloudxr_env()
    if not args.launch_cloudxr_runtime:
        # Nothing is started, so nothing carries these to the runtime that
        # is already up.
        if env != settings.DEFAULT_ENV:
            log.warning(
                "display.cloudxr is not applied with --no-launch-cloudxr-runtime: "
                "set those variables where that runtime is started"
            )
        return
    if getattr(args, "cloudxr_env_config", None) is not None:
        return  # the command line names a file of its own, which wins
    folder = Path(keep.enter_context(tempfile.TemporaryDirectory()))
    args.cloudxr_env_config = str(settings.write_env_file(env, folder / "cloudxr.env"))
    args.cloudxr_env_written = str(folder)
    # A runtime that is already serving keeps its own settings. The launcher
    # then names this file and the variables that differ, so say whose it is.
    log.info(
        "display.cloudxr goes to the CloudXR runtime as %s", args.cloudxr_env_config
    )


def _drop_cloudxr_settings(args) -> None:
    """Remove the settings file this run wrote. For the exit that closes
    nothing: the launcher read the file when it started the runtime."""
    written = getattr(args, "cloudxr_env_written", None)
    if written is not None:
        shutil.rmtree(written, ignore_errors=True)


@contextlib.contextmanager
def _signals_interrupt():
    """While the main thread waits inside native code for the headset,
    SIGTERM ends the wait as Ctrl-C does: both raise KeyboardInterrupt."""

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    handled = (
        (signal.SIGINT, signal.SIGTERM)
        if threading.current_thread() is threading.main_thread()
        else ()
    )
    previous = {signum: signal.signal(signum, interrupt) for signum in handled}
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def _make_session(config: AppConfig, wait_s: int = WAIT_FOR_HEADSET):
    """Create the XR VizSession, waiting ``wait_s`` seconds for the headset
    to connect: negative waits until it does, 0 fails at once."""
    import isaaccapture.viz as viz

    from .render.controller_actions import required_extensions_for_controllers

    session_cfg = viz.VizSessionConfig()
    session_cfg.mode = viz.DisplayMode.kXr
    session_cfg.xr_system_wait_seconds = wait_s
    # Controller input needs the tracker's extensions on the XrInstance at
    # creation. The list is empty when the config binds nothing or deviceio
    # is unavailable, and the app then runs without controllers.
    exts = required_extensions_for_controllers() if config.bindings.any_bound else []
    if exts:
        session_cfg.required_extensions = exts
    session_cfg.app_name = "televiz"
    try:
        session = viz.VizSession.create(session_cfg)
    except RuntimeError as exc:
        if not exts or "extension" not in str(exc).lower():
            raise
        # A runtime that lacks them refuses the session at once, before any
        # wait for the headset: without them the app runs as it does
        # without controllers. That attempt has the whole wait, and its
        # failure is the one reported.
        session_cfg.required_extensions = []
        session = viz.VizSession.create(session_cfg)
        log.warning(
            "controller input disabled: the runtime gave no session with the "
            "controller extensions (%s)",
            exc,
        )
    _require_same_gpu(session)
    return session


def _require_same_gpu(session) -> None:
    """The stages allocate on CuPy's current device, and their frames are
    shared with the session's GPU. Sharing across two GPUs faults the
    driver, so a mismatch stops the app here."""
    import cupy

    stages_device = cupy.cuda.Device().id
    if session.cuda_device_id != stages_device:
        display_device = session.cuda_device_id
        session.destroy()
        raise RuntimeError(
            f"the display is on CUDA device {display_device} and the camera "
            f"stages on device {stages_device}; set CUDA_VISIBLE_DEVICES to "
            "the display's GPU"
        )


def _make_window(config: AppConfig):
    """The desktop window and the camera its mouse moves."""
    from .render.window_view import DesktopWindow, OrbitCamera

    display = config.display
    camera = OrbitCamera(
        display.window_width, display.window_height, display.window_fov_deg
    )
    # A drawn camera's renderer takes an EGL context of its own.
    entry = config.source.camera
    drawn = entry.get("type") == "synthetic" and entry.get("scene") is not None
    return DesktopWindow(camera, Mailbox("window_images"), egl_only=drawn)


def build_pipeline(config: AppConfig, session=None, window=None) -> Pipeline:
    """Wire the mailboxes and stages: camera -> tracker -> view. The view
    is the headset's with a ``session``, the desktop's with a ``window``."""
    frames = Mailbox("stereo_frames")
    # The IMU is read for the gravity alignment only.
    imu = config.pose.type != "none" and config.corrections.gravity_align_s > 0
    stages = [build_source(config.source, frames, imu=imu)]

    pose = None
    if config.pose.type != "none":
        from .stages import build_pose_stage

        # Poses are joined to images by exact timestamp, by a consumer that
        # polls. A short history lets it still find a pose that a later one
        # has replaced, as when two frames arrive in a burst.
        pose = Mailbox("pose_samples", history_size=POSE_HISTORY)
        stages.append(
            build_pose_stage(config.pose, frames, pose, corrections=config.corrections)
        )

    if session is not None:
        from .render.quad_stage import QuadRenderStage
        from .render.viewpoint import Viewpoint

        # Controller input rides the display's own OpenXR session. Any
        # failure leaves the app without controller input and otherwise
        # unaffected. A config that binds nothing opens no controller.
        controller = None
        if config.bindings.any_bound:
            try:
                from .render.controller_actions import ControllerActions

                controller = ControllerActions(
                    session, config.bindings, deadzone=config.controls.deadzone
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("controller input disabled: %s", exc)

        viewpoint = Viewpoint(config.viewpoint, controller=controller, pose_in=pose)
        stages.append(
            QuadRenderStage(
                session,
                frames,
                pose,
                viewpoint,
                placement=config.placement,
                controls=config.controls,
                stereo=config.render.stereo,
                composition=config.render.composition,
                # The head latch uses the same key, so both agree on the
                # anchor by construction.
                anchor_eye=config.viewpoint.anchor_eye,
            )
        )
    elif window is not None:
        from .render.viewpoint import Viewpoint
        from .render.window_view import WindowQuadStage

        stages.append(
            WindowQuadStage(
                frames,
                pose,
                Viewpoint(config.viewpoint, pose_in=pose),
                window.camera,
                window.images,
                placement=config.placement,
                anchor_eye=config.viewpoint.anchor_eye,
            )
        )
    return Pipeline(stages, stop_timeout_s=config.pipeline.stop_timeout_s)


#: A space this soon after the last is the same press, still held.
SPACE_REPEAT_S = 0.3


class _HeldKey:
    """Tells the repeats of a held key from a new press. A terminal sends
    no key-up: a held space arrives about thirty times a second, and each
    recenter starts the tracker over."""

    def __init__(self, clock=time.monotonic) -> None:
        self._clock = clock
        self._last: Optional[float] = None

    def repeats(self) -> bool:
        """Whether the key that arrived now follows the last too soon to
        be a press of its own."""
        now = self._clock()
        held = self._last is not None and now - self._last < SPACE_REPEAT_S
        self._last = now
        return held


def _on_tty_key(ch: str) -> None:
    """One key typed in the run terminal: space recenters."""
    from .pipeline.actions import ACTIONS, SOURCE_TTY_KEY, Action

    if ch == " ":
        ACTIONS.post(Action.RECENTER, SOURCE_TTY_KEY)


def _foreground_terminal() -> Optional[int]:
    """stdin's descriptor when it is a terminal that this process is in
    the foreground of, else None. A background job that changes its
    terminal is stopped (SIGTTOU)."""
    try:
        if not sys.stdin.isatty():
            return None
        fd = sys.stdin.fileno()
        if os.getpgrp() == os.tcgetpgrp(fd):
            return fd
    except (AttributeError, OSError, ValueError):
        return None  # stdin is closed, or is not a file
    log.info("recenter: not in the foreground of this terminal, so its key is off")
    return None


def _install_recenter_inputs():
    """The recenter input with a fixed key, alongside the controller
    binding: space in the run terminal, when stdin is one and the run is in
    its foreground. It posts a RECENTER action (pipeline/actions.py).
    Returns what puts the terminal back as it was; that also runs at
    interpreter exit."""
    fd = _foreground_terminal()
    if fd is None:
        return lambda: None
    import atexit
    import termios
    import tty

    def restore() -> None:
        if _foreground_terminal() == fd:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)

    try:
        saved = termios.tcgetattr(fd)
        atexit.register(restore)
        tty.setcbreak(fd)  # a bare keypress acts without Enter
    except (termios.error, OSError) as exc:
        # The key is a convenience: the run goes on without it.
        log.warning("recenter: this terminal's key is off: %s", exc)
        return lambda: None

    def _read_keys() -> None:
        spaces = _HeldKey()
        while True:
            ch = sys.stdin.read(1)
            if not ch:
                return  # the end of the input
            if ch == " " and spaces.repeats():
                continue
            _on_tty_key(ch)

    threading.Thread(target=_read_keys, name="tty-recenter", daemon=True).start()
    log.info(
        "recenter: space in this terminal, or a controller button the config binds"
    )
    return restore


def _apply_setup_records() -> None:
    """Take what the setup script recorded for this environment, before CuPy
    compiles anything: the CUDA Toolkit, where CuPy cannot find it."""
    try:
        cameras.setup_records().apply_recorded_cuda_path()
    except ImportError:
        pass  # the config check names the missing camera package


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
        description=(
            "Camera views for an XR headset or a desktop window: the stabilized "
            "view of one stereo camera, or the fixed view of a camera list."
        ),
    )
    parser.add_argument("config", type=Path, help="YAML config file")
    parser.add_argument(
        "--mode",
        choices=("xr", "window", "none"),
        default=None,
        help="Override display.mode from the config.",
    )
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
    parser.add_argument(
        "--max-runtime",
        type=float,
        default=None,
        metavar="S",
        help="Stop after S seconds.",
    )
    parser.add_argument("--verbose", action="store_true", help="Debug logging.")
    parser.add_argument(
        "--xr-wait",
        type=int,
        default=WAIT_FOR_HEADSET,
        metavar="S",
        help="In xr mode, wait S seconds for the headset to connect. "
        "Negative waits until it does (the default); 0 fails at once.",
    )
    from isaaccapture.cloudxr import CloudXRLauncher

    CloudXRLauncher.add_launcher_arguments(parser)
    args = parser.parse_args(argv)
    if args.stats is not None and not args.stats > 0:
        parser.error("--stats takes a time above 0")
    if args.max_runtime is not None and not args.max_runtime >= 0:
        parser.error("--max-runtime takes a time of 0 or above")
    _configure_logging(args.verbose)
    _apply_setup_records()

    try:
        plan = plan_run(args.config, display_mode=args.mode)
        if plan.tracked is not None and plan.listed is None:
            _check_composition(plan.tracked, args.config)
        elif plan.tracked is not None:
            # A camera list sets it in the camera's placement.
            name = plan.tracked.source.camera.get("name")
            _check_composition(
                plan.tracked, args.config, f"display.placements.{name}.compositor"
            )
    except ConfigError as exc:
        log.error("%s", exc)
        return 2
    if plan.tracked is None:
        return _show_untracked(plan, args, sys.argv[1:] if argv is None else argv)
    config = plan.tracked
    if plan.listed is not None:
        log.info("%s: %s", args.config, plan.reason)

    if config.pose.type == "cuvslam" and not planner.tracker_installed():
        # Said here, for the check and the run alike: the tracker's stage
        # would report it only once the headset is connected.
        log.error(
            "%s: this config runs the stabilized view, which needs cuVSLAM, "
            "and cuVSLAM is not installed; install it with `%s`",
            args.config,
            FETCH_COMMAND,
        )
        return 2

    if args.check:
        if config.display.mode == "xr":
            try:
                _cloudxr_env(config)  # refused here as the run would refuse it
            except ConfigError as exc:
                log.error("%s: %s", args.config, exc)
                return 2
        print(plan.reason)  # names the view, as a fixed-view check does
        print(config.describe())
        pipeline = build_pipeline(config, session=None)
        print("pipeline stages:", " -> ".join(s.name for s in pipeline.stages))
        if config.display.mode != "none":
            print(
                f"(display.mode {config.display.mode}: the view stage attaches "
                "at run time)"
            )
        print("check ok")
        return 0

    session = window = None
    # Left after the session is destroyed: the session lives in the runtime.
    runtime = contextlib.ExitStack()
    if config.display.mode == "xr":
        try:
            _cloudxr_settings(config, args, runtime)
        except ConfigError as exc:
            log.error("%s: %s", args.config, exc)
            runtime.close()
            return 2
        try:
            with _signals_interrupt():
                launcher = runtime.enter_context(_cloudxr_runtime(args))
                if launcher.owns_runtime:
                    log.info(
                        "CloudXR runtime started (WSS log: %s)", launcher.wss_log_path
                    )
                if args.xr_wait < 0:
                    log.info("waiting for the headset to connect; Ctrl-C stops")
                session = _make_session(config, args.xr_wait)
        except KeyboardInterrupt:
            log.info("stopped before the headset connected")
            runtime.close()
            return 0
        except RuntimeError as exc:  # no session: the message says why
            log.error("%s", exc)
            log.debug("no session", exc_info=True)
            runtime.close()
            return 1
        except BaseException:
            runtime.close()
            raise
    elif config.display.mode == "window":
        window = _make_window(config)
        try:
            window.open()
        except RuntimeError as exc:
            log.error("%s", exc)
            window.close()  # what a failed open had begun
            return 1

    try:
        return _run(config, args, session, window)
    finally:
        if window is not None:
            window.close()
        # Not reached after an unclean stop, which exits inside _run: the
        # runtime is then left up, like the session, under the stuck stage.
        runtime.close()


def _viewer_arguments(argv: list) -> list:
    """``argv`` without the options that are this example's alone. What is
    left is what the camera package's viewer takes: the config, ``--mode``,
    ``--xr-wait`` and the CloudXR launcher's."""
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--check", action="store_true")
    own.add_argument("--verbose", action="store_true")
    own.add_argument("--stats")
    own.add_argument("--max-runtime")
    return own.parse_known_args(argv)[1]


def _check_untracked(listed: dict, mode: str) -> None:
    """What the camera package's viewer checks of a camera list before it
    opens a camera, by its own code. Raises as the viewer does."""
    source = str(listed.get("source") or "local").lower()
    if source not in ("local", "rtp"):
        raise ValueError(f"source must be local|rtp, got {source!r}")
    # On an Orin the viewer refuses a headset run without the built-in
    # compositor, so the check refuses it too.
    cameras.check_display(listed, mode, is_orin=mode == "xr" and _on_jetson_orin())
    if mode == "xr":
        # A tracked list's display.cloudxr is checked as this example's own.
        cameras.cloudxr_env().env_from_yaml(listed.get("display") or {})


def _show_untracked(plan: RunPlan, args, argv: list) -> int:
    """Run a camera list none of whose cameras is tracked: the camera
    package's viewer shows it."""
    display = plan.listed.get("display") or {}
    mode = (args.mode or str(display.get("mode", "xr"))).lower()
    if mode == "none":
        log.error(
            "%s: %s, so the cameras are shown in the fixed view, and that "
            "takes a display: --mode xr or window",
            args.config,
            plan.reason,
        )
        return 2
    if mode not in ("xr", "window"):
        log.error("%s: display.mode must be xr|window, got %r", args.config, mode)
        return 2
    try:
        viewer = cameras.viewer()
        _check_untracked(plan.listed, mode)
    except ImportError as exc:
        log.error(
            "%s: the list is shown by the camera package, which cannot be "
            "imported here: run `%s` (the guide's 'Setup'): %s",
            args.config,
            cameras.INSTALL,
            exc,
        )
        return 2
    except (ValueError, TypeError, KeyError, SystemExit) as exc:
        log.error("%s: %s", args.config, exc)
        return 2
    if args.check:
        print(f"fixed view: {plan.reason}")
        print("shown by: the camera package's viewer")
        print("check ok (the viewer checks each camera's entry when it opens it)")
        return 0
    log.info("%s: fixed view: %s", args.config, plan.reason)
    if args.stats is not None:
        log.info("--stats is not used: the viewer prints a status of its own")
    limit_s = plan.max_runtime_s if args.max_runtime is None else args.max_runtime
    limit = None
    ignored = limit_s is not None and signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    if ignored:
        # A job started in the background by a script ignores Ctrl-C, and
        # would ignore the limit with it.
        signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        if limit_s is not None:
            # The viewer stops on Ctrl-C, so the limit is one sent to itself.
            # It runs from here, the start of the runtime and the wait for
            # the headset included. Started inside the try: a limit of 0
            # arrives before start() has returned.
            limit = threading.Timer(limit_s, os.kill, (os.getpid(), signal.SIGINT))
            limit.daemon = True
            limit.start()
        return viewer.main(_viewer_arguments(argv))
    except KeyboardInterrupt:
        # Before the viewer takes Ctrl-C over, as while the runtime starts.
        log.info("stopped")
        return 0
    except ValueError as exc:
        if not str(exc).startswith(cameras.MESSAGE_PREFIX):
            raise
        log.error("%s", exc)  # the viewer's word on the config
        return 2
    finally:
        # A viewer that ended on its own must not get the Ctrl-C later.
        if limit is not None:
            limit.cancel()
        if ignored:
            signal.signal(signal.SIGINT, signal.SIG_IGN)


def _destroy_session(session, pipeline) -> None:
    """Destroy the display session, after the inputs that ride on it: a
    stage whose thread never ran has not released its own."""
    if session is None:
        return
    for stage in pipeline.stages if pipeline is not None else ():
        release = getattr(stage, "release_inputs", None)
        if release is not None:
            release()
    session.destroy()


def _put_back(restore_terminal) -> None:
    """Run what puts the terminal back as it was, if anything changed it."""
    if restore_terminal is not None:
        try:
            restore_terminal()
        except Exception:  # noqa: BLE001 - the terminal is gone
            pass


def _run(config: AppConfig, args, session, window) -> int:
    """Run the pipeline, and destroy the session once no stage can be
    inside it."""
    pipeline = None
    try:
        pipeline = build_pipeline(config, session=session, window=window)
        restore_terminal = None
        if config.display.mode != "none":
            restore_terminal = _install_recenter_inputs()
    except BaseException:
        # No stage has started, so none is inside the session. Its destroy
        # is native code all the same, so it gets a deadline of its own.
        if session is not None:
            cleanup = ShutdownWatchdog(SESSION_DESTROY_ALLOWANCE_S)
            cleanup.arm()
            try:
                _destroy_session(session, pipeline)
            finally:
                cleanup.cancel()
        raise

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
    watchdog = ShutdownWatchdog(pipeline.stop_timeout_s + SESSION_DESTROY_ALLOWANCE_S)

    def begin_shutdown() -> None:
        # The watchdog ends a shutdown that hangs without running an exit
        # handler, so the terminal is put back before anything is stopped.
        watchdog.arm()
        _put_back(restore_terminal)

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
                on_shutdown=begin_shutdown,
                main_thread_work=window.tick if window is not None else None,
            )
        except Exception as exc:  # noqa: BLE001
            if pipeline.last_stop_clean is not False:
                # With no stage left that could be inside the session, it
                # is destroyed here: main closes the runtime it lives in.
                if not any(s.running for s in pipeline.stages):
                    # A start that failed shut nothing down: begin here.
                    begin_shutdown()
                    _destroy_session(session, pipeline)
                raise
            # Raising past a stage that did not stop would end in the
            # interpreter's join on its thread.
            log.error("the run failed, and a stage failed to stop: %s", exc)
            stopped_clean = False

        if session is not None:
            if stopped_clean:
                _destroy_session(session, pipeline)
            else:
                # A wedged stage may still be inside a session or layer
                # call; destroying the session under it is a use-after-free.
                log.warning("skipping session.destroy(): a stage failed to stop")
        if not stopped_clean:
            # Stage threads are not daemons, so a normal return would block
            # in the interpreter's join on the wedged one. This exit runs
            # no exit handler, so the terminal is put back here.
            _put_back(restore_terminal)
            _drop_cloudxr_settings(args)
            logging.shutdown()
            os._exit(1)
        return 0 if pipeline.failed_stage is None else 1
    finally:
        # Reached when the cleanup returned or raised. A hang is the
        # watchdog's case.
        watchdog.cancel()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
