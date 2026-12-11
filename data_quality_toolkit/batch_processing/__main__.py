# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""``episode-batch``: list processes, run them over a tree of recordings, resume an interrupted run."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ..sdk.config import Configuration, resolve_configuration
from ..sdk.errors import ValidationError
from ..sdk.profile import Profile
from .app import (
    EXIT_OK,
    EXIT_USAGE,
    RunSettings,
    freeze_configuration,
    resume_run,
    saved_configuration,
    saved_profile,
    start_run,
)
from .processes import default_registry
from .registry import Registry


def _parse_options(items: Sequence[str]) -> dict[str, dict[str, str]]:
    """Turn ``process.option=value`` arguments into per-process option overrides."""
    overrides: dict[str, dict[str, str]] = {}
    for item in items:
        name, equals, value = item.partition("=")
        process, dot, option = name.partition(".")
        if not (process and option and dot and equals):
            raise ValueError(f"--option must look like process.option=value, got {item!r}")
        overrides.setdefault(process, {})[option] = value
    return overrides


def _build_parser() -> argparse.ArgumentParser:
    """The command-line grammar."""
    parser = argparse.ArgumentParser(prog="episode-batch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("processes", help="list the available criteria, gates and processes")
    run = commands.add_parser("run", help="scan a path and run the selected processes")
    run.add_argument("source", type=Path, help="a recordings tree, one episode, or a collection manifest")
    run.add_argument("--process", action="append", required=True, help="a target process (repeatable)")
    run.add_argument("--option", action="append", default=[], help="process.option=value (repeatable)")
    run.add_argument("--run-id", help="name the run instead of using the start time")
    run.add_argument(
        "--profile",
        type=Path,
        help="a benchmark directory (or its profile.json) with per-gate files, or a legacy profile JSON",
    )
    resume = commands.add_parser("resume", help="finish an interrupted run")
    resume.add_argument("run_id")
    for sub in (run, resume):
        sub.add_argument("--work-dir", type=Path, required=True, help="where run state and products are kept")
        sub.add_argument("--workers", type=int, default=2, help="jobs to run at once")
        sub.add_argument("--retries", type=int, default=0, help="extra attempts for a job that raises")
    return parser


def _list_processes(registry: Registry) -> str:
    """One block per process: its prerequisites, options and outputs."""
    blocks = []
    for name in registry.names():
        d = registry.get(name)
        options = ", ".join(f"{k}={v!r}" for k, v in d.options.items()) or "none"
        blocks.append(
            f"{name}\n  {d.description}\n  requires: {', '.join(d.requires) or 'none'}\n"
            f"  outputs: {', '.join(d.outputs) or 'none'}\n  options: {options}\n  needs GPU: {d.needs_gpu}"
        )
    return "\n".join(blocks)


def _with_absolute_robot_profile(profile: Profile) -> Profile:
    """The profile with ``joint_quality.robot_profile`` made absolute, so a resume elsewhere finds it."""
    settings = profile.joint_quality
    if not settings or not isinstance(settings.get("robot_profile"), str):
        return profile
    return replace(
        profile, joint_quality={**settings, "robot_profile": str(Path(settings["robot_profile"]).resolve())}
    )


def main(argv: Sequence[str] | None = None, registry: Registry | None = None) -> int:
    """Entry point; returns the process exit status."""
    args = _build_parser().parse_args(argv)
    if args.command == "processes":
        print(_list_processes(registry or default_registry()))
        return EXIT_OK
    settings = RunSettings(args.workers, args.retries)
    if args.command == "resume":
        try:
            frozen = saved_configuration(args.run_id, args.work_dir)
            saved = saved_profile(args.run_id, args.work_dir)
            registry = registry or default_registry(frozen or (Profile.from_json(saved) if saved else None))
        except ValidationError as exc:
            print(exc, file=sys.stderr)
            return EXIT_USAGE
        code, message = resume_run(args.run_id, args.work_dir, registry, settings=settings)
    else:
        try:
            overrides = _parse_options(args.option)
            configuration = resolve_configuration(args.profile) if args.profile else None
            if configuration is not None:
                if configuration.legacy is not None:
                    configuration = Configuration.from_profile(_with_absolute_robot_profile(configuration.legacy))
                # Frozen into --work-dir before start_run's overlap checks, so a rejected run leaves these files
                # behind. Left as is: they are harmless (a later run with the same configuration reuses them) and
                # moving the freeze into start_run would change how start_run and resume find the configuration.
                configuration = freeze_configuration(configuration, args.work_dir)
        except (ValueError, ValidationError, OSError) as exc:
            print(exc, file=sys.stderr)
            return EXIT_USAGE
        legacy = configuration.legacy if configuration is not None else None
        registry = registry or default_registry(configuration)
        code, message = start_run(
            args.source,
            args.work_dir,
            args.process,
            registry,
            overrides=overrides,
            run_id=args.run_id,
            settings=settings,
            profile=legacy.to_json() if legacy else None,
            configuration=configuration if configuration is not None and legacy is None else None,
        )
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
