# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind observation to the selected Lab recorder without replacing its loop."""

import importlib
import importlib.util
from pathlib import Path
import sys


def load_recorder(lab, argv):
    implementation = (
        lab / "source/isaaclab_teleop/isaaclab_teleop/entrypoints/record_demos.py"
    )
    if implementation.is_file():
        native = importlib.import_module("isaaclab_teleop.entrypoints.record_demos")
        if Path(native.__file__).resolve() != implementation.resolve():
            raise RuntimeError("Native recorder is outside the selected Lab checkout")
        return native, implementation, lambda: native.run_record_demos_cli(argv)
    script = lab / "scripts/tools/record_demos.py"
    sys.argv = [str(script), *argv]
    spec = importlib.util.spec_from_file_location("synthetic_xr_record_demos", script)
    native = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = native
    spec.loader.exec_module(native)
    return native, script, native.main


def observe_environment_creation(native, observe):
    if hasattr(native, "create_environment"):
        original = native.create_environment

        def create(cfg):
            env = original(cfg)
            observe(env, cfg)
            return env

        native.create_environment = create
    else:
        # Public Lab creates and unwraps its environment before entering this loop.
        original = native.run_simulation_loop

        def run(env, *args, **kwargs):
            observe(env, env.cfg)
            return original(env, *args, **kwargs)

        native.run_simulation_loop = run
