<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Building the Python wheel with pip

The root [pyproject.toml](../../../pyproject.toml) exposes `isaaccapture` through the
[scikit-build-core](https://scikit-build-core.readthedocs.io/) backend, which drives
the same top-level [CMakeLists.txt](../../../CMakeLists.txt) as the classic CMake
flow. The two coexist. CI uses the classic flow to stage the package and produce
`install/wheels/` and the released wheels.

For the install commands, see
[Install directly from source with pip](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#alternative-install-directly-from-source-with-pip).
For the separate build directories per interpreter, see the
[build directory layout](../../../cmake/README.md#build-directory-layout-and-per-python-version-builds).

## How the pip build differs from the classic flow

- **Full build.** `BUILD_EXAMPLES`, `BUILD_TESTING`, and `BUILD_PLUGINS` stay
  at their CMake defaults. A `pip install` builds the full default target — extensions,
  examples, C++ tests, and plugins (a plugin without its SDK skips gracefully). It
  installs only the `isaacteleop_wheel` and `isaacteleop_binaries` components,
  so C++ library/header install rules do not leak into the wheel.
- **clang-format is optional.** Wheel builds disable the formatting gate, so
  `pip install` does not require `clang-format-14`. To enforce formatting,
  pass `-Ccmake.define.ENABLE_CLANG_FORMAT_CHECK=ON` to `pip install`.
- **All executables on PATH.** Every executable built from `src/` and
  `examples/` — example programs, C++ test binaries, plugin tools
  (`oxr_simple_api_demo`, `se3_printer`, `schema_tests`, …) — is installed
  into the venv's `bin/` (the wheel's scripts scheme, see the executable-install
  loop in the root `CMakeLists.txt`), so they are on `PATH` once the venv is
  active. They statically link the teleop core libraries, so they are
  self-contained. Shared libraries (Python extension modules, plugin `.so`) are
  not executables and are **not** placed in `bin/`.
- **ABI.** Extensions are compiled against the interpreter that runs the build
  (so the wheel's ABI tag matches) and against NumPy 2.x, so a single wheel works
  with both NumPy 1.x and 2.x at runtime.
- **No type stubs.** The pip-built wheel omits the `.pyi` stubs that the classic
  and released wheels ship (stub generation shells out to `uv`, which is not
  guaranteed inside pip's build isolation). Imports and runtime behavior are
  unaffected.
- **Version.** The pip-facing version is derived from the `VERSION` file as
  `MAJOR.MINOR+local` — the same value the classic flow produces for a
  non-CI/local build. The pip path is a from-source/dev build, so it is always
  tagged `+local`. The git-aware release versioning (tags, `a1` / `rc1` /
  `.devN` labels) stays with the classic flow via
  [cmake/IsaacTeleopVersion.cmake](../../../cmake/IsaacTeleopVersion.cmake).

## Editable installs and iterating on pure-Python subpackages

An editable install (`pip install -e .`) never recompiles on import. Pure-Python
subpackages resolve straight to `src/python/isaaccapture/`, so edits **take effect
live** — a fresh interpreter is enough.

Compiled extensions are the exception: `.so`/`.pyd` still come from the CMake
build tree, so C++ changes need a `cmake --build` (or a re-run of
`pip install -e .`) first.

## Retargeter extras

`retargeters-lite` installs only SciPy. The full `retargeters` extra adds
dex-retargeting and PyTorch, which `DexHandRetargeter` and `DexBiManualRetargeter`
need, and Pinocchio, which `JointStateRetargeter` needs for `mode="ee_pose"`.
