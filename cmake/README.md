<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Isaac Capture build system

For the prerequisites, build commands, tests and installation steps, see
[Build from Source](https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html).

## Build options

The root [CMakeLists.txt](../CMakeLists.txt) and [SetupPython.cmake](SetupPython.cmake)
define the CMake options.

### Common CMake Options

| Option | CMake flag | Default / Notes |
| --- | --- | --- |
| **Build type** | `CMAKE_BUILD_TYPE` | `Release` or `Debug` |
| **Install prefix** | `CMAKE_INSTALL_PREFIX` | `./install` |

### Common Isaac Capture Options

| Option | CMake flag | Default / Notes |
| --- | --- | --- |
| **Examples** | `BUILD_EXAMPLES` | `ON` |
| **Python bindings** | `BUILD_PYTHON_BINDINGS` | `ON` |
| **Python version** | `ISAAC_TELEOP_PYTHON_VERSION` | `3.11` (3.11, 3.12, or 3.13) |
| **Testing** | `BUILD_TESTING` | `ON`. Enables CTest and Catch2 |
| **Clang-format check** | `ENABLE_CLANG_FORMAT_CHECK` | `ON` on Linux |
| **Visualization module** | `BUILD_VIZ` | Automatically `ON` when Vulkan and the CUDA Toolkit are detected, else `OFF`. Force with `-DBUILD_VIZ=ON` / `-DBUILD_VIZ=OFF`. (Most users don't need this — `pip install isaaccapture` already ships the compiled `isaaccapture.viz` module.) |

### Plugin Specific Options

| Option | CMake flag | Default / Notes |
| --- | --- | --- |
| **Plugins master switch** | `BUILD_PLUGINS` | `ON` |
| **OAK camera plugin** | `BUILD_PLUGIN_OAK_CAMERA` | `OFF`. When `ON`, builds DepthAI v3.x and pulls its dependencies through vcpkg, so it also needs `CMAKE_TOOLCHAIN_FILE` on a fresh build directory. See [OAK camera](https://nvidia.github.io/IsaacCapture/main/device/cameras/oak.html). |
| **Teleop ROS2 example only** | `BUILD_EXAMPLE_TELEOP_ROS2` | `OFF`. When `ON`, only `examples/integrations/teleop_ros2` (e.g. Docker) |

## Project structure

The layout below reflects the actual `CMakeLists.txt` hierarchy (root `CMakeLists.txt` and `src/core/CMakeLists.txt`).

```text
IsaacCapture/
├── CMakeLists.txt              # Top-level: deps, core, examples, plugins, etc.
├── cmake/
│   ├── DepthAIVcpkgManifest.cmake  # OAK/DepthAI vcpkg manifest (pre-project)
│   ├── SetupPython.cmake       # BUILD_PYTHON_BINDINGS, uv-managed Python
│   ├── ClangFormat.cmake       # clang_format_check / clang_format_fix
│   └── ...
├── deps/
│   ├── CMakeLists.txt          # Adds third_party
│   ├── third_party/CMakeLists.txt  # FetchContent: OpenXR, yaml-cpp, pybind11, etc.
│   └── cloudxr/                # CloudXR (CI / optional)
├── src/core/
│   ├── CMakeLists.txt          # Core options, subdirs in dependency order
│   ├── schema/                 # FlatBuffer schemas and generated code
│   ├── oxr_utils/              # Header-only OpenXR utilities
│   ├── plugin_manager/         # Plugin manager (C++ and Python)
│   ├── oxr/                    # OpenXR session management (C++ and Python)
│   ├── pusherio/               # PusherIO (depends on oxr)
│   ├── deviceio/               # Device I/O library (C++ and Python)
│   ├── mcap/                   # MCAP recording (depends on deviceio)
│   ├── retargeting_engine/     # Retargeting (Python)
│   ├── retargeting_engine_ui/  # Retargeting UI (Python)
│   ├── teleop_session_manager/ # Teleop session manager (Python)
│   ├── cloudxr/                # CloudXR runtime helper (Python)
│   └── python/                 # Python wheel packaging (when BUILD_PYTHON_BINDINGS=ON)
├── src/python/isaaccapture/
│   └── ovxr_session_manager/   # OVXR session ownership and presentation
├── src/plugins/                # Built when BUILD_PLUGINS=ON
│   ├── plugin_utils/
│   ├── controller_synthetic_hands/
│   ├── generic_3axis_pedal/
│   ├── manus/
│   ├── oak/                    # When BUILD_PLUGIN_OAK_CAMERA=ON
|   └── haptikos/
├── tests/python/core/
│   └── ovxr_session_manager/   # OVXR session and presentation tests
└── examples/
    ├── oxr/                    # OpenXR examples (C++ and Python)
    ├── retargeting/
    ├── teleop_session_manager/
    ├── integrations/
    │   └── teleop_ros2/
    ├── schemaio/
    └── native_openxr/
```

## CMake integration

The project uses a modern CMake target-based approach. Libraries export namespaced
alias targets (e.g. `oxr::oxr_core`, `deviceio::deviceio_session`, `isaacteleop_schema`)
and propagate include directories. These targets exist only in the build tree.
`cmake --install` installs no Isaac Capture headers or CMake package config files.
See the respective `CMakeLists.txt` in [src/core](../src/core) and under
[examples/](../examples/) for target names and usage.

### Configure, build and install

1. Fetch dependencies (OpenXR SDK, yaml-cpp, pybind11, FlatBuffers, MCAP, and
   optionally Catch2 for tests) via FetchContent in [deps/third_party/CMakeLists.txt](../deps/third_party/CMakeLists.txt).
2. Build core C++ libraries (schema, oxr_utils, plugin_manager, oxr, pusherio,
   deviceio, mcap, etc.) and Python bindings.
3. Build the Python wheel.
4. Build examples (if enabled).
5. Install to `./install` (default prefix set in root `CMakeLists.txt`).

[ClangFormat.cmake](ClangFormat.cmake) uses **clang-format-14** for consistent
results across distributions. `clang_format_check` verifies formatting (part of
`ALL` on Linux) and `clang_format_fix` applies formatting in place.

## Build directory layout and per-Python-version builds

A CMake binary directory holds exactly one configured Python version — the
interpreter and ABI are baked into `CMakeCache.txt` and into the build venv. The
two build paths therefore never share a directory.

- **classic CMake** → whatever you pass to `-B`, `build/` by convention.
  `ISAAC_TELEOP_PYTHON_VERSION` selects the interpreter (default `3.11`), and
  changing it on an existing tree is rejected with an error rather than silently
  reusing the old one — delete the tree to switch versions.

- **pip / scikit-build-core** → `build-wheel/<cache-tag>/` (e.g.
  `build-wheel/cpython-311/` or `build-wheel/cpython-312/`), set by `build-dir` in
  [pyproject.toml](../pyproject.toml) and chosen automatically per interpreter,
  keyed off `sys.implementation.cache_tag`. The tree is kept instead of using a
  temporary directory, so re-installs are incremental. It lives outside `build/`
  so `pip install` and a classic `cmake -B build` never collide, and `rm -rf build`
  leaves the incremental wheel tree intact.

`build/` and `build-wheel/` are gitignored.

## Output locations

After a successful build and install, these locations are relative to your build directory.

- **C++ libraries:** `src/core/` (and under each module)
- **Examples (binaries):** under `examples/` (e.g. `examples/oxr/cpp/`)
- **Installed files:** `install/` (or your `CMAKE_INSTALL_PREFIX`)

  - Wheels: `install/wheels/`
  - Plugins: `install/plugins/`
  - Examples: `install/examples/`
  - `install/lib/`, `install/include/`, and `install/share/` hold fetched third-party
    dependencies, such as the OpenXR loader and MuJoCo (`libisaacteleop_mujoco.so`). When the
    MANUS or Haptikos plugin is built, `install/lib/` also holds its vendor SDK libraries and
    the MANUS plugin's `libIsaacTeleopPluginsManus.so`, and `install/bin/` holds
    `manus_hand_tracker_printer`.

## Reference

- Root build and options — [CMakeLists.txt](../CMakeLists.txt)
- Core modules and options — [src/core/CMakeLists.txt](../src/core/CMakeLists.txt)
- Dependencies — [deps/third_party/CMakeLists.txt](../deps/third_party/CMakeLists.txt)
- Python and uv — [cmake/SetupPython.cmake](SetupPython.cmake)
- OAK/DepthAI vcpkg manifest — [cmake/DepthAIVcpkgManifest.cmake](DepthAIVcpkgManifest.cmake)
- CI (Ubuntu, matrix build_type/python_version/arch) — [build-ubuntu.yml](../.github/workflows/build-ubuntu.yml)

CI installs the packages a default build uses, plus packages for jobs a default
build does not run — Televiz (`libvulkan-dev`), the wheel SBOM collector, the
OAK camera plugin and coverage. A default build does not need those.
