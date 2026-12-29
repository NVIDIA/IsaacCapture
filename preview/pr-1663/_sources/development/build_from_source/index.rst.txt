.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Build from Source
=================

Build Isaac Capture from source for the core libraries, plugins and examples.
These steps follow the project's CMake configuration and the
:code-file:`Ubuntu CI workflow <.github/workflows/build-ubuntu.yml>`.

.. contents:: Steps
   :local:
   :depth: 1

.. admonition:: Next Steps

   - To build and serve the **WebXR client** locally, see :doc:`webxr`.

Prerequisites
-------------

- **CMake** 3.24 or higher (Ubuntu 22.04's apt ``cmake`` is 3.22 — install a newer one
  from `Kitware's APT repository <https://apt.kitware.com/>`_ or with ``pip install cmake``).
  A Release wheel with its contents SBOM needs 3.27 for ``cmake_file_api()``,
  which queries the CMake file API.
- **C++20** compatible compiler
- **Python** 3.11, 3.12, or 3.13 (default 3.11)
- **uv** for Python dependency management and managed Python
- **Internet connection** for downloading dependencies via CMake FetchContent

.. note::

   **Visualization is optional.** ``pip install isaaccapture`` already includes
   the compiled visualization module. For source builds, CMake enables it by
   default only if it finds both of these prerequisites:

   - **Vulkan headers and loader** — ``libvulkan-dev`` on Linux, the LunarG SDK on Windows.
   - **CUDA Toolkit** (cudart at link time) — ``nvidia-cuda-toolkit`` or the official NVIDIA installer.

   Check ``-- BUILD_VIZ: <ON|OFF> (Vulkan=... CUDAToolkit=...)`` for missing prerequisites.
   A core-only build still configures without them.

   With visualization enabled, you also need **glslangValidator** to compile shaders
   to SPIR-V (``glslang-tools`` on Linux, ``brew install glslang`` on macOS, included
   in the Vulkan SDK on Windows). On Linux, GLFW's Wayland backend needs
   **wayland-scanner** (``libwayland-dev``) and **xkbcommon >= 0.5.0** (``libxkbcommon-dev``).
   These additional tools do not affect the default. Configuration fails and names
   any that are missing. Pass ``-DGLFW_BUILD_WAYLAND=OFF`` to use X11 only.
   See the visualization override in the :code-file:`build option tables <cmake/README.md>`.

.. _one-time-setup:

One time setup
--------------

Install build tools and dependencies, such as CMake and clang-format. On **Ubuntu**, install
the packages a default build uses:

.. code-block:: bash

   sudo apt-get update
   sudo apt-get install -y build-essential cmake clang-format-14 ccache patchelf pkg-config glslang-tools \
       libegl-dev libwayland-dev libx11-dev libxcursor-dev libxext-dev libxi-dev \
       libxinerama-dev libxkbcommon-dev libxrandr-dev

Before fetching C++ dependencies, CMake checks for most of these packages. If
one is missing, it stops and prints the ``apt-get install`` line for it.
The :code-file:`CMake reference <cmake/README.md>` lists the additional jobs
that need packages beyond the default build.

On Ubuntu aarch64, SOMA examples also need BLAS and LAPACK development libraries to build
``cholespy`` from source:

.. code-block:: bash

   sudo apt-get install -y libopenblas-dev

Install the runtime dependencies for teleoperation over USB:

.. code-block:: bash

   # adb — required for OOB teleop (``--setup-oob``) to talk to the headset over USB.
   # coturn — required for USB-local mode (``--usb-local``). It runs a local TURN server
   #          so WebRTC ICE can relay traffic from the headset to the CloudXR backend
   #          over the USB cable.
   sudo apt-get install -y android-tools-adb coturn

Our build system uses `uv`_ for Python version and dependency management. Install `uv`_ if not already installed:

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh

The installer drops ``uv`` in ``~/.local/bin``, which is not on ``PATH`` in most shells. Add it for
the current shell — and to your ``~/.bashrc`` to make it stick — or every ``uv`` command below
fails with ``uv: command not found``:

.. code-block:: bash

   export PATH="$HOME/.local/bin:$PATH"

.. note::
   While the build system uses `uv`_, the final Python packages can be installed via any Python package manager
   such as `pip <https://pip.pypa.io/>`_ or `conda <https://conda.io/>`_.

1. Clone the repository
-----------------------

.. code-block:: bash

   git clone https://github.com/NVIDIA/IsaacCapture.git
   cd IsaacCapture

.. note::
   Dependencies (OpenXR SDK, pybind11, yaml-cpp) are automatically downloaded
   during CMake configuration using FetchContent. No manual dependency installation or
   git submodule initialization is required.

Pre-download CloudXR SDK (Optional)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Skip this step for the default build.
:code-file:`CMakeLists.txt <src/core/cloudxr/python/CMakeLists.txt>` downloads the
CloudXR SDK automatically with
:code-file:`download_cloudxr_runtime_sdk.sh <scripts/download_cloudxr_runtime_sdk.sh>`.

Sometimes NVIDIA might share early access CloudXR SDKs with you. In that case, you may get
tarballs such as:

- ``CloudXR-<version-for-runtime-sdk>-Linux-<arch>-sdk.tar.gz`` (CloudXR Runtime SDK)
- ``CloudXR-exp-<version-for-runtime-sdk>-Linux-<arch>-sdk.tar.gz`` (experimental
  runtime, needed for Jetson Orin support until the default runtime covers those
  platforms). See :doc:`/development/visualization`.
- ``nvidia-cloudxr-<version-for-web-sdk>.tgz`` (CloudXR Web SDK)

You can place them in the :code-dir:`deps/cloudxr/` directory and update the ``deps/cloudxr/.env``
file to locally override the default version defined in :code-file:`deps/cloudxr/.env.default`,
setting the runtime and web SDK versions respectively:

.. code-block:: bash

   CXR_RUNTIME_SDK_VERSION=<version-for-runtime-sdk>
   CXR_WEB_SDK_VERSION=<version-for-web-sdk>

The experimental runtime is packaged into the wheel as ``isaaccapture.cloudxr_exp`` by default
(``ENABLE_CLOUDXR_EXP_BUNDLE=ON``). Pass ``-DENABLE_CLOUDXR_EXP_BUNDLE=OFF`` to skip it.
Select it at runtime with ``ISAAC_TELEOP_CLOUDXR_EXP``.
See :ref:`dedicated-cloudxr-runtime`.

2. CMake: Configure and build
-----------------------------

From the project root:

.. code-block:: bash

   cmake -B build                       # configure
   cmake --build build --parallel       # build
   cmake --install build                # install

CMake fetches dependencies and builds the core C++ libraries, Python bindings,
wheel and enabled examples. It installs to ``./install`` by default. The
:code-file:`CMake integration section <cmake/README.md>` lists the dependencies,
libraries and build targets.

Pass options with ``-D`` on the configure line. For example, use
``cmake -B build -DCMAKE_BUILD_TYPE=Debug`` for a debug build.

.. important::

   Choose the Python version on the first configure with ``ISAAC_TELEOP_PYTHON_VERSION``.
   The CMake cache and build venv retain that version. Configuring the same tree
   for another Python fails, so delete the tree before switching (see `Examples`_).

C++ Formatting Enforcement (Linux)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Classic Linux builds use **clang-format-14** by default and fail if formatting
would change. Use ``clang_format_check`` to verify formatting or
``clang_format_fix`` to apply changes in place:

.. code-block:: bash

   cmake --build build --target clang_format_check
   cmake --build build --target clang_format_fix

To disable the formatting check:

.. code-block:: bash

   cmake -B build -DENABLE_CLANG_FORMAT_CHECK=OFF

Other Build options
~~~~~~~~~~~~~~~~~~~

.. Preserve the three table anchors for existing links.

.. _id2:
.. _id3:
.. _id4:

The :code-file:`build option tables <cmake/README.md>` give the CMake flags
and defaults for the build type and install prefix, Isaac Capture modules,
Python, testing, formatting, plugins and the ROS 2 example.

Examples
~~~~~~~~

Build for a different Python version (delete ``build/`` first if it is already
configured for another one):

.. code-block:: bash

   cmake -B build -DISAAC_TELEOP_PYTHON_VERSION=3.12
   cmake --build build --parallel

Debug build:

.. code-block:: bash

   cmake -B build -DCMAKE_BUILD_TYPE=Debug
   cmake --build build

Build without examples:

.. code-block:: bash

   cmake -B build -DBUILD_EXAMPLES=OFF
   cmake --build build

Build without Python bindings:

.. code-block:: bash

   cmake -B build -DBUILD_PYTHON_BINDINGS=OFF
   cmake --build build

Build with the OAK camera plugin. It needs the vcpkg toolchain, and CMake only
reads ``CMAKE_TOOLCHAIN_FILE`` on a build tree's **first** configure, so delete
``build/`` first if it already exists (see :doc:`/device/cameras/oak`):

.. code-block:: bash

   rm -rf build
   cmake -B build -DBUILD_PLUGIN_OAK_CAMERA=ON \
       -DCMAKE_TOOLCHAIN_FILE=$VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake
   cmake --build build --target camera_plugin_oak --parallel

Build only the ROS 2 teleoperation example by disabling the other examples
(e.g. for Docker, as in the ``teleop-ros2-docker`` job in
:code-file:`build-ubuntu.yml <.github/workflows/build-ubuntu.yml>`):

.. code-block:: bash

   cmake -B build -DBUILD_EXAMPLES=OFF -DBUILD_EXAMPLE_TELEOP_ROS2=ON
   cmake --build build

Clean rebuild (``--fresh`` wipes the CMake cache and reconfigures):

.. code-block:: bash

   cmake -B build --fresh
   cmake --build build

3. Running tests
----------------

``BUILD_TESTING=ON`` enables CTest at the top level. Run all tests either via the CMake ``test`` target or with ``ctest``:

.. code-block:: bash

   cmake --build build --target test

   # Or with ctest (e.g. parallel, output on failure)
   ctest --test-dir build --output-on-failure --parallel

CI uses ``ctest`` (see :code-file:`build-ubuntu.yml <.github/workflows/build-ubuntu.yml>`).

.. _build-from-source-install-package:

4. Install the ``isaaccapture`` pip package
-------------------------------------------

The build writes the ``isaaccapture`` wheel to ``./install/wheels/``. It only installs on the
Python version it was built for (``ISAAC_TELEOP_PYTHON_VERSION``, 3.11 by default), so install it into a virtual
environment with that version. Without one, ``pip install`` fails on Ubuntu 24.04 with
``externally-managed-environment`` and ``uv pip install`` with ``No virtual environment found``.
From the repository root:

.. code-block:: bash

   # Replace 3.11 with your ISAAC_TELEOP_PYTHON_VERSION. --seed adds pip, so plain pip also works in this venv.
   uv venv --python 3.11 --seed .venv
   source .venv/bin/activate

If ``.venv`` already exists on the build's Python, activate it and skip ``uv venv``. To switch it
to another Python, rerun ``uv venv`` with ``--clear``, which deletes everything installed in it.

Install the wheel by version. A local build is always ``X.Y+local``, where ``X.Y`` is the first two
numbers of the repository's ``VERSION`` file. They also appear in the wheel's file name. The pin
selects your build for the venv's Python, so a newer published ``isaaccapture`` cannot replace it.
``--find-links`` supplies that wheel and its dependencies come from the package index, so do not
add ``--no-index``, which disables the index.

Use ``uv`` from the repository root to install the retargeting, CloudXR and UI
extras. Viser, which ``ui`` installs, caps ``websockets`` below the 17.3 that
``cloudxr`` requires. Only uv reading the root :code-file:`pyproject.toml`
ignores that cap. Using ``pip`` or running ``uv`` elsewhere fails with
``ResolutionImpossible`` or ``No solution found``.

.. code-block:: bash

   # Replace X.Y with your build's version.
   # --reinstall-package replaces an already-installed isaaccapture, e.g. after a rebuild.
   uv pip install "isaaccapture[retargeters,cloudxr,ui]==X.Y+local" --find-links=./install/wheels/ --reinstall-package isaaccapture

.. admonition:: Smaller ``retargeters-lite`` extra

   If you do not need dex-retargeting, PyTorch or Pinocchio, use
   ``retargeters-lite`` (SciPy only), for example to keep a Jetson install small. The
   :code-file:`Retargeter extras section <src/core/python/pip-build.md>` lists
   which retargeters need those dependencies.

   .. code-block:: bash

      uv pip install "isaaccapture[retargeters-lite,cloudxr,ui]==X.Y+local" --find-links=./install/wheels/ --reinstall-package isaaccapture

.. _build-from-source-editable-examples:

Install an example into this venv with ``--no-sources`` to keep the installed wheel:

.. code-block:: bash

   uv pip install -e ./examples/<name> --no-sources

Without ``--no-sources``, an example whose ``pyproject.toml`` points ``[tool.uv.sources]`` at this checkout
replaces the wheel with an editable build of the checkout. That build has no CloudXR runtime, so
an example that starts CloudXR stops with ``The CloudXR service exited during startup`` and the
service log reads ``CloudXR SDK missing native/libcloudxr.so``. After a rebuild, run
``cmake --install build`` so ``./install/wheels/`` holds the new wheel, then rerun the wheel install
above. The example does not need reinstalling.

Alternative: install directly from source with pip
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To build and install with standard Python tooling without running the CMake
steps yourself, use pip in an activated virtual environment:

.. code-block:: bash

   pip install .            # build + install the compiled wheel from source
   pip install -e .         # editable / developer install

.. warning::

   Neither install carries the CloudXR runtime (``isaaccapture/cloudxr/native/``), so
   ``python -m isaaccapture.cloudxr.service`` and every example that starts CloudXR fail under
   this path. Use the wheel from step 4 for those.

To enforce formatting, pass ``-Ccmake.define.ENABLE_CLANG_FORMAT_CHECK=ON``
to ``pip install``.

With an editable install, restart the interpreter to pick up pure-Python edits.
Imports never recompile extensions. After C++ changes, run ``cmake --build`` or
rerun ``pip install -e .``.

The :code-file:`pip build guide <src/core/python/pip-build.md>` compares the
build targets, formatting check, installed executables, ABI, type stubs and
versioning with the classic build and explains editable installs. The
:code-file:`build directory layout <cmake/README.md>` explains how pip keeps
incremental builds separate by interpreter.

See :doc:`/references/build` for installation and troubleshooting.

.. toctree::
   :hidden:

   webxr

..
   References
.. _`uv`: https://docs.astral.sh/uv/
