Build System
============

Use :doc:`/development/build_from_source/index` to configure, build and test
Isaac Capture. Choose the local wheel if you need CloudXR, or install directly
from source with pip for an editable install.

.. _project-structure:
.. _cmake-integration:

The :code-file:`CMake reference <cmake/README.md>` maps the project directories
to their components and describes build options, targets and include directories.
The targets exist only in the build tree. ``cmake --install`` installs no Isaac
Capture headers or CMake package config files.

Using the Python wheel
----------------------

Activate a virtual environment with the build's Python version
(:ref:`step 4 of Build from source <build-from-source-install-package>`).
Install with ``uv`` or ``pip``, pinning the local build's version ``X.Y+local``
(``X.Y`` from the repository's ``VERSION`` file). Use ``--find-links`` to supply
the local wheel and the reinstall option to replace an installed copy:

.. code-block:: bash

   # The pin keeps a newer release on the index from winning over the local build.
   uv pip install "isaaccapture==X.Y+local" --find-links=./install/wheels/ --reinstall-package isaaccapture

   # Or use pip.
   pip install "isaaccapture==X.Y+local" --find-links=./install/wheels/ --force-reinstall

Installing from source with pip (scikit-build-core)
---------------------------------------------------

Run pip in an activated virtual environment. The scikit-build-core backend builds
the package from source:

.. code-block:: bash

   pip install .            # build + install the compiled wheel from source
   pip install -e .         # editable / developer install

This path installs no CloudXR runtime, so use the wheel above for anything
that starts CloudXR. See :doc:`/development/build_from_source/index` for how
to apply edits, and the :code-file:`pip build guide <src/core/python/pip-build.md>`
for the build and install components, ABI, omitted type stubs, versioning and
editable installs.

Build directory layout and per-Python-version builds
----------------------------------------------------

Each CMake build directory holds one Python version. Choose it on the first
configure. Pip keeps a separate build directory for each interpreter.

.. code-block:: bash

   cmake -B build                                            # default 3.11
   cmake --build build --parallel
   cmake --install build

Changing ``ISAAC_TELEOP_PYTHON_VERSION``, which selects the interpreter, fails
on an existing tree. Delete the tree before switching versions:

.. code-block:: bash

   cmake -B build -DISAAC_TELEOP_PYTHON_VERSION=3.12         # after rm -rf build

.. _output-locations:

The :code-file:`CMake reference <cmake/README.md>` explains how CMake and pip
keep build directories separate by Python version and where to find libraries,
examples, wheels, plugins and installed dependencies.

Troubleshooting
---------------

Dependencies fail to download
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check network connectivity and inspect ``_deps`` in the build tree for fetch logs.
CMake uses FetchContent to download dependencies from these repositories:

- OpenXR SDK: https://github.com/KhronosGroup/OpenXR-SDK.git
- pybind11: https://github.com/pybind/pybind11.git
- yaml-cpp: https://github.com/jbeder/yaml-cpp.git
- FlatBuffers, Catch2, MCAP: see :code-file:`deps/third_party/CMakeLists.txt` for URLs and tags.

CMake can't find OpenXR
~~~~~~~~~~~~~~~~~~~~~~~

CMake fetches OpenXR automatically. It is not a system package. If configuration fails, try a clean configure
(``--fresh`` wipes the CMake cache and reconfigures):

.. code-block:: bash

   cmake -B build --fresh

Examples or tests can't find the library
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When building from the top-level, examples and tests use the build tree. Ensure you run
``cmake --build build`` from the project root and run executables from the build directory
(or use ``cmake --install build`` and run from ``install/``).

uv or Python version
~~~~~~~~~~~~~~~~~~~~

Install uv as in :ref:`One time setup <one-time-setup>`.
:code-file:`cmake/SetupPython.cmake` requires uv and uses the Python version
you select with ``-DISAAC_TELEOP_PYTHON_VERSION=3.12`` (or 3.11, 3.13).

Reference
---------

The :code-file:`CMake reference <cmake/README.md>` links to the build files for
core modules, dependencies, Python and the OAK camera toolchain, and to the
Ubuntu CI build matrix.
