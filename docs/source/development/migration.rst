.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Migrating to ``isaaccapture``
=============================

In 1.6 the Python import package and the distribution were both renamed from
``isaacteleop`` to ``isaaccapture``. Releases 1.6 through 1.8 kept
``import isaacteleop`` working through an alias shipped inside the
``isaaccapture`` wheel. **The alias was removed in 1.9**: ``import isaacteleop``
now fails with ``ModuleNotFoundError``.

Pin ``isaaccapture<1.9`` if you need the alias while you migrate imports.

Isaac Capture is the umbrella library; Isaac Teleop remains its teleoperation
component. The package migration does not deprecate the Isaac Teleop brand.

In short
--------

#. Uninstall ``isaacteleop`` and upgrade with ``pip install -U isaaccapture[...]``
   -- see :ref:`migration-upgrading`.
#. Rewrite ``isaacteleop`` to ``isaaccapture`` in imports, ``python -m`` commands
   and dependency pins; ``isaacteleop_examples`` to ``isaaccapture_examples``.

.. _migration-upgrading:

Upgrading an existing install
-----------------------------

``isaaccapture`` no longer depends on an ``isaacteleop`` distribution, so pip
leaves an installed one in place. Remove it, then upgrade:

.. code-block:: console

   $ pip uninstall isaacteleop
   $ pip install -U "isaaccapture[cloudxr]"

``import isaaccapture`` raises ``ImportError`` while a 1.5 or earlier
``isaacteleop`` is installed beside it. ``pip install -U isaacteleop[...]`` stops
at the 1.8 transition package, which requires ``isaaccapture<1.9``.

Imports
-------

.. code-block:: diff

   -import isaacteleop
   -from isaacteleop.teleop_session_manager import DeviceState
   +import isaaccapture
   +from isaaccapture.teleop_session_manager import DeviceState

Every submodule keeps its name; only the top-level package changes.

The same rename applies to ``python -m`` entry points, for example
``python -m isaaccapture.cloudxr.service run``.

.. warning::

   ``isaacteleop_examples`` became ``isaaccapture_examples``. Every
   ``python -m isaacteleop_examples.*`` command fails with a bare
   ``ModuleNotFoundError``. The example distributions renamed with it:
   ``isaacteleop-examples-*`` to ``isaaccapture-examples-*``.

Installing
----------

.. code-block:: diff

   -pip install isaacteleop[cloudxr]
   +pip install isaaccapture[cloudxr]

Update dependency pins and extras to the new name:

.. code-block:: diff

   -isaacteleop[retargeters,ui,cloudxr]~=1.5.0
   +isaaccapture[retargeters,ui,cloudxr]~=1.6.0

Logging
-------

Loggers are named after the module they live in, so the whole hierarchy moved
to ``isaaccapture.*``. A ``dictConfig`` or ``getLogger`` call naming
``isaacteleop`` silently stops matching -- the logger is created, and nothing
ever logs to it:

.. code-block:: diff

   -logging.getLogger("isaacteleop.cloudxr").setLevel(logging.DEBUG)
   +logging.getLogger("isaaccapture.cloudxr").setLevel(logging.DEBUG)

The asset cache
---------------

The SO101 and reBot asset-directory overrides have been removed. The
``ISAAC_TELEOP_*`` runtime switches keep their names.
