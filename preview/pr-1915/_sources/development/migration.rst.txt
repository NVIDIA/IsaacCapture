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

Isaac Capture is the umbrella library. Isaac Teleop remains its teleoperation
component. The package migration does not deprecate the Isaac Teleop brand.

In short
--------

#. Uninstall ``isaacteleop`` and upgrade with ``pip install -U isaaccapture[...]``
   (see :ref:`migration-upgrading`).
#. Update imports, ``python -m`` commands, dependency pins and logging configuration.

.. _migration-upgrading:

Upgrading an existing install
-----------------------------

``isaaccapture`` no longer depends on an ``isaacteleop`` distribution, so pip
leaves an installed one in place. Remove it, then upgrade with the CloudXR extra:

.. code-block:: console

   $ pip uninstall isaacteleop
   $ pip install -U "isaaccapture[cloudxr]"

``import isaaccapture`` raises ``ImportError`` while a 1.5 or earlier
``isaacteleop`` is installed beside it. ``pip install -U isaacteleop[...]`` stops
at the 1.8 transition package, which requires ``isaaccapture<1.9``.

.. _imports:

Update your project
-------------------

The :code-file:`Python migration guide <src/python/migration.md>` shows the old
and new imports, example package and distribution names, install commands,
extras, version pins and logger names. It also covers the asset cache and
runtime switches.

- Change the top-level package to ``isaaccapture`` in imports and ``python -m`` commands.
  Submodule names stay the same. For example, start the CloudXR service with
  ``python -m isaaccapture.cloudxr.service run``.
- In imports and ``python -m`` commands, replace ``isaacteleop_examples`` with
  ``isaaccapture_examples``. Every ``python -m isaacteleop_examples.*`` command
  fails with a bare ``ModuleNotFoundError``. For example distributions, replace
  ``isaacteleop-examples-*`` with ``isaaccapture-examples-*``.

.. _installing:

- Change dependency pins and extras to the new distribution name.

.. _logging:

- Update logger names to match the new module names. A logger created under
  the old name silently receives no records.

.. _the-asset-cache:

The SO101 and reBot asset-directory overrides have been removed. Runtime switches
keep their names.
