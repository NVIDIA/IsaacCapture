.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Wheel contents SBOM and license evidence
========================================

Every ``isaaccapture`` wheel published from 1.7 on lists what it redistributes and carries the
license text behind each obligation. Earlier wheels carry neither. You can check both offline,
without installing the wheel. The Release build refuses to ship a wheel with a gap in either.

.. _what-a-wheel-carries:
.. _evidence-published-with-a-release:

The :code-file:`wheel SBOM collector README <scripts/sbom/README.md>` describes
the wheel's inventory and license files, the evidence published for each wheel
and the release manifest. It also explains how the collector determines licenses
and what to fix if the Release build stops.

Verifying a wheel
-----------------

Use ``uv`` and a clone of this repository. Pass the wheel file to ``check``:

.. code-block:: bash

   git clone --depth 1 https://github.com/NVIDIA/IsaacCapture
   uv run --project IsaacCapture/scripts/sbom isaaccapture-sbom check \
     --wheel isaaccapture-<version>-<abi>-<platform>.whl

``check`` confirms that the SBOM accounts for every file, its digests match the
wheel and its ``RECORD``, each cited license text is packaged where indicated
and every ``LicenseRef-`` has its text. Add ``--build-evidence`` to check against
the build evidence or ``--manifest`` to check against the release manifest.

To check a whole release with ``check-set``, unpack its archive and put every
wheel listed in its manifest, for each Python version and architecture, in
``wheels/``. Use the unpacked directory for the evidence files. A wheel or
evidence file the manifest does not name fails the check:

.. code-block:: bash

   unzip isaaccapture-sbom-<tag>.zip
   uv run --project IsaacCapture/scripts/sbom isaaccapture-sbom check-set \
     --manifest isaaccapture-sbom-<tag>/isaaccapture-sbom-manifest.json \
     --wheel-dir wheels --evidence-dir isaaccapture-sbom-<tag>

The SBOM describes a wheel. It is not a signature. Installers check the wheel's
``RECORD`` for integrity. These releases carry no
`PEP 740 <https://peps.python.org/pep-0740/>`_ attestations.

To read the inventory, open ``.dist-info/sboms/*.spdx.json`` with any SPDX 2.3 tool. A
file's identifier (``SPDXID``) changes only when its path does, so two releases can be diffed.
