<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python package migration

In 1.6 the Python import package and the distribution were both renamed from
`isaacteleop` to `isaaccapture`. For the upgrade steps and alias compatibility, see
[Migrating to isaaccapture](https://nvidia.github.io/IsaacCapture/main/development/migration.html).

## Imports

```diff
-import isaacteleop
-from isaacteleop.teleop_session_manager import DeviceState
+import isaaccapture
+from isaaccapture.teleop_session_manager import DeviceState
```

Every submodule keeps its name. Only the top-level package changes.

The same rename applies to `python -m` entry points, for example
`python -m isaaccapture.cloudxr.service run`.

## Examples

`isaacteleop_examples` became `isaaccapture_examples`. Every
`python -m isaacteleop_examples.*` command fails with a bare `ModuleNotFoundError`.
The example distributions renamed with it, from `isaacteleop-examples-*` to
`isaaccapture-examples-*`.

## Installing

```diff
-pip install isaacteleop[cloudxr]
+pip install isaaccapture[cloudxr]
```

Update dependency pins and extras to the new name.

```diff
-isaacteleop[retargeters,ui,cloudxr]~=1.5.0
+isaaccapture[retargeters,ui,cloudxr]~=1.6.0
```

## Logging

Loggers are named after the module they live in, so the whole hierarchy moved
to `isaaccapture.*`. A `dictConfig` or `getLogger` call naming
`isaacteleop` silently stops matching — the logger is created, and nothing
ever logs to it.

```diff
-logging.getLogger("isaacteleop.cloudxr").setLevel(logging.DEBUG)
+logging.getLogger("isaaccapture.cloudxr").setLevel(logging.DEBUG)
```

## The asset cache

The SO101 and reBot asset-directory overrides have been removed. The
`ISAAC_TELEOP_*` runtime switches keep their names.
