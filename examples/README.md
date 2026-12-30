<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Isaac Capture examples

Each example is a self-contained directory. Read one, run it, or copy it into
your own project — the last of those is the reason for the layout below.
televiz is the exception: its cameras are a package of their own in
`televiz/cameras`, which also installs on a robot without the rest, and which
its setup installs beside it.

## Folders

| Folder | Holds |
| --- | --- |
| `examples/` | Examples you run to see something: a viewer or a whole pipeline. |
| `examples/devices/` | Examples that serve one device plugin. |
| `examples/integrations/` | Examples that connect Isaac Capture to another system, such as ROS 2, MuJoCo or LiveKit. |
| `examples/api/` | Samples that show how to call one API. Their output is printed text. |

Below, `<name>` is the example's directory name and `<path>` is its path under
`examples/`: `<name>` for a top-level example, `<group>/<name>` for one in a
folder. The group is part of the path only. The module and the distribution
are named after `<name>` alone.

## Running an example

Build Isaac Capture from source, then set up a venv from the repository root
exactly as in [step 4 of Build from source][install-step]: create it on the
build's Python, activate it, and install `isaaccapture` pinned to `X.Y+local`
with `--reinstall-package isaaccapture`. Rerun that install after every
rebuild to replace the installed wheel. `uv pip install` finds a repo-root
`.venv` even when it is inactive and `python` does not, so activate it in every
terminal you run an example from.

Examples with a `__main__.py` entry point run with:

```bash
uv pip install -e ./examples/<path> --no-sources
python -m isaaccapture_examples.<name>
```

For examples without `__main__.py`, run the submodule listed in their README.
Two examples differ, and their READMEs say how: vehicle_teleop keeps its venv
in its own directory, where its wrapper scripts call `.venv/bin/python`, and
manus_calibration, which has a `__main__.py`, runs uninstalled from its
directory with `PYTHONPATH` set. televiz uses the command above with a config
file as its
argument once its camera package, `./examples/televiz/cameras`, is installed
first; its setup script, `televiz/televiz.sh`, builds an environment with both
instead. `--no-sources` keeps the wheel installed: without it, an
example whose `pyproject.toml` points `[tool.uv.sources]` at this checkout
replaces the wheel with an editable build that cannot start CloudXR
([step 4][editable-examples]).

[install-step]: https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#install-the-isaaccapture-pip-package
[editable-examples]: https://nvidia.github.io/IsaacCapture/main/development/build_from_source/index.html#build-from-source-editable-examples

An example with one obvious entry point puts it in `__main__.py`, so
`python -m isaaccapture_examples.<name>` runs it. An example that is several
co-equal demos has no `__main__.py` at all — each is a submodule, run as
`python -m isaaccapture_examples.<name>.<mod>`, and the README lists them.
Promoting one of several peers to the default only makes it look privileged.

## Layout

```
examples/<path>/
├── README.md            — what it does, and the command to run it
├── pyproject.toml       — the distribution, named isaaccapture-examples-<name>
└── python/
    └── isaaccapture_examples/
        └── <name>/
            ├── __init__.py
            ├── __main__.py   — only if there is one obvious entry point
            └── ...
```

`pyproject.toml` sits at the example root, so `uv pip install ./examples/<path>`
works for every example without knowing anything about its internals.

`python/` is the namespace root. **`isaaccapture_examples/` has no
`__init__.py`** and must never get one: it is a [PEP 420][pep420] namespace
shared by every example distribution, and giving one distribution ownership of
it makes the others collide or vanish when two are installed together.

[pep420]: https://peps.python.org/pep-0420/

## Importing within an example

Modules in the same example import each other **relatively**:

```python
from .pipeline import Frame        # yes
from pipeline import Frame         # no
```

A bare `from pipeline import Frame` resolves only because the directory of the
script you invoked lands on `sys.path`. It breaks under `python -m`, breaks the
moment someone copies the file into a package of their own, and claims a
generic top-level name — `pipeline`, `common`, `messages` — for the whole
interpreter. Do not paper over it with a `try: from .x / except ImportError:
from x` guard; that doubles every import site to tolerate an invocation that
should simply not be used.

## What this does not cover

An example with no importable Python is left alone. `rebot` is the case: its
only `.py` is a root-run `/dev/mem` helper that a systemd unit installs to
`/opt/` and executes with the system interpreter, and its `pyproject.toml`
exists to resolve a CLI dependency. Packaging that would break the thing that
runs it. The rule below is about examples you `import`.

## Adding an example

Copy the layout above and match an existing example — `deviceio_live_view` is
the smallest complete one.

- Name the distribution `isaaccapture-examples-<name>`, mirroring the import
  path, so nothing claims a bare top-level name in `site-packages`.
- With hatchling, use `only-include` + `sources`, **not** `packages`:

  ```toml
  [tool.hatch.build]
  only-include = ["python/isaaccapture_examples/<name>"]

  [tool.hatch.build.targets.wheel]
  sources = ["python"]
  ```

  `packages` keeps only the last path component, so it builds without complaint
  and produces a wheel rooted at a bare top-level `<name>/`. `only-include`
  goes in `[tool.hatch.build]` so the sdist gets it too. Without it the sdist
  takes the whole example directory: tracked media, stray `.mcap` recordings
  and, in an example with its own `.gitignore` (hatchling reads only the
  nearest one), `uv.lock` and build trees. Files the code reads from the
  example root, such as teleop_ros2's `configs/`, are therefore not in the
  sdist: run such an example from the source tree or the install tree.
  `sources` stays on the wheel: the sdist must keep the `python/` prefix that
  the wheel build looks for.
- Keep `[tool.uv.sources]` last in the file. `install_python_example()` strips
  it from the installed copy by matching up to the next `[`, so a block after it
  loses its comments.
- If the example ships in the install tree, add
  `install_python_example(DESTINATION examples/<path>)` to its `CMakeLists.txt`,
  so the install tree has the same folders as the source tree.
