<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Generated Tracker Code

Trackers whose live impl only moves a FlatBuffer between a plugin and the host via
`SchemaTracker` or `SchemaPusher` — *schema-based* trackers — are not hand-written. They are
declared in a TOML manifest and their C++ and Python glue is generated when you configure the build.
Adding one is a `.fbs` schema plus roughly ten lines of TOML; see
[Schema-based trackers (manifest)](https://nvidia.github.io/IsaacCapture/main/device/add_device.html#schema-based-tracker-manifest) for the authoring workflow.

See [Trackers with metadata](tracker_metadata.md) for devices that describe themselves once and
[Tracker coverage](tracker_coverage.md) for what is generated today, what is deliberately still
hand-written, and what would have to change to generate the rest.

## How it works

Three inputs drive the generator:

- [`src/core/deviceio_trackers/trackers.toml`](../deviceio_trackers/trackers.toml) — one `[[tracker]]` entry per tracker,
  carrying only the values that differ from the defaults.
- [`src/core/deviceio_trackers/defaults.toml`](../deviceio_trackers/defaults.toml) — the defaults, expressed with
  `%placeholder%` substitutions (`%name%`, `%name_CamelCase%`, and so on).
- [`src/core/codegen`](.) — `manifest.py` resolves the placeholders, `templates.py`
  derives type and file names, `templates/` holds the C++ bodies as `*.hpp.template` /
  `*.cpp.template` under `pull/` and `push/` (`@KEY@` substitution via `template_renderer.py`),
  and `generate_trackers.py` renders the output.

[`cmake/GenerateTrackers.cmake`](../../../cmake/GenerateTrackers.cmake) runs the generator through `execute_process` at
**configure** time, not build time, because CMake needs the resulting source list before it can
define targets. Output lands in `${CMAKE_BINARY_DIR}/generated/trackers/` and is **not** checked
into git, exactly like the `flatc` output. Sources are wired through an explicit
`generated_sources.cmake` list (not by globbing that directory). Two consequences worth knowing:

- Grepping `src/` for a generated class such as `Se3Tracker` finds the manifest entry and the
  generator, not a `.cpp`. Searching, debugging, and clangd all need a configured build tree.
- The manifests, every `.py` under `src/core/codegen`, and every template under
  `templates/` are registered as `CMAKE_CONFIGURE_DEPENDS`, so editing any of them re-runs
  configure on the next build.

The generator rewrites a file only when its content changed. Configure also passes
`--prune-stale` so that after renaming or removing a tracker, orphan headers cannot remain on
the generated include path and keep satisfying a stale `#include`.

## What each entry produces

Per manifest entry, in `${CMAKE_BINARY_DIR}/generated/trackers/`:

```text
deviceio_base/<header>_base.hpp                    # I<Class>Impl interface
deviceio_trackers/inc/deviceio_trackers/<header>.hpp
deviceio_trackers/<header>.cpp                     # the ITracker facade
live_trackers/live_<header>_impl.{hpp,cpp}         # wraps SchemaTracker / SchemaPusher
replay_trackers/replay_<header>_impl.{hpp,cpp}
```

`header` defaults from `name` (`<name>_tracker`, or `name` when it already ends in
`_tracker`). Override it when the public `#include` stem must keep a historical path.

The shared registration points stay hand-written and `#include` a generated `.inc` fragment,
so hand-written trackers keep their own rows. The fragments under `generated/trackers/inc/` cover
the live and replay factories (includes, forward declarations, try-create thunks, dispatch rows,
factory declarations and definitions), the MCAP recording traits in
[`src/core/mcap/cpp/inc/mcap/recording_traits.hpp`](../mcap/cpp/inc/mcap/recording_traits.hpp), the pybind blocks in
[`src/core/deviceio_trackers/python/tracker_bindings.cpp`](../deviceio_trackers/python/tracker_bindings.cpp), and a
`_generated_tracker_exports.py` that [`src/python/isaaccapture/deviceio_trackers/__init__.py`](../../python/isaaccapture/deviceio_trackers/__init__.py)
star-imports. Because that last one is spliced into `__all__`, a new manifest entry needs no
Python edit at all.

`.pyi` stubs need no work either: [`src/core/python/generate_stubs.py`](../python/generate_stubs.py) derives them from
the built module.
