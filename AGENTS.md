<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

<!--
  MANDATORY FOR ALL AUTOMATED CODING AGENTS (Cursor, Copilot, etc.):

  Before modifying OR creating ANY file under this repository, you MUST use your
  file-reading tools to load EVERY AGENTS.md on the directory paths you will touch
  (see "CRITICAL — mandatory preflight" below). This is NON-OPTIONAL. Skipping it,
  or relying only on chat context without reading those files, is incorrect.

  Before you treat work as finished, you MUST run pre-commit as in
  "Pre-commit — match CI before you stop" and fix all failures. Declaring the task
  done without that run is incorrect.

  If pre-commit/CI fails, or the user corrects you, or you repeat the same class of
  mistake, you MUST record the lesson in AGENTS.md or source comments per
  "Mandatory learning loop" in the same session—not only when the user asks.

  Repository owners: keep this block at the top of this file; do not delete it.
-->

# Isaac Capture — agent notes

## CRITICAL — mandatory preflight (do not skip)

Before creating or editing any file, list the target directories. For each,
use file-reading tools in this session and task to read every `AGENTS.md`
from the target directory through the repository root, including both ends.
Cover every branch of the directory tree you touch. Repeat for new paths
before editing there. Chat context and the nearest file alone are insufficient.

To inventory instructions from the root, run

```bash
find . -name AGENTS.md ! -path '*/.git/*' | sort
```

Without a shell, glob `**/AGENTS.md`. The inventory only locates files.
[Core guidance](src/core/AGENTS.md) applies to all work under `src/core/`.

## Product naming

Use “Isaac Capture” for the library and repository in prose. Avoid “Capture”
alone. Preserve “Isaac Teleop” for teleoperation and keep existing technical
identifiers.

## Component licensing

- Keep root `LICENSE.md` verbatim as Apache-2.0. Explain component exceptions
  briefly in README and CONTRIBUTING and in local license files. Automate
  routine checks and updates.
- Preserve EgoPost's `LicenseRef-OpenMDW-1.1`, upstream exceptions and notices.
  Separate license-boundary changes from copyright templates and year policy.
- Leave `LICENSES/` texts and placeholders untouched, including during SPDX
  and copyright header repairs.
- Source hosting grants no wheel inclusion rights. Keep discovery explicit
  and verify license metadata and notices in every artifact before shipping.

## End-user skills

Recording skills use the supplied Lab checkout and its locked public SDK by
default. Ask for a missing checkout path; preserve supplied choices through
retries. An explicit SDK version constrains the Lab lock rather than replacing
it. Do not select, resolve or clone Lab on the user's behalf. Preserve installed
identity, import and native checks.

For headset-free Franka recording, use
[`skills/record-synthetic-xr/SKILL.md`](skills/record-synthetic-xr/SKILL.md).
Keep instructions canonical in `skills/`; `.agents/skills/` and `.claude/skills/`
provide discovery. Skills should invoke the example launcher rather than duplicate
its setup, readiness, verification and cleanup. Keep SDK/Lab compatibility failures
visible; do not patch Lab or substitute an SDK to turn a failed recording into PASS.
The Synthetic XR feature client and example can consume Lab's locked public SDK;
do not replace that dependency with the feature checkout merely to launch it.
Observe the selected Lab recorder implementation, including its packaged CLI
entrypoint; a thin script wrapper is not the native recording implementation.
For the public recorder, select the task's documented Isaac Sim physics preset
with Kit XR; do not assume it also declares a named renderer preset. Installing the Isaac Sim extra alone does not select its backends.

## CMake & include structure

Read and follow [cmake/cmake-structure.md](cmake/cmake-structure.md) before
editing build files, creating or moving targets, placing headers, writing
`#include` directives, changing include paths or restructuring directories.
Edit rules in that document. Keep Claude Code, Cursor, Copilot and CodeRabbit
shims as pointers. For build-only requests, first use documented flags such
as `-DISAAC_TELEOP_PYTHON_VERSION=...` and the documented environment.

## Shell scripts

Check the shebang and callers of sourced files. Use `[[ ... ]]` for tests
in Bash and Bash-only sourced files. Keep `[ ... ]` in POSIX `sh` scripts.

## Logging — one tree, one place to configure it

All Python and C++ diagnostics belong under `isaaccapture.`, including examples.
Before changing logging internals, read the relevant
[Python](src/python/isaaccapture/logging_config/AGENTS.md) or
[C++](src/core/log_bridge/AGENTS.md) instructions.

- Use `logging.getLogger(__name__)` under `src/python/isaaccapture/` and
  `logging.getLogger("isaaccapture.<area>.<module>")` elsewhere in Python.
  In C++ use `isaaccapture::Logger::get("isaaccapture.<module>.<ClassName>")`.
- Avoid duplicate records. Never call `logging.basicConfig()` or add handlers
  to the Python root or `isaaccapture` logger while shared logging is active.
  Standalone programs intentionally free of any `isaaccapture` import, such as
  the [televiz camera streamer](examples/televiz/cameras/python/isaaccapture_examples/televiz_cameras/camera_streamer.py),
  may configure their own logging. Keep the same naming convention there.
- Configure through the public `logging_config` API. Use
  `set_console_level("debug")` for `--verbose`, `set_console_logger_name_filter()`,
  `set_console_content_filter()`, `set_console_format()` and `set_logger_colors()`
  as appropriate.
- Reserve `print()` and `std::cout` for deliberate terminal output such as usage,
  prompts, banners and progress. Preserve existing operator output in plugin
  launchers and CloudXR scripts. Keep an argument error and its usage text on
  one channel so both remain visible when logs are forwarded.
- Treat machine-read messages as interfaces. Before moving or rewording one,
  run `grep -rF` for the phrase across `.github/`, `docs/`, `scripts/` and
  `tests/`. Moving text into a logger name can break literal matches across
  level and PID fields.
- Emit transitions on state entry. Evaluate timed reminders on every status
  snapshot, even when the state stays the same.

Keep the external contract to these six variables. Change the first four
identically in Python and C++.

| Variable | Contract |
| --- | --- |
| `ISAACCAPTURE_LOGGING` | Only `off` disables logging. Unset and other values enable it. |
| `ISAACCAPTURE_LOG_DIR` | Directory for log files. |
| `ISAACCAPTURE_LOG_LEVEL` | Initial console threshold for every process including the Python leader. Accept the six level names and numeric form. Reject spdlog aliases `warn` and `err`. |
| `ISAACCAPTURE_LOG_SOCKET` | The session leader sets this to make processes forward records instead of owning handlers. |
| `ISAACCAPTURE_NATIVE_CAPTURE` | Python only. `off` disables host descriptor capture. Launched processes still get the capture file. |
| `ISAACCAPTURE_NATIVE_CAPTURE_FILE` | The Python leader supplies the file path to processes without an interpreter so they can direct stdio there. |

With `ISAACCAPTURE_LOGGING=off`, create no logging handlers, files, sockets,
native capture or logging threads. C++ sends all levels to stderr. Only in
this disabled path, retain legacy output that would otherwise disappear,
including `print()`, `basicConfig()` or custom handlers.

Never rebind host file descriptors 1 or 2 outside a scope. For internal
Python capture use `from isaaccapture.logging_config._native_api import capture_native_output`
and `with capture_native_output():` to restore descriptors on exit. Alternatively,
redirect a process launched by the library. Never introduce process-wide
capture or import-time `dup2()`.

## Comments and docstrings — say it once, briefly

Record constraints, measurements and traps once. Keep useful file and line
references. Omit narration, change history, repeated facts, counts that
drift and all-caps sentences. Protocol limits and dated benchmarks are fine.
Block comments over about eight lines or docstrings over six need a reason.
Move long explanations into a README or design document. Apply this to code,
CMake, TOML, YAML and scene XML.

## Temporary paths in tests

Use test-owned temporary directories to prevent collisions and symlink attacks,
even when filesystem I/O is mocked. Preserve deliberately invalid paths in
rejection tests; explain the negative case instead of weakening coverage to
silence static analysis.

## Commits — DCO sign-off for AI-drafted commits

Every AI-drafted or edited commit message requires a DCO `Signed-off-by:`
line matching the committer's `git config user.name` and `git config user.email`.
Use `git commit -s` or add the matching line manually.

## Remote pushes

- For a release fix going to `main`, identify the original base and replay only
  the fix commits. Exclude release-only CI changes and duplicate features.
- Before pushing, check every URL from `git remote get-url --push --all <remote>`
  against the owner and repository specified by the user. Account, remote alias
  and branch name alone cannot establish the destination.
- Before updating a PR, verify its exact head owner, repository and ref.

## Pre-commit — match CI before you stop

1. Once per clone, run `pre-commit install` and
   `pre-commit install --hook-type commit-msg` from a persistent tool environment.
   If the recorded interpreter loses `pre_commit`, reinstall both as described in
   [CONTRIBUTING.md](CONTRIBUTING.md).
2. Finish merges and rebases first. During a merge, `check-merge-conflict` can
   mistake RST underlines for conflict markers. Before bypassing that false
   positive for a merge commit, verify there are no unmerged paths or actual
   markers. Rerun the full suite after the merge commit and before pushing.
3. Run `ruff format` on touched Python before staging. Inspect `git status`
   for local artifacts, logs and machine-only symlinks. Stage all intended
   changes, including new files (`git add -A` when everything belongs).
   `--all-files` covers tracked files only.
4. REUSE requires `SPDX-FileCopyrightText` and `SPDX-License-Identifier`
   in the existing format, including HTML comments in Markdown. Keep local
   dependencies and toolchains ignored or outside the tree to avoid REUSE
   auto-fixes.
5. From the repository root, match `.github/workflows/pre-commit.yaml`.
   Fix every failure, restage rewrites and rerun until clean.

   ```bash
   SKIP=check-copyright-year pre-commit run --all-files
   ```

6. Use `clang-format-14` for CI's separate C++ check. For branches based
   on `main`, run this in Bash from the root. Review the diff, restage only
   intended formatting changes and commit them before pushing.

   ```bash
   set -o pipefail
   git diff --name-only -z --diff-filter=ACMRT main -- '*.cpp' '*.hpp' '*.h' '*.cc' |
     while IFS= read -r -d '' file; do
       clang-format-14 -i -- "$file" && clang-format-14 --dry-run --Werror -- "$file" || exit 1
     done
   ```

## The wheel SBOM

Read [scripts/sbom/README.md](scripts/sbom/README.md) before changing
`scripts/sbom/`, how dependencies reach wheels or wheel packaging in
`build-ubuntu.yml`. Declare dependencies normally. The build derives the
inventory and license evidence. Never add a separate dependency registry,
exclude files to pass Release checks or assume licenses. Fix the cause.

Run the collector via `uv run --project scripts/sbom isaaccapture-sbom ...`
and its tests through uv, outside product CMake and CTest. Keep pins only in
`scripts/sbom/pyproject.toml`. Never repeat them with `--with` in workflows
or documentation.

## A rule changed in one place is changed in none

Search the phrase, predicate or constant across code, `docs/`, `scripts/`
and `tests/`. Fix all occurrences together, including headings. Prefer one
shared definition. Regenerate and inspect the output even when tests pass.

## Mandatory learning loop (AGENTS.md and comments)

Act in the same session whenever the user is dissatisfied or corrects you,
pre-commit or CI reveals a repeatable problem, or you repeat a category of
mistake after correction. Do this before finishing, even without a request
to update documentation.

1. Distill the lesson into a short, reusable rule. Avoid duplicating existing
   guidance or documenting a one-off typo as policy.
2. Update the most local applicable `AGENTS.md` for durable boundaries,
   conventions and working practices. Reserve the root for repository-wide
   expectations. Put volatile details, call sequences and line-specific
   invariants in brief adjacent source comments.
3. Limit instruction changes to this branch's delta against `main` or the
   agreed base. Leave behavior already present on the base out of new rules.
