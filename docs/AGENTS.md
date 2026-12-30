<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Docs — agent notes

Rules that the docs tree cannot state for itself. Anything that describes how a page is
currently put together belongs next to it instead — in the `.rst`, in the YAML header, in
the CSS — where it moves when the code moves.

Keep small API-option updates to purpose, prerequisites, and usage; avoid
example wrappers and lifecycle walkthroughs unless needed to use the option.

Verify controller-mapping descriptions against current output indices and final
mirroring, including zero inputs; reports from older releases may describe
different printed channels.

## Build the way CI does

`make current-docs` wipes `build/current` and runs `sphinx-build -W --keep-going`, which
is what CI runs, so a new warning fails the build. Check a docs change with that target
rather than a bare `sphinx-build`.

During a merge, `check-merge-conflict` can mistake seven-character RST heading
underlines for conflict markers. Verify that no unmerged paths remain, finish
the merge commit, then rerun all hooks; preserve valid headings.

`make multi-docs` is the other half, and it constrains how extensions are written:
sphinx-multiversion builds every whitelisted ref with `-c` pointing at the checkout that
invoked it, so `app.confdir` is that checkout while `app.srcdir` is the ref being built.
Resolve paths from one of those two, never from the working directory or the repo root.

Keep badge versions explicit in `_VERSION_ICON_MAP` for supported release branches.
The single CloudXR badge shows the major version, `6`.

The config is therefore a site-wide input, not a per-version one: the deploy job takes
`docs/` from `main` before building, or a release or tag push renders main's pages with an
older `conf.py` and anything its extensions provide disappears. A push runs the workflow
file from its own ref, so that step has to stay alive on every release branch that still
receives pushes.

Images follow `.gitattributes` like everything else, Git LFS included. A checkout without
LFS holds pointer text and Sphinx copies it into the site verbatim, so a page that looks
right locally can still ship broken artwork. Commit artwork together with the page or data
that references it. Stage new artwork with a plain `git add` before running pre-commit:
`git add -N` bypasses the LFS filter, and `check-lfs-pointers` rejects the raw blob. A clone
whose hooks pre-commit installed has no LFS pre-push hook, so GitHub declines a push that
adds artwork; run `git lfs push origin <branch>` first.

## Device pages stand alone

`docs/source/device/*.rst` is what the public site renders. A `:code-file:`
link to a plugin README is extra, not a substitute. Write the same class of
page as Wuji or Manus: what the hardware is, data flow, install, run,
published collections, and troubleshooting. Keep volatile operator detail
in the plugin README; do not shrink the site page to a stub.

## Never wrap styled layout in `.. container::`

Docutils renders `container` as `class="docutils container"`, and Bootstrap claims the same
class name, so the theme ships `.docutils.container {padding-left: unset; padding-right:
unset}`. That outranks a plain class selector and silently flattens horizontal padding —
panels end up with text flush against their border. Use the `eco-block` directive, or the
`eco_block` node from Python, for any element the CSS pads.

## The docs ship no JavaScript

The docs set no `html_js_files`, and interactivity comes from platform features instead:
the device table's Details rows are one `<details>` per row sharing a `name`, and CSS alone
ties an open disclosure to its panel. Two rules generalize from that. An affordance that
would need a script does not go on the page. And where the CSS feature behind one is not
universal, the fallback reveals content rather than hiding it.

One exception: the page that keeps the URL of a guide split into several pages may carry an
inline script that sends a link to a section of the old page on to that section's new page,
and does nothing else. `references/televiz.rst` has one.

When docutils has no node for an element you need, give `eco_block` an `html_tag` and
`html_attributes` rather than emitting a `nodes.raw` blob, so the contents stay real nodes
for non-HTML builders.

## The external marker follows the target, not the record

The docs site and the IsaacCapture repository are both this project, so a link into either
renders with no arrow and no screen-reader "(external)" — tracking links included. Only
third-party domains get the marker, and other GitHub organizations (`isaac-sim`) count as
third-party. `ecosystem_grid.PROJECT_REPO` is the one place that boundary is written down.

## The Ecosystem page is tables, not cards

Every section of `overview/ecosystem.rst` is a `device-matrix` table fed by
`source/_data/devices.yaml`, whose header documents the schema; the extension is
`source/_ext/ecosystem_grid.py`. The card grid that used to sit above the table was
deleted, not disabled, so "partner" is not a word to reintroduce in markup, data, or class
names — and a second data file describing companies is the shape that was removed.

That header, plus the four section dividers, is the only commentary the data file carries.
Why a row has no `since`, who cleared a contact, why a plugin is named generically — none
of it annotates the row: state it in a field the page renders, put a rule that outlives the
row in the header, and leave the rest to the commit message.

## What a company sends is copy and artwork, not a record

A logo lives in `source/_static/logos/`, is named after the company rather than the device,
and renders at the top of that row's Details panel. Every in-row position was tried first —
before the name, after it, ahead of the Details button — and each one crowded a table whose
job is to be scanned, so treat panel placement as settled.

Marketing copy has nowhere to land, and that is the boundary to hold when a company asks:
the table has no description column, so a capability claim enters `modes` only if our own
device page documents it, links belong in the Details panel, and the sentence itself is
dropped. The build keeps `company` that narrow by rejecting every field but `name`, `logo`,
and `logo_dark`.

## Conformance pages name no device maker

`source/conformance/` and its media are vendor-neutral: no glove, suit or tracker company
or product appears in prose, cards, commands, take names or plugin names, because a named
example reads as an endorsement. Use a fictional device (Glove X with `glove_x_plugin`,
Suit X with `body.suit-x`) and say it is a placeholder. Headsets (PICO, Quest) are the
exception: every take runs on one.

## Removing cache overrides

Keep cache-removal documentation focused on migration impact. Omit asset-fetch
implementation walkthroughs and alternative override instructions.

## RST restructuring

When moving a guide, keep its setup content until any deferred replacement pages
exist. Preserve old URLs with compatibility pages and retain explicit labels in
the destination. Recompute RST heading underlines when renaming their text.
Device metadata containing docnames must come from `app.srcdir` so a multiversion
build uses paths that exist in that ref, even when `conf.py` comes from the deploy
checkout.

After moving or shortening a page, check that its old URL, every fragment and every
explicit label still reach the topic they named, and follow the incoming links. Compare
the rendered `id` attributes before and after. An `id` kept on an unrelated heading
fails this check, and a passing build does not catch a bookmark from outside the
repository.

Reuse the README architecture image in the RST overview so both entry points
share one maintained diagram.

Some tests read documentation text and fail when it moves: the Televiz suite
checks its configuration reference, install command and cuVSLAM pin against the
files named in `tests/python/examples/televiz/_app.py`. Before moving text off a
page, `grep -rn` its path over `tests/` and `scripts/`, and move the test's
source along with the text.

Group vendor device guides under category toctrees in the Devices navigation;
folder placement alone does not create sidebar nesting.

The sidebar's top layer is a root toctree `:caption:` in `index.rst`; pages and
their own toctrees nest below it. When a request names a sidebar layer, change
that layer: do not add a landing page where a caption was asked for.

## Reference detail lives beside the code

The site tells a person what the product is, how its parts connect and what to do.
Detail about a single component lives in Markdown next to the code it describes, where a
person or an agent working in the repository reads it.

Apply this split to component reference sections wherever they appear, including in
teleoperation and development guides. Keep procedures usable on the site, including
commands, examples, expected results and any defaults or constraints needed to act
safely. Follow "Device pages stand alone" for hardware pages.

- **Stays on the site:** first-run, licensing, reset and recovery steps with their
  examples, a default that surprises, and any fact a procedure on the site needs.
- **Moves:** per-component fields, defaults, formulas, behavior notes and exhaustive API
  usage. Use one Markdown file per catalogued component, beside its code; material
  shared by a package goes in that package's `README.md`. Where a generated reference
  already lists a registry, link to it: its rows do not each need a file, and the site
  keeps no second copy of the table.
- **A catalog row** gives the component's name, one line on what it is for, and a
  `:code-file:` link with a repository-relative path. The role takes no `#fragment`,
  because the reference check reads the whole target as a path. Name the relevant
  sections and key parameters of the linked file, and promise no more than it holds.
- **Relocating preserves** meaning, examples and findability. A statement that looks
  wrong is fixed in a separate change, not during the move.
- **Links from the Markdown back to the site** point at the published `main` site.
- **When behavior, defaults or file sections change,** update the affected guide, the
  catalog description and the on-site steps in the same change.

## Synthetic XR preview narrative

Lead with the automated robot task and show where human and generated input
join the same native path. Keep the phase-one guide to one main page; defer
manual controller and recording walkthroughs rather than adding reference pages.

Keep input-reuse explanations under “Bring your own task logic” brief. Put
adapter contracts in the source example, retaining stacking as the main tutorial.
