<!--
SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Hand interaction

- Run lint with the repository configuration; standalone scratch-file checks can
  miss enabled rules. Define computed constructor defaults at module scope.
- Anatomical visuals and collision links must share the same rest skeleton.
  Drive the visible skin from measured physical body transforms, never from
  an unconstrained input pose. Do not relocate the thumb to make a grip work.
- Keep licensed MANO templates, weights and topology outside this repository;
  accept an explicit operator-supplied asset directory.
- Expose grasp-object dimensions as demo configuration so hardware fit can be
  tuned without changing the hand anatomy or scaling only the visible mesh.
- Temporary orientation assistance requires an explicit operator request and
  measured contact. Release its external constraint on completion, cancellation,
  open-hand release, stream loss, reset and shutdown; ordinary grasp stays physical.
  Roll back partially authored constraints if startup fails. Timeline restart must
  reset both the physical mount and its cached orientation target. Disable ended
  assist joints rather than deleting USD prims while Isaac Sim tensor views are live.
- Compute normal pressure from filtered contact impulses using the actual
  physics time step and explicit effective areas. Raw glove ADC retains ADC units.
- Normalize Carb input enums and string names at the callback boundary; exercise
  keyboard press, repeat, release and global mouse release in regression tests.
  Queue scene reset requests for the simulation loop, never reset physics inside
  an input callback.
- Verify tactile mode changes with real pointer events, not only direct callbacks.
  Keep raw ADC unchanged; baseline-relative ADC requires an explicit unloaded
  baseline and must retain ADC units and a fixed display scale.
