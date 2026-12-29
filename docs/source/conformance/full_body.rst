.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _cts-full-body:

Full-Body Suite
===============

One take of ten standing poses and motions shows whether the 24-joint skeleton is human-shaped,
labelled and oriented correctly, and follows each motion. It takes about 1.5 minutes, plus the time
to get into each pose.

- **PICO body tracking** is the default source. Set it up first: :doc:`/device/body_tracking/index`.
- **Your own suit** records through a vendor backend and its plugin: :ref:`vendor-selection`.

.. _cts-full-body-pacing:

.. figure:: /_static/cts/full-body-pacing.svg
   :alt: The ten timed steps in a row, and step 2 zoomed in: spoken cue, get into the pose with no time limit, press, beep, hold for the countdown, tick.
   :width: 100%

   Press the controller trigger, or space in the capture panel, when you are ready. For a held pose,
   get into it before you press; for a motion, press and then move.

.. _cts-full-body-steps:

What you perform
----------------

The figures face you, so their left arm is on your right.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: 1 · A-pose, still
      :img-top: /_static/cts/full_body/01-a_pose_still.gif
      :img-alt: A figure standing still with straight arms angled down and out, in an A shape.

      :bdg-secondary:`hold 5 s` *"Arms down. Stand still."*
      +++
      No test of its own

   .. grid-item-card:: 2 · T-pose
      :img-top: /_static/cts/full_body/02-t_pose_hold_open.gif
      :img-alt: A figure holding both arms straight out to the sides.

      :bdg-secondary:`hold 6 s` *"T pose. Hold."*

      Arms level with the floor, palms down.
      +++
      Measures: how level and even the arms are

   .. grid-item-card:: 3 · Neutral stance
      :img-top: /_static/cts/full_body/03-neutral_stance.gif
      :img-alt: A figure standing relaxed with arms down.

      :bdg-secondary:`hold 7 s` *"Arms down. Relax."*
      +++
      Measures: the resting pose

   .. grid-item-card:: 4 · Left arm up
      :img-top: /_static/cts/full_body/04-left_arm_raise.gif
      :img-alt: A figure raising its left arm sideways to overhead and lowering it.

      :bdg-secondary:`move 5 s` *"Left arm up, overhead."*

      Straight arm, body upright.
      +++
      Tests: the arm reaches overhead

   .. grid-item-card:: 5 · Right arm up
      :img-top: /_static/cts/full_body/05-right_arm_raise.gif
      :img-alt: A figure raising its right arm sideways to overhead and lowering it.

      :bdg-secondary:`move 5 s` *"Right arm up, overhead."*

      Straight arm, body upright.
      +++
      Tests: the arm reaches overhead

   .. grid-item-card:: 6 · Left knee up
      :img-top: /_static/cts/full_body/06-left_leg_raise.gif
      :img-alt: A figure lifting its left knee to about hip height and putting it down.

      :bdg-secondary:`move 5 s` *"Left knee up."*

      To about hip height. The other foot stays put.
      +++
      Measures: how far the other hip moves

   .. grid-item-card:: 7 · Right knee up
      :img-top: /_static/cts/full_body/07-right_leg_raise.gif
      :img-alt: A figure lifting its right knee to about hip height and putting it down.

      :bdg-secondary:`move 5 s` *"Right knee up."*

      To about hip height. The other foot stays put.
      +++
      Measures: how far the other hip moves

   .. grid-item-card:: 8 · Squat twice
      :img-top: /_static/cts/full_body/08-squat_x2.gif
      :img-alt: A figure squatting slowly and standing up, twice.

      :bdg-secondary:`move 10 s` *"Squat twice, slowly."*

      Same depth both times, weight on both legs.
      +++
      Tests: depth, and both knees alike

   .. grid-item-card:: 9 · March in place
      :img-top: /_static/cts/full_body/09-march_in_place.gif
      :img-alt: A figure marching on the spot, lifting its knees in turn.

      :bdg-secondary:`move 6 s` *"March in place."*

      Steady pace, at least three lifts per leg.
      +++
      Tests: the legs alternate

   .. grid-item-card:: 10 · T-pose again
      :img-top: /_static/cts/full_body/10-t_pose_hold_close.gif
      :img-alt: A figure holding both arms straight out to the sides again.

      :bdg-secondary:`hold 6 s` *"T pose again. Hold."*
      +++
      Measures: drift since step 2

.. _cts-full-body-rehearse:

Clear enough space to raise both arms overhead, squat and march, then walk through the cards once
before you record. With a suit, a second person presses space. Every take is kept, so record as many
as you like, but never start two in the same second.

.. _cts-full-body-record:
.. _cts-full-body-check:
.. _cts-full-body-view:

Record and check
----------------

.. agent-prompt:: record and check a full-body conformance take

   Work in my Isaac Capture checkout and follow
   src/python/isaaccapture/cts/full_body/README.md.
   First ask me which device I am testing: the headset's own body tracking, another
   full-body vendor backend in src/core/live_trackers/ with its plugin under
   src/plugins/, or something else.
   Look up anything else you need in the repository.
   If the setup is incomplete, tell me what is missing and ask before you build or install.
   Before recording, check that no tracked file under src/python/isaaccapture/cts/ is
   changed and, for a plugin, that my commit is pushed to its pull request.
   Use the CloudXR service that is running, or start one. I will accept the CloudXR licence
   and connect the headset myself: give me the addresses to open in it, in order, and never
   pass --accept-eula. Start the capture only when I say that I am ready, and give me the
   address to open on this workstation. Wait while I press Start recording and perform.
   Then run the checker, explain each failed check, and package the take. If the report's
   segmentation.label_windows_wellformed line does not say 10 windows, tell me which steps
   have no label: a pass then does not count. With a suit, also read the tail on the
   segmentation.label_alignment line: if it is not close to 2 s, tell me that the step
   windows may be misplaced and the verdict cannot be trusted.
   Do not change tracked files under src/python/isaaccapture/cts/, and never edit,
   rename or delete a take. Report the verdict as printed. Do not upload the archive or post anything.
   Finish with the archive's location and, if I have a pull request, a "Device conformance"
   text for it: suite, take, verdict, archive name with the first 12 characters of its
   SHA-256, and notes on any failed check.

To do it by hand, or when something goes wrong, use
:code-file:`the same guide <src/python/isaaccapture/cts/full_body/README.md>`.

Next: :doc:`submit`.

.. raw:: html

   <script>
   (function () {
     var moved = {
       "how-each-step-runs": "#cts-full-body-pacing",
       "the-ten-steps": "#cts-full-body-steps",
       "rehearse": "#cts-full-body-rehearse",
       "record": "#cts-full-body-record",
       "check": "#cts-full-body-check",
       "view": "#cts-full-body-view",
       "troubleshooting": "#cts-full-body-record"
     };
     var section = window.location.hash.slice(1);
     if (Object.prototype.hasOwnProperty.call(moved, section)) {
       window.location.replace(moved[section]);
     }
   })();
   </script>
