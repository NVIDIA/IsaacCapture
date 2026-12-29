.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _cts-hand:

Hand Suite
==========

.. admonition:: Preview
   :class: caution

   The tolerances are provisional. Treat a result close to a limit as indicative.

One take of eleven gestures shows whether the hand data is complete, human-shaped, placed where the
hands are, and follows each gesture. A 21-joint glove can pass.

.. _cts-hand-pacing:

.. figure:: /_static/cts/hand-pacing.svg
   :alt: Timeline of one take: eleven steps in a row, each a spoken cue, a
         three-count count-in, a beep, a hold and a tick. One step is enlarged.
   :width: 100%

   Listen to the cue, get into the pose on the count, hold from the beep to the tick.

.. _cts-hand-steps:

What you perform
----------------

Both hands perform every step, except the two rolls. Press and touch for real, and keep still during
each hold. Pinch pad to pad, with the other fingers open.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: 1 · Flat on the table
      :img-top: /_static/cts/hand/01-flat_on_table_open.gif
      :img-alt: Both hands lie flat on the table, palms down, fingers together.

      :bdg-secondary:`hold 4 s` *"Rest both hands flat on the table, palms down, fingers together."*
      +++
      Tests: fingers straight, flat and level

   .. grid-item-card:: 2 · Fists
      :img-top: /_static/cts/hand/02-fist.gif
      :img-alt: Two tight fists, thumbs over the fingers; the view circles them to show every side.

      :bdg-secondary:`hold 4 s` *"Make two tight fists."*
      +++
      Tests: how far the fingers curl overall

   .. grid-item-card:: 3 · Pinch: index
      :img-top: /_static/cts/hand/03-pinch_index.gif
      :img-alt: On both hands the thumb closes onto the index fingertip over one second, then holds.

      :bdg-secondary:`hold 3 s` *"Thumb to index fingertip."*
      +++
      Tests: which fingertip is nearest the thumb

   .. grid-item-card:: 4 · Pinch: middle
      :img-top: /_static/cts/hand/04-pinch_middle.gif
      :img-alt: On both hands the thumb closes onto the middle fingertip over one second, then holds.

      :bdg-secondary:`hold 3 s` *"Thumb to middle fingertip."*
      +++
      Tests: which fingertip is nearest the thumb

   .. grid-item-card:: 5 · Pinch: ring
      :img-top: /_static/cts/hand/05-pinch_ring.gif
      :img-alt: On both hands the thumb closes onto the ring fingertip over one second, then holds.

      :bdg-secondary:`hold 3 s` *"Thumb to ring fingertip."*
      +++
      Tests: which fingertip is nearest the thumb

   .. grid-item-card:: 6 · Pinch: little
      :img-top: /_static/cts/hand/06-pinch_little.gif
      :img-alt: On both hands the thumb closes onto the little fingertip over one second, then holds.

      :bdg-secondary:`hold 3 s` *"Thumb to little fingertip."*
      +++
      Tests: which fingertip is nearest the thumb

   .. grid-item-card:: 7 · Palms together
      :img-top: /_static/cts/hand/07-palms_together.gif
      :img-alt: Palms pressed flat together, fingers up, seen first from your side and then from either side.

      :bdg-secondary:`hold 4 s` *"Press your palms together, fingers up."*
      +++
      Tests: the gap between matching fingertips

   .. grid-item-card:: 8 · Fingertips together
      :img-top: /_static/cts/hand/08-tips_together.gif
      :img-alt: Hands raised, palms facing you, move together until the middle fingertips touch.

      :bdg-secondary:`hold 3 s` *"Raise both hands, palms facing you. Touch middle fingertips."*
      +++
      Tests: the gap between the middle fingertips

   .. grid-item-card:: 9 · Right tip roll
      :img-top: /_static/cts/hand/09-right_tip_roll.gif
      :img-alt: Tips touching, the right palm turns out and back; the left hand stays still.

      :bdg-secondary:`turn 6 s` *"Fingertips touching. At the tone, turn the right palm out, then back."*

      Start at the beep and turn at least 90° out. Keep the left hand still.
      +++
      Tests: how much the fingertip gap shifts

   .. grid-item-card:: 10 · Left tip roll
      :img-top: /_static/cts/hand/10-left_tip_roll.gif
      :img-alt: Tips touching, the left palm turns out and back; the right hand stays still.

      :bdg-secondary:`turn 6 s` *"Fingertips touching. At the tone, turn the left palm out, then back."*

      Start at the beep and turn at least 90° out. Keep the right hand still.
      +++
      Tests: how much the fingertip gap shifts

   .. grid-item-card:: 11 · Flat on the table again
      :img-top: /_static/cts/hand/11-flat_on_table_close.gif
      :img-alt: Both hands lie flat on the table again, palms down.

      :bdg-secondary:`hold 4 s` *"Hands flat on the table again."*
      +++
      Tests: the same as step 1

.. _cts-hand-rehearse:

Practice first with :download:`hand-rehearsal.mp3 <hand-rehearsal.mp3>` (about 2 minutes). You cannot
pause or skip a step. Every take is kept, so record as many as you like, but never start two in the
same second. Without speakers, watch the capture panel, or have a helper read the cues aloud.

.. _cts-hand-record:
.. _cts-hand-check:
.. _cts-hand-view:

Record and check
----------------

.. agent-prompt:: record and check a hand conformance take

   Work in my Isaac Capture checkout and follow
   src/python/isaaccapture/cts/hand/README.md.
   First ask me which device I am testing: a plugin under src/plugins/ with a hand_tracker
   device in its plugin.yaml or plugin.yaml.in, the headset's own hand tracking, or
   something else.
   Look up anything else you need in the repository.
   If the setup is incomplete, tell me what is missing and ask before you build or install.
   Before recording, check that no tracked file under src/python/isaaccapture/cts/ is
   changed and, for a plugin, that my commit is pushed to its pull request.
   Use the CloudXR service that is running, or start one. I will accept the CloudXR licence
   and connect the headset myself: give me the addresses to open in it, in order, and never
   pass --accept-eula. Start the capture only when I say that I am ready, and give me the
   address to open on this workstation. Wait while I press Start recording and perform.
   Then run the checker, explain each failed check, and package the take. If the report's
   segmentation.label_windows_wellformed line does not say 11 windows, tell me which steps
   have no label: a pass then does not count.
   Do not change tracked files under src/python/isaaccapture/cts/, and never edit,
   rename or delete a take. Report the verdict as printed. Do not upload the archive or post anything.
   Finish with the archive's location and, if I have a pull request, a "Device conformance"
   text for it: suite, take, verdict, archive name with the first 12 characters of its
   SHA-256, and notes on any failed check.

To do it by hand, or when something goes wrong, use
:code-file:`the same guide <src/python/isaaccapture/cts/hand/README.md>`.

Next: :doc:`submit`.

.. raw:: html

   <script>
   (function () {
     var moved = {
       "how-each-step-runs": "#cts-hand-pacing",
       "the-eleven-steps": "#cts-hand-steps",
       "rehearse": "#cts-hand-rehearse",
       "record": "#cts-hand-record",
       "check": "#cts-hand-check",
       "view": "#cts-hand-view",
       "troubleshooting": "#cts-hand-record"
     };
     var section = window.location.hash.slice(1);
     if (Object.prototype.hasOwnProperty.call(moved, section)) {
       window.location.replace(moved[section]);
     }
   })();
   </script>
