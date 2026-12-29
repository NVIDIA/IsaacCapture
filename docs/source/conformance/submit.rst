.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _cts-submit:

Submit the Take
===============

For devices that provide hand or full-body poses. Send us the take you recorded, together with the
pull request it belongs to.

.. figure:: /_static/cts/submit-flow.svg
   :alt: Build the plugin, open a pull request, test conformance, then submit the take. The pull
         request link goes into the form. If the verdict is fail, find the cause, fix it, push and test
         again.
   :width: 100%

Before you submit
-----------------

- Your plugin is in an open pull request (:doc:`/development/contributing`).
- You recorded the take from a commit you pushed to it: :doc:`overview`.
- You have the archive, ``<take>-hand.<verdict>.zip`` or ``<take>-body.<verdict>.zip``. The agent
  packages it for you. To do it by hand, follow "Submit" in :code-file:`the guide
  <src/python/isaaccapture/cts/README.md>`.

The form is for integration pull requests. If you tested a headset's own tracking without one, keep
the take for your own review.

Submit
------

#. Open the form, sign in with a Google account, paste the link to your pull request and upload the
   archive. Send one form per archive.

   .. button-link:: https://forms.gle/hLqAhNkae4bhAUX79
      :color: primary

      Open the submission form

#. Add the "Device conformance" text that the agent gives you to your pull request description, so
   the pull request names the take.

We re-run the checker on your take and reply on the pull request.

.. note::

   The archive holds recorded human motion and details of your workstation. Send it through the
   form only, never in the pull request.

.. _cts-overview-verdicts:

What your verdict means
-----------------------

You can submit any verdict.

.. list-table::
   :widths: 20 80

   * - ``pass``
     - Nothing in the take argues against the integration. Before you submit it, read the
       ``segmentation.label_windows_wellformed`` line of the report: it must say 11 windows for hand
       or 10 for full body. With fewer, or no labels at all, some poses were not checked and the
       ``pass`` does not count. For a full-body take with a suit, the tail on the
       ``segmentation.label_alignment`` line must also be close to 2 s.
   * - ``fail``
     - The checker puts a failure down to the device or its plugin. Read the failed checks first: a
       damaged labels file can also cause one. Fix the cause and record again, or submit with an
       explanation.
   * - ``retake``
     - A step was not performed as asked. The device is not blamed. Record again.
   * - ``insufficient_data``
     - The take cannot answer the question. Check that the device streamed, then record again.

.. raw:: html

   <script>
   (function () {
     var moved = {
       "submit-your-results": "#cts-submit",
       "open-your-integration-pull-request": "#before-you-submit",
       "record-and-check-one-take-per-suite": "#before-you-submit",
       "package-the-take": "#before-you-submit",
       "submit-the-form": "#submit",
       "describe-the-take-in-your-pull-request": "#submit",
       "what-happens-next": "#submit"
     };
     var section = window.location.hash.slice(1);
     if (Object.prototype.hasOwnProperty.call(moved, section)) {
       window.location.replace(moved[section]);
     }
   })();
   </script>
