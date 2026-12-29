.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

.. _device-interface-device-plugin:

Add a New Device
================

Connect hardware that Isaac Capture does not support yet: write a plugin for it and, if it provides
hand or full-body poses, test the data it delivers and send us the result.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: 1 · Build the plugin
      :link: add_device/build_plugin
      :link-type: doc

      Publish your hardware's data to Isaac Capture, then open a pull request.

   .. grid-item-card:: 2 · Test conformance
      :link: /conformance/overview
      :link-type: doc

      Gloves and suits: record one scripted take and check it.

   .. grid-item-card:: 3 · Submit the take
      :link: /conformance/submit
      :link-type: doc

      Send us the take with the link to your pull request.

Find your path
--------------

.. list-table::
   :header-rows: 1
   :widths: 24 50 26

   * - Your device provides
     - What to build
     - Conformance test
   * - Hand poses
     - A plugin that injects both hands with ``HandInjector``. Start from an existing glove in
       :code-dir:`src/plugins`.
     - :doc:`Hand </conformance/hand>`
   * - Full-body poses
     - A vendor backend and its plugin: :ref:`vendor-selection`.
     - :doc:`Full body </conformance/full_body>`
   * - Camera images
     - A camera plugin: :doc:`/device/cameras/add_camera`.
     - None
   * - Other data, such as pedals
     - A schema, a plugin and a tracker: :doc:`add_device/build_plugin`.
     - None

.. toctree::
   :hidden:
   :titlesonly:

   1 · Build the plugin <add_device/build_plugin>
   2 · Test conformance </conformance/overview>
   3 · Submit the take </conformance/submit>

.. raw:: html

   <script>
   (function () {
     var moved = {
       "step-1-define-the-data-schema": "add_device/build_plugin.html#step-1-define-the-data-schema",
       "step-2-implement-a-device-plugin": "add_device/build_plugin.html#step-2-implement-a-device-plugin",
       "step-3-implement-a-tracker": "add_device/build_plugin.html#step-3-implement-a-tracker",
       "schema-based-trackers-manifest": "add_device/build_plugin.html#schema-based-trackers-manifest",
       "schema-based-tracker-manifest": "add_device/build_plugin.html#schema-based-tracker-manifest",
       "hand-written-trackers": "add_device/build_plugin.html#hand-written-trackers",
       "step-4-implement-a-simple-c-printer-optional": "add_device/build_plugin.html#step-4-implement-a-simple-c-printer-optional",
       "schema-io-example-build-and-run": "add_device/build_plugin.html#schema-io-example-build-and-run",
       "schema-io-example": "add_device/build_plugin.html#schema-io-example"
     };
     var section = window.location.hash.slice(1);
     if (Object.prototype.hasOwnProperty.call(moved, section)) {
       window.location.replace(moved[section]);
     }
   })();
   </script>
