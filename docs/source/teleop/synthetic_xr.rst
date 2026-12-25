.. SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
.. SPDX-License-Identifier: Apache-2.0

Synthetic XR Teleoperation
==========================

**Build and automate teleoperation from your desktop, without an XR headset.**
Supply virtual controller inputs through IWER and use the same WebXR, CloudXR
and native robot-control path as a human operator. Start with Franka stacking,
then bring your own task logic.

Franka simulation example
-------------------------

The example locates a cube, approaches it, closes the gripper, lifts it and
places it on another cube. It repeats the transfer to build a three-cube stack
and the default command stops after one successful native episode export. No
recorded human movement or manual controller positioning is required.

The host-side ``stack_logic.py`` reads cube and gripper poses from Lab and
chooses the next gripper target. A bridge converts that target into synthetic
XR controller input. **Lab's native IK calculates the joint commands.** The
Franka you see in the browser is the streamed result of the simulation.

.. doc-video:: ../_static/franka-synthetic-xr-multi-episode-2x.mp4

**Earlier preview: three episodes at 2× speed.** The browser and Synthetic XR input are on the
left; Isaac Lab is on the right. After each native export, Lab randomizes the
cube layout and the same action logic starts the next episode. The original
full-speed recording and native artifacts are retained with the run evidence.

One shared robot-control path
-----------------------------

A human observes the streamed scene and moves a physical controller. Automation
reads numerical scene feedback and generates virtual controller poses. Both
feed the same downstream path in this Franka example:

.. figure:: /_static/synthetic-xr-shared-flow.svg
   :alt: Human: streamed scene, visual decisions, physical controller movement and tracked poses. Automation: numerical Lab feedback, task logic, coordinate conversion and IWER poses. Both converge at WebXR and CloudXR, then native retargeting, Lab IK and simulated robot motion. Rendered images return to the browser; added numerical feedback returns to the script.
   :width: 100%
   :target: ../_static/synthetic-xr-shared-flow.svg

   Different input producers; shared transport, retargeting, IK and simulation.
   Open the diagram to view it at full size.

The numerical feedback is an extra, read-only observation path for the script.
In the human workflow, the operator sees the cubes and robot in streamed images;
this example's structured cube-pose feed is not part of that browser view.

The script generates intermediate **3D positions and orientations**, rather
than joint angles or directional button presses. The bridge accounts for robot,
world and XR coordinates and the controller/gripper offsets. Native retargeting
maps the resulting controller poses back to robot targets; IK acts inside Lab.
Trigger values close or open the gripper, just as a physical trigger would.

.. _try-the-example:

Record one episode
------------------

Use a graphical Linux x86-64 host with a supported NVIDIA GPU/driver, Chrome,
Git, Git LFS, curl, uv, Node.js 20+, npm and ``libnss3-tools``. Run from a
desktop terminal in the repository root. Use an up-to-date Google Chrome and an
unlocked graphical desktop. Keep the browser tab visible
and prevent desktop auto-lock until recording finishes. Use
``--browser /path/to/chrome`` to select it and ``--check`` to check prerequisites
before setup:

.. code-block:: bash

   ./examples/synthetic_xr/run.sh \
     --lab-root /absolute/path/to/IsaacLab \
     --task IsaacContrib-Stack-Cube-Franka-IK-Abs \
     --dataset_file ./recordings/franka.hdf5

Supply your existing Isaac Lab checkout with the required ``--lab-root`` path.
The launcher checks its SDK lock before installing the public SDK and building
the feature client. It then connects the browser, records one seed-42 stacking
episode, verifies native export and cleans up. This is the currently supported
task. The launcher does not select or clone Lab; a supplied path does not
establish SDK or task compatibility.
The launcher defaults child-process CPU math threads to one, preserving explicit
thread settings. It checks browser capabilities and fresh XR feedback before motion.
Tested Chrome versions: 139.0.7258.127 and 159.0.8154.112 (stable package).
Accept the NVIDIA license and temporary certificate-trust prompts, or pass
``--accept-eula --trust-localhost`` for unattended runs.

Pass ``--sdk-version 1.7.135`` to require an exact public SDK version.
The selected Lab lock must agree; the launcher preserves that SDK and checks
its installed identity and Lab imports before recording.

Success prints ``PASS`` and saves the native ``franka.hdf5`` dataset plus
``franka.run/verification.json`` and logs. Use a new filename for every run;
an exported file alone is not success.

Run with a coding agent
-----------------------

Run this prompt in a terminal-capable coding agent opened in this repository
checkout on the simulation host:

.. code-block:: text

   Use skills/record-synthetic-xr/SKILL.md to record one Franka
   stacking episode. Return the native HDF5 dataset and verification result.

The :code-file:`skill <skills/record-synthetic-xr/SKILL.md>` uses the same
launcher. License or certificate-trust decisions may still need your input.
Request a video or specify an output path in the prompt when needed.

Bring your own task logic
-------------------------

Keep the virtual controller and native pipeline; change the decisions that
drive them. For example, a pick-and-place script could choose a destination
region instead of another cube as the placement target.

**Reuse task logic across input sources.** Keep approach, grasp, transfer and
release decisions separate from input generation. The example's
:code-file:`shared task logic <examples/synthetic_xr/python/isaaccapture_examples/synthetic_xr/franka/task_plan.py>`
uses input-specific adapters for XR controller poses, keyboard events or gamepad
values. XR uses the WebXR/CloudXR path; the keyboard/gamepad adapters target
Lab's native input path.

.. code-block:: text

   Your task logic
     observe object and gripper poses
     choose approach -> grasp -> lift -> destination -> release
     generate gripper targets and open/close commands
         |
         v
   Robot-specific pose bridge -> browser API / IWER
         |
         v
   Shared WebXR -> CloudXR -> retargeting -> IK -> robot simulation

Start with the shipped :code-file:`stacking implementation <examples/synthetic_xr/python/isaaccapture_examples/synthetic_xr/franka/stack_logic.py>`.
It uses ``FrankaTaskSession`` to observe the scene, move the tool and operate the
gripper. Replace its task decisions while keeping the session interface:

.. code-block:: python

   from isaaccapture_examples.synthetic_xr.franka.session import FrankaTaskSession

   with FrankaTaskSession(
       observation_dir="run/observations", output="run/my-task"
   ) as session:
       observation = session.observe()
       # Your logic chooses a world-space tool target and unit xyzw quaternion.
       session.move_tool(target_position, target_quaternion, seconds=2)
       session.set_gripper(closed=True)
       # Continue your approach, transfer and release sequence.
       session.wait_for_export()

The snippet illustrates the interface; the linked stacking implementation is
the complete runnable example. Positions use metres in the simulator's Z-up
world frame. ``move_tool`` targets the gripper tool frame; the Franka adapter
handles its offset and conversion into XR controller poses. The browser still
sends controller input through the shared native pipeline.

**Define success as well as motion.** An application success callback receives
a detached observation after each simulation step and returns ``True`` only
when the task's actual completion criteria hold. Start the observer with
``--success my_task:is_success`` to select your callback. Lab applies its
consecutive-success requirement and performs the native episode export.
``wait_for_export`` confirms export and orderly observer completion; it never
forces a successful result. Without a callback, the original stacking success
criterion remains in effect.

The session retains command receipts, native-action
acknowledgements and named observations so you can inspect an unexpected result.
Another robot needs its own supported pose adapter and task configuration.
This interface supplies controller input; task planning, collision avoidance
and application-specific correctness remain the application's responsibility.
