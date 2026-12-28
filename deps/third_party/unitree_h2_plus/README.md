<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Unitree H2 Plus URDF

`H2_Plus.urdf` is Unitree's URDF of the H2 Plus humanoid, used as the kinematic model for the Joint Quality
gate. Only the URDF is vendored: the gate needs kinematics, not meshes.

- Source: <https://github.com/unitreerobotics/unitree_ros/blob/9f64f72886f224f1b9fb040aac9fa80c68864c99/robots/h2_plus/H2_Plus.urdf>
- Upstream revision: `unitreerobotics/unitree_ros` commit `9f64f72886f224f1b9fb040aac9fa80c68864c99`,
  path `robots/h2_plus/H2_Plus.urdf`.
- Size and identity: 103183 bytes, `git hash-object --no-filters` `ebe912c6605124418c516d8ded40eeeb3e736ea9`.
  The URDF is stored in Git LFS (see `.gitattributes`); fetch it with `git lfs pull`.
- License: BSD-3-Clause, Unitree's full text in [`LICENSE`](LICENSE) (the upstream root `LICENSE` at the same
  revision). Ship it with the URDF in any distribution that includes the model.
- Vendored byte for byte; its copyright and license are recorded in the repository's `REUSE.toml`, not in the XML.
  To update, copy the file from a newer revision and change the revision, size and hash above.
