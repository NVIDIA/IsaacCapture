<!--
SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Glove joint angles → anatomical hand: calibration tools

This directory generates the fitted constants of the RevoHuman `anatomical` hand mapping directly into
`core/anatomical_calibration.inc` (single source of truth) and verifies them against the C SDK and the C++ plugin.
The plugin uses this one mapping for PTV1 and P1 (see the plugin README).

## The `anatomical` mapping

A mirror-symmetric, fixed-length human hand skeleton driven by the exoskeleton link rotations, with single-joint
static LBS taxel binding.

- **Fingers**: each phalanx keeps its length and turns with the exo link riding it, relative to that link at the flat
  pose `q*`. The MCP roots sit on one common finger plane; left and right share bone lengths and mirrored palm
  geometry.
- **Thumb**: the CMC is a fixed functional centre of rotation. The metacarpal is a rigid bone from the CMC to the MCP
  point the exo PIP link carries; the proximal phalanx is rigid in the PIP link frame, the distal phalanx in the DIP
  link frame.
- **Taxels**: each taxel binds to the joint at the base of the bone its link rides (one joint, weight 1), at `q*`,
  short of that joint by one static offset per link (`taxel_bind`).

`anatomical_model.py` is the numpy reference of this mapping; it reads the fitted constants straight from
`core/anatomical_calibration.inc`, and `export_fixture.py` generates the C++ parity fixture from it.

## Where each constant comes from

`core/anatomical_calibration.inc` holds only the constants fitted from paired recordings (group 2). At start-up
`core/anatomical.cpp` completes each hand with the geometry of the C SDK hand model at `q*` (group 1). The constants
of group 3 are chosen values written in the source. Each group answers three questions: where the generator is, which
recordings it uses, and where it holds.

### 1. Read from the C SDK hand model at start-up

| Constant | Derivation |
|---|---|
| Finger MCP/PIP/DIP link rotations at `q*` | `rh_hand_points` at `q*`, in `palm_link` |
| Thumb CMP origin, CMR/PIP/DIP rotations, link offsets along CMP → CMR → MCP → PIP → DIP | `rh_hand_points` at `q*`; each child origin in its parent link frame |
| Thumb dorsal directions (metacarpal, proximal, distal) | SDK thumb keypoints and DIP link at `q*`, with the flat thumb shape of group 3 |
| Wrist | SDK wrist keypoint at `q*` (`rh_hand_keypoints`) |

- **Generator**: `complete()` in `core/anatomical.cpp`, run once per hand when `HandModel` is constructed; the Python
  reference is `anatomical_model.sdk_geometry()`. `core/anatomical_calibration.inc` pins the URDF SHA-256 of the hand
  model the fit was made on; any other hand model fails at start-up.
- **Recordings**: none.
- **Scope**: every glove unit of the pinned PTV1 and P1 hand models of C SDK 0.1.3. The two hand models give identical
  exo link rotations in `palm_link`; P1 has no tactile sensors, so the taxel binding applies to PTV1 only.

### 2. Fitted from paired recordings (`core/anatomical_calibration.inc`)

| Constant | Fit (`fit.py`) |
|---|---|
| `q*` (`flat_angles`) | mirror-symmetric average of `flat_open` median glove angles across all paired recordings, keeping only fingers whose SDK flat fingertip lies within `10 mm` of `plane_x` |
| Finger root, direction and three bone lengths | mirror-symmetric `soft_l1` least squares against all four phalanx joints of the reference trajectories (weighted toward quasi-static frames) together with static-LBS link taxel residuals, regularized toward the reference bone lengths and palm width |
| Thumb `cmc`, `mcp_in_pip`, `ip_in_dip`, `tip_in_dip`, metacarpal length | mirror-symmetric least squares against the reference thumb trajectory, equalized 4-finger pinch contact (`8 mm` pad-to-pad target in dual-hand synchronized pinch dwell windows), PIP/DIP link taxel residuals, flat-pose coplanarity and `-5°` MCP flexion floor |
| `taxel_bind` | per link, closed-form weighted mean of $\Delta R_l(q)^T(P_j(q) - p_l(q))$ across all paired recordings (fist and pinch frames weighted `4×`, finger proximal phalanges `6×`) |

- **Generator**: `calibrate_anatomical.py --export` runs `fit.fit_symmetric()` → writes
  `core/anatomical_calibration.inc` directly → runs `export_fixture.py` to update
  `tests/cpp/plugins/revohuman/anatomical_expected.inc`. `calibrate_anatomical.py --check` refits from the recordings,
  checks every committed constant in `core/anatomical_calibration.inc` within `1e-5 m`, and runs
  `export_fixture.py --check`.
- **Recordings**: 4 independent paired calibration recordings (~90 s each) across two adult wearers and four PTV1
  glove units (two left, two right), named in `DEFAULT_LEFT_RECORDINGS` and `DEFAULT_RIGHT_RECORDINGS` of
  `calibrate_anatomical.py`:
  - left hand: 2 paired recordings (`calib_2026-12-07_013732_left_glove_mirror_right`,
    `calib_2026-12-07_045718_left_glove_mirror_right`);
  - right hand: 2 paired recordings (`calib_2026-12-07_024226_right_glove_mirror_left`,
    `calib_2026-12-07_050012_right_glove_mirror_left`).

  Each recording pairs 200 Hz raw 21D RevoHuman encoder angles with ~75 Hz OpenXR hand tracking 26-joint positions of
  the bare hand (the other hand, mirrored) on a shared `CLOCK_MONOTONIC` timeline across 6 guided steps (`flat_open`,
  `sync_flex_fist`, `single_finger_flex`, `thumb_circumduction`, `thumb_pad_pinches`, `flat_close`). The four paired
  calibration recordings are published alongside the CTS submission archive so the fit can be reproduced with
  `calibrate_anatomical.py --calib-dir <dir> --check`. **No hand-capture certification takes are used in the fit.**
- **Fit target**: the constants are fitted to reference trajectories, not to ground truth. The references come from
  OpenXR hand tracking on a Meta Quest headset, which tracks the bare hand (the other hand, mirrored) as it performs
  guided calibration steps (flat hand, fist, single-finger flexion, thumb circumduction, thumb pad pinches). The fit
  runs offline: at runtime the skeleton is a fixed function of each frame's glove joint angles, with no per-frame
  constraint.
- **Scope**: each glove's joint angles drive the pinned SDK link rotations, so the structural skeleton properties
  (constant bone lengths, fixed MCP/CMC roots, all 26 joints valid whenever encoder angles are valid) hold by
  construction for every wearer and glove unit of the pinned PTV1 and P1 hand models (asserted by
  `revohuman_core_tests`). The fitted constants are one nominal adult set shared across wearers and glove units; the
  mapping does not rescale bone lengths or palm width per wearer. To calibrate for a markedly different hand size or
  new hardware, collect paired recordings in the format below and rerun
  `calibrate_anatomical.py --calib-dir <dir> --export`.
- **Measured tactile motion drift (241 taxels, static LBS vs. the C SDK taxels)**:
  - across the 4 paired calibration recordings: median `2.2–2.9 mm`, P95 `6.2–7.3 mm` (all 241 taxels);
  - across 3 held-out multi-unit PTV1 recordings (other glove units): median `3.2–4.7 mm`, P95 `7.5–9.3 mm`.

### 3. Chosen, not fitted

| Constant | Where | Role |
|---|---|---|
| Finger plane X, `15.5 mm` (`PLANE_X_M`) and `10 mm` flat-tip tolerance (`FLAT_TIP_TOL_M`) | `fit.py` | common X of the finger MCP roots (stored in `.inc`); rejects hyperextended or curled `flat_open` fingers from `q*` |
| Thumb metacarpal nominal length `46.2 mm` (`THUMB_METACARPAL_NOMINAL_M`) | `fit.py` | **both initial estimate and soft prior** ($\sigma = 3\text{ mm}$, bounds `42–52 mm`) |
| OpenXR-to-SDK length blend (`0.35`, `OPENXR_LENGTH_BLEND`) and flat splay blend (`0.25`, `OPENXR_SPLAY_BLEND`) | `fit.py` | keep bare-hand OpenXR proportions at adult PTV1 exoskeleton scale for low static-LBS taxel drift |
| Pinch contact target `8 mm` (`PINCH_CONTACT_M`, weight `10`, equalized across 4 fingers), `14 mm` OpenXR pinch floor (`OPENXR_PINCH_FLOOR_M`), taxel weights (`finger = 2.5`, `thumb = 2.0`, grip `4×` / proximal `6×`), thumb MCP ROM floor `-5°` | `fit.py` | balance pad-to-pad pinch contact, joint tracking, natural flat thumb posture and tactile binding |
| Flat thumb dorsal shape (`10°` MCP, `5°` IP flexion) | `anatomical_model.py`, `core/anatomical.cpp` | thumb dorsal (nail) directions at `q*` |
| Metacarpal lengths `65 / 62 / 57 / 52 mm` | `anatomical_model.py`, `core/anatomical.hpp` | place only the `METACARPAL` and `PALM` joints |
| Joint radii | `core/anatomical.hpp` | display only |

- **Generator**: the source files named above; changing any fit constant, prior, weight or bound changes the fitted
  constants, so rerun `calibrate_anatomical.py --export`.
- **Recordings**: none.
- **Scope**: nominal adult values, the same for every wearer and glove unit.

## Paired recording format (`.npz` + `.json`)

Each paired calibration recording consists of `<stem>.npz` and a sidecar `<stem>.json` on the same `CLOCK_MONOTONIC`
nanosecond timeline:

- `<stem>.npz`:
  - `mode`: string naming the recording side and mirror convention (`left_glove_mirror_right`,
    `right_glove_mirror_left`, or same-side);
  - `glove_<side>_t` `(M,) int64`, `glove_<side>_q` `(M, 21) float64` (radians in C SDK joint order),
    `glove_<side>_valid` `(M,) uint32` (`0x1fffff` when all 21 joints are valid);
  - `openxr_t` `(N,) int64`, `openxr_<src>_pos` `(N, 26, 3) float64` (OpenXR 26-joint positions in metres),
    `openxr_<src>_valid` `(N, 26) bool`.
- `<stem>.json`: `{"steps": [{"label": "...", "start_ns": int, "end_ns": int}, ...]}` containing at least
  `flat_open`, `sync_flex_fist`, and `thumb_pad_pinches`.

## Files

| File | Role |
|---|---|
| `sdk.py` | ctypes access to the C SDK forward kinematics, keypoints and taxel layout |
| `anatomical_model.py` | numpy reference of the `anatomical` mapping; parses `core/anatomical_calibration.inc` directly |
| `fit.py` | per-recording reference trajectories and multi-recording mirror-symmetric fit |
| `calibrate_anatomical.py` | single entry point: paired recordings → `core/anatomical_calibration.inc` (+ `export_fixture.py`) and `--check` |
| `export_fixture.py` | exports and verifies `tests/cpp/plugins/revohuman/anatomical_expected.inc` from `core/anatomical_calibration.inc` |

## Usage

```bash
# Minimal environment (numpy and scipy only; no external MCAP or CTS reader required).
uv venv -p 3.11 .venv && uv pip install -p .venv/bin/python -r requirements.txt
export REVOHUMAN_LIB=<repo>/install/plugins/revohuman/librevohuman.so.0.1.3   # the default

# Fit from the paired recordings in <dir> and write
# core/anatomical_calibration.inc and tests/cpp/plugins/revohuman/anatomical_expected.inc:
.venv/bin/python calibrate_anatomical.py --calib-dir <dir> --export

# Verify that a fresh fit matches committed core/anatomical_calibration.inc and anatomical_expected.inc:
.venv/bin/python calibrate_anatomical.py --calib-dir <dir> --check

# Or name the recordings of each hand:
.venv/bin/python calibrate_anatomical.py --left <left>.npz ... --right <right>.npz ... --export
```
