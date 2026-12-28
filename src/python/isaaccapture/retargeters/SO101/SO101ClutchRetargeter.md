<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SO101ClutchRetargeter

`SO101ClutchRetargeter` outputs a 7-D `ee_pose` like [`Se3AbsRetargeter`](../Se3AbsRetargeter.md)
but clutch-rebases the **full pose** around
an origin captured on engage (no teleport): it re-latches both the home position and the home
orientation on every engage and composes the orientation delta on the **left** (base frame),
with no fixed calibration offset. It engages on `RUNNING` **and**
`squeeze > squeeze_threshold`, re-seeds its held pose from the configured home on `reset`,
and can latch its home position from the arm's measured EE pose.

## Why a clutch

`Se3AbsRetargeter` maps the controller's absolute pose straight to the EE target, so engaging
teleop teleports the arm to wherever the controller happens to be. `SO101ClutchRetargeter`
instead latches an **engage origin** and drives the EE from the *delta* relative to it, keeping
position-control IK (`use_relative_mode=False`): it emits an **absolute** target, just rebased.

Each engaged frame emits:

```text
pos = home_pos + position_scale * (grip_pos - origin_pos)
rot = (R_ctrl @ R_origin^-1) @ R_home
```

On the engage frame `grip_pos == origin_pos` and `R_ctrl == R_origin`, so the output is
*exactly* the home pose whatever the scale -- no teleport. Because the orientation delta is
left-composed, a hand rotation about base Z maps to an EE rotation about base Z.

### Frames

The controller stream reaching `SO101ClutchRetargeter` must already be expressed in the robot
**base** frame. In Isaac Lab the `IsaacTeleopDevice` rebases it upstream via its
`target_frame_prim_path` (set to the robot base), composing `base_T_world` onto the XR anchor
before the controllers are transformed; standalone graphs use `ControllersSource.transformed`.
The clutch applies the delta directly, with no world->base rotation of its own.

Under an upstream rigid rebase `p -> R @ p + t` the rebase's translation `t` cancels exactly
in `grip_pos - origin_pos`. Its rotation `R` does not: it rotates the translation delta and
conjugates the orientation delta, so a wrong rebase rotation mis-maps *both* channels -- a hand
push along +X can come out as EE motion along +Y. That rebase is static configuration and nothing
in the retargeter can validate it.

### Engaging

Engagement is `execution_state == RUNNING` **and** `squeeze > squeeze_threshold`. The two
conjuncts are different things and both are load-bearing: `squeeze` is *operator intent*, while
`execution_state` is *system readiness*. An owning application that is still homing the arm
should hold `STOPPED` so a squeeze cannot latch a home the arm has not reached yet -- which also
makes it safe to supply the real home late, via
`set_home_base_T_ee`, when the retargeting
graph must be built before the arm is homed. Calling that method on every disengaged frame of a
`RUNNING` session is equally sound, and is what an owner whose arm moves while disengaged wants;
see [its own documentation](clutch_retargeter.py#L401-L428), where the constraint is the engaged state rather than the cadence.

Latching uses a **pending-latch sentinel**: the latch is *owed* until a frame arrives that can be
trusted, and it is re-armed on every disengaged, dropped, invalid or degenerate frame. Both halves
matter. Re-arming on dropped frames in particular is what prevents a jump when the operator
releases and re-squeezes *across* a tracking dropout -- the squeeze is unobservable inside the
gap, so without it the clutch would rebase against the previous engagement's origin and command
the whole accumulated hand motion at once.

Owning loops should read [`is_engaged`](clutch_retargeter.py#L494) rather than re-deriving
engagement from the squeeze: its rising edge *is* the latch frame, including the cases where the
latch was deferred by an unusable frame the loop cannot observe.

### The home

`home_base_T_ee` is a **required** `base_T_ee` 4x4 transform and **both** blocks are used: the
translation seeds the home position, the rotation seeds the home orientation. Its rotation block
must be a proper rotation (orthonormal, `det == +1`); a scaled or reflected block would still
normalize to a unit quaternion and command a quietly wrong orientation, so it is rejected at
construction.

Home latching on each engage is deliberately **asymmetric**: the home *position* comes from the
arm's measured pose when `MEASURED_BASE_T_EE_INPUT` is connected and carries a pose on the engage frame (so an arm that sagged while disengaged is not snapped back to a stale command), while the home
*orientation* is always the last commanded rotation. With no measured pose on that frame the
home position is the last commanded position. The 5-DOF wrist tracks orientation only
softly, so latching the measured orientation would inject that tracking offset into the command on
every re-clutch.

> [!WARNING]
> The consequence is that `MEASURED_BASE_T_EE_INPUT` **cannot deliver rotation**. With a measured
> pose on the engage frame, an owner
> whose arm has rotated away from the configured home engages at the measured position and the
> *stale* orientation -- see [the attribute's own documentation](clutch_retargeter.py#L253-L278). When the
> arm's achieved rotation is what must be engaged against,
> `set_home_base_T_ee` is not the preferred
> route, it is the only one: it reads both blocks.

`MEASURED_BASE_T_EE_INPUT` is declared `OptionalType` and a consumer **may omit it entirely**
from `connect()` -- optional inputs are exempt from the missing-input check. A consumer whose
owning task slews the arm to a known configured home (Isaac Lab) legitimately leaves it unwired
and rides the last-commanded fallback; that is a designed path, not degraded mode, so it is
silent.

What `OptionalType` does **not** buy is the right to skip a key you *did* wire. When the input
is connected to a `ValueInput` leaf, that leaf is an external graph input, and `TeleopSession`
validates every external leaf name is present in `external_inputs` on **every** step,
independently of `OptionalType`. Such a producer must send the key unconditionally, carrying an
absent `OptionalTensorGroup` on frames with no pose.

### Latch permission

`ENGAGE_PERMITTED_INPUT` is an optional boolean the owner sets when a jump-free engage is possible *right now*. It is read **only** on a
frame where a latch is owed, so it gates the **latch** and never the engagement: revoking it
mid-engagement does nothing, and `is_engaged`
remains exactly `_origin is not None`. Absent, unwired, or `True` all mean permitted, so an
existing consumer is unaffected.

It is an **enable precondition, not a safety-rated stop**. Denial does not disengage and does not
re-arm anything; it holds the pending latch until a permitted frame arrives, and the latch then
fires against *that* frame's controller pose, not the one it was first squeezed at. The same
`ValueInput`-leaf rule as `MEASURED_BASE_T_EE_INPUT` applies: a producer that wires it must
send the key on every step.

The motivating consumer is `examples/robot_viz`, whose owner shows the operator an SO-101
follower before engaging and withholds permission until the operator's wrist is turned the way
that arm is -- see [that example's README](../../../../../examples/robot_viz/README.md).

### Reset

On `execution_events.reset` the held pose is re-seeded from the **configured** home -- the
transform most recently given to the constructor or to
`set_home_base_T_ee` -- and the latch is re-armed.

The seed is a *static configured* transform, never live arm state, and that is the whole point.
The reset pulse can reach the retargeter on either side of the owner's actual teleport (Isaac
Lab's `record_demos.py` fires it from a headset control event *before* the teleport and from a
success condition *after* it), so anything read from the arm at reset time is stale on one of
those orderings.

The owning task is expected to slew the arm to that same configured pose on reset -- Isaac Lab's
robot `init_state` does exactly that -- which is what makes the re-seed jump-free. An owner
whose reset does *not* move the arm should keep the configured home up to date with
`set_home_base_T_ee`, or simply not fire `reset`.

"Never live arm state" scopes to the **re-seed**, not the whole frame. A frame carrying `reset`
can also latch the clutch, and the re-seed does not change how that latch behaves: the normal
engage rule applies, so on such a frame the home position comes from `measured_base_T_ee` when it
is connected and carries a pose on that frame, not from the re-seed. That does **not** escape the
ordering problem above -- the grip
validity flag and the squeeze qualify the *controller* pose, and say nothing about whether the arm
has been teleported yet, so on a reset-before-teleport ordering that measurement is the previous
episode's arm state. No consumer wires both today; one that does should either not fire `reset`
on a frame it also engages, or leave the measured input unwired. Without a measurement on that
frame, the latch uses the position just re-seeded from the configured home. The re-seed's own job is
unaffected: it defines what the retargeter holds, and re-latches *from*, when nothing engages.

> [!NOTE]
> There is deliberately **no** `orientation_offset`. It is not merely unnecessary, it is
> wrong: appending a fixed offset gives `(R_ctrl . R_origin^-1 . R_home) . R_off`, and on the
> engage frame `R_ctrl == R_origin`, so the output is `R_home . R_off != R_home` -- breaking
> the no-teleport invariant. Worse, because `R_home` re-latches from the last *commanded*
> rotation, the error compounds as `R_off`, `R_off^2`, `R_off^3` over successive re-clutches.

> [!NOTE]
> Orientation **wind-up** is a real property of this algebra and is preserved intentionally: the
> commanded rotation is unbounded in SO(3) across repeated re-clutches, and `wrist_roll` sits in
> the null space of the 5-DOF position objective.

Also note that `position_scale` applies to **translation only** -- the orientation delta is
always 1:1, since a scaled rotation is disorienting and the 5-DOF wrist tracks orientation softly
anyway. A value `< 1` shrinks robot travel relative to hand travel, which is what lets a
comfortable operator arm sweep (~0.7 m) stay inside the SO-101's ~0.35 m reach.

See [SO-101 setup](README.md#use-it-from-python) for the Python pipeline and validation.
