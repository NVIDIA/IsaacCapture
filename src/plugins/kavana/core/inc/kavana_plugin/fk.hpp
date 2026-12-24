// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace plugins
{
namespace kavana
{

// Hand forward kinematics: 20 joint angles in degrees -> the 26 OpenXR hand joints, relative to the WRIST joint.
//
// The model. Each digit is a chain of three bones hung on its base joint (the thumb's CMC, a finger's MCP), posed in a
// palm frame (x radial, y distal, z the palm normal toward the back of the hand; palmar p = -z):
//
//     u    = sin(abd) x + cos(abd) y                     the base bone's direction in the palm plane
//     axis = u x p                                       the base joint's flexion axis
//     d0   = cos(flex0) u + sin(flex0) p                 base bone
//     n1   = roll(axis, d0, roll_mid);  d1 = rotate(d0, n1, flex1)
//     n2   = roll(axis, d1, roll_tip);  d2 = rotate(d1, n2, flex2)
//     joint[k + 1] = joint[k] + length[k] d[k]
//
// rotate() is Rodrigues; roll(axis, d, r) projects axis onto the plane normal to d, normalises it and turns it by r
// about d, so a bend roll tilts a joint's flexion plane about the bone before it (how a thumb curls across the palm).
// With `distal_about_middle_axis` set for a digit, its distal joint flexes about n1 (a hinge chain) instead of n2.
// Each bone's back-of-hand direction is the palm's dorsal (-p) carried through the same rotations.
//
// The wrist. WRIST sits `wrist_to_middle_knuckle` behind MIDDLE_PROXIMAL along its own -Z: the hand's distal axis (+y),
// or `wrist_forward` when the geometry knows it, laid in the plane below. Its frame is levelled: +Y is the normal
// (dorsal side) of the least-squares plane through the four fingers' PROXIMAL..TIP joints at zero angles, so a flat
// hand on a level wrist reads level. PALM is midway between WRIST and MIDDLE_PROXIMAL; each finger's METACARPAL a
// quarter of the way from WRIST to that finger's PROXIMAL.
//
// Joint frames follow OpenXR: -Z along the bone toward the fingertip, +Y toward the back of the hand, X = Y x Z.
// A joint's bone runs to the next joint of its chain; a tip copies its distal joint's frame; PALM copies WRIST's.
//
// A right hand is the left hand's mirror image through the wrist's YZ plane: position (x, y, z) -> (-x, y, z),
// orientation (qx, qy, qz, qw) -> (qx, -qy, -qz, qw). Both stay proper right-handed OpenXR frames.

//! Angles forward_kinematics() reads, in order.
inline constexpr std::size_t kFkAngleCount = 20;
//! Joints it gives, XrHandJointEXT order.
inline constexpr std::size_t kFkJointCount = 26;

//! The angles' names, in the order forward_kinematics() reads them (a trained model's `classes`).
inline constexpr std::array<std::string_view, kFkAngleCount> kFkAngleNames{
    "thumb.cmc_flex",  "thumb.cmc_abd",   "thumb.mcp_flex", "thumb.ip_flex",   "index.mcp_flex",
    "index.mcp_abd",   "index.pip_flex",  "index.dip_flex", "middle.mcp_flex", "middle.mcp_abd",
    "middle.pip_flex", "middle.dip_flex", "ring.mcp_flex",  "ring.mcp_abd",    "ring.pip_flex",
    "ring.dip_flex",   "pinky.mcp_flex",  "pinky.mcp_abd",  "pinky.pip_flex",  "pinky.dip_flex",
};

//! The joints' names, XrHandJointEXT order (XR_HAND_JOINT_PALM_EXT = 0 ... XR_HAND_JOINT_LITTLE_TIP_EXT = 25).
inline constexpr std::array<std::string_view, kFkJointCount> kFkJointNames{
    "palm",
    "wrist",
    "thumb_metacarpal",
    "thumb_proximal",
    "thumb_distal",
    "thumb_tip",
    "index_metacarpal",
    "index_proximal",
    "index_intermediate",
    "index_distal",
    "index_tip",
    "middle_metacarpal",
    "middle_proximal",
    "middle_intermediate",
    "middle_distal",
    "middle_tip",
    "ring_metacarpal",
    "ring_proximal",
    "ring_intermediate",
    "ring_distal",
    "ring_tip",
    "little_metacarpal",
    "little_proximal",
    "little_intermediate",
    "little_distal",
    "little_tip",
};

//! A left hand's geometry. Hand coordinates: metres, +x radial (toward the thumb), +y distal (toward the
//! fingertips), +z dorsal (out of the back of the hand); right-handed. Digits are thumb, index, middle, ring, little.
struct HandGeometry
{
    using Vec3 = std::array<double, 3>;

    //! The palm frame the angles are measured in: radial, distal, normal (dorsal). Orthonormal and right-handed.
    std::array<Vec3, 3> palm_axes{ { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } } };
    //! Each digit's base joint: the thumb's CMC (THUMB_METACARPAL), a finger's MCP (<FINGER>_PROXIMAL).
    std::array<Vec3, 5> base{};
    //! Bone lengths from the base outward. Thumb: metacarpal, proximal, distal to the tip. Finger: proximal,
    //! intermediate, distal to the tip.
    std::array<std::array<double, 3>, 5> length{};
    //! Bend rolls in radians: the middle joint's flexion axis turned about the base bone, the distal joint's about the
    //! middle bone. 0 keeps a digit flexing in the plane of its abduction direction and the palm normal.
    std::array<std::array<double, 2>, 5> roll{};
    //! Per digit: the distal joint flexes about the middle joint's axis (a hinge chain), ignoring roll[digit][1].
    std::array<bool, 5> distal_about_middle_axis{ false, false, false, false, true };
    //! The direction from the wrist joint to the middle knuckle, where it was measured on a real wrist joint. The
    //! distal axis is the normal of the knuckle row, which slants on a real hand, so the two differ.
    std::optional<Vec3> wrist_forward;
    //! WRIST -> MIDDLE_PROXIMAL along the wrist's -Z, metres.
    double wrist_to_middle_knuckle = 0.10;
    //! Every joint scaled about WRIST by this, after everything else (a wearer whose hand is larger or smaller).
    double scale = 1.0;
    //! Where the numbers came from, for the log.
    std::string source;
};

//! The built-in hand: no measured data. Bone lengths are textbook adult means (Buryanov & Kotiuk 2010); the knuckle
//! row and the 10 cm palm are NVIDIA's synthetic hand's (controller_synthetic_hands); the thumb's base and its 45 deg
//! bend rolls are chosen. fk.cpp gives the numbers and their sources.
const HandGeometry& generic_hand();

//! A hand geometry from JSON text: a model sidecar's `hand_geometry` (`kavana-hand-geometry/1`, which carries a
//! template), a bare template (`kavana-hand-template/1`), or a whole sidecar holding a `hand_geometry`.
//!
//! The template's markers are in its own world (metres, +y dorsal, the fingers along +x on a left hand and -x on a
//! right, the thumb toward +z). The palm frame is rebuilt from the markers: x = unit(Wrist_Radial - Wrist_Ulnar),
//! z = unit(x × (mean finger base - Wrist_Center)), y = z × x. A right-hand template is mirrored into left-hand
//! coordinates and its rolls negated, so forward_kinematics(..., false) gives that right hand back.
//!
//! A `kavana-hand-geometry/1` whose `source.labels` ends in "hand-tracking" was measured from hand-tracking joints:
//! its Wrist_Center is the wrist joint itself, and it sets `wrist_forward`. A marker is not the joint.
//!
//! Returns std::nullopt for anything malformed; `error`, when given, then says what.
std::optional<HandGeometry> hand_geometry_from_json(std::string_view json, std::string* error = nullptr);

//! One OpenXR joint relative to WRIST.
struct JointPose
{
    std::array<float, 3> position{ 0.0f, 0.0f, 0.0f }; //!< metres, in the WRIST joint's frame
    std::array<float, 4> orientation_xyzw{ 0.0f, 0.0f, 0.0f, 1.0f }; //!< unit, w >= 0, in the WRIST joint's frame
    float radius = 0.0f; //!< metres; NVIDIA's synthetic-hand radii
    bool valid = false; //!< false: position and orientation are the zero vector and the identity
};

using HandJoints = std::array<JointPose, kFkJointCount>;

//! The 26 joints for `angles_deg` (kFkAngleNames order, degrees; flexion toward the palm positive, abduction toward
//! the radial (thumb) side positive), relative to WRIST: WRIST at the origin with the identity orientation.
//!
//! `geometry` is a left hand; `is_left` false gives its mirror image. A NaN angle invalidates the joints whose pose
//! depends on it: a base angle its digit's PROXIMAL (thumb: METACARPAL) to TIP, a middle flexion INTERMEDIATE
//! (thumb: PROXIMAL) to TIP, a distal flexion DISTAL and TIP. Every other joint keeps its pose.
//! Allocation free; safe to call from several threads at once.
HandJoints forward_kinematics(const HandGeometry& geometry,
                              const std::array<float, kFkAngleCount>& angles_deg,
                              bool is_left);

} // namespace kavana
} // namespace plugins
