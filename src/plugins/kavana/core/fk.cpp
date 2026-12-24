// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/fk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace plugins
{
namespace kavana
{
namespace
{

using nlohmann::json;
using V = HandGeometry::Vec3;
//! A rotation as its three columns: the frame's x, y and z axes.
using Frame = std::array<V, 3>;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;
constexpr double kRadPerDeg = kPi / 180.0;

constexpr std::size_t kDigits = 5;
constexpr std::size_t kThumb = 0;
constexpr std::size_t kMiddle = 2;
constexpr std::size_t kPalm = 0;
constexpr std::size_t kWrist = 1;
constexpr std::size_t kThumbMetacarpal = 2;
//! A finger's METACARPAL joint sits this fraction of the way from WRIST to its PROXIMAL joint.
constexpr double kMetacarpalFraction = 0.25;

//! The hand-coordinate axes the wrist frame is built on (HandGeometry: +y distal, +z dorsal).
constexpr V kDistal{ 0.0, 1.0, 0.0 };
constexpr V kDorsal{ 0.0, 0.0, 1.0 };

constexpr std::string_view kTemplateFormat = "kavana-hand-template/1";
constexpr std::string_view kGeometryFormat = "kavana-hand-geometry/1";
//! Digit names as the template writes them, HandGeometry order.
constexpr std::array<std::string_view, kDigits> kTemplateDigits{ "thumb", "index", "middle", "ring", "pinky" };

V add(const V& a, const V& b)
{
    return { a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}

V sub(const V& a, const V& b)
{
    return { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

V mul(const V& a, double s)
{
    return { a[0] * s, a[1] * s, a[2] * s };
}

double dot(const V& a, const V& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

V cross(const V& a, const V& b)
{
    return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

//! a / |a|, or NaN when a has no direction (zero, or not finite).
V unit(const V& a)
{
    const double n = std::sqrt(dot(a, a));
    if (!(n > 0.0) || !std::isfinite(n))
    {
        return { kNaN, kNaN, kNaN };
    }
    return mul(a, 1.0 / n);
}

bool finite(const V& a)
{
    return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]);
}

//! Rodrigues: v turned by rad about the unit axis k.
V rotate(const V& v, const V& k, double rad)
{
    const double c = std::cos(rad);
    const double s = std::sin(rad);
    return add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1.0 - c)));
}

//! The reference flexion axis projected onto the plane normal to the bone, made unit, turned by roll about the bone.
V roll_axis(const V& axis, const V& bone, double roll)
{
    const V ref = unit(sub(axis, mul(bone, dot(axis, bone))));
    return roll == 0.0 ? ref : rotate(ref, bone, roll);
}

//! OpenXR joint axes from the bone toward the tip and a dorsal hint: z = -bone, y = dorsal made normal to z,
//! x = y × z.
Frame frame_along(const V& bone_toward_tip, const V& dorsal)
{
    const V z = mul(unit(bone_toward_tip), -1.0);
    const V y = unit(sub(dorsal, mul(z, dot(dorsal, z))));
    return { cross(y, z), y, z };
}

bool finite(const Frame& f)
{
    return finite(f[0]) && finite(f[1]) && finite(f[2]);
}

//! One digit posed: its base, middle, distal and tip points, and its three bones' dorsal directions.
struct DigitPose
{
    std::array<V, 4> joint;
    std::array<V, 3> dorsal;
};

//! rad: base flexion, base abduction, middle flexion, distal flexion.
DigitPose pose_digit(const HandGeometry& g, std::size_t digit, const std::array<double, 4>& rad)
{
    const V& x = g.palm_axes[0];
    const V& y = g.palm_axes[1];
    const V palmar = mul(g.palm_axes[2], -1.0);
    const V u = add(mul(x, std::sin(rad[1])), mul(y, std::cos(rad[1])));
    const V axis = cross(u, palmar); // unit: u is a unit vector in the palm plane
    const V d0 = add(mul(u, std::cos(rad[0])), mul(palmar, std::sin(rad[0])));
    const V n1 = roll_axis(axis, d0, g.roll[digit][0]);
    const V d1 = rotate(d0, n1, rad[2]);
    const V n2 = g.distal_about_middle_axis[digit] ? n1 : roll_axis(axis, d1, g.roll[digit][1]);
    const V d2 = rotate(d1, n2, rad[3]);

    DigitPose out;
    const auto& len = g.length[digit];
    out.joint[0] = g.base[digit];
    out.joint[1] = add(out.joint[0], mul(d0, len[0]));
    out.joint[2] = add(out.joint[1], mul(d1, len[1]));
    out.joint[3] = add(out.joint[2], mul(d2, len[2]));
    // The palm's dorsal carried through the same three rotations.
    const V g0 = rotate(mul(palmar, -1.0), axis, rad[0]);
    const V g1 = rotate(g0, n1, rad[2]);
    const V g2 = rotate(g1, n2, rad[3]);
    out.dorsal = { unit(g0), unit(g1), unit(g2) };
    return out;
}

//! Unit eigenvector of the symmetric 3x3 matrix a for its smallest eigenvalue (cyclic Jacobi).
V smallest_eigenvector(std::array<std::array<double, 3>, 3> a)
{
    std::array<std::array<double, 3>, 3> v{ { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } } };
    for (int sweep = 0; sweep < 64; ++sweep)
    {
        const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        const double diag = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if (off <= 1e-30 * diag || off == 0.0)
        {
            break;
        }
        for (std::size_t p = 0; p < 2; ++p)
        {
            for (std::size_t q = p + 1; q < 3; ++q)
            {
                if (a[p][q] == 0.0)
                {
                    continue;
                }
                const double theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const double akp = a[k][p];
                    const double akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const double apk = a[p][k];
                    const double aqk = a[q][k];
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const double vkp = v[k][p];
                    const double vkq = v[k][q];
                    v[k][p] = c * vkp - s * vkq;
                    v[k][q] = s * vkp + c * vkq;
                }
            }
        }
    }
    std::size_t best = 0;
    for (std::size_t i = 1; i < 3; ++i)
    {
        if (a[i][i] < a[best][best])
        {
            best = i;
        }
    }
    return unit(V{ v[0][best], v[1][best], v[2][best] });
}

//! The levelled WRIST frame in hand coordinates: -Z the distal axis (or wrist_forward), laid in the
//! plane, +Y the dorsal normal of the least-squares plane through the four fingers' PROXIMAL..TIP joints at zero
//! angles.
Frame wrist_frame(const HandGeometry& g)
{
    std::array<V, 16> points{};
    V centroid{ 0.0, 0.0, 0.0 };
    for (std::size_t f = 1; f < kDigits; ++f)
    {
        const DigitPose pose = pose_digit(g, f, { 0.0, 0.0, 0.0, 0.0 });
        for (std::size_t k = 0; k < 4; ++k)
        {
            points[4 * (f - 1) + k] = pose.joint[k];
            centroid = add(centroid, pose.joint[k]);
        }
    }
    centroid = mul(centroid, 1.0 / static_cast<double>(points.size()));
    std::array<std::array<double, 3>, 3> cov{};
    for (const V& p : points)
    {
        const V c = sub(p, centroid);
        for (std::size_t i = 0; i < 3; ++i)
        {
            for (std::size_t j = 0; j < 3; ++j)
            {
                cov[i][j] += c[i] * c[j];
            }
        }
    }
    V normal = smallest_eigenvector(cov);
    if (!(dot(normal, kDorsal) > 0.0))
    {
        normal = mul(normal, -1.0);
    }
    // Laid in the plane first: frame_along() keeps its first axis, so a forward off the plane would tilt +Y.
    const V forward = g.wrist_forward.value_or(kDistal);
    return frame_along(sub(forward, mul(normal, dot(forward, normal))), normal);
}

//! Columns of f expressed in the frame h (h^T f).
Frame relative(const Frame& h, const Frame& f)
{
    Frame out;
    for (std::size_t j = 0; j < 3; ++j)
    {
        out[j] = { dot(h[0], f[j]), dot(h[1], f[j]), dot(h[2], f[j]) };
    }
    return out;
}

//! Rotation (columns x, y, z) -> unit quaternion x, y, z, w with w >= 0.
std::array<double, 4> quaternion_xyzw(const Frame& r)
{
    // m[i][j]: row i, column j.
    const auto m = [&r](std::size_t i, std::size_t j) { return r[j][i]; };
    std::array<double, 4> q{};
    const double trace = m(0, 0) + m(1, 1) + m(2, 2);
    if (trace > 0.0)
    {
        const double s = 2.0 * std::sqrt(trace + 1.0);
        q = { (m(2, 1) - m(1, 2)) / s, (m(0, 2) - m(2, 0)) / s, (m(1, 0) - m(0, 1)) / s, 0.25 * s };
    }
    else if (m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2))
    {
        const double s = 2.0 * std::sqrt(1.0 + m(0, 0) - m(1, 1) - m(2, 2));
        q = { 0.25 * s, (m(0, 1) + m(1, 0)) / s, (m(0, 2) + m(2, 0)) / s, (m(2, 1) - m(1, 2)) / s };
    }
    else if (m(1, 1) > m(2, 2))
    {
        const double s = 2.0 * std::sqrt(1.0 + m(1, 1) - m(0, 0) - m(2, 2));
        q = { (m(0, 1) + m(1, 0)) / s, 0.25 * s, (m(1, 2) + m(2, 1)) / s, (m(0, 2) - m(2, 0)) / s };
    }
    else
    {
        const double s = 2.0 * std::sqrt(1.0 + m(2, 2) - m(0, 0) - m(1, 1));
        q = { (m(0, 2) + m(2, 0)) / s, (m(1, 2) + m(2, 1)) / s, 0.25 * s, (m(1, 0) - m(0, 1)) / s };
    }
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const double sign = q[3] < 0.0 ? -1.0 : 1.0;
    for (double& c : q)
    {
        c *= sign / n;
    }
    return q;
}

//! NVIDIA's synthetic-hand radii (controller_synthetic_hands/hand_generator.cpp), metres.
float joint_radius(std::size_t joint)
{
    if (joint <= kWrist)
    {
        return 0.015f;
    }
    if (joint == 5 || joint == 10 || joint == 15 || joint == 20 || joint == 25)
    {
        return 0.006f;
    }
    if (joint == 3 || joint == 4 || joint == 9 || joint == 14 || joint == 19 || joint == 24)
    {
        return 0.008f;
    }
    if (joint == 8 || joint == 13 || joint == 18 || joint == 23)
    {
        return 0.010f;
    }
    return 0.012f;
}

HandGeometry make_generic_hand()
{
    // Generic adult hand. No measured or wearer data.
    //
    // Bone lengths: means over 66 adults' X-rays, Buryanov A. & Kotiuk V., "Proportions of Hand Segments",
    // Int. J. Morphol. 28(3):755-758, 2010, Table I (mm). The last bone of each digit runs to the fingertip, so it
    // is the distal phalanx plus the tip's soft tissue.
    //
    //   digit    metacarpal  proximal  middle  distal + tip soft tissue
    //   thumb    46.22       31.57     -       21.67 + 5.67
    //   index    68.12       39.78     22.38   15.82 + 3.84
    //   middle   64.60       44.63     26.33   17.40 + 3.95
    //   ring     58.00       41.37     25.65   17.30 + 3.95
    //   little   53.69       32.74     18.11   15.96 + 3.73
    //
    // The thumb's chain starts at its CMC, so its first bone is the metacarpal; a finger's starts at its MCP.
    //
    // Knuckle row and palm: NVIDIA's synthetic hand (controller_synthetic_hands/hand_generator.cpp, left hand,
    // PROXIMAL joints): WRIST -> MIDDLE_PROXIMAL 10 cm; index 5 mm, ring 5 mm and little 20 mm short of the middle
    // knuckle; 15 mm between neighbours; all four level with the wrist. Here the middle knuckle is on the wrist's
    // axis.
    //
    // Thumb CMC: chosen, not measured. About level with the index CMC (the index knuckle at 95 mm less its 68 mm
    // metacarpal), 25 mm radial and 15 mm palmar of the knuckle plane, at the base of the thenar eminence.
    //
    // Bend rolls: the fingers flex in the plane of their abduction direction and the palm normal (no roll). The
    // thumb's MCP and IP flexion axes are rolled 45 degrees about the bone before them (chosen), so flexing it carries
    // the tip across the palm toward the fingers rather than straight into the palm.
    HandGeometry g;
    g.base = { { { 0.025, 0.030, -0.015 },
                 { 0.015, 0.095, 0.0 },
                 { 0.000, 0.100, 0.0 },
                 { -0.015, 0.095, 0.0 },
                 { -0.030, 0.080, 0.0 } } };
    g.length = { { { 0.04622, 0.03157, 0.02167 + 0.00567 },
                   { 0.03978, 0.02238, 0.01582 + 0.00384 },
                   { 0.04463, 0.02633, 0.01740 + 0.00395 },
                   { 0.04137, 0.02565, 0.01730 + 0.00395 },
                   { 0.03274, 0.01811, 0.01596 + 0.00373 } } };
    const double thumb_roll = 45.0 * kRadPerDeg;
    g.roll = { { { thumb_roll, thumb_roll }, { 0.0, 0.0 }, { 0.0, 0.0 }, { 0.0, 0.0 }, { 0.0, 0.0 } } };
    g.wrist_to_middle_knuckle = 0.10;
    g.scale = 1.0;
    g.source = "generic (Buryanov & Kotiuk 2010 bone lengths; NVIDIA synthetic-hand palm)";
    return g;
}

// ------------------------------------------------------------------------------ JSON

[[noreturn]] void fail(const std::string& what)
{
    throw std::invalid_argument(what);
}

const json& member(const json& owner, const char* key, std::string_view path)
{
    const auto it = owner.find(key);
    if (it == owner.end() || it->is_null())
    {
        fail(std::string(path) + "." + key + " is missing");
    }
    return *it;
}

double number(const json& value, const std::string& path)
{
    if (!value.is_number())
    {
        fail(path + " must be a number");
    }
    const double v = value.get<double>();
    if (!std::isfinite(v))
    {
        fail(path + " must be finite");
    }
    return v;
}

std::string normalise_label(std::string label)
{
    for (char& c : label)
    {
        c = c == '-' || c == ' ' ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return label;
}

HandGeometry parse_template(const json& t, bool centre_is_wrist_joint)
{
    if (!t.is_object())
    {
        fail("the hand template must be an object");
    }
    const json& format = member(t, "format", "template");
    if (!format.is_string() || format.get<std::string>() != kTemplateFormat)
    {
        fail("template.format must be \"" + std::string(kTemplateFormat) + "\"");
    }
    const json& hand = member(t, "hand", "template");
    if (!hand.is_string() || (hand.get<std::string>() != "left" && hand.get<std::string>() != "right"))
    {
        fail("template.hand must be \"left\" or \"right\"");
    }
    const bool left = hand.get<std::string>() == "left";

    const json& labels = member(t, "labels", "template");
    const json& xyz = member(t, "xyz_m", "template");
    if (!labels.is_array() || labels.empty())
    {
        fail("template.labels must be a non-empty array");
    }
    if (!xyz.is_array() || xyz.size() != labels.size())
    {
        fail("template.xyz_m must have one row per label");
    }
    // Markers in hand coordinates: (radial, distal, dorsal) = (z, x, y) on a left hand; a right hand's world has the
    // fingers along -x, so (z, -x, y) is its mirror image in left-hand coordinates.
    std::vector<V> marker(labels.size(), V{ kNaN, kNaN, kNaN });
    for (std::size_t i = 0; i < xyz.size(); ++i)
    {
        const json& row = xyz[i];
        if (row.is_null())
        {
            continue;
        }
        const std::string path = "template.xyz_m[" + std::to_string(i) + "]";
        if (!row.is_array() || row.size() != 3)
        {
            fail(path + " must be [x, y, z] or null");
        }
        V w{ kNaN, kNaN, kNaN };
        for (std::size_t k = 0; k < 3; ++k)
        {
            if (!row[k].is_null())
            {
                w[k] = number(row[k], path + "[" + std::to_string(k) + "]");
            }
        }
        marker[i] = { w[2], left ? w[0] : -w[0], w[1] };
    }

    const auto find_label = [&labels](std::initializer_list<std::string_view> spellings) -> std::size_t
    {
        for (std::size_t i = 0; i < labels.size(); ++i)
        {
            if (!labels[i].is_string())
            {
                fail("template.labels[" + std::to_string(i) + "] must be a string");
            }
            const std::string name = normalise_label(labels[i].get<std::string>());
            if (std::find(spellings.begin(), spellings.end(), name) != spellings.end())
            {
                return i;
            }
        }
        fail("template.labels has no " + std::string(*spellings.begin()) + " marker");
    };
    const std::size_t radial = find_label({ "wrist_radial" });
    const std::size_t centre = find_label({ "wrist_center", "wrist_centre" });
    const std::size_t ulnar = find_label({ "wrist_ulnar" });

    HandGeometry g;
    const json& fingers = member(t, "fingers", "template");
    const json& lengths = member(t, "lengths_m", "template");
    const json& rolls = member(t, "rolls_rad", "template");
    for (std::size_t d = 0; d < kDigits; ++d)
    {
        const char* name = kTemplateDigits[d].data();
        const json& chain = member(fingers, name, "template.fingers");
        if (!chain.is_array() || chain.size() != 4)
        {
            fail(std::string("template.fingers.") + name + " must list 4 marker indices");
        }
        if (!chain[0].is_number_integer() || chain[0].get<long long>() < 0 ||
            chain[0].get<long long>() >= static_cast<long long>(marker.size()))
        {
            fail(std::string("template.fingers.") + name + "[0] must be a marker index");
        }
        g.base[d] = marker[static_cast<std::size_t>(chain[0].get<long long>())];
        if (!finite(g.base[d]))
        {
            fail(std::string("template: the ") + name + " base marker has no position");
        }
        const json& len = member(lengths, name, "template.lengths_m");
        const json& roll = member(rolls, name, "template.rolls_rad");
        if (!len.is_array() || len.size() != 3)
        {
            fail(std::string("template.lengths_m.") + name + " must hold 3 lengths");
        }
        if (!roll.is_array() || roll.size() != 2)
        {
            fail(std::string("template.rolls_rad.") + name + " must hold 2 rolls");
        }
        for (std::size_t k = 0; k < 3; ++k)
        {
            g.length[d][k] = number(len[k], std::string("template.lengths_m.") + name);
            if (!(g.length[d][k] > 0.0))
            {
                fail(std::string("template.lengths_m.") + name + " must be positive");
            }
        }
        for (std::size_t k = 0; k < 2; ++k)
        {
            // A mirror image turns every bend plane the other way.
            g.roll[d][k] = (left ? 1.0 : -1.0) * number(roll[k], std::string("template.rolls_rad.") + name);
        }
    }

    // The palm frame from the wrist markers and the finger bases.
    if (!finite(marker[radial]) || !finite(marker[centre]) || !finite(marker[ulnar]))
    {
        fail("template: a wrist marker has no position");
    }
    const V x = unit(sub(marker[radial], marker[ulnar]));
    V mean{ 0.0, 0.0, 0.0 };
    for (std::size_t d = 1; d < kDigits; ++d)
    {
        mean = add(mean, g.base[d]);
    }
    mean = mul(mean, 1.0 / static_cast<double>(kDigits - 1));
    const V z = unit(cross(x, sub(mean, marker[centre])));
    const V y = cross(z, x);
    if (!finite(x) || !finite(z))
    {
        fail("template: the palm frame is degenerate");
    }
    if (!(dot(z, kDorsal) > 0.0))
    {
        fail("template: the palm normal points palmar; the markers do not fit the template's hand");
    }
    g.palm_axes = { x, y, z };
    if (centre_is_wrist_joint)
    {
        const V forward = unit(sub(g.base[kMiddle], marker[centre]));
        if (!finite(forward) || !(dot(forward, y) > 0.0))
        {
            fail("template: the wrist joint is not behind the middle knuckle");
        }
        g.wrist_forward = forward;
    }

    const auto src = t.find("source");
    g.source = src != t.end() && src->is_string() ? src->get<std::string>() : std::string(kTemplateFormat);
    return g;
}

//! Whether a `kavana-hand-geometry/1` was measured from hand-tracking joints rather than markers.
bool from_hand_tracking(const json& geometry)
{
    constexpr std::string_view kSuffix = "hand-tracking";
    const auto source = geometry.find("source");
    if (source == geometry.end() || !source->is_object())
    {
        return false;
    }
    const auto labels = source->find("labels");
    return labels != source->end() && labels->is_string() && labels->get<std::string>().ends_with(kSuffix);
}

HandGeometry parse_geometry(const json& j)
{
    if (!j.is_object())
    {
        fail("hand geometry must be a JSON object");
    }
    const auto format = j.find("format");
    const bool has_format = format != j.end() && format->is_string();
    if (has_format && format->get<std::string>() == kGeometryFormat)
    {
        const json& hand = member(j, "template", "hand_geometry");
        return parse_template(hand, from_hand_tracking(j));
    }
    if (has_format && format->get<std::string>() == kTemplateFormat)
    {
        return parse_template(j, false);
    }
    if (const auto geometry = j.find("hand_geometry"); geometry != j.end() && geometry->is_object())
    {
        return parse_geometry(*geometry);
    }
    fail("hand geometry format must be \"" + std::string(kGeometryFormat) + "\" or \"" + std::string(kTemplateFormat) +
         "\"");
}

} // namespace

const HandGeometry& generic_hand()
{
    static const HandGeometry hand = make_generic_hand();
    return hand;
}

std::optional<HandGeometry> hand_geometry_from_json(std::string_view text, std::string* error)
{
    try
    {
        const json j = json::parse(text.begin(), text.end());
        return parse_geometry(j);
    }
    catch (const std::exception& e)
    {
        if (error != nullptr)
        {
            *error = e.what();
        }
        return std::nullopt;
    }
}

HandJoints forward_kinematics(const HandGeometry& g, const std::array<float, kFkAngleCount>& angles_deg, bool is_left)
{
    const Frame wrist_axes = wrist_frame(g);

    std::array<DigitPose, kDigits> digit{};
    for (std::size_t d = 0; d < kDigits; ++d)
    {
        std::array<double, 4> rad{};
        for (std::size_t k = 0; k < 4; ++k)
        {
            rad[k] = static_cast<double>(angles_deg[4 * d + k]) * kRadPerDeg;
        }
        digit[d] = pose_digit(g, d, rad);
    }

    std::array<V, kFkJointCount> pos{};
    std::array<Frame, kFkJointCount> axes{};
    const V wrist = add(g.base[kMiddle], mul(wrist_axes[2], g.wrist_to_middle_knuckle));
    pos[kWrist] = wrist;
    pos[kPalm] = mul(add(wrist, g.base[kMiddle]), 0.5);
    for (std::size_t k = 0; k < 4; ++k)
    {
        pos[kThumbMetacarpal + k] = digit[kThumb].joint[k];
    }
    for (std::size_t f = 1; f < kDigits; ++f)
    {
        const std::size_t j0 = 6 + 5 * (f - 1);
        pos[j0] = add(wrist, mul(sub(g.base[f], wrist), kMetacarpalFraction));
        for (std::size_t k = 0; k < 4; ++k)
        {
            pos[j0 + 1 + k] = digit[f].joint[k];
        }
    }
    if (g.scale != 1.0)
    {
        for (V& p : pos)
        {
            p = add(wrist, mul(sub(p, wrist), g.scale));
        }
    }

    axes[kWrist] = wrist_axes;
    axes[kPalm] = wrist_axes;
    for (std::size_t k = 0; k < 3; ++k)
    {
        const std::size_t j = kThumbMetacarpal + k;
        axes[j] = frame_along(sub(pos[j + 1], pos[j]), digit[kThumb].dorsal[k]);
    }
    axes[kThumbMetacarpal + 3] = axes[kThumbMetacarpal + 2];
    for (std::size_t f = 1; f < kDigits; ++f)
    {
        const std::size_t j0 = 6 + 5 * (f - 1);
        axes[j0] = frame_along(sub(pos[j0 + 1], pos[j0]), kDorsal);
        for (std::size_t k = 0; k < 3; ++k)
        {
            const std::size_t j = j0 + 1 + k;
            axes[j] = frame_along(sub(pos[j + 1], pos[j]), digit[f].dorsal[k]);
        }
        axes[j0 + 4] = axes[j0 + 3];
    }

    HandJoints out{};
    for (std::size_t j = 0; j < kFkJointCount; ++j)
    {
        JointPose& joint = out[j];
        joint.radius = joint_radius(j);
        if (!finite(pos[j]) || !finite(axes[j]))
        {
            continue; // JointPose's defaults: invalid, origin, identity
        }
        const V d = sub(pos[j], wrist);
        V p{ dot(wrist_axes[0], d), dot(wrist_axes[1], d), dot(wrist_axes[2], d) };
        std::array<double, 4> q = quaternion_xyzw(relative(wrist_axes, axes[j]));
        if (!is_left)
        {
            // Mirror through the wrist's YZ plane: S = diag(-1, 1, 1); p -> S p, R -> S R S.
            p[0] = -p[0];
            q[1] = -q[1];
            q[2] = -q[2];
        }
        joint.position = { static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]) };
        joint.orientation_xyzw = { static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]),
                                   static_cast<float>(q[3]) };
        joint.valid = true;
    }
    // WRIST is the origin with the identity by construction; write it exactly rather than as rounded.
    out[kWrist].position = { 0.0f, 0.0f, 0.0f };
    out[kWrist].orientation_xyzw = { 0.0f, 0.0f, 0.0f, 1.0f };
    return out;
}

} // namespace kavana
} // namespace plugins
