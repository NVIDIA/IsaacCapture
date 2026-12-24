// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

// Hand forward kinematics on the built-in generic hand: OpenXR joint order and frames, the wrist origin, bone lengths,
// the flat hand at zero angles, the right hand as the left's mirror image, NaN handling and the geometry JSON.

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <kavana_plugin/fk.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace plugins::kavana;
using Catch::Approx;

namespace
{

using Angles = std::array<float, kFkAngleCount>;
using V = std::array<double, 3>;

constexpr std::size_t kPalm = 0;
constexpr std::size_t kWrist = 1;
constexpr std::size_t kThumbMetacarpal = 2;
constexpr std::size_t kThumbTip = 5;
constexpr std::array<std::size_t, 4> kMetacarpal{ 6, 11, 16, 21 };
constexpr std::array<std::size_t, 4> kProximal{ 7, 12, 17, 22 };
constexpr std::size_t kMiddleProximal = 12;
//! Each digit's chain, root to tip: the thumb from its METACARPAL, a finger from its PROXIMAL.
constexpr std::array<std::array<std::size_t, 4>, 5> kChain{
    { { 2, 3, 4, 5 }, { 7, 8, 9, 10 }, { 12, 13, 14, 15 }, { 17, 18, 19, 20 }, { 22, 23, 24, 25 } }
};

constexpr double kFloatTol = 1e-5; // metres, float output

V pos(const JointPose& j)
{
    return { j.position[0], j.position[1], j.position[2] };
}

V sub(const V& a, const V& b)
{
    return { a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

double dot(const V& a, const V& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double norm(const V& a)
{
    return std::sqrt(dot(a, a));
}

V cross(const V& a, const V& b)
{
    return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

double dist(const JointPose& a, const JointPose& b)
{
    return norm(sub(pos(a), pos(b)));
}

//! v rotated by the joint's orientation: the joint's own axis v in the wrist frame.
V axis(const JointPose& j, const V& v)
{
    const V q{ j.orientation_xyzw[0], j.orientation_xyzw[1], j.orientation_xyzw[2] };
    const double w = j.orientation_xyzw[3];
    const V t = cross(q, v);
    const V t2{ 2 * t[0], 2 * t[1], 2 * t[2] };
    const V u = cross(q, t2);
    return { v[0] + w * t2[0] + u[0], v[1] + w * t2[1] + u[1], v[2] + w * t2[2] + u[2] };
}

Angles zeros()
{
    Angles a{};
    a.fill(0.0f);
    return a;
}

//! Within each angle's plausible range (per digit: base flexion, base abduction, middle and distal flexion).
Angles random_angles(std::mt19937& rng)
{
    static constexpr std::array<std::array<float, 2>, 4> kThumb{ { { -20, 50 }, { -10, 80 }, { -10, 70 }, { -20, 80 } } };
    static constexpr std::array<std::array<float, 2>, 4> kFinger{ { { -30, 90 }, { -25, 25 }, { 0, 110 }, { -10, 90 } } };
    Angles a{};
    for (std::size_t i = 0; i < kFkAngleCount; ++i)
    {
        const auto& r = i < 4 ? kThumb[i] : kFinger[i % 4];
        a[i] = std::uniform_real_distribution<float>(r[0], r[1])(rng);
    }
    return a;
}

//! Least-squares plane through points: unit normal (on +Y's side) and the largest distance from it.
std::pair<V, double> fit_plane(const std::vector<V>& points)
{
    V c{ 0, 0, 0 };
    for (const V& p : points)
        for (std::size_t k = 0; k < 3; ++k)
            c[k] += p[k] / static_cast<double>(points.size());
    std::array<std::array<double, 3>, 3> cov{};
    for (const V& p : points)
    {
        const V d = sub(p, c);
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                cov[i][j] += d[i] * d[j];
    }
    // Smallest eigenvector by power iteration on trace * I - cov, as NVIDIA's hand checker fits its table plane.
    const double trace = cov[0][0] + cov[1][1] + cov[2][2];
    V n{ 0, 1, 0 };
    for (int it = 0; it < 500; ++it)
    {
        V next{};
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
                next[i] += ((i == j ? trace : 0.0) - cov[i][j]) * n[j];
        const double size = norm(next);
        n = { next[0] / size, next[1] / size, next[2] / size };
    }
    if (n[1] < 0)
        n = { -n[0], -n[1], -n[2] };
    double worst = 0;
    for (const V& p : points)
        worst = std::max(worst, std::abs(dot(sub(p, c), n)));
    return { n, worst };
}

double angle_deg(const V& a, const V& b)
{
    return std::acos(std::clamp(dot(a, b) / (norm(a) * norm(b)), -1.0, 1.0)) * 180.0 / 3.14159265358979323846;
}

std::vector<V> finger_plane_points(const HandJoints& joints)
{
    std::vector<V> points;
    for (std::size_t f = 1; f < 5; ++f)
        for (std::size_t j : kChain[f])
            points.push_back(pos(joints[j]));
    return points;
}

double digit_length(const HandJoints& joints, std::size_t digit)
{
    const auto& c = kChain[digit];
    return dist(joints[c[0]], joints[c[1]]) + dist(joints[c[1]], joints[c[2]]) + dist(joints[c[2]], joints[c[3]]);
}

//! The joints a NaN at angle slot `angle` must invalidate (fk.hpp).
std::set<std::size_t> downstream(std::size_t angle)
{
    const std::size_t digit = angle / 4;
    const std::size_t kind = angle % 4; // base flexion, base abduction, middle flexion, distal flexion
    const auto& c = kChain[digit];
    const std::size_t from = kind <= 1 ? 0 : kind - 1;
    std::set<std::size_t> out;
    for (std::size_t k = from; k < 4; ++k)
        out.insert(c[k]);
    return out;
}

//! The generic hand written as a `kavana-hand-template/1`, in the template's world (+y dorsal, the fingers
//! along +x on a left hand and -x on a right, the thumb toward +z), with wrist markers that give the identity palm
//! frame. `wrist_x` moves the wrist markers toward the thumb (metres), so the knuckle row slants on the wrist.
std::string generic_template_json(bool left, double wrist_x = 0.0)
{
    const HandGeometry& g = generic_hand();
    const char* digits[5] = { "thumb", "index", "middle", "ring", "pinky" };
    const char* words[5] = { "Thumb", "Index", "Middle", "Ring", "Pinky" };
    const char* joints[4] = { "Base", "Knuckle", "Mid", "Tip" };
    const double sign = left ? 1.0 : -1.0;
    std::ostringstream o;
    o << std::setprecision(17);
    const auto world = [&o, sign](const V& h) { o << "[" << sign * h[1] << ", " << h[2] << ", " << h[0] << "]"; };
    o << R"({"format": "kavana-hand-template/1", "hand": ")" << (left ? "left" : "right")
      << R"(", "source": "test", "labels": [)";
    for (int d = 0; d < 5; ++d)
        for (int k = 0; k < 4; ++k)
            o << "\"" << words[d] << "_" << joints[k] << "\", ";
    o << R"("Wrist_Radial", "Wrist_Center", "Wrist_Ulnar"], "xyz_m": [)";
    for (std::size_t d = 0; d < 5; ++d)
    {
        world(g.base[d]);
        o << ", null, null, null, ";
    }
    world({ wrist_x + 0.02, 0.0, 0.0 });
    o << ", ";
    world({ wrist_x, 0.0, 0.0 });
    o << ", ";
    world({ wrist_x - 0.02, 0.0, 0.0 });
    o << R"(], "fingers": {)";
    for (int d = 0; d < 5; ++d)
        o << (d ? ", " : "") << "\"" << digits[d] << "\": [" << 4 * d << ", " << 4 * d + 1 << ", " << 4 * d + 2 << ", "
          << 4 * d + 3 << "]";
    o << R"(}, "lengths_m": {)";
    for (std::size_t d = 0; d < 5; ++d)
        o << (d ? ", " : "") << "\"" << digits[d] << "\": [" << g.length[d][0] << ", " << g.length[d][1] << ", "
          << g.length[d][2] << "]";
    o << R"(}, "rolls_rad": {)";
    for (std::size_t d = 0; d < 5; ++d)
        o << (d ? ", " : "") << "\"" << digits[d] << "\": [" << sign * g.roll[d][0] << ", " << sign * g.roll[d][1] << "]";
    o << "}}";
    return o.str();
}

void check_same_hand(const HandGeometry& a, const HandGeometry& b)
{
    std::mt19937 rng(7);
    for (int n = 0; n < 20; ++n)
    {
        const Angles angles = n == 0 ? zeros() : random_angles(rng);
        for (bool left : { true, false })
        {
            const HandJoints ja = forward_kinematics(a, angles, left);
            const HandJoints jb = forward_kinematics(b, angles, left);
            for (std::size_t j = 0; j < kFkJointCount; ++j)
            {
                CHECK(ja[j].valid == jb[j].valid);
                CHECK(dist(ja[j], jb[j]) < 1e-6);
                for (std::size_t k = 0; k < 4; ++k)
                    CHECK(ja[j].orientation_xyzw[k] == Approx(jb[j].orientation_xyzw[k]).margin(1e-6));
            }
        }
    }
}

} // namespace

TEST_CASE("fk: names follow XrHandJointEXT and the model's angle order", "[kavana][fk]")
{
    CHECK(kFkJointNames[kPalm] == "palm");
    CHECK(kFkJointNames[kWrist] == "wrist");
    CHECK(kFkJointNames[kThumbMetacarpal] == "thumb_metacarpal");
    CHECK(kFkJointNames[kThumbTip] == "thumb_tip");
    CHECK(kFkJointNames[6] == "index_metacarpal");
    CHECK(kFkJointNames[kMiddleProximal] == "middle_proximal");
    CHECK(kFkJointNames[20] == "ring_tip");
    CHECK(kFkJointNames[25] == "little_tip");
    CHECK(kFkAngleNames[0] == "thumb.cmc_flex");
    CHECK(kFkAngleNames[3] == "thumb.ip_flex");
    CHECK(kFkAngleNames[4] == "index.mcp_flex");
    CHECK(kFkAngleNames[17] == "pinky.mcp_abd");
    CHECK(kFkAngleNames[19] == "pinky.dip_flex");
}

TEST_CASE("fk: joints sit in OpenXR order on both hands", "[kavana][fk]")
{
    for (bool left : { true, false })
    {
        const HandJoints j = forward_kinematics(generic_hand(), zeros(), left);
        const double radial = left ? 1.0 : -1.0; // the thumb side is +X on a left hand, -X on a right
        // Across the palm: index, middle, ring, little from the thumb side; the thumb on the thumb side.
        for (std::size_t f = 0; f + 1 < 4; ++f)
            CHECK(radial * j[kProximal[f]].position[0] > radial * j[kProximal[f + 1]].position[0]);
        CHECK(radial * j[kThumbMetacarpal].position[0] > 0.0);
        CHECK(radial * j[kThumbTip].position[0] > 0.0);
        // Along each digit: farther from the wrist root to tip, the fingers along -Z.
        for (const auto& chain : kChain)
            for (std::size_t k = 0; k + 1 < 4; ++k)
                CHECK(norm(pos(j[chain[k + 1]])) > norm(pos(j[chain[k]])));
        for (std::size_t f = 1; f < 5; ++f)
            CHECK(j[kChain[f][3]].position[2] < j[kChain[f][0]].position[2]);
        // PALM midway WRIST -> MIDDLE_PROXIMAL; each METACARPAL a quarter of the way WRIST -> its PROXIMAL.
        for (std::size_t k = 0; k < 3; ++k)
        {
            CHECK(j[kPalm].position[k] == Approx(0.5 * j[kMiddleProximal].position[k]).margin(kFloatTol));
            for (std::size_t f = 0; f < 4; ++f)
                CHECK(j[kMetacarpal[f]].position[k] == Approx(0.25 * j[kProximal[f]].position[k]).margin(kFloatTol));
        }
        // INDEX_PROXIMAL -> LITTLE_PROXIMAL runs along -X on a left hand, +X on a right (the CTS handedness check).
        const V across = sub(pos(j[kProximal[3]]), pos(j[kProximal[0]]));
        CHECK(across[0] / norm(across) * radial < -0.9);
    }
}

TEST_CASE("fk: WRIST is the origin with the identity orientation", "[kavana][fk]")
{
    std::mt19937 rng(1);
    for (int n = 0; n < 50; ++n)
    {
        const Angles angles = n == 0 ? zeros() : random_angles(rng);
        for (bool left : { true, false })
        {
            const JointPose w = forward_kinematics(generic_hand(), angles, left)[kWrist];
            REQUIRE(w.valid);
            CHECK(w.position == std::array<float, 3>{ 0.0f, 0.0f, 0.0f });
            CHECK(w.orientation_xyzw == std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 1.0f });
        }
    }
    // The middle knuckle is straight ahead of the wrist, 10 cm along -Z.
    const HandJoints j = forward_kinematics(generic_hand(), zeros(), true);
    CHECK(j[kMiddleProximal].position[0] == Approx(0.0).margin(kFloatTol));
    CHECK(j[kMiddleProximal].position[1] == Approx(0.0).margin(kFloatTol));
    CHECK(j[kMiddleProximal].position[2] == Approx(-0.10).margin(kFloatTol));
}

TEST_CASE("fk: bone lengths are the geometry's at any angles", "[kavana][fk]")
{
    const HandGeometry& g = generic_hand();
    const HandJoints rest = forward_kinematics(g, zeros(), true);
    std::mt19937 rng(2);
    for (int n = 0; n < 200; ++n)
    {
        const Angles angles = random_angles(rng);
        for (bool left : { true, false })
        {
            const HandJoints j = forward_kinematics(g, angles, left);
            for (std::size_t d = 0; d < 5; ++d)
                for (std::size_t k = 0; k < 3; ++k)
                    CHECK(dist(j[kChain[d][k]], j[kChain[d][k + 1]]) == Approx(g.length[d][k]).margin(kFloatTol));
            // The palm does not move with the angles.
            CHECK(dist(j[kWrist], j[kThumbMetacarpal]) ==
                  Approx(dist(rest[kWrist], rest[kThumbMetacarpal])).margin(kFloatTol));
            for (std::size_t f = 0; f < 4; ++f)
                CHECK(dist(j[kWrist], j[kProximal[f]]) ==
                      Approx(dist(rest[kWrist], rest[kProximal[f]])).margin(kFloatTol));
        }
    }
}

TEST_CASE("fk: zero angles give a flat hand, level on the wrist", "[kavana][fk]")
{
    // NVIDIA's hand CTS fits a plane through the four fingers' PROXIMAL..TIP joints of a hand flat on a table: it
    // allows 15 mm off the plane (table.fingers_coplanar) and 10 deg of tilt (table.level). Spec: 1 deg, 1 mm.
    for (bool left : { true, false })
    {
        const HandJoints j = forward_kinematics(generic_hand(), zeros(), left);
        const auto [normal, worst] = fit_plane(finger_plane_points(j));
        CHECK(angle_deg(normal, { 0, 1, 0 }) < 1.0);
        CHECK(worst < 0.001);
        // Straight fingers: every finger joint's -Z runs along the wrist's -Z and its +Y along the wrist's +Y.
        for (std::size_t f = 1; f < 5; ++f)
            for (std::size_t joint : kChain[f])
            {
                CHECK(angle_deg(axis(j[joint], { 0, 0, 1 }), { 0, 0, 1 }) < 1.0);
                CHECK(angle_deg(axis(j[joint], { 0, 1, 0 }), { 0, 1, 0 }) < 1.0);
            }
    }
    // A knuckle row that is not flat is levelled too: +Y is the zero-angle fingers' plane normal.
    HandGeometry arched = generic_hand();
    arched.base[1][2] += 0.008; // index knuckle up
    arched.base[4][2] -= 0.006; // little knuckle down
    arched.base[2][2] += 0.003;
    for (bool left : { true, false })
    {
        const HandJoints j = forward_kinematics(arched, zeros(), left);
        const auto [normal, worst] = fit_plane(finger_plane_points(j));
        CHECK(angle_deg(normal, { 0, 1, 0 }) < 1.0);
        CHECK(worst < 0.015);
        CHECK(j[kMiddleProximal].position[2] == Approx(-0.10).margin(kFloatTol));
    }
    // So is a hand pitched about its radial axis, as a template's markers can be: it is the generic hand again.
    HandGeometry pitched = generic_hand();
    const double pitch = 15.0 * 3.14159265358979323846 / 180.0;
    const auto turn = [pitch](const V& v) {
        return V{ v[0], std::cos(pitch) * v[1] - std::sin(pitch) * v[2], std::sin(pitch) * v[1] + std::cos(pitch) * v[2] };
    };
    for (V& v : pitched.base)
        v = turn(v);
    for (V& v : pitched.palm_axes)
        v = turn(v);
    for (bool left : { true, false })
    {
        const HandJoints flat = forward_kinematics(generic_hand(), zeros(), left);
        const HandJoints j = forward_kinematics(pitched, zeros(), left);
        CHECK(angle_deg(fit_plane(finger_plane_points(j)).first, { 0, 1, 0 }) < 1.0);
        for (std::size_t k = 0; k < kFkJointCount; ++k)
            CHECK(dist(j[k], flat[k]) < 1e-6);
    }
}

TEST_CASE("fk: the right hand is the left hand's mirror image", "[kavana][fk]")
{
    std::mt19937 rng(3);
    for (int n = 0; n < 100; ++n)
    {
        Angles angles = n == 0 ? zeros() : random_angles(rng);
        if (n % 10 == 9)
            angles[static_cast<std::size_t>(n / 10) % kFkAngleCount] = std::numeric_limits<float>::quiet_NaN();
        const HandJoints l = forward_kinematics(generic_hand(), angles, true);
        const HandJoints r = forward_kinematics(generic_hand(), angles, false);
        for (std::size_t j = 0; j < kFkJointCount; ++j)
        {
            REQUIRE(l[j].valid == r[j].valid);
            CHECK(r[j].radius == l[j].radius);
            if (!l[j].valid)
                continue;
            CHECK(r[j].position[0] == Approx(-l[j].position[0]).margin(kFloatTol));
            CHECK(r[j].position[1] == Approx(l[j].position[1]).margin(kFloatTol));
            CHECK(r[j].position[2] == Approx(l[j].position[2]).margin(kFloatTol));
            // R_right = S R_left S with S = diag(-1, 1, 1): quaternion (x, -y, -z, w), up to sign.
            const auto& ql = l[j].orientation_xyzw;
            const auto& qr = r[j].orientation_xyzw;
            const double d = ql[0] * qr[0] - ql[1] * qr[1] - ql[2] * qr[2] + ql[3] * qr[3];
            CHECK(std::abs(d) == Approx(1.0).margin(1e-5));
        }
    }
}

TEST_CASE("fk: joint frames follow OpenXR on both hands", "[kavana][fk]")
{
    // -Z of every joint runs down its bone toward the next joint (the CTS quaternion.component_order check), and a
    // joint's +Y is on the back of the hand: the same side as the palm's +Y for a straight digit, and turned with it.
    std::mt19937 rng(4);
    for (int n = 0; n < 100; ++n)
    {
        const Angles angles = n == 0 ? zeros() : random_angles(rng);
        for (bool left : { true, false })
        {
            const HandJoints j = forward_kinematics(generic_hand(), angles, left);
            for (const auto& chain : kChain)
                for (std::size_t k = 0; k + 1 < 4; ++k)
                {
                    const V bone = sub(pos(j[chain[k + 1]]), pos(j[chain[k]]));
                    CHECK(angle_deg(axis(j[chain[k]], { 0, 0, -1 }), bone) < 0.01);
                }
            for (std::size_t f = 0; f < 4; ++f)
            {
                const V bone = sub(pos(j[kProximal[f]]), pos(j[kMetacarpal[f]]));
                CHECK(angle_deg(axis(j[kMetacarpal[f]], { 0, 0, -1 }), bone) < 0.01);
                CHECK(axis(j[kMetacarpal[f]], { 0, 1, 0 })[1] > 0.9);
            }
            // Tips copy their distal joint's frame; PALM copies WRIST's.
            for (const auto& chain : kChain)
                CHECK(j[chain[3]].orientation_xyzw == j[chain[2]].orientation_xyzw);
            CHECK(j[kPalm].orientation_xyzw == j[kWrist].orientation_xyzw);
        }
    }
}

TEST_CASE("fk: orientations are unit quaternions with w >= 0", "[kavana][fk]")
{
    std::mt19937 rng(5);
    for (int n = 0; n < 200; ++n)
    {
        const Angles angles = random_angles(rng);
        for (bool left : { true, false })
            for (const JointPose& j : forward_kinematics(generic_hand(), angles, left))
            {
                const auto& q = j.orientation_xyzw;
                CHECK(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) == Approx(1.0).margin(1e-6));
                CHECK(q[3] >= 0.0f);
            }
    }
}

TEST_CASE("fk: any finite angles give finite, valid joints", "[kavana][fk]")
{
    std::mt19937 rng(6);
    std::uniform_real_distribution<float> wide(-720.0f, 720.0f);
    std::vector<Angles> cases;
    for (float v : { -180.0f, -90.0f, 90.0f, 180.0f, 360.0f, 1.0e4f })
    {
        Angles a{};
        a.fill(v);
        cases.push_back(a);
    }
    for (int n = 0; n < 200; ++n)
    {
        Angles a{};
        for (float& v : a)
            v = wide(rng);
        cases.push_back(a);
    }
    for (const Angles& a : cases)
        for (bool left : { true, false })
            for (const JointPose& j : forward_kinematics(generic_hand(), a, left))
            {
                CHECK(j.valid);
                for (float v : j.position)
                    CHECK(std::isfinite(v));
                for (float v : j.orientation_xyzw)
                    CHECK(std::isfinite(v));
                CHECK(j.radius > 0.0f);
            }
}

TEST_CASE("fk: a NaN angle invalidates exactly the joints downstream of it", "[kavana][fk]")
{
    std::mt19937 rng(8);
    const Angles base = random_angles(rng);
    for (bool left : { true, false })
    {
        const HandJoints clean = forward_kinematics(generic_hand(), base, left);
        for (std::size_t i = 0; i < kFkAngleCount; ++i)
        {
            INFO("NaN at " << kFkAngleNames[i]);
            Angles a = base;
            a[i] = std::numeric_limits<float>::quiet_NaN();
            const HandJoints j = forward_kinematics(generic_hand(), a, left);
            const std::set<std::size_t> gone = downstream(i);
            for (std::size_t k = 0; k < kFkJointCount; ++k)
            {
                INFO("joint " << kFkJointNames[k]);
                if (gone.count(k) != 0)
                {
                    CHECK_FALSE(j[k].valid);
                    CHECK(j[k].position == std::array<float, 3>{ 0.0f, 0.0f, 0.0f });
                    CHECK(j[k].orientation_xyzw == std::array<float, 4>{ 0.0f, 0.0f, 0.0f, 1.0f });
                }
                else
                {
                    CHECK(j[k].valid);
                    CHECK(j[k].position == clean[k].position);
                    CHECK(j[k].orientation_xyzw == clean[k].orientation_xyzw);
                }
            }
        }
    }
}

TEST_CASE("fk: flexion curls the digits toward the palm", "[kavana][fk]")
{
    // The CTS shape.flex_direction check: curling moves the fingertips palmward (-Y), not to the back of the hand.
    for (bool left : { true, false })
    {
        const HandJoints open = forward_kinematics(generic_hand(), zeros(), left);
        Angles a = zeros();
        for (std::size_t f = 1; f < 5; ++f)
        {
            a[4 * f + 0] = 45.0f;
            a[4 * f + 2] = 60.0f;
            a[4 * f + 3] = 30.0f;
        }
        const HandJoints curled = forward_kinematics(generic_hand(), a, left);
        for (std::size_t f = 1; f < 5; ++f)
        {
            CHECK(curled[kChain[f][3]].position[1] < open[kChain[f][3]].position[1] - 0.03);
            // The bend stays in the finger's own plane (no roll on the generic fingers).
            CHECK(curled[kChain[f][3]].position[0] == Approx(open[kChain[f][0]].position[0]).margin(kFloatTol));
        }
        // The thumb's rolled MCP and IP carry its tip across the palm, toward the fingers.
        Angles t = zeros();
        t[1] = 40.0f;
        const HandJoints thumb_out = forward_kinematics(generic_hand(), t, left);
        t[2] = 60.0f;
        t[3] = 60.0f;
        const HandJoints thumb_flexed = forward_kinematics(generic_hand(), t, left);
        const double radial = left ? 1.0 : -1.0;
        CHECK(thumb_flexed[kThumbTip].position[1] < thumb_out[kThumbTip].position[1] - 0.02);
        CHECK(radial * thumb_flexed[kThumbTip].position[0] < radial * thumb_out[kThumbTip].position[0] - 0.01);
    }
}

TEST_CASE("fk: bend rolls tilt a digit's flexion plane; a hinge chain ignores its distal roll", "[kavana][fk]")
{
    HandGeometry rolled = generic_hand();
    rolled.roll[4] = { 0.4, 1.2 }; // little finger
    rolled.distal_about_middle_axis[4] = true;
    HandGeometry other_tip_roll = rolled;
    other_tip_roll.roll[4][1] = -0.7;
    HandGeometry own_tip_roll = rolled;
    own_tip_roll.distal_about_middle_axis[4] = false;

    Angles a = zeros();
    a[16] = 30.0f; // pinky.mcp_flex
    a[18] = 50.0f; // pinky.pip_flex
    a[19] = 40.0f; // pinky.dip_flex
    for (bool left : { true, false })
    {
        const HandJoints flat = forward_kinematics(generic_hand(), a, left);
        const HandJoints hinge = forward_kinematics(rolled, a, left);
        const HandJoints hinge2 = forward_kinematics(other_tip_roll, a, left);
        const HandJoints own = forward_kinematics(own_tip_roll, a, left);
        // The middle roll moves the little finger's tip out of its straight plane ...
        CHECK(std::abs(hinge[25].position[0] - flat[25].position[0]) > 0.005);
        // ... the hinge chain never reads the distal roll ...
        for (std::size_t j = 0; j < kFkJointCount; ++j)
        {
            CHECK(hinge[j].position == hinge2[j].position);
            CHECK(hinge[j].orientation_xyzw == hinge2[j].orientation_xyzw);
        }
        // ... and without it the distal roll turns the last bone.
        CHECK(dist(own[25], hinge[25]) > 0.002);
        CHECK(dist(own[24], hinge[24]) < kFloatTol);
        // A roll never changes a bone's length, and the other fingers do not move.
        CHECK(dist(own[24], own[25]) == Approx(generic_hand().length[4][2]).margin(kFloatTol));
        CHECK(hinge[15].position == flat[15].position);
    }
}

TEST_CASE("fk: the generic hand has human proportions", "[kavana][fk]")
{
    // NVIDIA's hand CTS priors (skeleton.anthropometric_plausibility); the palm is WRIST -> MIDDLE_PROXIMAL.
    const HandJoints j = forward_kinematics(generic_hand(), zeros(), true);
    const double palm = dist(j[kWrist], j[kMiddleProximal]);
    const double middle = digit_length(j, 2);
    CHECK(palm == Approx(0.10).margin(kFloatTol));
    CHECK(middle / palm >= 0.6);
    CHECK(middle / palm <= 1.5);
    CHECK(digit_length(j, 4) / middle >= 0.55);
    CHECK(digit_length(j, 4) / middle <= 1.0);
    CHECK(digit_length(j, 0) / middle >= 0.6);
    CHECK(digit_length(j, 0) / middle <= 1.5);
    CHECK_FALSE(generic_hand().source.empty());
}

TEST_CASE("fk: scale grows the hand about the wrist and keeps its frames", "[kavana][fk]")
{
    HandGeometry big = generic_hand();
    big.scale = 1.1;
    std::mt19937 rng(9);
    const Angles angles = random_angles(rng);
    for (bool left : { true, false })
    {
        const HandJoints a = forward_kinematics(generic_hand(), angles, left);
        const HandJoints b = forward_kinematics(big, angles, left);
        for (std::size_t j = 0; j < kFkJointCount; ++j)
            for (std::size_t k = 0; k < 3; ++k)
            {
                CHECK(b[j].position[k] == Approx(1.1 * a[j].position[k]).margin(kFloatTol));
                CHECK(b[j].orientation_xyzw[k] == Approx(a[j].orientation_xyzw[k]).margin(1e-5));
            }
    }
}

TEST_CASE("fk: a hand geometry from JSON", "[kavana][fk]")
{
    const std::string left = generic_template_json(true);
    std::string error;

    SECTION("a bare template")
    {
        const std::optional<HandGeometry> g = hand_geometry_from_json(left, &error);
        INFO(error);
        REQUIRE(g.has_value());
        CHECK(g->source == "test");
        check_same_hand(*g, generic_hand());
    }
    SECTION("a sidecar's hand_geometry, and a whole sidecar")
    {
        const std::string geometry = R"({"format": "kavana-hand-geometry/1", "label": "x", "template": )" + left + "}";
        const std::optional<HandGeometry> g = hand_geometry_from_json(geometry, &error);
        INFO(error);
        REQUIRE(g.has_value());
        check_same_hand(*g, generic_hand());
        const std::string sidecar = R"({"format": "kavana-kinematics/1", "hand_geometry": )" + geometry + "}";
        const std::optional<HandGeometry> s = hand_geometry_from_json(sidecar, &error);
        INFO(error);
        REQUIRE(s.has_value());
        check_same_hand(*s, generic_hand());
    }
    SECTION("a right-hand template becomes the same left-hand geometry")
    {
        const std::optional<HandGeometry> g = hand_geometry_from_json(generic_template_json(false), &error);
        INFO(error);
        REQUIRE(g.has_value());
        check_same_hand(*g, generic_hand());
    }
    SECTION("a geometry from hand tracking keeps its wrist joint's direction")
    {
        // The wrist joint 15 deg off the middle finger's line, on the little finger's side: the fingers then lean
        // 15 deg toward the little finger as seen from the wrist.
        const double slant = 15.0 * 3.14159265358979323846 / 180.0;
        const double wrist_x = -generic_hand().base[2][1] * std::tan(slant);
        const auto geometry = [&](bool left_hand, const std::string& labels)
        {
            return R"({"format": "kavana-hand-geometry/1", "source": {"labels": ")" + labels + R"("}, "template": )" +
                   generic_template_json(left_hand, wrist_x) + "}";
        };
        for (bool template_left : { true, false })
        {
            const auto g = hand_geometry_from_json(geometry(template_left, "x-hand-tracking"), &error);
            INFO(error);
            REQUIRE(g.has_value());
            std::mt19937 rng(11);
            for (bool left_hand : { true, false })
            {
                const double mirror = left_hand ? 1.0 : -1.0;
                const HandJoints flat = forward_kinematics(*g, zeros(), left_hand);
                CHECK(angle_deg(fit_plane(finger_plane_points(flat)).first, { 0, 1, 0 }) < 1.0);
                CHECK(angle_deg(sub(pos(flat[15]), pos(flat[12])), { -mirror * std::sin(slant), 0, -std::cos(slant) }) <
                      0.1);

                // Any shape is the undirected hand turned about the middle knuckle; the wrist stays 10 cm behind it.
                const Angles angles = random_angles(rng);
                const HandJoints a = forward_kinematics(generic_hand(), angles, left_hand);
                const HandJoints b = forward_kinematics(*g, angles, left_hand);
                CHECK(pos(b[kMiddleProximal])[0] == Approx(0.0).margin(1e-6));
                CHECK(pos(b[kMiddleProximal])[2] == Approx(-0.10).margin(1e-6));
                const double c = std::cos(slant), s = mirror * std::sin(slant);
                const auto turned = [&](const V& v) { return V{ c * v[0] + s * v[2], v[1], c * v[2] - s * v[0] }; };
                for (std::size_t digit = 0; digit < 5; ++digit)
                    for (std::size_t j : kChain[digit])
                    {
                        CHECK(norm(sub(sub(pos(b[j]), pos(b[kMiddleProximal])),
                                       turned(sub(pos(a[j]), pos(a[kMiddleProximal]))))) < 1e-5);
                        for (const V& unit_axis : { V{ 1, 0, 0 }, V{ 0, 1, 0 } })
                            CHECK(norm(sub(axis(b[j], unit_axis), turned(axis(a[j], unit_axis)))) < 1e-4);
                    }
            }
        }
        // A marker is not the wrist joint: where it sits changes nothing.
        const auto lab = hand_geometry_from_json(geometry(true, "markers"), &error);
        INFO(error);
        REQUIRE(lab.has_value());
        check_same_hand(*lab, generic_hand());
    }
    SECTION("malformed geometry is refused with a reason")
    {
        const auto refused = [&error](const std::string& text)
        {
            error.clear();
            const bool none = !hand_geometry_from_json(text, &error).has_value();
            return none && !error.empty();
        };
        CHECK(refused("not json"));
        CHECK(refused("[]"));
        CHECK(refused(R"({"format": "something/1"})"));
        CHECK(refused(R"({"format": "kavana-hand-geometry/1"})"));
        std::string bad = left;
        bad.replace(bad.find("\"hand\": \"left\""), 14, "\"hand\": \"both\"");
        CHECK(refused(bad));
        bad = left;
        bad.replace(bad.find("\"lengths_m\""), 11, "\"lengths\"");
        CHECK(refused(bad));
        bad = left;
        bad.replace(bad.find("\"Wrist_Ulnar\""), 13, "\"Wrist_Other\"");
        CHECK(refused(bad));
        // Right-hand markers labelled left: the palm normal comes out palmar.
        bad = generic_template_json(false);
        bad.replace(bad.find("\"hand\": \"right\""), 15, "\"hand\": \"left\"");
        CHECK(refused(bad));
        // A negative bone length.
        bad = left;
        const std::size_t at = bad.find("\"index\": [", bad.find("\"lengths_m\""));
        bad.insert(at + 10, "-");
        CHECK(refused(bad));
    }
}
