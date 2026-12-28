// SPDX-FileCopyrightText: Copyright (c) 2026 BrainCo. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace plugins::revohuman::hand_math
{
using V = std::array<double, 3>;
using M = std::array<double, 9>; // Row-major rotations, matching the SDK.
inline V add(V a, V b)
{
    for (int i = 0; i < 3; ++i)
        a[i] += b[i];
    return a;
}
inline V scale(V a, double s)
{
    for (double& v : a)
        v *= s;
    return a;
}
inline V sub(V a, V b)
{
    return add(a, scale(b, -1));
}
inline double dot(V a, V b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline V cross(V a, V b)
{
    return { a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
// a / |a|, or NaN for a vector too short to have a direction.
template <std::size_t N>
std::array<double, N> unit(std::array<double, N> a)
{
    double n = 0;
    for (double v : a)
        n += v * v;
    n = std::sqrt(n);
    for (double& v : a)
        v = n > 1e-12 ? v / n : std::numeric_limits<double>::quiet_NaN();
    return a;
}
inline V mv(const M& a, V b)
{
    V o{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            o[i] += a[3 * i + j] * b[j];
    return o;
}
inline M mul(const M& a, const M& b)
{
    M o{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                o[3 * i + j] += a[3 * i + k] * b[3 * k + j];
    return o;
}
inline M transpose(const M& a)
{
    return { a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8] };
}
// Rotation whose Z is z and whose Y is y made orthogonal to it.
inline M frame(V z, V y)
{
    z = unit(z);
    y = sub(y, scale(z, dot(y, z)));
    if (dot(y, y) < 1e-14)
        y = cross(z, std::abs(z[0]) < .8 ? V{ 1, 0, 0 } : V{ 0, 1, 0 });
    y = unit(y);
    const V x = unit(cross(y, z));
    y = unit(cross(z, x));
    return { x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2] };
}
inline std::array<double, 4> quaternion(const M& a)
{
    std::array<double, 4> q{};
    const double trace = a[0] + a[4] + a[8];
    if (trace > 0)
    {
        const double s = 2 * std::sqrt(trace + 1);
        q = { (a[7] - a[5]) / s, (a[2] - a[6]) / s, (a[3] - a[1]) / s, s / 4 };
    }
    else
    {
        int i = a[4] > a[0] ? 1 : 0;
        if (a[8] > a[3 * i + i])
            i = 2;
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double s = 2 * std::sqrt(1 + a[3 * i + i] - a[3 * j + j] - a[3 * k + k]);
        q[i] = s / 4;
        q[j] = (a[3 * i + j] + a[3 * j + i]) / s;
        q[k] = (a[3 * i + k] + a[3 * k + i]) / s;
        q[3] = (a[3 * k + j] - a[3 * j + k]) / s;
    }
    return unit(q);
}
inline bool finite(const auto& values)
{
    return std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); });
}
}
