// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "inc/kavana_plugin/sidecar.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace plugins
{
namespace kavana
{
namespace
{

using nlohmann::json;

constexpr std::string_view kFormat = "kavana-kinematics/1";

[[noreturn]] void fail(const std::string& what)
{
    throw std::invalid_argument("sidecar: " + what);
}

std::string path_of(const std::string& path, const std::string& key)
{
    return path.empty() ? key : path + "." + key;
}

// Plain pointers, not std::string: GCC 13 flags a returned reference whenever an argument is a class temporary.
const json& field(const json& owner, const char* key, const char* path)
{
    if (!owner.is_object())
        fail(std::string(path) + " is not an object");
    const auto it = owner.find(key);
    if (it == owner.end())
        fail("missing " + path_of(path, key));
    return *it;
}

double number(const json& owner, const std::string& key, const std::string& path = {})
{
    const json& v = field(owner, key.c_str(), path.c_str());
    if (!v.is_number())
        fail(path_of(path, key) + " must be a number");
    const double d = v.get<double>();
    if (!std::isfinite(d))
        fail(path_of(path, key) + " must be finite");
    return d;
}

int integer(const json& owner, const std::string& key, const std::string& path = {})
{
    const json& v = field(owner, key.c_str(), path.c_str());
    if (!v.is_number_integer())
        fail(path_of(path, key) + " must be an integer");
    // get<int>() would narrow silently. The double is exact over the whole range of int.
    const double d = v.get<double>();
    if (d < std::numeric_limits<int>::min() || d > std::numeric_limits<int>::max())
        fail(path_of(path, key) + " is out of range");
    return v.get<int>();
}

std::string text(const json& owner, const std::string& key, const std::string& path = {})
{
    const json& v = field(owner, key.c_str(), path.c_str());
    if (!v.is_string())
        fail(path_of(path, key) + " must be a string");
    return v.get<std::string>();
}

bool flag(const json& owner, const std::string& key, const std::string& path)
{
    const json& v = field(owner, key.c_str(), path.c_str());
    if (!v.is_boolean())
        fail(path_of(path, key) + " must be true or false");
    return v.get<bool>();
}

std::vector<double> numbers(const json& owner, const std::string& key, const std::string& path = {})
{
    const json& v = field(owner, key.c_str(), path.c_str());
    if (!v.is_array())
        fail(path_of(path, key) + " must be a list of numbers");
    std::vector<double> out;
    out.reserve(v.size());
    for (const json& e : v)
    {
        if (!e.is_number() || !std::isfinite(e.get<double>()))
            fail(path_of(path, key) + " must be a list of finite numbers");
        out.push_back(e.get<double>());
    }
    return out;
}

template <std::size_t N>
std::array<double, N> fixed(const json& owner, const std::string& key, const std::string& path = {})
{
    const std::vector<double> v = numbers(owner, key, path);
    if (v.size() != N)
        fail(path_of(path, key) + " needs " + std::to_string(N) + " values, has " + std::to_string(v.size()));
    std::array<double, N> out{};
    std::copy(v.begin(), v.end(), out.begin());
    return out;
}

FilterSpec filter(const json& filters, const std::string& key)
{
    const std::string path = "filters." + key;
    const json& f = field(filters, key.c_str(), "filters");
    FilterSpec spec{ numbers(f, "b", path), numbers(f, "a", path), numbers(f, "zi", path), integer(f, "padlen", path) };
    if (f.contains("padtype") && text(f, "padtype", path) != "odd")
        fail(path + ".padtype must be \"odd\"");
    if (spec.a.empty() || spec.a.size() != spec.b.size())
        fail(path + ": a and b need the same, non-zero length");
    if (spec.a[0] != 1.0)
        fail(path + ".a[0] must be 1");
    if (spec.zi.size() != spec.a.size() - 1)
        fail(path + ".zi needs len(a) - 1 values");
    if (spec.padlen < 0)
        fail(path + ".padlen must not be negative");
    return spec;
}

void check(const Sidecar& s)
{
    if (s.hand != "left" && s.hand != "right")
        fail("hand must be \"left\" or \"right\", got \"" + s.hand + "\"");
    if (s.fs_hz <= 0 || s.window <= 0 || s.pad < 0)
        fail("fs_hz and window must be positive and pad not negative");
    if (!(s.hop_s > 0))
        fail("hop_s must be positive");
    std::array<int, kModelChannels> sorted = s.channel_order;
    std::sort(sorted.begin(), sorted.end());
    for (std::size_t i = 0; i < kModelChannels; ++i)
        if (sorted[i] != static_cast<int>(i))
            fail("channel_order must be a permutation of 0..7");
    for (std::size_t i = 0; i < kModelChannels; ++i)
        if (!(s.norm_std[i] > 0))
            fail("norm_std must be positive");
    for (const FilterSpec* f : { &s.highpass, &s.notch })
        if (static_cast<std::size_t>(f->padlen) >= s.samples_needed())
            fail("a filter's padlen must be shorter than window + pad");
    for (std::size_t i = 0; i < kAngleCount; ++i)
        if (!(s.pose_prior.lo[i] <= s.pose_prior.hi[i]))
            fail("pose_prior.lo must not exceed pose_prior.hi (angle " + std::string(angle_names()[i]) + ")");
    if (s.smoother.kind != "one_euro" && s.smoother.kind != "off")
        fail("smoother.kind must be \"one_euro\" or \"off\", got \"" + s.smoother.kind + "\"");
    if (s.smoother.kind == "one_euro" &&
        !(s.smoother.min_cutoff > 0 && s.smoother.beta >= 0 && s.smoother.d_cutoff > 0 && s.smoother.max_gap_s > 0))
        fail("smoother needs min_cutoff, d_cutoff and max_gap_s positive and beta not negative");
}

} // namespace

const std::array<std::string_view, kAngleCount>& angle_names()
{
    static constexpr std::array<std::string_view, kAngleCount> kNames = {
        "thumb.cmc_flex",  "thumb.cmc_abd",   "thumb.mcp_flex", "thumb.ip_flex",   "index.mcp_flex",
        "index.mcp_abd",   "index.pip_flex",  "index.dip_flex", "middle.mcp_flex", "middle.mcp_abd",
        "middle.pip_flex", "middle.dip_flex", "ring.mcp_flex",  "ring.mcp_abd",    "ring.pip_flex",
        "ring.dip_flex",   "pinky.mcp_flex",  "pinky.mcp_abd",  "pinky.pip_flex",  "pinky.dip_flex",
    };
    return kNames;
}

Sidecar parse_sidecar(std::string_view json_text)
{
    json o;
    try
    {
        o = json::parse(json_text);
    }
    catch (const json::parse_error& e)
    {
        fail(std::string("not valid JSON: ") + e.what());
    }
    if (!o.is_object())
        fail("the top level must be an object");
    if (const std::string format = text(o, "format"); format != kFormat)
        fail("format is \"" + format + "\", expected \"" + std::string(kFormat) + "\"");

    Sidecar s;
    s.label = text(o, "label");
    s.hand = text(o, "hand");
    s.fs_hz = integer(o, "fs_hz");
    s.window = integer(o, "window");
    s.pad = integer(o, "pad");
    s.hop_s = number(o, "hop_s");

    const std::array<double, kModelChannels> order = fixed<kModelChannels>(o, "channel_order");
    for (std::size_t i = 0; i < kModelChannels; ++i)
    {
        if (order[i] != std::floor(order[i]))
            fail("channel_order must hold integers");
        if (order[i] < 0 || order[i] >= static_cast<double>(kModelChannels)) // before the cast, which could overflow
            fail("channel_order must be a permutation of 0..7");
        s.channel_order[i] = static_cast<int>(order[i]);
    }

    const json& classes = field(o, "classes", "");
    if (!classes.is_array() || classes.size() != kAngleCount)
        fail("classes must list the " + std::to_string(kAngleCount) + " angle names");
    for (std::size_t i = 0; i < kAngleCount; ++i)
        if (!classes[i].is_string() || classes[i].get<std::string>() != angle_names()[i])
            fail("classes[" + std::to_string(i) + "] must be \"" + std::string(angle_names()[i]) + "\"");

    s.norm_mean = fixed<kModelChannels>(o, "norm_mean");
    s.norm_std = fixed<kModelChannels>(o, "norm_std");

    const json& filters = field(o, "filters", "");
    s.highpass = filter(filters, "highpass");
    s.notch = filter(filters, "notch");

    const json& prior = field(o, "pose_prior", "");
    if (prior.contains("k") && !prior["k"].is_null())
        fail("pose_prior.k is not supported; only limits are");
    s.pose_prior.enabled = flag(prior, "enabled", "pose_prior");
    s.pose_prior.limits = flag(prior, "limits", "pose_prior");
    s.pose_prior.lo = fixed<kAngleCount>(prior, "lo", "pose_prior");
    s.pose_prior.hi = fixed<kAngleCount>(prior, "hi", "pose_prior");

    const json& sm = field(o, "smoother", "");
    s.smoother.kind = text(sm, "kind", "smoother");
    if (s.smoother.kind == "one_euro")
    {
        s.smoother.min_cutoff = number(sm, "min_cutoff", "smoother");
        s.smoother.beta = number(sm, "beta", "smoother");
        s.smoother.d_cutoff = number(sm, "d_cutoff", "smoother");
        s.smoother.max_gap_s = number(sm, "max_gap_s", "smoother");
    }

    const json& onnx = field(o, "onnx", "");
    s.onnx_input = text(onnx, "input", "onnx");
    s.onnx_output = text(onnx, "output", "onnx");

    if (const auto it = o.find("hand_geometry"); it != o.end() && !it->is_null())
    {
        if (!it->is_object())
            fail("hand_geometry must be an object");
        s.hand_geometry_json = it->dump();
    }

    check(s);
    return s;
}

Sidecar load_sidecar(const std::string& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open the sidecar " + path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    try
    {
        return parse_sidecar(buffer.str());
    }
    catch (const std::invalid_argument& e)
    {
        throw std::invalid_argument(path + ": " + e.what());
    }
}

Sidecar toy_sidecar()
{
    Sidecar s;
    s.label = "toy";
    s.hand = "left";
    s.fs_hz = 2000;
    s.window = 2000;
    s.pad = 500;
    s.hop_s = 0.1;
    s.channel_order = { 0, 1, 2, 3, 4, 5, 6, 7 };
    s.norm_mean.fill(0.0);
    s.norm_std.fill(0.01);
    // scipy.signal.butter(4, 20, "highpass", fs=2000) and iirnotch(50, 30, fs=2000), zi = lfilter_zi(b, a),
    // padlen = 3 * max(len(a), len(b)) (scipy 1.18).
    s.highpass = { { 0.9211709934999417, -3.6846839739997668, 5.52702596099965, -3.6846839739997668, 0.9211709934999417 },
                   { 1.0, -3.835825540647348, 5.520819136622229, -3.5335352194630145, 0.848555999266477 },
                   { -0.9211709935153878, 2.7635129805436263, -2.7635129805412966, 0.9211709935130483 },
                   15 };
    s.notch = { { 0.9973888361673892, -1.9702186490445686, 0.9973888361673892 },
                { 1.0, -1.9702186490445686, 0.9947776723347783 },
                { 0.002611163832610841, 0.002611163832610841 },
                9 };
    // Nominal active ranges of motion in degrees (flexion positive), angle_names() order.
    s.pose_prior.enabled = true;
    s.pose_prior.limits = true;
    s.pose_prior.lo = { -20, -10, -10, -15, -30, -20, 0, 0, -30, -15, 0, 0, -30, -20, 0, 0, -30, -20, 0, 0 };
    s.pose_prior.hi = { 45, 60, 55, 80, 90, 20, 100, 80, 90, 15, 100, 80, 90, 20, 100, 80, 90, 30, 100, 80 };
    s.smoother = { "one_euro", 1.0, 0.01, 1.0, 0.5 };
    s.builtin = true;
    check(s);
    return s;
}

} // namespace kavana
} // namespace plugins
