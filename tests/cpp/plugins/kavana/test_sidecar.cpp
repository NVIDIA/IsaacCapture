// SPDX-FileCopyrightText: Copyright (c) 2026 Wearable Devices Ltd. All rights reserved. Kavana by Wearable Devices Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "sidecar_json.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <kavana_plugin/pipeline.hpp>
#include <kavana_plugin/sidecar.hpp>

#include <stdexcept>
#include <string>

using namespace plugins::kavana;
using Catch::Matchers::ContainsSubstring;

namespace
{

std::string replaced(std::string text, const std::string& from, const std::string& to)
{
    const auto at = text.find(from);
    REQUIRE(at != std::string::npos);
    return text.replace(at, from.size(), to);
}

void require_refused(const std::string& json, const std::string& reason)
{
    try
    {
        parse_sidecar(json);
        FAIL("parsed a sidecar that should be refused: " << reason);
    }
    catch (const std::invalid_argument& e)
    {
        CHECK_THAT(e.what(), ContainsSubstring(reason));
    }
}

} // namespace

TEST_CASE("the built-in toy sidecar", "[kavana][sidecar]")
{
    const Sidecar toy = toy_sidecar();
    CHECK(toy.label == "toy");
    CHECK(toy.builtin);
    CHECK(toy.fs_hz == 2000);
    CHECK(toy.window == 2000);
    CHECK(toy.pad == 500);
    CHECK(toy.samples_needed() == 2500);
    CHECK(toy.hop_s == 0.1);
    CHECK(toy.highpass.b.size() == 5);
    CHECK(toy.highpass.padlen == 15);
    CHECK(toy.notch.b.size() == 3);
    CHECK(toy.notch.padlen == 9);
    for (std::size_t i = 0; i < kModelChannels; ++i)
    {
        CHECK(toy.channel_order[i] == static_cast<int>(i));
        CHECK(toy.norm_mean[i] == 0.0);
        CHECK(toy.norm_std[i] == 0.01);
    }
    CHECK(toy.pose_prior.enabled);
    CHECK(toy.pose_prior.limits);
    for (std::size_t i = 0; i < kAngleCount; ++i)
        CHECK(toy.pose_prior.lo[i] < toy.pose_prior.hi[i]);
    CHECK(toy.smoother.kind == "one_euro");
    CHECK(toy.smoother.min_cutoff == 1.0);
    CHECK(toy.smoother.beta == 0.01);
    CHECK(toy.smoother.d_cutoff == 1.0);
    CHECK(toy.smoother.max_gap_s == 0.5);
    CHECK(toy.onnx_input == "emg");
    CHECK(toy.onnx_output == "angles_deg");
    CHECK(toy.hand_geometry_json.empty());
}

TEST_CASE("the angle names", "[kavana][sidecar]")
{
    CHECK(angle_names().front() == "thumb.cmc_flex");
    CHECK(angle_names()[5] == "index.mcp_abd");
    CHECK(angle_names().back() == "pinky.dip_flex");
}

TEST_CASE("a sidecar parses into its fields", "[kavana][sidecar]")
{
    const Sidecar s = parse_sidecar(kavana_test::synthetic_sidecar_json(
        ", \"hand_geometry\": {\"format\": \"kavana-hand-geometry/1\", \"label\": \"test\"}, \"unused_key\": 1"));
    const Sidecar toy = toy_sidecar();
    CHECK(s.label == "synthetic");
    CHECK(s.hand == "right");
    CHECK_FALSE(s.builtin);
    CHECK(s.window == 200);
    CHECK(s.pad == 50);
    CHECK(s.channel_order == std::array<int, kModelChannels>{ 2, 0, 3, 1, 7, 5, 4, 6 });
    CHECK(s.norm_mean[3] == 3e-4);
    CHECK(s.norm_std[4] == 0.03);
    CHECK(s.highpass.b == toy.highpass.b); // 17 significant digits round-trip exactly
    CHECK(s.highpass.a == toy.highpass.a);
    CHECK(s.highpass.zi == toy.highpass.zi);
    CHECK(s.notch.zi == toy.notch.zi);
    CHECK(s.notch.padlen == 9);
    CHECK(s.pose_prior.lo == toy.pose_prior.lo);
    CHECK(s.pose_prior.hi == toy.pose_prior.hi);
    CHECK(s.smoother.max_gap_s == 0.5);
    CHECK(s.onnx_input == "emg");
    CHECK(s.onnx_output == "angles_deg");
    CHECK_THAT(s.hand_geometry_json, ContainsSubstring("kavana-hand-geometry/1"));
}

TEST_CASE("a sidecar with a fault is refused with the field named", "[kavana][sidecar]")
{
    const std::string good = kavana_test::synthetic_sidecar_json();
    require_refused("{", "not valid JSON");
    require_refused(replaced(good, "kavana-kinematics/1", "kavana-kinematics/2"), "format");
    require_refused(replaced(good, "\"thumb.cmc_abd\"", "\"thumb.abd\""), "classes[1]");
    require_refused(replaced(good, "[2, 0, 3, 1, 7, 5, 4, 6]", "[2, 0, 3, 1, 7, 5, 5, 6]"), "channel_order");
    require_refused(replaced(good, "[2, 0, 3, 1, 7, 5, 4, 6]", "[1e100, 0, 3, 1, 7, 5, 4, 6]"), "channel_order");
    require_refused(replaced(good, "[2, 0, 3, 1, 7, 5, 4, 6]", "[-1, 0, 3, 1, 7, 5, 4, 6]"), "channel_order");
    require_refused(replaced(good, "\"norm_std\": [0.01", "\"norm_std\": [0.0"), "norm_std");
    require_refused(replaced(good, "\"norm_mean\": [0.0, ", "\"norm_mean\": ["), "norm_mean needs 8");
    require_refused(replaced(good, "\"k\": null", "\"k\": 3"), "pose_prior.k");
    require_refused(replaced(good, "\"kind\": \"one_euro\"", "\"kind\": \"kalman\""), "smoother.kind");
    require_refused(replaced(good, "\"padtype\": \"odd\"", "\"padtype\": \"even\""), "padtype");
    require_refused(replaced(good, "\"window\": 200", "\"window\": \"200\""), "window");
    // 2^32 + 200 would narrow to 200.
    require_refused(replaced(good, "\"window\": 200", "\"window\": 4294967496"), "window is out of range");
    require_refused(replaced(good, "\"pad\": 50", "\"pad\": 18446744073709551615"), "pad is out of range");
    require_refused(replaced(good, "\"padlen\": 9", "\"padlen\": 4294967305"), "padlen is out of range");
    require_refused(replaced(good, "\"hand\": \"right\"", "\"hand\": \"both\""), "hand");
    require_refused(replaced(good, ", \"onnx\": {\"input\": \"emg\", \"output\": \"angles_deg\"}", ""), "onnx");
}

TEST_CASE("the window and pad add up without overflow", "[kavana][sidecar]")
{
    Sidecar s = toy_sidecar();
    s.window = 2147483647;
    s.pad = 50;
    CHECK(s.samples_needed() == 2147483697u);
}

TEST_CASE("a trained model's sidecar is the .json next to it", "[kavana][sidecar]")
{
    CHECK(sidecar_path_for("/models/left/model.onnx") == "/models/left/model.json");
    CHECK(sidecar_path_for("model") == "model.json");
}

TEST_CASE("an empty model path loads the toy; a missing file fails", "[kavana][sidecar]")
{
    LoadedModel toy = load_model("", 1);
    CHECK(toy.sidecar.builtin);
    CHECK(toy.model->description() == "toy (built in)");
    CHECK_THROWS(load_model("/nonexistent/kavana_model.onnx", 1));
}
