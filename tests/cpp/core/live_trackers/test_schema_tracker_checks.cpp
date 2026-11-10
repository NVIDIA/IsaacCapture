// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A schema tracker verifies each sample as its FlatBuffer table: one that fails ends the session update with a
// message naming the collection; valid data passes. A fake tensor runtime stands in for OpenXR on timespec platforms.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <deviceio_session/deviceio_session.hpp>
#include <deviceio_trackers/generic_3axis_pedal_tracker.hpp>
#include <deviceio_trackers/joint_se3_pose_tracker.hpp>
#include <schema/pedals_generated.h>
#include <schema/serialized.hpp>
#if defined(XR_USE_TIMESPEC)
#    include <tensor_test_support/fake_tensor_runtime.hpp>
#endif

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(XR_USE_TIMESPEC)

namespace
{

using tensor_test_support::FakeTensorRuntime;

std::vector<uint8_t> pedal_bytes(float left_pedal)
{
    core::Generic3AxisPedalOutputT native;
    native.left_pedal = left_pedal;
    const auto packed = core::pack<core::Generic3AxisPedalOutput>(native);
    return std::vector<uint8_t>(packed.buffer().begin(), packed.buffer().end());
}

} // namespace

TEST_CASE("A schema tracker refuses a sample that is not its data", "[unit][schema_tracker]")
{
    FakeTensorRuntime runtime;
    // The tensor carries the tracker's own name, so only the sample's bytes can tell that it is other data.
    runtime.create("poses", 64, "joint_se3_pose");
    runtime.push("poses", std::vector<uint8_t>(64, 0xFF), 1);

    auto tracker = std::make_shared<core::JointSe3PoseTracker>("poses");
    auto session = core::DeviceIOSession::run({ tracker }, runtime.handles());
    CHECK_THROWS_WITH(session->update(),
                      "SchemaTracker: a sample in collection 'poses' is not valid 'joint_se3_pose' "
                      "data for JointSe3PoseTracker; check its collection_id and its publisher");
}

TEST_CASE("A schema tracker reads a valid sample", "[unit][schema_tracker]")
{
    FakeTensorRuntime runtime;
    runtime.create("pedals", 256, "generic_3axis_pedal");
    runtime.push("pedals", pedal_bytes(0.25f), 1);

    auto tracker = std::make_shared<core::Generic3AxisPedalTracker>("pedals");
    auto session = core::DeviceIOSession::run({ tracker }, runtime.handles());
    session->update();
    const auto& data = tracker->get_data(*session);
    REQUIRE(data);
    CHECK(data->left_pedal() == 0.25f);
}

#endif
