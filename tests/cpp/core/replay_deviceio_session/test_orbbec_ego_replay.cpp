// SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "temporary_mcap_file.hpp"

#include <catch2/catch_test_macros.hpp>
#include <deviceio_session/replay_session.hpp>
#include <deviceio_trackers/orbbec_ego_device_state_tracker.hpp>
#include <deviceio_trackers/orbbec_ego_frame_metadata_tracker.hpp>
#include <deviceio_trackers/orbbec_ego_imu_tracker.hpp>
#include <mcap/recording_traits.hpp>
#include <mcap/tracker_channels.hpp>
#include <schema/orbbec_ego_calibration_bfbs_generated.h>
#include <schema/orbbec_ego_camera_bfbs_generated.h>
#include <schema/orbbec_ego_device_state_bfbs_generated.h>
#include <schema/orbbec_ego_imu_bfbs_generated.h>

#include <memory>
#include <string>
#include <vector>

namespace
{

std::vector<std::string> channels(auto values)
{
    return { values.begin(), values.end() };
}

} // namespace

TEST_CASE("EGO replay reads every raw stream and retains snapshots", "[unit][replay][ego]")
{
    const auto path = replay_tests::get_temp_mcap_path();
    const replay_tests::TempFileCleanup cleanup(path);
    {
        mcap::McapWriter writer;
        mcap::McapWriterOptions options("ego-test");
        options.compression = mcap::Compression::None;
        REQUIRE(writer.open(path, options).ok());
        const auto frame_channels = channels(core::OrbbecEgoCameraRecordingTraits::recording_channels);
        const auto imu_channels = channels(core::OrbbecEgoImuRecordingTraits::recording_channels);
        core::McapTrackerChannels<core::OrbbecEgoFrameMetadataRecord> left(
            writer, "orbbec_ego_metadata_colorleft", frame_channels);
        core::McapTrackerChannels<core::OrbbecEgoFrameMetadataRecord> right(
            writer, "orbbec_ego_metadata_colorright", frame_channels);
        core::McapTrackerChannels<core::OrbbecEgoImuBatchRecord> accel(writer, "orbbec_ego_imu_accel", imu_channels);
        core::McapTrackerChannels<core::OrbbecEgoImuBatchRecord> gyro(writer, "orbbec_ego_imu_gyro", imu_channels);
        core::McapTrackerChannels<core::OrbbecEgoDeviceStateRecord> state(
            writer, "orbbec_ego_device", channels(core::OrbbecEgoDeviceStateRecordingTraits::recording_channels));
        core::OrbbecEgoCalibrationT geometry;
        geometry.color_left = std::make_shared<core::OrbbecEgoCameraIntrinsicsT>();
        geometry.color_left->fx = 507;
        const auto calibration = core::pack<core::OrbbecEgoCalibration>(geometry);
        for (const auto* eye : { "orbbec_ego_metadata_colorleft", "orbbec_ego_metadata_colorright" })
        {
            core::McapTrackerChannels<core::OrbbecEgoCalibration> metadata(
                writer, eye, channels(core::OrbbecEgoCameraRecordingTraits::metadata_channels));
            metadata.write(0, calibration, 50);
        }
        for (uint64_t sequence = 1; sequence <= 3; ++sequence)
        {
            const core::DeviceDataTimestamp timestamp(sequence * 100, sequence * 90, sequence * 80);
            const bool inactive = sequence == 2;
            core::OrbbecEgoFrameMetadataT frame;
            frame.sequence_number = sequence;
            frame.capture_epoch = 3;
            frame.stream = core::OrbbecEgoCameraStream_ColorLeft;
            const auto left_record =
                core::pack_record<core::OrbbecEgoFrameMetadataRecord>(inactive ? nullptr : &frame, timestamp);
            left.write(0, left_record);
            frame.stream = core::OrbbecEgoCameraStream_ColorRight;
            const auto right_record =
                core::pack_record<core::OrbbecEgoFrameMetadataRecord>(inactive ? nullptr : &frame, timestamp);
            right.write(0, right_record);
            core::OrbbecEgoImuBatchT batch;
            batch.sequence_number = sequence;
            batch.sensor = core::OrbbecEgoImuSensor_Accel;
            batch.samples.emplace_back(1, 2, 3, 90, 80);
            const auto accel_record =
                core::pack_record<core::OrbbecEgoImuBatchRecord>(inactive ? nullptr : &batch, timestamp);
            accel.write(0, accel_record);
            batch.sensor = core::OrbbecEgoImuSensor_Gyro;
            const auto gyro_record =
                core::pack_record<core::OrbbecEgoImuBatchRecord>(inactive ? nullptr : &batch, timestamp);
            gyro.write(0, gyro_record);
            core::OrbbecEgoDeviceStateT device;
            device.device_uid = "ego";
            device.capture_epoch = 3;
            core::OrbbecEgoSdkReportT report;
            report.sequence_number = sequence;
            device.event.Set(report);
            const auto state_record =
                core::pack_record<core::OrbbecEgoDeviceStateRecord>(inactive ? nullptr : &device, timestamp);
            state.write(0, state_record);
        }
        writer.close();
    }

    core::OrbbecEgoFrameMetadataTracker left("ego/ColorLeft");
    core::OrbbecEgoFrameMetadataTracker right("ego/ColorRight");
    core::OrbbecEgoImuTracker accel("ego/Accel");
    core::OrbbecEgoImuTracker gyro("ego/Gyro");
    core::OrbbecEgoDeviceStateTracker state("ego_device/DeviceState");
    auto session = core::ReplaySession::run({ path,
                                              {
                                                  { &left, "orbbec_ego_metadata_colorleft" },
                                                  { &right, "orbbec_ego_metadata_colorright" },
                                                  { &accel, "orbbec_ego_imu_accel" },
                                                  { &gyro, "orbbec_ego_imu_gyro" },
                                                  { &state, "orbbec_ego_device" },
                                              } });
    CHECK_FALSE(left.get_data(*session));
    session->update();
    const auto snapshot = left.get_data(*session);
    REQUIRE(snapshot);
    for (uint64_t sequence = 1; sequence <= 3; ++sequence)
    {
        if (sequence > 1)
            session->update();
        if (sequence == 2)
        {
            CHECK_FALSE(left.get_data(*session));
            CHECK_FALSE(right.get_data(*session));
            CHECK_FALSE(accel.get_data(*session));
            CHECK_FALSE(gyro.get_data(*session));
            CHECK_FALSE(state.get_data(*session));
            continue;
        }
        REQUIRE(right.get_data(*session));
        CHECK(left.get_data(*session)->sequence_number() == sequence);
        CHECK(right.get_data(*session)->stream() == core::OrbbecEgoCameraStream_ColorRight);
        REQUIRE(accel.get_data(*session));
        REQUIRE(gyro.get_data(*session));
        CHECK(accel.get_data(*session)->sensor() == core::OrbbecEgoImuSensor_Accel);
        CHECK(gyro.get_data(*session)->sensor() == core::OrbbecEgoImuSensor_Gyro);
        REQUIRE(state.get_data(*session));
        CHECK(state.get_data(*session)->event_as_OrbbecEgoSdkReport()->sequence_number() == sequence);
    }
    session->update();
    CHECK_FALSE(left.get_data(*session));
    CHECK_FALSE(right.get_data(*session));
    CHECK_FALSE(accel.get_data(*session));
    CHECK_FALSE(gyro.get_data(*session));
    for (const auto* eye : { &left, &right })
    {
        const auto& calibration = eye->get_metadata(*session);
        REQUIRE(calibration);
        REQUIRE(calibration->color_left());
        CHECK(calibration->color_left()->fx() == 507);
        CHECK_FALSE(calibration->color_right());
    }
    CHECK_FALSE(state.get_data(*session));
    session.reset();
    CHECK(snapshot->sequence_number() == 1);
    CHECK(snapshot->capture_epoch() == 3);
}
