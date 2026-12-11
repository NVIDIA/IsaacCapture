# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc

import pytest

from isaaccapture.schema import (
    DeviceDataTimestamp,
    OrbbecEgoFrameMetadata,
    OrbbecEgoFrameMetadataRecord,
    OrbbecEgoCalibration,
    OrbbecEgoCalibrationRecord,
    OrbbecEgoCameraIntrinsics,
    OrbbecEgoDistortionCoefficients,
    OrbbecEgoDistortionModel,
    OrbbecEgoCalibrationSource,
    OrbbecEgoPropertyId,
    OrbbecEgoPropertyReading,
    Point,
    Pose,
    Quaternion,
    OrbbecEgoCameraStream,
    OrbbecEgoCaptureHealth,
    OrbbecEgoRecoveryStage,
    OrbbecEgoDiagnosticEvent,
    OrbbecEgoSdkReport,
    OrbbecEgoCaptureSummary,
    OrbbecEgoRecoveryEvent,
    OrbbecEgoDeviceSnapshot,
    OrbbecEgoDeviceState,
    OrbbecEgoDeviceStateRecord,
    OrbbecEgoExtrinsics,
    OrbbecEgoImuBatch,
    OrbbecEgoImuBatchRecord,
    OrbbecEgoImuSample,
    OrbbecEgoImuSensor,
    OrbbecEgoPixelFormat,
)


def test_camera_payload_and_retained_record_views():
    metadata = OrbbecEgoFrameMetadata(
        stream=OrbbecEgoCameraStream.ColorRight,
        sequence_number=2**64 - 1,
        width=1600,
        height=1300,
        fps=30,
        pixel_format=OrbbecEgoPixelFormat.H265,
        encoded_bytes=123,
        capture_epoch=3,
    )
    assert metadata.stream == OrbbecEgoCameraStream.ColorRight
    assert metadata.sequence_number == 2**64 - 1
    assert "ColorRight" in repr(metadata)
    with pytest.raises(AttributeError):
        metadata.capture_epoch = 4

    record = OrbbecEgoFrameMetadataRecord(metadata, DeviceDataTimestamp(1, 2, 3))
    payload = record.data
    timestamp = record.timestamp
    del metadata, record
    gc.collect()
    assert payload.capture_epoch == 3
    assert timestamp.sample_time_raw_device_clock == 3
    assert OrbbecEgoFrameMetadataRecord(None, DeviceDataTimestamp(1, 2, 3)).data is None


@pytest.mark.parametrize("temperature", [None, 0.0, 24.5])
def test_imu_batch_temperature_round_trip(temperature):
    batch = OrbbecEgoImuBatch(temperature_c=temperature)
    record = OrbbecEgoImuBatchRecord(batch, DeviceDataTimestamp(1, 2, 3))
    assert record.data.temperature_c == temperature


def test_imu_batch_temperature_defaults_to_missing():
    assert OrbbecEgoImuBatch().temperature_c is None
    with pytest.raises(ValueError, match="temperature must be finite or None"):
        OrbbecEgoImuBatch(temperature_c=float("nan"))


def test_auxiliary_payloads_and_nested_calibration():
    imu = OrbbecEgoImuBatch(
        sensor=OrbbecEgoImuSensor.Gyro,
        sample_rate_hz=1000,
        samples=[OrbbecEgoImuSample(1, 2, 3, 100, 200)],
        capture_epoch=2,
        temperature_c=24.5,
    )
    sample = imu.samples[0]
    assert imu.temperature_c == 24.5
    del imu
    assert sample.z_si == 3
    assert sample.sample_time_raw_device_clock_ns == 200
    assert not hasattr(sample, "temperature_c")
    with pytest.raises(AttributeError):
        sample.z_si = 4
    intrinsics = OrbbecEgoCameraIntrinsics(
        width=1600,
        fx=800,
        model=OrbbecEgoDistortionModel.KannalaBrandt4,
        coefficients=OrbbecEgoDistortionCoefficients(k4=4, p1=7),
        source=OrbbecEgoCalibrationSource.AlignmentYaml,
    )
    calibration = OrbbecEgoCalibration(
        device_uid="ego",
        color_left=intrinsics,
        left_to_right=OrbbecEgoExtrinsics(
            pose=Pose(Point(0.060, 0, 0), Quaternion(0, 0, 0, 1)),
            source=OrbbecEgoCalibrationSource.Sdk,
        ),
        capture_epoch=2,
    )
    left, transform = calibration.color_left, calibration.left_to_right
    del calibration, intrinsics
    gc.collect()
    assert left.width == 1600
    assert left.coefficients.p1 == 7
    assert left.model == OrbbecEgoDistortionModel.KannalaBrandt4
    assert left.source == OrbbecEgoCalibrationSource.AlignmentYaml
    assert transform.pose.position.x == pytest.approx(0.060)
    assert transform.source == OrbbecEgoCalibrationSource.Sdk
    assert OrbbecEgoCalibration().color_left is None

    state = OrbbecEgoDeviceState(
        "ego",
        2,
        OrbbecEgoCaptureSummary(
            OrbbecEgoCaptureHealth.Warning, "queue warning", 4096, 3482, 0, 0, False
        ),
    )
    assert state.event.capture_health == OrbbecEgoCaptureHealth.Warning
    assert not hasattr(state.event, "readings")
    assert not hasattr(state.event, "stage")


def test_no_tracked_wrapper_compatibility_layer():
    import isaaccapture.schema as schema

    assert not hasattr(schema, "OrbbecEgoFrameMetadataTracked")
    assert not hasattr(schema, "OrbbecEgoFrameMetadataTrackedT")
    assert not hasattr(schema, "EgoFrameMetadata")
    assert not hasattr(schema, "EgoFrameMetadataRecord")


@pytest.mark.parametrize(
    ("payload_type", "record_type"),
    [
        (OrbbecEgoFrameMetadata, OrbbecEgoFrameMetadataRecord),
        (OrbbecEgoImuBatch, OrbbecEgoImuBatchRecord),
        (OrbbecEgoCalibration, OrbbecEgoCalibrationRecord),
        (OrbbecEgoDeviceState, OrbbecEgoDeviceStateRecord),
    ],
)
def test_every_record_maps_absence_and_retains_immutable_payload(
    payload_type, record_type
):
    timestamp = DeviceDataTimestamp(100, 90, 80)
    assert record_type(None, timestamp).data is None
    payload = (
        payload_type("ego", 3, OrbbecEgoSdkReport(0, 0, 0, 0, 0))
        if payload_type is OrbbecEgoDeviceState
        else payload_type(capture_epoch=3)
    )
    record = record_type(payload, timestamp)
    payload = record.data
    del record
    gc.collect()
    assert payload.capture_epoch == 3
    assert not hasattr(payload, "data")
    with pytest.raises(AttributeError):
        payload.capture_epoch = 4


@pytest.mark.parametrize(
    "payload,tag,field,value,absent",
    [
        (
            OrbbecEgoSdkReport(7, 2, 0, 0, 123),
            OrbbecEgoDiagnosticEvent.SdkReport,
            "error_flags",
            0,
            "imu_temperature_c",
        ),
        (
            OrbbecEgoCaptureSummary(
                OrbbecEgoCaptureHealth.Healthy, "", 4096, 1, 0, 0, True
            ),
            OrbbecEgoDiagnosticEvent.CaptureSummary,
            "dropped_events",
            0,
            "work_mode",
        ),
        (
            OrbbecEgoRecoveryEvent(
                OrbbecEgoRecoveryStage.Recovered, "stream resumed", 4
            ),
            OrbbecEgoDiagnosticEvent.RecoveryEvent,
            "stage",
            OrbbecEgoRecoveryStage.Recovered,
            "capture_health",
        ),
        (
            OrbbecEgoDeviceSnapshot(0.0, []),
            OrbbecEgoDiagnosticEvent.DeviceSnapshot,
            "imu_temperature_c",
            0.0,
            "storage_free_bytes",
        ),
    ],
)
def test_typed_events_own_only_their_fields(payload, tag, field, value, absent):
    state = OrbbecEgoDeviceState("ego", 3, payload)
    assert not hasattr(state, "diagnostic_version")
    assert state.event_type == tag
    assert getattr(state.event, field) == value
    assert not hasattr(state.event, absent)
    assert not hasattr(state, "valid_fields")
    with pytest.raises(AttributeError):
        setattr(state.event, field, value)


def test_snapshot_optional_temperature_and_retained_union_view():
    snapshot = OrbbecEgoDeviceSnapshot(
        None, [OrbbecEgoPropertyReading(OrbbecEgoPropertyId.ColorBitrate, 0)]
    )
    state = OrbbecEgoDeviceState("ego", 2, snapshot)
    record = OrbbecEgoDeviceStateRecord(state, DeviceDataTimestamp(110, 100, 0))
    assert record.timestamp.sample_time_local_common_clock == 100
    event = record.data.event
    del record, state, snapshot
    gc.collect()
    assert event.imu_temperature_c is None
    property_value = event.readings[0]
    del event
    assert property_value.property_id == OrbbecEgoPropertyId.ColorBitrate
    assert property_value.value == 0
    with pytest.raises(AttributeError):
        property_value.value = 1
    assert OrbbecEgoDeviceSnapshot(0.0, []).imu_temperature_c == 0.0
    assert OrbbecEgoSdkReport(1, 0, 0, 17, 0).error_flags == 17
    assert OrbbecEgoSdkReport(2, 0, 0, 0, 0).error_flags == 0


@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), -float("inf")])
def test_snapshot_rejects_nonfinite_temperature(temperature):
    with pytest.raises(ValueError):
        OrbbecEgoDeviceSnapshot(temperature, [])


def test_event_constructor_requires_its_observations():
    for cls in (
        OrbbecEgoSdkReport,
        OrbbecEgoCaptureSummary,
        OrbbecEgoRecoveryEvent,
        OrbbecEgoDeviceSnapshot,
    ):
        with pytest.raises(TypeError):
            cls()
    with pytest.raises(TypeError):
        OrbbecEgoDeviceState("ego", 0, None)
    with pytest.raises(TypeError):
        OrbbecEgoDeviceState("ego", 0, OrbbecEgoCalibration())
    with pytest.raises(ValueError):
        OrbbecEgoDeviceState("", 0, OrbbecEgoSdkReport(0, 0, 0, 0, 0))
