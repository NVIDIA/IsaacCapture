// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openxr/openxr.h>
#include <remote_plugin_session/clock_offset_estimator.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace remote_device_bridge
{

//! Index-tip to wrist distance in metres: the step-test signal of the latency tools.
float index_curl_m(const XrHandJointLocationEXT* joints);

//! " | age_ms p50=.. p99=.. max=.. | rtt_ms min=.. last=.. | offset_ms=.. clock=.." for the bridge's status line;
//! "-" marks a value with no data.
std::string format_clock_stats(std::vector<int64_t> ages_ns, const remote_plugin_session::ClockOffsetEstimator& clock);

//! One pushed sample, of a hand or a schema channel; all times are bridge CLOCK_MONOTONIC ns except capture_sender_ns.
struct SampleCsvRow
{
    int64_t push_mono_ns = 0; //!< after the OpenXR push returned
    int64_t recv_mono_ns = 0; //!< frame read off the transport
    int64_t capture_sender_ns = 0;
    int64_t capture_mapped_ns = 0;
    int64_t age_ns = 0; //!< staleness check time - capture_mapped_ns
    std::string_view channel; //!< "hand_left", "hand_right" or "schema:<collection_id>"
    uint32_t seq = 0;
    std::optional<float> curl_m; //!< hand samples only (index_curl_m); an empty field for schema samples
};

/*!
 * @brief --stats-csv writer: one row per pushed sample, hand and schema channels alike.
 *
 * The bridge parent opens it once; forked clients inherit the descriptor and append each row with one write(2)
 * (O_APPEND), so rows from concurrent clients never split. The channel field is quoted as RFC 4180 says when the
 * collection id holds a comma, a double quote or a line break.
 */
class SampleCsv
{
public:
    static constexpr const char* kHeader =
        "push_mono_ns,recv_mono_ns,capture_sender_ns,capture_mapped_ns,age_ms,channel,seq,curl\n";

    //! Truncates `path`, writes the header and keeps it open for appending; throws std::runtime_error.
    explicit SampleCsv(const std::string& path);
    ~SampleCsv();

    SampleCsv(const SampleCsv&) = delete;
    SampleCsv& operator=(const SampleCsv&) = delete;

    //! False when the row was not written whole; errno says why.
    bool write(const SampleCsvRow& row) const;

private:
    int m_fd;
};

} // namespace remote_device_bridge
