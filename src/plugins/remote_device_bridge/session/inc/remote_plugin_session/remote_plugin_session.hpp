// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "remote_address.hpp"
#include "transport.hpp"

#include <pusherio/plugin_session.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>

namespace remote_plugin_session
{

namespace detail
{
class RemotePluginSessionImpl;
}

/*!
 * @brief Plugin session that forwards every channel over an ITransport to a remote_device_bridge.
 *
 * Same contract as the OpenXR plugin session: the session owns its pull channel
 * (opened with the session, with the wrist source HELLO declared) and the owner
 * destroys all push channels before the session. Once the session is lost
 * (the link fails or goes silent, the bridge sends a fatal ERROR or something
 * the protocol does not allow, or the control queue overflows), every push
 * throws std::runtime_error naming the reason, as a push on a lost OpenXR
 * session throws; pulls and wrist queries do not throw, and channels stay safe to destroy.
 * Control frames (OPEN_*, CLOSE) are never dropped; once more bytes of them wait
 * on a stalled link than the session allows, the session ends.
 * Each push channel has a small latest-wins queue; on a stalled link the oldest
 * samples of that channel are dropped, other channels are unaffected; a sample
 * larger than the whole queue is dropped on arrival. A channel
 * the bridge refuses (ERROR on its channel id) turns into a no-op; the session
 * and its other channels continue. The pull channel exposes no trackers; wrist
 * poses are the latest bridge samples on the pull channel (no interpolation).
 * A pose is reported with tracked=false, its `valid` flag and pose kept, once the
 * session is lost, the bridge refused the pull channel, or no newer sample
 * came within a fixed time.
 */
class RemotePluginSession final : public core::IPluginSession
{
public:
    struct Stats
    {
        uint64_t sent_hand = 0;
        uint64_t sent_schema = 0;
        uint64_t wrist_rx = 0;
        uint64_t heartbeats = 0;
        uint64_t dropped_queue = 0; //!< samples evicted by the per-channel latest-wins queues, or too large for them
        uint64_t tx_bytes = 0;
        std::map<uint16_t, uint64_t> dropped_by_channel; //!< open push channels only
        std::map<uint16_t, std::string> refused_channels; //!< channel id -> the bridge's reason
    };

    //! Sends HELLO over a connected transport (see connect_transport()) and waits for HELLO_ACK; throws
    //! std::runtime_error on any failure. The wait ends early, with that error, once `stop_requested` (when given)
    //! returns true; it is polled during the wait, so a plugin's Ctrl+C is not held up by a bridge that never answers.
    RemotePluginSession(std::unique_ptr<ITransport> transport,
                        std::string app_name,
                        core::PluginSessionRequirements requirements,
                        std::function<bool()> stop_requested = {});
    ~RemotePluginSession() override;

    core::IPluginPullChannel& pull_channel() override;
    std::unique_ptr<core::ISchemaPushChannel> create_schema_push_channel(const core::SchemaPusherConfig& config) override;
    std::unique_ptr<core::IHandTrackingPushChannel> create_hand_tracking_push_channel(XrHandEXT hand) override;

    //! False once the session is lost; channel creation and pushes then throw.
    bool connected() const;
    //! Estimated bridge-to-local clock offset in ns (local ~= bridge + offset), measured from HELLO_ACK onward; after a
    //! disconnect, the last estimate.
    int64_t clock_offset_ns() const;
    //! Cumulative counters; their deltas are also logged periodically. They stop at a disconnect: samples pushed
    //! after it, or still queued when it happened, are counted nowhere.
    Stats stats() const;

private:
    std::unique_ptr<detail::RemotePluginSessionImpl> m_impl;
    std::unique_ptr<core::IPluginPullChannel> m_pull_channel;
};

//! Connects each session it builds to `remote`. The remote session exposes no trackers, so the factory throws
//! std::logic_error when handed any.
//! `stop_requested` is passed to each session's constructor.
core::PluginSessionFactory make_remote_plugin_session_factory(std::string app_name,
                                                              RemoteAddress remote,
                                                              std::function<bool()> stop_requested = {});

} // namespace remote_plugin_session
