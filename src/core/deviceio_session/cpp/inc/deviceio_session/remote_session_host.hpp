// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "deviceio_session.hpp"

#include <remote_link/link.hpp>
#include <remote_link/transport.hpp>
#include <tcp/tcp_socket.hpp>

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace core
{

class RobotStateStore;
class TrackerSampleStreamWriter;

/*!
 * @brief Merges an unsent SAMPLES payload with a newer one: the newer prefix, and per MCAP channel the newest record.
 *
 * SAMPLES payloads are deltas, so a channel only `older` wrote keeps its record. Throws on a malformed payload.
 */
std::vector<uint8_t> merge_samples_payloads(const std::vector<uint8_t>& older, std::vector<uint8_t> newer);

/*!
 * @brief The server end of a remote session: owns the Link, the sample stream writer and the DeviceIOSession.
 *
 * tick() records one DeviceIOSession update and sends it as one SAMPLES link message; one the link could not send
 * yet is merged into the next one. Robot-state link messages from the robot go into an attached RobotStateStore and
 * are dropped without one. Call start_session(), tick(), stop_session() and close() from one thread; the other
 * methods are thread-safe.
 */
class RemoteSessionHost
{
public:
    //! Takes over an accepted connection and starts the Link, which answers PINGs and sends heartbeats. A WebSocket
    //! upgrade runs on the link's receive thread.
    static std::unique_ptr<RemoteSessionHost> adopt(TcpSocket socket, bool websocket, LinkOptions link_options = {});
    //! The same over a connected transport; send_pings and name of `link_options` are set here.
    static std::unique_ptr<RemoteSessionHost> adopt(std::unique_ptr<ITransport> transport, LinkOptions link_options = {});

    ~RemoteSessionHost();
    RemoteSessionHost(const RemoteSessionHost&) = delete;
    RemoteSessionHost& operator=(const RemoteSessionHost&) = delete;

    //! The robot's HELLO JSON, or nullopt after `timeout` (negative: no limit). Throws std::runtime_error once the
    //! link is lost.
    std::optional<std::string> wait_hello(std::chrono::milliseconds timeout);

    void send_hello_ack(std::string json);
    void send_status(std::string json);
    void send_ready(std::string json);
    //! Queues the session error as a reliable message.
    void send_error(std::string text);

    /*!
     * @brief Creates the DeviceIOSession, recording `tracker_names` into the stream, which keeps only `topics`
     *        (empty: every topic).
     * @throws std::logic_error when a session exists; whatever DeviceIOSession::run() throws.
     */
    void start_session(const std::vector<std::shared_ptr<ITracker>>& trackers,
                       const std::vector<std::pair<const ITracker*, std::string>>& tracker_names,
                       const OpenXRSessionHandles& handles,
                       const VendorConfig& vendor_config,
                       const std::vector<std::string>& topics);

    //! One DeviceIOSession::update(), sent as one SAMPLES link message after a SETUP for the channels it declared.
    //! A head, hand, controller, full-body or plugin-fed tracker whose output went away during the update, as it
    //! does when the headset sleeps or a plugin's data goes away, also gets a record without data, which the
    //! session does not write. Sends nothing once the link is down. Throws what update() throws.
    void tick();

    /*!
     * @brief Ends the DeviceIOSession and its stream. The link, the robot-state store and the tick numbering stay,
     *        and start_session() may be called again.
     *
     * A head, hand, controller, full-body, keyboard or plugin-fed tracker that had data gets a record without
     * data. The last SAMPLES precedes the next session's SETUP. If queuing it fails, the link closes.
     * Does nothing without a session.
     */
    void stop_session();

    /*!
     * @brief Robot-state link messages go into `store` from now on, after store->begin_session(); nullptr detaches.
     *
     * The store attached until then gets end_session() first, once per attach, here or in close(). A malformed
     * payload is dropped and logged, once per attach. Does nothing after close(). Thread-safe.
     */
    void attach_robot_state(std::shared_ptr<RobotStateStore> store);

    bool alive() const;
    //! Empty while alive.
    std::string close_reason() const;
    //! Detaches the robot-state store, ends the DeviceIOSession and closes the link. Idempotent.
    //! The link waits up to the drain deadline to send queued reliable messages. Unsent tracker samples may be dropped.
    void close();

private:
    struct State;
    struct WatchedOutput;

    RemoteSessionHost(std::unique_ptr<ITransport> transport, LinkOptions link_options);

    void handle(ReceivedLinkMessage&& message);
    void handle_robot_state(const ReceivedLinkMessage& message);
    void send_text(LinkMessageType type, const std::string& text);

    // DeviceIOSession keeps only tracker addresses. The output watches call the trackers on every tick.
    std::vector<std::shared_ptr<ITracker>> trackers_;
    // The writer outlives the session recording into it.
    std::unique_ptr<TrackerSampleStreamWriter> writer_;
    std::unique_ptr<DeviceIOSession> session_;
    std::vector<WatchedOutput> watched_;
    uint64_t next_tick_seq_ = 1;
    std::unique_ptr<State> state_;
    // Declared last, so it is closed (its threads joined) before the state its handler writes goes away.
    std::unique_ptr<Link> link_;
};

} // namespace core
