// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <deviceio_base/tracker_vendor.hpp>
#include <deviceio_py_utils/session.hpp>
#include <deviceio_session/deviceio_session.hpp>
#include <deviceio_session/replay_session.hpp>
#include <openxr/openxr.h>
#include <pybind11/stl.h>
// Defined where deviceio_session has the remote session classes: where the remote link is built, on Linux.
#if defined(DEVICEIO_SESSION_HAVE_REMOTE_LINK)
#    include <deviceio_session/remote_session_client.hpp>
#    include <remote_link/reject.hpp>
#    include <remote_link/tcp_transport.hpp>
#    include <robot_state_publisher/robot_state_publisher.hpp>
#    include <robot_state_store/robot_state_store.hpp>
#endif

#include <chrono>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

#if defined(DEVICEIO_SESSION_HAVE_REMOTE_LINK)
namespace
{

//! The series of RemoteSession.set_robot_state(): objects with the attributes of
//! isaaccapture.robot_state.records.SeriesDeclaration.
std::vector<core::RobotSeriesDeclaration> robot_series_from(const py::iterable& series)
{
    std::vector<core::RobotSeriesDeclaration> declarations;
    for (const py::handle entry : series)
    {
        core::RobotSeriesDeclaration declaration;
        declaration.name = entry.attr("name").cast<std::string>();
        declaration.shape = entry.attr("shape").cast<std::string>();
        declaration.schema_name = entry.attr("schema_name").cast<std::string>();
        declaration.schema_encoding = entry.attr("schema_encoding").cast<std::string>();
        const std::string schema_data = entry.attr("schema_data").cast<py::bytes>();
        declaration.schema_data.assign(schema_data.begin(), schema_data.end());
        declaration.message_encoding = entry.attr("message_encoding").cast<std::string>();
        declaration.stale_after_ns = entry.attr("stale_after_ns").cast<int64_t>();
        declaration.in_order = entry.attr("in_order").cast<bool>();
        declaration.rate_hz = entry.attr("rate_hz").cast<double>();
        declarations.push_back(std::move(declaration));
    }
    return declarations;
}

} // namespace
#endif

PYBIND11_MODULE(_deviceio_session, m)
{
    m.doc() = "Isaac Teleop DeviceIO - Session management";

    py::module_::import("isaaccapture.deviceio_trackers._deviceio_trackers");
#if defined(DEVICEIO_SESSION_HAVE_REMOTE_LINK)
    // RemoteSessionHost.attach_robot_state() takes its RobotStateStore.
    py::module_::import("isaaccapture.robot_state._robot_state");

    py::register_local_exception_translator(
        [](std::exception_ptr p)
        {
            try
            {
                if (p)
                {
                    std::rethrow_exception(p);
                }
            }
            catch (const core::RemoteConnectTimeoutError& e)
            {
                py::set_error(PyExc_TimeoutError, e.what());
            }
        });
    auto& peer_closed =
        py::register_local_exception<core::PeerClosedError>(m, "RemotePeerClosedError", PyExc_RuntimeError);
    peer_closed.attr("__doc__") =
        "RuntimeError raised when the Teleop Session Server closed or reset the connection before sending any message "
        "or part of one, e.g. one that crashed or was killed before it took the connection up. The RemoteSession is "
        "then unconnected, and start() may connect again.";
#endif

    // ---- McapRecordingConfig (live recording) ----
    py::class_<core::McapRecordingConfig>(m, "McapRecordingConfig",
                                          "Configuration for MCAP recording. "
                                          "Pass to DeviceIOSession.run() to enable recording, "
                                          "or omit / pass None to disable.")
        .def(py::init(
                 [](const std::string& filename,
                    const std::vector<std::pair<std::shared_ptr<core::ITracker>, std::string>>& tracker_names)
                 {
                     core::McapRecordingConfig config;
                     config.filename = filename;
                     for (const auto& [tracker, name] : tracker_names)
                     {
                         config.tracker_names.emplace_back(tracker.get(), name);
                     }
                     return config;
                 }),
             py::arg("filename"),
             py::arg("tracker_names") = std::vector<std::pair<std::shared_ptr<core::ITracker>, std::string>>{})
        .def_readwrite("filename", &core::McapRecordingConfig::filename)
        .def(
            "get_tracker_names",
            [](const core::McapRecordingConfig& c)
            {
                py::list result;
                for (const auto& [tracker, name] : c.tracker_names)
                {
                    result.append(py::make_tuple(py::cast(tracker), name));
                }
                return result;
            },
            "Return the list of (tracker, channel_name) pairs.");

    // ---- McapReplayConfig (replay) ----
    py::class_<core::McapReplayConfig>(m, "McapReplayConfig",
                                       "Configuration for MCAP replay sessions. "
                                       "Pass to ReplaySession.run() to create a replay session.")
        .def(py::init(
                 [](const std::string& filename,
                    const std::vector<std::pair<std::shared_ptr<core::ITracker>, std::string>>& tracker_names)
                 {
                     core::McapReplayConfig config;
                     config.filename = filename;
                     for (const auto& [tracker, name] : tracker_names)
                     {
                         config.tracker_names.emplace_back(tracker.get(), name);
                     }
                     return config;
                 }),
             py::arg("filename"),
             py::arg("tracker_names") = std::vector<std::pair<std::shared_ptr<core::ITracker>, std::string>>{})
        .def_readwrite("filename", &core::McapReplayConfig::filename)
        .def(
            "get_tracker_names",
            [](const core::McapReplayConfig& c)
            {
                py::list result;
                for (const auto& [tracker, name] : c.tracker_names)
                {
                    result.append(py::make_tuple(py::cast(tracker), name));
                }
                return result;
            },
            "Return the list of (tracker, channel_name) pairs.");

    // ---- TrackerVendor / VendorConfig (live vendor selection) ----
    py::class_<core::TrackerVendor>(m, "TrackerVendor",
                                    "Per-tracker vendor selection: a string id (e.g. \"body.pico-xr\") plus "
                                    "free-form vendor params. Pass inside VendorConfig to DeviceIOSession.run().")
        .def(py::init(
                 [](std::string id, std::map<std::string, std::string> params)
                 {
                     core::TrackerVendor vendor;
                     vendor.id = std::move(id);
                     vendor.params = std::move(params);
                     return vendor;
                 }),
             py::arg("id"), py::arg("params") = std::map<std::string, std::string>{})
        .def_readwrite("id", &core::TrackerVendor::id)
        .def_readwrite("params", &core::TrackerVendor::params);

    py::class_<core::VendorConfig>(m, "VendorConfig",
                                   "Per-session vendor selection for vendored trackers (live sessions only). "
                                   "Trackers not listed use their default vendor id.")
        .def(py::init(
                 [](const std::vector<std::pair<std::shared_ptr<core::ITracker>, core::TrackerVendor>>& tracker_vendors)
                 {
                     core::VendorConfig config;
                     for (const auto& [tracker, vendor] : tracker_vendors)
                     {
                         config.tracker_vendors.emplace_back(tracker.get(), vendor);
                     }
                     return config;
                 }),
             py::arg("tracker_vendors") = std::vector<std::pair<std::shared_ptr<core::ITracker>, core::TrackerVendor>>{})
        .def(
            "get_tracker_vendors",
            [](const core::VendorConfig& c)
            {
                py::list result;
                for (const auto& [tracker, vendor] : c.tracker_vendors)
                {
                    result.append(py::make_tuple(py::cast(tracker), vendor));
                }
                return result;
            },
            "Return the list of (tracker, TrackerVendor) pairs.");

    // ---- DeviceIOSession (live) ----
    py::class_<core::PyDeviceIOSession, core::ITrackerSession, std::unique_ptr<core::PyDeviceIOSession>>(
        m, "DeviceIOSession")
        .def("update", &core::PyDeviceIOSession::update, "Update session and all trackers")
        .def("close", &core::PyDeviceIOSession::close,
             "Release the native session immediately (usually automatic via context manager)")
        .def("__enter__", &core::PyDeviceIOSession::enter)
        .def("__exit__", &core::PyDeviceIOSession::exit)
        .def_static("get_required_extensions", &core::DeviceIOSession::get_required_extensions, py::arg("trackers"),
                    py::arg("vendor_config") = core::VendorConfig{},
                    "Aggregate OpenXR extensions required for a live session with these tracker types "
                    "(not a per-tracker instance method). Pass a VendorConfig to resolve vendored trackers.")
        .def_static(
            "run",
            [](const std::vector<std::shared_ptr<core::ITracker>>& trackers, const core::OpenXRSessionHandles& handles,
               std::optional<core::McapRecordingConfig> recording_config, core::VendorConfig vendor_config)
            {
                if (handles.instance == XR_NULL_HANDLE || handles.session == XR_NULL_HANDLE ||
                    handles.space == XR_NULL_HANDLE || handles.xrGetInstanceProcAddr == nullptr)
                {
                    throw std::runtime_error(
                        "DeviceIOSession.run: invalid OpenXRSessionHandles (instance, session, space must be non-null "
                        "handles and xrGetInstanceProcAddr must be set)");
                }
                auto session =
                    core::DeviceIOSession::run(trackers, handles, std::move(recording_config), std::move(vendor_config));
                return std::make_unique<core::PyDeviceIOSession>(std::move(session));
            },
            py::arg("trackers"), py::arg("handles"), py::arg("recording_config") = py::none(),
            py::arg("vendor_config") = core::VendorConfig{},
            "Create and initialize a session with trackers. "
            "Pass a McapRecordingConfig to enable MCAP recording, and a VendorConfig to select "
            "vendors for any vendored trackers.");

    // ---- ReplaySession ----
    py::class_<core::PyReplaySession, core::ITrackerSession, std::unique_ptr<core::PyReplaySession>>(m, "ReplaySession")
        .def("update", &core::PyReplaySession::update, "Advance replay by one frame")
        .def("close", &core::PyReplaySession::close,
             "Release the native session immediately (usually automatic via context manager)")
        .def("__enter__", &core::PyReplaySession::enter)
        .def("__exit__", &core::PyReplaySession::exit)
        .def_static(
            "run",
            [](const core::McapReplayConfig& config)
            {
                auto session = core::ReplaySession::run(config);
                return std::make_unique<core::PyReplaySession>(std::move(session));
            },
            py::arg("config"),
            "Create a replay session that reads recorded data from an MCAP file. "
            "The McapReplayConfig.tracker_names maps tracker objects to their MCAP channel base names.");

#if defined(DEVICEIO_SESSION_HAVE_REMOTE_LINK)
    // ---- Remote sessions ----
    // Only the blocking calls release the GIL; the C++ threads behind them never take it. The waits run Python's
    // signal handlers every 100 ms, and start() after each TCP connect attempt, so Ctrl-C interrupts them.
    py::class_<core::PyRemoteSession, core::ITrackerSession, std::unique_ptr<core::PyRemoteSession>>(
        m, "RemoteSession",
        "Robot end of a remote session: reads tracker data that a Teleop Session Server records. "
        "create() opens it without any network I/O; connect(), or start() and wait_hello_ack(), then joins a "
        "server. The waits raise KeyboardInterrupt on Ctrl-C within about 100 ms, a TCP connect within 2 s.")
        .def_static("create", &core::PyRemoteSession::create, py::arg("trackers"),
                    py::arg("max_tick_age_ns") = int64_t{ 250'000'000 },
                    "Create a session for (tracker, name) pairs; the server must record each tracker under the "
                    "same name. update() publishes no data if the estimated age of the newest tick or the time "
                    "since its receipt exceeds max_tick_age_ns.")
        .def("subscribed_topics", &core::PyRemoteSession::subscribed_topics,
             "The record topics the trackers read, sorted; the server records only these.")
        .def("connect", &core::PyRemoteSession::connect, py::arg("endpoint"), py::arg("hello"), py::arg("timeout_ms"),
             "start(), then wait_hello_ack(): connect to endpoint, send the HELLO JSON and wait for HELLO_ACK, all "
             "within timeout_ms (negative: no limit). Raises TimeoutError without HELLO_ACK in time, RuntimeError "
             "(incl. RemotePeerClosedError) as start() and wait_hello_ack() do. A failed connect closes only its "
             "own connection. Ctrl-C takes effect as in start() and wait_hello_ack(). Releases the GIL.")
        .def("start", &core::PyRemoteSession::start, py::arg("endpoint"), py::arg("hello"), py::arg("connect_timeout_ms"),
             "Connect to endpoint ('host:port', 'tcp://host:port' or 'ws://host:port[/path]') and queue the HELLO "
             "JSON without waiting for the answer; over ws:// it is sent once wait_hello_ack() or wait_ready() "
             "completed the WebSocket upgrade. connect_timeout_ms bounds the TCP connect, not the host name "
             "lookup (negative: no limit); it runs in attempts of at most 2 s, after each of which Ctrl-C raises "
             "KeyboardInterrupt. Raises RuntimeError when connecting fails; its text starts with 'cannot connect "
             "to ' when nothing accepted the connection, it is a RemotePeerClosedError when the ws:// upgrade "
             "request could not be sent, and in both cases start() may be called again. Releases the GIL.")
        .def("wait_hello_ack", &core::PyRemoteSession::wait_hello_ack, py::arg("timeout_ms"),
             "True once the server answered HELLO, False after timeout_ms (negative: no limit); a ws:// endpoint "
             "completes its WebSocket upgrade here first. Until the server's first message the connection is not "
             "timed out. Raises RuntimeError with the server's ERROR text, a failed upgrade ('WebSocket upgrade "
             "to ...') or the lost connection; RemotePeerClosedError when the server closed or reset the "
             "connection before sending any message or part of one. This drops that connection so start() can "
             "connect again. Releases the GIL.")
        .def("wait_ready", &core::PyRemoteSession::wait_ready, py::arg("timeout_ms"),
             "True once the server reported READY, False after timeout_ms (negative: no limit); a ws:// endpoint "
             "completes its WebSocket upgrade here first, as in wait_hello_ack(), RemotePeerClosedError included. "
             "Raises RuntimeError once the session failed. Releases the GIL.")
        .def("latest_status", &core::PyRemoteSession::latest_status,
             "The newest STATUS or READY JSON from the server, or None.")
        .def("hello_ack", &core::PyRemoteSession::hello_ack, "The server's HELLO_ACK JSON ('' before connect()).")
        .def(
            "set_robot_state",
            [](core::PyRemoteSession& self, const py::iterable& series)
            { self.set_robot_state(robot_series_from(series)); },
            py::arg("series"),
            "The data series this session may send as robot state: objects with the attributes of "
            "isaaccapture.robot_state.records.SeriesDeclaration. Kept for every connection start() makes. Raises "
            "ValueError for a series that cannot be declared, RuntimeError on a closed session or while "
            "robot state is active.")
        .def("start_robot_state", &core::PyRemoteSession::start_robot_state,
             "Send ROBOT_STATE_SETUP for the declared series. Call it once the HELLO_ACK agreed robot state; a "
             "server that did not agree is sent no robot-state link message. Idempotent. Raises RuntimeError when "
             "not connected or ValueError if the setup exceeds the link's payload limit. If the link refuses "
             "the setup, robot state stays inactive and the series stay declared.")
        .def_property_readonly("robot_state_active", &core::PyRemoteSession::robot_state_active,
                               "True from a successful start_robot_state() until close(), even after link failure.")
        .def("publish_robot_record", &core::PyRemoteSession::publish_robot_record, py::arg("series"), py::arg("data"),
             py::arg("sample_time_ns"),
             "Send one record (bytes) of a declared series at once; sample_time_ns is the time of the reading on "
             "this machine's monotonic clock. True if the local link accepted the record for sending. False if "
             "robot state is inactive or the link refused the record. Raises ValueError for an undeclared series "
             "or a record above 1 MiB.")
        .def("update", &core::PyRemoteSession::update,
             "Publish the newest received samples to every tracker. Never waits for data. Raises RuntimeError "
             "with the server's ERROR text, once the link is lost, or while a ws:// connection waits for "
             "wait_hello_ack() or wait_ready() to complete its upgrade. A RemotePeerClosedError drops the "
             "unanswered connection so start() can connect again.")
        .def_property_readonly(
            "is_fresh", &core::PyRemoteSession::is_fresh, "Whether the last update() published fresh samples.")
        .def_property_readonly("tick_age_ns", &core::PyRemoteSession::tick_age_ns,
                               "Estimated tick age at the last update(), or None if it published no samples. "
                               "Clock estimation error can make this value negative.")
        .def("close", &core::PyRemoteSession::close,
             "Disconnect and release the native session (usually automatic via context manager). Releases the GIL.")
        .def("__enter__", &core::PyRemoteSession::enter)
        .def("__exit__", &core::PyRemoteSession::exit);

    // Before the classes whose signatures name it.
    py::class_<core::PyRemoteConnection, std::unique_ptr<core::PyRemoteConnection>>(
        m, "RemoteConnection",
        "An accepted connection, held until RemoteSessionHost.adopt() takes it over or "
        "RemoteSessionListener.reject() refuses it. Dropping it closes the connection.")
        .def_property_readonly(
            "peer", &core::PyRemoteConnection::peer, "Numeric host:port of the peer, an IPv6 host in brackets.")
        .def_property_readonly("open", &core::PyRemoteConnection::open, "False once it was taken or closed.")
        .def("close", &core::PyRemoteConnection::close, "Close the connection unless it was taken. Idempotent.");

    py::class_<core::PyRemoteSessionHost, std::unique_ptr<core::PyRemoteSessionHost>>(
        m, "RemoteSessionHost",
        "Server end of a remote session: records a DeviceIOSession and streams it to one robot app. "
        "Call start_session(), tick(), stop_session() and close() from one thread at a time.")
        .def_static("adopt", &core::PyRemoteSessionHost::adopt, py::arg("connection"), py::arg("websocket"),
                    "Take over an accepted RemoteConnection and start the link.")
        .def("wait_hello", &core::PyRemoteSessionHost::wait_hello, py::arg("timeout_ms"),
             "The robot's HELLO JSON, or None after timeout_ms (negative: no limit). Raises RuntimeError once "
             "the link is lost. Releases the GIL.")
        .def("send_hello_ack", &core::PyRemoteSessionHost::send_hello_ack, py::arg("json"))
        .def("send_status", &core::PyRemoteSessionHost::send_status, py::arg("json"))
        .def("send_ready", &core::PyRemoteSessionHost::send_ready, py::arg("json"))
        .def("send_error", &core::PyRemoteSessionHost::send_error, py::arg("text"),
             "Queue the session error as a reliable message.")
        .def("attach_robot_state", &core::PyRemoteSessionHost::attach_robot_state, py::arg("store").none(true),
             "Robot-state link messages from the robot app go into `store` (an "
             "isaaccapture.robot_state.RobotStateStore) from now on, after its begin_session(); None detaches. "
             "close() and a detach call end_session() on the attached store, once per attach. Does nothing after "
             "close().")
        .def(
            "start_session",
            [](core::PyRemoteSessionHost& self, const core::PyRemoteSession::TrackerNames& trackers,
               const core::OpenXRSessionHandles& handles, const core::VendorConfig& vendor_config,
               const std::vector<std::string>& topics)
            {
                if (handles.instance == XR_NULL_HANDLE || handles.session == XR_NULL_HANDLE ||
                    handles.space == XR_NULL_HANDLE || handles.xrGetInstanceProcAddr == nullptr)
                {
                    throw std::runtime_error(
                        "RemoteSessionHost.start_session: invalid OpenXRSessionHandles (instance, session, space "
                        "must be non-null handles and xrGetInstanceProcAddr must be set)");
                }
                self.start_session(trackers, handles, vendor_config, topics);
            },
            py::arg("trackers"), py::arg("handles"), py::arg("vendor_config"), py::arg("topics"),
            "Create the DeviceIOSession, recording each (tracker, name) pair; only `topics` are sent "
            "(empty: all). Releases the GIL.")
        .def("tick", &core::PyRemoteSessionHost::tick,
             "Update the DeviceIOSession once and send the result as one SAMPLES link message. Releases the GIL.")
        .def("stop_session", &core::PyRemoteSessionHost::stop_session,
             "End the DeviceIOSession and keep the connection. A head, hand, controller, full-body, keyboard or "
             "plugin-fed tracker that had data is reported without data before the next session's setup. "
             "If queuing that update fails, the link closes. Releases the GIL.")
        .def_property_readonly("alive", &core::PyRemoteSessionHost::alive, "False once the link is down.")
        .def_property_readonly(
            "close_reason", &core::PyRemoteSessionHost::close_reason, "Why the link went down ('' while alive).")
        .def("close", &core::PyRemoteSessionHost::close,
             "End the DeviceIOSession and close the connection. The link waits up to the drain deadline to send "
             "queued reliable messages. Unsent tracker samples may be dropped. Idempotent. Releases the GIL.")
        .def("__enter__", &core::PyRemoteSessionHost::enter)
        .def("__exit__", &core::PyRemoteSessionHost::exit);

    py::class_<core::PyRemoteListener, std::unique_ptr<core::PyRemoteListener>>(
        m, "RemoteSessionListener", "Listening TCP socket for Teleop Session Server connections.")
        .def(py::init<const std::string&, int>(), py::arg("host"), py::arg("port"),
             "Bind and listen; port 0 picks a free port.")
        .def_property_readonly("port", &core::PyRemoteListener::port, "The bound port.")
        .def("accept", &core::PyRemoteListener::accept, py::arg("timeout_ms"),
             "The next connection as a RemoteConnection, or None after timeout_ms (negative: no limit). Raises "
             "RuntimeError once closed. Releases the GIL.")
        .def("close", &core::PyRemoteListener::close,
             "Stop listening: connections not accepted yet are reset and new ones refused. Idempotent; call it "
             "from the thread that accepts.")
        .def_static(
            "reject",
            [](core::PyRemoteConnection& connection, bool websocket, const std::string& message)
            {
                core::TcpSocket socket = connection.take();
                py::gil_scoped_release release;
                core::reject_remote_connection(std::move(socket), websocket, message);
            },
            py::arg("connection"), py::arg("websocket"), py::arg("message"),
            "Refuse an accepted connection with an ERROR carrying `message`, then close it (blocks up to about "
            "3 s while the peer sends promptly). Releases the GIL.");
#endif // DEVICEIO_SESSION_HAVE_REMOTE_LINK
}
