#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Start Isaac Capture's Teleop Session Server on the workstation, for robot
# state: set its environment, then exec
#   python -m isaaccapture.teleop_session_server ARGUMENTS \
#       --listen tcp://HOST:PORT --robot-state-socket PATH
# The server takes robot state from a robot app that connects to it and serves
# it on the reader socket: a local socket for programs on this machine.
#   ./run_teleop_server.sh           start the server
#   ./run_teleop_server.sh --check   check the variables, print the line that
#                                    names the address and the reader socket,
#                                    and start nothing
#
# Needs in the environment:
#   AGENTIC_REMOTE_AGENT_PYTHON      the Python of the workstation environment
#   AGENTIC_REMOTE_ISAAC_CAPTURE_PY  the Isaac Capture Python package built for it
#   AGENTIC_REMOTE_TELEOP_LISTEN     the address of this machine that the robot
#                                    reaches: HOST or HOST:PORT, port 47600
#                                    when left out. It has no default: the
#                                    server takes any machine that reaches it
# Optional:
#   AGENTIC_REMOTE_ROBOT_STATE_SOCKET  the reader socket, an absolute path.
#                                      Default: robot_state.sock in
#                                      $XDG_RUNTIME_DIR/agentic_remote, else in
#                                      /tmp/agentic_remote-<uid>
#   AGENTIC_REMOTE_TELEOP_SERVER_ARGS  the server's own arguments, split at
#                                      spaces. Default, also for a value that
#                                      names no argument: --no-headset, with
#                                      which the server uses no CloudXR and no
#                                      OpenXR. A server that serves a headset
#                                      gets its arguments for that here
#
# Exit code 2 and nothing started: an argument or a variable that cannot be used.
set -euo pipefail

default_port=47600

refuse() {
  echo "run_teleop_server.sh: $1" >&2
  exit 2
}

check_only=0
if [[ $# -gt 0 ]]; then
  if [[ $# -ne 1 || "$1" != "--check" ]]; then
    refuse "unknown argument '$1' (--check); the server's own arguments go into AGENTIC_REMOTE_TELEOP_SERVER_ARGS"
  fi
  check_only=1
fi

python="${AGENTIC_REMOTE_AGENT_PYTHON:-}"
if [[ -z "${python}" || ! -x "${python}" ]]; then
  refuse "AGENTIC_REMOTE_AGENT_PYTHON must name the Python of the workstation environment (it is '${python}')"
fi
package="${AGENTIC_REMOTE_ISAAC_CAPTURE_PY:-}"
if [[ -z "${package}" || ! -d "${package}" ]]; then
  refuse "AGENTIC_REMOTE_ISAAC_CAPTURE_PY must name the folder of the Isaac Capture Python package (it is '${package}')"
fi

listen="${AGENTIC_REMOTE_TELEOP_LISTEN:-}"
if [[ -z "${listen}" ]]; then
  refuse "AGENTIC_REMOTE_TELEOP_LISTEN is not set: name the address of this machine that the robot reaches (the server takes any machine that reaches it)"
fi
if [[ ! "${listen}" =~ ^([A-Za-z0-9][A-Za-z0-9.-]*)(:([0-9]{1,5}))?$ ]]; then
  plain="an IPv4 address or a host name (letters, digits, dots, hyphens)"
  refuse "AGENTIC_REMOTE_TELEOP_LISTEN must be HOST or HOST:PORT, with ${plain} as HOST (it is '${listen}')"
fi
host="${BASH_REMATCH[1]}"
port="$((10#${BASH_REMATCH[3]:-${default_port}}))"
if ((port > 65535)); then
  refuse "AGENTIC_REMOTE_TELEOP_LISTEN names port ${port}; a port is at most 65535"
fi
listen="${host}:${port}"

socket="${AGENTIC_REMOTE_ROBOT_STATE_SOCKET:-}"
if [[ -z "${socket}" ]]; then
  if [[ -n "${XDG_RUNTIME_DIR:-}" ]]; then
    socket="${XDG_RUNTIME_DIR}/agentic_remote/robot_state.sock"
  else
    socket="/tmp/agentic_remote-$(id -u)/robot_state.sock"
  fi
fi
if [[ "${socket}" != /* ]]; then
  refuse "AGENTIC_REMOTE_ROBOT_STATE_SOCKET must be an absolute path (it is '${socket}')"
fi

read -r -a server_args <<< "${AGENTIC_REMOTE_TELEOP_SERVER_ARGS:---no-headset}"
# A value of blanks alone names no argument: it is as not set.
((${#server_args[@]})) || server_args=(--no-headset)

echo "run_teleop_server.sh: Teleop Session Server for robot state on ${listen}; reader socket ${socket}"
if ((check_only)); then
  exit 0
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${package}"

exec "${python}" -m isaaccapture.teleop_session_server "${server_args[@]}" \
  --listen "tcp://${listen}" --robot-state-socket "${socket}"
