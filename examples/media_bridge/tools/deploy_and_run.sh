#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

client= profile= checkout=IsaacTeleop build=build-media-bridge
seconds=3600 retries=5
while [[ $# -gt 0 ]]; do
    case "$1" in
        --help)
            cat <<'HELP'
Usage: deploy_and_run.sh --client USER@HOST --profile-dir DIR
       [--client-checkout IsaacTeleop] [--build-dir build-media-bridge]
       [--seconds 3600] [--restart-attempts 5]
Deploy a sender.yaml profile and its client credentials/remap files, then supervise
its sender on a prepared client. Relative checkout paths are under the client's
home. Start the camera plugin separately. Ctrl+C stops this sender; no other
camera, sender, server, or system service is stopped. No packages are installed.
HELP
            exit 0 ;;
        --client|--profile-dir|--client-checkout|--build-dir|--seconds|--restart-attempts)
            [[ $# -ge 2 ]] || { echo "Missing value for $1" >&2; exit 2; }
            case "$1" in
                --client) client=$2 ;;
                --profile-dir) profile=$2 ;;
                --client-checkout) checkout=$2 ;;
                --build-dir) build=$2 ;;
                --seconds) seconds=$2 ;;
                --restart-attempts) retries=$2 ;;
            esac
            shift 2 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$client" && "$client" != -* && "$client" =~ ^[a-zA-Z0-9_.@:-]+$ ]] || { echo "Set --client USER@HOST" >&2; exit 2; }
[[ -f "$profile/sender.yaml" ]] || { echo "Profile directory must contain sender.yaml" >&2; exit 2; }
[[ "$seconds" =~ ^[0-9]+$ && "$retries" =~ ^[0-9]+$ ]] || { echo "Durations and retry counts must be integers" >&2; exit 2; }
[[ -z "$(find "$profile" -type l -print -quit)" ]] || { echo "Profile directory must not contain symlinks" >&2; exit 2; }
[[ ! -e "$profile/server.key" && ! -e "$profile/livekit.yaml" ]] || { echo "Deploy only a client profile, never host server credentials" >&2; exit 2; }
ssh_options=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3)
staging=$(ssh "${ssh_options[@]}" "$client" 'umask 077; mkdir -p "$HOME/.cache"; mktemp -d "$HOME/.cache/media-bridge-deploy.XXXXXXXX"')
[[ "$staging" == /*/.cache/media-bridge-deploy.* && "$staging" != *$'\n'* ]] || { echo "Invalid client staging path" >&2; exit 1; }
cleanup() {
    local command
    printf -v command 'rm -rf -- %q' "$staging"
    ssh "${ssh_options[@]}" "$client" "$command" </dev/null || true
}
trap cleanup EXIT
# --protect-args prevents rsync's remote shell from reinterpreting a path.
rsync -a --timeout=30 --protect-args --chmod=D700,F600 -e 'ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=10 -o ServerAliveCountMax=3' "$profile/" "$client:$staging/"
remote_script='set -euo pipefail
checkout=$1; build=$2; export CLIENT_BUNDLE=$3
if [[ "$checkout" != /* ]]; then checkout="$HOME/$checkout"; fi
export IC_DIR
IC_DIR=$(cd "$checkout" && pwd)
if [[ "$build" != /* ]]; then build="$IC_DIR/$build"; fi
if [[ -f "$CLIENT_BUNDLE/connection.env" ]]; then source "$CLIENT_BUNDLE/connection.env"; fi
export SSL_CERT_FILE="$CLIENT_BUNDLE/ca.crt"
exec "$build/examples/media_bridge/supervisor/media_bridge_run" \
  --sender "$build/examples/media_bridge/sender/media_bridge_sender" \
  --config "$CLIENT_BUNDLE/sender.yaml" \
  --lock-file "$HOME/.cache/media-bridge-deploy.run.lock" \
  --seconds "$4" --restart-attempts "$5"'
printf -v remote_command '%q ' bash -c "$remote_script" bash "$checkout" "$build" "$staging" "$seconds" "$retries"
# A remote terminal propagates Ctrl+C and disconnect/hangup to the supervisor.
ssh -tt "${ssh_options[@]}" "$client" "$remote_command"
