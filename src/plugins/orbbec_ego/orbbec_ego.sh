#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build and inspect the EGO camera plugin. Use install.sh to download the
# pinned SDK and prepare system dependencies and host udev rules.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
DEFAULT_PRESET="py3.11"

die() {
    echo "orbbec_ego.sh: $*" >&2
    exit 1
}

warn() {
    echo "orbbec_ego.sh: warning: $*" >&2
}

usage() {
    cat <<'EOF'
Usage:
  src/plugins/orbbec_ego/orbbec_ego.sh doctor [--sdk-root PATH] [--preset py3.11]
  src/plugins/orbbec_ego/orbbec_ego.sh build --sdk-root PATH [--preview] [--preset py3.11] [--jobs N] [--clean] [--install-prefix PATH]
  src/plugins/orbbec_ego/orbbec_ego.sh capabilities [--preset py3.11] [--plugin PATH] [--device-uid UID]

Examples:
  ./src/plugins/orbbec_ego/orbbec_ego.sh doctor --sdk-root /opt/OrbbecSDK
  ./src/plugins/orbbec_ego/orbbec_ego.sh build --sdk-root /opt/OrbbecSDK --jobs 8
  ./src/plugins/orbbec_ego/orbbec_ego.sh build --sdk-root /opt/OrbbecSDK --preview --jobs 8
  ./src/plugins/orbbec_ego/orbbec_ego.sh capabilities
The plugin validates the exact requested stream combination against the SDK;
unsupported combinations fail instead of falling back to another profile.
Encoded profiles above 30 FPS are currently rejected after SDK resolution
until sustained recording and strict-decode certification passes.
EOF
}

preset_python_version() {
    case "$1" in
        py3.11) echo "3.11" ;;
        py3.12) echo "3.12" ;;
        py3.13) echo "3.13" ;;
        *) die "Unknown preset '$1'. Expected py3.11, py3.12, or py3.13." ;;
    esac
}

build_dir_for_preset() {
    local version
    version="$(preset_python_version "$1")"
    echo "$SOURCE_ROOT/build-orbbec-ego-py$version"
}

validate_sdk_root() {
    local sdk_root="$1"
    [[ -n "$sdk_root" ]] || die "--sdk-root PATH (or ORBBEC_SDK_ROOT) is required."
    [[ -f "$sdk_root/include/libobsensor/ObSensor.hpp" ]] || die "Invalid SDK root '$sdk_root': missing include/libobsensor/ObSensor.hpp"
    [[ -f "$sdk_root/lib/OrbbecSDKConfig.cmake" ]] || die "Invalid SDK root '$sdk_root': missing lib/OrbbecSDKConfig.cmake"
    [[ -f "$sdk_root/lib/libOrbbecSDK.so.2" ]] || die "Invalid SDK root '$sdk_root': missing lib/libOrbbecSDK.so.2"
    [[ -d "$sdk_root/lib/extensions" ]] || die "Invalid SDK root '$sdk_root': missing lib/extensions"
    command -v c++ >/dev/null 2>&1 || die "Missing C++ compiler. Install build-essential."
    if ! c++ -std=c++17 -fsyntax-only -I "$sdk_root/include" "$SCRIPT_DIR/tools/sdk_check.cpp"; then
        die "SDK lacks the required EGO APIs. See the SDK setup in $SCRIPT_DIR/README.md."
    fi
}

resolve_plugin() {
    local preset="$1"
    local requested="${2:-}"
    local candidate
    if [[ -n "$requested" ]]; then
        candidate="$requested"
    elif [[ -n "${ORBBEC_EGO_PLUGIN:-}" ]]; then
        candidate="$ORBBEC_EGO_PLUGIN"
    elif [[ -x "$SCRIPT_DIR/orbbec_ego_camera_plugin" ]]; then
        candidate="$SCRIPT_DIR/orbbec_ego_camera_plugin"
    else
        candidate="$(build_dir_for_preset "$preset")/src/plugins/orbbec_ego_camera/orbbec_ego_camera_plugin"
    fi
    [[ -x "$candidate" ]] || die "Plugin is not executable: $candidate. Run 'build' first or pass --plugin PATH."
    echo "$candidate"
}

require_command() {
    local command_name="$1"
    local remediation="$2"
    if ! command -v "$command_name" >/dev/null 2>&1; then
        warn "Missing command '$command_name'. $remediation"
        return 1
    fi
}

command_doctor() {
    local sdk_root="${ORBBEC_SDK_ROOT:-}"
    local preset="$DEFAULT_PRESET"
    local arg
    while (( $# )); do
        arg="$1"
        case "$arg" in
            --sdk-root) sdk_root="${2:-}"; shift 2 ;;
            --preset) preset="${2:-}"; shift 2 ;;
            --help|-h) usage; return 0 ;;
            *) die "Unknown doctor option: $arg" ;;
        esac
    done
    preset_python_version "$preset" >/dev/null

    local failed=0
    echo "== EGO environment diagnosis =="
    echo "Architecture: $(uname -m)"
    if [[ "$(uname -m)" != "x86_64" ]]; then
        warn "The validated host architecture is x86_64."
    fi
    if [[ -r /etc/os-release ]]; then
        local pretty_name
        pretty_name="$(
            . /etc/os-release
            printf '%s' "${PRETTY_NAME:-unknown}"
        )"
        printf 'OS: %s\n' "$pretty_name"
    fi
    require_command python3 "Install it with: sudo apt update && sudo apt install -y python3" || failed=1
    local source_checkout=0
    [[ -f "$SOURCE_ROOT/CMakeLists.txt" ]] && source_checkout=1
    if (( source_checkout )); then
        require_command cmake "Install CMake before configuring Isaac Capture." || failed=1
        require_command c++ "Install it with: sudo apt update && sudo apt install -y build-essential" || failed=1
        require_command uv "Install uv before configuring Isaac Teleop." || failed=1
        if [[ -z "$sdk_root" ]]; then
            warn "No SDK root supplied. Source builds require --sdk-root PATH or ORBBEC_SDK_ROOT."
            failed=1
        fi
    fi

    if [[ -n "$sdk_root" ]]; then
        if validate_sdk_root "$sdk_root"; then
            echo "OrbbecSDK: $sdk_root"
            if [[ -x "$sdk_root/shared/install_udev_rules.sh" ]]; then
                echo "udev rules installer: sudo $sdk_root/shared/install_udev_rules.sh"
            else
                warn "Could not find this SDK release's shared/install_udev_rules.sh. Consult its package documentation."
            fi
        fi
    fi

    local plugin=""
    if plugin="$(resolve_plugin "$preset" "" 2>/dev/null)"; then
        echo "Plugin: $plugin"
    else
        if (( source_checkout )); then
            warn "Plugin is not built yet. Run: $SCRIPT_DIR/orbbec_ego.sh build --sdk-root PATH"
        else
            warn "Plugin is unavailable. Install a complete prebuilt package."
            failed=1
        fi
    fi

    if (( !source_checkout )); then
        local package_file
        for package_file in "$SCRIPT_DIR/libOrbbecSDK.so.2" "$SCRIPT_DIR/OrbbecSDKConfig.xml" \
                "$SCRIPT_DIR/extensions"; do
            if [[ ! -e "$package_file" ]]; then
                warn "Prebuilt package is incomplete: missing $package_file"
                failed=1
            fi
        done
        if [[ -n "$plugin" ]] && ! "$plugin" --help >/dev/null 2>&1; then
            warn "Plugin cannot start. Check the packaged SDK libraries and host runtime dependencies."
            failed=1
        fi
    fi

    if command -v lsusb >/dev/null 2>&1; then
        local usb_line bus device node
        usb_line="$(lsusb -d 2bc5:1201 2>/dev/null || true)"
        if [[ -z "$usb_line" ]]; then
            warn "No EGO USB device (2bc5:1201) found. Connect the camera before capabilities or record."
        else
            echo "Detected EGO USB device(s) (2bc5:1201):"
            echo "$usb_line"
            while IFS= read -r usb_line; do
                bus="$(awk '{print $2}' <<< "$usb_line")"
                device="$(awk '{gsub(/:/, "", $4); print $4}' <<< "$usb_line")"
                node="/dev/bus/usb/$bus/$device"
                if [[ -r "$node" && -w "$node" ]]; then
                    echo "USB access: OK ($node)"
                else
                    warn "USB access is unavailable for $node. Install this SDK's udev rules, reconnect the camera, then run doctor again."
                fi
            done <<< "$usb_line"
        fi
    else
        warn "lsusb is unavailable; install usbutils to check camera discovery."
    fi

    if (( failed )); then
        return 1
    fi
    echo "Doctor completed. Connect the camera and run capabilities before recording."
}

command_build() {
    local sdk_root="${ORBBEC_SDK_ROOT:-}"
    local preset="$DEFAULT_PRESET"
    local jobs=""
    local clean=0
    local preview=0
    local install_prefix=""
    local -a cmake_args=()
    while (( $# )); do
        case "$1" in
            --sdk-root) sdk_root="${2:-}"; shift 2 ;;
            --preset) preset="${2:-}"; shift 2 ;;
            --jobs) jobs="${2:-}"; shift 2 ;;
            --clean) clean=1; shift ;;
            --preview) preview=1; shift ;;
            --install-prefix) install_prefix="${2:-}"; shift 2 ;;
            --help|-h) usage; return 0 ;;
            *) die "Unknown build option: $1" ;;
        esac
    done
    [[ -f "$SOURCE_ROOT/CMakeLists.txt" ]] || die "The build command is only available from a source checkout."
    preset_python_version "$preset" >/dev/null
    validate_sdk_root "$sdk_root"
    command -v cmake >/dev/null 2>&1 || die "CMake is not installed. Install it and rerun build."
    local build_dir
    build_dir="$(build_dir_for_preset "$preset")"
    if [[ -n "$install_prefix" && "$install_prefix" != /* ]]; then
        install_prefix="$SOURCE_ROOT/$install_prefix"
    fi
    if (( clean )); then
        echo "Removing generated build directory: $build_dir"
        cmake -E rm -rf "$build_dir"
    fi
    local preview_option=OFF
    if (( preview )); then
        preview_option=ON
    fi
    (
        cd "$SOURCE_ROOT"
        cmake -S "$SOURCE_ROOT" -B "$build_dir" \
            -DISAAC_TELEOP_PYTHON_VERSION="$(preset_python_version "$preset")" \
            -DBUILD_VIZ=OFF \
            -DBUILD_PLUGIN_ORBBEC_EGO_CAMERA=ON \
            -DORBBEC_SDK_ROOT="$sdk_root" \
            -DORBBEC_EGO_ENABLE_PREVIEW="$preview_option"
        local build_args=(--build "$build_dir" --target orbbec_ego_camera_plugin)
        if [[ -n "$jobs" ]]; then
            [[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer."
            build_args+=(--parallel "$jobs")
        else
            build_args+=(--parallel)
        fi
        cmake "${build_args[@]}"
        if [[ -n "$install_prefix" ]]; then
            cmake --install "$build_dir" --prefix "$install_prefix" --component orbbec_ego
        fi
    )
    local plugin_path="$build_dir/src/plugins/orbbec_ego_camera/orbbec_ego_camera_plugin"
    if [[ -n "$install_prefix" ]]; then
        plugin_path="${install_prefix%/}/plugins/orbbec_ego/orbbec_ego_camera_plugin"
    fi
    echo "Build completed."
    printf 'Plugin: %s\n' "$plugin_path"
    printf 'Next: %q capabilities --preset %q --plugin %q\n' "$SCRIPT_DIR/orbbec_ego.sh" "$preset" "$plugin_path"
}

print_build_provenance() {
    local plugin="$1"
    local sdk_library=""
    echo "== Capture software provenance =="
    echo "Plugin path: $plugin"
    if command -v sha256sum >/dev/null 2>&1; then
        echo "Plugin SHA-256: $(sha256sum "$plugin" | awk '{print $1}')"
    else
        warn "sha256sum is unavailable; the plugin build hash was not recorded."
    fi
    if command -v ldd >/dev/null 2>&1; then
        sdk_library="$({ ldd "$plugin" 2>/dev/null || true; } \
            | awk '$1 ~ /^libOrbbecSDK[.]so/ && $2 == "=>" {print $3; exit}')"
    fi
    if [[ -n "$sdk_library" && -f "$sdk_library" ]]; then
        echo "Orbbec SDK library: $sdk_library"
        if command -v sha256sum >/dev/null 2>&1; then
            echo "Orbbec SDK library SHA-256: $(sha256sum "$sdk_library" | awk '{print $1}')"
        fi
    else
        echo "Orbbec SDK library: unresolved"
        warn "The runtime Orbbec SDK library path could not be resolved with ldd."
    fi
    echo "== Device-advertised capabilities =="
}

emit_capabilities() {
    local plugin="$1"
    local device_uid="${2:-}"
    local -a args=(--list-capabilities)
    [[ -n "$device_uid" ]] && args+=("--device-uid=$device_uid")
    print_build_provenance "$plugin"
    "$plugin" "${args[@]}"
}

command_capabilities() {
    local preset="$DEFAULT_PRESET"
    local plugin_path=""
    local device_uid=""
    while (( $# )); do
        case "$1" in
            --preset) preset="${2:-}"; shift 2 ;;
            --plugin) plugin_path="${2:-}"; shift 2 ;;
            --device-uid) device_uid="${2:-}"; shift 2 ;;
            --help|-h) usage; return 0 ;;
            *) die "Unknown capabilities option: $1" ;;
        esac
    done
    preset_python_version "$preset" >/dev/null
    local plugin
    plugin="$(resolve_plugin "$preset" "$plugin_path")"
    emit_capabilities "$plugin" "$device_uid"
}

main() {
    local command="${1:-}"
    [[ -n "$command" ]] || { usage; return 1; }
    shift
    case "$command" in
        doctor) command_doctor "$@" ;;
        build) command_build "$@" ;;
        capabilities) command_capabilities "$@" ;;
        --help|-h|help) usage ;;
        *) die "Unknown command '$command'." ;;
    esac
}

main "$@"
