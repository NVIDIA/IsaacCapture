#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

die() {
    echo "install.sh: $*" >&2
    exit 1
}

missing_prerequisite() {
    die "$1 First install the source-build prerequisites from the Prerequisites and One time setup sections of $SOURCE_ROOT/docs/source/development/build_from_source/index.rst, then rerun this command."
}

usage() {
    cat <<'EOF'
Usage: ./src/plugins/orbbec_ego/install.sh [options]

Install the system packages EGO adds, fetch the pinned Linux x86_64 EGO SDK,
install host udev rules, and build the EGO plugin as the invoking user.
First install the source-build prerequisites from the Prerequisites and
One time setup sections of docs/source/development/build_from_source/index.rst.
Run from a source checkout, without sudo; only missing system packages and
host udev setup request sudo.

Options:
  --sdk-root PATH       Use an extracted SDK instead of downloading it.
                        ORBBEC_SDK_ROOT also selects a local SDK.
  --container           Skip host udev setup (also detected automatically).
  --skip-deps           Skip installing the system packages EGO adds.
  --skip-udev           Keep existing host udev configuration.
  --preset NAME         Python build preset: py3.11 (default), py3.12, py3.13.
  --jobs N              Number of parallel build jobs.
  --preview             Include SDL preview and its development dependencies.
  --install-prefix PATH Also install the plugin component at PATH.
  -h, --help            Show this help.

Downloaded SDKs are SHA-256 checked and unpacked under build/ego-sdk/.
Local SDKs must supply the EGO APIs and the 2bc5:1201 USB udev rule.
EOF
}

sdk_root="${ORBBEC_SDK_ROOT:-}"
preset="py3.11"
jobs=""
install_prefix=""
preview=OFF
container=0
skip_deps=0
skip_udev=0
while (( $# )); do
    case "$1" in
        --sdk-root|--preset|--jobs|--install-prefix)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value."
            case "$1" in
                --sdk-root) sdk_root="$2" ;;
                --preset) preset="$2" ;;
                --jobs) jobs="$2" ;;
                --install-prefix) install_prefix="$2" ;;
            esac
            shift 2
            ;;
        --container) container=1; shift ;;
        --skip-deps) skip_deps=1; shift ;;
        --skip-udev) skip_udev=1; shift ;;
        --preview) preview=ON; shift ;;
        --help|-h) usage; exit 0 ;;
        *) die "Unknown option: $1. Run with --help for usage." ;;
    esac
done

[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] \
    || die "Only Linux x86_64 is supported by this pinned EGO SDK installer."
[[ -f "$SOURCE_ROOT/CMakeLists.txt" ]] || die "Run this installer from an Isaac Capture source checkout."
case "$preset" in
    py3.11|py3.12|py3.13) ;;
    *) die "Unknown preset '$preset'. Expected py3.11, py3.12, or py3.13." ;;
esac
[[ -z "$jobs" || "$jobs" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer."
. "$SCRIPT_DIR/sdk-release.env"
SDK_ARCHIVE="$SDK_NAME.tar.gz"
SDK_URL="https://github.com/orbbec/OrbbecSDK_v2-EGO/releases/download/$SDK_RELEASE/$SDK_ARCHIVE"
SDK_CACHE="$SOURCE_ROOT/build/ego-sdk/$SDK_RELEASE"
udev_rules=99-obsensor-libusb.rules

if [[ -f /.dockerenv ]] || grep -qE '(docker|containerd|kubepods)' /proc/1/cgroup 2>/dev/null; then
    container=1
fi

run_as_root() {
    if (( EUID == 0 )); then
        "$@"
    else
        command -v sudo >/dev/null 2>&1 || die "sudo is required for system setup; use --skip-deps and --skip-udev in a prepared environment."
        sudo "$@"
    fi
}

command -v uv >/dev/null 2>&1 || missing_prerequisite "uv is not installed."
command -v cmake >/dev/null 2>&1 || missing_prerequisite "CMake is not installed."

# EGO adds the SDK download dependencies and lsusb for doctor.
packages=(ca-certificates curl usbutils)
if [[ "$preview" == ON ]]; then
    packages+=(libsdl2-dev libavcodec-dev libavutil-dev libswscale-dev)
fi
if (( !skip_deps )); then
    command -v apt-get >/dev/null 2>&1 && command -v dpkg-query >/dev/null 2>&1 \
        || die "Installing EGO's system packages requires apt-get; install ${packages[*]} yourself and use --skip-deps."
    missing=()
    for package in "${packages[@]}"; do
        if ! dpkg-query -W -f='${Status}' "$package" 2>/dev/null | grep -Fq 'install ok installed'; then
            missing+=("$package")
        fi
    done
    if (( ${#missing[@]} )); then
        echo "==> Installing missing system packages: ${missing[*]}"
        run_as_root apt-get update
        run_as_root apt-get install -y "${missing[@]}"
    else
        echo "==> EGO's system packages are already installed."
    fi
fi

validate_sdk() {
    local root="$1" path
    for path in include/libobsensor/ObSensor.hpp lib/OrbbecSDKConfig.cmake lib/libOrbbecSDK.so.2 "shared/$udev_rules"; do
        [[ -f "$root/$path" ]] || die "Invalid SDK root '$root': missing $path. Use the $SDK_RELEASE EGO package."
    done
    [[ -d "$root/lib/extensions" ]] || die "Invalid SDK root '$root': missing lib/extensions."
    awk '
        /^[[:space:]]*#/ {next}
        /ATTRS[{]idVendor[}][[:space:]]*==[[:space:]]*"2bc5"/ &&
        /ATTRS[{]idProduct[}][[:space:]]*==[[:space:]]*"1201"/ {found=1}
        END {exit !found}
    ' "$root/shared/$udev_rules" \
        || die "SDK udev rules lack the EGO USB device 2bc5:1201. Use the $SDK_RELEASE EGO package."
}

work=""
trap '[[ -z "$work" ]] || rm -rf "$work"' EXIT
if [[ -n "$sdk_root" ]]; then
    validate_sdk "$sdk_root"
    sdk_root="$(cd "$sdk_root" && pwd -P)"
    echo "==> Using local SDK: $sdk_root"
else
    command -v curl >/dev/null 2>&1 || die "curl is required to download the EGO SDK."
    command -v sha256sum >/dev/null 2>&1 || die "sha256sum is required to verify the EGO SDK."
    mkdir -p "$SDK_CACHE"
    archive="$SDK_CACHE/$SDK_ARCHIVE"
    work="$(mktemp -d "$SDK_CACHE/.install.XXXXXX")"
    if [[ -f "$archive" ]]; then
        cached_sha256="$(sha256sum "$archive" | awk '{print $1}')"
        if [[ "$cached_sha256" != "$SDK_SHA256" ]]; then
            echo "==> Cached SDK SHA-256 mismatch; downloading a verified replacement."
            rm -f "$archive"
        fi
    fi
    if [[ ! -f "$archive" ]]; then
        echo "==> Downloading $SDK_RELEASE"
        curl --fail --location --show-error --retry 3 --connect-timeout 30 --max-time 600 \
            "$SDK_URL" --output "$work/$SDK_ARCHIVE"
        actual_sha256="$(sha256sum "$work/$SDK_ARCHIVE" | awk '{print $1}')"
        [[ "$actual_sha256" == "$SDK_SHA256" ]] \
            || die "SDK SHA-256 mismatch: expected $SDK_SHA256; got $actual_sha256."
        mv "$work/$SDK_ARCHIVE" "$archive"
    else
        echo "==> Reusing SHA-256 verified SDK archive: $archive"
    fi
    # Recreate the SDK from the verified archive; extracted files may have changed.
    tar -xzf "$archive" -C "$work"
    validate_sdk "$work/$SDK_NAME"
    sdk_root="$SDK_CACHE/$SDK_NAME"
    rm -rf "$sdk_root"
    mv "$work/$SDK_NAME" "$sdk_root"
fi

udev_installer=shared/install_udev_rules.sh
if (( container )); then
    echo "==> Container: skipping host udev setup."
    echo "Run the SDK's $udev_installer with sudo on the host, then reconnect the EGO camera."
elif (( skip_udev )); then
    echo "==> Keeping existing host udev rules (--skip-udev); EGO USB 2bc5:1201 must already be accessible."
else
    command -v udevadm >/dev/null 2>&1 || die "udevadm is required for host setup; install udev or use --skip-udev after configuring the host."
    [[ -x "$sdk_root/$udev_installer" ]] || die "Missing or non-executable SDK udev installer: $sdk_root/$udev_installer"
    echo "==> Installing EGO USB 2bc5:1201 udev rules."
    run_as_root "$sdk_root/$udev_installer"
    # The SDK installer can exit successfully after a failed copy.
    installed_rules="/etc/udev/rules.d/$udev_rules"
    run_as_root cmp -s "$sdk_root/shared/$udev_rules" "$installed_rules" \
        || die "Could not verify $installed_rules against the selected SDK's rules."
    echo "Unplug and reconnect the EGO camera so the new udev rules take effect."
fi

echo "==> Building the EGO plugin."
build_dir="$SOURCE_ROOT/build-orbbec-ego-$preset"
cmake -S "$SOURCE_ROOT" -B "$build_dir" \
    -DISAAC_TELEOP_PYTHON_VERSION="${preset#py}" \
    -DBUILD_VIZ=OFF -DBUILD_PLUGIN_ORBBEC_EGO_CAMERA=ON \
    -DORBBEC_SDK_ROOT="$sdk_root" -DORBBEC_EGO_ENABLE_PREVIEW="$preview"
parallel=(--parallel)
[[ -z "$jobs" ]] || parallel+=("$jobs")
cmake --build "$build_dir" --target orbbec_ego_camera_plugin "${parallel[@]}"

plugin_path="$build_dir/src/plugins/orbbec_ego_camera/orbbec_ego_camera_plugin"
if [[ -n "$install_prefix" ]]; then
    [[ "$install_prefix" == /* ]] || install_prefix="$SOURCE_ROOT/$install_prefix"
    cmake --install "$build_dir" --prefix "$install_prefix" --component orbbec_ego
    plugin_path="${install_prefix%/}/plugins/orbbec_ego/orbbec_ego_camera_plugin"
fi
printf 'Next: %q capabilities --plugin %q\n' "$SCRIPT_DIR/orbbec_ego.sh" "$plugin_path"
