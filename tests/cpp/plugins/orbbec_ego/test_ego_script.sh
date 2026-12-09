#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 ORBBEC INC. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT="${1:?Pass the plugin shell entry point}"
PLUGIN="${2:?Pass the built plugin}"
TMPDIR_TEST="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_TEST"' EXIT

expect_failure() {
    if "$@" >/dev/null 2>&1; then
        echo "Expected command to fail: $*" >&2
        exit 1
    fi
}

expect_failure_message() {
    local expected="$1"
    shift
    local output
    if output="$("$@" 2>&1)"; then
        echo "Expected command to fail: $*" >&2
        exit 1
    fi
    if ! grep -F -- "$expected" <<< "$output" >/dev/null; then
        printf 'Expected failure containing %s: %s\n%s\n' "$expected" "$*" "$output" >&2
        exit 1
    fi
}

"$SCRIPT" --help >/dev/null
expect_failure "$SCRIPT" doctor --sdk-root "$TMPDIR_TEST/missing-sdk"
expect_failure_message "Unknown command 'build'" "$SCRIPT" build
MOCK_PLUGIN="$TMPDIR_TEST/mock_plugin"
MOCK_ARGS="$TMPDIR_TEST/plugin_args"
export MOCK_ARGS
cat > "$MOCK_PLUGIN" <<'EOF'
#!/usr/bin/env bash
if [[ "$1" == "--list-capabilities" ]]; then
    printf '%s\n' "$@" > "$MOCK_ARGS"
    cat <<'CAPABILITIES'
Sensor Accel
Sensor Gyro
Sensor LeftColor
Sensor RightColor
CAPABILITIES
    exit 0
fi
printf '%s\n' "$@" > "$MOCK_ARGS"
exit 7
EOF
chmod +x "$MOCK_PLUGIN"

CAPABILITY_OUTPUT="$($SCRIPT capabilities --plugin "$MOCK_PLUGIN" 2>/dev/null)"
grep -F "== Capture software provenance ==" <<< "$CAPABILITY_OUTPUT" >/dev/null
grep -F "== Device-advertised capabilities ==" <<< "$CAPABILITY_OUTPUT" >/dev/null
grep -Fx "Sensor LeftColor" <<< "$CAPABILITY_OUTPUT" >/dev/null
"$SCRIPT" capabilities --plugin "$MOCK_PLUGIN" --device-uid ego-test >/dev/null 2>&1
grep -Fx -- "--device-uid=ego-test" "$MOCK_ARGS" >/dev/null

PACKAGE_DIR="$TMPDIR_TEST/package/plugins/orbbec_ego"
mkdir -p "$PACKAGE_DIR/extensions"
cp "$SCRIPT" "$PACKAGE_DIR/orbbec_ego.sh"
cp -r "$(dirname "$SCRIPT")/tools" "$PACKAGE_DIR/tools"
chmod +x "$PACKAGE_DIR/orbbec_ego.sh"
touch "$PACKAGE_DIR/libOrbbecSDK.so.2" "$PACKAGE_DIR/OrbbecSDKConfig.xml"

cat > "$PACKAGE_DIR/orbbec_ego_camera_plugin" <<'EOF'
#!/usr/bin/env bash
if [[ "$1" == "--help" ]]; then
    exit 0
fi
exit 1
EOF
chmod +x "$PACKAGE_DIR/orbbec_ego_camera_plugin"

# Exercise both vendor callback layouts and reject a structurally valid ordinary SDK.
SDK_FIXTURE="$TMPDIR_TEST/sdk"
mkdir -p "$SDK_FIXTURE/include/libobsensor/hpp" "$SDK_FIXTURE/lib/extensions"
touch "$SDK_FIXTURE/lib/OrbbecSDKConfig.cmake" "$SDK_FIXTURE/lib/libOrbbecSDK.so.2"
for layout in legacy acquisition ordinary; do
    cat > "$SDK_FIXTURE/include/libobsensor/ObSensor.hpp" <<'EOF'
#pragma once
#include <functional>
enum OBPropertyID { property_id };
enum OBDataTranState { transfer_state };
struct OBDataChunk {};
struct OBEgoStateReport {};
namespace ob {
class Device {
public:
    void getRawData(OBPropertyID, std::function<void(OBDataTranState, OBDataChunk*)>) const;
EOF
    case "$layout" in
        legacy)
            echo 'void setEgoStateCallback(std::function<void(const OBEgoStateReport&)>);' \
                >> "$SDK_FIXTURE/include/libobsensor/ObSensor.hpp"
            ;;
        acquisition)
            cat > "$SDK_FIXTURE/include/libobsensor/hpp/DataAcquisitionDevice.hpp" <<'EOF'
#pragma once
namespace ob {
class DataAcquisitionDevice : public Device {
public:
    void setEgoStateCallback(std::function<void(const OBEgoStateReport&)>);
};
}
EOF
            ;;
        ordinary)
            rm "$SDK_FIXTURE/include/libobsensor/hpp/DataAcquisitionDevice.hpp"
            ;;
    esac
    echo '}; }' >> "$SDK_FIXTURE/include/libobsensor/ObSensor.hpp"
    if [[ "$layout" == acquisition ]]; then
        echo '#include "hpp/DataAcquisitionDevice.hpp"' >> "$SDK_FIXTURE/include/libobsensor/ObSensor.hpp"
    fi
    if [[ "$layout" == ordinary ]]; then
        if "$PACKAGE_DIR/orbbec_ego.sh" doctor --sdk-root "$SDK_FIXTURE" \
                > "$TMPDIR_TEST/sdk_failure.log" 2>&1; then
            echo 'Ordinary SDK without EGO callbacks must fail doctor' >&2
            exit 1
        fi
        grep -F 'SDK lacks the required EGO APIs' "$TMPDIR_TEST/sdk_failure.log" >/dev/null
        grep -F "See the SDK setup in $PACKAGE_DIR/README.md." "$TMPDIR_TEST/sdk_failure.log" >/dev/null
    else
        "$PACKAGE_DIR/orbbec_ego.sh" doctor --sdk-root "$SDK_FIXTURE" >/dev/null
    fi
done

ln -s "$(type -P false)" "$TMPDIR_TEST/lsusb"
PATH="$TMPDIR_TEST:$PATH" "$PACKAGE_DIR/orbbec_ego.sh" doctor > "$TMPDIR_TEST/doctor.log" 2>&1
grep -F 'Connect the camera before running capabilities.' "$TMPDIR_TEST/doctor.log" >/dev/null

left="--add-stream=camera=ColorLeft,output=$TMPDIR_TEST/left.mjpg"
right="--add-stream=camera=ColorRight,output=$TMPDIR_TEST/right.mjpg"
streams=("$left" "$right")
stereo_error='EGO stereo recording requires one ColorLeft stream and one ColorRight stream'
expect_failure_message "$stereo_error" "$PLUGIN" --collection-prefix=ego
expect_failure_message "$stereo_error" "$PLUGIN" --collection-prefix=ego "$left"
expect_failure_message "$stereo_error" "$PLUGIN" --collection-prefix=ego "$right"
expect_failure_message 'Duplicate camera in --add-stream' "$PLUGIN" --collection-prefix=ego "$left" "$left"
expect_failure_message '--collection-prefix is required for capture' "$PLUGIN" "${streams[@]}"
expect_failure_message '--collection-prefix is required for capture' "$PLUGIN" "${streams[@]}" --collection-prefix=
expect_failure_message 'Unknown option: --mcap-filename=' "$PLUGIN" "${streams[@]}" "--mcap-filename=$TMPDIR_TEST/metadata.mcap"
expect_failure_message 'Unknown option: --record-device-diagnostics=' "$PLUGIN" "${streams[@]}" --record-device-diagnostics=off
printf -v long_root '%0256d' 0
expect_failure_message '--plugin-root-id must not be empty' \
    env -u NV_CXR_RUNTIME_DIR "$PLUGIN" "${streams[@]}" --collection-prefix=ego --plugin-root-id=
expect_failure_message 'collection ID exceeds the OpenXR limit' \
    env -u NV_CXR_RUNTIME_DIR "$PLUGIN" "${streams[@]}" --collection-prefix=ego "--plugin-root-id=$long_root"
expect_failure_message 'Environment variable NV_CXR_RUNTIME_DIR is not set' \
    env -u NV_CXR_RUNTIME_DIR -u ISAAC_TELEOP_DISABLE_CXR_ENV_CHECKS "$PLUGIN" "${streams[@]}" --collection-prefix=ego
[[ ! -e "$TMPDIR_TEST/left.mjpg" && ! -e "$TMPDIR_TEST/right.mjpg" && ! -e "$TMPDIR_TEST/metadata.mcap" ]]
expect_failure_message "Unknown command 'record'" "$SCRIPT" record
expect_failure_message "Unknown command 'verify'" "$SCRIPT" verify
