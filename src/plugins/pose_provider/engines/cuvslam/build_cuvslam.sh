#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Downloads the pinned cuVSLAM C++ SDK release, checks its SHA-256 and unpacks it for CUVSLAM_ROOT.
set -euo pipefail
# shellcheck source=SCRIPTDIR/../engine_prefix.sh
source "$(dirname "${BASH_SOURCE[0]}")/../engine_prefix.sh"

readonly CUVSLAM_VERSION=17.0.1
readonly RELEASE_URL="https://github.com/nvidia-isaac/cuVSLAM/releases/download/v${CUVSLAM_VERSION}"

usage() {
    cat <<EOF
Usage: $0 --accept-license [--cuda=12|13] [--prefix=<dir>]

Downloads the cuVSLAM ${CUVSLAM_VERSION} C++ SDK for x86_64 Ubuntu 22.04 or 24.04 into <dir>
(default: $HOME/cuvslam; not inside this checkout). The SDK is licensed under the NVIDIA Community License;
--accept-license accepts it:
https://github.com/nvidia-isaac/cuVSLAM/blob/v${CUVSLAM_VERSION}/LICENSE
--cuda selects the SDK's CUDA major version (default 13).
EOF
}

accept=0
cuda=13
prefix="$HOME/cuvslam"
for arg in "$@"; do
    case "$arg" in
        --accept-license) accept=1 ;;
        --cuda=*) cuda="${arg#*=}" ;;
        --prefix=*) prefix="${arg#*=}" ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done
if [[ $accept -ne 1 ]]; then
    usage >&2
    echo "error: read the license, then pass --accept-license" >&2
    exit 2
fi
prefix=$(engine_prefix "$prefix")
if [[ $(uname -m) != x86_64 ]]; then
    echo "error: this script supports x86_64 only" >&2
    exit 1
fi
# shellcheck source=/dev/null
ubuntu=$(. /etc/os-release && echo "${ID}-${VERSION_ID}")

case "cuda${cuda}-${ubuntu}" in
    cuda12-ubuntu-22.04)
        file="cuvslam-cpp-${CUVSLAM_VERSION}-x86_64-cuda12.6.3-ubuntu22.04.tar.gz"
        sha256=4182904f97b4138576aad93868e588f6aaa4a10869f66ffdb721573a0444efe1
        ;;
    cuda12-ubuntu-24.04)
        file="cuvslam-cpp-${CUVSLAM_VERSION}-x86_64-cuda12.6.3-ubuntu24.04.tar.gz"
        sha256=e7ee81fe4ff3b0769e6a613087747b75840e9381c3b4e7f235ee01380a2a2336
        ;;
    cuda13-ubuntu-22.04)
        file="cuvslam-cpp-${CUVSLAM_VERSION}-x86_64-cuda13.2.0-ubuntu22.04.tar.gz"
        sha256=9d00ae47aacff37da9ffb069f343b4b1704f633aa1af3d2efc7f96932012db9b
        ;;
    cuda13-ubuntu-24.04)
        file="cuvslam-cpp-${CUVSLAM_VERSION}-x86_64-cuda13.2.0-ubuntu24.04.tar.gz"
        sha256=1d8aa235e8c4a27370544c7609815a4e25f7df15b7b43faaa2decf424e05108c
        ;;
    *)
        echo "error: no cuVSLAM ${CUVSLAM_VERSION} SDK for CUDA ${cuda} on ${ubuntu}" >&2
        exit 1
        ;;
esac

download=$(mktemp -d)
trap 'rm -rf "$download"' EXIT
curl -fL --retry 3 -o "$download/$file" "$RELEASE_URL/$file"
echo "$sha256  $download/$file" | sha256sum --check --quiet -
mkdir -p "$prefix"
tar -xzf "$download/$file" -C "$prefix"

echo "cuVSLAM ${CUVSLAM_VERSION} SDK: $prefix"
echo "Configure with: -DPOSE_ENGINE_CUVSLAM=ON -DCUVSLAM_ROOT=$prefix"
echo "The build needs a CUDA ${cuda} toolkit, or -DCUVSLAM_CUDA_LIBRARY_DIR=<directory of its runtime, cuBLAS," \
    "cuSOLVER and cuSPARSE libraries>."
