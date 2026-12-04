# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# shellcheck shell=bash

# Sourced by the engine build scripts. engine_prefix <dir> prints <dir> as an absolute path, or fails when it is
# empty, starts with ~, or lies inside this checkout: an sdist walks the source tree, so an engine library placed
# there would be packaged with it.
engine_prefix() {
    local prefix=$1 checkout
    if [[ -z $prefix || $prefix == "~"* ]]; then
        echo "error: --prefix needs a directory; the shell does not expand ~ after =, so use \$HOME" >&2
        return 2
    fi
    prefix=$(realpath -m "$prefix")
    checkout=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../../../..")
    if [[ $prefix == "$checkout" || $prefix == "$checkout"/* ]]; then
        echo "error: --prefix $prefix is inside the Isaac Capture checkout; choose a directory outside it" >&2
        return 2
    fi
    echo "$prefix"
}
