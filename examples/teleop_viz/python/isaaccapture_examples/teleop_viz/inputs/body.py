# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full-body inputs.

Every vendor delivers the same 24 joints through ``FullBodySource``, so a row
names the vendor to select and the plugin that feeds it. The vendors' default
collection id and buffer size match their ``plugin.yaml``, so no vendor
parameters are passed.
"""

from dataclasses import dataclass

from .plugins import InputSpec, PluginSpec

_INSTALL = "then `cmake --install build`"


@dataclass(frozen=True)
class BodyInput(InputSpec):
    vendor_id: str = ""  # TrackerVendor id of the FullBodyTracker backend


BODY_INPUTS: dict[str, BodyInput] = {
    spec.name: spec
    for spec in (
        BodyInput(
            "pico",
            "PICO Motion Trackers through CloudXR",
            vendor_id="body.pico-xr",
        ),
        BodyInput(
            "noitom",
            "Noitom mocap suit, through Axis Studio",
            PluginSpec(
                name="noitom_mocap",
                root_id="noitom_mocap",
                build_hint=(
                    "build with -DBUILD_PLUGIN_NOITOM_MOCAP=ON, which downloads "
                    f"the MocapApi SDK, {_INSTALL}"
                ),
            ),
            vendor_id="body.noitom",
        ),
        BodyInput(
            "xsens",
            "Xsens MVN suit, through MVN Studio's network streamer",
            PluginSpec(
                name="xsens_full_body",
                root_id="xsens_full_body",
                build_hint=(
                    f"build on Linux with -DBUILD_PLUGINS=ON (the default), {_INSTALL}"
                ),
            ),
            vendor_id="body.xsens",
        ),
    )
}
