# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which EGL device a GPU is.

EGL lists its devices in an order of its own, not CUDA's. A PCI address
names a card to both: CUDA gives a device's, and an EGL device names its DRM
node, which the kernel files under the card's address. Nothing here opens a
display or makes a context, so no other card is touched to find the one.
"""

from __future__ import annotations

import ctypes
import os
from typing import List, Optional, Sequence

_EGL_EXTENSIONS = 0x3055
_EGL_DRM_DEVICE_FILE_EXT = 0x3233
# As many as the renderer lists when it takes a device by its index.
_MAX_DEVICES = 16
# Where the kernel files each DRM node under its card.
_DRM_NODES = "/sys/class/drm"


def pci_address(text: Optional[str]) -> Optional[tuple]:
    """``domain:bus:device.function`` as numbers, whatever its case and
    padding. None when ``text`` is not such an address."""
    try:
        domain, bus, rest = text.strip().split(":")
        device, function = rest.split(".")
        return tuple(int(part, 16) for part in (domain, bus, device, function))
    except (AttributeError, ValueError):
        return None


def choose_egl_device(gpu: Optional[str], egl_devices: Sequence[Optional[str]]) -> int:
    """The index of the EGL device at the PCI address ``gpu``.

    ``egl_devices`` holds the address of each EGL device in EGL's order,
    None where it is not known. -1, which leaves the choice to the renderer,
    when ``gpu`` or every one of them is unknown.
    """
    wanted = pci_address(gpu)
    known = [pci_address(address) for address in egl_devices]
    if wanted is None or not any(known):
        return -1
    if wanted not in known:
        raise RuntimeError(
            f"no EGL device is the GPU at {gpu}, where the frames are: EGL "
            "must render on the card CUDA uses"
        )
    return known.index(wanted)


def _address_of_drm_node(node: str) -> Optional[str]:
    """The PCI address of the card behind a DRM node such as
    ``/dev/dri/card1``, or None when the kernel files it under none."""
    card = os.path.realpath(os.path.join(_DRM_NODES, os.path.basename(node), "device"))
    address = os.path.basename(card)
    return address if pci_address(address) is not None else None


def egl_device_addresses() -> List[Optional[str]]:
    """The PCI address of each EGL device, in EGL's order.

    None for a device that cannot share memory with CUDA: another vendor's
    EGL can list the same card. Empty when EGL cannot be asked.
    """
    try:
        egl = ctypes.CDLL("libEGL.so.1")
    except OSError:
        return []
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]

    def extension(name: bytes, result, *arguments):
        address = egl.eglGetProcAddress(name)
        return ctypes.CFUNCTYPE(result, *arguments)(address) if address else None

    query_devices = extension(
        b"eglQueryDevicesEXT",
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int),
    )
    query_string = extension(
        b"eglQueryDeviceStringEXT", ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int
    )
    if query_devices is None or query_string is None:
        return []
    devices = (ctypes.c_void_p * _MAX_DEVICES)()
    count = ctypes.c_int(0)
    if not query_devices(_MAX_DEVICES, devices, ctypes.byref(count)):
        return []
    addresses: List[Optional[str]] = []
    for device in devices[: count.value]:
        extensions = (query_string(device, _EGL_EXTENSIONS) or b"").decode().split()
        node = None
        if "EGL_NV_device_cuda" in extensions and "EGL_EXT_device_drm" in extensions:
            node = query_string(device, _EGL_DRM_DEVICE_FILE_EXT)
        addresses.append(_address_of_drm_node(node.decode()) if node else None)
    return addresses
