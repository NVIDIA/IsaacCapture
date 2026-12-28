# SPDX-FileCopyrightText: 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What ``tools/cloudxr_session.py`` states of the CloudXR service is what the service's own source states.

The tool starts no service code of its own: it reads the service's status file and looks at its ports and its
processes, so it carries the service's ports, the version and field names of its status and some of its state
names. They are held here against the service's source in this repository, which is parsed and not imported:
the package needs a built runtime to import, and a test of constants should not.
"""

from __future__ import annotations

import ast
from pathlib import Path

import cloudxr_session as tool
import pytest

SERVICE = Path(__file__).resolve().parents[4] / "src" / "python" / "isaaccapture" / "cloudxr"
pytestmark = pytest.mark.skipif(
    not (SERVICE / "oob_teleop_env.py").is_file(),
    reason="the CloudXR service's source is not in this checkout (the example was copied out of the repository)",
)


def _tree(*parts: str) -> ast.Module:
    return ast.parse(SERVICE.joinpath(*parts).read_text(encoding="utf-8"))


def _texts(*trees: ast.Module) -> set[str]:
    """Every string literal of the sources."""
    return {
        node.value
        for tree in trees
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def _assigned(tree: ast.Module, name: str) -> object:
    """The literal a module-level name is assigned."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} is not assigned in the service's source any more")


def _written(*trees: ast.Module) -> list[dict[str, ast.expr]]:
    """Every dictionary the sources write out in full that states a status version, by its literal keys."""
    found = []
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                keys = {
                    k.value: v for k, v in zip(node.keys, node.values, strict=True) if isinstance(k, ast.Constant)
                }
                if "schemaVersion" in keys:
                    found.append(keys)
    return found


def test_the_ports_and_their_settings_are_the_services_own():
    environment = _tree("oob_teleop_env.py")
    ports = [port.number for port in tool.cloudxr_ports({})]
    assert ports == [
        _assigned(environment, "WSS_PROXY_DEFAULT_PORT"),
        _assigned(environment, "USB_BACKEND_DEFAULT_PORT"),
        _assigned(environment, "USB_TURN_DEFAULT_PORT"),
    ]
    # Each is read from the setting the service reads it from.
    assert {"PROXY_PORT", "USB_BACKEND_PORT", "USB_TURN_PORT"} <= _texts(environment)
    changed = {"PROXY_PORT": "50001", "USB_BACKEND_PORT": "50002", "USB_TURN_PORT": "50003"}
    assert [port.number for port in tool.cloudxr_ports(changed)] == [50001, 50002, 50003]


def test_the_status_file_its_version_and_the_fields_read_from_it_are_what_the_service_writes():
    service, lifecycle = _tree("service", "_service.py"), _tree("oob_teleop_lifecycle.py")
    statuses = _written(service, lifecycle)
    assert statuses, "the service's source writes no status with a version any more"
    assert {ast.literal_eval(status["schemaVersion"]) for status in statuses} == {tool.STATUS_SCHEMA}
    written = set().union(*statuses)
    assert {
        "writerPid",
        "runtimePid",
        "state",
        "reason",
        "episodeStartedAt",
        "lastStreamAt",
        "streaming",
    } <= written
    assert "oob_status.json" in _texts(service, lifecycle, _tree("launcher.py"))
    # The run directory is told to the runtime's worker under this name, which the tool reads from its process.
    assert "NV_CXR_RUNTIME_DIR" in _texts(_tree("runtime.py"))


def test_the_state_names_the_tool_has_a_hint_for_are_states_the_service_reports():
    reported = _texts(_tree("oob_teleop_lifecycle.py"))
    assert set(tool.HEADSET_HINTS) <= reported


def test_the_modules_looked_for_in_the_process_table_are_the_services_modules():
    package = SERVICE.parent.name
    assert tool.ENTRY_POINT == f"{package}.cloudxr.service" and (SERVICE / "service" / "__main__.py").is_file()
    assert f"{package}.cloudxr.runtime" in tool.RUNTIME_MODULES and (SERVICE / "runtime.py").is_file()
    assert f"{package}.cloudxr" in tool.ALIAS_MODULES and (SERVICE / "__main__.py").is_file()
    # ``service run`` is the command the tool tells a service's process by.
    assert "run" in _texts(_tree("service", "__main__.py"))
    assert tool.STATION_OPTIONS == ("--setup-oob", "--usb-local")
    assert set(tool.STATION_OPTIONS) | {tool.INSTALL_DIR_OPTION, "--defer-oob-connect"} <= _texts(
        _tree("service", "__main__.py"), _tree("launcher.py")
    )
