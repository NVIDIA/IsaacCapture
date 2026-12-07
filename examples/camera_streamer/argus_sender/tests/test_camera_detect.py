# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path
import shlex
from types import SimpleNamespace

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
spec = importlib.util.spec_from_file_location(
    "deploy_sender", DEPLOY / "deploy_sender.py"
)
deploy_sender = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy_sender)
camera_detect = deploy_sender.camera_detect
Outcome = camera_detect.Outcome

# The stock file: one config, two deserializers, the module on either of two links of the second one.
STOCK = json.dumps(
    {
        "cameraConfigs": [
            {
                "name": "SHW5G_2",
                "cameraModules": [
                    {"name": "SHW5G_MIX_L2", "linkIndex": 2, "transportIndex": 1},
                    {"name": "SHW5G_MIX_L3", "linkIndex": 3, "transportIndex": 1},
                ],
                "transportSettings": ["ab", "cd"],
            },
            {"name": "SHW5G_MIX_L2", "moduleDriverName": "x"},
        ]
    }
)
# The installed file: the same config, but its one module on the first deserializer.
INSTALLED = json.dumps(
    {
        "cameraConfigs": [
            {
                "name": "SHW5G_2",
                "cameraModules": [
                    {"name": "SHW5G_MIX_L2", "linkIndex": 2, "transportIndex": 0}
                ],
                "transportSettings": ["ab", "cd"],
            }
        ]
    }
)

NO_FRAMES = """
Link 2 enabled
VB1940 selected mode: 60fps
StartStreaming called
VI capture setup complete (csi_stream=2, vc=2)
NOTIF_WARN_ICP_CAPTURE_TIMEOUT
NOTIF_WARN_ICP_CAPTURE_TIMEOUT
Frame rate (fps): 0
Frame captured: 0, drops 0, discontinuities 0
NOTIF_INFO_ICP_PROCESSING_DONE
[HSB_METADATA] parse failed status=10
"""
FRAMES = """
Link 2 enabled
StartStreaming called
Frame rate (fps): 0
Frame rate (fps): 59.8
Frame rate (fps): 60.2
Frame captured: 598, drops 0, discontinuities 0
"""


def route(path="/p/stock.json", transport=1, link=2, transports=2, name="SHW5G_2"):
    return camera_detect.Route(path, name, "SHW5G_MIX_L2", transport, link, transports)


def test_routes_come_from_configs_that_declare_modules_and_link_masks_sit_on_their_deserializer():
    routes = camera_detect.routes_from_platform("/p/stock.json", STOCK)
    assert [(r.link_index, r.transport_index) for r in routes] == [(2, 1), (3, 1)]
    assert routes[0].link_masks() == [0, 256]
    assert routes[1].link_masks() == [0, 4096]
    assert routes[0].tool_mask() == "0x0000 0x0100"
    (installed,) = camera_detect.routes_from_platform("/opt/p.json", INSTALLED)
    assert installed.link_masks() == [256, 0]


@pytest.mark.parametrize(
    "text", ["not json", "[]", json.dumps({"cameraConfigs": [{"name": "x"}]})]
)
def test_an_unreadable_or_moduleless_platform_file_declares_no_routes(text):
    assert camera_detect.routes_from_platform("/p", text) == []


def test_a_module_naming_a_missing_transport_is_not_a_route():
    broken = json.dumps(
        {
            "cameraConfigs": [
                {
                    "name": "c",
                    "cameraModules": [
                        {"name": "m", "linkIndex": 2, "transportIndex": 5}
                    ],
                    "transportSettings": ["a"],
                }
            ]
        }
    )
    assert camera_detect.routes_from_platform("/p", broken) == []


def test_equivalent_routes_collapse_and_the_remembered_one_goes_first():
    first, other = route("/a.json"), route("/b.json", transport=0)
    duplicate = route("/c.json")
    assert camera_detect.distinct_routes([first, other, duplicate]) == [first, other]
    assert camera_detect.distinct_routes([first, other], other.key()) == [other, first]


def test_frames_decide_and_an_exit_status_never_does():
    detected = camera_detect.classify_probe(FRAMES, 0)
    assert detected.outcome is Outcome.DETECTED and detected.frames == 598
    assert camera_detect.measured_fps(detected) == pytest.approx(60.0)
    # A clean exit with a teardown notification and zero frames is not a detection.
    assert camera_detect.classify_probe(NO_FRAMES, 0).outcome is Outcome.LOCK_NO_FRAMES
    few = camera_detect.classify_probe("StartStreaming\nFrame captured: 2, drops 0", 0)
    assert few.outcome is Outcome.LOCK_NO_FRAMES


def test_lock_with_zero_frames_counts_the_timeouts_and_has_an_unknown_rate():
    result = camera_detect.classify_probe(NO_FRAMES, 0)
    assert (result.timeouts, camera_detect.measured_fps(result)) == (2, None)


@pytest.mark.parametrize(
    ("output", "status", "outcome"),
    [
        (
            "HSL_I2C_ERROR_POLL_TIMEOUT\nFailed to initialize camera module",
            1,
            Outcome.INIT_FAILED,
        ),
        (
            "SIPL capture setup failed: no modules left in 'SHW5G_2'",
            1,
            Outcome.CONFIG_REJECTED,
        ),
        ("bash: nvsipl_camera: command not found", 127, Outcome.TOOL_MISSING),
        ("the camera probe lock is held; the camera is busy", 3, Outcome.BUSY),
        ("nothing recognisable", 0, Outcome.INCONCLUSIVE),
    ],
)
def test_failures_are_told_apart(output, status, outcome):
    assert camera_detect.classify_probe(output, status).outcome is outcome


def test_merging_replaces_only_the_sipl_route_and_the_pipeline_index():
    template = {
        "sipl": {
            "platform_config_json": "/old",
            "platform_config_name": "old",
            "link_masks": [256, 0],
            "nito_dir": "/n",
        },
        "network": {"port": 5000},
        "streams": [
            {"id": "head", "cameras": [{"device": 3, "mode": 0}], "output": {"fps": 30}}
        ],
    }
    merged = camera_detect.merge_template(template, route())
    assert merged["sipl"] == {
        "platform_config_json": "/p/stock.json",
        "platform_config_name": "SHW5G_2",
        "link_masks": [0, 256],
        "nito_dir": "/n",
    }
    assert merged["streams"][0]["cameras"][0] == {"device": 0, "mode": 0}
    assert merged["network"] == template["network"] and template["sipl"][
        "link_masks"
    ] == [256, 0]


def results(*outcomes):
    return [
        (
            route(link=2 + i),
            camera_detect.RawResult(
                frames=100 if o is Outcome.DETECTED else 0, outcome=o
            ),
        )
        for i, o in enumerate(outcomes)
    ]


def test_exactly_one_frame_producing_route_is_chosen():
    chosen = camera_detect.choose(results(Outcome.INIT_FAILED, Outcome.DETECTED))
    assert chosen.link_index == 3


def test_no_route_with_frames_reports_each_outcome_and_the_seating_hint():
    with pytest.raises(LookupError) as error:
        camera_detect.choose(results(Outcome.INIT_FAILED, Outcome.LOCK_NO_FRAMES))
    message = str(error.value)
    assert (
        "init_failed" in message and "lock_no_frames" in message and "seated" in message
    )


def test_two_frame_producing_routes_are_refused_not_ranked():
    with pytest.raises(LookupError, match="more than one route produced frames"):
        camera_detect.choose(results(Outcome.DETECTED, Outcome.DETECTED))


def test_an_empty_candidate_list_is_reported():
    with pytest.raises(LookupError, match="no candidate routes"):
        camera_detect.choose([])


def test_evidence_records_the_route_counts_and_unknown_rates_as_null():
    record = camera_detect.evidence(
        route(),
        camera_detect.classify_probe(NO_FRAMES, 0),
        "abc",
        "2026-12-03T00:00:00+00:00",
    )
    assert record["route"]["link_masks"] == [0, 256]
    assert (
        record["outcome"],
        record["frames"],
        record["fps"],
        record["platform_file_sha256_12"],
    ) == (
        "lock_no_frames",
        0,
        None,
        "abc",
    )


# -- the deploy step, with ssh replaced -------------------------------------------------------------------------


class Target:
    """A fake Jetson: the platform files it holds, what each probe prints, and what was written to it."""

    def __init__(self, files, outputs, preflight=""):
        self.files, self.outputs, self.preflight = files, outputs, preflight
        self.probes, self.uploads, self.commands, self.timeouts = [], {}, [], []
        self.remembered = None

    def capture(self, target, script, timeout=None):
        self.timeouts.append(timeout)
        if "BUSY_PROCESS" in script:
            return 0, self.preflight + "".join(f"{path}\n" for path in self.files)
        if script.startswith("cat >"):
            self.remembered = (
                script  # the route written back for the next deploy to try first
            )
            return 0, ""
        if script.startswith("cat "):
            return 0, self.files[script.split(" ", 1)[1].strip("'")]
        if "nvsipl_camera" in script and "flock" in script:
            mask = script.split('-m "')[1].split('"')[0]
            self.probes.append(mask)
            return 0, self.outputs[mask] + "\n__EXIT=0\n"
        return 0, ""

    def run(self, command, **kwargs):
        self.uploads[command[-1]] = kwargs.get("input")
        return SimpleNamespace(returncode=0)

    def remote(self, target, script, dry_run, timeout=None):
        self.commands.append(script)


def detect(monkeypatch, tmp_path, target, **kwargs):
    pytest.importorskip("yaml")
    template = tmp_path / "template.yaml"
    template.write_text(
        "sipl:\n  platform_config_json: /old\n  platform_config_name: old\n  link_masks: [256, 0]\n"
        "streams:\n- id: head\n  cameras:\n  - {device: 2, mode: 0}\n"
    )
    monkeypatch.setattr(deploy_sender, "remote_capture", target.capture)
    monkeypatch.setattr(deploy_sender, "remote", target.remote)
    monkeypatch.setattr(deploy_sender.subprocess, "run", target.run)
    out = tmp_path / "detected.yaml"
    deploy_sender.detect_camera(
        "user@host", "~/rel/x", template, out, kwargs.get("dry_run", False)
    )
    return out


FILES = {"/opt/p.json": INSTALLED, "/home/u/stock.json": STOCK}


def test_detection_probes_each_distinct_route_and_writes_the_profile_for_the_one_with_frames(
    monkeypatch, tmp_path, capsys
):
    target = Target(
        FILES,
        {
            "0x0100 0x0000": NO_FRAMES,
            "0x0000 0x0100": FRAMES,
            "0x0000 0x1000": NO_FRAMES,
        },
    )
    out = detect(monkeypatch, tmp_path, target)
    assert target.probes == ["0x0100 0x0000", "0x0000 0x0100", "0x0000 0x1000"]
    import yaml

    profile = yaml.safe_load(out.read_text())
    assert profile["sipl"]["platform_config_json"] == "/home/u/stock.json"
    assert profile["sipl"]["link_masks"] == [0, 256]
    assert profile["streams"][0]["cameras"][0]["device"] == 0
    (upload,) = [
        text for key, text in target.uploads.items() if "detected-camera.json" in key
    ]
    evidence = json.loads(upload)
    assert evidence["route"]["link_masks"] == [0, 256] and evidence["frames"] == 598
    assert target.commands[0].startswith("rm -f ~/rel/x/detected-sender.yaml")
    assert "camera detected" in capsys.readouterr().out


def test_detection_fails_with_the_evidence_and_writes_no_profile_when_no_route_has_frames(
    monkeypatch, tmp_path
):
    target = Target(
        FILES,
        {
            "0x0100 0x0000": NO_FRAMES,
            "0x0000 0x0100": NO_FRAMES,
            "0x0000 0x1000": NO_FRAMES,
        },
    )
    with pytest.raises(deploy_sender.DeployError, match="seated"):
        detect(monkeypatch, tmp_path, target)
    assert target.uploads == {}
    assert not (tmp_path / "detected.yaml").exists()


def test_detection_refuses_to_pick_between_two_routes_that_both_produce_frames(
    monkeypatch, tmp_path
):
    target = Target(
        FILES,
        {"0x0100 0x0000": FRAMES, "0x0000 0x0100": FRAMES, "0x0000 0x1000": NO_FRAMES},
    )
    with pytest.raises(deploy_sender.DeployError, match="more than one route"):
        detect(monkeypatch, tmp_path, target)
    assert target.uploads == {}


REMEMBERED = 'LAST={"config": "SHW5G_2", "module": "SHW5G_MIX_L2", "transport_index": 1, "link_index": 2}\n'
STOCK_MASK, INSTALLED_MASK = "0x0000 0x0100", "0x0100 0x0000"


def test_a_remembered_route_that_works_does_not_end_probing_so_a_second_working_route_is_refused(
    monkeypatch, tmp_path
):
    target = Target(
        FILES,
        {INSTALLED_MASK: FRAMES, STOCK_MASK: FRAMES, "0x0000 0x1000": NO_FRAMES},
        preflight=REMEMBERED,
    )
    with pytest.raises(deploy_sender.DeployError, match="more than one route"):
        detect(monkeypatch, tmp_path, target)
    assert target.probes[0] == STOCK_MASK  # remembered goes first
    assert sorted(target.probes) == sorted(
        [INSTALLED_MASK, STOCK_MASK, "0x0000 0x1000"]
    )
    assert target.uploads == {} and target.remembered is None


def test_a_remembered_route_that_no_longer_produces_frames_yields_to_the_one_that_does(
    monkeypatch, tmp_path
):
    target = Target(
        FILES,
        {INSTALLED_MASK: FRAMES, STOCK_MASK: NO_FRAMES, "0x0000 0x1000": NO_FRAMES},
        preflight=REMEMBERED,
    )
    out = detect(monkeypatch, tmp_path, target)
    assert target.probes[0] == STOCK_MASK and INSTALLED_MASK in target.probes
    import yaml

    assert yaml.safe_load(out.read_text())["sipl"]["link_masks"] == [256, 0]


@pytest.mark.parametrize(
    ("marker", "message"),
    [
        ("BUSY_PROCESS\n", "another camera process"),
        ("DAEMON_ACTIVE\n", "nvargus-daemon is active"),
        ("NO_TOOL\n", "install the SIPL sample tools"),
    ],
)
def test_detection_stops_before_probing_when_the_target_is_not_ready(
    monkeypatch, tmp_path, marker, message
):
    target = Target(FILES, {}, preflight=marker)
    with pytest.raises(deploy_sender.DeployError, match=message):
        detect(monkeypatch, tmp_path, target)
    assert target.probes == []


def test_a_target_with_no_platform_files_fails_loudly(monkeypatch, tmp_path):
    with pytest.raises(deploy_sender.DeployError, match="no platform file"):
        detect(monkeypatch, tmp_path, Target({}, {}))


def test_a_dry_run_prints_the_probe_and_opens_no_hardware(monkeypatch, tmp_path):
    target = Target(FILES, {})
    detect(monkeypatch, tmp_path, target, dry_run=True)
    assert target.probes == [] and target.uploads == {}
    assert any("nvsipl_camera" in script for script in target.commands)


def test_the_deploy_command_line_reaches_detection(monkeypatch, tmp_path, capsys):
    pytest.importorskip("yaml")
    template = tmp_path / "template.yaml"
    template.write_text("sipl: {}\n")
    monkeypatch.setattr(deploy_sender, "repo_root", lambda: Path("/repo"))
    monkeypatch.setattr(
        deploy_sender,
        "git_output",
        lambda root, *args: "" if args[0] == "status" else "abc123def",
    )
    argv = ["user@host", "--dry-run", "deploy", "--with-sipl", "--name", "rel"]
    assert deploy_sender.main([*argv, "--detect-camera-template", str(template)]) == 0
    assert "detecting the camera route" in capsys.readouterr().out
    assert deploy_sender.main(argv) == 0
    assert "detecting the camera route" not in capsys.readouterr().out


# -- the single detection budget and stalled ssh sessions ---------------------------------------------------------


def test_remote_capture_and_remote_fail_with_a_deploy_error_when_the_session_stalls(
    monkeypatch,
):
    seen = []

    def stalled(command, **kwargs):
        seen.append(kwargs.get("timeout"))
        raise deploy_sender.subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(deploy_sender.subprocess, "run", stalled)
    with pytest.raises(deploy_sender.DeployError, match="did not finish within 7 s"):
        deploy_sender.remote_capture("user@host", "true", timeout=7)
    with pytest.raises(deploy_sender.DeployError, match="user@host did not finish"):
        deploy_sender.remote("user@host", "true", False, timeout=7)
    assert seen == [7, 7]


def test_remote_and_remote_capture_pass_no_limit_by_default(monkeypatch):
    seen = []

    def fine(command, **kwargs):
        seen.append(kwargs.get("timeout", "absent"))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(deploy_sender.subprocess, "run", fine)
    deploy_sender.remote_capture("user@host", "true")
    deploy_sender.remote("user@host", "true", False)
    assert seen == [None, None]


def detect_over_ssh(monkeypatch, tmp_path, target, run_hook):
    """Run detect_camera through the real remote()/remote_capture(); only subprocess.run is replaced."""

    def run(command, **kwargs):
        if command[-1].startswith("bash -lc "):
            script = shlex.split(command[-1])[2]
            run_hook(script, kwargs)
            _, output = target.capture("user@host", script)
            return SimpleNamespace(returncode=0, stdout=output, stderr="")
        run_hook(command[-1], kwargs)
        return target.run(command, **kwargs)

    pytest.importorskip("yaml")
    template = tmp_path / "template.yaml"
    template.write_text("sipl: {}\n")
    monkeypatch.setattr(deploy_sender.subprocess, "run", run)
    out = tmp_path / "detected.yaml"
    deploy_sender.detect_camera("user@host", "~/rel/x", template, out, False)
    return out


PROBE_OUTPUTS = {
    INSTALLED_MASK: FRAMES,
    STOCK_MASK: NO_FRAMES,
    "0x0000 0x1000": NO_FRAMES,
}


def test_an_established_but_stalled_ssh_during_a_probe_fails_the_deploy_and_writes_nothing(
    monkeypatch, tmp_path
):
    target = Target(FILES, PROBE_OUTPUTS)

    def hook(script, kwargs):
        if "nvsipl_camera" in script and "flock" in script:
            raise deploy_sender.subprocess.TimeoutExpired(script, kwargs["timeout"])

    with pytest.raises(deploy_sender.DeployError, match="did not finish within"):
        detect_over_ssh(monkeypatch, tmp_path, target, hook)
    assert target.uploads == {} and target.remembered is None
    assert not (tmp_path / "detected.yaml").exists()


def test_every_ssh_call_in_detection_is_bounded_by_the_remaining_budget(
    monkeypatch, tmp_path
):
    target = Target(FILES, PROBE_OUTPUTS)
    limits = []
    detect_over_ssh(
        monkeypatch,
        tmp_path,
        target,
        lambda script, kwargs: limits.append(kwargs.get("timeout")),
    )
    assert limits and all(
        limit is not None and 0 < limit <= deploy_sender.DETECT_BUDGET_SECONDS
        for limit in limits
    )


def test_a_budget_that_runs_out_between_calls_fails_with_ran_out_of_time(
    monkeypatch, tmp_path
):
    now = [1000.0]
    monkeypatch.setattr(
        deploy_sender, "time", SimpleNamespace(monotonic=lambda: now[0])
    )
    target = Target(FILES, PROBE_OUTPUTS)
    plain_capture = target.capture

    def slow_capture(host, script, timeout=None):
        if script.startswith(
            "cat /opt"
        ):  # reading the first platform file eats the budget
            now[0] += deploy_sender.DETECT_BUDGET_SECONDS + 1
        return plain_capture(host, script, timeout)

    target.capture = slow_capture
    with pytest.raises(deploy_sender.DeployError, match="ran out of time"):
        detect(monkeypatch, tmp_path, target)
    assert target.probes == [] and target.uploads == {}


def test_failing_to_remember_the_route_warns_and_still_writes_the_detected_config(
    monkeypatch, tmp_path, capsys
):
    target = Target(FILES, PROBE_OUTPUTS)

    def hook(script, kwargs):
        if script.startswith("cat > ") and "EOF" in script:
            raise deploy_sender.subprocess.TimeoutExpired(script, kwargs["timeout"])

    out = detect_over_ssh(monkeypatch, tmp_path, target, hook)
    captured = capsys.readouterr()
    assert "not remembered" in captured.err and "did not finish" in captured.err
    assert out.is_file() and "camera detected" in captured.out
    assert any("detected-camera.json" in key for key in target.uploads)
