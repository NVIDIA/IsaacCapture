#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build and try argus_sender on a Jetson from this checkout, without activating it.

Run on the desktop:

    deploy_sender.py user@orin check                       read-only: release, camera processes, disk
    deploy_sender.py user@orin discover                    read-only: platform files, tuning files, camera units
    deploy_sender.py user@orin deploy [--with-sipl] [--name NAME] [--replace]
    deploy_sender.py user@orin run --name NAME --config FILE [--seconds N] [--env NAME=VALUE]
    deploy_sender.py user@orin stop                        stop the senders that `run` started
    deploy_sender.py user@orin stop-daemon                 stop nvargus-daemon so SIPL capture can own the cameras
    deploy_sender.py user@orin reset                       restart nvargus-daemon to free a stuck camera
    deploy_sender.py user@orin reboot [--wait S]           reboot the target and wait for it to accept ssh again
    deploy_sender.py user@orin linktest [--mb N]           TCP throughput from the target to this machine

`deploy` copies the committed source of argus_sender (git archive of HEAD) into a new release directory under
~/camera-streamer/releases/ on the target, configures and builds it there and runs the unit tests that need no camera.
It never stops, replaces or starts a service and never opens a camera; a release directory that already exists is
refused rather than overwritten unless `--replace` is given, which stops any sender and deletes that release first.
`reboot` needs passwordless sudo, refuses while a sender started by `run` is alive and returns once ssh answers again. `run` starts a built release for a bounded time with a config from this machine and
opens the cameras; it prints a note, and does not stop anything, if another camera process is running. `run` succeeds when the
sender ends at its time limit and fails with the sender's own exit status otherwise; `deploy` fails if any unit test fails.
The remaps are Git LFS files: `deploy` copies them as LFS pointers when Git LFS is not set up here or
GIT_LFS_SKIP_SMUDGE=1 is set. It names those files and goes on, because the build and the unit tests do not read them;
a config that names such a remap fails to start, and the sender's error says that the file is a Git LFS pointer.
`stop-daemon` stops nvargus-daemon (it returns at boot and holds the cameras that SIPL capture needs free); it is a no-op
when the daemon is already stopped, never disables or uninstalls it, and refuses while a sender started by `run` is alive.
`reset` also changes the target's state: it needs passwordless sudo there, refuses while a sender started
by `run` is alive, and otherwise restarts nvargus-daemon.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera_detect  # noqa: E402  (a sibling module, found through the line above)

RELEASES = "~/camera-streamer/releases"
# The uploaded config sits beside the shipped ones, so a path in it that is relative to the config file (the remaps)
# resolves inside the release.
RUN_CONFIG = "src/configs/run-config.yaml"
SIPL_ROOT = "/usr/src/jetson_sipl_api/sipl"
SOURCE_ROOT = "examples/camera_streamer/argus_sender"
# The SHW5G head camera's platform file ships in the release; the driver and tuning files are system-wide.
# Release-local files written by camera detection; `run` and the launcher read them, never an older deploy's.
DETECTED_CONFIG = "detected-sender.yaml"
DETECTED_EVIDENCE = "detected-camera.json"
LAST_ROUTE = "~/camera-streamer/last-detected-route.json"
PROBE_LOCK = "/tmp/egocap-camera-probe.lock"
PROBE_SECONDS = 10
PROBE_LIMIT_SECONDS = 40
DETECT_BUDGET_SECONDS = 240
SIPL_PLATFORM_FILE = "shw5g_csi_cd.json"
SIPL_PLATFORM_NAME = "SHW5G_2"
SIPL_SYSTEM_FILES = (
    "/usr/lib/nvsipl_drv/libnvuddf_shw5g_cameramodule_library.so",
    "/usr/lib/nvsipl_drv/libnvsipl_qry_vb1940.so",
    "/var/nvidia/nvcam/settings/sipl/SHW5G.nito",
)
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class DeployError(Exception):
    """A failure with a message worth showing as is."""


def ssh_command(target: str, remote: str) -> list[str]:
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target, remote]


def _stalled(target: str, limit: float) -> DeployError:
    return DeployError(
        f"the ssh session to {target} did not finish within {limit:.0f} s"
    )


def remote(
    target: str, script: str, dry_run: bool, timeout: float | None = None
) -> None:
    """Run a bash script on the target; its output goes straight to this terminal.

    With ``timeout`` a session that connects and then stalls fails the call; the script on the target is left to
    its own limits.
    """
    command = ssh_command(target, "bash -lc " + shlex.quote(script))
    if dry_run:
        print("DRY-RUN", shlex.join(command))
        return
    try:
        result = subprocess.run(command, check=False, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise _stalled(target, timeout or 0) from error
    if result.returncode != 0:
        raise DeployError(f"remote command failed with exit code {result.returncode}")


def remote_capture(
    target: str, script: str, timeout: float | None = None
) -> tuple[int, str]:
    """Run a bash script on the target and return its exit status and combined output instead of printing it."""
    try:
        result = subprocess.run(
            ssh_command(target, "bash -lc " + shlex.quote(script)),
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise _stalled(target, timeout or 0) from error
    return result.returncode, result.stdout + result.stderr


def repo_root() -> Path:
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise DeployError("run this inside the IsaacCapture checkout")
    return Path(out.stdout.strip())


def git_output(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def cmd_check(target: str, dry_run: bool) -> None:
    remote(
        target,
        r"""
set -u
echo "host: $(hostname)  kernel: $(uname -r)"
head -1 /etc/nv_tegra_release 2>/dev/null || echo "no /etc/nv_tegra_release: not a Jetson"
echo "--- processes that may own the cameras"
ps -eo pid,etime,cmd | grep -Ei 'nvargus|argus_sender|sipl|camera' | grep -v grep | cut -c1-160 || true
echo "--- SIPL and multimedia packages"
for path in /usr/src/jetson_sipl_api /usr/src/jetson_multimedia_api; do [[ -d "$path" ]] && echo "present: $path" || echo "missing: $path"; done
echo "--- disk"
df -h ~ | tail -1
""",
        dry_run,
    )


def cmd_discover(target: str, dry_run: bool) -> None:
    remote(
        target,
        r"""
set -u
echo "--- SIPL platform configuration candidates"
find /opt /usr/share /var/nvidia ~ -maxdepth 6 \( -iname 'shw5g*.json' -o -iname 'camera-platform*.json' \) 2>/dev/null | head -20
echo "--- NITO tuning files"
ls -la /var/nvidia/nvcam/settings/sipl 2>/dev/null | head -20 || echo "none"
echo "--- camera units (read-only)"
systemctl list-unit-files 2>/dev/null | grep -Ei 'camera|argus|sipl' || echo "none"
systemctl cat camera-argus-sender.service 2>/dev/null | head -30
echo "--- video devices and driver"
ls /dev/video* 2>/dev/null | head; lsmod 2>/dev/null | grep -Ei 'tegra_camera|nvhost_vi|max9296|max96712|sg8a' | head
""",
        dry_run,
    )


def cmd_linktest(target: str, megabytes: int, dry_run: bool) -> None:
    """Measure TCP throughput from the target to this machine, connecting the way the camera stream does.

    The target listens and sends; this machine connects and counts, like camera_receiver and argus_sender.
    """
    import socket
    import time

    port = 5611
    host = target.rsplit("@", 1)[-1]
    sender = (
        "import socket;l=socket.socket();l.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);"
        "l.bind(('0.0.0.0',%d));l.listen(1);l.settimeout(20);c,_=l.accept();b=bytes(1<<20)\n"
        "for _ in range(%d): c.sendall(b)\n"
        "c.close()" % (port, megabytes)
    )
    command = ssh_command(target, f"python3 -c {shlex.quote(sender)}")
    if dry_run:
        print("DRY-RUN", shlex.join(command))
        return
    process = subprocess.Popen(command)
    try:
        connection = None
        for _ in range(40):
            try:
                connection = socket.create_connection((host, port), timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        if connection is None:
            raise DeployError(f"could not connect to {host}:{port}")
        connection.settimeout(60)
        total, start = 0, time.monotonic()
        while True:
            chunk = connection.recv(1 << 20)
            if not chunk:
                break
            total += len(chunk)
        seconds = time.monotonic() - start
    finally:
        process.wait(timeout=30)
    print(
        f"{host} -> this machine: {total / 1e6:.1f} MB in {seconds:.2f} s = {total * 8 / seconds / 1e6:.1f} Mbit/s"
    )


def cmd_stop(target: str, dry_run: bool) -> None:
    """Ask the senders that `run` started (./build/argus_sender --config src/configs/run-config.yaml) to stop (SIGINT, so they drain and free the cameras)."""
    remote(
        target,
        r"""
pids=$(pgrep -f "^\./build/argus_sender --config src/configs/run-config.yaml" || true)
if [[ -z "$pids" ]]; then echo "no sender from ~/camera-streamer/releases is running"; exit 0; fi
echo "signalling: $pids"
kill -INT $pids
for _ in $(seq 1 20); do
    pgrep -f "^\./build/argus_sender --config src/configs/run-config.yaml" >/dev/null || { echo "stopped"; exit 0; }
    sleep 1
done
echo "still running after 20 s; leaving it alone" >&2
exit 1
""",
        dry_run,
    )


def cmd_stop_daemon(target: str, dry_run: bool) -> None:
    """Stop nvargus-daemon so a SIPL sender can open the cameras; it is not disabled and starts again at boot.

    Needs passwordless sudo on the target (`sudo -n`). Succeeds when the daemon is already stopped and fails if it is
    still active afterwards or its state cannot be read. Refuses while a sender started by `run` is alive, because it
    may be using the daemon.
    """
    remote(
        target,
        r"""
state() { systemctl is-active nvargus-daemon.service 2>/dev/null || true; }
stopped() { case "$(state)" in inactive|failed) return 0;; *) return 1;; esac; }
if pgrep -f "^\./build/argus_sender --config src/configs/run-config.yaml" >/dev/null; then
    echo "a sender from ~/camera-streamer/releases is running; run 'stop' first" >&2
    exit 1
fi
if stopped; then echo "nvargus-daemon is not running"; exit 0; fi
sudo -n true || { echo "passwordless sudo is required on the target" >&2; exit 1; }
sudo -n systemctl stop nvargus-daemon.service || { echo "could not stop nvargus-daemon" >&2; exit 1; }
for _ in $(seq 1 20); do
    stopped && { echo "nvargus-daemon stopped"; exit 0; }
    sleep 1
done
echo "nvargus-daemon is still $(state) after 20 s" >&2
exit 1
""",
        dry_run,
    )


def cmd_reset(target: str, dry_run: bool) -> None:
    """Free a camera that will not initialise by restarting nvargus-daemon.

    Needs passwordless sudo on the target (`sudo -n`), so a missing password fails at once instead of hanging. Refuses
    while a sender started by `run` is alive, because restarting the daemon under it would kill its capture.
    """
    remote(
        target,
        r"""
if pgrep -f "^\./build/argus_sender --config src/configs/run-config.yaml" >/dev/null; then
    echo "a sender from ~/camera-streamer/releases is running; run 'stop' first" >&2
    exit 1
fi
sudo -n true || { echo "passwordless sudo is required on the target" >&2; exit 1; }
sudo -n systemctl restart nvargus-daemon.service
for _ in $(seq 1 20); do
    systemctl is-active --quiet nvargus-daemon.service && { echo "nvargus-daemon is active"; exit 0; }
    sleep 1
done
echo "nvargus-daemon did not become active within 20 s" >&2
exit 1
""",
        dry_run,
    )


BOOT_ID_COMMAND = "cat /proc/sys/kernel/random/boot_id"


def _remaining(deadline: float, what: str) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise DeployError(f"timed out before {what}")
    return left


def _boot_id(target: str, deadline: float) -> str | None:
    """The target's current boot id, or None if ssh fails, stalls or answers nothing."""
    try:
        result = subprocess.run(
            ssh_command(target, BOOT_ID_COMMAND),
            check=False,
            capture_output=True,
            text=True,
            timeout=min(30.0, max(deadline - time.monotonic(), 1.0)),
        )
    except subprocess.TimeoutExpired:
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def cmd_reboot(target: str, wait_s: int, dry_run: bool) -> None:
    """Reboot the target to clear cameras the driver will not release, then wait for a new boot to accept ssh.

    Needs passwordless sudo on the target (`sudo -n`). Refuses while a sender started by `run` is alive.
    `wait_s` bounds the whole command; recovery needs a boot id different from the one before the reboot.
    """
    deadline = time.monotonic() + wait_s
    remote(
        target,
        r"""
if pgrep -f "^\./build/argus_sender --config src/configs/run-config.yaml" >/dev/null; then
    echo "a sender from ~/camera-streamer/releases is running; run 'stop' first" >&2
    exit 1
fi
sudo -n true || { echo "passwordless sudo is required on the target" >&2; exit 1; }
""",
        dry_run,
        timeout=None if dry_run else _remaining(deadline, "the pre-check"),
    )
    if dry_run:
        print("DRY-RUN", shlex.join(ssh_command(target, BOOT_ID_COMMAND)))
        print("DRY-RUN", shlex.join(ssh_command(target, "sudo -n systemctl reboot")))
        return
    old_boot = _boot_id(target, deadline)
    if old_boot is None:
        raise DeployError(
            f"could not read the boot id on {target}; refusing to reboot without a way to see the new boot"
        )
    # The connection drops as the target goes down, so the exit status of this command says nothing.
    try:
        subprocess.run(
            ssh_command(target, "sudo -n systemctl reboot"),
            check=False,
            timeout=_remaining(deadline, "the reboot request"),
        )
    except subprocess.TimeoutExpired:
        # A reboot request that hangs as the connection drops is expected; the boot id below decides success.
        pass
    print(f"==> waiting up to {wait_s} s for {target} to come back", flush=True)
    # Still up for the first seconds of shutdown; the boot id below tells that apart from the new boot.
    time.sleep(min(20, max(deadline - time.monotonic(), 0)))
    answered_old = False
    while time.monotonic() < deadline:
        boot = _boot_id(target, deadline)
        if boot is not None and boot != old_boot:
            print("target is back", flush=True)
            return
        answered_old = answered_old or boot == old_boot
        time.sleep(min(5, max(deadline - time.monotonic(), 0)))
    reason = (
        "it is still on the old boot, so the reboot did not happen"
        if answered_old
        else "it did not accept ssh"
    )
    raise DeployError(
        f"{target} did not come back on a new boot within {wait_s} s: {reason}"
    )


def cmd_run(
    target: str,
    name: str,
    config: Path | None,
    seconds: int,
    env: list[str],
    dry_run: bool,
    verbose: bool = False,
) -> None:
    """Run a deployed release for a bounded time, in the foreground, with a config from this machine."""
    if not NAME.fullmatch(name):
        raise DeployError(f"release name {name!r} is not a plain file name")
    if config is not None and not config.is_file():
        raise DeployError(f"{config} is not a file")
    directory = f"{RELEASES}/{name}"
    for item in env:
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*=[A-Za-z0-9_.:/-]*", item):
            raise DeployError(f"--env {item!r} is not NAME=VALUE with a plain value")
    env_prefix = "env " + " ".join(env) + " " if env else ""
    verbose_flag = " --verbose" if verbose else ""
    guard = f"""
set -e
d={directory}
[[ -x $d/build/argus_sender ]] || {{ echo "no built sender in $d" >&2; exit 1; }}
# Taking the cameras is intended; say who else may hold them, but do not stop anything.
if systemctl is-active --quiet camera-argus-sender.service 2>/dev/null; then
    echo "note: camera-argus-sender.service is active and may hold the cameras" >&2
fi
if pgrep -x argus_sender >/dev/null; then
    echo "note: another camera process is running" >&2
fi
"""
    if config is None:
        # No config given: run what this release's own detection wrote, never an older deploy's file.
        remote(
            target,
            f'set -e; d={directory}; [[ -f $d/{DETECTED_CONFIG} ]] || {{ echo "no {DETECTED_CONFIG} in $d; deploy it with camera detection or pass --config" >&2; exit 1; }}; cp $d/{DETECTED_CONFIG} $d/{RUN_CONFIG}',
            dry_run,
        )
    else:
        upload = ssh_command(target, f"cat > {directory}/{RUN_CONFIG}")
        if dry_run:
            print("DRY-RUN", shlex.join(upload), "<", config)
        else:
            with config.open("rb") as handle:
                if subprocess.run(upload, stdin=handle, check=False).returncode != 0:
                    raise DeployError("uploading the config failed")
    remote(
        target,
        guard
        + f"""
cd $d
# SIGINT first: the sender drains its encoder and returns every camera buffer on SIGINT/SIGTERM.
status=0
started=$(cut -d' ' -f1 /proc/uptime)
{env_prefix}timeout --signal=INT --kill-after=15 {seconds} ./build/argus_sender --config {RUN_CONFIG}{verbose_flag} || status=$?
elapsed=$(awk -v s="$started" -v e="$(cut -d' ' -f1 /proc/uptime)" 'BEGIN {{ printf "%d", e - s }}')
# errexit off for the rest: a login shell also runs the target's logout files on exit, and a failing last command in
# one would otherwise replace the exit status chosen here.
set +e
# timeout's timer follows the wall clock, so a forward step of this host's clock (for example from a chrony restart)
# makes it exit 124 early. Elapsed time comes from /proc/uptime, which a step does not move: 124 means the time limit
# only if the run lasted about that long.
if [[ $status -eq 124 ]]; then
    if (( elapsed + 2 >= {seconds} )); then echo "sender stopped at its {seconds} s time limit"; exit 0; fi
    echo "sender was stopped after $elapsed s, before its {seconds} s limit (the wall clock stepped or timeout was signalled)" >&2
    exit 124
fi
# Any other nonzero status is the sender's own and fails the run.
if [[ $status -ne 0 ]]; then echo "sender exited with status $status" >&2; exit $status; fi
""",
        dry_run,
    )


def _probe_script(route: camera_detect.Route) -> str:
    """One bounded vendor RAW capture of a route, headless, under an exclusive lock so two probes never overlap."""
    return f"""
exec 9>{PROBE_LOCK}
flock -n 9 || {{ echo "the camera probe lock is held; the camera is busy"; exit 3; }}
command -v nvsipl_camera >/dev/null || {{ echo "nvsipl_camera: command not found"; exit 127; }}
# SIGINT first so the tool returns its camera buffers before it exits.
timeout --signal=INT --kill-after=10 {PROBE_LIMIT_SECONDS} nvsipl_camera -t {shlex.quote(route.platform_path)} \\
    -c {shlex.quote(route.config_name)} -m "{route.tool_mask()}" -H -s -Z -012R -r {PROBE_SECONDS} -v 4 2>&1
echo "__EXIT=$?"
"""


def _left(deadline: float, what: str) -> float:
    """Seconds of the detection budget that remain; running out of it fails the deploy."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise DeployError(f"camera detection ran out of time before {what}")
    return left


def detect_camera(
    target: str,
    directory: str,
    template: Path,
    detected_out: Path | None,
    dry_run: bool,
) -> None:
    """Find the route the head camera is attached to by capturing RAW frames, and write the sender config for it.

    Candidates are the single-module routes declared by the platform files on the target, the release's own file
    first. A route is chosen only when it completes frames; anything else fails the deploy with the evidence, so
    `run` can never start from a stale or guessed profile.
    """
    try:
        import yaml  # a sender profile is YAML; the rest of this script needs no third-party package
    except ImportError as error:
        raise DeployError(
            "camera detection needs PyYAML to write the sender profile"
        ) from error
    if not template.is_file():
        raise DeployError(f"{template} is not a file")
    print("==> detecting the camera route", flush=True)
    stale = f"rm -f {directory}/{DETECTED_CONFIG} {directory}/{DETECTED_EVIDENCE}"
    if dry_run:
        remote(target, stale, True)
        route = camera_detect.Route("<platform file>", "<config>", "<module>", 0, 2, 2)
        remote(target, _probe_script(route), True)
        return
    deadline = time.monotonic() + DETECT_BUDGET_SECONDS
    remote(
        target, stale, False, timeout=_left(deadline, "clearing the previous detection")
    )

    _, text = remote_capture(
        target,
        f"""
pgrep -x -a 'argus_sender|nvsipl_camera' >/dev/null && echo "BUSY_PROCESS"
systemctl is-active --quiet nvargus-daemon.service 2>/dev/null && echo "DAEMON_ACTIVE"
command -v nvsipl_camera >/dev/null || echo "NO_TOOL"
find {directory}/src/configs /opt /usr/share /var/nvidia ~ -maxdepth 6 \\( -iname 'shw5g*.json' -o -iname 'camera-platform*.json' \\) 2>/dev/null
cat {LAST_ROUTE} 2>/dev/null | tr -d '\\n' | sed 's/^/LAST=/'; echo
""",
        timeout=_left(deadline, "listing the platform files"),
    )
    if "BUSY_PROCESS" in text:
        raise DeployError("another camera process is running; stop it and deploy again")
    if "DAEMON_ACTIVE" in text:
        raise DeployError(
            "nvargus-daemon is active and holds the cameras; run 'stop-daemon' first"
        )
    if "NO_TOOL" in text:
        raise DeployError(camera_detect.ADVICE[camera_detect.Outcome.TOOL_MISSING])
    paths = [
        line.strip()
        for line in text.splitlines()
        if line.strip().endswith(".json") and line.startswith("/")
    ]
    preferred = None
    for line in text.splitlines():
        if line.startswith("LAST="):
            try:
                last = json.loads(line[5:])
                preferred = (
                    last["config"],
                    last["module"],
                    int(last["transport_index"]),
                    int(last["link_index"]),
                )
            except (ValueError, KeyError, TypeError):
                preferred = None
    routes, digests = [], {}
    for path in dict.fromkeys(paths):
        read_status, body = remote_capture(
            target,
            f"cat {shlex.quote(path)}",
            timeout=_left(deadline, f"reading {path}"),
        )
        if read_status != 0:
            continue
        digests[path] = camera_detect.file_digest(body)
        routes += camera_detect.routes_from_platform(path, body)
    candidates = camera_detect.distinct_routes(routes, preferred)
    if not candidates:
        raise DeployError("no platform file on the target declares a camera route")

    results = []
    for route in candidates:
        if time.monotonic() >= deadline:
            raise DeployError(
                f"camera detection ran out of time after {len(results)} of {len(candidates)} routes"
            )
        print(
            f"    probing {route.config_name} link {route.link_index} on deserializer {route.transport_index}"
            f" ({route.platform_path})",
            flush=True,
        )
        # A probe is bounded on the target by its own timeout; the local limit is what remains of the budget.
        exit_status, output = remote_capture(
            target, _probe_script(route), timeout=_left(deadline, "the next probe")
        )
        marker = re.search(r"__EXIT=(\d+)", output)
        result = camera_detect.classify_probe(
            output, int(marker.group(1)) if marker else exit_status
        )
        results.append((route, result))
        print(f"      {result.outcome.value}: {result.frames} frames", flush=True)
    try:
        chosen = camera_detect.choose(results)
    except LookupError as error:
        raise DeployError(str(error)) from error
    result = next(r for route, r in results if route == chosen)
    merged = camera_detect.merge_template(yaml.safe_load(template.read_text()), chosen)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )
    record = camera_detect.evidence(
        chosen, result, digests.get(chosen.platform_path, ""), timestamp
    )
    config_text = yaml.safe_dump(merged, sort_keys=False)
    # Written under a temporary name and renamed, so a reader never sees half a file.
    for name, content in (
        (DETECTED_CONFIG, config_text),
        (DETECTED_EVIDENCE, json.dumps(record, indent=2) + "\n"),
    ):
        limit = _left(deadline, f"writing {name}")
        try:
            upload = subprocess.run(
                ssh_command(
                    target,
                    f"cat > {directory}/.{name}.tmp && mv {directory}/.{name}.tmp {directory}/{name}",
                ),
                input=content,
                text=True,
                check=False,
                timeout=limit,
            )
        except subprocess.TimeoutExpired as error:
            raise _stalled(target, limit) from error
        if upload.returncode != 0:
            raise DeployError(f"writing {name} on the target failed")
    try:
        remote_capture(
            target,
            f"cat > {LAST_ROUTE} <<'EOF'\n{json.dumps(_last_route(chosen))}\nEOF",
            timeout=_left(deadline, "remembering the route"),
        )
    except DeployError as error:
        # The remembered route only orders the next probe; losing it does not undo a completed detection.
        print(
            f"warning: the detected route was not remembered: {error}",
            file=sys.stderr,
            flush=True,
        )
    if detected_out is not None:
        detected_out.write_text(config_text)
    print(
        f"==> camera detected: {chosen.config_name} link {chosen.link_index} on deserializer {chosen.transport_index},"
        f" {result.frames} RAW frames, {camera_detect.measured_fps(result) or 'unknown'} fps",
        flush=True,
    )


def _last_route(route: camera_detect.Route) -> dict:
    """The remembered route, probed first next time."""
    return {
        "config": route.config_name,
        "module": route.module_name,
        "transport_index": route.transport_index,
        "link_index": route.link_index,
    }


def cmd_show_detected(target: str, name: str, dry_run: bool) -> None:
    """Print the release's detected sender config, so a launcher reusing the release reads exactly that file."""
    if not NAME.fullmatch(name):
        raise DeployError(f"release name {name!r} is not a plain file name")
    remote(
        target,
        f'f={RELEASES}/{name}/{DETECTED_CONFIG}; [[ -f $f ]] || {{ echo "no detected config in {name}; deploy it first" >&2; exit 1; }}; cat $f',
        dry_run,
    )


def cmd_deploy(
    target: str,
    with_sipl: bool,
    name: str | None,
    dry_run: bool,
    replace: bool = False,
    detect_template: Path | None = None,
    detected_out: Path | None = None,
) -> None:
    root = repo_root()
    if git_output(root, "status", "--porcelain", "--", SOURCE_ROOT):
        raise DeployError(
            f"{SOURCE_ROOT} has uncommitted changes; commit them (the release is a git archive of HEAD)"
        )
    commit = git_output(root, "rev-parse", "--short=9", "HEAD")
    release = name or commit
    if not NAME.fullmatch(release):
        raise DeployError(f"release name {release!r} is not a plain file name")
    directory = f"{RELEASES}/{release}"

    if replace:
        # Only the release directory is deleted, after any sender is stopped so no running binary is pulled away.
        cmd_stop(target, dry_run)
        remote(target, f"rm -rf {directory}", dry_run)
    print(f"==> [1/3] preparing {directory} on {target} (commit {commit})", flush=True)
    remote(
        target,
        f'set -e; d={directory}; [[ ! -e $d ]] || {{ echo "release $d already exists" >&2; exit 1; }}; mkdir -p $d/src',
        dry_run,
    )

    print("==> [2/3] copying the committed source", flush=True)
    archive = ["git", "-C", str(root), "archive", "--format=tar", f"HEAD:{SOURCE_ROOT}"]
    extract = ssh_command(target, f"tar -x -C {directory}/src")
    if dry_run:
        print("DRY-RUN", shlex.join(archive), "|", shlex.join(extract))
    else:
        producer = subprocess.Popen(archive, stdout=subprocess.PIPE)
        consumer = subprocess.run(extract, stdin=producer.stdout, check=False)
        producer.stdout.close()
        archived = producer.wait()
        if archived != 0 or consumer.returncode != 0:
            message = "copying the source failed"
            # A positive status is git's own failure; a negative one is the pipe closing under it.
            if archived > 0:
                message += (
                    "; if Git LFS could not fetch the remap files, deploying under a new --name with"
                    " GIT_LFS_SKIP_SMUDGE=1 set copies their pointers instead, which is enough for a config that"
                    " names no remap"
                )
            raise DeployError(message)

    # Without Git LFS set up here, or with GIT_LFS_SKIP_SMUDGE=1, `git archive` writes pointer text in place of the
    # remap files. The build and the unit tests do not read them, so this only names them; the sender's own error
    # names a pointer when a config needs one.
    remote(
        target,
        f"""
bad=$(find {directory}/src -name '*.remap' -print0 | xargs -0 -r grep -l -a -F 'version https://git-lfs.github.com/spec/v1' || true)
if [[ -n "$bad" ]]; then
    echo "note: these remap files are Git LFS pointers, not data; a config that names one of them will fail to start, and the sender's error will say so. To run one, run 'git lfs install && git lfs pull' here and deploy again under a new --name:" >&2
    echo "$bad" >&2
fi
""",
        dry_run,
    )

    print("==> [3/3] configuring, building and testing on the target", flush=True)
    options = "-DCMAKE_BUILD_TYPE=Release -DDISABLE_MULTIPROCESS=ON"
    if with_sipl:
        options += f" -DWITH_SIPL=ON -DSIPL_ROOT={SIPL_ROOT}"
    remote(
        target,
        f"""
set -e
cd {directory}
cmake -S src -B build {options} -DBUILD_TESTING=ON
cmake --build build -j "$(nproc)"
# Only the tests that need no camera; ctest does not open any device. A failing test fails the deploy.
(cd build && ctest --output-on-failure)
echo "built and tested: {directory}/build/argus_sender  (not activated, no camera opened)"
""",
        dry_run,
    )
    if with_sipl:
        # The release carries the platform file; the camera module drivers and the tuning file it needs are
        # system-wide, not part of a release. Check, read-only, that they are present and that SIPL accepts the file.
        print(
            "==> checking the SIPL platform file and system prerequisites", flush=True
        )
        remote(
            target,
            f"""
set -e
cd {directory}
for f in {" ".join(SIPL_SYSTEM_FILES)}; do
    [[ -e $f ]] || {{ echo "missing $f: the SHW5G SIPL camera module driver and tuning file, from the camera vendor's SIPL driver package, must be installed on the target (see deploy/README.md, SIPL system prerequisites)" >&2; exit 1; }}
done
command -v nvsipl_query >/dev/null || {{ echo "nvsipl_query is not installed on the target" >&2; exit 1; }}
query=$(nvsipl_query -t src/configs/{SIPL_PLATFORM_FILE} -c {SIPL_PLATFORM_NAME}) \\
    && grep -q "Resolution: 2560x1984" <<<"$query" \\
    || {{ echo "SIPL does not accept src/configs/{SIPL_PLATFORM_FILE} for {SIPL_PLATFORM_NAME}" >&2; exit 1; }}
echo "SIPL accepts src/configs/{SIPL_PLATFORM_FILE} ({SIPL_PLATFORM_NAME})"
""",
            dry_run,
        )
    if detect_template is not None:
        if not with_sipl:
            raise DeployError("camera detection needs --with-sipl")
        detect_camera(target, directory, detect_template, detected_out, dry_run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="user@host of the Jetson")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="read-only look at the target")
    sub.add_parser("discover", help="read-only: SIPL platform files and existing units")
    sub.add_parser(
        "stop", help="stop the senders started from ~/camera-streamer/releases"
    )
    sub.add_parser(
        "stop-daemon", help="stop nvargus-daemon so SIPL capture can own the cameras"
    )
    sub.add_parser("reset", help="restart nvargus-daemon to free a stuck camera")
    link = sub.add_parser("linktest", help="TCP throughput from the target to this PC")
    link.add_argument("--mb", type=int, default=32, help="megabytes to send")
    run = sub.add_parser("run", help="run a deployed release for a bounded time")
    run.add_argument("--name", required=True, help="release directory name")
    run.add_argument(
        "--config",
        type=Path,
        help="sender config to upload (default: the release's detected-sender.yaml)",
    )
    run.add_argument("--seconds", type=int, default=60, help="stop after this long")
    run.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="environment variable for the sender (repeatable)",
    )
    run.add_argument(
        "--verbose",
        action="store_true",
        help="run the sender with --verbose (per-second delivered frame rates)",
    )
    deploy = sub.add_parser("deploy", help="copy, build and test; never activates")
    deploy.add_argument(
        "--with-sipl", action="store_true", help="also build the SIPL backend"
    )
    deploy.add_argument("--name", help="release directory name (default: commit)")
    deploy.add_argument(
        "--replace",
        action="store_true",
        help="delete an existing release of that name first",
    )
    deploy.add_argument(
        "--detect-camera-template",
        type=Path,
        help="sender profile to use as the template; detect the camera route and write detected-sender.yaml",
    )
    deploy.add_argument(
        "--detected-out",
        type=Path,
        help="also write the detected sender profile to this local file",
    )
    show = sub.add_parser(
        "show-detected", help="print a release's detected sender config"
    )
    show.add_argument("--name", required=True, help="release directory name")
    reboot = sub.add_parser("reboot", help="reboot the target and wait for ssh")
    reboot.add_argument(
        "--wait", type=int, default=300, help="seconds to wait for it to return"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the commands instead of running"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            cmd_check(args.target, args.dry_run)
        elif args.command == "stop":
            cmd_stop(args.target, args.dry_run)
        elif args.command == "stop-daemon":
            cmd_stop_daemon(args.target, args.dry_run)
        elif args.command == "reset":
            cmd_reset(args.target, args.dry_run)
        elif args.command == "show-detected":
            cmd_show_detected(args.target, args.name, args.dry_run)
        elif args.command == "reboot":
            cmd_reboot(args.target, args.wait, args.dry_run)
        elif args.command == "linktest":
            cmd_linktest(args.target, args.mb, args.dry_run)
        elif args.command == "run":
            cmd_run(
                args.target,
                args.name,
                args.config,
                args.seconds,
                args.env,
                args.dry_run,
                args.verbose,
            )
        elif args.command == "discover":
            cmd_discover(args.target, args.dry_run)
        else:
            cmd_deploy(
                args.target,
                args.with_sipl,
                args.name,
                args.dry_run,
                args.replace,
                args.detect_camera_template,
                args.detected_out,
            )
    except DeployError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
