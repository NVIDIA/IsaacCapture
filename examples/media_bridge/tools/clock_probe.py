# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Publish bounded SSH CLOCK_MONOTONIC samples for the experimental native viewer."""

import argparse
from collections import deque
import os
from pathlib import Path
import select
import shlex
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--host-key-alias", help="Previously verified SSH host key name"
    )
    args = parser.parse_args()
    if args.client.startswith("-"):
        parser.error("client cannot start with '-'")
    code = """
import time,sys
boot=14695981039346656037
for b in open('/proc/sys/kernel/random/boot_id','rb').read().strip():
    boot=((boot^b)*1099511628211)&((1<<64)-1)
print(boot,flush=True)
for line in sys.stdin: print(time.monotonic_ns(),flush=True)
"""
    command = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ServerAliveInterval=3",
        "-o",
        "ServerAliveCountMax=2",
        args.client,
        "python3 -u -c " + shlex.quote(code),
    ]
    if args.host_key_alias:
        command[1:1] = ["-o", "HostKeyAlias=" + args.host_key_alias]
    samples = deque(maxlen=16)
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    ) as remote:
        try:
            if not select.select([remote.stdout], [], [], 10)[0]:
                raise RuntimeError("SSH clock probe did not become ready")
            line = remote.stdout.readline().strip()
            if not line.isdecimal():
                raise RuntimeError(
                    "SSH did not return a boot identifier; check login and host-key diagnostics above"
                )
            boot = int(line)
            print(
                "Clock probe ready; keep this process running with the viewer.",
                flush=True,
            )
            while True:
                begin = time.monotonic_ns()
                remote.stdin.write("sample\n")
                remote.stdin.flush()
                if not select.select([remote.stdout], [], [], 3)[0]:
                    raise RuntimeError("Client clock probe timed out")
                line = remote.stdout.readline()
                end = time.monotonic_ns()
                samples.append((begin, end, int(line)))
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w", dir=args.output.parent, delete=False
                    ) as output:
                        temporary = Path(output.name)
                        output.write(f"MB_CLOCK_1 {boot}\n")
                        for sample in samples:
                            output.write(" ".join(map(str, sample)) + "\n")
                    os.replace(temporary, args.output)
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
                time.sleep(0.5)
        except KeyboardInterrupt:
            # Operator shutdown still runs remote-process cleanup below.
            pass
        finally:
            remote.stdin.close()
            try:
                remote.wait(timeout=3)
            except subprocess.TimeoutExpired:
                remote.terminate()
                try:
                    remote.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    remote.kill()
                    remote.wait()


if __name__ == "__main__":
    main()
