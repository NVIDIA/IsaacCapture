# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""By hand, with a GPU and no camera: the camera reader on real shared GPU memory.

    python tests/python/examples/template_agent/gpu_check.py --camera-streamer <folder>

Process 1 is the camera streamer's real publishing class with CuPy. Process 2, this one,
is the template's `Cameras`. One line per step; the first step that fails ends the check.
Not a pytest file. Nothing is written into the camera streamer's folder.
"""

import argparse
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from importlib import util
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from repo_paths import repo_root  # noqa: E402

EXAMPLE = str(repo_root() / "examples" / "template_agent" / "python")
sys.path.insert(0, EXAMPLE)
PYTHONPATH = os.pathsep.join(filter(None, [EXAMPLE, os.environ.get("PYTHONPATH")]))
ENVIRONMENT = os.environ | {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": PYTHONPATH}
SIZES = {"cam0": (320, 180), "cam1": (320, 180), "cam2": (640, 360)}


def step(text: str, wrong: str = "") -> None:
    """Print the line of one step; `wrong` says what failed and ends the check."""
    print(
        f"{'FAILED' if wrong else 'ok    '} {text}{wrong and ': ' + wrong}", flush=True
    )
    if wrong:
        raise SystemExit(1)


def one_command(*options: str, limit_s: float = 120.0) -> tuple[int, str]:
    """Run the template's one command for five seconds: its exit code and its output.

    The command gets a process group of its own, which is ended with it: the Teleop
    Session Server and the robot app it started do not outlive a command that is cut.
    """
    command = [sys.executable, "-m", "isaaccapture_examples.template_agent"]
    command += ["--duration-s", "5", *options]
    pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
    process = subprocess.Popen(
        command, env=ENVIRONMENT, start_new_session=True, **pipes
    )
    try:
        output, _ = process.communicate(timeout=limit_s)
        return process.returncode, output
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()


def publish(streamer: Path, socket_path: str) -> None:
    """Process 1: three streams of six NV12 slots, 15 camera frames a second each.

    Each camera frame fills its slot with its number (modulo 256). A line on standard
    input makes cam2 again at 1280x720; the end of standard input ends the process.
    """
    import cupy

    path = streamer / "camera_receiver" / "cuda_ipc.py"
    spec = util.spec_from_file_location("camera_streamer_cuda_ipc", path)
    sys.modules[spec.name] = module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    publisher_class = module.CudaIpcFramePublisher
    publisher = publisher_class(socket_path, "gpu_check", dynamic_streams=True)
    buffers, kept = {}, []  # kept: memory a reader may still have open

    def register(name: str, width: int, height: int) -> None:
        kept.append(buffers.get(name))
        shape = (height * 3 // 2, width)
        buffers[name] = [cupy.empty(shape, dtype=cupy.uint8) for _ in range(6)]
        gpu_id = cupy.cuda.Device().id
        publisher.register_stream(name, width, height, "nv12", gpu_id, buffers[name])

    for name, size in SIZES.items():
        register(name, *size)
    publisher.start()
    number = 0
    try:
        while True:
            if select.select([sys.stdin], [], [], 1 / 15)[0]:
                if not sys.stdin.readline():
                    return
                publisher.unregister_stream("cam2")
                register("cam2", 1280, 720)
                publisher.streams_changed()
            number += 1
            for name, slots in buffers.items():
                slots[number % 6].fill(number % 256)
                cupy.cuda.get_current_stream().synchronize()
                metadata = {"session_id": os.getpid(), "sender_wall_clock": "realtime"}
                metadata["sender_tcp_enqueue_ns"] = time.time_ns()
                metadata["receiver_rx_payload_done_mono_ns"] = time.monotonic_ns()
                publisher.publish(name, number % 6, 1, number, time.time_ns(), metadata)
    finally:
        publisher.stop()


def read(reader, count: int, sizes: dict, limit_s: float) -> str:
    """Check `count` camera frames of each stream; what is wrong, or "" when all agree."""
    import cupy

    seen, checked, end = {}, dict.fromkeys(sizes, 0), time.monotonic() + limit_s
    while min(checked.values()) < count:
        if time.monotonic() > end:
            return (
                f"only {checked} camera frames in {limit_s} s; {sorted(reader._said)}"
            )
        for name, frame in reader.newest().items():
            size = (frame.width, frame.height)
            if sizes.get(name) != size or seen.get(name) == frame.sequence:
                continue
            seen[name] = frame.sequence
            if frame.gpu is None:
                return f"{name} carries no picture; {sorted(reader._said)}"
            host, brightness = cupy.asnumpy(frame.gpu), frame.brightness()
            if time.monotonic_ns() - frame.received_ws_mono_ns > 250_000_000:
                continue  # read too late: the slot may hold a later camera frame
            want = frame.sequence % 256
            found = (host.shape, int(host[0, 0]), brightness)
            if found != ((size[1] * 3 // 2, size[0]), want, want):
                return f"{name} camera frame {frame.sequence} gave {found}"
            checked[name] += 1
        time.sleep(0.005)
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera-streamer", required=True, metavar="DIR")
    parser.add_argument("--publish", metavar="SOCKET", help="Run as process 1.")
    args = parser.parse_args()
    streamer = Path(args.camera_streamer).resolve()
    if args.publish:
        return publish(streamer, args.publish)

    import cupy
    import isaaccapture  # noqa: F401
    import numpy
    from isaaccapture_examples.template_agent.cameras import Cameras

    versions = f"cupy {cupy.__version__}, numpy {numpy.__version__}"
    step(f"1 one Python imports isaaccapture beside {versions}")
    code, output = one_command()
    step(
        "2 the one command reads robot state in this Python", output[-600:] * bool(code)
    )

    with tempfile.TemporaryDirectory(prefix="ta_") as folder:
        socket_path, ages = f"{folder}/cameras.sock", Path(folder) / "ages.jsonl"
        process_1 = [sys.executable, __file__, "--camera-streamer", str(streamer)]
        process_1 += ["--publish", socket_path]

        def start() -> subprocess.Popen:
            pipe = subprocess.PIPE
            return subprocess.Popen(process_1, env=ENVIRONMENT, stdin=pipe, text=True)

        publisher, reader = start(), Cameras(socket_path)
        try:
            wrong = read(reader, 200, SIZES, 90.0)
            step("3 200 camera frames of each of three streams agree", wrong)
            publisher.stdin.write("again\n")
            publisher.stdin.flush()
            wrong = read(reader, 30, SIZES | {"cam2": (1280, 720)}, 30.0)
            step("4 cam2 made again at 1280x720: its epoch is followed", wrong)
            publisher.stdin.close()
            publisher.wait(30)
            end = time.monotonic() + 5.0
            while reader.newest() and time.monotonic() < end:
                time.sleep(0.02)
            wrong = "camera frames are still handed out" * bool(reader.newest())
            step("5 process 1 ended: newest() returns {}", wrong)
            publisher = start()
            wrong = read(reader, 30, SIZES, 60.0)
            step("6 process 1 started again: camera frames are read again", wrong)
            reader.close()
            options = ("--cameras", socket_path, "--ages-file", str(ages))
            code, output = one_command(*options)
            lines = ages.read_text().splitlines() if ages.exists() else []
            applied = [line for line in map(json.loads, lines) if line.get("applied")]
            aged = [a for a in applied if all(f"{name}_age_s" in a for name in SIZES)]
            status = [line for line in output.splitlines() if "brightness" in line][-1:]
            print(f"       the harness's last status line: {status}", flush=True)
            found = (
                f"exit {code}; {len(aged)} of {len(applied)} applied ACTIONs have them"
            )
            passed = code == 0 and applied and aged == applied
            passed = passed and status and "None" not in status[0]
            text = (
                "7 the one command with --cameras: three camera ages and brightnesses"
            )
            step(text, "" if passed else found)
        finally:
            reader.close()
            publisher.terminate()
            publisher.wait(30)
    print("All steps passed.")


if __name__ == "__main__":
    main()
