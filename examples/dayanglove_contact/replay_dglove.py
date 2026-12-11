# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay recorded logical sensors through DGlove native inference and UDP output."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


@dataclass(frozen=True)
class RecordedTrial:
    key: str
    pose_id: str
    timestamps: np.ndarray
    back_adc: np.ndarray
    palm_adc: np.ndarray


class RecordedGloveSource:
    """Load immutable raw logical ADC; stored targets never become inferred poses."""

    def __init__(self, path):
        import h5py

        self.path = Path(path).expanduser().resolve(strict=True)
        self.trials = {}
        with h5py.File(self.path, "r") as recording:
            if int(recording.attrs.get("handedness", 0)) != 2:
                raise ValueError("The bottle demo requires a right-hand recording")
            self.glove_id = str(recording.attrs.get("glove_id", ""))
            self.response_version = str(recording.attrs.get("response_version", ""))
            self.wear = int(recording.attrs.get("wear_number", 0))
            if (
                not self.glove_id
                or not self.response_version
                or not 0 <= self.wear <= 65535
            ):
                raise ValueError(
                    "Recording identity, response version or wear is invalid"
                )
            if not recording.attrs.get("complete", False):
                raise ValueError("Recording is incomplete")
            for key, group in recording["trials"].items():
                timestamps = np.asarray(group["timestamp"], dtype=np.float64)
                back = np.asarray(group["raw_adc"])
                palm = np.asarray(group["raw_palm"])
                count = len(timestamps)
                if (
                    timestamps.shape != (count,)
                    or not count
                    or not np.isfinite(timestamps).all()
                    or np.any(np.diff(timestamps) <= 0)
                ):
                    raise ValueError(f"Invalid timestamps in trial {key}")
                for name, values, channels in (("back", back, 12), ("palm", palm, 210)):
                    if (
                        values.shape != (count, channels)
                        or not np.isfinite(values).all()
                        or np.any(values < 0)
                        or np.any(values > 4095)
                        or np.any(values != np.floor(values))
                    ):
                        raise ValueError(f"Invalid {name} ADC in trial {key}")
                for values in (timestamps, back, palm):
                    values.setflags(write=False)
                self.trials[key] = RecordedTrial(
                    key, str(group.attrs.get("pose_id", "")), timestamps, back, palm
                )
        if not self.trials:
            raise ValueError("Recording contains no trials")

    def select(self, selectors):
        selected = []
        for selector in selectors:
            matches = (
                [self.trials[selector]]
                if selector in self.trials
                else [
                    trial for trial in self.trials.values() if trial.pose_id == selector
                ]
            )
            if len(matches) != 1:
                raise ValueError(
                    f"Trial {selector!r} is absent or ambiguous; use its group key"
                )
            selected.append(matches[0])
        return selected

    def describe(self):
        return {
            "recording": str(self.path),
            "glove_id": self.glove_id,
            "hand": "right",
            "response_version": self.response_version,
            "wear": self.wear,
            "trials": [
                {
                    "key": trial.key,
                    "pose_id": trial.pose_id,
                    "frames": len(trial.timestamps),
                    "duration_seconds": float(
                        trial.timestamps[-1] - trial.timestamps[0]
                    ),
                }
                for trial in self.trials.values()
            ],
        }


class DGloveReplay:
    """Use production authenticated inference, filtering and bounded Protobuf sender."""

    def __init__(self, source, dglove_root):
        root = Path(dglove_root).expanduser().resolve(strict=True)
        source_dir = root / "src"
        if not (source_dir / "dglove" / "model_store.py").is_file():
            raise ValueError("--dglove-root must identify a DGlove source checkout")
        sys.path.insert(0, str(source_dir))
        from dglove import core
        from dglove.model_store import load_for_glove
        from dglove.telemetry import ProtoSender

        if not Path(core.__file__).resolve().is_relative_to(source_dir):
            raise ValueError(
                "An imported DGlove installation conflicts with --dglove-root"
            )
        self.source = source
        self.model, self.model_origin = load_for_glove(
            source.glove_id, 2, response_version=source.response_version
        )
        # Model(None, identity, hand) authenticates the native core and current Release.
        if type(self.model.engine).__module__ != "dglove._native":
            raise RuntimeError(
                "Recorded replay requires DGlove authenticated native inference"
            )
        self.sender = ProtoSender()
        self.frames = 0

    def run(self, trials, *, host, port, rate, speed, cycles, gap, delay, seconds=None):
        if not trials:
            raise ValueError("Select at least one trial")
        self.sender.start(host=host, port=port, rate=rate)
        started = time.perf_counter()
        deadline = math.inf if seconds is None else started + seconds
        due = started + delay
        cycle = 0
        interrupted = False
        try:
            while (cycles == 0 or cycle < cycles) and time.perf_counter() < deadline:
                for trial in trials:
                    kalman = self.model.create_kalman()
                    trial_start = due
                    for index, original_time in enumerate(trial.timestamps):
                        due = (
                            trial_start
                            + float(original_time - trial.timestamps[0]) / speed
                        )
                        if due >= deadline:
                            break
                        remaining = due - time.perf_counter()
                        if remaining > 0:
                            time.sleep(remaining)
                        if time.perf_counter() >= deadline:
                            break
                        # H5 raw_adc is already logical order. Native Model owns model order
                        # and normalization; hardware mapping must not be applied again.
                        filtered = kalman.update(
                            trial.back_adc[index], float(original_time)
                        )
                        result = self.model.predict(filtered)
                        self.frames += 1
                        self.sender.submit(
                            {
                                "glove_id": self.source.glove_id,
                                "handedness": 2,
                                "response_version": self.source.response_version,
                                "frames": self.frames,
                                "sequence": 0,
                                "status": 0,
                                "received_unix_ns": time.time_ns(),
                                "timestamp": time.perf_counter(),
                                "pose": result["pose"],
                                "joints": result["joints"],
                                "raw_palm": trial.palm_adc[index],
                                "pose_valid": True,
                                "pose_source": "model_replay",
                                "simulation": True,
                                "identity_source": "recording",
                                "source_timestamp": float(original_time),
                                "recording_wear": self.source.wear,
                                "replay_loop": cycle,
                                "pose_id": trial.pose_id,
                                "device_sequence_valid": False,
                            }
                        )
                    if time.perf_counter() >= deadline or due >= deadline:
                        break
                    due += gap / speed
                cycle += 1
                if due >= deadline:
                    break
            # ProtoSender.stop intentionally discards pending work; allow its bounded
            # worker to flush the final frame before stopping the sender session.
            time.sleep(0.1)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            self.sender.stop()
        stats = self.sender.stats()
        manifest = self.model.manifest
        return {
            "recording": str(self.source.path),
            "recording_sha256": self._sha256(self.source.path),
            "glove_id": self.source.glove_id,
            "response_version": self.source.response_version,
            "wear": self.source.wear,
            "trials": [trial.key for trial in trials],
            "pose_ids": [trial.pose_id for trial in trials],
            "model_origin": self.model_origin,
            "model_id": manifest.get("model_id"),
            "model_sha256": manifest.get("model_sha256"),
            "inference_engine": type(self.model.engine).__module__,
            "pose_source": "model_replay",
            "input_source": "raw_adc; logical hardware order; fresh production Kalman per trial",
            "elapsed_seconds": time.perf_counter() - started,
            "inferred_frames": self.frames,
            "speed": speed,
            "udp_destination": [host, port],
            "udp_rate_limit_hz": rate,
            "sender": stats,
            "interrupted": interrupted,
        }

    @staticmethod
    def _sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def nonnegative_float(text):
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recording",
        type=Path,
        required=True,
        help="Completed right-hand GloveStudio HDF5 sensor recording",
    )
    parser.add_argument(
        "--dglove-root", type=Path, help="DGlove source checkout with built native core"
    )
    parser.add_argument(
        "--trials",
        nargs="+",
        default=["open", "all_quarter", "all_half", "fist_outside", "open"],
    )
    parser.add_argument("--list-trials", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument(
        "--rate",
        type=int,
        default=100,
        help="Production sender per-hand rate limit, 1..500 Hz",
    )
    parser.add_argument("--speed", type=positive_float, default=1.0)
    parser.add_argument(
        "--cycles", type=int, default=1, help="0 loops until interrupted"
    )
    parser.add_argument(
        "--gap",
        type=nonnegative_float,
        default=0.25,
        help="Compressed inter-trial idle in source seconds",
    )
    parser.add_argument("--start-delay", type=nonnegative_float, default=1.0)
    parser.add_argument(
        "--seconds", type=positive_float, help="Maximum wall time including start delay"
    )
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    if args.cycles < 0:
        parser.error("--cycles must be nonnegative")
    if not 1 <= args.rate <= 500 or not 1 <= args.port <= 65535:
        parser.error("--rate must be 1..500 and --port 1..65535")
    try:
        source = RecordedGloveSource(args.recording)
        if args.list_trials:
            print(json.dumps(source.describe(), indent=2))
            return 0
        if args.dglove_root is None:
            parser.error("--dglove-root is required for authenticated inference")
        replay = DGloveReplay(source, args.dglove_root)
        summary = replay.run(
            source.select(args.trials),
            host=args.host,
            port=args.port,
            rate=args.rate,
            speed=args.speed,
            cycles=args.cycles,
            gap=args.gap,
            delay=args.start_delay,
            seconds=args.seconds,
        )
        if args.summary:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            args.summary.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return 0 if summary["sender"]["sent"] and not summary["sender"]["errors"] else 2
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as exc:
        print(f"DGlove replay: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
