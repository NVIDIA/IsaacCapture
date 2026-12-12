# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""Model-resident three-stage EgoHand driver over a queue of videos.

Usage:
    python inference/scripts/run_egohand_three_stage.py --queue queue.json \\
        [--mode thr|proc|serial] [--summary summary.json] [--claim_dir DIR] \\
        [--backbone_compile off|block|whole] [--backbone_bf16_weights] \\
        -- <shared inference arguments>

``queue.json`` has ``{"items": [{"name", "video", "intrinsics", "out_root"}, ...]}``.
Rendering is opt-in (``--save_videos`` or ``--save_images`` after ``--``).
Exit codes: 0 all ok, 3 queue completed with per-item failures, 1 fatal CUDA/runtime
abort, 2 invalid input. See ``inference/inference-v1-mono/pipeline_three_stage.py``
for stage details.
"""

# ruff: noqa: E402
import argparse
import hashlib
import json
import os
import stat
import sys
import tempfile
import time
import traceback
import uuid
from pathlib import Path

T_START = time.time()
T0 = time.perf_counter()

_HERE = Path(__file__).resolve()
PROJECT_ROOT = _HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from inference.hand_detector_2d.configs import validate_detector_config
from inference.media.runtime_profile import get_runtime_profile
from inference.perf.collector import write_json_atomic
from inference.pipeline import pipeline_three_stage as ts
from inference.pipeline.cli import QUEUE_SCOPE
from inference.scripts import run_egohand_inference_pipeline as cli

#: Exit status when the queue ran to the end but some items failed.
EXIT_SOME_ITEMS_FAILED = 3


def parse_driver_args(argv):
    ap = argparse.ArgumentParser(
        description=QUEUE_SCOPE,
        epilog="Pass inference options after --. See --queue queue.json -- --help for those options.",
    )
    try:
        profile = get_runtime_profile()
    except ValueError as exc:
        ap.error(str(exc))
    ap.add_argument(
        "--queue", required=True, help="Queue JSON file listing video items."
    )
    ap.add_argument("--summary", default=None, help="Output summary JSON path.")
    ap.add_argument(
        "--mode",
        choices=("thr", "proc", "serial"),
        default="thr",
        help="Execution mode: thr (threads), proc (3 spawned processes), or serial.",
    )
    ap.add_argument(
        "--claim_dir",
        default=None,
        help="Shared directory for multi-worker exclusive item claiming.",
    )
    ap.add_argument(
        "--soma_videos",
        type=int,
        default=2,
        help="Max in-flight videos between stage 2 and stage 3 (>= 1).",
    )
    ap.add_argument(
        "--prepare_ahead",
        type=int,
        default=1,
        help="Videos stage 1 may prepare ahead of stage 2 (>= 1).",
    )
    ap.add_argument(
        "--crop_workers",
        type=int,
        default=8,
        help="Worker threads for stage 1 hand cropping (>= 1).",
    )
    ap.add_argument(
        "--norm_workers",
        type=int,
        default=4,
        help="Worker threads for stage 2 crop normalization (>= 1).",
    )
    ap.add_argument(
        "--warp_mempool",
        action="store_true",
        help="Enable Warp CUDA memory pool during the run.",
    )
    ap.add_argument(
        "--switch_interval",
        type=float,
        default=None,
        help="Optional sys.setswitchinterval() in seconds (> 0).",
    )
    ap.add_argument(
        "--warm_detector",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm up the detector at startup if it supports warm-up.",
    )
    ap.add_argument(
        "--trim_models",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop unused submodules in proc-mode workers.",
    )
    ap.add_argument(
        "--shm_root",
        default="/dev/shm",
        help="Directory root for proc-mode crop transfer files.",
    )
    ap.add_argument(
        "--backbone_compile",
        choices=ts.BACKBONE_COMPILE_SCOPES if profile.compilation else ("off",),
        default=None,
        help="Compile the DINOv3 backbone with deterministic Inductor options."
        if profile.compilation
        else "This runtime profile does not support compilation.",
    )
    ap.add_argument(
        "--backbone_bf16_weights",
        action="store_true",
        help="Cast DINOv3 Linear/Conv2d weights to bf16 once at load (requires --dtype bfloat16).",
    )
    ap.add_argument(
        "--backbone_warmup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Warm up compiled backbone before starting the queue.",
    )
    ap.add_argument(
        "--inductor_cache_root",
        default=None,
        help="Root directory for versioned TORCHINDUCTOR_CACHE_DIR.",
    )
    if "--" not in argv:
        # Parse first so -h/--help exits 0 with usage text before rejecting missing --.
        ap.parse_args(argv)
        ap.error("missing -- before the pipeline arguments")
    cut = argv.index("--")
    opt = ap.parse_args(argv[:cut])
    for name in ("soma_videos", "prepare_ahead", "crop_workers", "norm_workers"):
        if getattr(opt, name) < 1:
            ap.error(f"--{name} must be >= 1, got {getattr(opt, name)}")
    if opt.switch_interval is not None and not (opt.switch_interval > 0):
        ap.error(f"--switch_interval must be > 0, got {opt.switch_interval}")
    return opt, argv[cut + 1 :]


def check_supported(args) -> None:
    """Reject the pipeline options the three-stage driver does not implement."""
    unsupported = []
    if args.frame_batch_size is not None:
        unsupported.append(
            "--frame_batch_size (use the original pipeline with saved boxes)"
        )
    if not args.device.startswith("cuda"):
        unsupported.append(f"--device {args.device}")
    if unsupported:
        cli.reject_input(
            "run_egohand_three_stage.py does not support: " + ", ".join(unsupported)
        )
    if args.save_crop_overlays:
        if args.perspective_cropping:
            cli.reject_input(
                "--save_crop_overlays requires non-perspective pinhole crops"
            )
        if args.no_save_videos and not args.save_images:
            cli.reject_input(
                "--save_crop_overlays needs --save_images or --save_videos"
            )


def default_summary_path(requests, claim_dir) -> str:
    """Next to the first item's out_root; per process when workers share a queue
    (``--claim_dir``), so they do not overwrite each other's summary."""
    name = (
        f"three_stage_summary_{os.getpid()}_{uuid.uuid4().hex[:12]}.json"
        if claim_dir
        else "three_stage_summary.json"
    )
    return os.path.join(
        os.path.dirname(requests[0].out_root) if requests else ".", name
    )


def _validate_report_paths(opt, args, requests, destinations, summary, detector_inputs):
    """Reports must not replace queue inputs, claim files or per-clip artifacts."""
    reports = {Path(summary).resolve()}
    if args.perf_output:
        if opt.claim_dir:
            raise ValueError(
                "--perf_output cannot be shared with --claim_dir; use per-video perf.json"
            )
        perf = Path(args.perf_output).resolve()
        if perf in reports:
            raise ValueError("--perf_output and --summary must be different files")
        reports.add(perf)

    implicit = {dest / "quality_control.json" for dest in destinations}
    if not args.perf_output:
        implicit.update(dest / "perf.json" for dest in destinations)
    if reports & implicit:
        raise ValueError("Report path conflicts with a per-clip report")
    inputs = [opt.queue, args.bbox_detector_config, args.egohand_ckpt]
    for request in requests:
        inputs.extend([request.video, request.intrinsics])
    for path in inputs:
        if (
            path
            and str(path).endswith("_bbox.json")
            and Path(path).resolve().parent in destinations
        ):
            raise ValueError(f"Detector output would overwrite input {path}")
    protected = reports | implicit
    for path in [*inputs, *detector_inputs]:
        if path and Path(path).resolve() in protected:
            raise ValueError(f"Report path would overwrite input {path}")

    for report in reports:
        if report.is_dir():
            raise ValueError(f"Report path is a directory: {report}")
        if (
            opt.claim_dir
            and report.parent == Path(opt.claim_dir).resolve()
            and report.suffix == ".claim"
        ):
            raise ValueError(f"Report path would overwrite a worker claim: {report}")
        if report in destinations or (
            destinations.intersection(report.parents)
            and (
                report.name.endswith("_bbox.json")
                or report.suffix in {".npz", ".mp4", ".jpg"}
            )
        ):
            raise ValueError(f"Report path conflicts with clip output: {report}")


def load_queue(opt, args, detector_cfg):
    """Resolve per-video calibration and detect conflicting output paths."""
    try:
        with open(opt.queue) as fh:
            items = json.load(fh)["items"]
        if not isinstance(items, list):
            raise ValueError("'items' must be a list")
        requests = []
        destinations = set()
        for i, item in enumerate(items):
            for key in ("name", "video", "out_root"):
                if not isinstance(item[key], str) or not item[key]:
                    raise ValueError(f"items[{i}].{key} must be a non-empty string")
            intrinsics = item.get("intrinsics")
            if intrinsics is not None and (
                not isinstance(intrinsics, str) or not intrinsics.strip()
            ):
                raise ValueError(
                    f"items[{i}].intrinsics must be a non-empty path or null"
                )
            intrinsics = intrinsics or args.intrinsics_json
            if (args.postprocessing_qc or args.perspective_cropping) and not intrinsics:
                raise ValueError(
                    f"QC and perspective crops require items[{i}].intrinsics or --intrinsics_json"
                )
            request = ts.ClipRequest(
                index=i,
                name=item["name"],
                video=item["video"],
                intrinsics=intrinsics,
                out_root=item["out_root"],
            )
            dest = (Path(request.out_root) / Path(request.video).stem).resolve()
            if dest in destinations:
                raise ValueError(f"multiple items would write to {dest}")
            destinations.add(dest)
            requests.append(request)
        summary = opt.summary or default_summary_path(requests, opt.claim_dir)
        detector_inputs = validate_detector_config(
            detector_cfg, [r.video for r in requests]
        )
        _validate_report_paths(
            opt, args, requests, destinations, summary, detector_inputs
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.reject_input(f"Invalid --queue file {opt.queue!r}: {exc}")
    return requests, summary


def exit_status(run_status: str, records: list) -> int:
    """0: every item ok; 3: the queue ran to the end, some items failed;
    1: the run was aborted (CUDA error)."""
    if run_status != "done":
        return cli.EXIT_RUNTIME_ERROR
    if any(record["status"] != "ok" for record in records):
        return EXIT_SOME_ITEMS_FAILED
    return 0


def resolve_backbone_compile(opt, args) -> str:
    """--backbone_compile, or block for the pipeline's --dino_compile."""
    if args.dino_compile and opt.backbone_compile not in (None, "block"):
        cli.reject_input(
            f"--dino_compile (= --backbone_compile block) conflicts with "
            f"--backbone_compile {opt.backbone_compile}"
        )
    if opt.backbone_compile is not None:
        return opt.backbone_compile
    return "block" if args.dino_compile else "off"


def check_bf16_weights_dtype(opt, args) -> None:
    """--backbone_bf16_weights gives the same values only under bf16 autocast."""
    if opt.backbone_bf16_weights and args.dtype != "bfloat16":
        cli.reject_input(
            "--backbone_bf16_weights needs --dtype bfloat16 (got --dtype "
            f"{args.dtype}): the weights only keep their values when the "
            "backbone runs under bf16 autocast"
        )


def check_backbone_compile_supported(scope: str) -> None:
    """Reject a compiled backbone where the runtime profile has no torch.compile
    (the release profile; ``--dino_compile`` is rejected there the same way)."""
    profile = get_runtime_profile()
    if scope != "off" and not profile.compilation:
        cli.reject_input(
            f"--backbone_compile {scope} is unsupported in the {profile.name} "
            "runtime profile"
        )


def code_version() -> dict:
    """Hash of the running egohand/ + inference/ sources and the compiler stack."""
    digest = hashlib.sha256()
    files = 0
    for top in ("egohand", "inference"):
        root = PROJECT_ROOT / top
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            digest.update(rel.encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
            files += 1
    versions = {"torch": torch.__version__}
    try:
        import triton

        versions["triton"] = triton.__version__
    except ImportError:
        versions["triton"] = None
    digest.update(json.dumps(versions, sort_keys=True).encode())
    return {"hash": digest.hexdigest(), "files": files, **versions}


# Environment variable -> (value, torch._inductor.config attribute, attribute
# value) for a compiled backbone; why: pipeline_three_stage.DETERMINISTIC_INDUCTOR_OPTIONS.
COMPILE_ENV = {
    "TORCHINDUCTOR_DYNAMIC_SCALE_RBLOCK": ("0", "dynamic_scale_rblock", False),
    "TORCHINDUCTOR_DETERMINISTIC": ("1", "deterministic", True),
}


def _prepare_cache_tree(parent: Path, uid: int, *private_dirs: Path) -> bool:
    """Check each parent before descending; Inductor loads code from this tree."""
    try:
        for path in (*reversed(parent.parents), parent, *private_dirs):
            try:
                st = path.lstat()
            except FileNotFoundError:
                path.mkdir(mode=0o700, exist_ok=True)
                st = path.lstat()
            if not stat.S_ISDIR(st.st_mode) or st.st_uid not in (0, uid):
                return False
            if path in private_dirs:
                if st.st_uid != uid or st.st_mode & 0o777 != 0o700:
                    return False
            elif st.st_mode & 0o022 and not st.st_mode & stat.S_ISVTX:
                # Shared parents such as /tmp must protect user-owned entries.
                return False
        destination = private_dirs[-1] if private_dirs else parent
        return os.access(destination, os.W_OK | os.X_OK)
    except OSError:
        return False


def _inductor_cache_dirs(requested_root: str | None, code_hash: str) -> tuple[str, str]:
    name = f"egopost_{code_hash[:16]}"
    temp = Path(tempfile.gettempdir())
    if hasattr(os, "geteuid"):
        uid = os.geteuid()
        configured = requested_root or os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        root = (
            Path(os.path.abspath(configured))
            if configured
            else temp / f"torchinductor_uid_{uid}"
        )
        if _prepare_cache_tree(root.parent, uid, root, root / name):
            return str(root), str(root / name)
        if not _prepare_cache_tree(temp, uid):
            temp = Path("/tmp")
            if not _prepare_cache_tree(temp, uid):
                raise PermissionError("No protected temporary directory for Inductor")

    # Never reuse a cache if ownership or permissions could not be verified.
    root = Path(tempfile.mkdtemp(prefix="egopost_inductor_", dir=temp))
    (root / name).mkdir(mode=0o700)
    return str(root), str(root / name)


def setup_compile_env(opt, scope: str) -> dict:
    """Process environment for a compiled backbone (inherited by proc-mode children).

    COMPILE_ENV (also applied to an already imported Inductor config) and a
    TORCHINDUCTOR_CACHE_DIR per code version. Dynamo resets the global
    ``deterministic`` after each traced frame; the backbone compiles get it from
    their options (pipeline_three_stage.DETERMINISTIC_INDUCTOR_OPTIONS).
    """
    config = sys.modules.get("torch._inductor.config")
    config_was_imported = config is not None
    previous = {}
    for var, (value, attr, attr_value) in COMPILE_ENV.items():
        previous[var] = os.environ.get(var)
        os.environ[var] = value
        if config is not None:
            setattr(config, attr, attr_value)

    version = code_version()
    root, cache_dir = _inductor_cache_dirs(opt.inductor_cache_root, version["hash"])
    stamp = os.path.join(cache_dir, "egopost_code_version.json")
    if not os.path.exists(stamp):
        tmp = f"{stamp}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        with open(tmp, "w") as fh:
            json.dump({**version, "created_epoch": time.time()}, fh, indent=1)
        os.replace(tmp, stamp)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    info = {
        "scope": scope,
        "code_version": version,
        "inductor_cache_root": root,
        "inductor_cache_dir": cache_dir,
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR")
        or os.path.join(cache_dir, "triton"),
    }
    for var, (value, _, _) in COMPILE_ENV.items():
        info[var] = value
        info[f"{var}_before"] = previous[var]
    info["inductor_config_imported_before"] = config_was_imported
    return info


def proc_mem() -> dict:
    out = {}
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key, value = line.split(":", 1)
                    out[key.lower() + "_kb"] = int(value.split()[0])
    except OSError:
        # procfs is optional; retain any counters read before it became unavailable.
        pass
    return out


def cuda_mem(device: str | torch.device | None = None) -> dict:
    if not torch.cuda.is_available():
        return {}
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type != "cuda":
        return {}
    return {
        "allocated_mib": torch.cuda.memory_allocated(dev) / 2**20,
        "reserved_mib": torch.cuda.memory_reserved(dev) / 2**20,
        "max_allocated_mib": torch.cuda.max_memory_allocated(dev) / 2**20,
        "max_reserved_mib": torch.cuda.max_memory_reserved(dev) / 2**20,
    }


def main():
    opt, pipeline_cli = parse_driver_args(sys.argv[1:])
    args = cli.parse_pipeline_args(pipeline_cli, epilog=__doc__, require_io=False)
    check_supported(args)
    compile_scope = resolve_backbone_compile(opt, args)
    check_backbone_compile_supported(compile_scope)
    check_bf16_weights_dtype(opt, args)
    if not args.bbox_detector_config:
        cli.reject_input("--bbox_detector_config is required.")
    try:
        detector_cfg = cli._load_detector_config(args.bbox_detector_config)
    except cli.DetectorConfigError as exc:
        cli.reject_input(str(exc))
    requests, summary_path = load_queue(opt, args, detector_cfg)
    cli.check_gpu_visible(args.device)
    backbone_env = (
        setup_compile_env(opt, compile_scope) if compile_scope != "off" else None
    )
    if backbone_env:
        print(
            f"[three_stage] backbone compile {compile_scope}: "
            + " ".join(f"{var}={backbone_env[var]}" for var in COMPILE_ENV)
            + f" TORCHINDUCTOR_CACHE_DIR={backbone_env['inductor_cache_dir']}",
            flush=True,
        )
    if opt.switch_interval:
        sys.setswitchinterval(opt.switch_interval)
    hands = ["left", "right"] if args.hand == "both" else [args.hand]
    if args.egohand_ckpt is None:
        args.egohand_ckpt = cli.hf_download(args.egohand_ckpt_hf_path)
    if args.soma_hand_assets is None:
        from soma import get_assets_dir

        args.soma_hand_assets = str(get_assets_dir())

    cli.prepare_output_dir(Path(summary_path).parent)
    if args.perf_output:
        cli.prepare_output_dir(Path(args.perf_output).parent)
    if opt.claim_dir:
        os.makedirs(opt.claim_dir, exist_ok=True)
        try:
            Path(summary_path).touch(exist_ok=False)
        except OSError as exc:
            cli.reject_input(f"Each worker needs a new --summary path: {exc}")
    for root in sorted({r.out_root for r in requests}):
        cli.prepare_output_dir(Path(root))

    settings = {
        "egohand_ckpt": args.egohand_ckpt,
        "soma_hand_assets": args.soma_hand_assets,
        "batch_size": args.batch_size,
        "device": args.device,
        "dtype": args.dtype,
        "smooth": args.postprocessing_smooth,
        "max_seconds": args.max_seconds,
        "postprocessing_qc": args.postprocessing_qc,
        "qc_max_bad_frac": args.qc_max_bad_frac,
        "per_frame_results": args.per_frame_results,
        "save_npzs": args.save_npzs,
        "perf_output": args.perf_output,
        "save_videos": not args.no_save_videos,
        "save_images": args.save_images,
        "save_crop_overlays": args.save_crop_overlays,
        "draw_skeleton": args.draw_skeleton,
        "no_mesh": args.no_mesh,
        "use_perspective_cropping": args.perspective_cropping,
        "soma_batch_size": args.soma_batch_size,
        "mhr_presorted_sparse": args.mhr_presorted_sparse,
        "dino_compile": args.dino_compile,
        "backbone_compile": compile_scope,
        "backbone_bf16_weights": opt.backbone_bf16_weights,
        "backbone_warmup": opt.backbone_warmup,
        "detector_cfg": detector_cfg,
        "hands": hands,
        "crop_workers": opt.crop_workers,
        "norm_workers": opt.norm_workers,
        "prepare_ahead": opt.prepare_ahead,
        "soma_videos": opt.soma_videos,
        "warp_mempool": opt.warp_mempool,
        "trim_models": opt.trim_models,
        "warm_detector": opt.warm_detector,
        "switch_interval": opt.switch_interval,
        "rectify_pixel_aspect_ratio": args.rectify_pixel_aspect_ratio,
        "claim_dir": opt.claim_dir,
        "shm_dir": os.path.join(
            opt.shm_root,
            f"egopost_three_stage_{os.getpid()}_{int(T_START)}_{uuid.uuid4().hex[:8]}",
        ),
        "sys_path": [str(PROJECT_ROOT)],
        "perf_metadata": {
            "checkpoint": Path(args.egohand_ckpt).stem,
            "batch_size": args.batch_size,
            "soma_batch_size": args.soma_batch_size,
            "dtype": args.dtype,
            "dino_compile": args.dino_compile,
            "backbone_compile": compile_scope,
            "backbone_bf16_weights": opt.backbone_bf16_weights,
            "perspective_cropping": args.perspective_cropping,
            "three_stage_mode": opt.mode,
        },
    }
    records = []
    summary = {
        "driver": "run_egohand_three_stage.py",
        "mode": opt.mode,
        "options": vars(opt),
        "pipeline_cli": pipeline_cli,
        "settings": {k: v for k, v in settings.items() if k != "detector_cfg"},
        "detector_cfg": detector_cfg,
        "driver_start_epoch": T_START,
        "pid": os.getpid(),
        "backbone": {"env": backbone_env},
        "records": records,
    }

    def flush():
        write_json_atomic(summary_path, summary, indent=1, default=str)

    def on_record(record):
        record = dict(record)
        record["t_start_s"] = (
            (record["t_start_epoch"] - T_START) if record.get("t_start_epoch") else None
        )
        record["t_end_s"] = (
            (record["t_end_epoch"] - T_START) if record.get("t_end_epoch") else None
        )
        if opt.mode != "proc":
            record["cuda"] = cuda_mem(args.device)
            record["proc"] = proc_mem()
        record["output_dir"] = str(
            Path(record["out_root"]) / Path(record["video"]).stem
        )
        records.append(record)
        print(
            f"[three_stage] {record['i']} {record['name']} {record['status']} "
            f"wall={record.get('wall_s') or 0:.2f}s frames={record.get('frames')} "
            f"crops={record.get('crops')}"
            + (
                f" error={record.get('error')}"
                if record["status"] != "ok"
                else f" output={record['output_dir']}"
            ),
            flush=True,
        )
        flush()

    if opt.mode == "proc":
        summary["ready_at_s"] = None
        print(
            "[three_stage] proc mode: starting P3 (SOMA) and P2 (head), then P1 (prepare)",
            flush=True,
        )

        def on_event(message):
            if message[0] == "ready":
                warm = (
                    (message[6] or {}).get("warmup")
                    if message[1] == "head" and len(message) > 6
                    else None
                )
                print(
                    f"[three_stage] ready: {message[1]} pid={message[2]} load {message[3] / 1000:.2f}s"
                    + (
                        f" backbone warm-up first call {warm['first_call_s']:.2f}s"
                        if warm
                        else ""
                    ),
                    flush=True,
                )

        info = ts.run_process_pipeline(settings, requests, on_record, on_event)
        summary["processes"] = info
        summary["mhr_presort"] = (
            info.get("ready", {}).get("soma", {}).get("mhr_presort")
        )
        head_ready = info.get("ready", {}).get("head", {}).get("backbone") or {}
        summary["backbone"].update(head_ready)
        head_done = info.get("done", {}).get("head", {}).get("detail") or []
        if len(head_done) > 1:
            summary["backbone"]["dynamo_end"] = head_done[1]
        ready = [
            v.get("epoch") for v in info.get("ready", {}).values() if v.get("epoch")
        ]
        if ready:
            summary["ready_epoch"] = max(ready)
            summary["ready_at_s"] = max(ready) - T_START
        summary["status"] = "aborted" if "abort" in info else "done"
    else:
        try:
            import warp as wp

            wp.init()  # once, on this thread, before any stage thread uses Warp
        except ImportError:
            # Cropping can run without Warp and checks explicit Warp requests itself.
            pass
        t = time.perf_counter()
        try:
            bbox_detector, _ = cli._build_detector_from_config(
                detector_cfg, args.device, args.batch_size
            )
        except cli.DetectorConfigError as exc:
            cli.reject_input(str(exc))
        predictor, load_ms = ts.load_predictor(settings)
        camera_mode = getattr(predictor.model, "camera_mode", "weak_perspective")
        config = ts.stage_config_from_settings(settings, camera_mode)
        try:
            prepare = ts.PrepareStage(
                bbox_detector,
                config,
                device=args.device,
                own_stream=(opt.mode == "thr"),
            )
        except ts.UnsupportedOption as exc:
            cli.reject_input(f"run_egohand_three_stage.py does not support: {exc}")
        head = ts.HeadStage(predictor, config, own_stream=(opt.mode == "thr"))
        soma = ts.SomaStage(predictor, config, model_load_ms=load_ms)
        try:
            warm = ts.warm_detector(bbox_detector) if opt.warm_detector else []
            backbone_warm = ts.warm_backbone(predictor) if opt.backbone_warmup else None
            summary["backbone"].update(
                setup=getattr(predictor, "backbone_setup", None), warmup=backbone_warm
            )
            summary.update(
                mhr_presort=predictor.mhr_presort,
                model_load_ms=load_ms,
                load_total_s=time.perf_counter() - t,
                camera_mode=camera_mode,
                detector_warmup=warm,
                ready_epoch=time.time(),
                ready_at_s=time.perf_counter() - T0,
                cuda_ready=cuda_mem(args.device),
            )
            print(
                f"[three_stage] mode={opt.mode} ready at {summary['ready_at_s']:.2f}s "
                f"(model load {load_ms / 1000:.2f}s, detector warm-up "
                f"{sum(w['s'] for w in warm):.2f}s"
                + (
                    f", backbone {compile_scope} warm-up first call "
                    f"{backbone_warm['first_call_s']:.2f}s then "
                    f"{', '.join(f'{v:.1f}' for v in backbone_warm['later_calls_ms'])} ms"
                    if backbone_warm
                    else ""
                )
                + ")",
                flush=True,
            )
            flush()
            claimed = ts.claim_requests(requests, opt.claim_dir)
            if opt.mode == "serial":
                try:
                    ts.run_serial(
                        prepare,
                        head,
                        soma,
                        claimed,
                        on_record,
                        warp_mempool=opt.warp_mempool,
                    )
                    summary["status"] = "done"
                except Exception as exc:  # noqa: BLE001
                    summary["status"] = "aborted"
                    summary["fatal"] = f"{type(exc).__name__}: {exc}"
                    summary["fatal_traceback"] = traceback.format_exc()[-4000:]
            else:
                runner = ts.ThreadedThreeStage(
                    prepare,
                    head,
                    soma,
                    prepare_ahead=opt.prepare_ahead,
                    soma_videos=opt.soma_videos,
                    warp_mempool=opt.warp_mempool,
                )
                runner.run(claimed, on_record)
                summary["status"] = "done" if runner.fatal is None else "aborted"
                if runner.fatal is not None:
                    summary["fatal"] = f"{type(runner.fatal).__name__}: {runner.fatal}"
                    summary["fatal_traceback"] = runner.fatal_traceback
        finally:
            if hasattr(bbox_detector, "close"):
                bbox_detector.close()
        summary["cuda_end"] = cuda_mem(args.device)
        summary["proc_end"] = proc_mem()
        if compile_scope != "off":
            summary["backbone"]["dynamo_end"] = ts.dynamo_counters()
    summary["done_epoch"] = time.time()
    summary["t_done_s"] = time.perf_counter() - T0
    flush()
    ok = sum(r["status"] == "ok" for r in records)
    print(
        f"[three_stage] {summary['status']}: {ok}/{len(records)} ok, "
        f"{summary['t_done_s']:.1f}s since driver start; summary {summary_path}",
        flush=True,
    )
    status = exit_status(summary["status"], records)
    if status:
        sys.exit(status)


if __name__ == "__main__":
    main()
