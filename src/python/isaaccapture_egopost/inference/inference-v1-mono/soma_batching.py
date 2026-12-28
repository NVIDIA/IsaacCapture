# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-OpenMDW-1.1

"""SOMA hand layer for several EgoHand head batches per call.

The SOMA layer costs about the same per call for 16 or 512 rows (launch and
host-sync overhead), so ``SomaBatcher`` calls it once per group of head
batches.
"""

import time

import torch

from egohand.utils.cam_utils import compute_transl_full_cam
from inference.preprocessing.mirroring import (
    mirror_left_poses_to_right,
    mirror_left_prediction_to_right,
)

_SOMA_INPUT_KEYS = ("poses", "identity_coeffs", "global_scale", "scale_params")


def _pad_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    """Pad to ``rows`` rows by repeating the last row.

    Repeat a real row: all-zero identity rows give a degenerate skeleton fit
    that takes py-soma-x's slow per-row fallback.
    """
    n = tensor.shape[0]
    if n <= 0 or n > rows:
        raise ValueError(f"cannot pad {n} rows to {rows}")
    if n == rows:
        return tensor
    return torch.cat([tensor, tensor[n - 1 :].expand(rows - n, *tensor.shape[1:])])


class SomaBatcher:
    """Left SOMA layer, camera solve, and right-hand mirror over a stream of head batches.

    ``group_rows == 0`` flushes after every head batch (one left SOMA call and
    one right-hand mirror call per head batch when ``defer_geometry=False``;
    when ``defer_geometry=True``, left SOMA is skipped unless
    ``use_kp2d_translation`` is set and right-hand mirroring uses static FK).
    ``group_rows > 0`` batches left calls across ``group_rows // batch_size``
    head batches and mirrors up to ``group_rows`` right-hand rows per call,
    padded to ``group_rows`` for stable TorchScript shapes; results stay in input order.
    """

    def __init__(
        self,
        predictor,
        group_rows: int = 0,
        sync_timing: bool = False,
        defer_geometry: bool = False,
    ):
        self.predictor = predictor
        self.model = predictor.model
        self.group_rows = int(group_rows)
        if self.group_rows and self.group_rows < predictor.batch_size:
            raise ValueError("soma_batch_size must be 0 or at least batch_size")
        self.left_batches = (
            max(1, self.group_rows // predictor.batch_size) if self.group_rows else 1
        )
        self.sync_timing = sync_timing
        self.defer_geometry = bool(defer_geometry)
        self.predictions = []
        self.left_calls = 0
        self.mirror_calls = 0
        self.left_ms = 0.0
        self.right_ms = 0.0
        self._left = []
        self._right = []
        self._right_rows = 0
        self._right_pending_batches = 0

    def add(self, batch: dict, batch_hand_data: list, head: dict) -> None:
        """Queue one head batch (``batch`` without ``img``)."""
        self._left.append((batch, batch_hand_data, head))
        if len(self._left) >= self.left_batches:
            self._flush_left()

    def finish(self) -> list:
        if self._left:
            self._flush_left()
        if self._right:
            self._flush_right()
        return self.predictions

    def _gather_left_soma_inputs(self, pending: list) -> dict:
        if self.group_rows:
            return {
                key: None
                if pending[0][2]["soma_inputs"][key] is None
                else _pad_rows(
                    torch.cat([head["soma_inputs"][key] for _, _, head in pending]),
                    self.group_rows,
                )
                for key in _SOMA_INPUT_KEYS
            }
        return pending[0][2]["soma_inputs"]

    def _flush_left(self) -> None:
        start = time.perf_counter()
        pending, self._left = self._left, []
        decoded = []
        if self.defer_geometry and not getattr(
            self.model, "use_kp2d_translation", False
        ):
            for batch, batch_hand_data, head in pending:
                poses = head["soma_inputs"]["poses"]
                # Placeholder zero joints purely to satisfy forward_step_decode's
                # signature; geometry is deferred and recomputed after smoothing,
                # and use_kp2d_translation is False so camera solve ignores joints.
                joints = torch.zeros(
                    (head["batch_size"], poses.shape[1], 3),
                    device=poses.device,
                    dtype=poses.dtype,
                )
                output = self.model.forward_step_decode(head, joints, None)
                decoded.append((batch, batch_hand_data, output))
        elif self.defer_geometry:
            soma_inputs = self._gather_left_soma_inputs(pending)
            # Disable TorchScript's thread-local profiling optimizer around MHR
            # so the 2nd invocation does not stall ~2.5 s JIT-compiling fused
            # graphs for negligible steady-state gain.
            with (
                torch.autocast("cuda", enabled=False),
                torch.jit.optimized_execution(False),
            ):
                left_layer = self.model.soma_hand.left
                left_layer.prepare_identity(
                    soma_inputs["identity_coeffs"].float(),
                    scale_params=soma_inputs["scale_params"],
                    repose_to_bind_pose=False,
                    global_scale=soma_inputs["global_scale"],
                )
                hand_out = left_layer.pose(
                    soma_inputs["poses"].float(),
                    pose2rot=False,
                    apply_correctives=False,
                    global_translation=None,
                    fk_only=True,
                )
            self.left_calls += 1
            offset = 0
            for batch, batch_hand_data, head in pending:
                joints = hand_out["joints"]
                if self.group_rows:
                    rows = head["batch_size"]
                    joints = joints[offset : offset + rows]
                    offset += rows
                output = self.model.forward_step_decode(head, joints, None)
                decoded.append((batch, batch_hand_data, output))
        else:
            soma_inputs = self._gather_left_soma_inputs(pending)
            with (
                torch.autocast("cuda", enabled=False),
                torch.jit.optimized_execution(False),
            ):
                hand_out = self.model.soma_hand(
                    hand_type="left", pose2rot=False, **soma_inputs
                )
            self.left_calls += 1
            offset = 0
            for batch, batch_hand_data, head in pending:
                joints, vertices = hand_out["joints"], hand_out["vertices"]
                if self.group_rows:
                    rows = head["batch_size"]
                    # Contiguous dim-0 slices preserve layout without copying.
                    joints = joints[offset : offset + rows]
                    vertices = vertices[offset : offset + rows]
                    offset += rows
                output = self.model.forward_step_decode(head, joints, vertices)
                decoded.append((batch, batch_hand_data, output))
        if self.sync_timing:
            torch.cuda.synchronize(self.predictor.device)
        self.left_ms += (time.perf_counter() - start) * 1000
        for batch, batch_hand_data, output in decoded:
            self._queue_right(batch, batch_hand_data, output)

    def _queue_right(self, batch: dict, batch_hand_data: list, output: dict) -> None:
        params, global_scale, scale_params = self.predictor._split_batch_params(output)
        if output["pred_vertices"] is None:
            if (
                getattr(self.model, "camera_mode", "weak_perspective")
                == "weak_perspective"
            ):
                with torch.autocast("cuda", enabled=False):
                    output["pred_cam_t"] = compute_transl_full_cam(
                        output["pred_cam"].float(),
                        batch["bbx_xys"].float(),
                        batch["K_fullimg"].float(),
                    )
            output["pred_keypoints_3d"] = None
            output["pred_keypoints_2d"] = None
            output["pred_projection_valid"] = None
        else:
            self.predictor._finalize_projection(output, batch)
        right_indices = [
            i for i, d in enumerate(batch_hand_data) if d["real_hand_side"] == "right"
        ]
        if not right_indices:
            # Collect left-only batches to CPU immediately so GPU outputs are never
            # retained across long right-hand-absent spans.
            start = time.perf_counter()
            preds = self.predictor._collect_batch_predictions(
                batch_hand_data,
                output,
                params,
                global_scale,
                scale_params,
                None,
                [],
            )
            self.right_ms += (time.perf_counter() - start) * 1000
            if self._right:
                self._right.append(("ready", preds))
            else:
                self.predictions.extend(preds)
            return
        record = (
            "pending",
            batch_hand_data,
            output,
            params,
            global_scale,
            scale_params,
            right_indices,
        )
        # When geometry is not deferred, each pending record holds a view into a
        # full group_rows x V x 3 vertex tensor on GPU. Cap pending batches at
        # self.left_batches so sparse right-hand streams cannot accumulate many
        # distinct GPU vertex storages before flushing.
        vertex_bound_hit = (
            output.get("pred_vertices") is not None
            and self._right_pending_batches >= self.left_batches
        )
        if (
            self.group_rows
            and self._right
            and (
                self._right_rows + len(right_indices) > self.group_rows
                or vertex_bound_hit
            )
        ):
            self._flush_right()
        self._right.append(record)
        self._right_rows += len(right_indices)
        self._right_pending_batches += 1
        if not self.group_rows:
            self._flush_right()

    def _flush_right(self) -> None:
        start = time.perf_counter()
        records, self._right, self._right_rows = self._right, [], 0
        self._right_pending_batches = 0
        right_out = None
        # See the per-batch path in predictor.py: no inherited autocast for SOMA.
        with (
            torch.autocast("cuda", enabled=False),
            torch.jit.optimized_execution(False),
        ):
            if self.defer_geometry:
                pose_chunks = []
                transl_chunks = []
                for rec in records:
                    if rec[0] != "pending":
                        continue
                    _, _, output, params, _, _, right_indices = rec
                    idx = torch.tensor(
                        right_indices,
                        device=self.predictor.device,
                        dtype=torch.long,
                    )
                    pose_chunks.append(
                        torch.cat(
                            [
                                params["wrist_orient"][idx].float(),
                                params["hand_pose"][idx].float(),
                            ],
                            dim=1,
                        )
                    )
                    transl_chunks.append(output["pred_cam_t"][idx].float())
                if pose_chunks:
                    poses_cat = (
                        pose_chunks[0]
                        if len(pose_chunks) == 1
                        else torch.cat(pose_chunks)
                    )
                    transl_cat = (
                        transl_chunks[0]
                        if len(transl_chunks) == 1
                        else torch.cat(transl_chunks)
                    )
                    right_poses, right_transl = mirror_left_poses_to_right(
                        self.model.soma_hand.left,
                        self.model.soma_hand.right,
                        poses_cat,
                        transl_cat,
                        pose_mirror=self.predictor._pose_mirror,
                    )
                    right_out = {
                        "pred_vertices": None,
                        "transl": right_transl,
                        "pred_keypoints_3d": None,
                        "pred_keypoints_2d": None,
                        "pred_projection_valid": None,
                        "poses": right_poses,
                    }
                    self.mirror_calls += 1
            else:
                inputs = [
                    self.predictor._right_mirror_inputs(
                        rec[1],
                        rec[6],
                        rec[3],
                        rec[2],
                        rec[4],
                        rec[5],
                    )
                    if rec[0] == "pending"
                    else None
                    for rec in records
                ]
                present = [args for args in inputs if args is not None]
                if present:
                    if self.group_rows:
                        mirror_args = [
                            None
                            if present[0][j] is None
                            else _pad_rows(
                                torch.cat([args[j] for args in present]),
                                self.group_rows,
                            )
                            for j in range(len(present[0]))
                        ]
                    else:
                        mirror_args = present[0]
                    right_out = mirror_left_prediction_to_right(
                        self.model,
                        *mirror_args[:6],
                        scale_params=mirror_args[6],
                        pose_mirror=self.predictor._pose_mirror,
                    )
                    self.mirror_calls += 1
        offset = 0
        for rec in records:
            if rec[0] == "ready":
                self.predictions.extend(rec[1])
                continue
            (
                _,
                batch_hand_data,
                output,
                params,
                global_scale,
                scale_params,
                right_indices,
            ) = rec
            right_batched = right_out
            if self.group_rows:
                rows = len(right_indices)
                right_batched = {
                    key: None if value is None else value[offset : offset + rows]
                    for key, value in right_out.items()
                }
                offset += rows
            self.predictions.extend(
                self.predictor._collect_batch_predictions(
                    batch_hand_data,
                    output,
                    params,
                    global_scale,
                    scale_params,
                    right_batched,
                    right_indices,
                )
            )
        self.right_ms += (time.perf_counter() - start) * 1000
