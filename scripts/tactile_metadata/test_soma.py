# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
import torch
import viser
from soma_sequence_fit.live import FrameFitter
from soma_sequence_fit.model import NativeHand

from tactile_metadata_editor import geometry as geo, sdk
from tactile_metadata_editor.document import JOINTS, Segment, State
from tactile_metadata_editor.soma_preview import _Completion
from tactile_metadata_editor.ui import Editor

ASSETS = Path(
    os.environ.get("SOMA_ASSETS", Path.home() / ".cache/isaaccapture/soma-x-v0.3.0")
).expanduser()
OPENXR_21 = [1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25]
WRIST = geo.transform([0.3, -0.5, 1.1], [10, 25, 90])
ALIGNMENT = geo.transform([0.02, 0.03, -0.04], [-35, 15, 72])


def tracker_hand(local):
    tracking = local @ WRIST[:3, :3].T + WRIST[:3, 3]
    orientation = np.broadcast_to(geo.pose(WRIST)[3:], (len(JOINTS), 4))
    return sdk._hand(
        SimpleNamespace(
            joints=SimpleNamespace(
                positions=tracking,
                orientations=orientation,
                is_valid=np.ones(len(JOINTS), dtype=bool),
            )
        )
    )


def packet(points):
    local = np.zeros((len(JOINTS), 3))
    local[OPENXR_21] = points
    return {"hand": tracker_hand(local), "read_time": time.monotonic()}


def motions(fitter):
    points, weights = geo.reference_keypoints(fitter.side)
    neutral, root = fitter._initial_pose(points, weights)
    with torch.no_grad():
        for amount in (0.5, 2.0):
            latent = neutral.clone()
            latent[0, :3] = torch.tensor([amount, -amount / 2, amount / 2])
            yield fitter.model.pose_prepared(latent, root, torch.zeros(1, 3))[2][
                0
            ].numpy()


class KeypointTests(unittest.TestCase):
    def test_openxr_mapping_validity_and_wrist_space_for_both_hands(self):
        rows = np.arange(len(JOINTS)) - 1
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                local = np.stack((sign * rows, rows**2 / 26, -rows), axis=-1) / 100
                hand = tracker_hand(local)
                hand["is_valid"][8] = False
                hand["positions"][14][0] = np.inf
                hand["positions"][0][1] = np.nan
                hand["orientations"][20][0] = np.nan
                segments = list(reversed(geo.hand_segments(hand, ALIGNMENT)))
                points, confidence = geo.segment_keypoints(segments, ALIGNMENT)
                expected = local[OPENXR_21].copy()
                expected_weights = np.ones(21)
                expected_weights[[6, 11, 16]] = 0
                expected[expected_weights == 0] = 0
                np.testing.assert_array_equal(confidence, expected_weights)
                np.testing.assert_allclose(points, expected, atol=1e-8)
                self.assertLess(points[-1, 2], 0)

    def test_bad_wrist_and_truncated_tracker_arrays(self):
        for key, bad in (
            ("is_valid", False),
            ("positions", [0, np.nan, 0]),
            ("orientations", [0, 0, 0, 0]),
        ):
            with self.subTest(key=key):
                hand = tracker_hand(np.zeros((26, 3)))
                hand[key][1] = bad
                self.assertEqual(geo.hand_segments(hand, ALIGNMENT), [])
        hand = tracker_hand(np.zeros((26, 3)))
        hand["positions"].pop(0)
        with self.assertRaisesRegex(ValueError, "invalid length"):
            geo.hand_segments(hand, ALIGNMENT)

    def test_display_landmarks_keep_edited_wrist_and_exclude_invalid_positions(self):
        wrist = np.array([0.02, -0.01, 0.08])
        display = wrist @ ALIGNMENT[:3, :3].T + ALIGNMENT[:3, 3]
        segments = [
            Segment("WRIST", [*display, 0, 0, 0, 1]),
            Segment("INDEX_TIP", [float("nan"), 0, 0, 0, 0, 0, 1]),
        ]
        points, confidence = geo.segment_keypoints(segments, ALIGNMENT)
        np.testing.assert_allclose(points[0], wrist)
        self.assertEqual(confidence.sum(), 1)
        with self.assertRaisesRegex(ValueError, "unique"):
            geo.segment_keypoints([*segments, segments[0]], ALIGNMENT)


class NativeFitTests(unittest.TestCase):
    def test_native_pose_mesh_and_warm_start_for_both_hands(self):
        prepare = NativeHand.prepare_identity
        for side in ("left", "right"):
            with self.subTest(side=side):
                prepared = []

                def record_prepare(model, *args, history=prepared, **kwargs):
                    history.append(model)
                    return prepare(model, *args, **kwargs)

                with patch.object(NativeHand, "prepare_identity", record_prepare):
                    fitter = FrameFitter(ASSETS, side)
                    points_a, points_b = motions(fitter)
                    starts, elapsed = [], []
                    pose = fitter.model.pose_prepared

                    def record_pose(
                        latent, root, *args, history=starts, original=pose, **kwargs
                    ):
                        history.append((latent.detach().clone(), root.detach().clone()))
                        return original(latent, root, *args, **kwargs)

                    with patch.object(
                        fitter.model, "pose_prepared", side_effect=record_pose
                    ) as posed:
                        start = time.perf_counter()
                        first = fitter.fit(points_a, np.ones(21), side, 11)
                        elapsed.append(time.perf_counter() - start)
                        first_pose_calls = len(starts)
                        start = time.perf_counter()
                        second = fitter.fit(points_b, np.ones(21), side, 12)
                        elapsed.append(time.perf_counter() - start)
                        self.assertEqual(posed.call_count, 2 * (fitter.steps + 1))
                        self.assertTrue(posed.call_args_list[0].kwargs["fk_only"])
                        self.assertFalse(posed.call_args.kwargs.get("fk_only", False))
                        for actual, previous in zip(
                            starts[first_pose_calls], starts[first_pose_calls - 1]
                        ):
                            torch.testing.assert_close(actual, previous)

                        invalid_weights = np.r_[0, np.ones(20)]
                        self.assertFalse(
                            fitter.fit(points_a, invalid_weights, side, 13).valid
                        )
                        self.assertFalse(
                            fitter.fit(points_a, np.arange(21) < 5, side, 14).valid
                        )
                        self.assertFalse(
                            fitter.fit(
                                np.zeros_like(points_a), np.ones(21), side, 15
                            ).valid
                        )
                        self.assertEqual(posed.call_count, 2 * (fitter.steps + 1))
                    self.assertEqual(prepared, [fitter.model])

                mapping = fitter.model.joint_map.cpu().numpy()
                previous = fitter.reference(*geo.reference_keypoints(side)).joints25[
                    mapping
                ]
                for frame, fit, target in (
                    (11, first, points_a),
                    (12, second, points_b),
                ):
                    self.assertTrue(fit.valid)
                    self.assertEqual((fit.frame_id, fit.side), (frame, side))
                    self.assertEqual(fit.joints25.shape, (25, 3))
                    self.assertEqual(fit.vertices.shape[1:], (3,))
                    self.assertEqual(fit.faces.shape[1:], (3,))
                    self.assertTrue(np.isfinite(fit.vertices).all())
                    self.assertTrue(np.isfinite(fit.joints25).all())
                    self.assertTrue(np.issubdtype(fit.faces.dtype, np.integer))
                    self.assertGreaterEqual(fit.faces.min(), 0)
                    self.assertLess(fit.faces.max(), len(fit.vertices))
                    self.assertEqual(fit.parameters.rotation_matrices.shape, (25, 3, 3))
                    np.testing.assert_array_equal(fit.joints25[0], target[0])
                    observed = fit.joints25[mapping]
                    self.assertLess(
                        np.linalg.norm(observed - target),
                        np.linalg.norm(previous - target),
                    )
                    previous = observed
                self.assertIs(first.faces, second.faces)
                self.assertGreater(
                    np.max(np.abs(first.vertices - second.vertices)), 0.001
                )
                print(
                    f"{side} NativeHand: {second.vertices.shape} vertices, "
                    f"{second.joints25.shape} joints, {second.faces.shape} faces, "
                    f"{[round(t * 1000, 1) for t in elapsed]} ms, one identity"
                )


class InjectedReceiver:
    def __init__(self, config):
        self.side = config["side"]
        self.status = "Connecting"
        self.latest = {}
        self.active = False
        self.closed = False

    def close(self):
        self.closed = True
        self.active = False

    def push(self, data):
        self.latest = data
        self.active = True
        self.status = "Live"


class LiveEditorTests(unittest.TestCase):
    def make_editor(self):
        editor = Editor(
            State(),
            SimpleNamespace(
                port=0, side="left", urdf=None, soma_assets=ASSETS, soma_device="cpu"
            ),
        )
        editor.document.alignment = ALIGNMENT.tolist()
        self.addCleanup(editor.server.stop)
        self.addCleanup(editor.soma.close)
        self.addCleanup(editor._disconnect)
        self.enterContext(patch.object(sdk, "Receiver", InjectedReceiver))
        return editor

    def wait_for(self, condition, tick=lambda: None, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            tick()
            if condition():
                return
            time.sleep(0.005)
        self.fail("Timed out waiting for editor update")

    @staticmethod
    def tick(editor):
        editor._update_live()
        editor._update_soma()
        editor._draw()

    def test_edit_and_static_preview_follow_their_own_skeletons(self):
        editor = self.make_editor()
        soma = editor.soma
        fitter = soma._fitters["left"]

        def tick():
            self.tick(editor)

        editor._new()
        with patch.object(fitter, "fit", wraps=fitter.fit) as fit:
            self.wait_for(lambda: soma.status == "Edit fit", tick)
            initial_mesh = soma._mesh
            wrist = JOINTS.index("WRIST")
            editor._set_pose_component("segments", wrist, 0, 0.02)
            self.wait_for(lambda: soma._mesh is not initial_mesh, tick)
            edit_mesh = soma._mesh
            np.testing.assert_allclose(
                soma._handle.vertices,
                edit_mesh.vertices @ geo.VISUALIZATION_FROM_HAND[:3, :3].T,
                atol=1e-7,
            )
            self.assertAlmostEqual(soma._handle.position[0], 0.0)
            self.assertAlmostEqual(float(edit_mesh.joints25[0, 0]), -0.02)

            editor._set_pose_rotation("segments", wrist, 1, 42)
            editor._connect()
            editor.receiver.push(packet(tuple(motions(fitter))[1]))
            tick()
            self.assertIs(soma._mesh, edit_mesh)
            self.assertEqual(fit.call_count, 2)

            editor._disconnect()
            editor._set_mode("Preview", True)
            self.wait_for(lambda: soma.status == "Preview fit", tick)
            preview_mesh = soma._mesh
            self.assertIsNot(preview_mesh, edit_mesh)
            editor._set_preview_pose(wrist, 0, -0.03, False)
            self.wait_for(lambda: soma._mesh is not preview_mesh, tick)
            self.assertAlmostEqual(float(soma._mesh.joints25[0, 0]), 0.03)

            editor.mode_edit.value = True
            editor._set_mode("Edit", True)
            tick()
            self.assertIs(soma._mesh, edit_mesh)
            self.assertEqual(fit.call_count, 4)

    def test_editor_updates_and_recovers_with_a_single_mesh_handle(self):
        editor = self.make_editor()
        preview = editor.soma
        fitter = preview._fitters["left"]
        points_a, points_b = motions(fitter)
        editor._set_mode("Preview", True)
        editor._update_soma()
        handle = preview._handle
        np.testing.assert_allclose(
            handle.vertices,
            preview._mesh.vertices @ ALIGNMENT[:3, :3].T + ALIGNMENT[:3, 3],
            atol=1e-7,
        )

        def tick():
            self.tick(editor)

        editor._connect()
        receiver = editor.receiver
        entered = threading.Event()
        release = threading.Event()
        blocked, failure, calls = [], [], []
        fit = fitter.fit

        def fit_packet(points, confidence, side, frame_id):
            calls.append(frame_id)
            if frame_id in blocked:
                entered.set()
                self.assertTrue(release.wait(2))
            if frame_id in failure:
                raise RuntimeError("injected fit failure")
            return fit(points, confidence, side, frame_id)

        with patch.object(fitter, "fit", side_effect=fit_packet):
            first = packet(points_a)
            blocked.append(first["read_time"])
            receiver.push(first)
            tick()
            try:
                self.assertTrue(entered.wait(2))
                for fraction in (0.25, 0.5, 1.0):
                    receiver.push(packet(points_a + (points_b - points_a) * fraction))
                    tick()
                latest = receiver.latest["read_time"]
            finally:
                release.set()
            self.wait_for(lambda: preview._mesh.frame_id == latest, tick)
            self.assertEqual(calls, [first["read_time"], latest])
            fitted = preview._mesh
            vertices = handle.vertices.copy()
            np.testing.assert_allclose(
                vertices,
                fitted.vertices @ ALIGNMENT[:3, :3].T + ALIGNMENT[:3, 3],
                atol=1e-7,
            )

            tick()
            self.assertIs(preview._handle, handle)
            self.assertTrue(handle.visible)
            np.testing.assert_array_equal(handle.vertices, vertices)
            self.assertEqual(len(calls), 2)

            geo.realign(editor.document, np.eye(4))
            tick()
            np.testing.assert_array_equal(handle.vertices, fitted.vertices)
            geo.realign(editor.document, ALIGNMENT)
            tick()
            np.testing.assert_array_equal(handle.vertices, vertices)

            bad = packet(points_a)
            bad["hand"]["is_valid"][1] = False
            receiver.push(bad)
            worker = preview._worker
            old = _Completion(preview._request, fitted)
            with patch.object(worker, "take", return_value=old):
                tick()
                tick()
            self.assertIn(
                "Hand data invalid (last fitted mesh)", editor.soma_status.content
            )
            np.testing.assert_array_equal(handle.vertices, vertices)
            self.assertEqual(len(calls), 2)

            error = packet(points_a)
            failure.append(error["read_time"])
            receiver.push(error)
            with self.assertLogs("isaaccapture.tactile_metadata.soma", level="ERROR"):
                self.wait_for(lambda: "injected fit failure" in preview.status, tick)
            np.testing.assert_array_equal(handle.vertices, vertices)
            receiver.push(packet(points_a))
            self.wait_for(
                lambda: preview._mesh.frame_id == receiver.latest["read_time"], tick
            )
            self.assertEqual(preview.status, "Live fit")
            self.assertFalse(np.array_equal(handle.vertices, vertices))

        editor.hand_side.value = "right"
        editor._hand_side_changed("right")
        self.assertTrue(receiver.closed)
        editor._connect()
        receiver = editor.receiver
        tick()
        self.assertEqual((preview._mesh.side, preview._mesh.frame_id), ("right", None))
        right = preview._fitters["right"]
        points, _ = motions(right)
        receiver.push(packet(points))
        frame_id = receiver.latest["read_time"]
        old_fit = replace(fitted, side="right", frame_id=frame_id)
        old_request = replace(old.request, side="right", frame_id=frame_id)
        with patch.object(
            worker, "take", return_value=_Completion(old_request, old_fit)
        ):
            tick()
        self.assertIsNone(preview._mesh.frame_id)
        self.wait_for(lambda: preview._mesh.frame_id == frame_id, tick)
        self.assertIs(preview._handle, handle)
        self.assertEqual(preview._mesh.side, "right")
        right_mesh = preview._mesh
        receiver.active, receiver.status = False, "Disconnected"
        tick()
        self.assertIs(preview._mesh, right_mesh)
        self.assertEqual(preview.status, "Live disconnected (last fitted mesh)")
        editor._disconnect()
        tick()
        self.assertIs(preview._mesh, right_mesh)
        self.assertEqual(preview.status, "Preview fit")

    def test_running_viser_serves_http_and_sends_real_mesh_updates(self):
        editor = self.make_editor()
        preview = editor.soma
        fitter = preview._fitters["left"]
        poses = tuple(motions(fitter))
        created, updates, fits = [], [], []
        create_mesh = editor.server.scene.add_mesh_simple
        send_update = viser.MeshHandle._queue_update
        fit = fitter.fit

        def create(name, vertices, faces, **kwargs):
            handle = create_mesh(name, vertices, faces, **kwargs)
            if name == "/soma/hand":
                created.append((handle, vertices.copy(), faces.copy()))
            return handle

        def update(handle, name, value):
            send_update(handle, name, value)
            if (
                handle.name == "/soma/hand"
                and name == "vertices"
                and preview._mesh.frame_id is not None
            ):
                updates.append((time.monotonic(), handle, value.copy(), preview._mesh))

        def timed_fit(*args):
            started = time.perf_counter()
            result = fit(*args)
            fits.append((result.frame_id, time.perf_counter() - started))
            return result

        def stop():
            raise KeyboardInterrupt

        def drive():
            try:
                with urlopen(
                    f"http://127.0.0.1:{editor.server.get_port()}/", timeout=5
                ) as response:
                    self.assertEqual(response.status, 200)
                editor.events.put(lambda: editor._set_mode("Preview", True))
                editor.events.put(editor._connect)
                self.wait_for(lambda: editor.receiver is not None)
                receiver = editor.receiver
                for index in range(30):
                    receiver.push(packet(poses[index % 2]))
                    time.sleep(1 / 24)
                self.wait_for(lambda: len(updates) >= 3)
                return receiver, preview._worker
            finally:
                editor.events.put(stop)

        with (
            patch.object(editor.server.scene, "add_mesh_simple", side_effect=create),
            patch.object(viser.MeshHandle, "_queue_update", update),
            patch.object(fitter, "fit", side_effect=timed_fit),
            ThreadPoolExecutor(max_workers=1) as driver_pool,
        ):
            future = driver_pool.submit(drive)
            editor.run()
            receiver, worker = future.result()

        self.assertTrue(receiver.closed)
        self.assertFalse(worker._thread.is_alive())
        self.assertIsNone(preview._worker)
        [(handle, vertices, faces)] = created
        self.assertEqual(vertices.shape, (718, 3))
        self.assertEqual(faces.shape, (1422, 3))
        self.assertGreaterEqual(len(updates), 3)
        self.assertGreater(np.max(np.abs(updates[0][2] - updates[1][2])), 0.001)
        for _, updated_handle, vertices, frame in updates:
            self.assertIs(updated_handle, handle)
            self.assertIn(frame.frame_id, dict(fits))
            np.testing.assert_allclose(
                vertices,
                frame.vertices @ ALIGNMENT[:3, :3].T + ALIGNMENT[:3, 3],
                atol=1e-7,
            )
        durations = [t * 1000 for _, t in fits]
        rate = (len(updates) - 1) / (updates[-1][0] - updates[0][0])
        print(
            f"Viser HTTP 200, one mesh creation, {len(updates)} vertex updates at {rate:.1f} Hz, "
            f"{len(fits)} fits, median {median(durations):.1f} ms, max {max(durations):.1f} ms, clean shutdown"
        )


if __name__ == "__main__":
    unittest.main()
