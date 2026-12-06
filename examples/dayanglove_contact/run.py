# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live right-hand contact demonstration; launch with Isaac Sim's python.sh."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np


def positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def plugin_directory():
    root = Path(__file__).resolve().parents[2]
    for candidate in (root / "src/plugins", root / "plugins"):
        if (candidate / "dayanglove/hand_interaction").is_dir():
            return candidate
    raise RuntimeError("Cannot find DAYANGlove plugin beside this example")


class DemoMetrics:
    """Record observable physics results without declaring a grasp from pose alone."""

    def __init__(self, initial_bottle_height):
        self.initial_height = initial_bottle_height
        self.frames = 0
        self.minimum_separation = 0.0
        self.max_height = initial_bottle_height
        self.max_pressure = 0.0
        self.max_blocked_error = 0.0
        self.contact_frames = 0
        self.stale_frames = 0
        self.inactive_frames = 0
        self.poses = defaultdict(lambda: {"count": 0, "sum": 0.0, "peak": 0.0})
        self.simulation_flags = set()
        self.last = {}

    def record(self, state, bottle, sample, pressure, signal_valid, sim_time):
        self.frames += 1
        self.minimum_separation = min(
            self.minimum_separation, state.get("minimum_contact_separation_m", 0.0)
        )
        self.max_height = max(self.max_height, float(bottle["bottle_position_m"][2]))
        self.max_pressure = max(self.max_pressure, float(np.max(pressure)))
        contact = np.asarray(state["contact_forces_n"]) > 0.05
        if contact.any():
            self.contact_frames += 1
            error = np.asarray(state["targets_rad"]) - np.asarray(
                state["positions_rad"]
            )
            self.max_blocked_error = max(
                self.max_blocked_error, float(np.max(error[contact]))
            )
        if sample is None:
            self.stale_frames += 1
        if not signal_valid:
            self.inactive_frames += 1
        self.last = {
            "sim_time": sim_time,
            "wall_monotonic_ns": time.monotonic_ns(),
            "glove_id": sample.glove_id if sample else None,
            "input_sequence": sample.sequence if sample else None,
            "input_session_id": sample.session_id if sample else None,
            "input_frame_number": sample.frame_number if sample else None,
            "input_simulation": sample.simulation if sample else None,
            "input_pose_source": sample.pose_source if sample else None,
            "input_pose_valid": bool(
                sample is not None and sample.joints21 is not None
            ),
            "receiver_received_monotonic_ns": sample.received_ns if sample else None,
            "sender_monotonic_ns": sample.source_monotonic_ns if sample else None,
            "palm_adc_min": int(np.min(sample.raw_adc)) if sample else None,
            "palm_adc_max": int(np.max(sample.raw_adc)) if sample else None,
            "input_palm_adc": sample.raw_adc.tolist() if sample else None,
            "pose_id": sample.pose_id if sample else "",
            "signal_valid": signal_valid,
            "bottle_position_m": np.asarray(bottle["bottle_position_m"]).tolist(),
            "bottle_velocity_mps": np.asarray(bottle["bottle_velocity_mps"]).tolist(),
            "bottle_orientation_wxyz": np.asarray(
                bottle["bottle_orientation_wxyz"]
            ).tolist(),
            "pressure_peak_kpa": float(np.max(pressure)),
            "normal_force_n": float(
                np.sum(state["contact_forces_n"]) + state.get("palm_contact_force_n", 0)
            ),
            "contact_count": state.get("contact_count", 0),
            "minimum_contact_separation_m": state.get(
                "minimum_contact_separation_m", 0.0
            ),
            "target_flexion_rad": np.asarray(state["targets_rad"]).tolist(),
            "measured_flexion_rad": np.asarray(state["positions_rad"]).tolist(),
            "target_spread_rad": np.asarray(state["spread_targets_rad"]).tolist(),
            "measured_spread_rad": np.asarray(state["spread_positions_rad"]).tolist(),
            "normal_force_by_link_n": np.asarray(state["contact_forces_n"]).tolist(),
            "wrist_position_m": np.asarray(state["wrist_position_m"]).tolist(),
            "input_joints21_m": sample.joints21.tolist()
            if sample is not None and sample.joints21 is not None
            else None,
            "input_mano_pose45": sample.mano_pose45.tolist()
            if sample is not None and sample.mano_pose45 is not None
            else None,
        }
        if sample and signal_valid:
            self.simulation_flags.add(sample.simulation)
            stats = self.poses[sample.pose_id]
            stats["count"] += 1
            stats["sum"] += self.last["pressure_peak_kpa"]
            stats["peak"] = max(stats["peak"], self.last["pressure_peak_kpa"])
        return self.last

    def summary(self):
        return {
            "physics_steps": self.frames,
            "contact_steps": self.contact_frames,
            "stale_steps": self.stale_frames,
            "inactive_control_steps": self.inactive_frames,
            "observed_simulation_flags": sorted(self.simulation_flags),
            "initial_bottle_z_m": self.initial_height,
            "maximum_bottle_z_m": self.max_height,
            "maximum_bottle_lift_m": self.max_height - self.initial_height,
            "peak_simulated_pressure_kpa": self.max_pressure,
            "maximum_contact_target_error_rad": self.max_blocked_error,
            "minimum_contact_separation_m": self.minimum_separation,
            "pressure_by_recorded_pose": {
                pose: {
                    "mean_kpa": stats["sum"] / stats["count"],
                    "peak_kpa": stats["peak"],
                }
                for pose, stats in self.poses.items()
            },
            "final": self.last,
        }


class RecordedLiftMotion:
    """Optional verification motion: lift on a sustained recorded closed pose."""

    def __init__(self):
        self.closed_seconds = 0.0
        self.lifted_m = 0.0

    def velocity(self, sample, dt):
        if sample and sample.pose_id in {"fist_outside", "fist"}:
            self.closed_seconds += dt
            if self.closed_seconds > 0.6 and self.lifted_m < 0.12:
                speed = min(0.035, (0.12 - self.lifted_m) / dt)
                self.lifted_m += speed * dt
                return np.array((0, 0, speed))
        else:
            self.closed_seconds = 0.0
        return np.zeros(3)


class BottleDemo:
    """Compose reusable device, retargeting, physics and UI components."""

    def __init__(self, app, args):
        from isaacsim.core.api import World
        from isaacsim.core.utils.viewports import set_camera_view
        from dayanglove.hand_interaction.controller import HandInteractionController
        from dayanglove.hand_interaction.hud import ContactHud, MovementInput
        from dayanglove.hand_interaction.isaac_backend import (
            BottleSceneConfig,
            ContactRotationConstraint,
            HandPhysicsConfig,
            IsaacHandBackend,
            create_bottle_scene,
        )
        from dayanglove.hand_interaction.mano_skin import ManoHandSkin, ManoModel
        from dayanglove.hand_interaction.retarget import JointAngleRetargeter
        from dayanglove.hand_interaction.stream import RightHandStream
        from dayanglove.hand_interaction.upright import ContactUprightMotion

        self.app, self.args = app, args
        self.dt = 1 / 240
        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=self.dt,
            rendering_dt=1 / 60,
            backend="numpy",
            device="cpu",
        )
        stage = self.world.stage
        self.model = None if args.proxy_hand else ManoModel(args.mano_assets_dir)
        scene_config = (
            BottleSceneConfig(bottle_radius_m=args.bottle_radius)
            if self.model is None
            else BottleSceneConfig(
                bottle_radius_m=args.bottle_radius,
                bottle_xy_m=(0.020, 0.046),
                bottle_mass_kg=0.20,
            )
        )
        self.scene = create_bottle_scene(stage, scene_config)
        config = HandPhysicsConfig()
        self.initial_wrist = np.array(config.wrist_position_m)
        self.hand = IsaacHandBackend(
            stage, config, contact_object_paths=[self.scene.bottle_path], rig=self.model
        )
        self.world.reset()
        self.scene.initialize()
        self.hand.initialize()
        self.skin = (
            None if self.model is None else ManoHandSkin(stage, self.hand, self.model)
        )
        if self.skin:
            self.skin.update(self.hand.read_state(self.dt))
        retargeter = JointAngleRetargeter(
            thumb_opposition=self.model is not None,
            reference_joints=self.model.neutral_joints21 if self.model else None,
        )
        self.controller = HandInteractionController(
            self.hand, config.wrist_position_m, retargeter=retargeter
        )
        self.upright = ContactUprightMotion(minimum_duration=args.upright_duration)
        self.rotation_constraint = ContactRotationConstraint(
            stage, self.hand, self.scene.bottle_path
        )
        self.upright_message = "U: touch bottle to upright"
        self.upright_started = 0
        self.upright_completed = 0
        self.upright_contact_loss_s = 0.0
        self.upright_settle_s = 0.0
        self.upright_peak_closure = 0.0
        self.upright_pose_generation = 0
        self.upright_progress = 0.0
        self.stream = RightHandStream(
            args.host, args.port, args.stale_after, args.glove_id
        )
        self.movement = MovementInput(
            speed=args.move_speed,
            bind_keyboard=not args.headless and not args.recorded_lift,
        )
        self.hud = (
            None
            if args.no_hud
            else ContactHud(self.movement, maximum_kpa=args.pressure_scale)
        )
        self.motion = RecordedLiftMotion() if args.recorded_lift else None
        self.metrics = DemoMetrics(
            float(self.scene.read_state()["bottle_position_m"][2])
        )
        self.reset_count = 0
        self.waiting_for_open = True
        self.stop_requested = False
        self.hud_identity = None
        self.telemetry = None
        if args.telemetry:
            args.telemetry.parent.mkdir(parents=True, exist_ok=True)
            self.telemetry = args.telemetry.open("w")
        set_camera_view(
            eye=np.array([0.32, -0.62, 1.12]),
            target=np.array([0.04, 0.04, 0.89]),
            camera_prim_path="/OmniverseKit_Persp",
        )

    def run(self):
        print(
            f"DAYANGlove contact demo ready: UDP {self.stream.address}; W/S = +/-Z, A/D = -/+X, U = upright",
            flush=True,
        )
        started = time.perf_counter()
        pacing_deadline = started
        step = 0
        stopped = False
        next_capture = 0.0
        next_status = 0.0
        try:
            while self.app.is_running() and not self.stop_requested:
                if self.args.steps is not None and step >= self.args.steps:
                    break
                if (
                    self.args.seconds is not None
                    and time.perf_counter() - started >= self.args.seconds
                ):
                    break
                sample = self.stream.poll()
                if not self.world.is_playing():
                    self.movement.clear()
                    if self.world.is_stopped():
                        self.cancel_upright("Stopped")
                    elif self.rotation_constraint.active:
                        self._check_upright_pose(sample)
                    stopped = stopped or self.world.is_stopped()
                    self.world.render()
                    pacing_deadline = time.perf_counter()
                    continue
                if stopped:
                    self.world.reset()
                    self.scene.initialize()
                    self.hand.initialize()
                    self.hand.reset()
                    self.controller.wrist_position = self.initial_wrist.copy()
                    self.controller.filter.reset()
                    self.waiting_for_open = True
                    stopped = False
                if self.movement.consume_reset_request():
                    self.reset_scene()
                if self.rotation_constraint.broken:
                    self.cancel_upright("Force limit reached")
                if self.movement.consume_upright_request():
                    if self.rotation_constraint.active:
                        self.cancel_upright("Cancelled")
                    else:
                        self.start_upright(sample)
                command_sample = sample
                if self.waiting_for_open:
                    if self.is_open_sample(sample):
                        self.waiting_for_open = False
                    else:
                        command_sample = None
                velocity = self._movement_velocity(sample)
                if self.rotation_constraint.active:
                    self.advance_upright(sample)
                    velocity = np.zeros(3)
                self.controller.command(command_sample, self.dt, velocity)
                if self.waiting_for_open:
                    self.controller.status = "Open your hand to start / resume"
                render = step % 4 == 0
                self.world.step(render=False)
                state = self.hand.read_state(self.dt)
                if self.skin and render:
                    self.skin.update(state)
                bottle = self.scene.read_state()
                self.finish_upright_step(bottle)
                pressure = self.controller.pressure(state)
                row = self.metrics.record(
                    state,
                    bottle,
                    sample,
                    pressure,
                    self.controller.signal_valid,
                    (step + 1) * self.dt,
                )
                row["reset_count"] = self.reset_count
                row["control_armed"] = not self.waiting_for_open
                row["hud_mode"] = self.hud.mode if self.hud else None
                row["upright_active"] = self.rotation_constraint.active
                row["upright_message"] = self.upright_message
                row["upright_completed"] = self.upright_completed
                row["upright_progress"] = self.upright_progress
                row["wrist_orientation_wxyz"] = state["wrist_orientation_wxyz"].tolist()
                row["bottle_tilt_degrees"] = self.bottle_tilt_degrees(bottle)
                diagnostics_active = (
                    self.args.diagnostic_seconds is None
                    or time.perf_counter() - started < self.args.diagnostic_seconds
                )
                if self.telemetry and not diagnostics_active:
                    self.telemetry.close()
                    self.telemetry = None
                if render:
                    if self.hud:
                        self.hud.set_upright_status(self.upright_message)
                        if sample:
                            identity = (sample.glove_id, sample.session_id)
                            if (
                                self.hud_identity is not None
                                and self.hud_identity != identity
                            ):
                                self.hud.clear_baseline()
                            self.hud_identity = identity
                        self.hud.update(
                            pressure,
                            sample.raw_adc if sample else None,
                            self.controller.status
                            + (" | AUTO LIFT" if self.motion else ""),
                            signal_valid=sample is not None,
                            received_ns=sample.received_ns if sample else None,
                        )
                    if self.telemetry:
                        self.telemetry.write(json.dumps(row) + "\n")
                    if self.args.status_file and time.perf_counter() >= next_status:
                        self.write_status(started)
                        next_status = time.perf_counter() + 1.0
                    if (
                        diagnostics_active
                        and self.args.capture_directory
                        and step * self.dt >= next_capture
                    ):
                        self.capture(step)
                        next_capture = step * self.dt + self.args.capture_every
                    self.world.render()
                step += 1
                if not self.args.unpaced:
                    pacing_deadline += self.dt
                    remaining = pacing_deadline - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
        except KeyboardInterrupt:
            pass
        result = self.metrics.summary()
        result["udp"] = self.stream.summary()
        result["rejected_joint_geometry"] = self.controller.rejected_poses
        result["pressure_model"] = (
            "PhysX normal contact force / assumed effective area / 1000; kPa"
        )
        result["effective_phalanx_area_m2"] = (
            self.controller.pressure_map.areas.phalanx_m2
        )
        result["effective_palm_area_m2"] = self.controller.pressure_map.areas.palm_m2
        result["hand_surface"] = (
            self.model.diagnostics()
            if self.model
            else {"geometry": "Diagnostic procedural proxy"}
        )
        result["elapsed_wall_seconds"] = time.perf_counter() - started
        result["reset_count"] = self.reset_count
        result["bottle_radius_m"] = self.scene.config.bottle_radius_m
        result["upright_motions_started"] = self.upright_started
        result["upright_motions_completed"] = self.upright_completed
        if self.args.summary:
            self.args.summary.parent.mkdir(parents=True, exist_ok=True)
            self.args.summary.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        return result

    def _movement_velocity(self, sample):
        if self.waiting_for_open:
            if self.motion:
                self.movement.set_key("W", False)
            return np.zeros(3)
        if self.motion:
            velocity = self.motion.velocity(sample, self.dt)
            self.movement.set_key("W", velocity[2] > 0)
            return velocity
        return self.movement.velocity()

    def is_open_sample(self, sample):
        if sample is None or sample.joints21 is None:
            return False
        try:
            target = self.controller.retargeter.retarget(sample.joints21)
        except ValueError:
            return False
        return bool(
            np.max(target.flexion[1:]) < 0.25 and np.max(target.flexion[0]) < 0.5
        )

    def reset_scene(self):
        """An explicit operator reset; never called by a grasp or contact detector."""
        self.cancel_upright("Reset")
        self.hand.reset()
        self.scene.reset()
        self.controller.wrist_position = self.initial_wrist.copy()
        self.controller.filter.reset()
        self.movement.clear()
        self.waiting_for_open = True
        self.reset_count += 1
        if self.motion:
            self.motion = RecordedLiftMotion()
        print("Scene reset; open your hand to resume", flush=True)

    @staticmethod
    def bottle_tilt_degrees(bottle):
        q = np.asarray(bottle["bottle_orientation_wxyz"], dtype=float)
        q = q / np.linalg.norm(q)
        return math.degrees(
            math.acos(float(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
        )

    def start_upright(self, sample):
        if self.waiting_for_open or sample is None or sample.joints21 is None:
            self.upright_message = "U: valid glove control required"
            return
        state, bottle = self.hand.read_state(self.dt), self.scene.read_state()
        try:
            closure = float(
                np.mean(self.controller.retargeter.retarget(sample.joints21).flexion)
            )
        except ValueError:
            self.upright_message = "U: invalid glove pose"
            return
        q = np.asarray(bottle["bottle_orientation_wxyz"], dtype=float)
        q = q / np.linalg.norm(q)
        w, x, y, z = q
        up = np.array(
            (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
        )
        pivot = (
            bottle["bottle_position_m"] - self.scene.config.bottle_height_m * 0.5 * up
        )
        started = self.upright.start(
            state["palm_center_m"],
            state["palm_orientation_wxyz"],
            bottle["bottle_position_m"],
            q,
            contact=state["contact_count"] > 0,
            pivot_m=pivot,
        )
        if not started:
            self.upright_message = (
                "U: already upright"
                if self.upright.status == "already_upright"
                else "U: touch the bottle first"
            )
            return
        try:
            if not self.rotation_constraint.begin(dt=self.dt):
                self.upright.cancel()
                self.upright_message = "U: physical contact required"
                return
        except (RuntimeError, ValueError) as exc:
            self.rotation_constraint.end()
            self.upright.cancel()
            self.upright_message = f"U: {exc}"
            return
        self.upright_peak_closure = closure
        self.upright_pose_generation = sample.pose_generation
        self.upright_contact_loss_s = self.upright_settle_s = 0.0
        self.upright_progress = 0.0
        self.upright_started += 1
        self.upright_message = "U: uprighting 0%"

    def _check_upright_pose(self, sample):
        if (
            sample is None
            or sample.joints21 is None
            or sample.pose_generation != self.upright_pose_generation
        ):
            self.cancel_upright("Signal lost")
            return False
        try:
            closure = float(
                np.mean(self.controller.retargeter.retarget(sample.joints21).flexion)
            )
        except ValueError:
            self.cancel_upright("Invalid pose")
            return False
        self.upright_peak_closure = max(self.upright_peak_closure, closure)
        if (
            self.upright_peak_closure > 0.05
            and closure < 0.5 * self.upright_peak_closure
        ):
            self.cancel_upright("Hand opened")
            return False
        return True

    def advance_upright(self, sample):
        if not self._check_upright_pose(sample):
            return
        contacts = self.hand.read_state(self.dt)["contact_count"]
        self.upright_contact_loss_s = (
            self.upright_contact_loss_s + self.dt if contacts == 0 else 0.0
        )
        if self.upright_contact_loss_s > 0.25:
            self.cancel_upright("Contact lost")
            return
        target = self.upright.advance(self.dt)
        if np.any(
            target.wrist_position_m < self.controller.workspace.minimum
        ) or np.any(target.wrist_position_m > self.controller.workspace.maximum):
            self.cancel_upright("Workspace limit reached")
            return
        self.upright_progress = target.progress
        self.controller.wrist_position = target.wrist_position_m.copy()
        self.hand.set_wrist_orientation(target.wrist_orientation_wxyz)
        self.upright_message = f"U: uprighting {target.progress:.0%}"
        if target.complete:
            self.upright_settle_s += self.dt

    def finish_upright_step(self, bottle):
        if not self.rotation_constraint.active or self.upright.status != "complete":
            return
        tilt = self.bottle_tilt_degrees(bottle)
        if (
            self.upright_settle_s >= 0.2 and tilt < 2.0
        ) or self.upright_settle_s >= 0.6:
            self.rotation_constraint.end()
            self.upright.cancel()
            self.upright_completed += int(tilt < 2.0)
            self.upright_message = (
                f"U: upright complete ({tilt:.1f} deg)"
                if tilt < 2.0
                else f"U: assist ended ({tilt:.1f} deg)"
            )

    def cancel_upright(self, reason):
        self.rotation_constraint.end()
        self.upright.cancel()
        self.upright_progress = 0.0
        self.upright_message = f"U: {reason}"

    def write_status(self, started):
        status = self.metrics.summary()
        status["udp"] = self.stream.summary()
        status["elapsed_wall_seconds"] = time.perf_counter() - started
        status["reset_count"] = self.reset_count
        status["control_armed"] = not self.waiting_for_open
        status["bottle_radius_m"] = self.scene.config.bottle_radius_m
        status["upright_active"] = self.rotation_constraint.active
        status["upright_message"] = self.upright_message
        status["upright_motions_started"] = self.upright_started
        status["upright_motions_completed"] = self.upright_completed
        status["upright_progress"] = self.upright_progress
        path = self.args.status_file
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(path)

    def request_stop(self, *_):
        self.stop_requested = True

    def capture(self, step):
        """Capture the operator view including the fixed tactile and WASD overlays."""
        self.args.capture_directory.mkdir(parents=True, exist_ok=True)
        destination = str(self.args.capture_directory / f"frame_{step:06d}.png")
        if self.args.headless:
            from omni.kit.viewport.utility import (
                capture_viewport_to_file,
                get_active_viewport,
            )

            capture_viewport_to_file(get_active_viewport(), destination)
        else:
            import omni.appwindow
            from omni.kit.renderer.capture import acquire_renderer_capture_interface

            acquire_renderer_capture_interface().capture_next_frame_swapchain_to_file(
                destination, omni.appwindow.get_default_app_window()
            )

    def close(self):
        self.rotation_constraint.close()
        if self.telemetry:
            self.telemetry.close()
        if self.hud:
            self.hud.close()
        if self.skin:
            self.skin.close()
        self.movement.close()
        self.stream.close()
        self.world.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=50051)
    parser.add_argument("--glove-id")
    parser.add_argument("--stale-after", type=positive_float, default=0.35)
    parser.add_argument("--move-speed", type=positive_float, default=0.08)
    parser.add_argument("--pressure-scale", type=positive_float, default=80.0)
    parser.add_argument(
        "--upright-duration",
        type=positive_float,
        default=1.5,
        help="Minimum duration of an explicit contact-upright assist in seconds",
    )
    parser.add_argument(
        "--bottle-radius",
        type=positive_float,
        default=0.022,
        help="Bottle radius in metres; shared by visuals and collision geometry",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-hud", action="store_true")
    parser.add_argument(
        "--mano-assets-dir",
        type=Path,
        help="External licensed DGlove MANO assets directory",
    )
    parser.add_argument(
        "--proxy-hand",
        action="store_true",
        help="Use the procedural diagnostic hand instead of the anatomical MANO surface",
    )
    parser.add_argument(
        "--editor-ui",
        action="store_true",
        help="Keep the Isaac Sim editor panels visible",
    )
    parser.add_argument("--seconds", type=positive_float)
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--unpaced",
        action="store_true",
        help="Run offline physics quickly; live/replay UDP normally requires pacing",
    )
    parser.add_argument(
        "--recorded-lift",
        action="store_true",
        help="Lift automatically during recorded fist pose for verification",
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument(
        "--status-file",
        type=Path,
        help="Atomically update a live diagnostic JSON snapshot every second",
    )
    parser.add_argument(
        "--telemetry", type=Path, help="Write physics telemetry JSONL at render rate"
    )
    parser.add_argument(
        "--python-deps",
        type=Path,
        help="Optional isolated protobuf dependency directory",
    )
    parser.add_argument(
        "--capture-directory",
        type=Path,
        help="Capture operator view PNGs; headless captures scene only",
    )
    parser.add_argument("--capture-every", type=positive_float, default=1.0)
    parser.add_argument(
        "--diagnostic-seconds",
        type=positive_float,
        help="Stop capture/telemetry after this wall duration while keeping the interactive scene running",
    )
    args = parser.parse_args(argv)
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if not args.proxy_hand and args.mano_assets_dir is None:
        parser.error(
            "--mano-assets-dir is required for the anatomical hand; supply DGlove/src/dglove/assets"
        )
    sys.path.insert(0, str(plugin_directory()))
    if args.python_deps:
        sys.path.insert(0, str(args.python_deps.expanduser().resolve(strict=True)))
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": args.headless,
            "width": 1440,
            "height": 900,
            "renderer": "RayTracedLighting",
            "hide_ui": not args.editor_ui,
        }
    )
    demo = None
    try:
        demo = BottleDemo(app, args)
        signal.signal(signal.SIGINT, demo.request_stop)
        signal.signal(signal.SIGTERM, demo.request_stop)
        demo.run()
    finally:
        if demo:
            demo.close()
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
