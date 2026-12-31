# SPDX-FileCopyrightText: Copyright (c) 2026 mwang259. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compliant articulated hand and rigid-object scene for Isaac Sim.

Import this module after starting SimulationApp. Native MANO geometry stays external.
"""

from dataclasses import dataclass
import math
import weakref

import numpy as np


FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")


@dataclass(frozen=True)
class HandPhysicsConfig:
    """SI-unit hand proxy parameters, independent of the input device."""

    wrist_position_m: tuple = (0.0, 0.0, 0.88)
    stiffness_nm_per_rad: float = 0.24
    damping_nms_per_rad: float = 0.018
    max_torque_nm: float = 0.22
    static_friction: float = 1.4
    dynamic_friction: float = 1.1
    phalanx_radius_m: float = 0.008
    phalanx_mass_kg: float = 0.025
    flexion_limit_rad: float = 1.65
    spread_limit_rad: float = 0.28
    contact_offset_m: float = 0.0007
    rest_offset_m: float = 0.0
    contact_area_m2: float = 0.00012
    spread_stiffness_nm_per_rad: float = 4.0
    spread_damping_nms_per_rad: float = 0.12
    spread_max_torque_nm: float = 1.0
    thumb_drive_scale: float = 3.0
    thumb_opposition_limit_rad: float = 1.2
    root_path: str = "/World/GloveHand"

    def __post_init__(self):
        for name in (
            "stiffness_nm_per_rad",
            "damping_nms_per_rad",
            "max_torque_nm",
            "phalanx_radius_m",
            "phalanx_mass_kg",
            "flexion_limit_rad",
            "spread_limit_rad",
            "contact_area_m2",
            "contact_offset_m",
            "spread_stiffness_nm_per_rad",
            "spread_damping_nms_per_rad",
            "spread_max_torque_nm",
            "thumb_drive_scale",
            "thumb_opposition_limit_rad",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("static_friction", "dynamic_friction", "rest_offset_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.rest_offset_m >= self.contact_offset_m:
            raise ValueError("rest_offset_m must be smaller than contact_offset_m")
        if (
            np.asarray(self.wrist_position_m).shape != (3,)
            or not np.isfinite(self.wrist_position_m).all()
        ):
            raise ValueError("wrist_position_m must contain three finite coordinates")


@dataclass(frozen=True)
class BottleSceneConfig:
    """Dimensions and dynamics for the demonstration object."""

    table_height_m: float = 0.75
    bottle_radius_m: float = 0.030
    bottle_height_m: float = 0.22
    bottle_mass_kg: float = 0.35
    bottle_xy_m: tuple = (0.052, 0.046)
    static_friction: float = 1.4
    dynamic_friction: float = 1.1
    root_path: str = "/World/Demo"

    def __post_init__(self):
        for name in (
            "table_height_m",
            "bottle_radius_m",
            "bottle_height_m",
            "bottle_mass_kg",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            np.asarray(self.bottle_xy_m).shape != (2,)
            or not np.isfinite(self.bottle_xy_m).all()
        ):
            raise ValueError("bottle_xy_m must contain two finite coordinates")


def _xform(stage, path, position=(0.0, 0.0, 0.0)):
    from pxr import Gf, UsdGeom

    prim = UsdGeom.Xform.Define(stage, path)
    prim.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    prim.AddOrientOp().Set(Gf.Quatf(1.0))
    return prim.GetPrim()


def _rotation_quaternion(matrix):
    from pxr import Gf
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def _palm_hull(stage, path, rig):
    from pxr import Gf, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull

    points = np.asarray(rig.vertices_scene_m)[np.asarray(rig.weights)[:, 0] > 0.3]
    hull = ConvexHull(points)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, point)) for point in points])
    mesh.CreateFaceVertexCountsAttr([3] * len(hull.simplices))
    mesh.CreateFaceVertexIndicesAttr(hull.simplices.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateVisibilityAttr("invisible")
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
        "convexHull"
    )
    return mesh.GetPrim()


def _material(stage, path, color, opacity=1.0):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.34)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _bind_visual(prim, material):
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)


def _physics_material(stage, path, static_friction, dynamic_friction):
    from pxr import UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(float(static_friction))
    api.CreateDynamicFrictionAttr(float(dynamic_friction))
    api.CreateRestitutionAttr(0.0)
    return material


def _collider(prim, material, contact_offset=0.0007, rest_offset=0.0):
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    UsdPhysics.CollisionAPI.Apply(prim)
    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    collision.CreateContactOffsetAttr(float(contact_offset))
    collision.CreateRestOffsetAttr(float(rest_offset))
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def _rigid(prim, mass, disable_gravity=False):
    from pxr import PhysxSchema, UsdPhysics

    UsdPhysics.RigidBodyAPI.Apply(prim)
    # Reporters must exist before reset; adding one can rebuild an active articulation.
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    api.CreateDisableGravityAttr(bool(disable_gravity))
    api.CreateEnableCCDAttr(True)
    api.CreateLinearDampingAttr(0.02)
    api.CreateAngularDampingAttr(0.02)
    api.CreateSolverPositionIterationCountAttr(16)
    api.CreateSolverVelocityIterationCountAttr(4)
    api.CreateMaxDepenetrationVelocityAttr(0.4)


def _cube(stage, path, position, size, material):
    from pxr import Gf, UsdGeom

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    cube.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    _bind_visual(cube.GetPrim(), material)
    return cube.GetPrim()


def _cylinder(stage, path, position, radius, height, material):
    from pxr import Gf, UsdGeom

    cylinder = UsdGeom.Cylinder.Define(stage, path)
    cylinder.CreateRadiusAttr(float(radius))
    cylinder.CreateHeightAttr(float(height))
    cylinder.CreateAxisAttr("Z")
    cylinder.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    _bind_visual(cylinder.GetPrim(), material)
    return cylinder.GetPrim()


class BottleScene:
    """Rigid bottle state; all motion after reset is solved by PhysX."""

    def __init__(self, stage, config=None):
        from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

        self.stage = stage
        self.config = config or BottleSceneConfig()
        config = self.config
        self.root_path = config.root_path
        if stage.GetPrimAtPath(self.root_path):
            raise ValueError(f"Scene path already exists: {self.root_path}")
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        _xform(stage, self.root_path)
        looks = f"{self.root_path}/Looks"
        desk_material = _material(stage, f"{looks}/Desk", (0.29, 0.23, 0.17))
        leg_material = _material(stage, f"{looks}/Legs", (0.14, 0.18, 0.23))
        floor_material = _material(stage, f"{looks}/Floor", (0.10, 0.13, 0.18))
        water_material = _material(stage, f"{looks}/Water", (0.30, 0.71, 0.84))
        cap_material = _material(stage, f"{looks}/Cap", (0.05, 0.28, 0.82))
        label_material = _material(stage, f"{looks}/Label", (0.84, 0.93, 0.98))
        physics = _physics_material(
            stage, f"{looks}/Friction", config.static_friction, config.dynamic_friction
        )
        table = _cube(
            stage,
            f"{self.root_path}/Table",
            (0.0, 0.05, config.table_height_m - 0.025),
            (0.9, 0.65, 0.05),
            desk_material,
        )
        _collider(table, physics)
        for index, (x, y) in enumerate(
            ((-0.35, -0.20), (-0.35, 0.30), (0.35, -0.20), (0.35, 0.30))
        ):
            _cube(
                stage,
                f"{self.root_path}/Leg{index}",
                (x, y, (config.table_height_m - 0.05) / 2),
                (0.035, 0.035, config.table_height_m - 0.05),
                leg_material,
            )
        floor = _cube(
            stage,
            f"{self.root_path}/Floor",
            (0.0, 0.0, -0.025),
            (4.0, 4.0, 0.05),
            floor_material,
        )
        _collider(floor, physics)

        self.bottle_path = f"{self.root_path}/Bottle"
        self.initial_position_m = np.array(
            (
                *config.bottle_xy_m,
                config.table_height_m + config.bottle_height_m / 2 + 0.001,
            )
        )
        bottle = _xform(stage, self.bottle_path, self.initial_position_m)
        _rigid(bottle, config.bottle_mass_kg)
        h, r = config.bottle_height_m, config.bottle_radius_m
        body = _cylinder(
            stage,
            f"{self.bottle_path}/Body",
            (0, 0, -0.1477 * h),
            r,
            0.7045 * h,
            water_material,
        )
        _collider(body, physics)
        neck = _cylinder(
            stage,
            f"{self.bottle_path}/Neck",
            (0, 0, 0.375 * h),
            r * 0.46,
            0.1136 * h,
            water_material,
        )
        _collider(neck, physics)
        cap = _cylinder(
            stage,
            f"{self.bottle_path}/Cap",
            (0, 0, 0.4659 * h),
            r * 0.50,
            0.0682 * h,
            cap_material,
        )
        _collider(cap, physics)
        _cylinder(
            stage,
            f"{self.bottle_path}/Label",
            (0, 0, -0.03 * h),
            r + 0.00025,
            0.19 * h,
            label_material,
        )
        shoulder = UsdGeom.Mesh.Define(stage, f"{self.bottle_path}/Shoulder")
        vertices = []
        for z, radius in ((0.2045 * h, r), (0.3182 * h, r * 0.46)):
            vertices.extend(
                (radius * math.cos(a), radius * math.sin(a), z)
                for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)
            )
        indices = []
        for i in range(48):
            indices.extend((i, (i + 1) % 48, (i + 1) % 48 + 48, i + 48))
        shoulder.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices])
        shoulder.CreateFaceVertexCountsAttr([4] * 48)
        shoulder.CreateFaceVertexIndicesAttr(indices)
        shoulder.CreateSubdivisionSchemeAttr("none")
        _bind_visual(shoulder.GetPrim(), water_material)
        _collider(shoulder.GetPrim(), physics)
        UsdPhysics.MeshCollisionAPI.Apply(shoulder.GetPrim()).CreateApproximationAttr(
            "convexHull"
        )
        self.bottle_view = None
        dome = UsdLux.DomeLight.Define(stage, f"{self.root_path}/DomeLight")
        dome.CreateIntensityAttr(900)
        key = UsdLux.DistantLight.Define(stage, f"{self.root_path}/KeyLight")
        key.CreateIntensityAttr(2500)
        key.AddRotateXYZOp().Set(Gf.Vec3f(315, 20, 20))

    def initialize(self):
        from isaacsim.core.prims import RigidPrim

        self.bottle_view = RigidPrim(
            self.bottle_path, name="dayanglove_bottle", reset_xform_properties=False
        )
        self.bottle_view.initialize()

    def reset(self):
        """Restore the initial bottle state on an explicit scene-reset request."""
        if self.bottle_view is None or not self.bottle_view.is_physics_handle_valid():
            raise RuntimeError(
                "Call initialize() with a running physics scene before reset()"
            )
        ContactRotationConstraint.end_for_body(self.stage, self.bottle_path)
        self.bottle_view.set_world_poses(
            positions=self.initial_position_m[None, :].astype(np.float32),
            orientations=np.array(((1.0, 0.0, 0.0, 0.0),), dtype=np.float32),
        )
        self.bottle_view.set_velocities(np.zeros((1, 6), dtype=np.float32))

    def close(self):
        """Remove any temporary operator constraint involving this bottle."""
        ContactRotationConstraint.close_for_body(self.stage, self.bottle_path)

    def read_state(self):
        if self.bottle_view is None:
            raise RuntimeError("Call initialize() after World.reset()")
        position, orientation = self.bottle_view.get_world_poses()
        return {
            "bottle_position_m": np.asarray(position[0]).copy(),
            "bottle_orientation_wxyz": np.asarray(orientation[0]).copy(),
            "bottle_velocity_mps": np.asarray(
                self.bottle_view.get_linear_velocities()[0]
            ).copy(),
            "bottle_angular_velocity_rps": np.asarray(
                self.bottle_view.get_angular_velocities()[0]
            ).copy(),
        }


def create_bottle_scene(stage, config=None):
    return BottleScene(stage, config)


class IsaacHandBackend:
    """Force-limited physical pose follower on a translated kinematic mount."""

    def __init__(self, stage, config=None, contact_object_paths=None, rig=None):
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        self.stage = stage
        self.rig = rig
        self.config = config or HandPhysicsConfig()
        config = self.config
        self.root_path = config.root_path
        if stage.GetPrimAtPath(self.root_path):
            raise ValueError(f"Hand path already exists: {self.root_path}")
        self.wrist_position_m = np.asarray(config.wrist_position_m, dtype=float).copy()
        self.wrist_orientation_wxyz = np.array((1.0, 0.0, 0.0, 0.0))
        self.targets_rad = np.zeros((5, 3))
        self.spread_targets_rad = np.zeros(5)
        self.minimum_contact_separation_m = 0.0
        self.contact_count = 0
        self.articulation = None
        self.contact_view = None
        self.contact_object_paths = list(contact_object_paths or [])
        if not self.contact_object_paths:
            raise ValueError(
                "contact_object_paths must name the bodies whose normal forces are measured"
            )
        if any(not stage.GetPrimAtPath(path) for path in self.contact_object_paths):
            raise ValueError("Every contact object path must exist on the stage")
        self.phalanx_lengths_m = np.array(
            (
                (0.038, 0.026, 0.021),
                (0.043, 0.028, 0.021),
                (0.046, 0.030, 0.023),
                (0.043, 0.028, 0.021),
                (0.035, 0.023, 0.019),
            )
        )
        self.knuckle_positions_m = np.array(
            (
                (-0.040, 0.105, -0.020),
                (0.0, 0.0, 0.033),
                (0.0, 0.0, 0.011),
                (0.0, 0.0, -0.011),
                (-0.004, 0.0, -0.033),
            )
        )
        self._spread_lower = np.full(5, -config.spread_limit_rad, dtype=float)
        self._spread_upper = np.full(5, config.spread_limit_rad, dtype=float)
        if rig is not None:
            self.phalanx_lengths_m = np.asarray(rig.bone_lengths_m, dtype=float)
            self.knuckle_positions_m = np.asarray(rig.bone_origins_m, dtype=float)[
                :, 0
            ].copy()
            self._spread_lower[0] = 0.0
            self._spread_upper[0] = config.thumb_opposition_limit_rad
            if self.phalanx_lengths_m.shape != (5, 3) or np.asarray(
                rig.bone_frames
            ).shape != (5, 3, 3, 3):
                raise ValueError(
                    "Native rig must provide lengths (5,3) and bone_frames (5,3,3,3)"
                )
        self.bone_bind_centers_m = np.zeros((5, 3, 3))
        self.flexion_limits_rad = np.tile((0.0, config.flexion_limit_rad), (5, 3, 1))
        self.contact_areas_m2 = np.full((5, 3), config.contact_area_m2)
        self._finger_paths = []
        self._flexion_joint_names = []
        self._spread_joint_names = []
        _xform(stage, self.root_path)
        white = _material(stage, f"{self.root_path}/Looks/White", (0.94, 0.95, 0.97))
        physics = _physics_material(
            stage,
            f"{self.root_path}/Looks/Friction",
            config.static_friction,
            config.dynamic_friction,
        )
        palm_path = f"{self.root_path}/Palm"
        palm = _xform(stage, palm_path, self.wrist_position_m)
        _rigid(palm, 0.30, True)
        if rig is None:
            shape = _cube(
                stage,
                f"{palm_path}/Shape",
                (-0.033, -0.002, 0.0),
                (0.065, 0.020, 0.096),
                white,
            )
            metacarpal = UsdGeom.Capsule.Define(stage, f"{palm_path}/ThumbMetacarpal")
            metacarpal.CreateAxisAttr("Y")
            metacarpal.CreateRadiusAttr(0.010)
            metacarpal.CreateHeightAttr(0.085)
            metacarpal.AddTranslateOp().Set(Gf.Vec3d(-0.040, 0.0525, -0.020))
            _bind_visual(metacarpal.GetPrim(), white)
        else:
            shape = _palm_hull(stage, f"{palm_path}/Shape", rig)
        _collider(shape, physics, config.contact_offset_m, config.rest_offset_m)
        self.palm_path = palm_path
        UsdPhysics.ArticulationRootAPI.Apply(palm)
        articulation_api = PhysxSchema.PhysxArticulationAPI.Apply(palm)
        articulation_api.CreateEnabledSelfCollisionsAttr(False)
        articulation_api.CreateSolverPositionIterationCountAttr(16)
        articulation_api.CreateSolverVelocityIterationCountAttr(4)
        self.mount_path = f"{self.root_path}Mount"
        mount_body = _xform(stage, self.mount_path, self.wrist_position_m)
        _rigid(mount_body, 1.0, True)
        UsdPhysics.RigidBodyAPI(mount_body).CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxRigidBodyAPI(mount_body).CreateEnableCCDAttr(False)
        UsdPhysics.MassAPI(mount_body).CreateDiagonalInertiaAttr(Gf.Vec3f(0.01))
        mount = UsdPhysics.FixedJoint.Define(stage, f"{self.root_path}/Joints/Mount")
        mount.CreateBody0Rel().SetTargets([self.mount_path])
        mount.CreateBody1Rel().SetTargets([palm_path])
        mount.CreateExcludeFromArticulationAttr(True)
        mount.CreateLocalPos0Attr(Gf.Vec3f(0.0))
        mount.CreateLocalPos1Attr(Gf.Vec3f(0.0))

        for finger, name in enumerate(FINGER_NAMES):
            base = self.knuckle_positions_m[finger]
            spread_path = f"{self.root_path}/{name}/SpreadBody"
            spread_body = _xform(stage, spread_path, self.wrist_position_m + base)
            _rigid(spread_body, 0.005, True)
            mass = UsdPhysics.MassAPI(spread_body)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-6, 1e-6, 1e-6))
            spread_name = f"{name}_spread"
            self._spread_joint_names.append(spread_name)
            self._joint(
                spread_name,
                palm_path,
                spread_path,
                base,
                np.zeros(3),
                "X" if rig is not None and finger == 0 else "Y",
                self._spread_lower[finger],
                self._spread_upper[finger],
                False,
                joint_frame=np.diag((-1.0, -1.0, 1.0))
                if rig is not None and finger == 0
                else None,
            )
            parent_path = spread_path
            running_x = float(base[0])
            parent_frame = np.eye(3)
            previous_center = base.copy()
            for segment, length in enumerate(self.phalanx_lengths_m[finger]):
                link_path = f"{self.root_path}/{name}/Phalanx{segment}"
                if rig is None:
                    center = np.array((running_x + length / 2, base[1], base[2]))
                    frame = np.eye(3)
                    radius = config.phalanx_radius_m
                    origin = center - np.array((length / 2, 0, 0))
                else:
                    origin = np.asarray(rig.bone_origins_m[finger, segment])
                    center = (
                        origin + np.asarray(rig.bone_endpoints_m[finger, segment])
                    ) / 2
                    frame = np.asarray(rig.bone_frames[finger, segment])
                    radius = float(
                        getattr(
                            rig, "radii_m", np.full((5, 3), config.phalanx_radius_m)
                        )[finger, segment]
                    )
                if rig is not None:
                    radius = min(radius, length * 0.45, 0.015)
                position = self.wrist_position_m + center
                self.bone_bind_centers_m[finger, segment] = center
                link = _xform(stage, link_path, position)
                link.GetAttribute("xformOp:orient").Set(_rotation_quaternion(frame))
                _rigid(link, config.phalanx_mass_kg, True)
                capsule = UsdGeom.Capsule.Define(stage, f"{link_path}/Shape")
                capsule.CreateAxisAttr("X")
                capsule.CreateRadiusAttr(radius)
                capsule.CreateHeightAttr(float(max(length - 2 * radius, 0.003)))
                _bind_visual(capsule.GetPrim(), white)
                if rig is not None:
                    capsule.CreateVisibilityAttr("invisible")
                _collider(
                    capsule.GetPrim(),
                    physics,
                    config.contact_offset_m,
                    config.rest_offset_m,
                )
                joint_name = f"{name}_flexion{segment}"
                self._flexion_joint_names.append(joint_name)
                parent_anchor = parent_frame.T @ (origin - previous_center)
                # Native CMC opposition (-palm X) and abduction (+palm Y) need independent axes.
                # Reusing a flexion axis for both bends the thumb away from the grasp.
                self._joint(
                    joint_name,
                    parent_path,
                    link_path,
                    parent_anchor,
                    np.array((-length / 2, 0, 0)),
                    "Y" if rig is not None and finger == 0 and segment == 0 else "Z",
                    0.0,
                    config.flexion_limit_rad,
                    finger == 0 and rig is None,
                    parent_frame=parent_frame,
                    child_frame=frame,
                    joint_frame=np.eye(3)
                    if rig is not None and finger == 0 and segment == 0
                    else frame,
                )
                self._finger_paths.append(link_path)
                parent_path = link_path
                running_x += length
                parent_frame = frame
                previous_center = center
        self._palm_shape_path = f"{palm_path}/Shape"

    def _joint(
        self,
        name,
        parent_path,
        child_path,
        parent_anchor,
        child_anchor,
        axis,
        lower,
        upper,
        reverse,
        parent_frame=None,
        child_frame=None,
        joint_frame=None,
    ):
        from pxr import Gf, UsdPhysics

        joint = UsdPhysics.RevoluteJoint.Define(
            self.stage, f"{self.root_path}/Joints/{name}"
        )
        joint.CreateBody0Rel().SetTargets([parent_path])
        joint.CreateBody1Rel().SetTargets([child_path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, parent_anchor)))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*map(float, child_anchor)))
        parent_frame = np.eye(3) if parent_frame is None else parent_frame
        child_frame = np.eye(3) if child_frame is None else child_frame
        joint_frame = np.eye(3) if joint_frame is None else joint_frame
        if reverse:
            joint_frame = joint_frame @ np.diag((1.0, -1.0, -1.0))
        joint.CreateLocalRot0Attr(_rotation_quaternion(parent_frame.T @ joint_frame))
        joint.CreateLocalRot1Attr(_rotation_quaternion(child_frame.T @ joint_frame))
        joint.CreateAxisAttr(axis)
        joint.CreateLowerLimitAttr(math.degrees(lower))
        joint.CreateUpperLimitAttr(math.degrees(upper))
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        is_spread = name.endswith("_spread")
        scale = (
            self.config.thumb_drive_scale
            if name.startswith("thumb_") and not is_spread
            else 1.0
        )
        drive.CreateStiffnessAttr(
            self.config.spread_stiffness_nm_per_rad
            if is_spread
            else self.config.stiffness_nm_per_rad * scale
        )
        drive.CreateDampingAttr(
            self.config.spread_damping_nms_per_rad
            if is_spread
            else self.config.damping_nms_per_rad * scale
        )
        drive.CreateMaxForceAttr(
            self.config.spread_max_torque_nm
            if is_spread
            else self.config.max_torque_nm * scale
        )
        drive.CreateTargetPositionAttr(0.0)

    def initialize(self):
        """Bind tensor views after World.reset(), before reading or controlling."""
        from isaacsim.core.prims import Articulation, RigidPrim
        import omni.physics.tensors

        self._mount_sim = omni.physics.tensors.create_simulation_view("numpy")
        self._mount_sim.set_subspace_roots("/")
        self._mount_view = self._mount_sim.create_rigid_body_view(self.mount_path)
        self._mount_target = np.array(
            [[*self.wrist_position_m, *self.wrist_orientation_wxyz[[1, 2, 3, 0]]]],
            dtype=np.float32,
        )
        self._mount_index = np.array([0], dtype=np.int32)
        self.articulation = Articulation(
            self.root_path, name="dayanglove_hand", reset_xform_properties=False
        )
        self.articulation.initialize()
        names = self.articulation.dof_names
        self._flexion_indices = np.array(
            [names.index(name) for name in self._flexion_joint_names]
        )
        self._spread_indices = np.array(
            [names.index(name) for name in self._spread_joint_names]
        )
        self._targets_all = np.zeros((1, len(names)), dtype=np.float32)
        stiffness = np.full_like(self._targets_all, self.config.stiffness_nm_per_rad)
        damping = np.full_like(self._targets_all, self.config.damping_nms_per_rad)
        stiffness[0, self._flexion_indices[:3]] *= self.config.thumb_drive_scale
        damping[0, self._flexion_indices[:3]] *= self.config.thumb_drive_scale
        stiffness[0, self._spread_indices] = self.config.spread_stiffness_nm_per_rad
        damping[0, self._spread_indices] = self.config.spread_damping_nms_per_rad
        self.articulation.set_gains(kps=stiffness, kds=damping)
        paths = self._finger_paths + [self.palm_path]
        # PhysX requires one filter group for each sensor-path pattern.
        self.contact_view = RigidPrim(
            paths,
            name="dayanglove_hand_contacts",
            reset_xform_properties=False,
            track_contact_forces=True,
            prepare_contact_sensors=False,
            contact_filter_prim_paths_expr=[
                self.contact_object_paths.copy() for _ in paths
            ],
            max_contact_count=1024,
        )
        self.contact_view.initialize()
        self._path_order = [self.contact_view.prim_paths.index(path) for path in paths]

    def reset(self):
        """Restore the mounted hand between physics steps on an explicit reset."""
        if self.articulation is None or not self.articulation.is_physics_handle_valid():
            raise RuntimeError(
                "Call initialize() with a running physics scene before reset()"
            )
        ContactRotationConstraint.end_for_hand(self)
        self.wrist_position_m = np.asarray(
            self.config.wrist_position_m, dtype=float
        ).copy()
        self.wrist_orientation_wxyz[:] = (1.0, 0.0, 0.0, 0.0)
        self.targets_rad.fill(0.0)
        self.spread_targets_rad.fill(0.0)
        self._targets_all.fill(0.0)
        self._mount_target[0] = (*self.wrist_position_m, 0.0, 0.0, 0.0, 1.0)
        # Teleport only for this explicit reset; normal motion uses kinematic targets.
        self._mount_view.set_transforms(self._mount_target, self._mount_index)
        self._mount_view.set_kinematic_targets(self._mount_target, self._mount_index)
        self.articulation.set_world_poses(
            positions=self.wrist_position_m[None, :].astype(np.float32),
            orientations=np.array(((1.0, 0.0, 0.0, 0.0),), dtype=np.float32),
        )
        self.articulation.set_joint_positions(self._targets_all)
        self.articulation.set_joint_velocities(self._targets_all)
        self.articulation.set_velocities(np.zeros((1, 6), dtype=np.float32))
        self.articulation.set_joint_position_targets(self._targets_all)
        self.minimum_contact_separation_m = 0.0
        self.contact_count = 0

    def set_wrist_orientation(self, orientation_wxyz):
        """Set a world rotation target for the mounted hand, preserving translation."""
        if self.articulation is None or not self.articulation.is_physics_handle_valid():
            raise RuntimeError(
                "Call initialize() with running physics before setting orientation"
            )
        orientation = np.asarray(orientation_wxyz, dtype=float)
        if orientation.shape != (4,) or not np.isfinite(orientation).all():
            raise ValueError("Expected a finite wxyz quaternion")
        norm = float(np.linalg.norm(orientation))
        if norm < 1e-8:
            raise ValueError("Wrist quaternion must have nonzero length")
        orientation = orientation / norm
        if np.dot(orientation, self.wrist_orientation_wxyz) < 0:
            orientation = -orientation
        self.wrist_orientation_wxyz = orientation.copy()
        self._mount_target[0, 3:] = orientation[[1, 2, 3, 0]]
        self._mount_view.set_kinematic_targets(self._mount_target, self._mount_index)

    def close(self):
        """Remove operator-assist constraints before tearing down the scene."""
        ContactRotationConstraint.close_for_hand(self)

    def set_targets(self, flexion_5x3, wrist_position=None, spread_5=None):
        if self.articulation is None:
            raise RuntimeError("Call initialize() after World.reset()")
        targets = np.asarray(flexion_5x3, dtype=float)
        if targets.shape != (5, 3) or not np.isfinite(targets).all():
            raise ValueError("flexion_5x3 must be finite with shape (5, 3)")
        self.targets_rad = np.clip(targets, 0.0, self.config.flexion_limit_rad)
        if spread_5 is not None:
            spread = np.asarray(spread_5, dtype=float)
            if spread.shape != (5,) or not np.isfinite(spread).all():
                raise ValueError("spread_5 must be finite with shape (5,)")
            self.spread_targets_rad = np.clip(
                spread, self._spread_lower, self._spread_upper
            )
        self._targets_all[0, self._flexion_indices] = self.targets_rad.reshape(-1)
        self._targets_all[0, self._spread_indices] = self.spread_targets_rad
        self.articulation.set_joint_position_targets(self._targets_all)
        if wrist_position is not None:
            position = np.asarray(wrist_position, dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("wrist_position must contain three finite coordinates")
            if not np.array_equal(position, self.wrist_position_m):
                self._mount_target[0, :3] = position
                self.wrist_position_m = position.copy()
        # Kinematic targets carry velocity into friction; teleporting the articulation does not.
        self._mount_view.set_kinematic_targets(self._mount_target, self._mount_index)

    def _contact_normal_forces(self, dt):
        data = self.contact_view.get_contact_force_data(dt=dt)
        force, counts, starts = (
            np.asarray(data[0]).reshape(-1),
            np.asarray(data[4]),
            np.asarray(data[5]),
        )
        totals = np.zeros(len(self._path_order))
        distances = np.asarray(data[3]).reshape(-1)
        self.minimum_contact_separation_m = 0.0
        self.contact_count = 0
        # Sum scalar contact magnitudes before aggregation, preserving opposing normals.
        for row in range(len(totals)):
            for count, start in zip(counts[row].reshape(-1), starts[row].reshape(-1)):
                start, count = int(start), int(count)
                totals[row] += np.abs(force[start : start + count]).sum()
                if count:
                    self.minimum_contact_separation_m = min(
                        self.minimum_contact_separation_m,
                        float(distances[start : start + count].min()),
                    )
                    self.contact_count += count
        return totals[self._path_order]

    def read_state(self, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if self.articulation is None or self.contact_view is None:
            raise RuntimeError("Call initialize() after World.reset()")
        positions = np.asarray(self.articulation.get_joint_positions()[0])
        centers, orientations = self.contact_view.get_world_poses()
        orientations = np.asarray(orientations)[self._path_order]
        centers = np.asarray(centers)[self._path_order]
        forces = self._contact_normal_forces(dt)
        return {
            "positions_rad": positions[self._flexion_indices].reshape(5, 3).copy(),
            "spread_positions_rad": positions[self._spread_indices].copy(),
            "spread_targets_rad": self.spread_targets_rad.copy(),
            "targets_rad": self.targets_rad.copy(),
            "contact_forces_n": forces[:15].reshape(5, 3),
            "palm_contact_force_n": float(forces[15]),
            "phalanx_centers_m": centers[:15].reshape(5, 3, 3).copy(),
            "phalanx_orientations_wxyz": orientations[:15].reshape(5, 3, 4).copy(),
            "palm_orientation_wxyz": orientations[15].copy(),
            "palm_center_m": centers[15].copy(),
            "wrist_position_m": self.wrist_position_m.copy(),
            "wrist_orientation_wxyz": self.wrist_orientation_wxyz.copy(),
            "contact_areas_m2": self.contact_areas_m2.copy(),
            "minimum_contact_separation_m": self.minimum_contact_separation_m,
            "contact_count": self.contact_count,
        }


class ContactRotationConstraint:
    """Temporary, breakable weld for an explicit operator rotation request.

    Normal grasping never creates this constraint. Call begin/end between steps.
    """

    _instances = weakref.WeakSet()

    def __init__(
        self, stage, hand, bottle_path, break_force_n=50.0, break_torque_nm=5.0
    ):
        from pxr import UsdPhysics

        if not all(
            math.isfinite(x) and x > 0 for x in (break_force_n, break_torque_nm)
        ):
            raise ValueError(
                "Constraint break force and torque must be finite and positive"
            )
        prim = stage.GetPrimAtPath(bottle_path)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError("The assisted object must be an existing rigid body")
        if bottle_path not in hand.contact_object_paths:
            raise ValueError(
                "The assisted body must be an explicit hand contact filter"
            )
        self.stage, self.hand, self.bottle_path = stage, hand, bottle_path
        identifier = bottle_path.strip("/").replace("/", "_")
        self.joint_path = f"{hand.root_path}/OperatorAssistance/{identifier}"
        if any(
            item.stage == stage and item.joint_path == self.joint_path
            for item in tuple(self._instances)
        ):
            raise ValueError("The rotation constraint path already has a live owner")
        self.break_force_n, self.break_torque_nm = break_force_n, break_torque_nm
        self._active, self._closed, self.broken = False, False, False
        existing = stage.GetPrimAtPath(self.joint_path)
        if existing:
            joint = UsdPhysics.FixedJoint(existing)
            same_bodies = (
                joint
                and [str(path) for path in joint.GetBody0Rel().GetTargets()]
                == [hand.palm_path]
                and [str(path) for path in joint.GetBody1Rel().GetTargets()]
                == [bottle_path]
            )
            if not same_bodies or joint.GetJointEnabledAttr().Get() is not False:
                raise ValueError(
                    "The rotation constraint path is already owned or active"
                )
        self._owns_joint = bool(existing)
        self._body_view = None
        self._subscription = None
        self._instances.add(self)

    @property
    def is_active(self):
        return (
            self._active
            and not self.broken
            and bool(self.stage.GetPrimAtPath(self.joint_path))
        )

    @property
    def active(self):
        return self.is_active

    @property
    def status(self):
        if self._closed:
            return "closed"
        if self.broken:
            return "broken"
        return "active" if self.is_active else "idle"

    def _has_contact(self, dt):
        index = self.hand.contact_object_paths.index(self.bottle_path)
        data = self.hand.contact_view.get_contact_force_data(dt=dt)
        force, counts, starts, separations = (
            np.asarray(data[0]).reshape(-1),
            np.asarray(data[4]),
            np.asarray(data[5]),
            np.asarray(data[3]).reshape(-1),
        )
        for row in range(len(counts)):
            start, count = int(starts[row, index]), int(counts[row, index])
            points = slice(start, start + count)
            if count and np.any(
                (separations[points] <= self.hand.config.contact_offset_m)
                & (np.abs(force[points]) > 0.0)
            ):
                return True
        return False

    def begin(self, dt=1.0):
        """Capture current physical relative pose; return False without physical contact."""
        from pxr import Gf, UsdPhysics
        import omni.physx
        from scipy.spatial.transform import Rotation

        if self._closed:
            raise RuntimeError("The rotation constraint has been closed")
        if self._active or (
            self.stage.GetPrimAtPath(self.joint_path) and not self._owns_joint
        ):
            raise RuntimeError("The rotation constraint is already active")
        if (
            self.hand.articulation is None
            or not self.hand.articulation.is_physics_handle_valid()
        ):
            raise RuntimeError(
                "Initialize the hand with running physics before beginning assistance"
            )
        if not self._has_contact(dt):
            return False
        self._body_view = self.hand._mount_sim.create_rigid_body_view(self.bottle_path)
        transform = np.asarray(self._body_view.get_transforms()[0]).copy()
        palm_positions, palm_orientations = self.hand.articulation.get_world_poses()
        palm_position = np.asarray(palm_positions[0], dtype=float)
        palm_rotation = Rotation.from_quat(
            np.asarray(palm_orientations[0])[[1, 2, 3, 0]]
        ).as_matrix()
        body_rotation = Rotation.from_quat(transform[3:]).as_matrix()
        anchor = palm_rotation.T @ (transform[:3] - palm_position)
        self._owns_joint = True
        try:
            joint = UsdPhysics.FixedJoint.Define(self.stage, self.joint_path)
            joint.CreateJointEnabledAttr(False)
            joint.CreateBody0Rel().SetTargets([self.hand.palm_path])
            joint.CreateBody1Rel().SetTargets([self.bottle_path])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, anchor)))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
            joint.CreateLocalRot0Attr(
                _rotation_quaternion(palm_rotation.T @ body_rotation)
            )
            joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
            joint.CreateExcludeFromArticulationAttr(True)
            joint.CreateCollisionEnabledAttr(True)
            joint.CreateBreakForceAttr(float(self.break_force_n))
            joint.CreateBreakTorqueAttr(float(self.break_torque_nm))
            joint.GetJointEnabledAttr().Set(True)
            self.broken = False
            self._active = True
            if self._subscription is None:
                self._subscription = (
                    omni.physx.get_physx_interface()
                    .get_simulation_event_stream_v2()
                    .create_subscription_to_pop(self._on_simulation_event)
                )
            return True
        except Exception:
            self.end()
            raise

    def _on_simulation_event(self, event):
        from pxr import PhysicsSchemaTools
        from omni.physx.bindings._physx import SimulationEvent

        if event.type == int(SimulationEvent.JOINT_BREAK):
            encoded = event.payload["jointPath"]
            path = str(PhysicsSchemaTools.decodeSdfPath(encoded[0], encoded[1]))
            if self._active and path == self.joint_path:
                # Cleanup is deferred to the operator loop, outside the physics callback.
                self.broken = True

    def end(self):
        """Disable the native constraint without changing the dynamic object's state."""
        from pxr import UsdPhysics

        was_active = self._active
        if self._owns_joint and self.stage.GetPrimAtPath(self.joint_path):
            # Isaac Sim 5.1 deletes articulation tensor handles on any USD prim deletion.
            # Disabling removes the PhysX constraint and keeps a reusable inert prim.
            joint = UsdPhysics.FixedJoint(self.stage.GetPrimAtPath(self.joint_path))
            joint.CreateJointEnabledAttr(False)
        self._active = False
        self.broken = False
        return was_active

    def close(self):
        if self._closed:
            return
        self.end()
        self._owns_joint = False
        self._subscription = None
        self._body_view = None
        self._closed = True
        self._instances.discard(self)

    @classmethod
    def end_for_hand(cls, hand):
        for constraint in tuple(cls._instances):
            if constraint.hand is hand:
                constraint.end()

    @classmethod
    def end_for_body(cls, stage, body_path):
        for constraint in tuple(cls._instances):
            if constraint.stage == stage and constraint.bottle_path == body_path:
                constraint.end()

    @classmethod
    def close_for_hand(cls, hand):
        for constraint in tuple(cls._instances):
            if constraint.hand is hand:
                constraint.close()

    @classmethod
    def close_for_body(cls, stage, body_path):
        for constraint in tuple(cls._instances):
            if constraint.stage == stage and constraint.bottle_path == body_path:
                constraint.close()
