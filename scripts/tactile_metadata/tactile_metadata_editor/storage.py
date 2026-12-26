# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .document import Document, JOINTS, MeshDocument, Segment, State, Taxel
from .geometry import VISUALIZATION_FROM_HAND, matrix, pose


if TYPE_CHECKING:
    from isaaccapture.tactile import MeshAssetResolver


def _pose_row(value: object) -> list[float]:
    if not isinstance(value, dict):
        raise ValueError("Pose row must be an object")
    position, orientation = value.get("position"), value.get("orientation")
    if not isinstance(position, dict) or not isinstance(orientation, dict):
        raise ValueError("Pose row requires position and orientation")
    return [
        *[position.get(key) for key in "xyz"],
        *[orientation.get(key) for key in "xyzw"],
    ]


def _rows(section: dict, name: str) -> list:
    value = section.get(name) if isinstance(section, dict) else None
    if not isinstance(value, list):
        raise ValueError(f"{name}: expected an array")
    return value


def _joint_name(value: object) -> str:
    if isinstance(value, str):
        return value
    if type(value) is int and 0 <= value < len(JOINTS):
        return JOINTS[value]
    return f"INVALID_HAND_JOINT_{value}"


def parse(value: object, alignment: list[float] | None = None) -> Document:
    if not isinstance(value, dict):
        raise ValueError("Expected a TactileMetadata object")
    geometry, source = value.get("geometry_mapping"), value.get("segment_source")
    if not isinstance(geometry, dict) or not isinstance(source, dict):
        raise ValueError("Expected geometry_mapping and segment_source objects")
    joints = source.get("joint_ids")
    if not isinstance(joints, list):
        raise ValueError("joint_ids: expected an array")
    segment_rows = _rows(geometry, "segment_bind_poses")
    taxel_rows = _rows(geometry, "taxel_bind_poses")
    index_rows = _rows(geometry, "taxel_segment_indices")
    weight_rows = _rows(geometry, "taxel_segment_weights")
    if len(segment_rows) != len(joints):
        raise ValueError("segment_bind_poses must match joint_ids")
    if len({len(taxel_rows), len(index_rows), len(weight_rows)}) != 1:
        raise ValueError("All taxel arrays must have the same length")

    document = Document()
    document.alignment = (
        pose(VISUALIZATION_FROM_HAND) if alignment is None else alignment.copy()
    )
    transform = matrix(document.alignment)
    names = [_joint_name(joint) for joint in joints]
    document.segments = [
        Segment(joint, pose(transform @ matrix(_pose_row(row))))
        for joint, row in zip(names, segment_rows)
    ]
    for raw_pose, raw_indices, raw_weights in zip(taxel_rows, index_rows, weight_rows):
        indices = raw_indices.get("values") if isinstance(raw_indices, dict) else None
        weights = raw_weights.get("values") if isinstance(raw_weights, dict) else None
        if not isinstance(indices, list) or not isinstance(weights, list):
            raise ValueError("Taxel indices and weights require values arrays")
        if len(indices) != 4 or len(weights) != 4:
            raise ValueError("Taxel bindings require four slots")
        bindings = [
            names[index]
            if type(index) is int and 0 <= index < len(names)
            else f"INVALID_SEGMENT_INDEX_{index}"
            for index in indices
        ]
        document.taxels.append(
            Taxel(
                pose(transform @ matrix(_pose_row(raw_pose))),
                [
                    None if type(weight) in (int, float) and weight == 0 else joint
                    for joint, weight in zip(bindings, weights)
                ],
                list(weights),
                bindings,
            )
        )
    return document


def _json_pose(values: list[float]) -> dict:
    return {
        "position": dict(zip("xyz", values[:3])),
        "orientation": dict(zip("xyzw", values[3:])),
    }


def metadata(document: Document) -> dict:
    inverse = np.linalg.inv(matrix(document.alignment))
    joints = [segment.joint for segment in document.segments]
    indices = {joint: row for row, joint in enumerate(joints)}
    segment_poses = [
        _json_pose(pose(inverse @ matrix(segment.pose)))
        for segment in document.segments
    ]
    taxel_poses = [
        _json_pose(pose(inverse @ matrix(taxel.pose))) for taxel in document.taxels
    ]
    binding_indices = [
        {
            "values": [
                indices.get(joint, 0 if taxel.segments[slot] is None else 0xFFFFFFFF)
                for slot, joint in enumerate(
                    taxel.segments
                    if taxel.stored_segments is None
                    else taxel.stored_segments
                )
            ]
        }
        for taxel in document.taxels
    ]
    binding_weights = [{"values": list(taxel.weights)} for taxel in document.taxels]
    return {
        "geometry_mapping_type": "LBS",
        "geometry_mapping": {
            "segment_bind_poses": segment_poses,
            "taxel_bind_poses": taxel_poses,
            "taxel_segment_indices": binding_indices,
            "taxel_segment_weights": binding_weights,
        },
        "segment_source_type": "HandSkeletonRef",
        "segment_source": {"joint_ids": joints},
    }


def load(
    path: str | Path, alignment: list[float] | None = None
) -> Document | MeshDocument:
    """Read a draft or TLAY. Resolve the mesh before installing it in the editor."""
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == ".tlay":
        from isaaccapture.schema import TactileLayoutMetadata

        layout = TactileLayoutMetadata.from_bytes(path.read_bytes()).mesh
        return MeshDocument(layout.asset, layout.taxels)
    value = json.loads(path.read_bytes())
    if isinstance(value, dict) and "mesh" in value:
        if "geometry_mapping" in value or "segment_source" in value:
            raise ValueError(
                "Ambiguous metadata: found both skeleton and mesh bindings"
            )
        return _parse_mesh(value)
    return parse(value, alignment)


def write(path: str | Path, value: object) -> None:
    _write_bytes(path, (json.dumps(value, indent=2) + "\n").encode())


def _write_bytes(path: str | Path, payload: bytes) -> None:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tactile-")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def save(state: State, path: str | Path) -> None:
    write(path, metadata(state.document))
    state.replace(state.document, str(Path(path).expanduser().resolve()))


def save_mesh(path: str | Path, doc: MeshDocument) -> None:
    """Write a FlatBuffers JSON layout with the same union tags as the binary."""
    asset = doc.asset
    reference = {
        "version": asset.version,
        "lod": asset.lod.name,
        "hand_side": asset.hand_side.name,
        "geometry_sha256": {"bytes": list(asset.geometry_sha256)},
    }
    rows = []
    for taxel in doc.taxels:
        b, r = taxel.binding, taxel.footprint
        binding = dict(
            triangle_index=b.triangle_index,
            barycentric_uv=b.barycentric_uv,
            tangent_coefficients=b.tangent_coefficients,
        )
        rectangle = dict(width_m=r.width_m, height_m=r.height_m)
        rows.append(
            dict(
                binding=binding,
                footprint_type="RectangleFootprint",
                footprint=rectangle,
            )
        )
    write(path, {"mesh": dict(asset_type="SomaMesh", asset=reference, taxels=rows)})


def _parse_mesh(value: dict) -> MeshDocument:
    from isaaccapture import schema as s

    try:
        mesh = value["mesh"]
        if mesh["asset_type"] != "SomaMesh":
            raise ValueError("Expected a SomaMesh asset")
        raw = mesh["asset"]
        digest = raw["geometry_sha256"]["bytes"]
        if not isinstance(digest, list) or any(type(i) is not int for i in digest):
            raise ValueError("Expected 32 geometry digest bytes")
        asset = s.SomaMesh(
            raw["version"],
            s.SomaLod.__members__[raw["lod"]],
            s.SomaHandSide.__members__[raw["hand_side"]],
            bytes(digest),
        )
        doc = MeshDocument(asset)
        for item in _rows(mesh, "taxels"):
            if item["footprint_type"] != "RectangleFootprint":
                raise ValueError("Expected a RectangleFootprint")
            binding, rectangle = item["binding"], item["footprint"]
            # Python booleans otherwise convert to numeric values in the SDK.
            values = (
                *_rows(binding, "barycentric_uv"),
                *_rows(binding, "tangent_coefficients"),
                rectangle["width_m"],
                rectangle["height_m"],
            )
            if type(binding["triangle_index"]) is not int or any(
                type(value) not in (float, int) for value in values
            ):
                raise ValueError(
                    "Expected an integer triangle index and numeric taxel values"
                )
            doc.taxels.append(
                s.MeshTaxel(
                    s.BarycentricBinding(**binding),
                    s.RectangleFootprint(**rectangle),
                )
            )
        return doc
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid mesh metadata: {exc}") from exc


def resolve_mesh(doc: MeshDocument, resolver: MeshAssetResolver, side: str | None):
    from isaaccapture.schema import MeshTactileLayout

    if not doc.taxels:
        return resolver.resolve(doc.asset, expected_side=side)
    return resolver.resolve_layout(
        MeshTactileLayout(doc.asset, doc.taxels), expected_side=side
    )


def export_mesh(
    path: str | Path, doc: MeshDocument, resolver: MeshAssetResolver, side: str
) -> None:
    from isaaccapture import schema as s

    layout = s.MeshTactileLayout(doc.asset, doc.taxels)
    resolver.resolve_layout(layout, expected_side=side)
    encoded = s.TactileLayoutMetadata(layout).to_bytes()
    if len(encoded) > s.TRACKER_METADATA_MAX_SIZE:
        raise ValueError(f"Layout exceeds {s.TRACKER_METADATA_MAX_SIZE} bytes")
    _write_bytes(path, encoded)
