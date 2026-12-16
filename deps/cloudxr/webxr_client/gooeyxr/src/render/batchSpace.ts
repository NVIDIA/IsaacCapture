/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { BatchedMesh } from 'three';

/**
 * Makes sure `mesh` can take one more geometry reserving `reservedVertices` vertices and
 * `reservedIndices` indices, by compacting deleted geometry out of its buffers when the unused tail
 * is too small.
 *
 * `BatchedMesh.deleteGeometry` only marks a geometry inactive: the vertex and index cursors never
 * move back, so a mesh whose live instance count stays low can still run out of buffer space after
 * enough creates and destroys, and the next `addGeometry` throws. `optimize()` is three.js's way
 * to reclaim that space. It keeps every geometry and instance id, moves the live data down and
 * marks it for upload, so it runs only here, when space is actually short, never per frame or per
 * free. Callers still grow the mesh themselves when its live instance count is at capacity; with a
 * fixed reservation per instance and fewer live instances than capacity, compaction always leaves
 * room for one more.
 *
 * @param mesh - The batch's current mesh.
 * @param reservedVertices - Vertices the new geometry reserves.
 * @param reservedIndices - Indices the new geometry reserves.
 */
export function makeRoomForGeometry(
  mesh: BatchedMesh,
  reservedVertices: number,
  reservedIndices: number
): void {
  // Compare against the reservation, not the geometry's own count: that is what addGeometry checks.
  if (mesh.unusedVertexCount >= reservedVertices && mesh.unusedIndexCount >= reservedIndices)
    return;
  mesh.optimize();
}
