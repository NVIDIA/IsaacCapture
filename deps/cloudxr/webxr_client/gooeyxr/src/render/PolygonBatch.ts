/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BatchedMesh,
  BufferAttribute,
  BufferGeometry,
  Color,
  Matrix4,
  MeshBasicMaterial,
  Vector4,
  type Material,
  type Object3D,
} from 'three';

import { registerBatch } from './batchRegistry.js';
import { makeRoomForGeometry } from './batchSpace.js';
import { RENDER_ORDER_DECORATION } from './renderOrder.js';
import { findTreeRoot } from './RoundedRectBatch.js';

/** Starting instance capacity — grows (see `growIfNeeded`) rather than being a hard ceiling. */
const INITIAL_MAX_INSTANCES = 32;

/**
 * The most vertices a single `Polygon` can have — generous headroom over the
 * 3-4 vertex shapes (a rectangle, a triangle) this library's own use cases
 * (e.g. a network-quality bar graphic) actually need, while keeping the
 * shared `BatchedMesh`'s fixed per-instance vertex/index reservation (see
 * `RESERVED_INDICES_PER_POLYGON`) small. A convex polygon with more
 * vertices than this is a real, intentional limit — `Polygon`'s constructor
 * throws past it, the same way it throws under 3.
 */
export const MAX_VERTICES_PER_POLYGON = 8;
/** Fan triangulation of `n` vertices produces `n - 2` triangles — reserved for the worst case (`MAX_VERTICES_PER_POLYGON`), same reasoning as `RoundedRectBatch`'s own fixed per-instance reservation. */
const RESERVED_INDICES_PER_POLYGON = (MAX_VERTICES_PER_POLYGON - 2) * 3;

/**
 * Nudges every Polygon toward the camera (local +Z) relative to its parent,
 * so it never z-fights against the parent Container's own background fill —
 * baked directly into each instance's own geometry (every vertex's Z),
 * rather than into its batch transform the way `Container.ts`'s
 * `CHILD_Z_STEP` nudges a literal child `Mesh`'s local position: a `Polygon`
 * is never positioned via the normal layout path that constant is threaded
 * through (see `Polygon`'s own doc comment), so this is its own
 * equal-value constant rather than a shared import.
 */
const POLYGON_Z_STEP = 0.001;

/**
 * One allocated polygon within a `PolygonBatch` — opaque to callers, just
 * passed back into the batch's own methods. Mirrors `RoundedRectSlot`'s own
 * shape/contract exactly.
 */
export interface PolygonSlot {
  geometryId: number;
  instanceId: number;
}

/** Everything needed to fully reconstruct one slot in a freshly grown, larger `BatchedMesh` — mirrors `RoundedRectBatch`'s own `SlotState`. */
interface SlotState {
  slot: PolygonSlot;
  vertices: readonly (readonly [number, number])[];
  width: number;
  height: number;
  color: Color;
  opacity: number;
  matrix: Matrix4;
  visible: boolean;
}

/** Builds a simple fan triangulation from vertex 0 — correct for any convex polygon, which is `Polygon`'s entire supported shape range; a concave polygon renders incorrectly. */
function fanTriangulate(vertexCount: number): number[] {
  const indices: number[] = [];
  for (let i = 1; i < vertexCount - 1; i++) {
    indices.push(0, i, i + 1);
  }
  return indices;
}

/** Builds one polygon's own `BufferGeometry` for `vertices` (each in 0-1 parent-relative space, see `Polygon`'s own doc comment) at a concrete `width`/`height` in local units. */
function buildGeometry(
  vertices: readonly (readonly [number, number])[],
  width: number,
  height: number
): BufferGeometry {
  const positions = new Float32Array(vertices.length * 3);
  vertices.forEach(([u, v], i) => {
    positions[i * 3] = (u - 0.5) * width;
    positions[i * 3 + 1] = (v - 0.5) * height;
    positions[i * 3 + 2] = POLYGON_Z_STEP;
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(positions, 3));
  geometry.setIndex(fanTriangulate(vertices.length));
  return geometry;
}

/**
 * A shared draw-call batch for every `Polygon` in one scene, backed by
 * `THREE.BatchedMesh` — the same mechanism, and largely the same structure,
 * as `RoundedRectBatch`, for the identical reason: three.js never merges
 * separate `Mesh` objects into fewer draw calls on its own, even when they
 * share a `Material` instance.
 *
 * Unlike `RoundedRectBatch` (whose per-instance vertex count varies with its
 * corner-segment count), a `Polygon`'s own vertex count never changes after
 * construction — only its vertex *positions* do, on every `resize` (a
 * parent Container's own layout pass). Every instance is still allocated a
 * fixed `MAX_VERTICES_PER_POLYGON`-sized reservation regardless of its own
 * actual vertex count, matching `RoundedRectBatch`'s own fixed-reservation
 * approach and keeping `growIfNeeded`'s capacity math identical to it — the
 * wasted headroom is trivial (at most a few dozen bytes per instance) next
 * to the simplicity of one uniform per-instance budget.
 */
export class PolygonBatch {
  /** The batch's current `BatchedMesh` — reassigned in place by `growIfNeeded`, so read this fresh each time rather than caching a reference across an `allocate` call. */
  mesh: BatchedMesh;
  private maxInstances = INITIAL_MAX_INSTANCES;
  private states = new Map<PolygonSlot, SlotState>();

  /** Starts with an empty, `INITIAL_MAX_INSTANCES`-capacity `BatchedMesh` — real slots are added later via `allocate`. */
  constructor() {
    this.mesh = this.createMesh(this.maxInstances);
  }

  /** Allocates a new slot for `vertices` at the given size/color, returning its handle. Grows the batch's capacity first if it's already full. */
  allocate(
    vertices: readonly (readonly [number, number])[],
    width: number,
    height: number,
    color: Color,
    opacity: number
  ): PolygonSlot {
    this.growIfNeeded();
    const geometryId = this.mesh.addGeometry(
      buildGeometry(vertices, width, height),
      MAX_VERTICES_PER_POLYGON,
      RESERVED_INDICES_PER_POLYGON
    );
    const instanceId = this.mesh.addInstance(geometryId);
    const slot: PolygonSlot = { geometryId, instanceId };
    this.mesh.setColorAt(instanceId, new Vector4(color.r, color.g, color.b, opacity));
    this.states.set(slot, {
      slot,
      vertices,
      width,
      height,
      color: color.clone(),
      opacity,
      matrix: new Matrix4(),
      visible: true,
    });
    return slot;
  }

  /** Replaces `slot`'s vertex positions in place at a new size — a cheap `setGeometryAt`, since the vertex/index COUNT never changes for a given slot (only its positions do), always well within its fixed reservation. */
  resize(slot: PolygonSlot, width: number, height: number): void {
    const state = this.states.get(slot)!;
    this.mesh.setGeometryAt(slot.geometryId, buildGeometry(state.vertices, width, height));
    state.width = width;
    state.height = height;
  }

  /** Sets `slot`'s world-space transform — a paint-only write into the batch's shared matrices texture, not a rebuild. */
  setTransform(slot: PolygonSlot, matrix: Matrix4): void {
    this.mesh.setMatrixAt(slot.instanceId, matrix);
    this.states.get(slot)!.matrix.copy(matrix);
  }

  /** Sets `slot`'s fill color and opacity — a paint-only write into the batch's shared colors texture. */
  setColor(slot: PolygonSlot, color: Color, opacity: number): void {
    this.mesh.setColorAt(slot.instanceId, new Vector4(color.r, color.g, color.b, opacity));
    const state = this.states.get(slot)!;
    state.color.copy(color);
    state.opacity = opacity;
  }

  /**
   * Sets `slot`'s visibility — `BatchedMesh.setVisibleAt` (a real, built-in
   * three.js API): a plain per-instance flag flip plus a lightweight
   * multi-draw-range recompute on the next render, not a texture upload or
   * geometry/instance churn of any kind, and already has its own no-op
   * guard for an unchanged value. The cheapest possible per-instance
   * show/hide, which is exactly what a frequently-toggled UI element (e.g.
   * a network-quality bar) needs.
   */
  setVisible(slot: PolygonSlot, visible: boolean): void {
    this.mesh.setVisibleAt(slot.instanceId, visible);
    this.states.get(slot)!.visible = visible;
  }

  /** Reads `slot`'s current visibility back out. */
  getVisible(slot: PolygonSlot): boolean {
    return this.mesh.getVisibleAt(slot.instanceId);
  }

  /** Whether the batch holds no live slots. */
  get isEmpty(): boolean {
    return this.states.size === 0;
  }

  /** Detaches the mesh and frees its GPU resources. Final: build a new batch rather than reusing this one. */
  dispose(): void {
    this.mesh.removeFromParent();
    this.mesh.dispose();
    (this.mesh.material as Material).dispose();
    this.states.clear();
  }

  /** Frees `slot`, returning its geometry/instance capacity to the pool for reuse by a later `allocate`. */
  free(slot: PolygonSlot): void {
    this.mesh.deleteInstance(slot.instanceId);
    this.mesh.deleteGeometry(slot.geometryId);
    this.states.delete(slot);
  }

  /**
   * Grows the batch's instance/geometry capacity by doubling — identical
   * strategy, and identical reasoning, to `RoundedRectBatch.growIfNeeded`:
   * `BatchedMesh` has no public "clone every instance into a bigger mesh"
   * API, so this builds a fresh, larger-capacity `BatchedMesh` and replays
   * every currently-allocated slot from this batch's own cached
   * `SlotState`. Each existing `PolygonSlot` object has its
   * `geometryId`/`instanceId` fields mutated in place to point at its new
   * home, so a caller holding one (`Polygon`'s own `slot` field) never
   * needs to know a grow happened.
   */
  private growIfNeeded(): void {
    if (this.mesh.instanceCount < this.maxInstances) {
      // Room for another instance, but deleted geometry still holds buffer space until compacted.
      makeRoomForGeometry(this.mesh, MAX_VERTICES_PER_POLYGON, RESERVED_INDICES_PER_POLYGON);
      return;
    }
    this.maxInstances *= 2;
    const grown = this.createMesh(this.maxInstances);
    if (this.mesh.parent) this.mesh.parent.add(grown);

    for (const state of this.states.values()) {
      const geometryId = grown.addGeometry(
        buildGeometry(state.vertices, state.width, state.height),
        MAX_VERTICES_PER_POLYGON,
        RESERVED_INDICES_PER_POLYGON
      );
      const instanceId = grown.addInstance(geometryId);
      grown.setColorAt(
        instanceId,
        new Vector4(state.color.r, state.color.g, state.color.b, state.opacity)
      );
      grown.setMatrixAt(instanceId, state.matrix);
      grown.setVisibleAt(instanceId, state.visible);
      state.slot.geometryId = geometryId;
      state.slot.instanceId = instanceId;
    }

    const old = this.mesh;
    this.mesh = grown;
    old.removeFromParent();
    old.dispose();
    (old.material as Material).dispose(); // the grown mesh built its own, so this one is now unreferenced
  }

  /** Constructs a fresh, empty `BatchedMesh` sized for `maxInstances` slots at the fixed per-instance vertex/index budget. */
  private createMesh(maxInstances: number): BatchedMesh {
    const mesh = new BatchedMesh(
      maxInstances,
      maxInstances * MAX_VERTICES_PER_POLYGON,
      maxInstances * RESERVED_INDICES_PER_POLYGON,
      // depthWrite: false — three.js's own default (true) is wrong for a transparent fill nested
      // inside a Container hierarchy: a polygon whose alpha is legitimately 0 somewhere would
      // otherwise still write a depth value there, depth-culling whatever's supposed to be
      // visible behind it (another fill, or text) at exactly that pixel. Every other transparent
      // UI material in this codebase (text, Container's own unbatched fill) sets this for the
      // same reason — see materialGL.ts's own doc comment for the full on-device symptom this
      // caused (a translucent "ghost" box revealing WebXR passthrough where content should be).
      new MeshBasicMaterial({ transparent: true, depthWrite: false })
    );
    // See renderOrder.ts's own doc comment for why this is needed now that depthWrite is false.
    mesh.renderOrder = RENDER_ORDER_DECORATION;
    // three.js computes a BatchedMesh's whole-mesh bounding sphere once and never refreshes it, so a
    // panel that moves relative to this batch's parent (a root repositioned under a host group, a
    // nested container) would be culled as a whole once its slots leave that stale sphere. Skip the
    // whole-mesh test; per-instance culling (perObjectFrustumCulled) still uses live instance matrices.
    mesh.frustumCulled = false;
    return mesh;
  }
}

const batchesByRoot = new WeakMap<object, PolygonBatch>();

/**
 * Returns the shared `PolygonBatch` for whichever scene `anyDescendant`
 * belongs to (walking up to its ultimate ancestor via `findTreeRoot`),
 * creating one — and adding its `BatchedMesh` to that same ancestor — on
 * first use. Every `Polygon` anywhere in one scene shares one batch, and
 * therefore one draw call, regardless of how many `Polygon`s exist.
 */
export function getSharedPolygonBatch(anyDescendant: Object3D): PolygonBatch {
  const root = findTreeRoot(anyDescendant);
  let batch = batchesByRoot.get(root);
  if (!batch) {
    batch = new PolygonBatch();
    root.add(batch.mesh);
    batchesByRoot.set(root, batch);
    registerBatch(root, batch, () => batchesByRoot.delete(root));
  }
  return batch;
}
