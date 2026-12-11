/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BatchedMesh,
  Color,
  Matrix4,
  MeshBasicMaterial,
  Vector4,
  type Material,
  type Object3D,
} from 'three';

import { findTreeRoot, registerBatch } from './batchRegistry.js';
import { makeRoomForGeometry } from './batchSpace.js';
import { RENDER_ORDER_FILL } from './renderOrder.js';
import { createRoundedRectGeometry } from './roundedRectGeometry.js';

/** Starting instance capacity — grows (see `growIfNeeded`) rather than being a hard ceiling. */
const INITIAL_MAX_INSTANCES = 64;
/**
 * Reserved per-instance vertex/index budget, generous enough that a typical
 * UI-sized rounded rect (measured up to ~70 vertices/~200 indices at this
 * library's usual corner-segment count) can later be resized in place via
 * `BatchedMesh.setGeometryAt` without ever needing to fall back to a
 * delete-and-re-add (see `resize`'s own doc comment).
 */
const RESERVED_VERTICES_PER_INSTANCE = 128;
const RESERVED_INDICES_PER_INSTANCE = 384;

/**
 * One allocated rounded rect within a `RoundedRectBatch` — opaque to
 * callers, just passed back into the batch's own methods. Its fields are
 * mutated in place (never replaced) if the batch has to grow past its
 * current capacity, so a caller's own reference to a `RoundedRectSlot`
 * (e.g. `Container`'s `fillSlot`) stays valid across a grow without needing
 * to know it happened.
 */
export interface RoundedRectSlot {
  geometryId: number;
  instanceId: number;
}

/** Everything needed to fully reconstruct one slot in a freshly grown, larger `BatchedMesh`. */
interface SlotState {
  slot: RoundedRectSlot;
  width: number;
  height: number;
  radius: number;
  color: Color;
  opacity: number;
  matrix: Matrix4;
}

/**
 * A shared draw-call batch for every `Container` fill/border in one scene,
 * backed by `THREE.BatchedMesh` — a standard, built-in three.js API (not a
 * custom shader): it merges many independent geometries (each `Container`'s
 * own rounded-rect shape, since width/height/radius vary per instance) plus
 * independent per-instance transforms and RGBA colors into ONE draw call,
 * using a plain `MeshBasicMaterial`. Three.js never merges separate `Mesh`
 * objects into fewer draw calls on its own, even when they share a
 * `Material` instance — `BatchedMesh` is the actual, explicit mechanism for
 * that, which is the entire reason this wrapper exists.
 */
export class RoundedRectBatch {
  /** The batch's current `BatchedMesh` — reassigned in place by `growIfNeeded`, so read this fresh each time rather than caching a reference across an `allocate` call. */
  mesh: BatchedMesh;
  private maxInstances = INITIAL_MAX_INSTANCES;
  private states = new Map<RoundedRectSlot, SlotState>();

  /**
   * Starts with an empty, `INITIAL_MAX_INSTANCES`-capacity `BatchedMesh` — real slots are added later via `allocate`.
   *
   * @param translucent - Whether this batch blends its fills (alpha below 1). The translucent batch is a separate
   *   mesh so opaque fills keep their depth-written, unsorted draw; it is created on a tree's first translucent fill.
   */
  constructor(private readonly translucent = false) {
    this.mesh = this.createMesh(this.maxInstances);
  }

  /** Allocates a new slot for a rounded rect of the given size, returning its handle. Grows the batch's capacity first if it's already full. */
  allocate(width: number, height: number, radius: number): RoundedRectSlot {
    // Ensure there's room in the mesh for one more geometry/instance before adding it.
    this.growIfNeeded();
    const geometryId = this.mesh.addGeometry(
      createRoundedRectGeometry(width, height, radius),
      RESERVED_VERTICES_PER_INSTANCE,
      RESERVED_INDICES_PER_INSTANCE
    );
    const instanceId = this.mesh.addInstance(geometryId);
    const slot: RoundedRectSlot = { geometryId, instanceId };
    // Cache this slot's own shape/paint/transform state, since `BatchedMesh` itself exposes no
    // way to read a geometry, color, or matrix back out once set (needed by growIfNeeded/getColor/getShape).
    this.states.set(slot, {
      slot,
      width,
      height,
      radius,
      color: new Color(1, 1, 1),
      opacity: 1,
      matrix: new Matrix4(),
    });
    return slot;
  }

  /**
   * Replaces `slot`'s shape in place — a cheap `setGeometryAt`, not a
   * delete-and-re-add, as long as the new shape still fits within the
   * reserved per-instance budget every slot is allocated with (true for any
   * UI-sized rounded rect this library builds).
   */
  resize(slot: RoundedRectSlot, width: number, height: number, radius: number): void {
    this.mesh.setGeometryAt(slot.geometryId, createRoundedRectGeometry(width, height, radius));
    // Keep the cached state in sync too, so a later growIfNeeded/getShape reflects this resize.
    const state = this.states.get(slot)!;
    state.width = width;
    state.height = height;
    state.radius = radius;
  }

  /** Sets `slot`'s world-space transform — a paint-only write into the batch's shared matrices texture, not a rebuild. */
  setTransform(slot: RoundedRectSlot, matrix: Matrix4): void {
    this.mesh.setMatrixAt(slot.instanceId, matrix);
    // Mirror into the cached state so a later growIfNeeded can replay this transform.
    this.states.get(slot)!.matrix.copy(matrix);
  }

  /** Sets `slot`'s fill color and opacity — a paint-only write into the batch's shared colors texture. */
  setColor(slot: RoundedRectSlot, color: Color, opacity: number): void {
    this.mesh.setColorAt(slot.instanceId, new Vector4(color.r, color.g, color.b, opacity));
    // Mirror into the cached state so a later growIfNeeded/getColor reflects this paint.
    const state = this.states.get(slot)!;
    state.color.copy(color);
    state.opacity = opacity;
  }

  /** Reads `slot`'s current fill color/opacity back out — introspection only (tests, debugging), never part of the paint-write path. */
  getColor(slot: RoundedRectSlot): { color: Color; opacity: number } {
    const state = this.states.get(slot)!;
    return { color: state.color.clone(), opacity: state.opacity };
  }

  /** Reads `slot`'s current width/height/radius back out — introspection only (tests, debugging). */
  getShape(slot: RoundedRectSlot): { width: number; height: number; radius: number } {
    const state = this.states.get(slot)!;
    return { width: state.width, height: state.height, radius: state.radius };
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
  free(slot: RoundedRectSlot): void {
    this.mesh.deleteInstance(slot.instanceId);
    this.mesh.deleteGeometry(slot.geometryId);
    this.states.delete(slot);
  }

  /**
   * Grows the batch's instance/geometry capacity by doubling. `BatchedMesh`
   * has no public "clone every instance into a bigger mesh" API, so this
   * builds a fresh, larger-capacity `BatchedMesh` and replays every
   * currently-allocated slot into it from this batch's own cached state
   * (`SlotState`) — not from `BatchedMesh` itself, which doesn't expose a
   * way to read a geometry back out once added. Each existing
   * `RoundedRectSlot` object has its `geometryId`/`instanceId` fields
   * mutated in place to point at its new home, so callers holding onto one
   * (e.g. `Container`'s `fillSlot`) never need to know a grow happened.
   */
  private growIfNeeded(): void {
    // Still under capacity — nothing to do.
    if (this.mesh.instanceCount < this.maxInstances) {
      // Room for another instance, but deleted geometry still holds buffer space until compacted.
      makeRoomForGeometry(this.mesh, RESERVED_VERTICES_PER_INSTANCE, RESERVED_INDICES_PER_INSTANCE);
      return;
    }
    this.maxInstances *= 2;
    const grown = this.createMesh(this.maxInstances);
    // Adopt the same parent as the current mesh (if it has one) up front, so the grown mesh is
    // already in the scene graph by the time callers next render, with no gap where nothing draws.
    if (this.mesh.parent) this.mesh.parent.add(grown);

    // Replay every currently-allocated slot's geometry/instance/paint/transform into the new,
    // larger-capacity mesh from this batch's own cached `SlotState` (see growIfNeeded's doc
    // comment for why: `BatchedMesh` has no API to clone or read itself into a bigger instance).
    for (const state of this.states.values()) {
      const geometryId = grown.addGeometry(
        createRoundedRectGeometry(state.width, state.height, state.radius),
        RESERVED_VERTICES_PER_INSTANCE,
        RESERVED_INDICES_PER_INSTANCE
      );
      const instanceId = grown.addInstance(geometryId);
      grown.setColorAt(
        instanceId,
        new Vector4(state.color.r, state.color.g, state.color.b, state.opacity)
      );
      grown.setMatrixAt(instanceId, state.matrix);
      // Update the slot in place (not replace it) so any caller-held `RoundedRectSlot` reference
      // (e.g. `Container`'s `fillSlot`) transparently points at its new home post-grow.
      state.slot.geometryId = geometryId;
      state.slot.instanceId = instanceId;
    }

    // Swap in the grown mesh and tear down the old one now that every slot has been replayed.
    const old = this.mesh;
    this.mesh = grown;
    old.removeFromParent();
    old.dispose();
    (old.material as Material).dispose(); // the grown mesh built its own, so this one is now unreferenced
  }

  /** Constructs a fresh, empty `BatchedMesh` sized for `maxInstances` slots at the reserved per-instance vertex/index budget. */
  private createMesh(maxInstances: number): BatchedMesh {
    // Deliberately opaque, not `transparent: true` — a Container's own background fill never
    // needs to blend with whatever's behind it (any `backgroundColor` alpha below 1 is dropped;
    // see `parseColor`'s own doc comment). Rendering it opaque means it draws in three.js's normal
    // opaque pass, with real depth-buffer testing/writing — every other UI element nested inside
    // it (text, icons, polygons, nested fills, at any depth) then just needs `depthTest` against
    // that depth buffer to draw correctly on top of it, with no renderOrder bookkeeping needed for
    // fills at all. This also sidesteps the whole class of bug `depthWrite: false` on a
    // *transparent* fill would otherwise reintroduce (see materialGL.ts's own doc comment) — an
    // opaque fill has no "legitimately 0 alpha" pixels to worry about in the first place.
    const mesh = new BatchedMesh(
      maxInstances,
      maxInstances * RESERVED_VERTICES_PER_INSTANCE,
      maxInstances * RESERVED_INDICES_PER_INSTANCE,
      this.translucent
        ? // Blended over what is behind it: depth-tested so opaque panels occlude it, but not depth-written,
          // so a fill never culls the text and icons drawn over it. BatchedMesh sorts its instances back to
          // front itself, and renderOrder keeps this mesh in the fill tier below decorations and text.
          new MeshBasicMaterial({ transparent: true, depthWrite: false })
        : new MeshBasicMaterial()
    );
    mesh.renderOrder = RENDER_ORDER_FILL;
    // three.js computes a BatchedMesh's whole-mesh bounding sphere once and never refreshes it, so a
    // panel that moves relative to this batch's parent (a root repositioned under a host group, a
    // nested container) would be culled as a whole once its slots leave that stale sphere. Skip the
    // whole-mesh test; per-instance culling (perObjectFrustumCulled) still uses live instance matrices.
    mesh.frustumCulled = false;
    return mesh;
  }
}

const batchesByRoot = new WeakMap<object, RoundedRectBatch>();
const translucentBatchesByRoot = new WeakMap<object, RoundedRectBatch>();

/** Finds or creates the batch for `anyDescendant`'s tree in `registry`, adding its mesh to the tree root on first use. */
function sharedBatch(
  anyDescendant: Object3D,
  registry: WeakMap<object, RoundedRectBatch>,
  translucent: boolean
): RoundedRectBatch {
  const root = findTreeRoot(anyDescendant);
  let batch = registry.get(root);
  // No batch yet for this tree — create and register one, parenting its mesh so it renders and
  // inherits that root's own transform (see findTreeRoot's doc comment for why here specifically).
  if (!batch) {
    batch = new RoundedRectBatch(translucent);
    root.add(batch.mesh);
    registry.set(root, batch);
    registerBatch(root, batch, () => registry.delete(root));
  }
  return batch;
}

/**
 * Returns the shared opaque `RoundedRectBatch` for whichever scene `anyDescendant`
 * belongs to (walking up to its ultimate ancestor), creating one — and
 * adding its `BatchedMesh` to that same ancestor — on first use. Every
 * opaque `Container` fill/border anywhere in one scene shares one batch, and
 * therefore one draw call, regardless of how many `Container`s exist.
 */
export function getSharedRoundedRectBatch(anyDescendant: Object3D): RoundedRectBatch {
  return sharedBatch(anyDescendant, batchesByRoot, false);
}

/**
 * Returns the shared translucent `RoundedRectBatch` for `anyDescendant`'s scene, created on first
 * use, so a scene with only opaque fills never allocates it. One more draw call per scene.
 */
export function getSharedTranslucentRoundedRectBatch(anyDescendant: Object3D): RoundedRectBatch {
  return sharedBatch(anyDescendant, translucentBatchesByRoot, true);
}

export { findTreeRoot };
