/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { BatchedMesh, Color, Matrix4, Vector4, type Material, type Object3D } from 'three';

import type { GlyphAtlas } from '../text/GlyphAtlas.js';
import { createBatchedTextMaterial } from '../text/material.js';

import { registerBatch } from './batchRegistry.js';
import { makeRoomForGeometry } from './batchSpace.js';
import { createGlyphQuadGeometry, type GlyphQuadParams } from './glyphQuadGeometry.js';
import { RENDER_ORDER_TEXT } from './renderOrder.js';
import { findTreeRoot } from './RoundedRectBatch.js';

/** Every glyph quad is exactly 4 verts / 6 indices (see `createGlyphQuadGeometry`) — fixed, unlike `RoundedRectBatch`'s variable-sized shapes, so no slack budget is needed. */
const VERTICES_PER_GLYPH = 4;
const INDICES_PER_GLYPH = 6;

/** Starting instance capacity — grows (see `growIfNeeded`) rather than being a hard ceiling. */
const INITIAL_MAX_INSTANCES = 256;

/**
 * One allocated glyph within a `GlyphBatch` — opaque to callers, just passed
 * back into the batch's own methods. Its fields are mutated in place (never
 * replaced) if the batch has to grow past its current capacity, so a
 * caller's own reference stays valid across a grow without needing to know
 * it happened — same contract as `RoundedRectBatch`'s `RoundedRectSlot`.
 */
export interface GlyphSlot {
  geometryId: number;
  instanceId: number;
}

/** Everything needed to fully reconstruct one slot in a freshly grown, larger `BatchedMesh`. */
interface SlotState {
  slot: GlyphSlot;
  width: number;
  height: number;
  params: GlyphQuadParams;
  color: Color;
  opacity: number;
  matrix: Matrix4;
}

/**
 * A shared draw-call batch for every *static* `Text` glyph rendered from one
 * `GlyphAtlas`, backed by `THREE.BatchedMesh` — the glyph counterpart to
 * `RoundedRectBatch`. Unlike a rounded rect (whose only per-instance inputs
 * are genuinely geometric), a glyph's per-instance shader inputs — its atlas
 * band location and em-space bounds — travel through the geometry's own
 * custom vertex attributes instead (see `createGlyphQuadGeometry`), since
 * `BatchedMesh` has no generic per-instance uniform mechanism. Per-glyph
 * color still uses `BatchedMesh`'s built-in `setColorAt`, same as
 * `RoundedRectBatch`. `DynamicText` never uses this batch — it needs cheap
 * targeted mesh replacement on every value change, which a shared draw-call
 * batch isn't suited for (see `GlyphText`'s own doc comment for that path).
 */
export class GlyphBatch {
  /** The batch's current `BatchedMesh` — reassigned in place by `growIfNeeded`, so read this fresh each time rather than caching a reference across an `allocate` call. */
  mesh: BatchedMesh;
  private maxInstances = INITIAL_MAX_INSTANCES;
  private states = new Map<GlyphSlot, SlotState>();
  private atlas: GlyphAtlas;
  /** Stops following atlas repacks; `null` while the batch holds no glyphs, so an idle batch is not kept alive by the atlas. */
  private unsubscribeRepack: (() => void) | null = null;

  /** Starts with an empty, `INITIAL_MAX_INSTANCES`-capacity `BatchedMesh` built against `atlas`'s current textures, and subscribes to that atlas's repacks for the batch's lifetime. */
  constructor(atlas: GlyphAtlas) {
    this.atlas = atlas;
    this.mesh = this.createMesh(this.maxInstances);
    // A repack replaces the atlas's curveTexture/bandTexture outright (see GlyphAtlas's own doc
    // comment) — every already-allocated glyph's band location/bounds stay valid (repacking is
    // deterministic and appends new glyphs after existing ones, see GlyphAtlas.repack), so only
    // this batch's shared material (which closes over the old texture objects) needs rebuilding,
    // never the geometries/instances themselves.
    this.subscribeToRepacks();
  }

  /** Follows atlas repacks. The atlas is shared for the page's lifetime, so a batch that holds no glyphs unsubscribes (see `free`) instead of being retained forever. */
  private subscribeToRepacks(): void {
    this.unsubscribeRepack = this.atlas.onRepack(() => this.onAtlasRepack());
  }

  /** Allocates a new slot for one glyph quad, returning its handle. Grows the batch's capacity first if it's already full. */
  allocate(
    width: number,
    height: number,
    params: GlyphQuadParams,
    color: Color,
    opacity: number
  ): GlyphSlot {
    if (!this.unsubscribeRepack) {
      // Idle until now: any repack since went unnoticed, so catch the material up before drawing.
      this.onAtlasRepack();
      this.subscribeToRepacks();
    }
    // Ensure there's room in the mesh for one more geometry/instance before adding it.
    this.growIfNeeded();
    const geometryId = this.mesh.addGeometry(
      createGlyphQuadGeometry(width, height, params),
      VERTICES_PER_GLYPH,
      INDICES_PER_GLYPH
    );
    const instanceId = this.mesh.addInstance(geometryId);
    const slot: GlyphSlot = { geometryId, instanceId };
    this.mesh.setColorAt(instanceId, new Vector4(color.r, color.g, color.b, opacity));
    // Cache this slot's own shape/paint state, since `BatchedMesh` itself exposes no way to read a
    // geometry, color, or matrix back out once set (needed by growIfNeeded).
    this.states.set(slot, {
      slot,
      width,
      height,
      params,
      color: color.clone(),
      opacity,
      matrix: new Matrix4(),
    });
    return slot;
  }

  /** Sets `slot`'s world-space transform — a paint-only write into the batch's shared matrices texture, not a rebuild. */
  setTransform(slot: GlyphSlot, matrix: Matrix4): void {
    this.mesh.setMatrixAt(slot.instanceId, matrix);
    // Mirror into the cached state so a later growIfNeeded can replay this transform.
    this.states.get(slot)!.matrix.copy(matrix);
  }

  /** Sets `slot`'s color and opacity — a paint-only write into the batch's shared colors texture. */
  setColor(slot: GlyphSlot, color: Color, opacity: number): void {
    this.mesh.setColorAt(slot.instanceId, new Vector4(color.r, color.g, color.b, opacity));
    // Mirror into the cached state so a later growIfNeeded reflects this paint.
    const state = this.states.get(slot)!;
    state.color.copy(color);
    state.opacity = opacity;
  }

  /** Whether the batch holds no live slots. */
  get isEmpty(): boolean {
    return this.states.size === 0;
  }

  /** Detaches the mesh, stops following atlas repacks and frees the GPU resources this batch owns (the shared atlas is untouched). Final: build a new batch rather than reusing this one. */
  dispose(): void {
    this.unsubscribeRepack?.();
    this.unsubscribeRepack = null;
    this.mesh.removeFromParent();
    this.mesh.dispose();
    (this.mesh.material as Material).dispose();
    this.states.clear();
  }

  /** Frees `slot`, returning its geometry/instance capacity to the pool for reuse by a later `allocate`. */
  free(slot: GlyphSlot): void {
    this.mesh.deleteInstance(slot.instanceId);
    this.mesh.deleteGeometry(slot.geometryId);
    this.states.delete(slot);
    if (this.states.size === 0) {
      // Nothing left to keep current: let the atlas forget this batch (see `allocate`).
      this.unsubscribeRepack?.();
      this.unsubscribeRepack = null;
    }
  }

  /**
   * Grows the batch's instance/geometry capacity by doubling. Same
   * rebuild-and-replay approach as `RoundedRectBatch.growIfNeeded` (see its
   * own doc comment for why `BatchedMesh` requires this): builds a fresh,
   * larger-capacity `BatchedMesh` and replays every currently-allocated
   * slot's geometry/instance/paint/transform into it from this batch's own
   * cached `SlotState`, mutating each existing `GlyphSlot`'s fields in place
   * so callers never need to know a grow happened.
   */
  private growIfNeeded(): void {
    if (this.mesh.instanceCount < this.maxInstances) {
      // Room for another instance, but deleted geometry still holds buffer space until compacted.
      makeRoomForGeometry(this.mesh, VERTICES_PER_GLYPH, INDICES_PER_GLYPH);
      return;
    }
    this.maxInstances *= 2;
    const grown = this.createMesh(this.maxInstances);
    // Adopt the same parent as the current mesh (if it has one) up front, so the grown mesh is
    // already in the scene graph by the time callers next render, with no gap where nothing draws.
    if (this.mesh.parent) this.mesh.parent.add(grown);

    for (const state of this.states.values()) {
      const geometryId = grown.addGeometry(
        createGlyphQuadGeometry(state.width, state.height, state.params),
        VERTICES_PER_GLYPH,
        INDICES_PER_GLYPH
      );
      const instanceId = grown.addInstance(geometryId);
      grown.setColorAt(
        instanceId,
        new Vector4(state.color.r, state.color.g, state.color.b, state.opacity)
      );
      grown.setMatrixAt(instanceId, state.matrix);
      // Update the slot in place (not replace it) so any caller-held `GlyphSlot` reference
      // transparently points at its new home post-grow.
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

  /**
   * Rebuilds this batch's shared material against the atlas's new
   * post-repack textures and swaps it onto the current mesh — every
   * existing geometry/instance is left untouched (see the constructor's own
   * doc comment for why that's safe).
   */
  private onAtlasRepack(): void {
    const oldMaterial = this.mesh.material as Material; // only disposed, so any backend's material type will do
    this.mesh.material = createBatchedTextMaterial(this.atlas.curveTexture, this.atlas.bandTexture);
    oldMaterial.dispose();
  }

  /** Constructs a fresh, empty `BatchedMesh` sized for `maxInstances` glyphs, using this batch's atlas's current textures. */
  private createMesh(maxInstances: number): BatchedMesh {
    // Every panel/button/label/etc. is placed by this library's own CHILD_Z_STEP convention (see
    // Container.ts), never relies on depth-buffer tricks, so this batch draws in the same
    // back-to-front transparent order BatchedMesh already sorts by default (sortObjects).
    const mesh = new BatchedMesh(
      maxInstances,
      maxInstances * VERTICES_PER_GLYPH,
      maxInstances * INDICES_PER_GLYPH,
      createBatchedTextMaterial(this.atlas.curveTexture, this.atlas.bandTexture)
    );
    // See renderOrder.ts's own doc comment for why this is needed now that depthWrite is false.
    mesh.renderOrder = RENDER_ORDER_TEXT;
    // three.js computes a BatchedMesh's whole-mesh bounding sphere once and never refreshes it, so a
    // panel that moves relative to this batch's parent (a root repositioned under a host group, a
    // nested container) would be culled as a whole once its slots leave that stale sphere. Skip the
    // whole-mesh test; per-instance culling (perObjectFrustumCulled) still uses live instance matrices.
    mesh.frustumCulled = false;
    return mesh;
  }
}

const batchesByRootAndAtlas = new WeakMap<object, WeakMap<GlyphAtlas, GlyphBatch>>();

/**
 * Returns the shared `GlyphBatch` for `atlas`, within whichever scene
 * `anyDescendant` belongs to (walking up to its ultimate ancestor, same as
 * `getSharedRoundedRectBatch`), creating one — and adding its `BatchedMesh`
 * to that same ancestor — on first use. Every static glyph anywhere in one
 * scene sharing one atlas shares one batch, and therefore one draw call,
 * regardless of how many `Text` labels exist.
 */
export function getSharedGlyphBatch(anyDescendant: Object3D, atlas: GlyphAtlas): GlyphBatch {
  const root = findTreeRoot(anyDescendant);
  let byAtlas = batchesByRootAndAtlas.get(root);
  if (!byAtlas) {
    byAtlas = new WeakMap();
    batchesByRootAndAtlas.set(root, byAtlas);
  }
  let batch = byAtlas.get(atlas);
  // No batch yet for this (root, atlas) pair — create and register one, parenting its mesh so it
  // renders and inherits that root's own transform (see findTreeRoot's doc comment for why here).
  if (!batch) {
    batch = new GlyphBatch(atlas);
    root.add(batch.mesh);
    byAtlas.set(atlas, batch);
    registerBatch(root, batch, () => byAtlas.delete(atlas));
  }
  return batch;
}
