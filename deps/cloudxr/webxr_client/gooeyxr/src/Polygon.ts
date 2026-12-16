/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Matrix4, type Object3D } from 'three';

import { Node } from './Node.js';
import {
  parseColor,
  getSharedPolygonBatch,
  MAX_VERTICES_PER_POLYGON,
  type PolygonBatch,
  type PolygonSlot,
} from './render/index.js';
import type { PolygonParams } from './types.js';

/** Default fill color when `PolygonParams.color` is omitted — same "just render something visible" convention as `DEFAULT_TEXT_COLOR`. */
const DEFAULT_POLYGON_COLOR = 'white';

/** Reused across every `refreshBatchTransforms` call to avoid allocating a fresh `Matrix4` per Polygon per resync — same convention as `Container.ts`'s own module-level `scratchMatrix`. */
const scratchMatrix = new Matrix4();

/**
 * A flat-filled convex polygon (a rectangle, a triangle, …) whose shape is
 * given directly as vertex positions rather than derived from layout — built
 * for cases like a network-quality bar graphic, where the content IS a
 * small set of literal shapes, not boxes/text. `vertices` are in 0-1 space
 * relative to the immediate parent Container's own resolved size (`(0,0)`
 * = that container's bottom-left corner, `(1,1)` = its top-right corner,
 * matching three.js's own Y-up local space directly — no flip needed the
 * way layout's top-left-origin `Rect`s need), remapped to local units every
 * time that parent's size changes (`applyContainerSize`), including the
 * very first `render()` call. The size handed to `applyContainerSize` is
 * the parent's own *outer* box (the same size its own background fill
 * uses), not its padded content box — a Polygon that wants to sit inside a
 * parent's padding should get its own dedicated (unpadded) child Container
 * to hold it.
 *
 * Deliberately opts out of the flex layout entirely (`toLayoutNode` stays
 * the `Node` base's no-op): a Polygon never has its own width/height/
 * position resolved by its parent's layout the way a `Container`/`Text`/
 * `Icon` does, and never affects its parent's own auto-sizing or any
 * sibling's position.
 *
 * Every `Polygon` anywhere in a scene shares one draw call via
 * `PolygonBatch` (a `THREE.BatchedMesh`, the same mechanism `Container`
 * fills and `Text` glyphs already use) — unlike `Icon`, which stays
 * unbatched because there's normally only a couple of them per screen; a
 * network-quality bar or similar indicator is exactly the kind of "several
 * small shapes, redrawn/recolored/toggled often" content batching is built
 * for. `setColor`/`setVisible` are both paint-only writes into the shared
 * batch's own per-instance textures/flags — no geometry, material, or
 * object rebuild of any kind on either path (see `PolygonBatch`'s own doc
 * comments for exactly what each one costs).
 *
 * @category Nodes
 */
export class Polygon extends Node {
  private readonly batch: PolygonBatch;
  private readonly slot: PolygonSlot;
  private width = 0;
  private height = 0;

  constructor(
    parent: Object3D,
    vertices: readonly (readonly [number, number])[],
    params: PolygonParams = {}
  ) {
    super(parent);
    this.guard(() => {
      if (vertices.length < 3) {
        throw new Error(`Polygon: needs at least 3 vertices, got ${vertices.length}.`);
      }
      if (vertices.length > MAX_VERTICES_PER_POLYGON) {
        throw new Error(
          `Polygon: supports at most ${MAX_VERTICES_PER_POLYGON} vertices, got ${vertices.length}.`
        );
      }
    });
    const { color, opacity } = parseColor(params.color ?? DEFAULT_POLYGON_COLOR);
    // Cached once, not re-looked-up (a findTreeRoot ancestor walk + WeakMap read) on every later
    // setColor/setVisible/applyContainerSize call — this node's parent never changes after
    // construction (the library has no re-parenting API), so it's safe to resolve just once here.
    this.batch = getSharedPolygonBatch(this.object3D);
    // Zero-sized until the first layout pass (applyContainerSize) resizes it — same convention as
    // Container's own handle proxy, for the identical reason (no parent size known yet).
    this.slot = this.batch.allocate(vertices, 0, 0, color, opacity);
    if (params.visible === false) this.batch.setVisible(this.slot, false);
  }

  /**
   * Remaps this polygon's vertices against its parent Container's newly
   * resolved size — called automatically by that Container on every layout
   * pass (a `Container.render()` call, or an ancestor's own layout pass
   * recursing into it); apps never call this themselves.
   *
   * @internal
   */
  override applyContainerSize(width: number, height: number): void {
    // No-op guard: a layout pass that leaves this polygon's parent unchanged shouldn't touch the
    // batch at all, same convention as GlyphText/DynamicText's own change-guarded setters.
    if (width === this.width && height === this.height) return;
    this.width = width;
    this.height = height;
    this.batch.resize(this.slot, width, height);
  }

  /**
   * Rewrites this polygon's current world transform into its batch slot —
   * see `Node.refreshBatchTransforms`'s own doc comment for when this is
   * called. Mirrors `Container.refreshBatchTransforms`'s own root-relative
   * matrix math exactly (this node's `object3D` is already up to date by
   * the time this runs, since an ancestor Container's own
   * `updateMatrixWorld(true)` — called before it recurses into children —
   * covers it).
   *
   * @internal
   */
  override refreshBatchTransforms(): void {
    const root = this.batch.mesh.parent!;
    scratchMatrix.copy(root.matrixWorld).invert().multiply(this.object3D.matrixWorld);
    this.batch.setTransform(this.slot, scratchMatrix);
  }

  /** Sets this polygon's fill color (and, if the string carries an alpha channel, its opacity) — a paint-only write into the shared batch, never a rebuild. */
  setColor(color: string): void {
    const { color: parsed, opacity } = parseColor(color);
    this.batch.setColor(this.slot, parsed, opacity);
  }

  /** Sets whether this polygon renders at all — a single flag flip in the shared batch (see `PolygonBatch.setVisible`'s own doc comment), not a scene-graph visibility change. */
  setVisible(visible: boolean): void {
    this.batch.setVisible(this.slot, visible);
  }

  /** This polygon's current visibility — overrides `Node`'s own `object3D.visible`-backed accessor, since a Polygon's visuals live entirely in the shared batch, not on its own `object3D`. */
  override get visible(): boolean {
    return this.batch.getVisible(this.slot);
  }

  override set visible(value: boolean) {
    this.setVisible(value);
  }

  /** Frees this polygon's batch slot — call before detaching from the scene graph. */
  override destroy(): void {
    if (this.isDestroyed) return;
    this.batch.free(this.slot);
    super.destroy();
  }
}
