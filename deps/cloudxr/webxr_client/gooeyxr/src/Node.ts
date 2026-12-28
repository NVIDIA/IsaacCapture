/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Group, type Object3D } from 'three';

import type { LayoutNode, Rect } from './layout/index.js';

/**
 * Base class for every GooeyXR node. Owns one `THREE.Object3D` and its lifecycle
 * (parenting, visibility, destruction) — everything a node needs regardless of
 * what kind of content it renders.
 *
 * @category Nodes
 */
export abstract class Node {
  /** The three.js object this node is represented by in the scene graph. */
  readonly object3D: Object3D;

  private destroyed = false;

  /**
   * The Container that tracks this node as a child, set when it is created through an `add*`
   * method; `destroy()` unregisters from it so a destroyed node is never laid out again.
   *
   * @internal
   */
  owner: { removeChildNode(child: Node): void } | null = null;

  protected constructor(parent: Object3D) {
    this.object3D = new Group();
    parent.add(this.object3D); // every node is parented immediately, never left detached
  }

  /**
   * Runs a check or lookup a constructor can fail on (an invalid argument, a missing font or icon),
   * and if it throws, detaches this half-built node from its parent before rethrowing. The base
   * constructor has already parented the node, so without this a failed construction leaves an
   * empty group behind in the scene graph. Call it before anything that allocates batch slots.
   */
  protected guard<T>(step: () => T): T {
    try {
      return step();
    } catch (error) {
      this.object3D.removeFromParent();
      throw error;
    }
  }

  /** Whether this node (and its subtree) is rendered. */
  get visible(): boolean {
    return this.object3D.visible;
  }

  /** Shows or hides this node and its whole subtree. Hidden nodes are not drawn; a hidden Container's widgets still exist, so show them again with `visible = true`. */
  set visible(value: boolean) {
    this.object3D.visible = value;
  }

  /**
   * Detaches this node from the scene graph. Idempotent — calling it more than once
   * is a no-op rather than an error, so callers don't need to track whether they
   * already destroyed a node before doing it again.
   */
  destroy(): void {
    if (this.destroyed) return;
    this.object3D.removeFromParent();
    this.owner?.removeChildNode(this); // a destroyed child must not stay in its parent's layout
    this.owner = null;
    this.destroyed = true;
  }

  /** Whether `destroy()` has already been called on this node. */
  get isDestroyed(): boolean {
    return this.destroyed;
  }

  /**
   * Builds this node's layout-engine representation and records it in
   * `layoutNodeOf` (keyed by this node) so a `Container` walking its own
   * subtree can later look up the resolved `Rect` to position this node
   * with. The base implementation returns `null`: a node kind that opts out
   * of layout entirely (currently only `Polygon`, whose own shape/position
   * comes from explicit 0-1 vertex coordinates instead, see
   * `applyContainerSize`) simply doesn't contribute to or get positioned by
   * its parent's layout, rather than every such node needing its own
   * explicit opt-out.
   *
   * @internal
   */
  toLayoutNode(_layoutNodeOf: Map<Node, LayoutNode>): LayoutNode | null {
    return null;
  }

  /**
   * Called after a parent has positioned this node via layout, so this node
   * can do any further layout of its own — a `Container` positions its
   * children; most other node kinds (`Text`, `Icon`, …) have nothing left
   * to do once positioned and use the base no-op. `Button` delegates to its
   * internal `Container` here, since it composes one rather than extending it.
   *
   * @internal
   */
  applyOwnLayout(_layoutNodeOf: Map<Node, LayoutNode>, _rects: Map<LayoutNode, Rect>): void {}

  /**
   * Called by a parent `Container` after every layout pass, with that
   * Container's own resolved (unpadded, outer) width/height — even for a
   * node kind like `Polygon` that opts out of layout participation
   * entirely (`toLayoutNode` returns `null`, so it never gets a `Rect` of
   * its own via the normal layout hookup). The base implementation is a
   * no-op; only `Polygon` currently overrides it, to remap its 0-1
   * vertex coordinates against the new size.
   *
   * @internal
   */
  applyContainerSize(_width: number, _height: number): void {}

  /**
   * Recomputes this node's own `matrixWorld` and, for any node kind that
   * holds a batched fill or batched glyphs (`Container`, `Text`, and
   * anything that composes one), rewrites its current world transform into
   * that batch's slot(s) — a no-op base for node kinds with nothing batched
   * of their own (`Icon`, …). Needed because a batch (see
   * `render/RoundedRectBatch.ts`, `render/GlyphBatch.ts`) is a separate
   * top-level object, not a literal child of `object3D`, so it doesn't
   * inherit transform updates through the normal scene graph the way a
   * plain child `Mesh` would. Called automatically wherever this library
   * itself mutates a node's transform outside of a `Container.render()`
   * layout pass (a handle drag, a billboard rotation) — callers never need
   * to call this themselves.
   *
   * `matrixWorldFresh` lets a caller that already forced an
   * `updateMatrixWorld(true)` covering this node (an ancestor `Container`'s
   * own call, which three.js recurses through the whole subtree already)
   * tell this node to skip doing it again — without this, every node in a
   * deep tree would redundantly re-walk its own subtree's matrices on every
   * resync, an O(depth) amplification for no benefit. Defaults to `false`
   * so a node resynced on its own (no owning layout tree, e.g. a standalone
   * `Text`) still updates itself correctly.
   *
   * @internal
   */
  refreshBatchTransforms(_matrixWorldFresh = false): void {}
}
