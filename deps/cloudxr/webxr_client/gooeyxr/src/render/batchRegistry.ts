/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { BatchedMesh, Object3D } from 'three';

/**
 * Finds the highest ancestor of `object` that still has a parent of its
 * own — i.e. the outermost `createContainer()` root's `object3D` (a direct
 * child of the app's `THREE.Scene`), not the scene itself. The batch is
 * parented here, one level below the true top, deliberately: a Container
 * tree's own root is the thing that actually moves as a unit (a billboard
 * rotation, a root-level drag handle) — parenting the batch there means
 * that motion is inherited for free through ordinary `Object3D` parenting,
 * the same way any of its other children would be, rather than requiring
 * every fill's own matrix to be recomputed and re-uploaded to the GPU on
 * every such change (which defeats the entire point of batching: real,
 * wasted, JS-and-GPU work paid on every frame a billboarded root exists,
 * not just when something actually needs to redraw differently).
 */
export function findTreeRoot(object: Object3D): Object3D {
  let node = object;
  // Stop one level below the true top (the scene): `node.parent.parent` being non-null means
  // `node.parent` is still an intermediate ancestor, not the outermost Container root.
  while (node.parent && node.parent.parent) node = node.parent;
  return node;
}

/** What the registry needs from a shared batch to release it. */
export interface ReleasableBatch {
  /** The batch's current mesh; reassigned when the batch grows, so read it fresh. */
  readonly mesh: BatchedMesh;
  /** Whether the batch holds no live slots. */
  readonly isEmpty: boolean;
  /** Detaches the mesh and frees its GPU resources. */
  dispose(): void;
}

/** One registered batch and the callback that makes its factory forget it. */
interface Entry {
  batch: ReleasableBatch;
  forget: () => void;
}

const entriesByRoot = new WeakMap<object, Set<Entry>>();

/**
 * Records a shared batch under the tree root its mesh was parented to, so
 * {@link releaseUnusedBatches} can find it later. Called by each factory when it creates a batch.
 *
 * @param root - The tree root the batch's mesh was added to.
 * @param batch - The new batch.
 * @param forget - Removes the batch from its factory's lookup, so the next request builds a new one.
 */
export function registerBatch(root: Object3D, batch: ReleasableBatch, forget: () => void): void {
  let entries = entriesByRoot.get(root);
  if (!entries) {
    entries = new Set();
    entriesByRoot.set(root, entries);
  }
  entries.add({ batch, forget });
}

/**
 * Frees the GPU resources (geometry, matrix, color and indirect textures, material) of every shared
 * fill, glyph and polygon batch under `owner`'s tree that no longer holds a live slot, and detaches
 * their meshes.
 *
 * Shared batches belong to the outermost group below the scene, not to any one panel, so destroying
 * a panel frees its slots but leaves the batch meshes and their buffers allocated; removing that
 * group from the scene does not free them either, because three.js releases GPU memory only when
 * a geometry, texture or material is disposed. Call this once the last panel under the group is
 * destroyed, or when the group is about to go away.
 *
 * A batch that still holds a live slot is left alone, so a panel that is still alive keeps working,
 * and the shared font atlas is never touched. Asking again later is safe: the next panel built in
 * the same group simply creates new batches.
 *
 * @param owner - The group the panels were built in, or anything inside its tree.
 */
export function releaseUnusedBatches(owner: Object3D): void {
  // The group may already be detached from the scene, in which case it is its own tree root.
  for (const root of new Set([findTreeRoot(owner), owner])) {
    const entries = entriesByRoot.get(root);
    if (!entries) continue;
    for (const entry of entries) {
      if (!entry.batch.isEmpty) continue;
      entry.batch.dispose();
      entry.forget();
      entries.delete(entry);
    }
  }
}
