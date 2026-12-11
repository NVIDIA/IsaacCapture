/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Size, Direction, AlignItems, JustifyContent } from '../types.js';

/** The layout-relevant style of one node. A subset of `ContainerParams` — only what this engine resolves. */
export interface LayoutStyle {
  direction: Direction;
  width: Size;
  height: Size;
  /** Space between children along the main axis. Expected non-negative. */
  gap: number;
  /** Uniform inset on all four sides, between this node's own box and its children's content box. Expected non-negative. */
  padding: number;
  alignItems: AlignItems;
  justifyContent: JustifyContent;
}

/**
 * One node in the tree this engine lays out. Deliberately not GooeyXR's own
 * `Node`/`Container` classes — a plain, render-agnostic structure, so the
 * algorithm has no dependency on three.js and is trivial to unit test.
 */
export interface LayoutNode {
  style: LayoutStyle;
  children: LayoutNode[];
  /**
   * Marks this node as the one child its parent expands to fill leftover
   * main-axis space. At most one child per parent should set this; if more
   * than one does, only the first (in `children` order) is honored.
   */
  grow?: boolean;
  /**
   * For a leaf with no children (e.g. text or an image) whose size comes
   * from its content rather than from children — called once during
   * measurement when either axis is `'auto'`. Mutually exclusive with
   * having children: a node with `measure` set is never also walked for
   * child-based auto-sizing.
   */
  measure?: () => { width: number; height: number };
}

/** A node's resolved position and size, relative to its parent's content-box origin (or the root's own origin, for the root). */
export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}
