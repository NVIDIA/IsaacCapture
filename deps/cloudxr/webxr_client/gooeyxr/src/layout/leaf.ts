/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { LayoutNode, LayoutStyle } from './types.js';

/**
 * The layout style every non-Container leaf uses (`Text`, `DynamicText`,
 * `Icon`, …). `direction`/`gap`/`padding`/`alignItems`/`justifyContent` are
 * all meaningless for a leaf with no children — these are neutral
 * placeholders, never read.
 */
const LEAF_STYLE: LayoutStyle = {
  direction: 'column',
  width: 'auto',
  height: 'auto',
  gap: 0,
  padding: 0,
  alignItems: 'start',
  justifyContent: 'start',
};

/** Builds a leaf `LayoutNode` whose size comes entirely from `measure` — shared by every node kind whose size is intrinsic rather than computed from children. */
export function createLeafLayoutNode(measure: () => { width: number; height: number }): LayoutNode {
  return { style: LEAF_STYLE, children: [], measure };
}
