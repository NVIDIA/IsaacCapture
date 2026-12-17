/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Size } from '../types.js';

import type { LayoutNode, LayoutStyle, Rect } from './types.js';

/** A node's content-driven ("auto") size, as computed by `measureAuto` before `arrange` resolves any `'100%'` children against a definite parent size. */
interface Size2D {
  width: number;
  height: number;
}

/**
 * Computes every node's `Rect`, given the root's own available size. A
 * two-pass algorithm, the same shape used by real flexbox-style engines
 * (Yoga, Flutter, CSS itself):
 *
 * 1. `measureAuto` — bottom-up. For every node, computes the size it would
 *    have if both its axes were `'auto'` (i.e. purely content-driven: sized
 *    around its children, or around a leaf's own `measure()`). A `'100%'`
 *    child contributes nothing to its parent's auto measurement here — a
 *    percentage against a not-yet-known parent size is itself unknown, the
 *    same rule CSS uses — so that resolution is deferred entirely to step 2.
 * 2. `arrange` — top-down. Starting from the root's own definite size (from
 *    `availableWidth`/`availableHeight`), each node's concrete size is now
 *    known, so its children's `'100%'` can finally resolve against it,
 *    `'auto'` reuses step 1's cached answer, and fixed numbers are just
 *    numbers. From there: apply the one `grow` child (main axis, expand
 *    only), apply `alignItems: 'stretch'` to any `'auto'`-cross-axis
 *    children, place children via `justifyContent`/`gap`, and recurse.
 *
 * Scope, matching this library's actual usage: no wrapping, no flex-basis,
 * no flex-shrink, and at most one growing child per container — a small
 * fraction of full flexbox, sized to what real screens built against this
 * API need.
 */
export function computeLayout(
  root: LayoutNode,
  availableWidth: number,
  availableHeight: number
): Map<LayoutNode, Rect> {
  const autoSizes = new Map<LayoutNode, Size2D>();
  measureAuto(root, autoSizes);

  const rootAuto = autoSizes.get(root)!;
  const rootWidth = resolveAxis(root.style.width, availableWidth, rootAuto.width);
  const rootHeight = resolveAxis(root.style.height, availableHeight, rootAuto.height);

  const rects = new Map<LayoutNode, Rect>();
  arrange(root, { x: 0, y: 0, width: rootWidth, height: rootHeight }, autoSizes, rects);
  return rects;
}

/** Resolves one axis's own size: a fixed number as-is, `'100%'` against `available` (falling back to `auto` if `available` is unknown), `'auto'` as given. */
function resolveAxis(mode: Size, available: number, auto: number): number {
  if (typeof mode === 'number') return Math.max(0, mode);
  if (mode === '100%') return available;
  return auto;
}

/**
 * Bottom-up: fills `autoSizes` with every node's content-driven size —
 * what it would measure to if both its width and height were `'auto'`.
 * Independent of any parent's size, so it only needs to run once per node,
 * not once per (node, available-size) pair.
 */
function measureAuto(node: LayoutNode, autoSizes: Map<LayoutNode, Size2D>): Size2D {
  const cached = autoSizes.get(node);
  if (cached) return cached;

  const size = node.measure ? node.measure() : measureAutoFromChildren(node, autoSizes);
  autoSizes.set(node, size);
  return size;
}

/** The `'auto'`-size of a container, derived from its children: main-axis sum + gaps + padding, cross-axis max + padding. */
function measureAutoFromChildren(node: LayoutNode, autoSizes: Map<LayoutNode, Size2D>): Size2D {
  const isRow = node.style.direction === 'row';
  let mainSum = 0;
  let crossMax = 0;

  for (const child of node.children) {
    const childAuto = measureAuto(child, autoSizes); // always recurse, even for a fixed/percent child — a grandchild might still be 'auto'
    const mainStyle = isRow ? child.style.width : child.style.height;
    const crossStyle = isRow ? child.style.height : child.style.width;
    mainSum += autoContribution(mainStyle, isRow ? childAuto.width : childAuto.height);
    crossMax = Math.max(
      crossMax,
      autoContribution(crossStyle, isRow ? childAuto.height : childAuto.width)
    );
  }
  mainSum += node.style.gap * Math.max(0, node.children.length - 1);

  const contentMain = mainSum + node.style.padding * 2;
  const contentCross = crossMax + node.style.padding * 2;
  return isRow
    ? { width: contentMain, height: contentCross }
    : { width: contentCross, height: contentMain };
}

/** How much one child contributes to its parent's auto measurement on one axis: its fixed size, its auto size, or 0 for `'100%'` (deferred to `arrange`). */
function autoContribution(mode: Size, auto: number): number {
  if (typeof mode === 'number') return Math.max(0, mode);
  if (mode === '100%') return 0;
  return auto;
}

/** One child's resolved (main, cross) size mid-`arrange`, plus its original cross-axis style — kept around so `applyStretch` can tell an `'auto'` cross size (eligible to stretch) apart from a fixed/percent one (not). */
interface ChildSize {
  main: number;
  cross: number;
  crossStyle: Size;
}

/**
 * Top-down: given `rect` as this node's own final, definite size and
 * position, resolves and positions every child, then recurses so
 * grandchildren resolve against each child's now-definite rect in turn.
 */
function arrange(
  node: LayoutNode,
  rect: Rect,
  autoSizes: Map<LayoutNode, Size2D>,
  rects: Map<LayoutNode, Rect>
): void {
  rects.set(node, rect);
  if (node.children.length === 0) return;

  const isRow = node.style.direction === 'row';
  const contentX = rect.x + node.style.padding;
  const contentY = rect.y + node.style.padding;
  const contentWidth = Math.max(0, rect.width - node.style.padding * 2);
  const contentHeight = Math.max(0, rect.height - node.style.padding * 2);
  const contentMain = isRow ? contentWidth : contentHeight;
  const contentCross = isRow ? contentHeight : contentWidth;

  const sizes = resolveChildSizes(node, isRow, contentMain, contentCross, autoSizes);
  applyGrow(node, sizes, contentMain);
  applyStretch(node, sizes, contentCross);

  const gapCount = Math.max(0, node.children.length - 1);
  const totalMain = sizes.reduce((sum, s) => sum + s.main, 0) + node.style.gap * gapCount;
  const freeSpace = Math.max(0, contentMain - totalMain);
  let cursor = mainStartOffset(node.style.justifyContent, freeSpace);
  const gap = effectiveGap(node.style.justifyContent, node.style.gap, freeSpace, gapCount);

  for (let i = 0; i < node.children.length; i++) {
    const child = node.children[i]!;
    const size = sizes[i]!;
    const crossOffset = alignOffset(node.style.alignItems, contentCross, size.cross);
    // Main/cross are axis-agnostic; swap them back onto x/y (and width/height) here since Rect is always screen-space.
    const childRect: Rect = isRow
      ? { x: contentX + cursor, y: contentY + crossOffset, width: size.main, height: size.cross }
      : { x: contentX + crossOffset, y: contentY + cursor, width: size.cross, height: size.main };
    arrange(child, childRect, autoSizes, rects);
    cursor += size.main + gap;
  }
}

/** Resolves every child's own concrete (main, cross) size against this node's now-definite content box. */
function resolveChildSizes(
  node: LayoutNode,
  isRow: boolean,
  contentMain: number,
  contentCross: number,
  autoSizes: Map<LayoutNode, Size2D>
): ChildSize[] {
  return node.children.map(child => {
    const auto = autoSizes.get(child)!;
    const mainStyle = isRow ? child.style.width : child.style.height;
    const crossStyle = isRow ? child.style.height : child.style.width;
    const main = resolveAxis(mainStyle, contentMain, isRow ? auto.width : auto.height);
    const cross = resolveAxis(crossStyle, contentCross, isRow ? auto.height : auto.width);
    return { main, cross, crossStyle };
  });
}

/** Expands the first `grow`-marked child to fill any leftover main-axis space. Never shrinks it — a child already larger than its share is left alone. */
function applyGrow(node: LayoutNode, sizes: ChildSize[], contentMain: number): void {
  const growIndex = node.children.findIndex(c => c.grow);
  if (growIndex === -1) return;
  const gapCount = Math.max(0, node.children.length - 1);
  const totalMain = sizes.reduce((sum, s) => sum + s.main, 0) + node.style.gap * gapCount;
  const leftover = contentMain - totalMain;
  if (leftover > 0) sizes[growIndex]!.main += leftover;
}

/** Overrides an `'auto'`-cross-axis child's cross size to fill the parent's cross axis, when `alignItems: 'stretch'`. */
function applyStretch(node: LayoutNode, sizes: ChildSize[], contentCross: number): void {
  if (node.style.alignItems !== 'stretch') return;
  for (const size of sizes) {
    if (size.crossStyle === 'auto') size.cross = contentCross;
  }
}

/** Where the first child starts along the main axis, before any gap, for a given `justifyContent`. */
function mainStartOffset(justify: LayoutStyle['justifyContent'], freeSpace: number): number {
  switch (justify) {
    case 'center':
      return freeSpace / 2;
    case 'end':
      return freeSpace;
    default: // 'start' and 'space-between' both start flush with the content box
      return 0;
  }
}

/** The gap actually used between children — `space-between` widens it to consume all leftover space; every other mode uses the style's own gap unchanged. */
function effectiveGap(
  justify: LayoutStyle['justifyContent'],
  gap: number,
  freeSpace: number,
  gapCount: number
): number {
  if (justify === 'space-between' && gapCount > 0) return gap + freeSpace / gapCount;
  return gap;
}

/** A child's offset within the cross axis's available space, for a given `alignItems`. */
function alignOffset(
  align: LayoutStyle['alignItems'],
  crossSpace: number,
  childCross: number
): number {
  switch (align) {
    case 'center':
      return (crossSpace - childCross) / 2;
    case 'end':
      return crossSpace - childCross;
    default: // 'start' and 'stretch' both sit flush with the content box's cross-axis start
      return 0;
  }
}
