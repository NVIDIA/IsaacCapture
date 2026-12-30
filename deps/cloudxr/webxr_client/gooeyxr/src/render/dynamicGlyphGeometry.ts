/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { BufferAttribute, BufferGeometry } from 'three';

/** Everything needed to size/space every cell in one `DynamicGlyphRun`'s merged geometry — see `getMonospaceCellMetrics`'s own doc comment for why these are fixed, worst-case values rather than per-current-glyph ones. */
export interface DynamicGlyphCellMetrics {
  advance: number;
  quadWidth: number;
  quadHeight: number;
  quadCenterY: number;
}

/**
 * Writes one cell's four quad corners, centered on `(cx, cy)`, into a grid geometry's `position`
 * array, in the same vertex order as `createGlyphQuadGeometry` (top-left, top-right, bottom-left,
 * bottom-right). Shared by the fixed-pitch grid builder and by per-option cell snapshots, which
 * place each cell's quad on its own glyph's ink center.
 */
export function writeCellQuad(
  position: Float32Array,
  cell: number,
  cx: number,
  cy: number,
  halfW: number,
  halfH: number
): void {
  const base = cell * 12;
  position[base + 0] = cx - halfW;
  position[base + 1] = cy + halfH;
  position[base + 2] = 0;
  position[base + 3] = cx + halfW;
  position[base + 4] = cy + halfH;
  position[base + 5] = 0;
  position[base + 6] = cx - halfW;
  position[base + 7] = cy - halfH;
  position[base + 8] = 0;
  position[base + 9] = cx + halfW;
  position[base + 10] = cy - halfH;
  position[base + 11] = 0;
}

/**
 * One merged, monospaced grid of `cellCount` quads — the whole rendering
 * geometry for one `~`/`^` marker block (see `DynamicText`'s own doc
 * comment: `DynamicText` builds one `DynamicGlyphRun` per marker block, not
 * one for the whole label, so every cell in a given geometry always shares
 * the same `MonospaceCharClass` and therefore the same fixed size — no
 * per-cell size/color attribute is needed here, unlike an earlier version
 * of this module that merged every block in a label into one geometry).
 * Every cell is identically sized (`metrics.quadWidth`/`quadHeight`,
 * `metrics.quadCenterY`) and spaced at a fixed pitch (`metrics.advance`) —
 * content never resizes a cell, only which glyph it displays.
 *
 * Every cell starts blank: `aIsBlank` is `1` throughout, and `aBandLoc`/
 * `aBoundsMin` default to `(0,0)` — never actually sampled as real ink,
 * since `aIsBlank` gates them out — while `aBoundsSize` defaults to `(1,1)`
 * specifically (not `(0,0)`) purely to avoid a divide-by-zero in
 * `evalCoverage`'s own band-index math for a cell whose result is about to
 * be discarded anyway. `DynamicGlyphRun.setCellChar` overwrites all four
 * per-cell attributes directly (see its own doc comment for why these are
 * baked in as plain vertex attributes rather than looked up via a texture
 * sampled from this geometry's own vertex shader).
 *
 * Centered around the local origin on both axes, the same convention
 * `GlyphText`/`StaticGlyphText` use for a proportional run — `DynamicText`
 * then positions the whole resulting `DynamicGlyphRun` object at this
 * block's own place within the label's combined layout via a single
 * `Object3D.position` write, the same way it positions static characters.
 */
export function createDynamicGlyphGridGeometry(
  cellCount: number,
  metrics: DynamicGlyphCellMetrics
): BufferGeometry {
  const { advance, quadWidth, quadHeight, quadCenterY } = metrics;
  const halfW = quadWidth / 2;
  const halfH = quadHeight / 2;
  const totalWidth = cellCount * advance;

  const position = new Float32Array(cellCount * 4 * 3);
  const uv = new Float32Array(cellCount * 4 * 2);
  const aBandLoc = new Float32Array(cellCount * 4 * 2);
  const aBoundsMin = new Float32Array(cellCount * 4 * 2);
  // (1, 1) per vertex, not the Float32Array zero default — see this function's own doc comment.
  const aBoundsSize = new Float32Array(cellCount * 4 * 2).fill(1);
  const aIsBlank = new Float32Array(cellCount * 4).fill(1);
  const indices: number[] = [];

  for (let cell = 0; cell < cellCount; cell++) {
    // Each cell's quad is centered within its own pitch column, then the whole row is centered
    // around the origin — same two-step centering GlyphText/StaticGlyphText apply, just with a
    // fixed pitch instead of each glyph's own advance width.
    const cx = (cell + 0.5) * advance - totalWidth / 2;
    const cy = quadCenterY;
    const vBase = cell * 4;
    const uvBase = vBase * 2;
    writeCellQuad(position, cell, cx, cy, halfW, halfH);
    uv[uvBase + 0] = 0;
    uv[uvBase + 1] = 1;
    uv[uvBase + 2] = 1;
    uv[uvBase + 3] = 1;
    uv[uvBase + 4] = 0;
    uv[uvBase + 5] = 0;
    uv[uvBase + 6] = 1;
    uv[uvBase + 7] = 0;
    indices.push(vBase, vBase + 2, vBase + 1, vBase + 2, vBase + 3, vBase + 1);
  }

  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(position, 3));
  geometry.setAttribute('uv', new BufferAttribute(uv, 2));
  geometry.setAttribute('aBandLoc', new BufferAttribute(aBandLoc, 2));
  geometry.setAttribute('aBoundsMin', new BufferAttribute(aBoundsMin, 2));
  geometry.setAttribute('aBoundsSize', new BufferAttribute(aBoundsSize, 2));
  geometry.setAttribute('aIsBlank', new BufferAttribute(aIsBlank, 1));
  geometry.setIndex(indices);
  return geometry;
}
