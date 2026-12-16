/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { BufferAttribute, Mesh, Sphere, type Box3, type Color, type Material } from 'three';

import {
  createDynamicGlyphGridGeometry,
  writeCellQuad,
  type DynamicGlyphCellMetrics,
} from '../render/dynamicGlyphGeometry.js';
import { RENDER_ORDER_TEXT } from '../render/renderOrder.js';

import type { CellSnapshot } from './choiceLayout.js';
import type { ParsedFont } from './font.js';
import { getSharedAtlas } from './GlyphAtlas.js';
import { getGlyphRenderData } from './glyphIndexTable.js';
import { createDynamicGlyphMaterial } from './material.js';

/** The attributes a `CellSnapshot` carries, in the geometry's own names. */
const SNAPSHOT_ATTRIBUTES = [
  'position',
  'aBandLoc',
  'aBoundsMin',
  'aBoundsSize',
  'aIsBlank',
] as const satisfies readonly (keyof CellSnapshot)[];

/**
 * The rendering surface for one slot of a `DynamicText` label: a merged grid of `cellCount` quads
 * sharing one draw call and one material. Each cell's glyph is selected by plain per-vertex
 * attributes (`aBandLoc`/`aBoundsMin`/`aBoundsSize`/`aIsBlank`) written straight into the
 * geometry, never by a texture sampled in the vertex shader (an earlier design did that and was
 * unreliable on a real mobile GPU). One run per slot, so the common one-slot label costs one draw
 * call; a label's static characters render separately through the batched `Text` path.
 *
 * Two kinds of slot use it, and neither ever replaces geometry or material after construction:
 * - A `~`/`^` marker slot is a fixed-pitch grid. `setCellChar` rewrites one cell's four vertices,
 *   with an update range scoped to just those vertices.
 * - A choice slot has its cells' positions and glyph data precomputed per option.
 *   `applyCellSnapshot` copies one option's arrays over the whole run, and the caller supplies
 *   culling bounds covering every position any option can use (`fixedBounds`).
 *
 * `setColor` mutates `currentColor`, the exact `Color` object the material's uniform holds, in
 * place, so a recolor is picked up on the next render with no material or node-graph churn.
 */
export class DynamicGlyphRun extends Mesh {
  private readonly font: ParsedFont;
  private readonly fontSize: number;
  /** Half the shared quad size, kept for `setPlacedText`, which repositions quads. */
  private readonly halfQuadWidth: number;
  private readonly halfQuadHeight: number;
  private readonly currentColor: Color;
  /** Stops this run following atlas repacks; called by `dispose`, since the atlas outlives every run. */
  private readonly unsubscribeRepack: () => void;
  private disposed = false;
  /** What `setPlacedText` last wrote per cell, so it can skip unchanged cells; created on first use. */
  private placed: { chars: (string | undefined)[]; x: Float32Array; y: Float32Array } | null = null;

  constructor(
    font: ParsedFont,
    cellCount: number,
    metrics: DynamicGlyphCellMetrics,
    fontSize: number,
    color: Color,
    fixedBounds?: Box3
  ) {
    const geometry = createDynamicGlyphGridGeometry(cellCount, metrics);
    // A run whose cells move (see `applyCellSnapshot`) must not derive its culling bounds from
    // whatever positions it happened to be constructed with: the caller supplies a box covering
    // every position it will ever write, set once and never recomputed.
    if (fixedBounds) {
      geometry.boundingBox = fixedBounds.clone();
      geometry.boundingSphere = fixedBounds.getBoundingSphere(new Sphere());
    }
    const atlas = getSharedAtlas(font);
    // Every cell's quad is this block's own fixed em-space size (see getMonospaceCellMetrics's own
    // doc comment) — the material needs it in em-space, not world/fontSize-scaled units, to map a
    // cell's uv onto the CURRENT glyph's own em-space bounds correctly (see evalCoverage's doc
    // comment in materialNode.ts/materialGL.ts for why this can't just reuse boundsSize).
    const cellSizeEm = { x: metrics.quadWidth / fontSize, y: metrics.quadHeight / fontSize };
    // Clone once, up front: this exact object instance (not the caller's `color`) is the one the
    // material's uniform holds a live reference to, and the one setColor() mutates in place below —
    // cloning avoids setColor() ever mutating a Color object the caller still owns.
    const currentColor = color.clone();
    const material = createDynamicGlyphMaterial(
      atlas.curveTexture,
      atlas.bandTexture,
      cellSizeEm,
      currentColor
    );
    super(geometry, material);
    // See render/renderOrder.ts's own doc comment for why this is needed now that depthWrite is false.
    this.renderOrder = RENDER_ORDER_TEXT;
    this.font = font;
    this.fontSize = fontSize;
    this.halfQuadWidth = metrics.quadWidth / 2;
    this.halfQuadHeight = metrics.quadHeight / 2;
    this.currentColor = currentColor;

    // A repack only replaces the atlas's curveTexture/bandTexture — every cell's own
    // bandLoc/bounds attribute data is baked into this instance's geometry at construction/set()
    // time and stays valid across a repack (every PRINTABLE_ASCII glyph's own bounds and band
    // location are stable, the same invariant GlyphBatch relies on), so only the material's
    // texture uniforms need rebuilding — carrying forward whatever color setColor() most recently
    // set, not the construction-time one.
    this.unsubscribeRepack = atlas.onRepack(() => {
      const oldMaterial = this.material as Material;
      this.material = createDynamicGlyphMaterial(
        atlas.curveTexture,
        atlas.bandTexture,
        cellSizeEm,
        this.currentColor
      );
      oldMaterial.dispose();
    });
  }

  /** Sets one cell's displayed character — the entire cost of a value change (see the class doc comment). */
  setCellChar(cellIndex: number, char: string): void {
    const isBlank = char === ' ';
    const data = isBlank ? null : getGlyphRenderData(this.font, char);
    const vBase = cellIndex * 4;

    const aBandLoc = this.geometry.getAttribute('aBandLoc') as BufferAttribute;
    const aBoundsMin = this.geometry.getAttribute('aBoundsMin') as BufferAttribute;
    const aBoundsSize = this.geometry.getAttribute('aBoundsSize') as BufferAttribute;
    const aIsBlank = this.geometry.getAttribute('aIsBlank') as BufferAttribute;

    for (let v = 0; v < 4; v++) {
      const vertex = vBase + v;
      aBandLoc.setXY(vertex, data ? data.bandLoc.x : 0, data ? data.bandLoc.y : 0);
      aBoundsMin.setXY(vertex, data ? data.boundsMin.x : 0, data ? data.boundsMin.y : 0);
      aBoundsSize.setXY(vertex, data ? data.boundsSize.x : 1, data ? data.boundsSize.y : 1);
      aIsBlank.setX(vertex, isBlank ? 1 : 0);
    }

    // Scoped to exactly this cell's own 4 vertices, in flat typed-array element units (not vertex
    // indices) — see BufferAttribute.addUpdateRange's own semantics — so a single-cell set() never
    // re-uploads the whole block's buffer.
    for (const attr of [aBandLoc, aBoundsMin, aBoundsSize, aIsBlank]) {
      attr.addUpdateRange(vBase * attr.itemSize, 4 * attr.itemSize);
      attr.needsUpdate = true;
    }
  }

  /**
   * Shows `text` with each character's ink centered horizontally at `centersX[i]` (the run's local
   * space) and vertically on its own ink center relative to the baseline; cells past the end of
   * `text` go blank. This is a numeric slot's whole value change, and it is incremental: a cell
   * whose character and x are unchanged is skipped, a cell whose character changed but whose quad
   * placement did not rewrites only its glyph attributes, and each attribute is flagged for upload
   * over just the span of cells that changed. No geometry or material is replaced and nothing is
   * allocated. The run's culling bounds must already cover every position this can write (the
   * constructor's `fixedBounds`).
   *
   * @param text - At most this run's cell count of printable ASCII characters.
   * @param centersX - One x per character of `text`.
   */
  setPlacedText(text: string, centersX: ArrayLike<number>): void {
    const position = this.geometry.getAttribute('position') as BufferAttribute;
    const glyphAttrs = ['aBandLoc', 'aBoundsMin', 'aBoundsSize', 'aIsBlank'].map(
      name => this.geometry.getAttribute(name) as BufferAttribute
    );
    const [aBandLoc, aBoundsMin, aBoundsSize, aIsBlank] = glyphAttrs as [
      BufferAttribute,
      BufferAttribute,
      BufferAttribute,
      BufferAttribute,
    ];
    const cellCount = aIsBlank.count / 4;
    this.placed ??= {
      chars: new Array<string | undefined>(cellCount).fill(undefined),
      x: new Float32Array(cellCount),
      y: new Float32Array(cellCount),
    };
    const placed = this.placed;
    let glyphFirst = cellCount;
    let glyphLast = -1;
    let positionFirst = cellCount;
    let positionLast = -1;
    for (let cell = 0; cell < cellCount; cell++) {
      const char = text[cell];
      // A blank cell parks at the run's origin, like an unused cell of a choice option.
      const blank = char === undefined || char === ' ';
      // The cache key is the displayed character; a blank is stored as ' ' whether padded or typed.
      const key = blank ? ' ' : char;
      const bounds = blank ? null : this.font.getGlyph(char).bounds;
      const cy = bounds ? ((bounds.yMin + bounds.yMax) / 2) * this.fontSize : 0;
      const cx = blank ? 0 : centersX[cell]!;
      // Unchanged character and placement: nothing to write or upload for this cell.
      const sameChar = placed.chars[cell] === key;
      const samePlacement = sameChar && placed.x[cell] === Math.fround(cx);
      if (samePlacement) continue;
      if (
        placed.chars[cell] === undefined ||
        placed.x[cell] !== Math.fround(cx) ||
        placed.y[cell] !== Math.fround(cy)
      ) {
        writeCellQuad(
          position.array as Float32Array,
          cell,
          cx,
          cy,
          this.halfQuadWidth,
          this.halfQuadHeight
        );
        placed.x[cell] = cx;
        placed.y[cell] = cy;
        positionFirst = Math.min(positionFirst, cell);
        positionLast = cell;
      }
      if (!sameChar) {
        const data = blank ? null : getGlyphRenderData(this.font, char);
        for (let v = 0; v < 4; v++) {
          const vertex = cell * 4 + v;
          aBandLoc.setXY(vertex, data ? data.bandLoc.x : 0, data ? data.bandLoc.y : 0);
          aBoundsMin.setXY(vertex, data ? data.boundsMin.x : 0, data ? data.boundsMin.y : 0);
          aBoundsSize.setXY(vertex, data ? data.boundsSize.x : 1, data ? data.boundsSize.y : 1);
          aIsBlank.setX(vertex, blank ? 1 : 0);
        }
        placed.chars[cell] = key;
        glyphFirst = Math.min(glyphFirst, cell);
        glyphLast = cell;
      }
    }
    // Ranges are added, never cleared, so uploads still pending from earlier calls are preserved.
    flagCellSpan(position, positionFirst, positionLast, 4);
    for (const attr of glyphAttrs) flagCellSpan(attr, glyphFirst, glyphLast, 4);
  }

  /**
   * Replaces every cell's position and glyph data at once from a precomputed snapshot — the whole
   * cost of switching a choice slot's option. Copies into the existing attribute arrays (no
   * buffer, geometry or material is replaced) and flags each for upload with a single range
   * covering the whole array, rather than accumulating a range per call.
   *
   * @param snapshot - Arrays sized for exactly this run's cell count.
   * @throws RangeError, before changing anything, if any array's length does not match.
   */
  applyCellSnapshot(snapshot: CellSnapshot): void {
    // Check every array up front so a bad snapshot cannot leave the run half-updated.
    for (const name of SNAPSHOT_ATTRIBUTES) {
      const expected = (this.geometry.getAttribute(name) as BufferAttribute).array.length;
      if (snapshot[name].length !== expected) {
        throw new RangeError(
          `DynamicGlyphRun.applyCellSnapshot: ${name} expected ${expected} values, got ${snapshot[name].length}.`
        );
      }
    }
    for (const name of SNAPSHOT_ATTRIBUTES) {
      const attr = this.geometry.getAttribute(name) as BufferAttribute;
      const source = snapshot[name];
      attr.array.set(source);
      // The whole array was overwritten, so one full range replaces any ranges still pending.
      attr.clearUpdateRanges();
      attr.addUpdateRange(0, source.length);
      attr.needsUpdate = true;
    }
  }

  /**
   * Sets this whole block's color — every cell in it, since a block is
   * exactly the granularity `DynamicText.setColor(slotIndex, ...)` operates
   * at. Mutates `currentColor` in place (see the class doc comment) rather
   * than rebuilding the material — both backends' color uniforms hold a
   * live reference to this exact object, so the change is picked up on the
   * next render with no material/node-graph work at all.
   */
  setColor(color: Color): void {
    this.currentColor.copy(color);
  }

  /** Disposes this block's geometry and material — call before detaching from the scene graph. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.unsubscribeRepack(); // the shared atlas must not keep this run (and its GPU resources) alive
    this.geometry.dispose();
    (this.material as Material).dispose();
  }
}

/**
 * Flags the vertices of cells `first..last` (inclusive) for upload as one range; does nothing when
 * `last < first`, i.e. no cell changed. Existing pending ranges are left in place.
 *
 * @param attr - A per-vertex attribute with 4 vertices per cell.
 * @param first - First changed cell.
 * @param last - Last changed cell.
 * @param verticesPerCell - Vertices per cell.
 */
function flagCellSpan(
  attr: BufferAttribute,
  first: number,
  last: number,
  verticesPerCell: number
): void {
  if (last < first) return;
  attr.addUpdateRange(
    first * verticesPerCell * attr.itemSize,
    (last - first + 1) * verticesPerCell * attr.itemSize
  );
  attr.needsUpdate = true;
}
