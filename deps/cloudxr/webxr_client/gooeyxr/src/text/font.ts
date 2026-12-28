/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import * as opentype from 'opentype.js';

/** One quadratic Bézier curve segment of a glyph's outline, in em-space (roughly `[0, 1]`). */
export interface QuadCurve {
  p0x: number;
  p0y: number;
  p1x: number;
  p1y: number;
  p2x: number;
  p2y: number;
}

/** A glyph's ink bounds, in em-space. */
export interface GlyphBounds {
  xMin: number;
  yMin: number;
  xMax: number;
  yMax: number;
}

/** A parsed glyph's outline, ready for band-building (`buildBands`) and atlas packing (`GlyphAtlas`). */
export interface GlyphData {
  curves: QuadCurve[];
  /** Start index (into `curves`) of each disconnected sub-path, e.g. `o`'s outer ring vs. its inner counter-hole. */
  contourStarts: number[];
  bounds: GlyphBounds;
  /** How far the pen advances after this glyph, in em-space. */
  advanceWidth: number;
}

/** A parsed font: per-character glyph outlines in em-space, resolved and cached on demand. */
export interface ParsedFont {
  unitsPerEm: number;
  getGlyph(char: string): GlyphData;
}

/** Bowing applied to line segments so they aren't exactly axis-aligned/collinear, in font units — see `lineToQuadratic`. */
const LINE_EPSILON_FONT_UNITS = 0.125;

/**
 * Converts a line segment to a degenerate quadratic Bézier with a slight
 * perpendicular bow. The renderer's coverage test relies on curves never
 * being exactly collinear with a scanline; bowing every line segment
 * (including axis-aligned ones) avoids that degenerate case uniformly,
 * rather than special-casing it in the shader. Falls back to the exact
 * midpoint for a truly zero-length segment, where the bow direction is
 * undefined.
 */
function lineToQuadratic(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  emScale: number
): QuadCurve {
  const mx = (x0 + x1) * 0.5;
  const my = (y0 + y1) * 0.5;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const epsilon = LINE_EPSILON_FONT_UNITS * emScale;
  const len = Math.sqrt(dx * dx + dy * dy);
  const invLen = len > 0 ? epsilon / len : 0; // zero-length segment: no direction to bow along, keep the exact midpoint
  const nx = -dy * invLen;
  const ny = dx * invLen;
  return { p0x: x0, p0y: y0, p1x: mx + nx, p1y: my + ny, p2x: x1, p2y: y1 };
}

/** Splits a cubic Bézier at `t = 0.5` (De Casteljau) into two quadratics — an approximation, adequate for UI-sized text. */
function cubicToQuadratics(
  x0: number,
  y0: number,
  c1x: number,
  c1y: number,
  c2x: number,
  c2y: number,
  x3: number,
  y3: number
): QuadCurve[] {
  const mx = (x0 + 3 * c1x + 3 * c2x + x3) / 8;
  const my = (y0 + 3 * c1y + 3 * c2y + y3) / 8;
  const q1x = (-x0 + 3 * c1x + 3 * c2x - x3) / 4;
  const q1y = (-y0 + 3 * c1y + 3 * c2y - y3) / 4;
  return [
    { p0x: x0, p0y: y0, p1x: (x0 + c1x) / 2, p1y: (y0 + c1y) / 2, p2x: mx, p2y: my },
    { p0x: mx, p0y: my, p1x: q1x, p1y: q1y, p2x: x3, p2y: y3 },
  ];
}

/**
 * Parses a font from a buffer and returns an accessor for per-character glyph
 * outline data, in em-space, with per-character results cached. Every 'M' in
 * a glyph's path starts a new, disconnected sub-path — tracked via
 * `contourStarts` so callers (atlas packing) never treat a multi-contour
 * glyph (e.g. `o`'s ring and counter-hole) as one contiguous outline.
 */
export function parseFont(buffer: ArrayBuffer): ParsedFont {
  const font = opentype.parse(buffer);
  const unitsPerEm = font.unitsPerEm;
  const emScale = 1 / unitsPerEm;
  const cache = new Map<string, GlyphData>();

  /**
   * Resolves a character's glyph outline into em-space curves, caching the
   * result so repeated lookups of the same character (common across a UI's
   * labels) don't re-walk the font's path commands.
   */
  function getGlyph(char: string): GlyphData {
    // Per-character memoization: parsing/converting the outline is the expensive part.
    const cached = cache.get(char);
    if (cached) return cached;

    const glyph = font.charToGlyph(char);
    const commands = glyph.path.commands;
    const curves: QuadCurve[] = [];
    const contourStarts: number[] = [];
    const s = emScale;
    let startX = 0;
    let startY = 0;
    let curX = 0;
    let curY = 0;

    for (const cmd of commands) {
      switch (cmd.type) {
        case 'M': // starts a new sub-path
          contourStarts.push(curves.length);
          startX = curX = cmd.x * s;
          startY = curY = cmd.y * s;
          break;
        case 'L': {
          // Every renderable curve must be a quadratic (the shader only solves quadratics),
          // so straight lines are bowed into a degenerate quadratic rather than kept as-is.
          const x1 = cmd.x * s;
          const y1 = cmd.y * s;
          curves.push(lineToQuadratic(curX, curY, x1, y1, emScale));
          curX = x1;
          curY = y1;
          break;
        }
        case 'Q': {
          // Already quadratic: just rescale from font units to em-space, no shape conversion needed.
          const x1 = cmd.x * s;
          const y1 = cmd.y * s;
          curves.push({ p0x: curX, p0y: curY, p1x: cmd.x1 * s, p1y: cmd.y1 * s, p2x: x1, p2y: y1 });
          curX = x1;
          curY = y1;
          break;
        }
        case 'C': {
          // Cubics aren't supported by the shader either; split into two quadratics (an approximation).
          const x1 = cmd.x * s;
          const y1 = cmd.y * s;
          curves.push(
            ...cubicToQuadratics(curX, curY, cmd.x1 * s, cmd.y1 * s, cmd.x2 * s, cmd.y2 * s, x1, y1)
          );
          curX = x1;
          curY = y1;
          break;
        }
        case 'Z': // close the sub-path, bowing the closing edge like any other line
          if (curX !== startX || curY !== startY) {
            curves.push(lineToQuadratic(curX, curY, startX, startY, emScale));
          }
          curX = startX;
          curY = startY;
          break;
      }
    }

    let xMin = Infinity;
    let yMin = Infinity;
    let xMax = -Infinity;
    let yMax = -Infinity;
    // Bound by all three control points, not just the curve's endpoints: for a quadratic
    // the control point p1 isn't on the curve itself, but it does bound it (convex hull
    // property), so this stays a safe (if occasionally slightly loose) bounding box.
    for (const c of curves) {
      xMin = Math.min(xMin, c.p0x, c.p1x, c.p2x);
      yMin = Math.min(yMin, c.p0y, c.p1y, c.p2y);
      xMax = Math.max(xMax, c.p0x, c.p1x, c.p2x);
      yMax = Math.max(yMax, c.p0y, c.p1y, c.p2y);
    }
    if (!Number.isFinite(xMin)) {
      // A glyph with no ink (e.g. space) has no curves to bound — collapse to a point rather than +/-Infinity.
      xMin = yMin = xMax = yMax = 0;
    }

    const data: GlyphData = {
      curves,
      contourStarts: contourStarts.length > 0 ? contourStarts : [0],
      bounds: { xMin, yMin, xMax, yMax },
      advanceWidth: glyph.advanceWidth! * emScale,
    };
    cache.set(char, data);
    return data;
  }

  return { unitsPerEm, getGlyph };
}
