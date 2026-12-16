/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { QuadCurve, GlyphBounds } from './font.js';

/** One spatial bucket along an axis: the curves that can intersect a ray cast along that band. */
export interface Band {
  curveIndices: number[];
}

/** A glyph's horizontal- and vertical-axis band structures, used by the shader to skip curves cheaply. */
export interface GlyphBands {
  hBands: Band[];
  vBands: Band[];
}

/** Bands per axis — more bands means fewer curves per band, at the cost of more band headers to read. */
const DEFAULT_BAND_COUNT = 16;
/** Overlap epsilon in em-space, so a curve exactly on a band boundary isn't dropped by floating-point rounding. */
const BAND_EPSILON = 1 / 1024;

/**
 * Buckets a glyph's curves into per-axis bands so the shader only tests
 * curves whose extent overlaps the ray it's evaluating, instead of every
 * curve in the glyph. Each band's curve list is sorted descending by the
 * curve's max coordinate on the query axis, so the shader can stop scanning
 * a band's list as soon as one curve falls outside the pixel — every curve
 * after it, being smaller, is guaranteed to as well.
 */
export function buildBands(
  curves: QuadCurve[],
  bounds: GlyphBounds,
  bandCount = DEFAULT_BAND_COUNT
): GlyphBands {
  return {
    hBands: buildAxisBands(curves, bounds, bandCount, true),
    vBands: buildAxisBands(curves, bounds, bandCount, false),
  };
}

/** Builds one axis's bands (`isHorizontal` selects Y-axis bucketing for horizontal-ray tests, or X-axis for vertical-ray tests). */
function buildAxisBands(
  curves: QuadCurve[],
  bounds: GlyphBounds,
  bandCount: number,
  isHorizontal: boolean
): Band[] {
  const bandMin = isHorizontal ? bounds.yMin : bounds.xMin;
  const bandMax = isHorizontal ? bounds.yMax : bounds.xMax;
  const bandRange = bandMax - bandMin;

  // A degenerate (zero-height/width) glyph has no meaningful axis to bucket by;
  // return empty bands rather than dividing by zero below.
  if (bandRange <= 0) {
    return Array.from({ length: bandCount }, () => ({ curveIndices: [] }));
  }

  const bandSize = bandRange / bandCount;
  const bands: Band[] = Array.from({ length: bandCount }, () => ({ curveIndices: [] }));

  for (let i = 0; i < curves.length; i++) {
    const curve = curves[i]!;
    let curveMin: number;
    let curveMax: number;
    if (isHorizontal) {
      curveMin = Math.min(curve.p0y, curve.p1y, curve.p2y);
      curveMax = Math.max(curve.p0y, curve.p1y, curve.p2y);
      if (curveMax - curveMin < 1e-10) continue; // purely horizontal: can't cross a horizontal ray
    } else {
      curveMin = Math.min(curve.p0x, curve.p1x, curve.p2x);
      curveMax = Math.max(curve.p0x, curve.p1x, curve.p2x);
      if (curveMax - curveMin < 1e-10) continue; // purely vertical: can't cross a vertical ray
    }

    // BAND_EPSILON widens the range on both ends so a curve sitting exactly on a
    // band boundary is never dropped by floating-point rounding of the division.
    const startBand = Math.max(0, Math.floor((curveMin - bandMin - BAND_EPSILON) / bandSize));
    const endBand = Math.min(
      bandCount - 1,
      Math.floor((curveMax - bandMin + BAND_EPSILON) / bandSize)
    );
    // A curve spanning multiple bands must be listed in every band it overlaps,
    // since any of those bands' rays could cross it.
    for (let b = startBand; b <= endBand; b++) {
      bands[b]!.curveIndices.push(i);
    }
  }

  for (const band of bands) {
    // Sorted descending by the curve's max coordinate on the *other* axis so the
    // shader's early-exit (bandBuilder.ts's doc comment above) is valid: once one
    // curve's max falls outside the pixel, every curve after it is too.
    band.curveIndices.sort((a, b) => {
      const ca = curves[a]!;
      const cb = curves[b]!;
      const maxA = isHorizontal
        ? Math.max(ca.p0x, ca.p1x, ca.p2x)
        : Math.max(ca.p0y, ca.p1y, ca.p2y);
      const maxB = isHorizontal
        ? Math.max(cb.p0x, cb.p1x, cb.p2x)
        : Math.max(cb.p0y, cb.p1y, cb.p2y);
      return maxB - maxA;
    });
  }

  return bands;
}
