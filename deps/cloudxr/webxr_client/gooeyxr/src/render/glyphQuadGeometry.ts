/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { BufferAttribute, BufferGeometry } from 'three';

/** One glyph's atlas-derived shader inputs, baked into the quad's own custom vertex attributes rather than passed as per-material uniforms — see `createGlyphQuadGeometry`'s doc comment for why. */
export interface GlyphQuadParams {
  bandLocX: number;
  bandLocY: number;
  boundsMin: { x: number; y: number };
  boundsSize: { x: number; y: number };
}

/**
 * A single origin-centered quad (4 verts, 2 tris, standard `position`/`uv`),
 * plus three custom per-vertex attributes — `aBoundsMin`, `aBoundsSize`,
 * `aBandLoc` — carrying this specific glyph's atlas location and em-space
 * bounds. Unlike `RoundedRectBatch`'s shapes (whose per-instance data is
 * genuinely geometric, baked into vertex positions), a glyph's per-instance
 * data is shader input the coverage math needs — but `THREE.BatchedMesh` has
 * no generic per-instance uniform mechanism (only a built-in transform and an
 * RGBA color), so it's baked into the quad's own geometry instead, the same
 * way `RoundedRectBatch` bakes shape into geometry: every value here is
 * identical across all 4 of the quad's vertices, so ordinary (non-`flat`)
 * varying interpolation reproduces it exactly in the fragment shader with no
 * precision loss — bilinear-interpolating four identical corner values always
 * yields that same value everywhere in between.
 */
export function createGlyphQuadGeometry(
  width: number,
  height: number,
  params: GlyphQuadParams
): BufferGeometry {
  const halfW = width / 2;
  const halfH = height / 2;
  const geometry = new BufferGeometry();
  // Standard origin-centered quad, CCW winding, matching PlaneGeometry's own vertex order.
  const position = new Float32Array([
    -halfW,
    halfH,
    0,
    halfW,
    halfH,
    0,
    -halfW,
    -halfH,
    0,
    halfW,
    -halfH,
    0,
  ]);
  const uv = new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]);
  geometry.setAttribute('position', new BufferAttribute(position, 3));
  geometry.setAttribute('uv', new BufferAttribute(uv, 2));
  geometry.setIndex([0, 2, 1, 2, 3, 1]);

  const { bandLocX, bandLocY, boundsMin, boundsSize } = params;
  // Repeated 4x (once per vertex) rather than instanced: BatchedMesh merges each glyph's geometry
  // into one shared buffer, so every vertex needs its own copy of this glyph's constant values.
  const aBoundsMin = new Float32Array([
    boundsMin.x,
    boundsMin.y,
    boundsMin.x,
    boundsMin.y,
    boundsMin.x,
    boundsMin.y,
    boundsMin.x,
    boundsMin.y,
  ]);
  const aBoundsSize = new Float32Array([
    boundsSize.x,
    boundsSize.y,
    boundsSize.x,
    boundsSize.y,
    boundsSize.x,
    boundsSize.y,
    boundsSize.x,
    boundsSize.y,
  ]);
  const aBandLoc = new Float32Array([
    bandLocX,
    bandLocY,
    bandLocX,
    bandLocY,
    bandLocX,
    bandLocY,
    bandLocX,
    bandLocY,
  ]);
  geometry.setAttribute('aBoundsMin', new BufferAttribute(aBoundsMin, 2));
  geometry.setAttribute('aBoundsSize', new BufferAttribute(aBoundsSize, 2));
  geometry.setAttribute('aBandLoc', new BufferAttribute(aBandLoc, 2));

  return geometry;
}
