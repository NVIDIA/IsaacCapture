/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  BufferGeometry,
  Color,
  Float32BufferAttribute,
  Shape,
  ShapeGeometry,
  Uint16BufferAttribute,
} from 'three';

/**
 * Segments used to tessellate each 90° corner arc. Enough to look smooth at
 * the radii this library actually uses (small, fixed UI values — tens of
 * pixels, not large sweeping curves), without meaningfully inflating vertex
 * count: a whole rounded rectangle tops out at `4 * CORNER_SEGMENTS` corner
 * vertices, built once at construction and never retessellated.
 */
const CORNER_SEGMENTS = 8;

/**
 * A flat, origin-centered rounded-rectangle outline, as a `THREE.Shape`.
 * `radius` is clamped to half the shorter side, so an oversized radius
 * degrades gracefully into a "stadium"/capsule shape instead of producing
 * self-intersecting geometry.
 */
export function createRoundedRectShape(width: number, height: number, radius: number): Shape {
  const halfW = width / 2;
  const halfH = height / 2;
  // Clamp so an oversized/negative radius can't push a corner arc's center past the shape's own edge.
  const r = Math.max(0, Math.min(radius, halfW, halfH));

  const shape = new Shape();
  // Traced counter-clockwise (three.js's expected winding for a correctly-filled Shape) starting
  // at the top-left, straight along the top edge, then arcing through each corner in turn.
  shape.moveTo(-halfW + r, -halfH);
  shape.lineTo(halfW - r, -halfH);
  shape.absarc(halfW - r, -halfH + r, r, -Math.PI / 2, 0, false);
  shape.lineTo(halfW, halfH - r);
  shape.absarc(halfW - r, halfH - r, r, 0, Math.PI / 2, false);
  shape.lineTo(-halfW + r, halfH);
  shape.absarc(-halfW + r, halfH - r, r, Math.PI / 2, Math.PI, false);
  shape.lineTo(-halfW, -halfH + r);
  shape.absarc(-halfW + r, -halfH + r, r, Math.PI, (3 * Math.PI) / 2, false);
  return shape;
}

/**
 * A filled rounded rectangle. Static geometry — unlike text (vector glyph
 * outlines, too complex to tessellate cheaply at arbitrary size), a rounded
 * rectangle is cheap and stable to build per instance and hand to
 * `RoundedRectBatch`, which merges many of these into one draw call via
 * `THREE.BatchedMesh` rather than one mesh per `Container`.
 */
export function createRoundedRectGeometry(
  width: number,
  height: number,
  radius: number
): BufferGeometry {
  return new ShapeGeometry(createRoundedRectShape(width, height, radius), CORNER_SEGMENTS);
}

/**
 * A flat, origin-centered rounded-rectangle picture-frame outline (a ring),
 * as a `THREE.Shape` with one hole: the outer boundary at `radius`, and an
 * inner hole inset by `borderWidth` on every side, whose own corner radius
 * shrinks by the same amount (clamped to 0, so a radius smaller than
 * `borderWidth` degrades to a square inner corner rather than going
 * negative) — keeps the hole concentric with the outer edge at every corner.
 * `ShapeGeometry` figures out the correct winding for the hole itself
 * (reversing it if needed, per `ShapeUtils.isClockWise`), so this can just
 * reuse `createRoundedRectShape` unchanged for both the outer boundary and
 * the hole.
 */
export function createRoundedRectFrameShape(
  width: number,
  height: number,
  radius: number,
  borderWidth: number
): Shape {
  const outer = createRoundedRectShape(width, height, radius);
  const inner = createRoundedRectShape(
    Math.max(0, width - borderWidth * 2),
    Math.max(0, height - borderWidth * 2),
    Math.max(0, radius - borderWidth)
  );
  outer.holes.push(inner);
  return outer;
}

/**
 * A rounded-rectangle frame/border — used for `Container`'s own drag handle
 * border, so a rounded panel's handle keeps the exact same corner radius as
 * the panel's own fill, as one flat ring mesh rather than 4 separate box
 * strips (see `Container.ts`'s own `HandleBorder` doc comment for the
 * triangle-count reasoning).
 */
export function createRoundedRectFrameGeometry(
  width: number,
  height: number,
  radius: number,
  borderWidth: number
): BufferGeometry {
  return new ShapeGeometry(
    createRoundedRectFrameShape(width, height, radius, borderWidth),
    CORNER_SEGMENTS
  );
}

/**
 * The perimeter of an origin-centered rounded rectangle as a closed loop of points, counter-clockwise
 * seen from +Z. Every loop has the same point count whatever its radius (a zero radius just repeats
 * each corner point), so two loops can be stitched into a strip index for index.
 */
function roundedRectPerimeter(width: number, height: number, radius: number): number[] {
  const halfW = width / 2;
  const halfH = height / 2;
  // Clamp so a loop inset past the shape's own size collapses to a point rather than inverting.
  const r = Math.max(0, Math.min(radius, halfW, halfH));
  const corners = [
    [halfW - r, -halfH + r, -Math.PI / 2],
    [halfW - r, halfH - r, 0],
    [-halfW + r, halfH - r, Math.PI / 2],
    [-halfW + r, -halfH + r, Math.PI],
  ] as const;
  const points: number[] = [];
  for (const [cx, cy, start] of corners) {
    for (let i = 0; i <= CORNER_SEGMENTS; i++) {
      const angle = start + ((Math.PI / 2) * i) / CORNER_SEGMENTS;
      points.push(cx + r * Math.cos(angle), cy + r * Math.sin(angle));
    }
  }
  return points;
}

/**
 * A rounded-rectangle ring whose color varies across its thickness, as one flat triangle strip with
 * a vertex color. `stops` are positions across the band, from `0` at the outer edge to `1` at the
 * inner edge; each gets its own loop of vertices, so the GPU interpolates the color between
 * loops, around the corners too, with no texture and no shader work. Inner loops shrink their
 * radius by the inset, so every loop stays concentric with the outer edge. Use
 * `setGradedFrameColors` to choose (and later change) the color of each stop.
 *
 * @param width - Outer width.
 * @param height - Outer height.
 * @param radius - Outer corner radius.
 * @param band - The ring's thickness.
 * @param stops - Ascending positions across the band, each in `[0, 1]`, at least two.
 * @param colors - The color at each stop.
 */
export function createGradedFrameGeometry(
  width: number,
  height: number,
  radius: number,
  band: number,
  stops: readonly number[],
  colors: readonly Color[]
): BufferGeometry {
  const positions: number[] = [];
  let loopSize = 0;
  for (const stop of stops) {
    const inset = band * stop;
    const loop = roundedRectPerimeter(
      Math.max(0, width - inset * 2),
      Math.max(0, height - inset * 2),
      Math.max(0, radius - inset)
    );
    loopSize = loop.length / 2;
    for (let i = 0; i < loop.length; i += 2) positions.push(loop[i]!, loop[i + 1]!, 0);
  }

  // Each pair of neighbouring loops is a strip of quads, wound counter-clockwise toward +Z.
  const indices: number[] = [];
  for (let loopIndex = 0; loopIndex + 1 < stops.length; loopIndex++) {
    const outerBase = loopIndex * loopSize;
    const innerBase = outerBase + loopSize;
    for (let i = 0; i < loopSize; i++) {
      const next = (i + 1) % loopSize;
      indices.push(outerBase + i, outerBase + next, innerBase + i);
      indices.push(outerBase + next, innerBase + next, innerBase + i);
    }
  }

  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new Float32BufferAttribute(new Array(positions.length), 3));
  geometry.setIndex(new Uint16BufferAttribute(indices, 1));
  setGradedFrameColors(geometry, colors);
  return geometry;
}

/**
 * Rewrites the per-stop colors of a `createGradedFrameGeometry` ring in place (a few hundred
 * floats, uploaded once), so a hover change recolors it without rebuilding the geometry.
 *
 * @param geometry - A geometry from `createGradedFrameGeometry`.
 * @param colors - The color at each stop, in the order the stops were given.
 */
export function setGradedFrameColors(geometry: BufferGeometry, colors: readonly Color[]): void {
  const attribute = geometry.getAttribute('color') as Float32BufferAttribute;
  const loopSize = attribute.count / colors.length;
  // Every vertex of a loop shares that stop's color; the GPU blends between loops.
  colors.forEach((color, loop) => {
    for (let i = 0; i < loopSize; i++)
      attribute.setXYZ(loop * loopSize + i, color.r, color.g, color.b);
  });
  attribute.needsUpdate = true;
}
