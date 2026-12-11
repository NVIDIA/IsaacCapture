/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * GooeyXR's own rendering module: shared `THREE.BatchedMesh` draw-call
 * batching for both static rounded-rect fills (`RoundedRectBatch.ts`) and
 * static glyph quads (`GlyphBatch.ts`) — a standard three.js API, not a
 * custom shader. Text's per-glyph shader inputs (its atlas band location and
 * em-space bounds) travel through custom vertex attributes on each glyph's
 * own geometry instead of uniforms (see `glyphQuadGeometry.ts`'s doc
 * comment), since `BatchedMesh` has no generic per-instance uniform
 * mechanism; a rounded rect's only per-instance input is genuinely
 * geometric, so it doesn't need that. `DynamicText` never uses either batch
 * — see `src/text/GlyphText.ts`'s own doc comment for why its frequent,
 * targeted updates need an unbatched shape instead.
 */
export {
  createRoundedRectShape,
  createRoundedRectGeometry,
  createRoundedRectFrameShape,
  createRoundedRectFrameGeometry,
  createGradedFrameGeometry,
  setGradedFrameColors,
} from './roundedRectGeometry.js';
export {
  RoundedRectBatch,
  getSharedRoundedRectBatch,
  getSharedTranslucentRoundedRectBatch,
  findTreeRoot,
} from './RoundedRectBatch.js';
export type { RoundedRectSlot } from './RoundedRectBatch.js';
export { createGlyphQuadGeometry } from './glyphQuadGeometry.js';
export type { GlyphQuadParams } from './glyphQuadGeometry.js';
export { GlyphBatch, getSharedGlyphBatch } from './GlyphBatch.js';
export type { GlyphSlot } from './GlyphBatch.js';
export { PolygonBatch, getSharedPolygonBatch, MAX_VERTICES_PER_POLYGON } from './PolygonBatch.js';
export type { PolygonSlot } from './PolygonBatch.js';
export { releaseUnusedBatches } from './batchRegistry.js';
export { parseColor } from './parseColor.js';
