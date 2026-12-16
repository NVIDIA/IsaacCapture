/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * GooeyXR's own text-rendering module: vector glyph rendering via the Slug
 * technique (dual-ray winding-number coverage over quadratic Bézier outlines,
 * band-accelerated). The same coverage math exists twice: a TSL node material
 * for `WebGPURenderer` and a hand-ported GLSL twin for the classic
 * `WebGLRenderer`. Not a dependency on `@three-flatland/slug` — this is an
 * independent implementation, informed by that project's design.
 */
export { loadFont, getFont } from './fontRegistry.js';
export { GlyphText, measureText, computeGlyphPositions } from './GlyphText.js';
export { StaticGlyphText } from './StaticGlyphText.js';
export type { ParsedFont, GlyphData, GlyphBounds, QuadCurve } from './font.js';
