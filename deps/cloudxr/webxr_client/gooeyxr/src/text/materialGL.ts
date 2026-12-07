/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { ShaderMaterial, GLSL3, Vector2, type DataTexture, type Color } from 'three';

import type { AtlasGlyphLocation } from './GlyphAtlas.js';

// A hand-authored GLSL ES 3.00 port of materialNode.ts's TSL graph, for the classic
// WebGLRenderer (which has no Node Material pipeline at all — see main.ts/README for why both
// exist). Keep the two files' algorithms in lockstep: any fix to the coverage math in one needs
// the same fix in the other, since they must render pixel-identical glyphs.
//
// Every material below sets `depthWrite: false` alongside `transparent: true` — three.js's own
// default is `depthWrite: true` even for a transparent material, which is wrong here: a glyph's
// quad is nudged in front of its own Container's background fill (`Container.ts`'s
// `CHILD_Z_STEP`), so without this, a fragment whose real coverage is legitimately 0 (the empty
// background of a glyph, an antialiased edge, a blank dynamic cell) still WRITES a depth value
// there — closer than the background fill behind it — causing that background fill to fail the
// depth test and never draw at all, at exactly that pixel. In a passthrough WebXR session this
// showed up as a translucent "ghost" rectangle matching a glyph's own quad shape, revealing
// passthrough straight through where the panel's own background should have been (reproduced
// on-device on a Pico headset). `depthWrite: false` addresses this at the source, for every text
// path (unbatched, batched, and dynamic) at once.
const VERTEX_SHADER = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

// Shared by both fragment shaders (unbatched and batched, see createBatchedTextMaterialGL) so the
// dense coverage math exists as exactly one copy, mirroring materialNode.ts's evalCoverage()
// factoring — this is the same Slug-technique algorithm ported to a plain function taking band
// location/bounds as parameters rather than reading uniforms/varyings directly, so both callers
// can supply them from wherever they actually come from (uniforms here, batch varyings there).
const COVERAGE_HELPERS_GLSL = /* glsl */ `
  #define MAX_CURVES_PER_BAND 40
  #define NUM_BANDS 16
  #define LOG_TEXTURE_WIDTH 12
  #define TEXTURE_WIDTH_MASK 4095

  // Converts a linear texel offset (which may run off the end of a row) into wrapped 2D texture
  // coordinates. Mirrors materialNode.ts's wrapTexCoord() exactly; keep both in sync.
  ivec2 wrapTexCoord(int baseX, int baseY, int offset) {
    int linearX = baseX + offset;
    // Overflow into the next row is a carry into Y, not a clamp — band/curve data is packed as one
    // long linear run that wraps at TEXTURE_WIDTH, so a >> here is the row-carry itself.
    int wrappedY = baseY + (linearX >> LOG_TEXTURE_WIDTH);
    int wrappedX = linearX & TEXTURE_WIDTH_MASK;
    return ivec2(wrappedX, wrappedY);
  }

  // Encodes which of a quadratic's two roots (if any) are eligible, from the sign pattern of its
  // three Y-coordinates, via a 16-entry lookup table (0x2e74) baked in as a bitmask. Mirrors
  // materialNode.ts's calcRootCode(); keep both in sync.
  uint calcRootCode(float y1, float y2, float y3) {
    uint s1 = uint(y1 < 0.0);
    uint s2 = uint(y2 < 0.0);
    uint s3 = uint(y3 < 0.0);
    // Packs the three signs into a 3-bit index (0-7) selecting one nibble of the lookup table.
    uint shift = (s1 | (s2 << 1u)) | (s3 << 2u);
    // 0x2e74's two bytes double as the root-1 (bit 0) and root-2 (bit 8) eligibility masks for
    // every sign pattern at once, avoiding an 8-way branch.
    return (uint(0x2e74) >> shift) & uint(0x0101);
  }

  // Solves for where a quadratic Bezier crosses a horizontal ray, returning both root
  // X-coordinates. Mirrors materialNode.ts's solveHorizPoly(); keep both in sync.
  vec2 solveHorizPoly(float p0x, float p0y, float p1x, float p1y, float p2x, float p2y) {
    float a = p0y - p1y * 2.0 + p2y;
    float b = p0y - p1y;
    float c = p0y;
    float ax = p0x - p1x * 2.0 + p2x;
    float bx = p0x - p1x;
    // Clamped to 0 so a tiny negative discriminant from floating-point error (a curve tangent to
    // the ray) doesn't sqrt() a negative number and propagate NaN through the whole pixel.
    float disc = max(b * b - a * c, 0.0);
    float d = sqrt(disc);
    // Near-degenerate (a ~ 0) quadratic is effectively linear; the quadratic formula's a-in-the-
    // denominator form blows up there, so fall back to the linear solve instead.
    bool nearLinear = abs(a) < (1.0 / 65536.0);
    float t1 = nearLinear ? (c / (b * 2.0)) : ((b - d) / a);
    float t2 = nearLinear ? (c / (b * 2.0)) : ((b + d) / a);
    float x1 = (ax * t1 - bx * 2.0) * t1 + p0x;
    float x2 = (ax * t2 - bx * 2.0) * t2 + p0x;
    return vec2(x1, x2);
  }

  // Solves for where a quadratic Bezier crosses a vertical ray, returning both root
  // Y-coordinates. Mirrors materialNode.ts's solveVertPoly(); keep both in sync.
  vec2 solveVertPoly(float p0x, float p0y, float p1x, float p1y, float p2x, float p2y) {
    float a = p0x - p1x * 2.0 + p2x;
    float b = p0x - p1x;
    float c = p0x;
    float ay = p0y - p1y * 2.0 + p2y;
    float by = p0y - p1y;
    // Same negative-discriminant guard as solveHorizPoly, for the same reason.
    float disc = max(b * b - a * c, 0.0);
    float d = sqrt(disc);
    // Same near-linear fallback as solveHorizPoly, axis-swapped.
    bool nearLinear = abs(a) < (1.0 / 65536.0);
    float t1 = nearLinear ? (c / (b * 2.0)) : ((b - d) / a);
    float t2 = nearLinear ? (c / (b * 2.0)) : ((b + d) / a);
    float y1 = (ay * t1 - by * 2.0) * t1 + p0y;
    float y2 = (ay * t2 - by * 2.0) * t2 + p0y;
    return vec2(y1, y2);
  }

  // Combines the horizontal- and vertical-pass coverage estimates, weighting each by how
  // confidently it was measured (near-perpendicular-to-ray crossings are more reliable). Mirrors
  // materialNode.ts's calcCoverage(); keep both in sync.
  float calcCoverage(float xcov, float xwgt, float ycov, float ywgt) {
    float epsilon = 1.0 / 65536.0;
    float weighted = abs(xcov * xwgt + ycov * ywgt) / max(xwgt + ywgt, epsilon);
    // If both passes had ~zero confidence weight (rare, near-tangent case), fall back to whichever
    // raw coverage magnitude is smaller, rather than dividing by the near-zero epsilon alone.
    float fallback = min(abs(xcov), abs(ycov));
    return clamp(max(weighted, fallback), 0.0, 1.0);
  }

  // Evaluates coverage via dual-ray (horizontal + vertical) winding-number accumulation over the
  // glyph's quadratic outline, restricted per-pixel to the curves in that pixel's band, with an
  // early exit once a band's sorted curve list falls outside the pixel. Mirrors materialNode.ts's
  // evalCoverage(); keep both in sync. Takes the already-resolved em-space renderCoord (not uv)
  // plus band location/bounds as plain params, so each caller can map its own quad's UV space to
  // em-space its own way: the unbatched/batched paths' quads are sized to match a glyph's own
  // bounds exactly (uv * boundsSize + boundsMin is correct there), but DYNAMIC_FRAGMENT_SHADER's
  // quads are a fixed worst-case size shared by every cell — mapping its uv the same way would
  // stretch/squash each glyph's shape to fill a quad sized for a DIFFERENT glyph entirely.
  float evalCoverage(vec2 renderCoord, sampler2D curveTexture, sampler2D bandTexture, int bandLocX, int bandLocY, vec2 boundsMin, vec2 boundsSize) {
    // fwidth() gives the screen-space derivative magnitude, i.e. how many em-units one pixel
    // spans; inverted below to convert em-space distances into pixel units for antialiasing.
    vec2 emsPerPixel = fwidth(renderCoord);
    float pixelsPerEmX = 1.0 / max(emsPerPixel.x, 1.0 / 65536.0);
    float pixelsPerEmY = 1.0 / max(emsPerPixel.y, 1.0 / 65536.0);

    // Which band this pixel falls in per axis, clamped so a pixel exactly on (or just past, from
    // float rounding) the glyph's edge still indexes a valid band rather than reading out of range.
    float bandIdxXf = clamp((renderCoord.x - boundsMin.x) / boundsSize.x * float(NUM_BANDS), 0.0, float(NUM_BANDS - 1));
    float bandIdxYf = clamp((renderCoord.y - boundsMin.y) / boundsSize.y * float(NUM_BANDS), 0.0, float(NUM_BANDS - 1));
    int bandIdxX = int(bandIdxXf);
    int bandIdxY = int(bandIdxYf);

    float xcov = 0.0;
    float xwgt = 0.0;
    float ycov = 0.0;
    float ywgt = 0.0;

    // --- Horizontal-ray pass: band header lives at bandLoc + bandIdxY.
    ivec2 hBandCoord = wrapTexCoord(bandLocX, bandLocY, bandIdxY);
    vec4 hBandHeader = texelFetch(bandTexture, hBandCoord, 0);
    int hCurveCount = int(hBandHeader.x);
    int hCurveListOffset = int(hBandHeader.y);

    // MAX_CURVES_PER_BAND caps the loop (GLSL requires a compile-time-bounded loop); the real
    // per-band count (hCurveCount) is checked below and breaks early well before the cap in practice.
    for (int i = 0; i < MAX_CURVES_PER_BAND; i++) {
      // Past this band's actual curve count: nothing more to accumulate.
      if (i >= hCurveCount) break;
      ivec2 refCoord = wrapTexCoord(bandLocX, bandLocY, hCurveListOffset + i);
      vec4 refData = texelFetch(bandTexture, refCoord, 0);
      int curveTexX = int(refData.x);
      int curveTexY = int(refData.y);
      vec4 texel0 = texelFetch(curveTexture, ivec2(curveTexX, curveTexY), 0);
      vec4 texel1 = texelFetch(curveTexture, ivec2(curveTexX + 1, curveTexY), 0);
      float p0x = texel0.x - renderCoord.x;
      float p0y = texel0.y - renderCoord.y;
      float p1x = texel0.z - renderCoord.x;
      float p1y = texel0.w - renderCoord.y;
      float p2x = texel1.x - renderCoord.x;
      float p2y = texel1.y - renderCoord.y;

      // Curves in this band are sorted descending by max-X (bandBuilder.ts) — once one falls
      // outside the pixel, so do all the rest, so it's safe to stop scanning here.
      float maxX = max(max(p0x, p1x), p2x) * pixelsPerEmX;
      if (maxX < -0.5) break;

      uint rootCode = calcRootCode(p0y, p1y, p2y);
      // A zero root code means neither root of this curve is eligible to cross the ray at all.
      if (rootCode > 0u) {
        vec2 r = solveHorizPoly(p0x, p0y, p1x, p1y, p2x, p2y);
        float rpxX = r.x * pixelsPerEmX;
        float rpxY = r.y * pixelsPerEmX;
        bool hasRoot1 = (rootCode & 1u) > 0u;
        bool hasRoot2 = (rootCode & uint(0x100)) > 0u;
        xcov += hasRoot1 ? clamp(rpxX + 0.5, 0.0, 1.0) : 0.0;
        xcov -= hasRoot2 ? clamp(rpxY + 0.5, 0.0, 1.0) : 0.0;
        float w1 = clamp(1.0 - abs(rpxX) * 2.0, 0.0, 1.0);
        float w2 = clamp(1.0 - abs(rpxY) * 2.0, 0.0, 1.0);
        xwgt = max(xwgt, max(hasRoot1 ? w1 : 0.0, hasRoot2 ? w2 : 0.0));
      }
    }

    // --- Vertical-ray pass: band header lives at bandLoc + NUM_BANDS + bandIdxX.
    ivec2 vBandCoord = wrapTexCoord(bandLocX, bandLocY, NUM_BANDS + bandIdxX);
    vec4 vBandHeader = texelFetch(bandTexture, vBandCoord, 0);
    int vCurveCount = int(vBandHeader.x);
    int vCurveListOffset = int(vBandHeader.y);

    // Same GLSL-loop-bound reasoning as the horizontal pass above.
    for (int i = 0; i < MAX_CURVES_PER_BAND; i++) {
      // Past this band's actual curve count: nothing more to accumulate.
      if (i >= vCurveCount) break;
      ivec2 refCoord = wrapTexCoord(bandLocX, bandLocY, vCurveListOffset + i);
      vec4 refData = texelFetch(bandTexture, refCoord, 0);
      int curveTexX = int(refData.x);
      int curveTexY = int(refData.y);
      vec4 texel0 = texelFetch(curveTexture, ivec2(curveTexX, curveTexY), 0);
      vec4 texel1 = texelFetch(curveTexture, ivec2(curveTexX + 1, curveTexY), 0);
      float p0x = texel0.x - renderCoord.x;
      float p0y = texel0.y - renderCoord.y;
      float p1x = texel0.z - renderCoord.x;
      float p1y = texel0.w - renderCoord.y;
      float p2x = texel1.x - renderCoord.x;
      float p2y = texel1.y - renderCoord.y;

      // Curves in this band are sorted descending by max-Y — same early-exit reasoning as the
      // horizontal pass, axis-swapped.
      float maxY = max(max(p0y, p1y), p2y) * pixelsPerEmY;
      if (maxY < -0.5) break;

      uint rootCode = calcRootCode(p0x, p1x, p2x);
      // A zero root code means neither root of this curve is eligible to cross the ray at all.
      if (rootCode > 0u) {
        vec2 r = solveVertPoly(p0x, p0y, p1x, p1y, p2x, p2y);
        float rpyX = r.x * pixelsPerEmY;
        float rpyY = r.y * pixelsPerEmY;
        bool hasRoot1 = (rootCode & 1u) > 0u;
        bool hasRoot2 = (rootCode & uint(0x100)) > 0u;
        ycov -= hasRoot1 ? clamp(rpyX + 0.5, 0.0, 1.0) : 0.0;
        ycov += hasRoot2 ? clamp(rpyY + 0.5, 0.0, 1.0) : 0.0;
        float w1 = clamp(1.0 - abs(rpyX) * 2.0, 0.0, 1.0);
        float w2 = clamp(1.0 - abs(rpyY) * 2.0, 0.0, 1.0);
        ywgt = max(ywgt, max(hasRoot1 ? w1 : 0.0, hasRoot2 ? w2 : 0.0));
      }
    }

    return calcCoverage(xcov, xwgt, ycov, ywgt);
  }
`;

/**
 * Makes three.js's own final fragment stages usable from these hand-written GLSL 3.00 shaders,
 * which declare their own `out vec4 fragColor` instead of the `gl_FragColor` those chunks write.
 * Put after the `fragColor` declaration.
 */
const FRAGCOLOR_ALIAS_GLSL = `#define gl_FragColor fragColor`;

/**
 * The two stages every built-in three.js material ends with, run on `fragColor` once it holds the
 * final color: tone mapping (a no-op unless the renderer sets one) and the conversion from the
 * linear working space to the renderer's output color space. three.js keeps every `Color` in linear
 * space (`'#55d6be'` is stored as roughly (0.09, 0.67, 0.51)), so without this stage a shader that
 * writes that value straight out shows it too dark on an sRGB canvas (teal came out as
 * (23, 171, 131) instead of (85, 214, 190)). White is unaffected, since 1.0 is 1.0 in both spaces.
 * The WebGPU path gets the same stage automatically from `MeshBasicNodeMaterial`.
 */
const OUTPUT_STAGES_GLSL = `
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
`;

const FRAGMENT_SHADER = /* glsl */ `
  precision highp float;
  precision highp int;
  precision highp sampler2D;

  uniform vec3 uColor;
  uniform int uBandLocX;
  uniform int uBandLocY;
  uniform vec2 uBoundsMin;
  uniform vec2 uBoundsSize;
  uniform sampler2D curveTexture;
  uniform sampler2D bandTexture;

  varying vec2 vUv;
  out vec4 fragColor;
  ${FRAGCOLOR_ALIAS_GLSL}

  ${COVERAGE_HELPERS_GLSL}

  void main() {
    vec2 renderCoord = vUv * uBoundsSize + uBoundsMin;
    float coverage = evalCoverage(renderCoord, curveTexture, bandTexture, uBandLocX, uBandLocY, uBoundsMin, uBoundsSize);
    fragColor = vec4(uColor, coverage);
${OUTPUT_STAGES_GLSL}  }
`;

/**
 * Classic-`WebGLRenderer`-compatible twin of `createTextMaterialNode` (materialNode.ts) — same
 * band-accelerated Slug-technique coverage math, hand-ported to GLSL ES 3.00 instead of TSL,
 * since `WebGLRenderer` has no Node Material pipeline to run TSL graphs on. See material.ts for
 * which of the two this app actually uses.
 */
export function createTextMaterialGL(
  curveTexture: DataTexture,
  bandTexture: DataTexture,
  location: AtlasGlyphLocation,
  color: Color,
  bounds: { xMin: number; yMin: number; xMax: number; yMax: number }
): ShaderMaterial {
  return new ShaderMaterial({
    glslVersion: GLSL3,
    transparent: true,
    depthWrite: false,
    vertexShader: VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADER,
    uniforms: {
      uColor: { value: color },
      uBandLocX: { value: location.bandLocation.x },
      uBandLocY: { value: location.bandLocation.y },
      uBoundsMin: { value: new Vector2(bounds.xMin, bounds.yMin) },
      uBoundsSize: { value: new Vector2(bounds.xMax - bounds.xMin, bounds.yMax - bounds.yMin) },
      curveTexture: { value: curveTexture },
      bandTexture: { value: bandTexture },
    },
  });
}

// `THREE.BatchedMesh` support for the classic `WebGLRenderer` isn't automatic for a custom
// `ShaderMaterial` the way it is for TSL `NodeMaterial`s (see materialNode.ts's
// createBatchedTextMaterialNode doc comment) — `WebGLProgram` only defines `USE_BATCHING`/
// `USE_BATCHING_COLOR` and resolves `#include <batching_pars_vertex>` if the shader source asks
// for it, so the per-instance transform/color plumbing below hand-ports what three's own built-in
// materials get via their batching shader chunks (see
// node_modules/three/src/renderers/shaders/ShaderChunk/batching_{pars_,}vertex.glsl.js).
const BATCHED_VERTEX_SHADER = /* glsl */ `
  #include <batching_pars_vertex>

  attribute vec2 aBoundsMin;
  attribute vec2 aBoundsSize;
  attribute vec2 aBandLoc;

  varying vec2 vUv;
  varying vec2 vBoundsMin;
  varying vec2 vBoundsSize;
  varying vec2 vBandLoc;
  varying vec4 vColor;

  void main() {
    vUv = uv;
    // Constant across this glyph's own 4 vertices (see createGlyphQuadGeometry's doc comment), so
    // ordinary varying interpolation reproduces them exactly in the fragment shader.
    vBoundsMin = aBoundsMin;
    vBoundsSize = aBoundsSize;
    vBandLoc = aBandLoc;

    vec4 mvPosition = vec4(position, 1.0);

    #ifdef USE_BATCHING
      // One indirect lookup shared by both the transform and the color below, rather than two
      // separate getIndirectIndex() texture fetches for the same gl_DrawID.
      float batchIndex = getIndirectIndex(gl_DrawID);
      mvPosition = getBatchingMatrix(batchIndex) * mvPosition;
      #ifdef USE_BATCHING_COLOR
        vColor = getBatchingColor(batchIndex);
      #else
        vColor = vec4(1.0);
      #endif
    #else
      vColor = vec4(1.0);
    #endif

    mvPosition = modelViewMatrix * mvPosition;
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const BATCHED_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;
  precision highp int;
  precision highp sampler2D;

  uniform sampler2D curveTexture;
  uniform sampler2D bandTexture;

  varying vec2 vUv;
  varying vec2 vBoundsMin;
  varying vec2 vBoundsSize;
  varying vec2 vBandLoc;
  varying vec4 vColor;
  out vec4 fragColor;
  ${FRAGCOLOR_ALIAS_GLSL}

  ${COVERAGE_HELPERS_GLSL}

  void main() {
    // vBandLoc arrives as float (BufferAttribute has no int type); round rather than truncate so a
    // value that lands a hair below its true integer from interpolation/float roundoff doesn't
    // truncate down to the wrong texel.
    int bandLocX = int(vBandLoc.x + 0.5);
    int bandLocY = int(vBandLoc.y + 0.5);
    vec2 renderCoord = vUv * vBoundsSize + vBoundsMin;
    float coverage = evalCoverage(renderCoord, curveTexture, bandTexture, bandLocX, bandLocY, vBoundsMin, vBoundsSize);
    fragColor = vec4(vColor.rgb, vColor.a * coverage);
${OUTPUT_STAGES_GLSL}  }
`;

/**
 * Builds ONE shared `ShaderMaterial` for every *static* glyph drawn from a
 * given atlas's textures via `THREE.BatchedMesh` (see `GlyphBatch`) — the
 * classic-`WebGLRenderer` counterpart to `createTextMaterialNode`'s batched
 * TSL twin, `createBatchedTextMaterialNode`. Per-glyph band location and
 * em-space bounds come from `createGlyphQuadGeometry`'s custom per-vertex
 * attributes instead of uniforms, and per-glyph color comes from
 * `BatchedMesh.setColorAt` via the hand-ported batching-color plumbing in
 * `BATCHED_VERTEX_SHADER` above, since a plain `ShaderMaterial` gets none of
 * that automatically the way a TSL `NodeMaterial` does.
 */
export function createBatchedTextMaterialGL(
  curveTexture: DataTexture,
  bandTexture: DataTexture
): ShaderMaterial {
  return new ShaderMaterial({
    glslVersion: GLSL3,
    transparent: true,
    depthWrite: false,
    vertexShader: BATCHED_VERTEX_SHADER,
    fragmentShader: BATCHED_FRAGMENT_SHADER,
    uniforms: {
      curveTexture: { value: curveTexture },
      bandTexture: { value: bandTexture },
    },
  });
}

// Every cell's glyph metadata (bandLoc/boundsMin/boundsSize/isBlank) arrives as plain per-vertex
// attributes baked directly into the geometry by DynamicGlyphRun.setCellChar — not looked up via
// a texture sampled in this vertex shader. An earlier version of this material used a small
// indexed DataTexture, sampled with a dependent texelFetch chain (glyph-index texture ->
// band-location/bounds textures) from the VERTEX stage — the only place in this whole library
// that ever sampled a texture in the vertex shader — which turned out to be unreliable on at
// least one real mobile GPU (confirmed on-device on a Pico headset: a visible background box
// behind every dynamic character, filled or blank). Plain attributes sidestep that entirely and
// match BATCHED_VERTEX_SHADER's own proven architecture, which never samples a texture in the
// vertex stage either — this is also a net performance win, not just a compatibility fix: fewer
// per-vertex GPU ops and no vertex-stage texture bindings at all.
//
// cellSizeEm/uColor are plain per-material uniforms here, not per-cell attributes: DynamicText
// builds one DynamicGlyphRun per `~`/`^` marker block (not one merged run for a whole label), so
// every cell sharing one of these materials already has the same size (same MonospaceCharClass)
// and the same color (DynamicText.setColor(slotIndex, ...) recolors a whole block's material at
// once) — no per-cell variation to carry, so no attribute is needed for either.
const DYNAMIC_VERTEX_SHADER = /* glsl */ `
  attribute vec2 aBandLoc;
  attribute vec2 aBoundsMin;
  attribute vec2 aBoundsSize;
  attribute float aIsBlank;

  varying vec2 vUv;
  varying vec2 vBandLoc;
  varying vec2 vBoundsMin;
  varying vec2 vBoundsSize;
  // 0.0/1.0 rather than a real bool: GLSL varyings must be float-based types.
  varying float vIsBlank;

  void main() {
    vUv = uv;
    // Constant across this cell's own 4 vertices, so ordinary varying interpolation reproduces
    // them exactly in the fragment shader — same reasoning as BATCHED_VERTEX_SHADER.
    vBandLoc = aBandLoc;
    vBoundsMin = aBoundsMin;
    vBoundsSize = aBoundsSize;
    vIsBlank = aIsBlank;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const DYNAMIC_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;
  precision highp int;
  precision highp sampler2D;

  uniform sampler2D curveTexture;
  uniform sampler2D bandTexture;
  uniform vec3 uColor;
  uniform vec2 cellSizeEm;

  varying vec2 vUv;
  varying vec2 vBandLoc;
  varying vec2 vBoundsMin;
  varying vec2 vBoundsSize;
  varying float vIsBlank;
  out vec4 fragColor;
  ${FRAGCOLOR_ALIAS_GLSL}

  ${COVERAGE_HELPERS_GLSL}

  void main() {
    // vBandLoc arrives as float (BufferAttribute has no int type); round rather than truncate —
    // same reasoning as BATCHED_FRAGMENT_SHADER's own vBandLoc handling.
    int bandLocX = int(vBandLoc.x + 0.5);
    int bandLocY = int(vBandLoc.y + 0.5);
    // Map this cell's fixed-size quad onto em-space centered on the CURRENT glyph's own center —
    // not "uv * vBoundsSize + vBoundsMin", which would incorrectly assume the quad's own physical
    // size already matches this specific glyph's bounds (see evalCoverage's own doc comment).
    vec2 glyphCenter = vBoundsMin + vBoundsSize * 0.5;
    vec2 renderCoord = (vUv - 0.5) * cellSizeEm + glyphCenter;
    // A blank (space) cell has no curves to evaluate at all — evalCoverage is the most expensive
    // routine in this shader (a dual-ray, per-band winding-number search, capped at
    // MAX_CURVES_PER_BAND curves with several texture fetches per candidate), so skip it entirely
    // rather than computing it and discarding the result below. vIsBlank is constant across a
    // whole cell's quad, so this branch is fragment-coherent within a cell (never partial-cell) —
    // it only diverges at a blank/non-blank cell boundary, cheap next to evalCoverage itself.
    float coverage = 0.0;
    if (vIsBlank < 0.5) {
      coverage = evalCoverage(renderCoord, curveTexture, bandTexture, bandLocX, bandLocY, vBoundsMin, vBoundsSize);
    }

    // A cell's own quad is deliberately larger than any one glyph's own em-space bounds — it's
    // sized to the whole MonospaceCharClass's worst case, not this specific glyph — unlike
    // static/batched text, whose quad always matches its glyph's bounds exactly. evalCoverage's
    // band lookup CLAMPS a pixel's band index into range regardless of how far outside those
    // bounds the pixel actually is (it's an acceleration structure keyed to this glyph's own
    // bounds, not a "how far away" test), so a pixel deep in a cell's own empty margin can still
    // pick up nonzero coverage from whichever edge band it clamps into — confirmed on-device as a
    // visible background box behind every dynamic character, not just blank ones. This explicit
    // bounds clip (a small margin past the glyph's own bounds, not a bare edge test, so its real
    // antialiased edge is untouched) forces coverage to exactly 0 anywhere truly outside the
    // glyph, independent of whatever nonzero value the band math above produced there.
    vec2 margin = max(vBoundsSize, vec2(1e-4)) * 0.1;
    vec2 lo = vBoundsMin - margin;
    vec2 hi = vBoundsMin + vBoundsSize + margin;
    vec2 inside = step(lo, renderCoord) * step(renderCoord, hi);
    float insideMask = inside.x * inside.y;

    fragColor = vec4(uColor, coverage * insideMask);
${OUTPUT_STAGES_GLSL}  }
`;

/**
 * Builds ONE shared `ShaderMaterial` for a whole `DynamicText` label's merged
 * monospace cell grid — the classic-`WebGLRenderer` counterpart to
 * `createDynamicGlyphMaterialNode`. Per-cell glyph metadata comes from the
 * geometry's own `aBandLoc`/`aBoundsMin`/`aBoundsSize`/`aIsBlank` attributes
 * (see `DynamicGlyphRun.setCellChar`), not from any uniform here.
 * `cellSizeEm` and `color` are plain uniforms (not per-cell attributes) —
 * every cell sharing this material belongs to the same marker block, so both
 * are genuinely uniform across it; see `DYNAMIC_VERTEX_SHADER`'s own comment.
 */
export function createDynamicGlyphMaterialGL(
  curveTexture: DataTexture,
  bandTexture: DataTexture,
  cellSizeEm: { x: number; y: number },
  color: Color
): ShaderMaterial {
  return new ShaderMaterial({
    glslVersion: GLSL3,
    transparent: true,
    depthWrite: false,
    vertexShader: DYNAMIC_VERTEX_SHADER,
    fragmentShader: DYNAMIC_FRAGMENT_SHADER,
    uniforms: {
      curveTexture: { value: curveTexture },
      bandTexture: { value: bandTexture },
      cellSizeEm: { value: new Vector2(cellSizeEm.x, cellSizeEm.y) },
      uColor: { value: color },
    },
  });
}
