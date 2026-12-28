/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { DataTexture, FloatType, NearestFilter, RGBAFormat } from 'three';

import { buildBands, type GlyphBands } from './bandBuilder.js';
import type { GlyphData } from './font.js';

/** Must stay in sync with the shader's row-wrap assumption (see `material.ts`'s `LOG_TEXTURE_WIDTH`). */
const TEXTURE_WIDTH = 4096;

/** Where one glyph's data lives in the atlas's two textures. */
export interface AtlasGlyphLocation {
  bands: GlyphBands;
  curveLocation: { x: number; y: number };
  bandLocation: { x: number; y: number };
}

/** Smallest power of two `>= n`. */
function nextPow2(n: number): number {
  // Non-positive input has no meaningful power-of-two size; 1 is the smallest valid texture dimension.
  if (n <= 0) return 1;
  let p = 1;
  while (p < n) p *= 2;
  return p;
}

/**
 * A shared, growable glyph atlas: packs curve and band-acceleration data for
 * every glyph requested so far into two `DataTexture`s (`Float32`, not
 * half-float — half-float's precision at typical glyph-coordinate
 * magnitudes is too coarse to preserve the anti-degenerate bowing applied in
 * `font.ts`, which silently reintroduces scanline dropout). A glyph packed
 * once is free for every other string that reuses it; the atlas only grows
 * (a full repack of every glyph packed so far) when a genuinely new glyph is
 * requested, never per frame.
 */
export class GlyphAtlas {
  private glyphs = new Map<string, GlyphData>();
  private repackCount = 0;
  private locations = new Map<string, AtlasGlyphLocation>();
  private repackListeners = new Set<() => void>();
  curveTexture: DataTexture;
  bandTexture: DataTexture;

  /** Starts with placeholder 1x1 textures so the atlas is immediately usable before any glyph is packed. */
  constructor() {
    this.curveTexture = new DataTexture(new Float32Array(4), 1, 1, RGBAFormat, FloatType);
    this.bandTexture = new DataTexture(new Float32Array(2), 1, 1, RGBAFormat, FloatType);
    this.configureTexture(this.curveTexture);
    this.configureTexture(this.bandTexture);
  }

  /** Applies the sampling settings every atlas texture needs: nearest filtering (the data is discrete texel lookups, not an image to smooth) and no mipmaps (never sampled at a mip level). */
  private configureTexture(tex: DataTexture) {
    tex.magFilter = NearestFilter;
    tex.minFilter = NearestFilter;
    tex.generateMipmaps = false;
  }

  /** Whether `char` has already been packed — callers use this to pack every glyph a string needs before reading any locations (see `GlyphText`). */
  has(char: string): boolean {
    return this.locations.has(char);
  }

  /** Packs `char` into the atlas (triggering a repack) if it isn't already present. For packing more than one glyph at once, prefer `ensurePackedBatch` — it triggers at most one repack total instead of one per glyph. */
  ensurePacked(char: string, data: GlyphData): void {
    this.ensurePackedBatch([{ char, data }]);
  }

  /**
   * Packs every not-yet-present glyph in `entries`, triggering at most ONE
   * repack for the whole batch — not one repack per glyph. This is the
   * difference between, say, a 15-character title label costing one repack
   * (and one rebuild cascade for every other already-constructed `GlyphText`,
   * per `onRepack`'s own doc comment) versus fifteen: every `GlyphText`
   * that loops `ensurePacked` per character (see `GlyphText.rebuild`) — and
   * `loadFont`'s own upfront ASCII prewarm — call this instead for exactly
   * that reason. A no-op (no repack at all) if every glyph in `entries` was
   * already packed.
   */
  ensurePackedBatch(entries: Iterable<{ char: string; data: GlyphData }>): void {
    let addedAny = false;
    for (const { char, data } of entries) {
      // Already-packed glyphs are skipped so re-requesting a known character never forces a repack.
      if (this.locations.has(char)) continue;
      this.glyphs.set(char, data);
      addedAny = true;
    }
    // Only repack if the batch actually introduced something new — an all-cached batch is a no-op.
    if (addedAny) this.repack();
  }

  /**
   * Registers a callback to run every time this atlas repacks — a repack
   * replaces `curveTexture`/`bandTexture` with new objects, so anything
   * that already built a material against the old ones (any `GlyphText`
   * constructed before this repack, for any string, not just the one that
   * triggered it) would otherwise keep pointing at disposed textures.
   * Returns an unsubscribe function.
   */
  onRepack(listener: () => void): () => void {
    this.repackListeners.add(listener);
    return () => this.repackListeners.delete(listener);
  }

  /** This glyph's packed location. `ensurePacked` must have been called for `char` first. */
  getLocation(char: string): AtlasGlyphLocation {
    const location = this.locations.get(char);
    if (!location) {
      throw new Error(
        `GlyphAtlas: "${char}" was read before being packed — call ensurePacked() first.`
      );
    }
    return location;
  }

  private repack() {
    this.repackCount++;
    if (this.repackCount > 1) {
      // A repack past the very first one means some character outside the printable-ASCII set
      // loadFont() prewarms (see fontRegistry.ts) was requested — each one disposes and
      // recreates both DataTextures AND forces every already-constructed GlyphText to rebuild
      // every one of its own character meshes (see this class's own onRepack doc comment). That
      // should never happen during ordinary interaction with an app built from plain ASCII
      // labels, so this is loud on purpose rather than a quiet log line.
      console.warn(
        `GlyphAtlas PERFORMANCE WARNING: repacking for the ${this.repackCount}${this.repackCount === 2 ? 'nd' : this.repackCount === 3 ? 'rd' : 'th'} time — this should only ever happen once, at loadFont()'s own ASCII prewarm. ` +
          `Newly-packed glyph(s): ${[...this.glyphs.keys()].join(' ')}. ` +
          `A repack disposes and recreates both atlas DataTextures and forces EVERY already-constructed GlyphText in the scene (not just the one that introduced this glyph) to rebuild every one of its own character meshes. If this fires during normal interaction (e.g. a DynamicText.set() call), a character outside the prewarmed set reached the screen — widen the prewarm set in fontRegistry.ts rather than letting this recur.`
      );
    }
    // Band structures are cheap to rebuild for every accumulated glyph; this only runs on a new-glyph miss.
    const bandsByChar = new Map<string, GlyphBands>();
    for (const [char, data] of this.glyphs) {
      bandsByChar.set(char, buildBands(data.curves, data.bounds));
    }

    // Pass 1: total texel budget. Endpoint-sharing (below) needs one extra texel per curve in the worst case.
    let totalCurveTexels = 0;
    let totalBandTexels = 0;
    for (const [char, data] of this.glyphs) {
      totalCurveTexels += data.curves.length * 2 + 1;
      const bands = bandsByChar.get(char)!;
      let bandTexels = bands.hBands.length + bands.vBands.length;
      for (const b of bands.hBands) bandTexels += b.curveIndices.length;
      for (const b of bands.vBands) bandTexels += b.curveIndices.length;
      totalBandTexels += bandTexels;
    }

    // Round texture height up to a power of two: some WebGL/WebGPU texture paths assume it.
    const curveHeight = nextPow2(Math.max(1, Math.ceil(totalCurveTexels / TEXTURE_WIDTH)));
    const bandHeight = nextPow2(Math.max(1, Math.ceil(totalBandTexels / TEXTURE_WIDTH)));
    const curveData = new Float32Array(TEXTURE_WIDTH * curveHeight * 4);
    const bandData = new Float32Array(TEXTURE_WIDTH * bandHeight * 4); // RGBA-shaped buffer; only R/G are used

    let curveOffset = 0;
    let bandOffset = 0;
    this.locations.clear();

    for (const [char, data] of this.glyphs) {
      const curveLocation = {
        x: curveOffset % TEXTURE_WIDTH,
        y: Math.floor(curveOffset / TEXTURE_WIDTH),
      };
      const bandLocation = {
        x: bandOffset % TEXTURE_WIDTH,
        y: Math.floor(bandOffset / TEXTURE_WIDTH),
      };
      const bands = bandsByChar.get(char)!;

      // Pack curves with endpoint sharing: consecutive curves within one
      // contour share a texel (curve N's p2 is curve N+1's p0), halving the
      // texel cost per curve. Sharing must not cross a contour boundary
      // (font.ts's contourStarts) — e.g. borrowing `o`'s inner counter-hole's
      // first point as if it continued the outer ring would corrupt both.
      const curveTexelMap: number[] = new Array(data.curves.length);
      const starts = data.contourStarts;
      for (let c = 0; c < starts.length; c++) {
        const contourStart = starts[c]!;
        const contourEnd = c + 1 < starts.length ? starts[c + 1]! : data.curves.length;
        for (let ci = contourStart; ci < contourEnd; ci++) {
          const curve = data.curves[ci]!;
          if (curveOffset % TEXTURE_WIDTH === TEXTURE_WIDTH - 1) curveOffset++; // never let a curve's texel pair straddle a row boundary
          curveTexelMap[ci] = curveOffset;
          const idx = curveOffset * 4;
          curveData[idx] = curve.p0x;
          curveData[idx + 1] = curve.p0y;
          curveData[idx + 2] = curve.p1x;
          curveData[idx + 3] = curve.p1y;
          curveOffset++;
        }
        const lastCurve = data.curves[contourEnd - 1];
        // Write the contour's final endpoint (p2) as its own texel so the next contour
        // (or the shader reading past the last curve) doesn't need to re-derive it.
        if (lastCurve) {
          const idx = curveOffset * 4;
          curveData[idx] = lastCurve.p2x;
          curveData[idx + 1] = lastCurve.p2y;
          curveData[idx + 2] = 0;
          curveData[idx + 3] = 0;
          curveOffset++;
        }
      }

      // Pack band headers (curve count + list offset) followed by each
      // band's curve reference list. Identical bands (a common case for flat
      // glyph regions) share one list rather than duplicating it.
      const glyphBandStart = bandOffset;
      const hHeaderStart = bandOffset;
      bandOffset += bands.hBands.length;
      const vHeaderStart = bandOffset;
      bandOffset += bands.vBands.length;

      const packGroup = (groupBands: GlyphBands['hBands'], headerStart: number) => {
        let prevKey = '';
        let prevOffset = 0;
        for (let b = 0; b < groupBands.length; b++) {
          const band = groupBands[b]!;
          const headerIdx = (headerStart + b) * 4;
          bandData[headerIdx] = band.curveIndices.length;
          const key = band.curveIndices.join(',');
          if (b > 0 && key === prevKey) {
            bandData[headerIdx + 1] = prevOffset;
          } else {
            const listOffset = bandOffset - glyphBandStart;
            bandData[headerIdx + 1] = listOffset;
            prevOffset = listOffset;
            for (const curveIdx of band.curveIndices) {
              const texelOffset = curveTexelMap[curveIdx]!;
              const bidx = bandOffset * 4;
              bandData[bidx] = texelOffset % TEXTURE_WIDTH;
              bandData[bidx + 1] = Math.floor(texelOffset / TEXTURE_WIDTH);
              bandOffset++;
            }
          }
          prevKey = key;
        }
      };
      packGroup(bands.hBands, hHeaderStart);
      packGroup(bands.vBands, vHeaderStart);

      this.locations.set(char, { bands, curveLocation, bandLocation });
    }

    this.curveTexture.dispose();
    this.bandTexture.dispose();
    this.curveTexture = new DataTexture(
      curveData,
      TEXTURE_WIDTH,
      curveHeight,
      RGBAFormat,
      FloatType
    );
    this.bandTexture = new DataTexture(bandData, TEXTURE_WIDTH, bandHeight, RGBAFormat, FloatType);
    this.configureTexture(this.curveTexture);
    this.configureTexture(this.bandTexture);
    this.curveTexture.needsUpdate = true;
    this.bandTexture.needsUpdate = true;

    // Notify every already-constructed GlyphText so it can rebuild against the new textures
    // (the old ones were just disposed above and would otherwise be dangling references).
    for (const listener of this.repackListeners) listener();
  }
}

/** One shared atlas per font, so repeated glyphs across every Text/Button/etc. in the app are free after the first pack. */
const atlasesByFont = new WeakMap<object, GlyphAtlas>();

/** Returns the shared `GlyphAtlas` for a given parsed font, creating it on first use. */
export function getSharedAtlas(fontKey: object): GlyphAtlas {
  let atlas = atlasesByFont.get(fontKey);
  // Lazily create one atlas per font on first request, so an app that never touches a
  // given font never pays for an atlas it doesn't use.
  if (!atlas) {
    atlas = new GlyphAtlas();
    atlasesByFont.set(fontKey, atlas);
  }
  return atlas;
}
