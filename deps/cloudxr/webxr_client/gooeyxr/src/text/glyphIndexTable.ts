/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { ParsedFont } from './font.js';
import { getSharedAtlas } from './GlyphAtlas.js';

const cellMetricsByFontAndSize = new WeakMap<ParsedFont, Map<string, MonospaceCellMetrics>>();

/**
 * One character's render data — its atlas band location plus its own
 * em-space ink bounds, the same six numbers `createTextMaterialNode`/`GL`
 * carry as per-glyph uniforms for static text — looked up directly in JS,
 * to be baked straight into `DynamicGlyphRun`'s own geometry as vertex
 * attributes (see that class's own doc comment for why: an earlier version
 * of this module built a small indexed `DataTexture` instead, sampled via
 * `texelFetch`/`textureLoad` from the VERTEX shader — the only place in
 * this whole library that ever did that — which turned out to be
 * unreliable on at least one real mobile GPU, confirmed on-device on a
 * Pico headset).
 */
export interface GlyphRenderData {
  bandLoc: { x: number; y: number };
  boundsMin: { x: number; y: number };
  boundsSize: { x: number; y: number };
}

/**
 * Looks up `char`'s render data from `font`'s shared atlas. `DynamicText`'s
 * content is restricted to exactly `PRINTABLE_ASCII` plus space — the same
 * set `loadFont()` prewarms into the atlas before any `DynamicText` can
 * exist — matching this library's existing "assume no new glyphs are
 * introduced" contract for dynamic content; `ensurePacked` here is a cheap
 * (no-op once already packed) defensive backstop against that invariant,
 * the same one the earlier texture-table version of this module applied to
 * its own upfront build of the whole `PRINTABLE_ASCII` set.
 */
export function getGlyphRenderData(font: ParsedFont, char: string): GlyphRenderData {
  const atlas = getSharedAtlas(font);
  atlas.ensurePacked(char, font.getGlyph(char));
  const location = atlas.getLocation(char);
  const { xMin, yMin, xMax, yMax } = font.getGlyph(char).bounds;
  return {
    bandLoc: { x: location.bandLocation.x, y: location.bandLocation.y },
    boundsMin: { x: xMin, y: yMin },
    boundsSize: { x: xMax - xMin, y: yMax - yMin },
  };
}

/**
 * Which character set a `~`/`^` template slot is restricted to (see
 * `dynamicTextTemplate.ts`'s own doc comment for the marker syntax) — also
 * the cache/sizing key `getMonospaceCellMetrics` uses, since the two classes
 * need genuinely different cell sizes: cramming every cell to fit the widest
 * *letter* (as a single shared metric across both digits and letters once
 * did) wasted a lot of space for the much narrower, much more common `digit`
 * case, while a metric tuned tight enough for digits alone clipped wide
 * letters (`m`, `M`, `W`) in an `alnum` slot. Splitting the two lets each
 * get its own correctly-sized cell instead of one compromise that's wrong
 * for both.
 */
export type MonospaceCharClass = 'digit' | 'alnum';

const DIGIT_METRIC_CHARS = [...'0123456789'];
const ALNUM_METRIC_CHARS = [...'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'];

/** Fixed monospace cell sizing for every cell of one `MonospaceCharClass`, in one `DynamicGlyphRun` — see `getMonospaceCellMetrics`'s own doc comment. */
export interface MonospaceCellMetrics {
  /** Horizontal spacing between adjacent cells' local origins. */
  advance: number;
  /** Quad width/height, sized to fit the union (max) of every character in this class's own ink bounds — never clips, regardless of which glyph in the class a cell currently displays. */
  quadWidth: number;
  quadHeight: number;
  /** The quad's own local vertical center, in the same em-derived units as `advance` — every cell's quad is offset by this so its ink is centered the same way `computeGlyphPositions` centers a proportional run. */
  quadCenterY: number;
}

/**
 * The fixed cell sizing every `charClass` cell in a `DynamicGlyphRun` uses at
 * `fontSize`, computed once (then cached, keyed by `charClass`) from the
 * *worst case* (max, not average) across that class's own character set — a
 * slot's displayed character can change to anything in its class without
 * ever touching its geometry, so its cell must already be sized for
 * whichever glyph in the class is largest, not whichever currently occupies
 * it. `advance` uses each glyph's real advance width (pen-spacing metric);
 * `quadWidth`/`quadHeight`/`quadCenterY` use each glyph's actual ink bounds
 * (visible-extent metric) — different quantities, since a glyph's ink can
 * extend past (or fall short of) its own advance. Sizing per-class (rather
 * than one shared metric across both) is what makes this safe to do without
 * wasting space: `digit`'s own worst case (`0`-`9`) is naturally much
 * tighter than `alnum`'s (which must also fit `M`/`W`), so digit-only slots
 * — the common case for counters/scores/IDs — get a correspondingly tight
 * pitch instead of paying for letters they'll never display.
 */
export function getMonospaceCellMetrics(
  font: ParsedFont,
  fontSize: number,
  charClass: MonospaceCharClass
): MonospaceCellMetrics {
  let byKey = cellMetricsByFontAndSize.get(font);
  if (!byKey) {
    byKey = new Map();
    cellMetricsByFontAndSize.set(font, byKey);
  }
  const key = `${charClass}:${fontSize}`;
  let metrics = byKey.get(key);
  if (!metrics) {
    const chars = charClass === 'digit' ? DIGIT_METRIC_CHARS : ALNUM_METRIC_CHARS;
    let maxAdvance = 0;
    let minY = Infinity;
    let maxY = -Infinity;
    let maxHalfWidth = 0;
    for (const char of chars) {
      const data = font.getGlyph(char);
      maxAdvance = Math.max(maxAdvance, data.advanceWidth);
      const { xMin, yMin, xMax, yMax } = data.bounds;
      // Half-width from each glyph's own bounds center — every cell in this class shares one fixed
      // advance pitch, so the widest glyph's furthest excursion from its own center is what
      // determines the shared quad width that never clips any glyph in the class.
      const center = (xMin + xMax) / 2;
      maxHalfWidth = Math.max(maxHalfWidth, Math.abs(xMax - center), Math.abs(xMin - center));
      minY = Math.min(minY, yMin);
      maxY = Math.max(maxY, yMax);
    }
    metrics = {
      advance: maxAdvance * fontSize,
      quadWidth: maxHalfWidth * 2 * fontSize,
      quadHeight: (maxY - minY) * fontSize,
      quadCenterY: ((minY + maxY) / 2) * fontSize,
    };
    byKey.set(key, metrics);
  }
  return metrics;
}

/** Whether `char` is a digit (`0`-`9`) — the `digit`-class validity check for a `~` slot's `set()` value. */
export function isDigit(char: string): boolean {
  return char.length === 1 && char >= '0' && char <= '9';
}

/** Whether `char` is alphanumeric (`a`-`z`, `A`-`Z`, `0`-`9`) — the `alnum`-class validity check for a `^` slot's `set()` value. */
export function isAlnum(char: string): boolean {
  if (char.length !== 1) return false;
  return (
    (char >= '0' && char <= '9') || (char >= 'a' && char <= 'z') || (char >= 'A' && char <= 'Z')
  );
}
