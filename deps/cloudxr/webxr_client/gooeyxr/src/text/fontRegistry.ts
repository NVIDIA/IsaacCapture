/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { FontWeight } from '../types.js';

import { parseFont, type ParsedFont } from './font.js';
import { getSharedAtlas } from './GlyphAtlas.js';

/** The library's own bundled default font, shipped in `fontAssets/` for consumers who don't supply their own. */
const DEFAULT_FONT_URL = new URL('./fontAssets/Inter-Regular.ttf', import.meta.url);
/** The bundled heavier faces, loaded alongside the bundled Regular so `fontWeight` 500 and 700 work with no extra setup. */
const DEFAULT_WEIGHT_URLS: Readonly<Record<Exclude<FontWeight, 400>, URL>> = {
  500: new URL('./fontAssets/Inter-Medium.ttf', import.meta.url),
  700: new URL('./fontAssets/Inter-Bold.ttf', import.meta.url),
};

/**
 * Every printable ASCII character except space (space has no ink, so the
 * atlas never packs it — see `GlyphText`'s own filtering). Covers virtually
 * everything a UI built from literal string labels ever needs. Also the
 * canonical, fixed-order character set `DynamicGlyphRun`'s glyph-index table
 * (`glyphIndexTable.ts`) is built from — a `DynamicText` slot's content is
 * restricted to exactly these characters (plus space), matching this
 * module's own "no glyph outside the prewarm set" contract.
 */
export const PRINTABLE_ASCII = Array.from({ length: 0x7e - 0x21 + 1 }, (_, i) =>
  String.fromCharCode(0x21 + i)
);

/** The loaded faces by weight; 400 is always present once `loadFont` has resolved. */
const faces = new Map<FontWeight, ParsedFont>();

/** Fetches, parses and prewarms one face into its own atlas (every face has an independent atlas). */
async function loadFace(url: string | URL): Promise<ParsedFont> {
  const buffer = await fetch(url).then(response => response.arrayBuffer());
  const font = parseFont(buffer);
  getSharedAtlas(font).ensurePackedBatch(
    PRINTABLE_ASCII.map(char => ({ char, data: font.getGlyph(char) }))
  );
  return font;
}

/**
 * Fetches and parses the fonts used by every `Text`/`DynamicText`/`Button`
 * label in the library: a regular (400) face and, optionally, medium (500) and
 * bold (700) faces for `fontWeight`. Must be awaited once, before constructing
 * any node that renders text. With `url` omitted it loads the bundled `Inter`
 * Regular, Medium and Bold (about 1.1 MB of font files in total); each face has
 * its own glyph atlas. A client that only needs regular text can pass its own
 * `url`, or call `loadFont(undefined, {})` for the bundled Regular alone.
 *
 * Also prewarms each face's glyph atlas with every printable ASCII character
 * in one batch (one repack total) before resolving. Without this, a typical
 * screen's own first render pays for one atlas repack per distinct new
 * glyph it introduces — and each repack forces every `Text`/`Button`/etc.
 * already constructed so far to fully rebuild its own character meshes
 * (see `GlyphAtlas`'s `onRepack` doc comment), so a screen with, say, 30
 * distinct characters across its labels could otherwise cost 30 repacks and
 * a cascading rebuild storm during its own construction. Prewarming the
 * common case up front means real screens built from ordinary ASCII labels
 * trigger zero further repacks after `loadFont` resolves.
 *
 * @param url - The `.ttf`/`.otf` font file to load as weight 400. Defaults to the bundled Inter Regular.
 * @param weights - Optional faces for `fontWeight` 500 and/or 700. With the default `url` the bundled
 *   Inter Medium and Bold are loaded for you; with a custom `url`, a weight you don't supply falls back
 *   to that custom font, so existing custom-font callers render exactly as before.
 * @returns A promise that resolves once every face is parsed and its atlas is prewarmed.
 *
 * @example
 * ```ts
 * await loadFont(); // the bundled Inter Regular, Medium and Bold
 * await loadFont('/fonts/MyFont.ttf'); // or your own (all weights use it)
 * await loadFont('/fonts/My.ttf', { 700: '/fonts/My-Bold.ttf' });
 * ```
 *
 * @category Entry points
 */
export async function loadFont(
  url?: string | URL,
  weights?: Partial<Record<Exclude<FontWeight, 400>, string | URL>>
): Promise<void> {
  // The bundled heavier faces only accompany the bundled Regular; a custom font is never mixed with Inter.
  const extra = weights ?? (url === undefined ? DEFAULT_WEIGHT_URLS : {});
  const [regular, medium, bold] = await Promise.all([
    loadFace(url ?? DEFAULT_FONT_URL),
    extra[500] ? loadFace(extra[500]) : undefined,
    extra[700] ? loadFace(extra[700]) : undefined,
  ]);
  faces.clear();
  faces.set(400, regular);
  if (medium) faces.set(500, medium);
  if (bold) faces.set(700, bold);
}

/**
 * The face loaded by `loadFont` for `weight`, falling back to the 400 face when that weight wasn't supplied.
 * @param weight - 400, 500 or 700. Defaults to 400.
 * @throws if `loadFont` hasn't resolved yet, or `weight` is not 400, 500 or 700.
 */
export function getFont(weight: FontWeight = 400): ParsedFont {
  // Reject anything outside the supported set so a typo can't silently render regular text.
  if (weight !== 400 && weight !== 500 && weight !== 700) {
    throw new Error(`gooeyxr: fontWeight must be 400, 500 or 700, got ${String(weight)}.`);
  }
  const regular = faces.get(400);
  if (!regular) {
    throw new Error(
      'gooeyxr: loadFont() must be called and awaited before creating a text-rendering node.'
    );
  }
  return faces.get(weight) ?? regular;
}

/**
 * Test-only: injects already-parsed fonts directly, bypassing `loadFont`'s
 * network fetch. Not part of the public package surface (not re-exported
 * from `src/text/index.ts` or `src/index.ts`) — only reachable by tests
 * that import this module directly.
 */
export function setFontForTests(
  font: ParsedFont,
  heavier: Partial<Record<Exclude<FontWeight, 400>, ParsedFont>> = {}
): void {
  faces.clear();
  faces.set(400, font);
  if (heavier[500]) faces.set(500, heavier[500]);
  if (heavier[700]) faces.set(700, heavier[700]);
}
