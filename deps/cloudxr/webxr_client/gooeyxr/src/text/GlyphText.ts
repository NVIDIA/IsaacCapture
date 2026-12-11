/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Group, Mesh, PlaneGeometry, Color } from 'three';

import { RENDER_ORDER_TEXT } from '../render/renderOrder.js';

import type { ParsedFont } from './font.js';
import { getSharedAtlas } from './GlyphAtlas.js';
import { createTextMaterial } from './material.js';

/** An approximation, not looked up per-font — adequate for UI-sized labels. Exported so `DynamicText`'s own static-run layout (mixing proportional static characters with fixed-pitch dynamic cells) uses the exact same space width, not a second, potentially-drifting copy of this constant. */
export const SPACE_ADVANCE_EM = 0.28;

/** One character's rendered state: `mesh` is `null` for a space (or any glyph with no ink to draw). */
interface CharEntry {
  char: string;
  mesh: Mesh | null;
}

/**
 * A renderable line of text: one quad mesh per non-space character, sharing
 * one growable `GlyphAtlas` per font so repeated glyphs across every
 * `GlyphText` in the app are packed once. Supports any Unicode character the
 * font can resolve a glyph for (iterating a string with `for...of` walks by
 * code point, not UTF-16 code unit) — complex-script shaping (ligatures,
 * combining marks, bidi) is out of scope.
 *
 * Positioned so the group's own origin is the string's visual center (both
 * axes), not the font's baseline — callers place a `GlyphText` the same way
 * regardless of how a particular string's ascenders/descenders happen to lie.
 *
 * `setText` is a genuine paint-only update, not a full rebuild: it diffs the
 * old and new strings by common prefix/suffix and only disposes/creates
 * meshes for the characters that actually changed in between, reusing every
 * other character's existing mesh (geometry and material — including its
 * atlas-packed glyph — untouched) and simply repositioning it. For a numeric
 * readout like "Clicks: 8" -> "Clicks: 9", that's one mesh rebuilt, not nine.
 */
export class GlyphText extends Group {
  private font: ParsedFont;
  private fontSize: number;
  private col: Color;
  private currentText: string;
  private charEntries: CharEntry[] = [];
  private isUpdating = false;

  /** Builds and lays out the initial string, then subscribes to the shared atlas's repack notifications for the font's lifetime (see the in-body comment on subscription ordering). */
  constructor(font: ParsedFont, text: string, fontSize: number, color: number | Color) {
    super();
    this.font = font;
    this.fontSize = fontSize;
    this.col = color instanceof Color ? color : new Color(color);
    this.currentText = text;
    this.rebuild(text);

    // Subscribed only *after* the initial build above, not before: this
    // instance's own construction may itself trigger a repack (packing
    // glyphs it introduces), which `rebuild()`'s own two-pass structure
    // already handles correctly — subscribing earlier would let that same
    // repack call back into this instance mid-construction, before it's
    // fully initialized. Once subscribed, any *other* repack (triggered by
    // a later-constructed GlyphText introducing a new glyph) rebuilds this
    // instance too, since a repack replaces the atlas's textures outright
    // and every existing character's material — not just changed ones —
    // would otherwise keep pointing at the disposed ones.
    // @TODO Never unsubscribed — a destroyed Text/DynamicText's GlyphText
    // keeps rebuilding on every future repack and is never garbage
    // collected. No disposal path exists yet for this module.
    getSharedAtlas(font).onRepack(() => this.rebuild(this.currentText));
  }

  /**
   * Replaces the displayed text. A paint-only update (see the class doc
   * comment) — a no-op if `text` is unchanged, and otherwise only rebuilds
   * whichever characters actually differ from the current text.
   */
  setText(text: string): void {
    if (text === this.currentText) return;
    this.updateText(text);
  }

  /** Builds this character's mesh (geometry + a freshly-packed material), or `null` for a space or an ink-less glyph. Assumes the atlas already has this glyph packed. */
  private buildCharMesh(char: string): Mesh | null {
    // A space has no glyph in the atlas at all (see the module-level filtering elsewhere) — nothing to render.
    if (char === ' ') return null;
    const { font, fontSize, col } = this;
    const atlas = getSharedAtlas(font);
    const data = font.getGlyph(char);
    const location = atlas.getLocation(char);
    const { xMin, yMin, xMax, yMax } = data.bounds;
    const w = (xMax - xMin) * fontSize;
    const h = (yMax - yMin) * fontSize;
    // Zero-extent bounds means an ink-less glyph (e.g. a control character resolving to an empty
    // outline) — a zero-size PlaneGeometry would be wasted GPU state for nothing visible.
    if (w <= 0 || h <= 0) return null;
    const material = createTextMaterial(
      atlas.curveTexture,
      atlas.bandTexture,
      location,
      col,
      data.bounds
    );
    const mesh = new Mesh(new PlaneGeometry(w, h), material);
    // See render/renderOrder.ts's own doc comment for why this is needed now that depthWrite is false.
    mesh.renderOrder = RENDER_ORDER_TEXT;
    return mesh;
  }

  /** Positions every entry's existing mesh left-to-right and re-centers the whole group — a pure property write, no geometry or material touched. */
  private layoutCharEntries(entries: CharEntry[]): void {
    const positions = computeGlyphPositions(
      this.font,
      entries.map(e => e.char),
      this.fontSize
    );
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i]!;
      const pos = positions[i];
      if (!entry.mesh || !pos) continue;
      entry.mesh.position.set(pos.x, pos.y, 0);
    }
  }

  /** Disposes one entry's mesh (if any) and removes it from the group. */
  private disposeEntry(entry: CharEntry): void {
    if (!entry.mesh) return;
    this.remove(entry.mesh);
    entry.mesh.geometry.dispose();
    (entry.mesh.material as { dispose(): void }).dispose();
  }

  /** Full, unconditional rebuild: every character gets a fresh mesh. Used at construction and whenever the shared atlas repacks (every existing material needs to point at the new textures, not just changed characters). */
  private rebuild(text: string): void {
    if (this.isUpdating) return; // reentrant call from a repack triggered by this same rebuild — the in-progress call already accounts for it
    this.isUpdating = true;
    try {
      this.currentText = text;
      for (const entry of this.charEntries) this.disposeEntry(entry);

      const atlas = getSharedAtlas(this.font);
      // Pass 1: pack every glyph this string needs before reading any atlas location — packing a
      // new glyph triggers a full atlas repack, which would otherwise leave an earlier character's
      // material pointing at a texture a later character's pack then disposes. Batched into at
      // most one repack for the whole string, not one per new character (see
      // `GlyphAtlas.ensurePackedBatch`'s own doc comment for why that distinction matters).
      atlas.ensurePackedBatch(
        [...new Set(text)]
          .filter(ch => ch !== ' ')
          .map(ch => ({ char: ch, data: this.font.getGlyph(ch) }))
      );

      this.charEntries = [...text].map(char => {
        const mesh = this.buildCharMesh(char);
        if (mesh) this.add(mesh);
        return { char, mesh };
      });
      this.layoutCharEntries(this.charEntries);
    } finally {
      this.isUpdating = false;
    }
  }

  /** Paint-only update: diffs `newText` against the current text by common prefix/suffix, rebuilding only the characters strictly in between. */
  private updateText(newText: string): void {
    if (this.isUpdating) return; // see rebuild()'s own guard — the same reentrancy hazard applies here
    this.isUpdating = true;
    try {
      const oldChars = [...this.currentText];
      const newChars = [...newText];

      // Find the longest unchanged leading run: those characters' meshes can be reused as-is.
      let prefix = 0;
      while (
        prefix < oldChars.length &&
        prefix < newChars.length &&
        oldChars[prefix] === newChars[prefix]
      ) {
        prefix++;
      }
      // Same idea from the trailing end, capped so it can't re-cover characters the prefix scan already claimed.
      let suffix = 0;
      const maxSuffix = Math.min(oldChars.length - prefix, newChars.length - prefix);
      while (
        suffix < maxSuffix &&
        oldChars[oldChars.length - 1 - suffix] === newChars[newChars.length - 1 - suffix]
      ) {
        suffix++;
      }

      const oldMiddle = this.charEntries.slice(prefix, oldChars.length - suffix);
      const newMiddleChars = newChars.slice(prefix, newChars.length - suffix);

      for (const entry of oldMiddle) this.disposeEntry(entry);

      const atlas = getSharedAtlas(this.font);
      atlas.ensurePackedBatch(
        [...new Set(newMiddleChars)]
          .filter(ch => ch !== ' ')
          .map(ch => ({ char: ch, data: this.font.getGlyph(ch) }))
      );
      const newMiddleEntries = newMiddleChars.map(char => {
        const mesh = this.buildCharMesh(char);
        if (mesh) this.add(mesh);
        return { char, mesh };
      });

      const prefixEntries = this.charEntries.slice(0, prefix);
      const suffixEntries =
        suffix > 0 ? this.charEntries.slice(this.charEntries.length - suffix) : [];
      this.charEntries = [...prefixEntries, ...newMiddleEntries, ...suffixEntries];
      this.currentText = newText;

      // Cheap even for the untouched prefix/suffix: a position write per character, no rebuild.
      this.layoutCharEntries(this.charEntries);
    } finally {
      this.isUpdating = false;
    }
  }
}

/**
 * Computes each character's centered local position for a left-to-right run
 * at `fontSize`, without building any meshes — shared by `GlyphText` (which
 * writes these into individual mesh transforms) and `StaticGlyphText` (which
 * writes them into a shared batch's per-instance transforms instead). A
 * space's entry is `null` (nothing to position, only an advance to account
 * for). Centered the same way `GlyphText`'s class doc describes: both axes,
 * using this run's actual rendered vertical extent, not the font's full
 * ascender-to-descender metrics.
 */
export function computeGlyphPositions(
  font: ParsedFont,
  chars: string[],
  fontSize: number
): ({ x: number; y: number } | null)[] {
  const spaceAdvance = fontSize * SPACE_ADVANCE_EM;
  let advance = 0;
  let minY = Infinity;
  let maxY = -Infinity;
  const rawPositions: ({ x: number; y: number } | null)[] = [];
  for (const char of chars) {
    // A space has no glyph to position, only an advance to account for.
    if (char === ' ') {
      rawPositions.push(null);
      advance += spaceAdvance;
      continue;
    }
    const data = font.getGlyph(char);
    const { xMin, yMin, xMax, yMax } = data.bounds;
    rawPositions.push({
      x: advance + (xMin + xMax) * 0.5 * fontSize,
      y: (yMin + yMax) * 0.5 * fontSize,
    });
    minY = Math.min(minY, yMin * fontSize);
    maxY = Math.max(maxY, yMax * fontSize);
    advance += data.advanceWidth * fontSize;
  }

  // Re-center around the run's own origin, using this string's actual rendered vertical extent
  // (not the font's full ascender-to-descender metrics) — e.g. "Start" (no descenders) centers
  // differently than a string that has one.
  const totalWidth = advance;
  const centerY = Number.isFinite(minY) ? (minY + maxY) / 2 : 0;
  return rawPositions.map(pos => (pos ? { x: pos.x - totalWidth / 2, y: pos.y - centerY } : null));
}

/**
 * The rendered size of `text` at `fontSize`, without building any meshes —
 * used by layout to size a Text/DynamicText/Button node before (or without)
 * ever rendering it. `height` is approximated as `fontSize` itself (not the
 * font's real ascender-to-descender metrics, which `ParsedFont` doesn't
 * currently expose) — adequate for laying out short UI labels, not a
 * typographically exact line height.
 */
export function measureText(
  font: ParsedFont,
  text: string,
  fontSize: number
): { width: number; height: number } {
  let width = 0;
  for (const ch of text) {
    width += ch === ' ' ? fontSize * SPACE_ADVANCE_EM : font.getGlyph(ch).advanceWidth * fontSize;
  }
  return { width, height: fontSize };
}
