/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Group, Color, Matrix4 } from 'three';

import type { GlyphBatch, GlyphSlot } from '../render/GlyphBatch.js';

import type { ParsedFont } from './font.js';
import { getSharedAtlas } from './GlyphAtlas.js';
import { computeGlyphPositions } from './GlyphText.js';

/** One character's batch allocation: `slot` is `null` for a space (or an ink-less glyph — nothing to draw, same as `GlyphText`'s `CharEntry`). */
interface CharSlot {
  char: string;
  slot: GlyphSlot | null;
}

/** Reused across every `refreshBatchTransforms` call to avoid allocating a fresh `Matrix4` per character per resync — this library is not re-entrant across an async boundary, so a single module-level scratch is safe (same reasoning as `Container.ts`'s own `scratchMatrix`). */
const scratchLocalMatrix = new Matrix4();
const scratchWorldMatrix = new Matrix4();
const scratchRootInverse = new Matrix4();

/**
 * A renderable line of *static* text: every non-space character shares one
 * draw call via a `GlyphBatch` (see that module's own doc comment), rather
 * than `GlyphText`'s one-`Mesh`-per-character. Built once and never diffed —
 * `setText` frees every existing slot and reallocates from scratch, since
 * static-text changes are rare/structural (see `DESIGN.md` §7.2: "Fixed-
 * string relabeling must never rebuild" is about avoiding *per-frame*
 * rebuild churn for content that isn't genuinely dynamic, not about making
 * an occasional full replacement itself incremental). `DynamicText` never
 * uses this class — see `GlyphText`'s own doc comment for why its frequent,
 * targeted per-character updates need a different (unbatched) shape.
 *
 * Unlike `GlyphText`, this class never subscribes to the shared atlas's
 * repacks itself: an atlas repack is guaranteed to leave every already-
 * packed glyph's band location/bounds unchanged (see `GlyphAtlas.repack`'s
 * own doc comment — packing is deterministic and strictly appends), so the
 * geometry this class already baked those values into stays valid; only the
 * shared batch's *material* (which references the atlas's texture objects)
 * needs rebuilding, and `GlyphBatch` already handles that centrally for
 * every static label sharing that atlas, not per-instance.
 */
export class StaticGlyphText extends Group {
  private font: ParsedFont;
  private fontSize: number;
  private col: Color;
  private batch: GlyphBatch;
  private currentText: string;
  private charSlots: CharSlot[] = [];
  /** Each character's local position, cached by `rebuild` (see `computeGlyphPositions`) rather than recomputed on every `refreshBatchTransforms` call — a resync from a moving ancestor (a drag, a billboard rotation) can happen every frame, but this run's actual layout never changes until the text itself does. */
  private positions: ({ x: number; y: number } | null)[] = [];

  /** Builds and lays out the initial string via `batch`, then positions every allocated slot once so this instance renders correctly even if no ancestor `Container` ever calls `refreshBatchTransforms()` again (e.g. a standalone `Text` with no owning layout tree). */
  constructor(
    font: ParsedFont,
    text: string,
    fontSize: number,
    color: number | Color,
    batch: GlyphBatch
  ) {
    super();
    this.font = font;
    this.fontSize = fontSize;
    this.col = color instanceof Color ? color : new Color(color);
    this.batch = batch;
    this.currentText = text;
    this.rebuild(text);
  }

  /** Replaces the displayed text: frees every existing slot and reallocates from scratch (see the class doc comment for why this never diffs, unlike `GlyphText`). A no-op if `text` is unchanged. */
  setText(text: string): void {
    if (text === this.currentText) return;
    this.rebuild(text);
  }

  /**
   * Recolors every glyph in place: one per-instance color write each, with no geometry, slot or
   * layout work. Later `setText` rebuilds keep the new color.
   */
  setColor(color: Color): void {
    this.col = color;
    for (const entry of this.charSlots) {
      if (entry.slot) this.batch.setColor(entry.slot, color, 1);
    }
  }

  /** Frees every allocated slot — call before detaching this instance from the scene graph, so a destroyed `Text`'s glyphs don't keep occupying batch capacity forever. */
  dispose(): void {
    for (const entry of this.charSlots) {
      if (entry.slot) this.batch.free(entry.slot);
    }
    this.charSlots = [];
  }

  /**
   * Recomputes this instance's own `matrixWorld`, then rewrites every
   * allocated slot's current world transform into the batch — the batched
   * counterpart to `Container.refreshBatchTransforms`. Needed for the exact
   * same reason: a batch's `BatchedMesh` is a separate top-level object
   * parented at the tree root (see `RoundedRectBatch.findTreeRoot`'s doc
   * comment), not a literal child of this `Group`, so it doesn't inherit
   * transform updates through ordinary scene-graph parenting. See
   * `Node.refreshBatchTransforms`'s own doc comment for `matrixWorldFresh`.
   */
  refreshBatchTransforms(matrixWorldFresh = false): void {
    if (!matrixWorldFresh) this.updateMatrixWorld(true);
    const root = this.batch.mesh.parent!;
    // Same root-relative construction as Container.refreshBatchTransforms: the batch mesh's own
    // scene-graph parenting under `root` already applies root's transform once, for free, so
    // writing a full world matrix here would double-apply it. Inverted once per call, not per
    // character — root's own matrixWorld doesn't change between this run's characters.
    scratchRootInverse.copy(root.matrixWorld).invert();
    for (let i = 0; i < this.charSlots.length; i++) {
      const entry = this.charSlots[i]!;
      const pos = this.positions[i];
      if (!entry.slot || !pos) continue;
      scratchLocalMatrix.makeTranslation(pos.x, pos.y, 0);
      scratchWorldMatrix.copy(this.matrixWorld).multiply(scratchLocalMatrix);
      scratchWorldMatrix.premultiply(scratchRootInverse);
      this.batch.setTransform(entry.slot, scratchWorldMatrix);
    }
  }

  /** Full rebuild: frees every existing slot (if any) and allocates fresh ones for every non-space character in `text`. */
  private rebuild(text: string): void {
    this.dispose();
    this.currentText = text;

    const atlas = getSharedAtlas(this.font);
    // Pack every glyph this string needs before reading any atlas location — same batching
    // rationale as GlyphText.rebuild (see its own doc comment): at most one repack for the whole
    // string, not one per new character.
    atlas.ensurePackedBatch(
      [...new Set(text)]
        .filter(ch => ch !== ' ')
        .map(ch => ({ char: ch, data: this.font.getGlyph(ch) }))
    );

    this.charSlots = [...text].map(char => {
      // A space (or an ink-less glyph) has nothing to allocate — same filtering as GlyphText.
      if (char === ' ') return { char, slot: null };
      const data = this.font.getGlyph(char);
      const location = atlas.getLocation(char);
      const { xMin, yMin, xMax, yMax } = data.bounds;
      const w = (xMax - xMin) * this.fontSize;
      const h = (yMax - yMin) * this.fontSize;
      if (w <= 0 || h <= 0) return { char, slot: null };
      const slot = this.batch.allocate(
        w,
        h,
        {
          bandLocX: location.bandLocation.x,
          bandLocY: location.bandLocation.y,
          boundsMin: { x: xMin, y: yMin },
          boundsSize: { x: xMax - xMin, y: yMax - yMin },
        },
        this.col,
        1
      );
      return { char, slot };
    });
    this.positions = computeGlyphPositions(
      this.font,
      this.charSlots.map(e => e.char),
      this.fontSize
    );

    // Position every allocated slot immediately (see constructor's own doc comment).
    this.refreshBatchTransforms();
  }
}
