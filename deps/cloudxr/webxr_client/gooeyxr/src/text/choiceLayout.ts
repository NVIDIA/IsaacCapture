/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Box3, Vector3 } from 'three';

import { writeCellQuad } from '../render/dynamicGlyphGeometry.js';

import type { ParsedFont } from './font.js';
import { getGlyphRenderData } from './glyphIndexTable.js';
import { SPACE_ADVANCE_EM } from './GlyphText.js';

/**
 * Every per-vertex attribute array one choice option contributes to its slot's `DynamicGlyphRun`,
 * each already sized for the slot's full cell capacity (trailing cells blank), so selecting the
 * option is a plain copy into the run's existing buffers.
 */
export interface CellSnapshot {
  /** Four quad corners per cell, centered on the glyph's own ink center. */
  position: Float32Array;
  aBandLoc: Float32Array;
  aBoundsMin: Float32Array;
  aBoundsSize: Float32Array;
  aIsBlank: Float32Array;
}

/** Everything `DynamicText` needs to build and drive one choice slot, computed once at construction. */
export interface ChoiceSlotLayout {
  /** The slot's reserved advance width: the widest option's total advance, spaces included. */
  reservedWidth: number;
  /** Cell count: the largest number of glyphs with ink in any one option. */
  capacity: number;
  /** The shared physical quad size: the largest individual glyph ink extent among all options. */
  quadWidth: number;
  quadHeight: number;
  /** One snapshot per option, in option order. */
  options: CellSnapshot[];
  /** The union of every quad vertex of every option, in the run's local space; `null` if no option has ink. */
  bounds: Box3 | null;
  /** The lowest and highest ink extents of any glyph in any option, relative to the baseline; `Infinity`/`-Infinity` if no option has ink. */
  minInkY: number;
  maxInkY: number;
}

/** One glyph with ink, positioned relative to the start of its option's advance run. */
interface PlacedGlyph {
  char: string;
  centerX: number;
  centerY: number;
}

/**
 * Lays one option out the way `Text` does (each glyph advances by its own advance width, a space
 * by `SPACE_ADVANCE_EM`, no kerning), returning the glyphs that have ink — spaces and ink-less
 * glyphs consume advance but need no quad.
 */
function placeOption(
  font: ParsedFont,
  option: string,
  fontSize: number
): { glyphs: PlacedGlyph[]; width: number } {
  const glyphs: PlacedGlyph[] = [];
  let advance = 0;
  for (const char of option) {
    if (char === ' ') {
      advance += fontSize * SPACE_ADVANCE_EM;
      continue;
    }
    const data = font.getGlyph(char);
    const { xMin, yMin, xMax, yMax } = data.bounds;
    // Zero-extent bounds means an ink-less glyph: only an advance, nothing to draw.
    if (xMax > xMin && yMax > yMin) {
      glyphs.push({
        char,
        centerX: advance + (xMin + xMax) * 0.5 * fontSize,
        centerY: (yMin + yMax) * 0.5 * fontSize,
      });
    }
    advance += data.advanceWidth * fontSize;
  }
  return { glyphs, width: advance };
}

/**
 * Precomputes everything a choice slot needs, so that switching options later is a buffer copy
 * with no layout, glyph or atlas work: each option's per-cell attribute data at the slot's full
 * capacity, the reserved width, the shared quad size, and a bounding box covering every position
 * any option can ever place a quad.
 *
 * Positions are relative to the slot's own center horizontally and to the baseline vertically.
 * Every option shares one baseline (they are not vertically centered per word), so switching
 * between a word with descenders and one without never makes the text jump.
 *
 * @param font - The font the label renders with.
 * @param options - The slot's option strings, already validated as printable ASCII.
 * @param fontSize - The label's font size in meters.
 */
export function buildChoiceSlotLayout(
  font: ParsedFont,
  options: readonly string[],
  fontSize: number
): ChoiceSlotLayout {
  const placed = options.map(option => placeOption(font, option, fontSize));
  const reservedWidth = Math.max(0, ...placed.map(p => p.width));
  const capacity = Math.max(0, ...placed.map(p => p.glyphs.length));

  let quadWidth = 0;
  let quadHeight = 0;
  let minInkY = Infinity;
  let maxInkY = -Infinity;
  for (const { glyphs } of placed) {
    for (const { char } of glyphs) {
      const { xMin, yMin, xMax, yMax } = font.getGlyph(char).bounds;
      quadWidth = Math.max(quadWidth, (xMax - xMin) * fontSize);
      quadHeight = Math.max(quadHeight, (yMax - yMin) * fontSize);
      minInkY = Math.min(minInkY, yMin * fontSize);
      maxInkY = Math.max(maxInkY, yMax * fontSize);
    }
  }

  const halfW = quadWidth / 2;
  const halfH = quadHeight / 2;
  const bounds = capacity > 0 ? new Box3() : null;
  const point = new Vector3();
  const snapshots = placed.map(({ glyphs }): CellSnapshot => {
    const snapshot: CellSnapshot = {
      position: new Float32Array(capacity * 4 * 3),
      aBandLoc: new Float32Array(capacity * 4 * 2),
      aBoundsMin: new Float32Array(capacity * 4 * 2),
      // (1, 1), not zero, for blank cells: same divide-by-zero guard as the fixed-pitch grid.
      aBoundsSize: new Float32Array(capacity * 4 * 2).fill(1),
      aIsBlank: new Float32Array(capacity * 4).fill(1),
    };
    for (let cell = 0; cell < capacity; cell++) {
      const glyph = glyphs[cell];
      if (!glyph) {
        // A cell this option does not use: blank, parked at the slot center.
        writeCellQuad(snapshot.position, cell, 0, 0, halfW, halfH);
        continue;
      }
      writeCellQuad(
        snapshot.position,
        cell,
        glyph.centerX - reservedWidth / 2,
        glyph.centerY,
        halfW,
        halfH
      );
      const data = getGlyphRenderData(font, glyph.char);
      for (let v = 0; v < 4; v++) {
        const vertex = cell * 4 + v;
        snapshot.aBandLoc[vertex * 2] = data.bandLoc.x;
        snapshot.aBandLoc[vertex * 2 + 1] = data.bandLoc.y;
        snapshot.aBoundsMin[vertex * 2] = data.boundsMin.x;
        snapshot.aBoundsMin[vertex * 2 + 1] = data.boundsMin.y;
        snapshot.aBoundsSize[vertex * 2] = data.boundsSize.x;
        snapshot.aBoundsSize[vertex * 2 + 1] = data.boundsSize.y;
        snapshot.aIsBlank[vertex] = 0;
      }
    }
    if (bounds) {
      // Every stored vertex, blank cells included, so the box stays valid whichever option is shown.
      for (let i = 0; i < snapshot.position.length; i += 3) {
        bounds.expandByPoint(
          point.set(snapshot.position[i]!, snapshot.position[i + 1]!, snapshot.position[i + 2]!)
        );
      }
    }
    return snapshot;
  });

  return {
    reservedWidth,
    capacity,
    quadWidth,
    quadHeight,
    options: snapshots,
    bounds,
    minInkY,
    maxInkY,
  };
}
