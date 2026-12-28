/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { Box3, Matrix4, type Color, type Object3D } from 'three';

import {
  parseDynamicTextTemplate,
  padSlotValue,
  type DynamicTextRun,
} from './dynamicTextTemplate.js';
import type { LayoutNode } from './layout/index.js';
import { Node } from './Node.js';
import { MISSING_NUMERIC_TEXT, formatNumeric, type NumericMask } from './numericFormat.js';
import {
  parseColor,
  getSharedGlyphBatch,
  type GlyphBatch,
  type GlyphSlot,
} from './render/index.js';
import { buildChoiceSlotLayout, type ChoiceSlotLayout } from './text/choiceLayout.js';
import { DynamicGlyphRun } from './text/DynamicGlyphRun.js';
import { getSharedAtlas } from './text/GlyphAtlas.js';
import {
  getMonospaceCellMetrics,
  isDigit,
  isAlnum,
  type MonospaceCharClass,
} from './text/glyphIndexTable.js';
import { SPACE_ADVANCE_EM } from './text/GlyphText.js';
import { getFont } from './text/index.js';
import { DEFAULT_FONT_SIZE, DEFAULT_TEXT_COLOR, createTextLayoutNode } from './textLayout.js';
import type { DynamicTextTemplate, TextParams } from './types.js';

/** One static (never-changing) character's allocated `GlyphBatch` slot and its final, already-centered local position. */
interface StaticCharEntry {
  slot: GlyphSlot;
  /** Where the character sits now: `baseX` minus the shift of the numeric slots before it. */
  x: number;
  y: number;
  /** Where the character sits when every numeric slot before it uses its full reserved width. */
  baseX: number;
  /** How many numeric slots come before this character in the template. */
  numericBefore: number;
}

/**
 * One numeric slot's fixed metrics and live layout state. Its glyph run always holds the whole
 * mask's cells; `usedWidth` is how much of the reserved width the current text occupies.
 */
interface NumericSlotState {
  mask: NumericMask;
  /** The tabular advance every digit (and `#`) cell uses: the widest digit's advance. */
  digitAdvance: number;
  pointAdvance: number;
  signAdvance: number;
  /** Ink centers of `.` and `-` relative to their pen position. */
  pointCenter: number;
  signCenter: number;
  /** The slot's reserved advance width: sign, every integer digit, the point and every fractional digit. */
  reservedWidth: number;
  /** The advance the current text occupies; the rest of the reserved width is empty space at the end. */
  usedWidth: number;
  /** Where this slot sits in the numeric slots' template order. */
  order: number;
  /** Scratch for the current text's character centers; sized for the longest possible text. */
  centers: Float64Array;
}

/**
 * One slot's fixed description — everything `set()` needs besides the slot's own `DynamicGlyphRun`
 * (`glyphRuns[slotIndex]`): a marker slot's width and character class, or a choice slot's options
 * with their precomputed layout.
 */
type SlotInfo =
  | { kind: 'marker'; width: number; charClass: MonospaceCharClass }
  | { kind: 'choice'; options: readonly string[]; layout: ChoiceSlotLayout }
  | { kind: 'number'; state: NumericSlotState };

/** The characters a numeric slot can ever draw; sizes its quads and culling bounds. */
const NUMERIC_CHARS = [...'0123456789.-#'];

/** Reused across every `refreshBatchTransforms` call — same rationale as `Container.ts`'s/`StaticGlyphText.ts`'s own module-level scratch matrices. */
const scratchLocalMatrix = new Matrix4();
const scratchWorldMatrix = new Matrix4();
const scratchRootInverse = new Matrix4();

/** The shared quad size for a numeric slot: the largest ink extent of any character it can draw, so no glyph is ever clipped. */
function numericQuadSize(
  font: ReturnType<typeof getFont>,
  fontSize: number
): { width: number; height: number } {
  let width = 0;
  let height = 0;
  for (const char of NUMERIC_CHARS) {
    const { xMin, yMin, xMax, yMax } = font.getGlyph(char).bounds;
    width = Math.max(width, (xMax - xMin) * fontSize);
    height = Math.max(height, (yMax - yMin) * fontSize);
  }
  return { width, height };
}

/**
 * Computes one numeric slot's font-derived metrics and culling bounds once, at construction:
 * the tabular digit advance, the point's and sign's own advances, the reserved width, and a box
 * covering every quad any displayable text can place.
 */
function buildNumericSlot(
  font: ReturnType<typeof getFont>,
  run: { intDigits: number; fracDigits: number },
  fontSize: number,
  order: number
): { state: NumericSlotState; bounds: Box3; minInkY: number; maxInkY: number } {
  const mask = { intDigits: run.intDigits, fracDigits: run.fracDigits };
  const digitAdvance = getMonospaceCellMetrics(font, fontSize, 'digit').advance;
  const point = font.getGlyph('.');
  const sign = font.getGlyph('-');
  const pointAdvance = point.advanceWidth * fontSize;
  const signAdvance = sign.advanceWidth * fontSize;
  const reservedWidth =
    signAdvance +
    mask.intDigits * digitAdvance +
    (mask.fracDigits > 0 ? pointAdvance + mask.fracDigits * digitAdvance : 0);
  let minInkY = Infinity;
  let maxInkY = -Infinity;
  for (const char of NUMERIC_CHARS) {
    const { yMin, yMax } = font.getGlyph(char).bounds;
    minInkY = Math.min(minInkY, yMin * fontSize);
    maxInkY = Math.max(maxInkY, yMax * fontSize);
  }
  const quad = numericQuadSize(font, fontSize);
  // Each quad is centered on its glyph's ink, so vertical extents follow the ink centers.
  let minCenterY = Infinity;
  let maxCenterY = -Infinity;
  for (const char of NUMERIC_CHARS) {
    const { yMin, yMax } = font.getGlyph(char).bounds;
    minCenterY = Math.min(minCenterY, ((yMin + yMax) / 2) * fontSize);
    maxCenterY = Math.max(maxCenterY, ((yMin + yMax) / 2) * fontSize);
  }
  const bounds = new Box3();
  bounds.min.set(-reservedWidth / 2 - quad.width / 2, minCenterY - quad.height / 2, 0);
  bounds.max.set(reservedWidth / 2 + quad.width / 2, maxCenterY + quad.height / 2, 0);
  return {
    state: {
      mask,
      digitAdvance,
      pointAdvance,
      signAdvance,
      pointCenter: ((point.bounds.xMin + point.bounds.xMax) / 2) * fontSize,
      signCenter: ((sign.bounds.xMin + sign.bounds.xMax) / 2) * fontSize,
      reservedWidth,
      usedWidth: reservedWidth,
      order,
      centers: new Float64Array(
        1 + mask.intDigits + (mask.fracDigits > 0 ? 1 + mask.fracDigits : 0)
      ),
    },
    bounds,
    minInkY,
    maxInkY,
  };
}

/**
 * A text label whose marked slots can change as often as every frame without rebuilding any
 * geometry, material or layout. Use it for counters, timers, readouts and status words; use
 * `Text` for anything that rarely changes.
 *
 * Build one with `Container.addDynamicText`. The fixed text in the template renders exactly like
 * `Text`, batched with the rest of the scene. Each slot is its own small glyph run, so a label
 * with one slot adds one draw call.
 *
 * ## Slot kinds
 *
 * | In the template | Slot | Accepts | Cell spacing |
 * | --- | --- | --- | --- |
 * | a run of `~` (`~~~~`) | number | `0`-`9` | fixed width |
 * | `{ choices: [...] }` | option | exactly one of the listed options | exactly like `Text` |
 * | a run of `^` (`^^^^`) | alphanumeric | `a`-`z`, `A`-`Z`, `0`-`9` | fixed width, sized for the widest letter |
 * | `{ number: 'XX.YYY' }` | formatted number | a number, an exact decimal string or `null` | tabular digits, tight point and sign |
 *
 * Slots are numbered from 0 in the order they appear in the template, across all kinds. Option
 * slots need a structured template, an array of strings and `{ choices }` parts, because braces
 * and pipes are ordinary characters in a plain string template.
 *
 * ## A slot never changes size
 *
 * A slot reserves its width when the label is built: a number or alphanumeric slot is its run
 * length times a fixed cell width, and an option slot is its longest option. Changing a value
 * therefore never moves the surrounding text and never needs a `Container.render()`. Only the
 * slot's own vertex attributes are rewritten.
 *
 * ## Formatted number slots
 *
 * A `{ number: 'XX.YYY' }` part shows a number with `X` integer digits of capacity and exactly
 * `Y` fractional digits (`'XXXXX'` for whole numbers). `set(slot, value)` takes a `number`, an
 * exact decimal string or `null` (a dash), rounds half away from zero, pads fractional zeros and
 * shows a mask-shaped `#` marker when the integer part does not fit. The slot reserves its
 * maximum width once, but the digits, the point and any text after the slot stay tight together:
 * unused capacity sits at the end, and the text after the slot moves with the value. A value
 * change rewrites only that slot's glyph attributes; a change in used width also rewrites the
 * static glyphs after the slot. A new numeric slot shows a dash.
 *
 * ## Number and alphanumeric slots
 *
 * `set(slot, value)` left-justifies the value, pads it with spaces on the right and silently
 * truncates anything longer than the slot. A character outside the slot's class (a space is
 * always allowed) throws.
 *
 * Their cells are a fixed width, as wide as the widest glyph of the slot's class. With the bundled
 * Inter font that is 0.646 em for digits, which keeps counters in steady columns, and 0.985 em
 * for alphanumerics, the width of `W`. A typical lowercase letter is only about 0.54 em wide, so
 * words in a `^` slot look letter-spaced (`Fast` in four `^` cells is about twice as wide as the
 * same word as `Text`). That suits short codes and IDs. For a known list of words use an option
 * slot, which is spaced like `Text`.
 *
 * ## Option slots
 *
 * Every option is laid out like `Text` of the same word, all on one shared baseline, so a word
 * with descenders and one without sit at the same height. The slot shows its first option until
 * you select another (put `''` first for a blank start). Select with `setOption(slot, index)`, or
 * with `set(slot, text)`, which must match an option exactly (no padding, truncation or case
 * folding) and throws otherwise without changing anything. `get(slot)` returns the selected
 * option exactly. Options must be distinct printable ASCII strings, in which `~`, `^`, braces and
 * pipes are ordinary characters. Selecting copies precomputed data into the slot's existing
 * buffers, and selecting the option already shown does nothing.
 *
 * @example
 * ```ts
 * const counters = panel.addDynamicText('Frame: ~~~~~~   Seconds: ~~~~');
 * const status = panel.addDynamicText([
 *   'State: ',
 *   { choices: ['started', 'stopped', 'running', 'error'] },
 *   '   Retries: ~~',
 * ]);
 * root.render(); // once, after building the tree
 *
 * // Whenever a value changes, as often as every frame; no render() needed.
 * counters.set(0, String(frame)); // slot 0 of this label: the frame digits
 * counters.set(1, String(seconds)); // slot 1: the seconds digits
 * status.setOption(0, 2); // slot 0 of that label: "running" (or status.set(0, 'running'))
 * status.setColor(0, '#ff5252'); // recolor just that slot
 * status.set(1, '3'); // slot 1: the retries digits
 * ```
 *
 * @throws at construction if `loadFont()` has not resolved yet (every text node shares one font),
 * or if a template part is invalid (see `DynamicTextChoice`).
 *
 * @category Nodes
 */
export class DynamicText extends Node {
  private readonly slotInfos: SlotInfo[];
  /** One run per slot, in slot order; `null` for a choice slot none of whose options has any ink. */
  private readonly glyphRuns: (DynamicGlyphRun | null)[];
  private readonly values: string[];
  private readonly totalWidth: number;
  /** The params this label was constructed with. */
  readonly params: TextParams;
  private readonly batch: GlyphBatch | null;
  private readonly staticEntries: StaticCharEntry[];
  /** Slot indices of the numeric slots, in template order. */
  private readonly numericSlots: number[] = [];
  /** `shifts[n]`: how far left everything after the n-th numeric slot has moved, because the slots before it show less than their reserved width. */
  private shifts: Float64Array = new Float64Array(1);
  /** Per slot: its run's resting x and how many numeric slots come before it, so a width change can reposition later runs. */
  private readonly runBaseX: number[] = [];
  private readonly runNumericBefore: number[] = [];

  constructor(parent: Object3D, template: DynamicTextTemplate, params: TextParams = {}) {
    super(parent);
    this.params = params;
    // Invalid templates and a missing font fail here, before any glyph slot is allocated, and
    // detach this half-built node instead of leaving it in the scene graph.
    const runs = this.guard(() => parseDynamicTextTemplate(template));
    const font = this.guard(() => getFont(params.fontWeight));
    const fontSize = params.fontSize ?? DEFAULT_FONT_SIZE;
    const { color } = parseColor(params.color ?? DEFAULT_TEXT_COLOR);

    // --- Single combined layout pass: static characters use their own real (proportional) advance
    // width, each marker block uses its class's fixed pitch — both share one running cursor and one
    // final centering step, so the two interleave correctly regardless of how the template mixes
    // them (see the class doc comment: this is deliberately NOT built via the general Container
    // layout engine, for the same "specialized, high performance" reason DynamicText exists at all).
    // Each block's own DynamicGlyphRun is self-centered around its own local origin (see
    // createDynamicGlyphGridGeometry), so all this pass needs to track per block is where its
    // center sits along the shared cursor — the object's own `.position` write at the end handles
    // the rest, the same way static characters get positioned via GlyphBatch.setTransform.
    let cursorX = 0;
    let minY = Infinity;
    let maxY = -Infinity;
    const staticChars: { char: string; x: number; y: number; numericBefore: number }[] = [];
    let numericCount = 0;
    /** One slot's own layout, pending final vertical centering once `minY`/`maxY` across the whole template are known. */
    interface PendingBlock {
      info: SlotInfo;
      centerX: number;
      /** How many numeric slots precede this one. */
      numericBefore: number;
      /** Culling bounds covering every position a numeric slot can write; unused otherwise. */
      bounds?: Box3;
      /** The fixed-pitch cell metrics of a marker slot; unused for a choice slot. */
      metrics: ReturnType<typeof getMonospaceCellMetrics> | null;
    }
    const blocks: PendingBlock[] = [];

    for (const run of runs) {
      if (run.kind === 'static') {
        for (const char of run.text) {
          // A space has no glyph to place, only an advance to account for — same convention as
          // GlyphText/computeGlyphPositions.
          if (char === ' ') {
            cursorX += fontSize * SPACE_ADVANCE_EM;
            continue;
          }
          const data = font.getGlyph(char);
          const { xMin, yMin, xMax, yMax } = data.bounds;
          const w = (xMax - xMin) * fontSize;
          const h = (yMax - yMin) * fontSize;
          // Zero-extent bounds means an ink-less glyph — nothing to allocate, only an advance.
          if (w > 0 && h > 0) {
            staticChars.push({
              char,
              x: cursorX + (xMin + xMax) * 0.5 * fontSize,
              y: (yMin + yMax) * 0.5 * fontSize,
              numericBefore: numericCount,
            });
            minY = Math.min(minY, yMin * fontSize);
            maxY = Math.max(maxY, yMax * fontSize);
          }
          cursorX += data.advanceWidth * fontSize;
        }
      } else if (run.kind === 'choice') {
        // Reserve the widest option's exact advance, so no option ever changes the label's size.
        const layout = buildChoiceSlotLayout(font, run.options, fontSize);
        blocks.push({
          info: { kind: 'choice', options: run.options, layout },
          centerX: cursorX + layout.reservedWidth / 2,
          numericBefore: numericCount,
          metrics: null,
        });
        // Every option's ink counts toward the label's one vertical reference, so a word with
        // descenders and one without share a baseline instead of each being centered separately.
        minY = Math.min(minY, layout.minInkY);
        maxY = Math.max(maxY, layout.maxInkY);
        cursorX += layout.reservedWidth;
      } else if (run.kind === 'number') {
        const { state, bounds, minInkY, maxInkY } = buildNumericSlot(
          font,
          run,
          fontSize,
          numericCount
        );
        blocks.push({
          info: { kind: 'number', state },
          centerX: cursorX + state.reservedWidth / 2,
          numericBefore: numericCount,
          bounds,
          metrics: null,
        });
        numericCount++;
        minY = Math.min(minY, minInkY);
        maxY = Math.max(maxY, maxInkY);
        cursorX += state.reservedWidth;
      } else {
        const metrics = getMonospaceCellMetrics(font, fontSize, run.charClass);
        const blockWidth = run.width * metrics.advance;
        blocks.push({
          info: { kind: 'marker', width: run.width, charClass: run.charClass },
          centerX: cursorX + blockWidth / 2,
          numericBefore: numericCount,
          metrics,
        });
        minY = Math.min(minY, metrics.quadCenterY - metrics.quadHeight / 2);
        maxY = Math.max(maxY, metrics.quadCenterY + metrics.quadHeight / 2);
        cursorX += blockWidth;
      }
    }

    this.totalWidth = cursorX;
    const centerY = Number.isFinite(minY) ? (minY + maxY) / 2 : 0;
    this.slotInfos = blocks.map(block => block.info);
    // A marker slot starts blank; a choice slot starts on its first option.
    this.values = this.slotInfos.map(info =>
      info.kind === 'choice'
        ? info.options[0]!
        : info.kind === 'number'
          ? MISSING_NUMERIC_TEXT
          : ' '.repeat(info.width)
    );
    this.shifts = new Float64Array(numericCount + 1);

    // --- Allocate every static character into the shared GlyphBatch — same mechanism Text/
    // StaticGlyphText already use, just driven directly here instead of through that class, since
    // these characters' positions come from this combined layout, not a self-contained run.
    this.staticEntries = [];
    this.batch = null;
    if (staticChars.length > 0) {
      const atlas = getSharedAtlas(font);
      atlas.ensurePackedBatch(
        [...new Set(staticChars.map(e => e.char))].map(char => ({
          char,
          data: font.getGlyph(char),
        }))
      );
      const batch = getSharedGlyphBatch(this.object3D, atlas);
      this.batch = batch;
      for (const entry of staticChars) {
        const location = atlas.getLocation(entry.char);
        const { xMin, yMin, xMax, yMax } = font.getGlyph(entry.char).bounds;
        const slot = batch.allocate(
          (xMax - xMin) * fontSize,
          (yMax - yMin) * fontSize,
          {
            bandLocX: location.bandLocation.x,
            bandLocY: location.bandLocation.y,
            boundsMin: { x: xMin, y: yMin },
            boundsSize: { x: xMax - xMin, y: yMax - yMin },
          },
          color,
          1
        );
        this.staticEntries.push({
          slot,
          x: entry.x - this.totalWidth / 2,
          y: entry.y - centerY,
          baseX: entry.x - this.totalWidth / 2,
          numericBefore: entry.numericBefore,
        });
      }
    }

    // --- Build one DynamicGlyphRun per marker block, each positioned at its own place within the
    // combined layout via a single Object3D.position write — ordinary scene-graph parenting handles
    // the rest, unlike the static characters above (which need GlyphBatch's own transform plumbing).
    this.glyphRuns = blocks.map(block => {
      const glyphRun = this.createGlyphRun(block, font, fontSize, color);
      this.runBaseX.push(block.centerX - this.totalWidth / 2);
      this.runNumericBefore.push(block.numericBefore);
      if (!glyphRun) return null;
      glyphRun.position.set(block.centerX - this.totalWidth / 2, -centerY, 0);
      this.object3D.add(glyphRun);
      return glyphRun;
    });

    // Every numeric slot starts in its missing state, which is narrower than its reserved width,
    // so later text starts out shifted. No batch transform is written here: the first layout pass
    // (`Container.render`) writes every static glyph's transform from these positions.
    this.slotInfos.forEach((info, slotIndex) => {
      if (info.kind === 'number') this.numericSlots.push(slotIndex);
    });
    for (const slotIndex of this.numericSlots) {
      const info = this.slotInfos[slotIndex] as { state: NumericSlotState };
      this.applyNumeric(slotIndex, info.state, MISSING_NUMERIC_TEXT, false);
    }
  }

  /**
   * Builds one slot's `DynamicGlyphRun`: a fixed-pitch grid for a marker slot, or a run sized to
   * the choice slot's capacity (with its precomputed culling bounds) already showing the first
   * option. Returns `null` for a choice slot with no ink in any option, which needs no mesh.
   */
  private createGlyphRun(
    block: {
      info: SlotInfo;
      metrics: ReturnType<typeof getMonospaceCellMetrics> | null;
      bounds?: Box3;
    },
    font: ReturnType<typeof getFont>,
    fontSize: number,
    color: Color
  ): DynamicGlyphRun | null {
    const { info } = block;
    if (info.kind === 'marker') {
      return new DynamicGlyphRun(font, info.width, block.metrics!, fontSize, color);
    }
    if (info.kind === 'number') {
      const { mask } = info.state;
      const cells = 1 + mask.intDigits + (mask.fracDigits > 0 ? 1 + mask.fracDigits : 0);
      const quad = numericQuadSize(font, fontSize);
      return new DynamicGlyphRun(
        font,
        cells,
        { advance: 0, quadWidth: quad.width, quadHeight: quad.height, quadCenterY: 0 },
        fontSize,
        color,
        block.bounds!
      );
    }
    const { layout } = info;
    if (layout.capacity === 0) return null;
    // Cell positions come from each option's snapshot, so the grid's own pitch is unused.
    const metrics = {
      advance: 0,
      quadWidth: layout.quadWidth,
      quadHeight: layout.quadHeight,
      quadCenterY: 0,
    };
    const glyphRun = new DynamicGlyphRun(
      font,
      layout.capacity,
      metrics,
      fontSize,
      color,
      layout.bounds!
    );
    glyphRun.applyCellSnapshot(layout.options[0]!);
    return glyphRun;
  }

  /** How many slots (marker and choice) this template has. */
  get slotCount(): number {
    return this.slotInfos.length;
  }

  /**
   * Looks up one slot's description, rejecting an out-of-range index — a caller bug, not
   * something to silently ignore.
   * @throws RangeError if `slotIndex` is not a valid slot.
   */
  private slotInfoAt(method: string, slotIndex: number): SlotInfo {
    const info = this.slotInfos[slotIndex];
    if (!info) {
      throw new RangeError(
        `DynamicText.${method}: slot ${slotIndex} is out of range (this template has ${this.slotInfos.length} slot(s)).`
      );
    }
    return info;
  }

  /**
   * Writes a value into one slot. For a `{ number }` slot, `value` is a `number`, an exact decimal
   * string or `null`, formatted by the slot's mask (see the class doc comment). For a marker slot (`~`/`^`) the value is padded or truncated to
   * the slot's width, see the class doc comment. For a choice slot the value must be exactly one
   * of its options. Either way the cost is plain vertex-attribute writes into that slot's own
   * `DynamicGlyphRun`: no geometry, material or layout work happens here.
   * @example
   * ```ts
   * counters.set(0, '42'); // number slot: "42" followed by padding
   * status.set(0, 'error'); // option slot: must be exactly one of its options
   * ```
   * @throws RangeError if `slotIndex` is out of range, or if `value` is not one of a choice slot's
   * options (nothing changes).
   * @throws TypeError if a numeric slot gets a string that is not a decimal number, or a marker or
   * choice slot gets anything but a string (nothing changes).
   * @throws TypeError if `value` (after padding/truncating to a marker slot's width) contains a
   * character outside that slot's marker class (`0`-`9` for a `~` slot;
   * `a`-`z`/`A`-`Z`/`0`-`9` for a `^` slot — a space is always allowed, as padding).
   */
  set(slotIndex: number, value: string | number | null): void {
    const info = this.slotInfoAt('set', slotIndex);
    if (info.kind === 'number') {
      // Formatting throws on a malformed value before any state changes.
      const text = formatNumeric(value, info.state.mask);
      // The displayed text identifies the whole visual state, so an unchanged one writes nothing.
      if (text !== this.values[slotIndex]) this.applyNumeric(slotIndex, info.state, text, true);
      return;
    }
    if (typeof value !== 'string') {
      throw new TypeError(
        `DynamicText.set: slot ${slotIndex} only accepts a string; numbers and null are for { number } slots.`
      );
    }
    if (info.kind === 'choice') {
      const optionIndex = info.options.indexOf(value);
      // Reject before touching any state, so a bad value leaves the slot exactly as it was.
      if (optionIndex < 0) {
        throw new RangeError(
          `DynamicText.set: slot ${slotIndex} only accepts one of ${JSON.stringify(info.options)}, got ${JSON.stringify(value)}.`
        );
      }
      this.selectOption(slotIndex, info, optionIndex);
      return;
    }
    const { width, charClass } = info;
    const padded = padSlotValue(value, width);
    // Validate the final (truncated/padded) value against this slot's own marker class — a
    // character that would have been truncated off never reaches this check.
    for (const char of padded) {
      if (char === ' ') continue; // padding, or a caller-supplied space — always allowed
      const valid = charClass === 'digit' ? isDigit(char) : isAlnum(char);
      if (!valid) {
        const allowed =
          charClass === 'digit' ? 'digits (0-9)' : 'alphanumeric characters (a-z, A-Z, 0-9)';
        throw new TypeError(
          `DynamicText.set: slot ${slotIndex} only accepts ${allowed}, got "${char}".`
        );
      }
    }
    // Skip all attribute-write/GPU-upload work when the value hasn't actually changed — matches
    // GlyphText/StaticGlyphText's own no-op guard, and avoids flagging the glyph attributes for a
    // real re-upload for nothing.
    if (padded === this.values[slotIndex]) return;
    this.values[slotIndex] = padded;
    const glyphRun = this.glyphRuns[slotIndex]!;
    for (let i = 0; i < width; i++) {
      glyphRun.setCellChar(i, padded[i]!);
    }
  }

  /**
   * Shows `text` in a numeric slot: lays its characters out tightly from the slot's left edge
   * (tabular digits, the point and sign at their own advances), writes them into the slot's run,
   * and, if the used width changed, moves everything after the slot by the difference. A change
   * that keeps the same used width touches only the run's attributes.
   */
  private applyNumeric(
    slotIndex: number,
    state: NumericSlotState,
    text: string,
    writeTransforms: boolean
  ): void {
    this.values[slotIndex] = text;
    let pen = 0;
    for (let i = 0; i < text.length; i++) {
      const char = text[i]!;
      if (char === '.') {
        state.centers[i] = pen + state.pointCenter;
        pen += state.pointAdvance;
      } else if (char === '-') {
        state.centers[i] = pen + state.signCenter;
        pen += state.signAdvance;
      } else {
        // A digit or an overflow '#' takes one tabular cell, centered.
        state.centers[i] = pen + state.digitAdvance / 2;
        pen += state.digitAdvance;
      }
    }
    // Centers are measured from the slot's left edge; the run is centered on its own origin.
    for (let i = 0; i < text.length; i++)
      state.centers[i] = state.centers[i]! - state.reservedWidth / 2;
    this.glyphRuns[slotIndex]!.setPlacedText(text, state.centers);
    if (pen !== state.usedWidth) {
      state.usedWidth = pen;
      this.reflowAfter(state.order, writeTransforms);
    }
  }

  /**
   * Moves everything that follows the `order`-th numeric slot to match the slots' current used
   * widths: the cumulative shift is recomputed once, each later dynamic run gets one position
   * write, and each later static glyph is rewritten into its shared batch only if it moved.
   */
  private reflowAfter(order: number, writeTransforms: boolean): void {
    for (let n = order + 1; n < this.shifts.length; n++) {
      const state = (this.slotInfos[this.numericSlots[n - 1]!] as { state: NumericSlotState })
        .state;
      this.shifts[n] = this.shifts[n - 1]! + (state.reservedWidth - state.usedWidth);
    }
    for (let slot = 0; slot < this.glyphRuns.length; slot++) {
      const before = this.runNumericBefore[slot]!;
      if (before > order) {
        this.glyphRuns[slot]?.position.setX(this.runBaseX[slot]! - this.shifts[before]!);
      }
    }
    if (!this.batch) return;
    let rootInverseReady = false;
    for (const entry of this.staticEntries) {
      if (entry.numericBefore <= order) continue;
      const x = entry.baseX - this.shifts[entry.numericBefore]!;
      if (x === entry.x) continue;
      entry.x = x;
      if (!writeTransforms) continue;
      // The owner's inverse is the same for every glyph of this label: compute it once per call.
      if (!rootInverseReady) {
        this.object3D.updateWorldMatrix(false, false);
        scratchRootInverse.copy(this.batch.mesh.parent!.matrixWorld).invert();
        rootInverseReady = true;
      }
      this.writeStaticTransform(entry);
    }
  }

  /** Writes one static glyph's root-relative transform into the shared batch. */
  private writeStaticTransform(entry: StaticCharEntry): void {
    scratchLocalMatrix.makeTranslation(entry.x, entry.y, 0);
    scratchWorldMatrix.copy(this.object3D.matrixWorld).multiply(scratchLocalMatrix);
    scratchWorldMatrix.premultiply(scratchRootInverse);
    this.batch!.setTransform(entry.slot, scratchWorldMatrix);
  }

  /**
   * Selects one option of a choice slot by its index in the `choices` list — the unambiguous
   * counterpart of `set(slotIndex, optionText)`. Selecting the option already shown is a no-op.
   * @example
   * ```ts
   * status.setOption(0, 3); // the fourth option, e.g. "error"
   * ```
   * @throws RangeError if `slotIndex` is out of range, or `optionIndex` is not an integer within
   * the slot's option list (nothing changes).
   * @throws TypeError if the slot is a marker slot rather than a choice slot.
   */
  setOption(slotIndex: number, optionIndex: number): void {
    const info = this.slotInfoAt('setOption', slotIndex);
    if (info.kind !== 'choice') {
      throw new TypeError(`DynamicText.setOption: slot ${slotIndex} is not a choice slot.`);
    }
    if (!Number.isInteger(optionIndex) || optionIndex < 0 || optionIndex >= info.options.length) {
      throw new RangeError(
        `DynamicText.setOption: option ${optionIndex} is out of range (slot ${slotIndex} has ${info.options.length} option(s)).`
      );
    }
    this.selectOption(slotIndex, info, optionIndex);
  }

  /** Switches a choice slot to `optionIndex` by copying that option's precomputed data into its run; a no-op if already selected. */
  private selectOption(
    slotIndex: number,
    info: Extract<SlotInfo, { kind: 'choice' }>,
    optionIndex: number
  ): void {
    // Options are unique, so the current value identifies the current option: skip the buffer
    // copy and upload flags entirely when nothing would change.
    const option = info.options[optionIndex]!;
    if (option === this.values[slotIndex]) return;
    this.values[slotIndex] = option;
    this.glyphRuns[slotIndex]?.applyCellSnapshot(info.layout.options[optionIndex]!);
  }

  /**
   * Sets one slot's color — every cell in its `DynamicGlyphRun` block, not
   * the label's static text or any other slot. The entire cost is mutating
   * that one block's color uniform in place (see `DynamicGlyphRun.setColor`'s
   * own doc comment); no geometry or layout work happens here. A choice slot
   * none of whose options has any ink has nothing to recolor.
   * @throws if `slotIndex` is out of range.
   */
  setColor(slotIndex: number, color: string): void {
    this.slotInfoAt('setColor', slotIndex);
    const { color: parsed } = parseColor(color);
    this.glyphRuns[slotIndex]?.setColor(parsed);
  }

  /**
   * The current value displayed in one slot. For a marker slot, always exactly that slot's
   * width, including any padding space `set()` applied; for a choice slot, exactly the selected
   * option.
   * @throws if `slotIndex` is out of range.
   */
  get(slotIndex: number): string {
    this.slotInfoAt('get', slotIndex);
    return this.values[slotIndex]!;
  }

  /**

   * `Node.toLayoutNode` — see that method's own doc comment. A leaf sized from the template's precomputed total width and this node's own font size.

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    const fontSize = this.params.fontSize ?? DEFAULT_FONT_SIZE;
    const width = this.totalWidth;
    const node = createTextLayoutNode(() => ({ width, height: fontSize }));
    layoutNodeOf.set(this, node);
    return node;
  }

  /**
   * Rewrites every static character's current world transform into the
   * shared `GlyphBatch` — the batched counterpart to
   * `Container.refreshBatchTransforms`, needed for the same reason
   * (`Node.refreshBatchTransforms`'s own doc comment): a batch's
   * `BatchedMesh` is a separate top-level object, not a literal child of
   * `object3D`, so it doesn't inherit transform updates through the normal
   * scene graph. Every `DynamicGlyphRun`'s own mesh needs no such handling —
   * each is a literal child of `object3D` and inherits transform updates
   * normally. See `Node.refreshBatchTransforms`'s own doc comment for
   * `matrixWorldFresh`.
   */
  override refreshBatchTransforms(matrixWorldFresh = false): void {
    if (!this.batch || this.staticEntries.length === 0) return;
    if (!matrixWorldFresh) this.object3D.updateMatrixWorld(true);
    const root = this.batch.mesh.parent!;
    // Inverted once per call, not per character — root's own matrixWorld doesn't change between
    // this label's characters.
    scratchRootInverse.copy(root.matrixWorld).invert();
    for (const entry of this.staticEntries) this.writeStaticTransform(entry);
  }

  /** Frees this label's batched static characters and every marker block's `DynamicGlyphRun` before detaching it from the scene graph. */
  override destroy(): void {
    // A second destroy must free nothing: the glyph slots may already belong to another label.
    if (this.isDestroyed) return;
    if (this.batch) {
      for (const entry of this.staticEntries) this.batch.free(entry.slot);
    }
    for (const glyphRun of this.glyphRuns) glyphRun?.dispose();
    super.destroy();
  }
}

export type { DynamicTextRun };
