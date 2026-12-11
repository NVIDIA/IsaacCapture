/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import { parseNumericMask, type NumericMask } from './numericFormat.js';
import type { MonospaceCharClass } from './text/glyphIndexTable.js';
import type { DynamicTextTemplate } from './types.js';

/** One run of a parsed dynamic-text template, in order. */
export type DynamicTextRun =
  | { kind: 'static'; text: string }
  | { kind: 'slot'; slotIndex: number; width: number; charClass: MonospaceCharClass }
  | { kind: 'choice'; slotIndex: number; options: string[] }
  | ({ kind: 'number'; slotIndex: number } & NumericMask);

const MARKER_CLASS: Record<string, MonospaceCharClass> = { '~': 'digit', '^': 'alnum' };

/** The only characters a choice option may contain: printable ASCII, which `loadFont` already packed into the atlas, so selecting an option can never trigger a repack. */
const CHOICE_OPTION_PATTERN = /^[\x20-\x7e]*$/;

/**
 * Parses a dynamic-text template into an ordered list of static text runs,
 * fixed-width marker slots and choice slots, all numbered in one sequence in
 * the order they appear.
 *
 * A plain string is parsed for marker runs (see `parseMarkerText`). An array
 * of parts parses each string part the same way and turns each
 * `{ choices }` part into one choice slot and each `{ number }` part into one numeric slot; the boundary between two parts is
 * always a run boundary, so marker runs in different string parts stay
 * separate slots.
 *
 * @throws if a choice part is malformed (see `validateChoices`) or a numeric mask is invalid
 * (see `parseNumericMask`).
 */
export function parseDynamicTextTemplate(template: DynamicTextTemplate): DynamicTextRun[] {
  const runs: DynamicTextRun[] = [];
  let slotIndex = 0;
  const parts = typeof template === 'string' ? [template] : template;
  for (const part of parts) {
    if (typeof part === 'string') {
      slotIndex = parseMarkerText(part, runs, slotIndex);
    } else if (part !== null && typeof part === 'object' && 'number' in part) {
      // Validated here, before any glyph slot exists, like every other template error.
      runs.push({ kind: 'number', slotIndex: slotIndex++, ...parseNumericMask(part.number) });
    } else {
      runs.push({ kind: 'choice', slotIndex: slotIndex++, options: validateChoices(part) });
    }
  }
  return runs;
}

/**
 * Parses one string's marker runs (e.g. `"Foobar:~~~~ Bloop:^^"`), appending
 * static text runs and fixed-width slot runs to `runs`, one slot per maximal
 * run of consecutive identical marker characters. Two marker characters are
 * supported, each restricting that slot's `set()` values to a different
 * character class (see `glyphIndexTable.ts`'s `isDigit`/`isAlnum`) — and,
 * just as importantly, giving that slot's rendered cells a correspondingly
 * tight or generous fixed size (see `getMonospaceCellMetrics`'s own doc
 * comment for why the two need different sizing, not one shared compromise):
 * - `~` — digits only (`0`-`9`).
 * - `^` — any alphanumeric character (`a`-`z`, `A`-`Z`, `0`-`9`).
 *
 * A slot's `width` is a hard cap enforced later by `padSlotValue` — never
 * grown or shrunk after parsing, which is what makes a slot's on-screen
 * glyph count (and therefore its `DynamicGlyphRun` geometry) fixed for the
 * node's whole lifetime. Switching marker character (even between two
 * immediately-adjacent runs, e.g. `~^`) always starts a new slot — the two
 * are never merged into one.
 *
 * @param text - The string to parse.
 * @param runs - The list to append to.
 * @param firstSlotIndex - The index the first slot found here receives.
 * @returns The next unused slot index.
 */
function parseMarkerText(text: string, runs: DynamicTextRun[], firstSlotIndex: number): number {
  let slotIndex = firstSlotIndex;
  let i = 0;
  while (i < text.length) {
    const marker = text[i]!;
    const charClass = MARKER_CLASS[marker];
    if (charClass) {
      // Consume the whole consecutive run of this exact marker character as one slot's width.
      let width = 0;
      while (text[i] === marker) {
        width++;
        i++;
      }
      runs.push({ kind: 'slot', slotIndex: slotIndex++, width, charClass });
    } else {
      // Consume everything up to the next marker character (or end of string) as one static run.
      let staticText = '';
      while (i < text.length && !MARKER_CLASS[text[i]!]) {
        staticText += text[i];
        i++;
      }
      runs.push({ kind: 'static', text: staticText });
    }
  }
  return slotIndex;
}

/**
 * Checks one `{ choices }` template part and returns a private copy of its
 * options, so the caller mutating its own array later cannot change a
 * constructed label.
 *
 * @throws TypeError if the part has no non-empty `choices` array, or an option is not a string
 * or contains a character outside printable ASCII.
 * @throws RangeError if two options are identical.
 */
function validateChoices(part: unknown): string[] {
  const choices = (part as { choices?: unknown } | null)?.choices;
  if (!Array.isArray(choices) || choices.length === 0) {
    throw new TypeError(
      'DynamicText: a template part must be a string or { choices: [...] } with at least one option.'
    );
  }
  const seen = new Set<string>();
  for (const option of choices) {
    if (typeof option !== 'string' || !CHOICE_OPTION_PATTERN.test(option)) {
      throw new TypeError(
        `DynamicText: choice options must be printable ASCII strings, got ${JSON.stringify(option)}.`
      );
    }
    // A duplicate would make `set(slot, value)` ambiguous about which index it selects.
    if (seen.has(option)) {
      throw new RangeError(`DynamicText: duplicate choice option ${JSON.stringify(option)}.`);
    }
    seen.add(option);
  }
  return [...(choices as string[])];
}

/** How many slots (marker and choice) `runs` declares — `DynamicText.set`'s valid `slotIndex` range is `[0, slotCount)`. */
export function countSlots(runs: DynamicTextRun[]): number {
  return runs.filter(run => run.kind !== 'static').length;
}

/**
 * Left-justifies `value` into a fixed-width slot: truncated if longer than
 * `width` ("chars that go past the number of marker characters are
 * ignored"), and space-padded on the right if shorter ("unused chars would
 * be replaced with space") — always returns exactly `width` characters.
 */
export function padSlotValue(value: string, width: number): string {
  return value.length >= width ? value.slice(0, width) : value.padEnd(width, ' ');
}
