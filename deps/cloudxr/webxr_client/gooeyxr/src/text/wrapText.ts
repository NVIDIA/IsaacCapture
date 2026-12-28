/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { FontWeight } from '../types.js';

import type { ParsedFont } from './font.js';
import { getFont } from './fontRegistry.js';
import { measureText } from './GlyphText.js';

/**
 * Splits `text` into lines no wider than `maxWidth` when drawn at `fontSize`, using the same
 * advance widths `Text` is laid out and measured with.
 *
 * Rules, all deterministic:
 * - An explicit newline (`\n`, `\r\n` or `\r`) always ends a line; blank lines are kept as empty
 *   strings.
 * - Within a line, words break at spaces; the spaces at a wrap point are dropped, other runs of
 *   spaces are kept. A leading run of spaces on an explicit line is kept as indentation on that
 *   line's first wrapped row, also when the line has to wrap.
 * - A word wider than `maxWidth` on its own is split by code point into the longest pieces that
 *   fit, always at least one code point per line, so a single glyph wider than `maxWidth` still
 *   gets its own overfull line rather than looping or being dropped.
 * - Text that already fits comes back as one line per explicit line, unchanged.
 *
 * There is no hyphenation, kerning, shaping or bidi, matching `measureText`'s contract.
 *
 * @param text - The message.
 * @param fontSize - Font size in meters.
 * @param maxWidth - The widest a line may be, in meters; `Infinity` wraps only at explicit newlines.
 * @param fontWeight - The face measured with, matching the `fontWeight` the text is drawn with. Defaults to 400.
 * @returns The lines, never empty (empty input is one empty line).
 * @throws RangeError if `maxWidth` is not a positive number (`NaN` and `0` included).
 * @throws If `loadFont()` has not resolved yet.
 */
export function wrapText(
  text: string,
  fontSize: number,
  maxWidth: number,
  fontWeight: FontWeight = 400
): string[] {
  return wrapTextWithFont(getFont(fontWeight), text, fontSize, maxWidth);
}

/**
 * `wrapText` against an explicit font, for callers that already hold one.
 *
 * @param font - The font the text is measured with.
 * @param text - The message.
 * @param fontSize - Font size in meters.
 * @param maxWidth - The widest a line may be, in meters.
 * @returns The lines.
 * @throws RangeError if `maxWidth` is not a positive number.
 */
export function wrapTextWithFont(
  font: ParsedFont,
  text: string,
  fontSize: number,
  maxWidth: number
): string[] {
  // A non-positive or NaN width has no meaningful wrap; fail loudly rather than emit one glyph per line.
  if (!(maxWidth > 0))
    throw new RangeError(`wrapText: maxWidth must be positive, got ${maxWidth}.`);
  const width = (s: string): number => measureText(font, s, fontSize).width;
  const lines: string[] = [];
  for (const paragraph of text.split(/\r\n|\r|\n/)) {
    wrapParagraph(paragraph, maxWidth, width, lines);
  }
  return lines;
}

/** Wraps one explicit line into `out`, measuring with `width`. */
function wrapParagraph(
  paragraph: string,
  maxWidth: number,
  width: (s: string) => number,
  out: string[]
): void {
  // Fits as is (also covers blank lines): keep it verbatim.
  if (width(paragraph) <= maxWidth) {
    out.push(paragraph);
    return;
  }
  // Indentation belongs to the first row only; the rest of the line is split into words.
  const indent = /^ */.exec(paragraph)![0];
  const words = paragraph.slice(indent.length).split(' ');
  let line = indent;
  // True while `line` holds nothing but the indent (or nothing), so the first word needs no separator.
  let bare = true;
  for (const word of words) {
    // An empty "word" is a run of spaces: keep the extra space on the current line.
    const candidate = bare ? line + word : `${line} ${word}`;
    if (width(candidate) <= maxWidth) {
      line = candidate;
      bare = false;
      continue;
    }
    // The word does not fit after the current line: close the line, then place the word.
    const keptIndent = bare ? line : '';
    if (!bare) out.push(line);
    line = '';
    bare = false;
    if (width(word) <= maxWidth) {
      line = word;
    } else {
      // A too-long first word keeps the line's indent on its first piece.
      line = splitLongWord(word, maxWidth, width, out, keptIndent);
    }
  }
  out.push(line);
}

/**
 * Splits a word that cannot fit on any line into full-width pieces by code point, pushing all but
 * the last piece onto `out`.
 *
 * @param indent - Leading spaces to put on the first piece only.
 * @returns The last (partial) piece, which the caller keeps filling.
 */
function splitLongWord(
  word: string,
  maxWidth: number,
  width: (s: string) => number,
  out: string[],
  indent = ''
): string {
  let piece = indent;
  for (const ch of word) {
    // Always take at least one code point per piece so an over-wide glyph cannot stall.
    if (piece.length > indent.length && width(piece + ch) > maxWidth) {
      out.push(piece);
      piece = '';
      indent = ''; // only the first piece is indented
    }
    piece += ch;
  }
  return piece;
}
