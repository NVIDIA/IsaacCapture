/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/** The shape of a numeric mask such as `XX.YYY`: how many integer and fractional digits it holds. */
export interface NumericMask {
  /** Maximum integer digits (the number of `X`), at least 1. */
  intDigits: number;
  /** Exact fractional digits (the number of `Y`), 0 when the mask has no point. */
  fracDigits: number;
}

/** The most characters one numeric mask may have (digits plus the point); sizes the slot's quad grid and bounds every loop here. */
export const MAX_NUMERIC_MASK_LENGTH = 64;

/** The longest numeric string `formatNumeric` accepts; keeps digit expansion bounded for hostile input. */
const MAX_INPUT_LENGTH = 1000;

const MASK_PATTERN = /^(X+)(?:\.(Y+))?$/;
const NUMBER_PATTERN = /^([+-]?)(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d+))?$/;

/**
 * Parses a numeric mask: `X`s for the integer digit capacity, then optionally a point and `Y`s
 * for the exact number of fractional digits (`'XX.YYY'`, `'XXXXX'`).
 *
 * @throws TypeError if the mask is not `X+` or `X+.Y+`, or is longer than
 * {@link MAX_NUMERIC_MASK_LENGTH}.
 */
export function parseNumericMask(mask: unknown): NumericMask {
  const match = typeof mask === 'string' ? MASK_PATTERN.exec(mask) : null;
  if (!match) {
    throw new TypeError(
      `DynamicText: a numeric mask must be X+ or X+.Y+ (for example 'XX.YYY'), got ${JSON.stringify(mask)}.`
    );
  }
  const mask_ = { intDigits: match[1]!.length, fracDigits: match[2]?.length ?? 0 };
  // The point counts as one cell of the slot's capacity.
  if (
    mask_.intDigits + (mask_.fracDigits > 0 ? 1 + mask_.fracDigits : 0) >
    MAX_NUMERIC_MASK_LENGTH
  ) {
    throw new TypeError(
      `DynamicText: a numeric mask may have at most ${MAX_NUMERIC_MASK_LENGTH} characters, got ${JSON.stringify(mask)}.`
    );
  }
  return mask_;
}

/** The text a slot shows for a missing value: a single dash. */
export const MISSING_NUMERIC_TEXT = '-';

/**
 * The text a slot shows when a value does not fit its integer capacity, shaped like the mask
 * (`'##.###'`) so the slot never silently shows a wrong, truncated number.
 */
export function numericOverflowText(mask: NumericMask): string {
  const { intDigits, fracDigits } = mask;
  return '#'.repeat(intDigits) + (fracDigits > 0 ? `.${'#'.repeat(fracDigits)}` : '');
}

/**
 * Formats `value` for a numeric mask: fixed fractional precision (padded with zeros or rounded
 * half away from zero, with carry), no leading zeros beyond one integer digit, `-` only for a
 * negative result (a negative that rounds to zero shows as positive zero).
 *
 * A `number` is read through its shortest round-trip decimal form, so it carries whatever
 * precision JavaScript kept; pass an exact decimal string to format more digits than a `number`
 * holds. Scientific notation is expanded, never shown. `null`, `undefined`, `NaN` and
 * `+-Infinity` give {@link MISSING_NUMERIC_TEXT}. A value whose integer part does not fit
 * (including after rounding carries into a new digit) gives {@link numericOverflowText}.
 *
 * @throws TypeError if `value` is a string that is not a plain decimal number (optionally with
 * an exponent), or is longer than 1000 characters, or is neither a number, string nor null.
 */
export function formatNumeric(value: unknown, mask: NumericMask): string {
  if (value === null || value === undefined) return MISSING_NUMERIC_TEXT;
  let text: string;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) return MISSING_NUMERIC_TEXT;
    text = String(value);
  } else if (typeof value === 'string') {
    text = value;
  } else {
    throw new TypeError(
      `DynamicText: a numeric slot takes a number, string or null, got ${typeof value}.`
    );
  }
  const match = text.length <= MAX_INPUT_LENGTH ? NUMBER_PATTERN.exec(text) : null;
  if (!match) {
    throw new TypeError(`DynamicText: not a decimal number: ${JSON.stringify(text.slice(0, 40))}.`);
  }
  const negative = match[1] === '-';
  const intPart = match[2] ?? '';
  const fracPart = match[3] ?? match[4] ?? '';
  const exponent = match[5] ? parseInt(match[5], 10) : 0;
  return roundToMask(negative, intPart, fracPart, exponent, mask);
}

/** Positions the point, rounds to the mask's precision and renders; see `formatNumeric`. */
function roundToMask(
  negative: boolean,
  intPart: string,
  fracPart: string,
  exponent: number,
  mask: NumericMask
): string {
  const { intDigits, fracDigits } = mask;
  const all = intPart + fracPart;
  const firstSignificant = all.search(/[1-9]/);
  // Zero in any spelling shows as positive zero at the mask's precision.
  if (firstSignificant < 0) return renderParts(false, '0', '', fracDigits);
  const digits = all.slice(firstSignificant).replace(/0+$/, '');
  // The value is 0.DIGITS x 10^point; the point's position decides everything before any expansion.
  const point = intPart.length - firstSignificant + exponent;
  if (point > intDigits) return numericOverflowText(mask);
  // Below half a unit in the last place: rounds to zero (never overflows, so no expansion is needed).
  if (point < -fracDigits) return renderParts(false, '0', '', fracDigits);
  const intString = point > 0 ? digits.slice(0, point).padEnd(point, '0') : '';
  const fracAll = point > 0 ? digits.slice(point) : '0'.repeat(-point) + digits;
  const cells = (intString + fracAll.slice(0, fracDigits).padEnd(fracDigits, '0')).split('');
  // Half away from zero: the first discarded digit alone decides, in magnitude.
  if (fracAll.length > fracDigits && fracAll.charCodeAt(fracDigits) >= 53) {
    let i = cells.length - 1;
    while (i >= 0 && cells[i] === '9') cells[i--] = '0';
    if (i >= 0) cells[i] = String(Number(cells[i]) + 1);
    else cells.unshift('1');
  }
  const integer =
    cells
      .slice(0, cells.length - fracDigits)
      .join('')
      .replace(/^0+(?=\d)/, '') || '0';
  const fraction = cells.slice(cells.length - fracDigits).join('');
  // A carry can add a digit the mask has no room for.
  if (integer.length > intDigits) return numericOverflowText(mask);
  const isZero = integer === '0' && !/[1-9]/.test(fraction);
  return renderParts(negative && !isZero, integer, fraction, fracDigits);
}

/** Joins sign, integer and fraction; the point appears only when the mask has fractional digits. */
function renderParts(
  negative: boolean,
  integer: string,
  fraction: string,
  fracDigits: number
): string {
  const frac = fracDigits > 0 ? `.${fraction.padEnd(fracDigits, '0')}` : '';
  return `${negative ? '-' : ''}${integer}${frac}`;
}
