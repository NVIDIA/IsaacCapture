/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Container } from './Container.js';
import { wrapText } from './text/wrapText.js';
import type { Text } from './Text.js';
import { DEFAULT_FONT_SIZE } from './textLayout.js';
import type { FontWeight, TextBlockParams } from './types.js';

/**
 * A multi-line message: `text` wrapped to `width` (and split at explicit newlines) into one
 * ordinary batched `Text` row per line inside its own column `Container`. It adds no renderer of
 * its own, so it batches, hit-tests and moves exactly like any other node.
 *
 * Wrapping and row building happen only when the message, the width or the font size actually
 * change (`setText`, `setWidth`); setting an identical message is free. Changing the line count
 * changes the block's measured height, so call the owning root's `render()` afterwards, as for any
 * structural change.
 *
 * @category Nodes
 */
export class TextBlock {
  /** The column container holding the rows; position it with ordinary layout params. */
  readonly container: Container;
  private readonly fontSize: number;
  private readonly fontWeight: FontWeight | undefined;
  private color: string | undefined;
  private content: string;
  private maxWidth: number;
  private rows: Text[] = [];
  private lineTexts: string[] = [];

  /** Wraps `text` and builds its rows. @throws if `loadFont()` has not resolved yet. */
  constructor(parent: Container, text: string, params: TextBlockParams) {
    this.fontSize = params.fontSize ?? DEFAULT_FONT_SIZE;
    this.color = params.color;
    this.fontWeight = params.fontWeight;
    this.content = text;
    this.maxWidth = params.width;
    // Wrap first: an invalid width or a missing font throws here, before anything is attached.
    const lines = wrapText(text, this.fontSize, params.width, this.fontWeight);
    this.container = parent.addContainer({
      direction: 'column',
      gap: params.lineSpacing ?? 0,
      align: params.align ?? 'left',
    });
    this.showLines(lines);
  }

  /** The current message, before wrapping. */
  get text(): string {
    return this.content;
  }

  /** The lines currently shown, after wrapping. */
  get lines(): readonly string[] {
    return this.lineTexts;
  }

  /**
   * Replaces the message. Rows are rebuilt only if the wrapped lines differ from those shown.
   * Call the owning root's `render()` afterwards if the line count may have changed.
   */
  setText(text: string): void {
    if (text === this.content) return;
    this.content = text;
    this.rebuild();
  }

  /**
   * Changes the widest a line may be, in meters. Rows are rebuilt only if the wrapped lines
   * differ. Call the owning root's `render()` afterwards.
   *
   * @throws RangeError if `width` is not positive.
   */
  setWidth(width: number): void {
    if (width === this.maxWidth) return;
    // Validate before storing, so a bad width leaves the block as it was.
    wrapText('', this.fontSize, width, this.fontWeight);
    this.maxWidth = width;
    this.rebuild();
  }

  /** Recolors every row in place, with no rebuild. */
  setColor(color: string): void {
    // Remembered so rows rebuilt by a later setText/setWidth keep the new color.
    this.color = color;
    for (const row of this.rows) row.setColor(color);
  }

  /** Re-wraps the message and replaces the rows only when the resulting lines changed. */
  private rebuild(): void {
    const lines = wrapText(this.content, this.fontSize, this.maxWidth, this.fontWeight);
    if (this.rows.length > 0 && sameLines(lines, this.lineTexts)) return;
    this.showLines(lines);
  }

  /** Replaces the rows with one `Text` per line, freeing the old rows' batched glyphs. */
  private showLines(lines: string[]): void {
    for (const row of this.rows) row.destroy();
    this.lineTexts = lines;
    this.rows = lines.map(line =>
      this.container.addText(line, {
        fontSize: this.fontSize,
        color: this.color,
        fontWeight: this.fontWeight,
      })
    );
  }
}

/** Whether two line lists are identical. */
function sameLines(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((line, i) => line === b[i]);
}
