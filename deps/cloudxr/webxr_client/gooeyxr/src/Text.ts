/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

import type { Object3D } from 'three';

import type { LayoutNode } from './layout/index.js';
import { Node } from './Node.js';
import { parseColor, getSharedGlyphBatch } from './render/index.js';
import { getSharedAtlas } from './text/GlyphAtlas.js';
import { StaticGlyphText, measureText, getFont } from './text/index.js';
import { DEFAULT_FONT_SIZE, DEFAULT_TEXT_COLOR, createTextLayoutNode } from './textLayout.js';
import type { TextParams } from './types.js';

/**
 * A static text label, rendered as real vector glyph geometry (see
 * `src/text`), batched with every other static label sharing the same font
 * atlas into one draw call (see `StaticGlyphText`/`GlyphBatch`) — unlike
 * `DynamicText`, which needs cheap targeted per-character updates a shared
 * batch isn't suited for.
 * @throws at construction if `loadFont()` hasn't resolved yet — every text-
 * rendering node shares one font, which must be loaded once before any of
 * them are constructed.
 *
 * @category Nodes
 */
export class Text extends Node {
  private content: string;
  /** The params this label was constructed with. */
  readonly params: TextParams;
  private readonly glyphText: StaticGlyphText;

  constructor(parent: Object3D, text: string, params: TextParams = {}) {
    super(parent);
    this.content = text;
    this.params = params;
    const { color } = parseColor(params.color ?? DEFAULT_TEXT_COLOR);
    const font = this.guard(() => getFont(params.fontWeight)); // a missing font detaches this node instead of leaving it behind
    // `this.object3D` is already parented (Node's own constructor does that first), so it's a
    // valid anchor for locating this scene's shared batch — see getSharedGlyphBatch's doc comment.
    const batch = getSharedGlyphBatch(this.object3D, getSharedAtlas(font));
    this.glyphText = new StaticGlyphText(
      font,
      text,
      params.fontSize ?? DEFAULT_FONT_SIZE,
      color,
      batch
    );
    this.object3D.add(this.glyphText);
  }

  /** The label's current text content. */
  get text(): string {
    return this.content;
  }

  /**
   * Recolors the label in place from a CSS color string. Cheap enough to call on a status change
   * (one color write per glyph; no rebuild, layout or allocation of batch slots), so a label can
   * act as a traffic light. Opacity is ignored, as for every fill: text is always opaque.
   */
  setColor(color: string): void {
    this.glyphText.setColor(parseColor(color).color);
  }

  /**
   * Replaces the label's text content, rebuilding its glyph geometry
   * immediately. Does not itself re-run layout — if the new content
   * changes this label's measured size in a way that should reflow its
   * siblings, call the owning `Container`'s `render()` again.
   */
  set text(value: string) {
    this.content = value;
    this.glyphText.setText(value);
  }

  /**

   * `Node.toLayoutNode` — see that method's own doc comment. A leaf sized by measuring the current text at this node's own font size.

   *

   * @internal

   */
  override toLayoutNode(layoutNodeOf: Map<Node, LayoutNode>): LayoutNode {
    const fontSize = this.params.fontSize ?? DEFAULT_FONT_SIZE;
    const node = createTextLayoutNode(() =>
      measureText(getFont(this.params.fontWeight), this.content, fontSize)
    );
    layoutNodeOf.set(this, node);
    return node;
  }

  /** Rewrites this label's batched glyphs' current world transform into their shared `GlyphBatch` — see `Node.refreshBatchTransforms`'s own doc comment for why this is needed at all. */
  override refreshBatchTransforms(matrixWorldFresh = false): void {
    this.glyphText.refreshBatchTransforms(matrixWorldFresh);
  }

  /** Frees this label's batched glyphs before detaching it from the scene graph, so a destroyed `Text`'s glyphs don't keep occupying batch capacity forever. */
  override destroy(): void {
    this.glyphText.dispose();
    super.destroy();
  }
}
